# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import operator
from collections import Counter
from copy import copy

from numba_cuda_mlir._mlir import ir
from numba_cuda_mlir._mlir.dialects import arith, cf, func, llvm, math
from numba_cuda_mlir.experimental.host.abi import abi_leaves, native_layout
from numba_cuda_mlir.experimental.host.callconv import (
    allocate_aggregate_storage,
    resolve_aggregate_storage_ref,
    storage_to_value,
    storage_value_to_value,
    value_to_storage,
    value_to_storage_value,
)
from numba_cuda_mlir.experimental.host.descriptor import struct_field
from numba_cuda_mlir.lowering_utilities import constant, get_or_insert_function
from numba_cuda_mlir.lowering_utilities.module_assembly import CalleeRef, FunctionRef
from numba_cuda_mlir import mlir_lowering
from numba_cuda_mlir.numba_cuda import types
from numba_cuda_mlir.numba_cuda.compiler import run_frontend
from numba_cuda_mlir.numba_cuda.core import ir as numba_ir
from numba_cuda_mlir.numba_cuda.core.errors import TypingError
from numba_cuda_mlir.runtime_errors import ErrorCode
from numba_cuda_mlir.experimental.host import call_graph
from numba_cuda_mlir.tools import get_dispatcher_symbol
from numba_cuda_mlir.type_defs.aggregate_types import AggregateType, UnionType
from numba_cuda_mlir.experimental.host.dispatcher import Dispatcher as HostDispatcher


class Lower(mlir_lowering.MLIRLower):
    def get_function_type(self, args, return_type):
        inputs = []
        for arg in args:
            if native_layout(arg).structured:
                inputs.append(llvm.PointerType.get())
            else:
                for leaf in abi_leaves(arg):
                    layout = native_layout(leaf)
                    inputs.append(
                        layout.data_type if layout.structured else self.get_argument_type(leaf)
                    )
        results = []
        for leaf in abi_leaves(return_type):
            layout = native_layout(leaf)
            results.append(layout.data_type if layout.structured else self.get_return_type(leaf))
        return ir.FunctionType.get(inputs, results)

    def setup_func_op(self):
        name = self.get_function_name()
        function_type = self.get_function_type(self.fndesc.argtypes, self.fndesc.restype)
        with ir.InsertionPoint(self.mlir_module.body):
            self.mlir_funcOp = func.FuncOp(name, function_type, loc=self.mlir_loc)
            self.mlir_funcOp.attributes["llvm.emit_c_interface"] = ir.UnitAttr.get()
            self.mlir_funcOp.add_entry_block()
        self._aggregate_refs = {}

    def _function_needs_nrt(self):
        return False

    def incref(self, typ, value):
        pass

    def decref(self, typ, value):
        pass

    def lower_del(self, inst):
        pass

    def _record_storage_bridge(self, typ):
        self.metadata.setdefault("host_storage_bridge_types", set()).add(typ)

    def _storage_reference(self, reference):
        ref, root_type, path = reference
        return resolve_aggregate_storage_ref(ref, root_type, path)

    def _bind_reference(self, var, reference):
        self._aggregate_refs[var.name] = reference
        self.varmap[var.name] = reference[0]

    def load_var(self, var):
        if ref := self._aggregate_refs.get(var.name):
            typ = types.unliteral(self.get_numba_type(var.name))
            self._record_storage_bridge(typ)
            return storage_to_value(typ, self._storage_reference(ref), self.mlir_module)
        return super().load_var(var)

    def store_var(self, var, value):
        typ = types.unliteral(self.get_numba_type(var.name))
        ref = self._aggregate_refs.get(var.name)
        if ref is None and isinstance(getattr(value, "type", None), llvm.StructType):
            if self._is_native_aggregate(typ):
                ref = (allocate_aggregate_storage(typ, self), typ, ())
                self._bind_reference(var, ref)
        if ref is not None:
            self._record_storage_bridge(typ)
            value_to_storage(typ, value, self._storage_reference(ref), self.mlir_module)
            return
        super().store_var(var, value)

    @staticmethod
    def _is_native_aggregate(typ):
        try:
            return native_layout(typ).structured
        except TypeError:
            return False

    def _decode_abi_leaf(self, typ, value, *, argument):
        if native_layout(typ).structured:
            return storage_value_to_value(typ, value, self)
        convert = self.from_argument if argument else self.from_return
        return convert(typ, value)

    def _encode_abi_leaf(self, typ, value, *, argument):
        if native_layout(typ).structured:
            return value_to_storage_value(typ, value, self)
        convert = self.as_argument if argument else self.as_return
        return convert(typ, value)

    def lower_arg_assign(self, target, arg):
        typ = self.fndesc.argtypes[arg.index]
        start = self._get_flat_arg_start_index(arg.index)
        block_args = self.mlir_funcOp.entry_block.arguments
        if native_layout(typ).structured:
            self._bind_reference(target, (block_args[start], typ, ()))
            return
        leaves = (
            self._decode_abi_leaf(leaf, block_args[i], argument=True)
            for i, leaf in enumerate(abi_leaves(typ), start)
        )
        self.store_var(target, self._unflatten_abi_value(typ, leaves))

    def lower_var_assign(self, target, var):
        reference = self._aggregate_refs.get(var.name)
        if reference is not None and self._assignments[target.name] == 1:
            self._bind_reference(target, reference)
            return
        super().lower_var_assign(target, var)

    def collect_var_assign_count(self, blocks, var_assign_count):
        self._assignments = Counter(
            inst.target.name
            for block in blocks
            for inst in block.body
            if isinstance(inst, numba_ir.Assign)
        )
        super().collect_var_assign_count(blocks, var_assign_count)

    def allocate_stack_space_for_vars_with_multiple_assigns(self, var_assign_count):
        other = {}
        for name, count in var_assign_count.items():
            typ = self.get_numba_type(name)
            if self._assignments[name] > 1 and self._is_native_aggregate(typ):
                ref = allocate_aggregate_storage(typ, self)
                self._aggregate_refs[name] = (ref, typ, ())
                self.varmap[name] = ref
            else:
                other[name] = count
        super().allocate_stack_space_for_vars_with_multiple_assigns(other)

    def lower_return(self, inst):
        typ = self.fndesc.restype
        leaves = abi_leaves(typ)
        if not leaves:
            func.ReturnOp([])
            return
        values = self._flatten_abi_operands(typ, self.load_var(inst.value))
        func.ReturnOp(
            [
                self._encode_abi_leaf(leaf, value, argument=False)
                for leaf, value in zip(leaves, values, strict=True)
            ]
        )

    def lower_block(self, offset, block):
        self._host_active_block = self.blkmap[offset]
        for inst in block.body:
            with ir.InsertionPoint(self._host_active_block):
                self.lower_inst(inst)

    def set_error_code(self, code):
        self._shared_error_check = True
        self._report_error(code)

    def _report_error(self, code):
        callback = getattr(self, "_scalar_error_callback", None)
        if callback is None:
            callback = get_or_insert_function(
                "host_scalar_error",
                ir.FunctionType.get([ir.IntegerType.get_signless(32)], []),
                self.mlir_module.operation,
            )
            callback.attributes["llvm.emit_c_interface"] = ir.UnitAttr.get()
            self._scalar_error_callback = callback
        func.call(
            [],
            callback.name.value,
            [
                arith.constant(ir.IntegerType.get_signless(32), code)
                if isinstance(code, int)
                else code
            ],
        )

    def _fail_if(self, failed, code):
        """Emit a conditional error exit for a checked host scalar operation.

        On failure, the generated code reports `code` through `host_scalar_error`
        and returns zero-valued placeholders for the function results. The Python
        execution wrapper raises the corresponding exception after the native
        call returns.

        Set `self._host_active_block` to a new continuation block for the
        non-failing path. The current insertion point is unchanged: callers must
        enter an insertion point on the continuation before emitting more code.

        `code` is a `runtime_errors.ErrorCode` value.
        """
        error_block = self.mlir_funcOp.body.blocks.append()
        continuation = self.mlir_funcOp.body.blocks.append()
        cf.cond_br(failed, [], [], error_block, continuation)
        with ir.InsertionPoint(error_block):
            self._report_error(code)
            results = self.mlir_funcOp.function_type.value.results
            func.ReturnOp([self._zero_value_for_type(ty) for ty in results])
        self._host_active_block = continuation

    def checked_range_step_context(self, step):
        """Validate the range step and return the continuation insertion context."""
        self._fail_if(
            arith.cmpi(arith.CmpIPredicate.eq, step, arith.constant(step.type, 0)),
            ErrorCode.RANGE_STEP_ZERO,
        )
        return ir.InsertionPoint(self._host_active_block)

    def lower_inst(self, inst):
        if not isinstance(
            inst,
            (
                numba_ir.Assign,
                numba_ir.Branch,
                numba_ir.Jump,
                numba_ir.Del,
                numba_ir.Return,
                numba_ir.SetItem,
                numba_ir.StaticSetItem,
                numba_ir.SetAttr,
            ),
        ):
            raise TypingError(f"host_jit does not support {type(inst).__name__}: {inst}")
        self._shared_error_check = False
        inst = self._cast_native_store(inst)
        with ir.InsertionPoint(self._host_active_block):
            super().lower_inst(inst)
        if self._shared_error_check:
            with ir.InsertionPoint(self._host_active_block):
                self._guard_runtime_status()

    def _cast_native_store(self, inst):
        store_type = self._native_store_type(inst)
        if not isinstance(store_type, types.Integer):
            return inst
        source = inst.value
        source_type = self.get_numba_type(source.name)
        if not isinstance(types.unliteral(source_type), types.Float):
            return inst
        value = self.lower_cast(source_type, store_type, self.load_var(source))
        temp = numba_ir.Var(source.scope, f"$host_store_{len(self.varmap)}", source.loc)
        self.fndesc.typemap[temp.name] = store_type
        with self.scalar_conversion_context():
            self.store_var(temp, value)
        lowered = copy(inst)
        lowered.value = temp
        return lowered

    def _native_store_type(self, inst):
        if not isinstance(inst, (numba_ir.SetItem, numba_ir.StaticSetItem, numba_ir.SetAttr)):
            return None
        typ = self.get_numba_type(inst.target.name)
        if isinstance(typ, (types.Array, types.CPointer)) and not isinstance(
            inst, numba_ir.SetAttr
        ):
            return typ.dtype
        if isinstance(typ, types.Record):
            if isinstance(inst, numba_ir.SetAttr):
                name = inst.attr
            elif isinstance(inst, numba_ir.StaticSetItem):
                name = inst.index
            else:
                index_type = self.get_numba_type(inst.index.name)
                name = (
                    index_type.literal_value
                    if isinstance(index_type, types.StringLiteral)
                    else None
                )
            if name in typ.fields:
                return typ.typeof(name)
        return None

    def lower_expr_assign(self, target, expr):
        if expr.op not in (
            "binop",
            "inplace_binop",
            "unary",
            "cast",
            "call",
            "getattr",
            "getiter",
            "iternext",
            "pair_first",
            "pair_second",
            "null",
            "getitem",
            "typed_getitem",
            "static_getitem",
            "build_tuple",
            "exhaust_iter",
        ):
            raise TypingError(f"host_jit does not support expression {expr.op}")
        super().lower_expr_assign(target, expr)

    def lower_assign(self, inst):
        typ = types.unliteral(self.get_numba_type(inst.target.name))
        if isinstance(typ, (types.Complex, types.Optional)):
            raise TypingError(f"host_jit does not support values of type {typ}")
        if isinstance(typ, types.Array) and isinstance(
            inst.value, (numba_ir.Global, numba_ir.FreeVar)
        ):
            raise TypingError("host_jit arrays must be borrowed from arguments")
        super().lower_assign(inst)

    def lower_free_var_assign(self, target, free_var):
        if isinstance(types.unliteral(self.get_numba_type(target.name)), types.Integer):
            self.lower_const_assign(target, numba_ir.Const(free_var.value, free_var.loc))
        else:
            super().lower_free_var_assign(target, free_var)

    def _check_float_to_integer(self, source_type, target_type, value):
        source_type = types.unliteral(source_type)
        target_type = types.unliteral(target_type)
        if not isinstance(source_type, types.Float) or not isinstance(target_type, types.Integer):
            return
        if not isinstance(value, ir.Value):
            value = arith.constant(self.get_mlir_type(source_type), float(value))
        self._fail_if(arith.cmpf(arith.CmpFPredicate.UNO, value, value), ErrorCode.FLOAT_TO_INT_NAN)
        with ir.InsertionPoint(self._host_active_block):
            # Check the truncated value, so e.g. uint8(-0.5) remains valid.
            truncated = math.trunc(value)
            lower = -(1 << (target_type.bitwidth - 1)) if target_type.signed else 0
            upper = 1 << (target_type.bitwidth - int(target_type.signed))
            overflow = arith.ori(
                arith.cmpf(
                    arith.CmpFPredicate.OLT, truncated, arith.constant(value.type, float(lower))
                ),
                arith.cmpf(
                    arith.CmpFPredicate.OGE, truncated, arith.constant(value.type, float(upper))
                ),
            )
            self._fail_if(overflow, ErrorCode.FLOAT_TO_INT_OVERFLOW)

    def scalar_conversion_context(self):
        return ir.InsertionPoint(self._host_active_block)

    def lower_cast(self, source_type, target_type, value):
        if not isinstance(value, ir.Value) and isinstance(
            types.unliteral(source_type), (types.Number, types.Boolean)
        ):
            value = constant(value, self.get_mlir_type(source_type))
        self._check_float_to_integer(source_type, target_type, value)
        with self.scalar_conversion_context():
            return super().lower_cast(source_type, target_type, value)

    def lower_getattr_assign(self, target, value, attr):
        typ = self.get_numba_type(target.name)
        source_type = self.get_numba_type(value.name)
        if (field := struct_field(source_type, attr)) is not None:
            index, member = field
            reference = self._aggregate_refs.get(value.name)
            if (
                reference is not None
                and self._assignments[target.name] == 1
                and native_layout(member).structured
            ):
                ref, root_type, path = reference
                self._bind_reference(target, (ref, root_type, (*path, index)))
                return
            model = self._lookup_model(source_type)
            child = llvm.extractvalue(
                model.get_field_value_type(index), self.load_var(value), [index]
            )
            if isinstance(member, (types.Array, types.BaseTuple)):
                child = storage_value_to_value(member, child, self)
            self.store_var(target, child)
            return
        if isinstance(source_type, UnionType) and isinstance(typ, types.Float):
            bits = self.load_var(value)
            width = ir.IntegerType.get_signless(typ.bitwidth)
            if bits.type != width:
                bits = arith.trunci(width, bits)
            self.store_var(target, arith.bitcast(self.get_mlir_type(typ), bits))
            return
        if (
            isinstance(typ, (types.NumberClass, types.Dispatcher))
            or isinstance(source_type, (types.Record, UnionType, types.NestedArray))
            or isinstance(source_type, AggregateType)
            and attr in source_type.bitfield_info
            or isinstance(source_type, types.Array)
            and (
                attr in {"shape", "strides", "ndim", "size", "itemsize", "nbytes"}
                or isinstance(source_type.dtype, types.Record)
                and attr in source_type.dtype.fields
            )
        ):
            return super().lower_getattr_assign(target, value, attr)
        raise TypingError(f"host_jit does not support attribute access {attr!r}")

    def lower_setattr(self, inst):
        target = inst.target
        typ = self.get_numba_type(target.name)
        if (field := struct_field(typ, inst.attr)) is not None:
            index, member = field
            layout = native_layout(member)
            if layout.has_borrowed_leaves or layout.structured:
                raise TypingError(f"host_jit cannot rebind borrowed or nested field {inst.attr!r}")
            value = self.lower_cast(
                self.get_numba_type(inst.value.name), member, self.load_var(inst.value)
            )
            with self.scalar_conversion_context():
                if isinstance(member, types.BaseTuple):
                    value = value_to_storage_value(member, value, self)
                self.store_var(target, llvm.insertvalue(self.load_var(target), value, [index]))
            return
        if isinstance(typ, UnionType) and isinstance(
            variant := typ.get_variant_type(inst.attr), types.Float
        ):
            value = self.lower_cast(
                self.get_numba_type(inst.value.name), variant, self.load_var(inst.value)
            )
            bits = arith.bitcast(ir.IntegerType.get_signless(variant.bitwidth), value)
            storage_type = self.get_mlir_type(typ)
            if bits.type != storage_type:
                bits = arith.extui(storage_type, bits)
            self.store_var(target, bits)
            return
        if isinstance(typ, (types.Record, UnionType)) or (
            isinstance(typ, AggregateType) and inst.attr in typ.bitfield_info
        ):
            return super().lower_setattr(inst)
        raise TypingError(f"host_jit does not support assigning attribute {inst.attr!r}")

    def declare_callee(self, callee, signature) -> CalleeRef:
        if not isinstance(callee, HostDispatcher):
            return super().declare_callee(callee, signature)
        symbol = get_dispatcher_symbol(callee, signature.args)
        specialization = call_graph.pending_body(symbol)
        caller_symbol = self.mlir_funcOp.name.value
        if specialization is None or specialization.result is not None:
            cres = callee.compile_for_call(signature)
            reference = self.declare_compiled_function(cres)
            self.metadata.setdefault("host_storage_bridge_types", set()).update(
                cres.metadata.get("host_storage_bridge_types", ())
            )
        else:
            reference = self.declare_forward_callee(specialization, signature)

        call_graph.record_dependency(caller_symbol, symbol)
        return reference

    def _lower_host_call(self, target, dispatcher, args, expr):
        signature = self.fndesc.calltypes[expr]
        callee = self.declare_callee(dispatcher, signature)
        operands = []
        references = []
        for arg, arg_type in zip(args, signature.args, strict=True):
            if native_layout(arg_type).structured:
                reference = self._aggregate_refs[arg.name]
                ref, _, path = reference
                for other_ref, other_path in references:
                    prefix = min(len(path), len(other_path))
                    if (
                        ref == other_ref
                        and path != other_path
                        and path[:prefix] == other_path[:prefix]
                    ):
                        raise TypingError("host_jit cannot pass overlapping aggregate references")
                references.append((ref, path))
                operands.append(self._storage_reference(reference))
                continue
            value = super().lower_cast(self.get_numba_type(arg.name), arg_type, self.load_var(arg))
            values = self._flatten_abi_operands(arg_type, value)
            operands.extend(
                self._encode_abi_leaf(leaf, item, argument=True)
                for leaf, item in zip(abi_leaves(arg_type), values, strict=True)
            )
        result = func.CallOp(callee.function_type.results, callee.symbol, operands)
        inline_policy = dispatcher.targetoptions["inline"]
        inline = inline_policy == "always" or (
            callable(inline_policy)
            and inline_policy(expr, self.func_ir, run_frontend(dispatcher.py_func))
        )
        # Inlining recursive back edges can repeatedly expand the same cycle.
        if not inline or not isinstance(callee, FunctionRef):
            result.attributes["no_inline"] = ir.UnitAttr.get()
        self._guard_runtime_status()
        with ir.InsertionPoint(self._host_active_block):
            return_type = signature.return_type
            leaves = (
                self._decode_abi_leaf(typ, value, argument=False)
                for typ, value in zip(abi_leaves(return_type), result.results, strict=True)
            )
            self.store_var(target, self._unflatten_abi_value(return_type, leaves))

    def _guard_runtime_status(self):
        status = get_or_insert_function(
            "host_scalar_status",
            ir.FunctionType.get([], [ir.IntegerType.get_signless(32)]),
            self.mlir_module.operation,
        )
        status.attributes["llvm.emit_c_interface"] = ir.UnitAttr.get()
        code = func.call([ir.IntegerType.get_signless(32)], status.name.value, [])
        self._fail_if(arith.cmpi(arith.CmpIPredicate.ne, code, arith.constant(code.type, 0)), code)

    def lower_call_expr_assign(self, target, fn, args, kws, expr=None):
        typ = self.get_numba_type(fn.name)
        if isinstance(typ, types.Dispatcher) and isinstance(typ.dispatcher, HostDispatcher):
            return self._lower_host_call(target, typ.dispatcher, args, expr)
        value = self.load_var(fn)
        if value in (len, tuple, slice):
            return super().lower_call_expr_assign(target, fn, args, kws, expr)
        result_type = self.get_numba_type(target.name)
        if isinstance(result_type, (AggregateType, UnionType)) and self.get_registered_builder(
            fn, self.fndesc.calltypes[expr]
        ):
            native_layout(result_type)
            return super().lower_call_expr_assign(target, fn, args, kws, expr)
        if value not in (range, bool, int, float, abs) and not isinstance(typ, types.NumberClass):
            raise TypingError(
                f"host_jit does not support calls to {getattr(value, '__qualname__', value)!r}"
            )
        if value not in (range, abs) and (kws or len(args) != 1):
            raise TypingError("host_jit scalar constructors require one positional argument")
        super().lower_call_expr_assign(target, fn, args, kws, expr)

    def lower_binop_expr_assign(self, target, fn, lhs, rhs):
        if fn in (
            operator.pow,
            operator.ipow,
            operator.lshift,
            operator.rshift,
            operator.ilshift,
            operator.irshift,
        ):
            raise TypingError(f"host_jit does not support operator {fn.__name__}")
        return super().lower_binop_expr_assign(target, fn, lhs, rhs)

    def lower_float_remainder(self, x: ir.Value, y: ir.Value) -> ir.Value:
        """Emit native floating-point remainder."""
        return arith.remf(x, y)

    def checked_division_context(self, operation, typ, left, right):
        """Check the converted operands immediately before division or remainder."""
        zero = arith.constant(right.type, 0.0 if isinstance(right.type, ir.FloatType) else 0)
        failed = (
            arith.cmpf(arith.CmpFPredicate.OEQ, right, zero)
            if isinstance(right.type, ir.FloatType)
            else arith.cmpi(arith.CmpIPredicate.eq, right, zero)
        )
        self._fail_if(failed, ErrorCode.ZERO_DIVISION)
        typ = types.unliteral(typ)
        with ir.InsertionPoint(self._host_active_block):
            if operation is operator.floordiv and isinstance(typ, types.Integer) and typ.signed:
                minimum = arith.constant(left.type, -(1 << (typ.bitwidth - 1)))
                minus_one = arith.constant(right.type, -1)
                overflow = arith.andi(
                    arith.cmpi(arith.CmpIPredicate.eq, left, minimum),
                    arith.cmpi(arith.CmpIPredicate.eq, right, minus_one),
                )
                self._fail_if(overflow, ErrorCode.SIGNED_DIVISION_OVERFLOW)
        return ir.InsertionPoint(self._host_active_block)
