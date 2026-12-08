# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from numba_cuda_mlir import types
from numba_cuda_mlir._mlir import ir
from numba_cuda_mlir._mlir.dialects import arith, builtin, func, llvm
from numba_cuda_mlir.experimental.host.abi import native_layout
from numba_cuda_mlir.lowering_utilities import get_or_insert_function
from numba_cuda_mlir.models import mlir_data_manager


def storage_value_to_value(typ, stored, builder=None):
    layout = native_layout(typ)
    typ = layout.frontend_type
    if isinstance(typ, types.BaseTuple):
        return tuple(
            storage_value_to_value(
                field.layout.frontend_type,
                llvm.extractvalue(field.layout.data_type, stored, [i]),
                builder,
            )
            for i, field in enumerate(layout.fields)
        )
    model = mlir_data_manager.lookup(typ)
    if layout.structured:
        value = llvm.UndefOp(model.get_value_type()).result
        for i, field in enumerate(layout.fields):
            child = llvm.extractvalue(field.layout.data_type, stored, [i])
            member = field.layout.frontend_type
            if not isinstance(member, (types.Array, types.BaseTuple)):
                child = storage_value_to_value(member, child, builder)
            value = llvm.insertvalue(value, child, [i])
        return value
    if isinstance(typ, types.Array):
        return builtin.unrealized_conversion_cast([model.get_value_type()], [stored])
    return model.from_data(builder, stored)


def value_to_storage_value(typ, value, builder=None):
    layout = native_layout(typ)
    typ = layout.frontend_type
    if isinstance(typ, types.BaseTuple):
        stored = llvm.UndefOp(layout.data_type).result
        for i, (field, child) in enumerate(zip(layout.fields, value, strict=True)):
            child = value_to_storage_value(field.layout.frontend_type, child, builder)
            stored = llvm.insertvalue(stored, child, [i])
        return stored
    model = mlir_data_manager.lookup(typ)
    if layout.structured:
        stored = llvm.UndefOp(layout.data_type).result
        for i, field in enumerate(layout.fields):
            child = llvm.extractvalue(model.get_field_value_type(i), value, [i])
            member = field.layout.frontend_type
            if not isinstance(member, (types.Array, types.BaseTuple)):
                child = value_to_storage_value(member, child, builder)
            stored = llvm.insertvalue(stored, child, [i])
        return stored
    if isinstance(typ, types.Array):
        return builtin.unrealized_conversion_cast([layout.data_type], [value])
    return model.as_data(builder, value)


def _storage_bridge(module, typ, kind):
    pointer = llvm.PointerType.get()
    value = mlir_data_manager.lookup(typ).get_value_type()
    inputs, results = ([pointer], [value]) if kind == "load" else ([pointer, value], [])
    return get_or_insert_function(
        f"__numba_cuda_mlir_host_{kind}_{typ._code}",
        ir.FunctionType.get(inputs, results),
        module.operation,
    )


def storage_to_value(typ, ref, module):
    bridge = _storage_bridge(module, typ, "load")
    return func.CallOp(bridge.function_type.value.results, bridge.name.value, [ref]).results[0]


def value_to_storage(typ, value, ref, module):
    bridge = _storage_bridge(module, typ, "store")
    func.CallOp([], bridge.name.value, [ref, value])


def allocate_aggregate_storage(typ, builder):
    with builder.alloca_insertion_point():
        count = arith.constant(ir.IntegerType.get_signless(64), 1)
        return llvm.alloca(llvm.PointerType.get(), count, elem_type=native_layout(typ).data_type)


def _field_pointer(ref, layout, index):
    return llvm.getelementptr(llvm.PointerType.get(), ref, [], [0, index], layout.data_type, None)


def resolve_aggregate_storage_ref(ref, root_type, path):
    layout = native_layout(root_type)
    for index in path:
        ref = _field_pointer(ref, layout, index)
        layout = layout.fields[index].layout
    return ref


def emit_storage_bridges(module, bridge_types):
    for typ in bridge_types:
        layout = native_layout(typ)
        load = _storage_bridge(module, typ, "load")
        if not len(load.body.blocks):
            block = load.add_entry_block()
            with ir.InsertionPoint(block):
                ref = block.arguments[0]
                stored = llvm.UndefOp(layout.data_type).result
                for i, field in enumerate(layout.fields):
                    child = llvm.load(field.layout.data_type, _field_pointer(ref, layout, i))
                    stored = llvm.insertvalue(stored, child, [i])
                func.ReturnOp([storage_value_to_value(typ, stored)])

        store = _storage_bridge(module, typ, "store")
        if not len(store.body.blocks):
            block = store.add_entry_block()
            with ir.InsertionPoint(block):
                ref, value = block.arguments
                stored = value_to_storage_value(typ, value)
                for i, field in enumerate(layout.fields):
                    child = llvm.extractvalue(field.layout.data_type, stored, [i])
                    llvm.store(child, _field_pointer(ref, layout, i))
                func.ReturnOp([])
