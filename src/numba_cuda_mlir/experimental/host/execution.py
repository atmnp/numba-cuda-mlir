# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ctypes
import math
import operator
import sys
import threading

import numpy as np

from numba_cuda_mlir.array_storage import ArrayStorageLayout, array_is_aligned
from numba_cuda_mlir.experimental.host.abi import abi_leaves, native_layout, tuple_members
from numba_cuda_mlir.numba_cuda import types
from numba_cuda_mlir.numba_cuda.np.numpy_support import as_dtype
from numba_cuda_mlir.runtime_errors import ErrorCode
from numba_cuda_mlir.type_defs.aggregate_types import AggregateType, UnionType

try:
    from numba_cuda_mlir._mlir import execution_engine
except ImportError as exc:
    execution_engine = None
    _EXECUTION_ENGINE_IMPORT_ERROR = exc
else:
    _EXECUTION_ENGINE_IMPORT_ERROR = None


def _address(value):
    value = operator.index(value)
    if not 0 <= value < 1 << (8 * ctypes.sizeof(ctypes.c_void_p)):
        raise OverflowError("host_jit address does not fit a native pointer")
    return value


def _cuda_host_address(pointer, stream):
    from numba_cuda_mlir.numba_cuda.cudadrv import devices, driver
    from numba_cuda_mlir.numba_cuda.cudadrv.error import CudaSupportError

    binding = driver.binding
    try:
        context = devices.get_context()
        host = driver.driver.cuPointerGetAttribute(
            binding.CUpointer_attribute.CU_POINTER_ATTRIBUTE_HOST_POINTER,
            binding.CUdeviceptr(pointer),
        )
    except (driver.CudaAPIError, CudaSupportError) as exc:
        raise TypeError("host_jit CUDA arrays must have a CPU-accessible address") from exc
    if not host:
        raise TypeError("host_jit CUDA arrays must have a CPU-accessible address")
    if stream is not None:
        context.create_external_stream(operator.index(stream)).synchronize()
    return _address(int(host))


def _variant_bits(typ, value):
    layout = native_layout(typ)
    if isinstance(typ, AggregateType):
        from numba_cuda_mlir.cuda.experimental.struct import StructInstance

        if isinstance(value, layout.ctype):
            if typ.is_bitfield_struct:
                return value.storage
            fields = {name: getattr(value, name) for name in typ.field_layout}
        elif isinstance(value, StructInstance) and value._struct_type == typ:
            fields = value._fields
        else:
            raise TypeError(f"host_jit expected storage for union variant {typ}")
        result = 0
        for name, info in typ.field_layout.items():
            bits = _variant_bits(info["underlying_type"], fields[name])
            result |= (bits & ((1 << info["bit_width"]) - 1)) << info["bit_offset"]
        return result
    if isinstance(typ, types.UniTuple):
        if value is None:
            return 0
        items = (
            tuple(getattr(value, field.name) for field in layout.fields)
            if isinstance(value, layout.ctype)
            else value
        )
        if len(items) != typ.count:
            raise TypeError(f"host_jit expected a tuple of length {typ.count}")
        return sum(
            _variant_bits(typ.dtype, item) << (i * typ.dtype.bitwidth)
            for i, item in enumerate(items)
        )
    slot = value if isinstance(value, layout.ctype) else layout.ctype(value)
    return int.from_bytes(bytes(slot), sys.byteorder)


class CallFrame:
    def __init__(self):
        self.keepalive = []
        self.slots = []

    def pack(self, typ, value, *, top_level=True):
        if isinstance(typ, types.BaseTuple):
            members = tuple_members(typ)
            if not isinstance(value, (tuple, list)) or len(value) != len(members):
                raise TypeError(f"host_jit expected a tuple of length {len(members)}")
            for member, item in zip(members, value, strict=True):
                self.pack(member, item, top_level=False)
            return
        layout = native_layout(typ)
        self.keepalive.append(value)
        if isinstance(typ, types.Array):
            slot = self._array(typ, value, layout.ctype)
        elif isinstance(typ, types.Record):
            slot = self._record(typ, value)
        elif isinstance(typ, (types.CPointer, types.RawPointer)):
            slot = self._pointer(typ, value)
        elif layout.structured:
            if not isinstance(value, layout.ctype):
                raise TypeError(f"host_jit expected canonical storage for {typ}")
            slot = ctypes.c_void_p(ctypes.addressof(value)) if top_level else value
        elif isinstance(typ, UnionType):
            slot = layout.ctype(self._union_bits(typ, value))
        else:
            slot = layout.ctype(value)
        self.slots.append(slot)

    def _array(self, typ, value, ctype):
        interface = getattr(value, "__array_interface__", None)
        cuda = interface is None
        if cuda:
            interface = getattr(value, "__cuda_array_interface__", None)
        if interface is None:
            raise TypeError("host_jit requires a host-accessible array interface")
        if interface.get("mask") is not None:
            raise TypeError("host_jit does not support masked arrays")
        shape = tuple(map(operator.index, interface["shape"]))
        dtype = np.dtype(interface["typestr"])
        if dtype.kind == "V":
            dtype = np.dtype(getattr(value, "dtype", interface.get("descr")))
        if len(shape) != typ.ndim or any(n < 0 for n in shape) or dtype != as_dtype(typ.dtype):
            raise TypeError(f"host_jit array rank or dtype does not match {typ}")
        pointer, readonly = interface["data"]
        pointer = _address(pointer)
        if not pointer and math.prod(shape):
            raise TypeError("host_jit array has a null data address")
        if readonly and typ.mutable:
            raise TypeError("host_jit cannot pass a readonly array to a mutable parameter")
        if cuda and math.prod(shape):
            pointer = _cuda_host_address(pointer, interface.get("stream"))
        strides = interface.get("strides")
        if strides is None:
            strides = tuple(dtype.itemsize * math.prod(shape[i + 1 :]) for i in range(len(shape)))
        strides = tuple(map(operator.index, strides))
        if len(strides) != len(shape):
            raise TypeError("host_jit array shape and strides have different ranks")
        if typ.layout in ("C", "F") and math.prod(shape):
            axes = range(len(shape)) if typ.layout == "F" else reversed(range(len(shape)))
            step = dtype.itemsize
            for axis in axes:
                if shape[axis] > 1 and strides[axis] != step:
                    raise TypeError(f"host_jit array does not have {typ.layout} layout")
                step *= shape[axis]
        unit = ArrayStorageLayout(typ).unit_bytes
        if (typ.aligned and not array_is_aligned(dtype, pointer, strides)) or any(
            stride % unit for stride in strides
        ):
            raise TypeError("host_jit array does not satisfy the parameter storage alignment")
        if any(not -(1 << 63) <= n < 1 << 63 for n in (*shape, *(s // unit for s in strides))):
            raise OverflowError("host_jit array descriptor does not fit signed 64-bit indices")
        descriptor = ctype(pointer, pointer, 0)
        if shape:
            descriptor.sizes[:] = shape
            descriptor.strides[:] = [stride // unit for stride in strides]
        self.keepalive.append(descriptor)
        return ctypes.c_void_p(ctypes.addressof(descriptor))

    def _record(self, typ, value):
        if isinstance(value, np.ndarray) and (value.ndim != 0 or value.dtype != as_dtype(typ)):
            raise TypeError(f"host_jit expected a 0D array with dtype {as_dtype(typ)}")
        view = memoryview(value)
        if view.readonly or not view.c_contiguous or view.nbytes < typ.size:
            raise TypeError(
                "host_jit record requires a writable contiguous buffer of sufficient size"
            )
        raw = (ctypes.c_ubyte * typ.size).from_buffer(view)
        self.keepalive.extend((view, raw))
        pointer = ctypes.addressof(raw)
        if typ.aligned and pointer % as_dtype(typ).alignment:
            raise TypeError("host_jit record buffer is not aligned")
        return ctypes.c_void_p(pointer)

    @staticmethod
    def _pointer(typ, value):
        if isinstance(value, ctypes.c_void_p):
            return value
        if isinstance(value, (ctypes._Pointer, ctypes.Array)):
            if (
                isinstance(typ, types.CPointer)
                and value._type_ is not native_layout(typ.dtype).ctype
            ):
                raise TypeError(f"host_jit ctypes pointee does not match {typ.dtype}")
            return ctypes.cast(value, ctypes.c_void_p)
        return ctypes.c_void_p(_address(value))

    @staticmethod
    def _union_bits(typ, value):
        from numba_cuda_mlir.cuda.experimental.union import UnionInstance

        if not isinstance(value, UnionInstance):
            return operator.index(value)
        if value._union_type != typ:
            raise TypeError(f"host_jit expected a {typ} union instance")
        bits = {_variant_bits(variant, value._variants[name]) for name, variant in typ.variants}
        bits.discard(0)
        if len(bits) > 1:
            raise TypeError("host_jit union instance has conflicting variant values")
        return next(iter(bits), 0)

    def invoke(self, function):
        packed = (ctypes.c_void_p * len(self.slots))(
            *(ctypes.addressof(slot) for slot in self.slots)
        )
        function(packed)


def _box_result(typ, leaves):
    if isinstance(typ, types.NoneType):
        return None
    if isinstance(typ, types.BaseTuple):
        return tuple(_box_result(member, leaves) for member in tuple_members(typ))
    return next(leaves)


class ExecutionEngine:
    def __init__(self, module, signature, symbol_name, targetoptions):
        if execution_engine is None:
            raise RuntimeError(
                "host_jit requires the MLIR ExecutionEngine Python binding "
                "(_mlirExecutionEngine), but it is not available in this build"
            ) from _EXECUTION_ENGINE_IMPORT_ERROR
        self.module = module
        self.signature = signature
        self.engine = execution_engine.ExecutionEngine(module, opt_level=targetoptions["opt_level"])
        self._errors = threading.local()
        # The native engine retains callbacks; do not capture its owner.
        errors = self._errors

        @ctypes.CFUNCTYPE(None, ctypes.c_int32)
        def report_error(code):
            if not getattr(errors, "code", 0):
                errors.code = code

        self._report_error = report_error
        self.engine.register_runtime("host_scalar_error", report_error)

        @ctypes.CFUNCTYPE(ctypes.c_int32)
        def get_status():
            return getattr(errors, "code", 0)

        self._get_status = get_status
        self.engine.register_runtime("host_scalar_status", get_status)
        self._packed_function = self.engine.lookup(symbol_name)

    def get_callable(self):
        return_type = self.signature.return_type
        layouts = tuple(map(native_layout, abi_leaves(return_type)))
        sret = len(layouts) > 1 or (len(layouts) == 1 and layouts[0].structured)
        if sret and len(layouts) > 1:
            fields = [(f"field{i}", layout.ctype) for i, layout in enumerate(layouts)]
            return_ctype = type("HostResult", (ctypes.Structure,), {"_fields_": fields})
        else:
            return_ctype = layouts[0].ctype if layouts else None

        def call(*args):
            frame = CallFrame()
            result = return_ctype() if return_ctype is not None else None
            try:
                if sret:
                    frame.slots.append(ctypes.c_void_p(ctypes.addressof(result)))
                for typ, value in zip(self.signature.args, args, strict=True):
                    frame.pack(typ, value)
                if result is not None and not sret:
                    frame.slots.append(result)
                self._errors.code = ErrorCode.SUCCESS
                frame.invoke(self._packed_function)
            finally:
                frame.slots.clear()
                frame.keepalive.clear()
            code = self._errors.code
            if code == ErrorCode.INDEX:
                raise IndexError("index out of bounds in host_jit")
            if code == ErrorCode.VALUE:
                raise ValueError("invalid argument value in host_jit")
            if code == ErrorCode.ZERO_DIVISION:
                raise ZeroDivisionError("division by zero in host_jit")
            if code == ErrorCode.RANGE_STEP_ZERO:
                raise ValueError("range() arg 3 must not be zero")
            if code == ErrorCode.SIGNED_DIVISION_OVERFLOW:
                raise OverflowError("signed integer division overflow in host_jit")
            if code == ErrorCode.FLOAT_TO_INT_NAN:
                raise ValueError("cannot convert float NaN to integer")
            if code == ErrorCode.FLOAT_TO_INT_OVERFLOW:
                raise OverflowError("float-to-integer conversion overflow in host_jit")
            if code:
                raise RuntimeError(f"host_jit scalar execution failed with code {code}")
            if len(layouts) > 1:
                leaves = (getattr(result, name) for name, _ in fields)
            elif layouts:
                leaves = iter((result if sret else result.value,))
            else:
                leaves = iter(())
            return _box_result(return_type, leaves)

        return call
