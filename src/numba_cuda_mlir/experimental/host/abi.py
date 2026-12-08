# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ctypes
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import lru_cache

from numba_cuda_mlir._mlir import ir
from numba_cuda_mlir.models import StructModel, get_struct_field_storage_type, mlir_data_manager
from numba_cuda_mlir.numba_cuda import types
from numba_cuda_mlir.numba_cuda.typing.ctypes_utils import to_ctypes
from numba_cuda_mlir.type_defs.aggregate_types import UnionType


@contextmanager
def native_scope():
    with nullcontext() if ir.Context.current is not None else ir.Context():
        with nullcontext() if ir.Location.current is not None else ir.Location.unknown():
            yield


@dataclass(frozen=True)
class NativeField:
    name: str
    layout: NativeLayout


@dataclass(frozen=True)
class NativeLayout:
    frontend_type: types.Type
    ctype: type
    fields: tuple[NativeField, ...] = ()
    borrowed: bool = False

    @property
    def structured(self):
        return bool(self.fields) and not isinstance(self.frontend_type, types.BaseTuple)

    @property
    def has_borrowed_leaves(self):
        return self.borrowed or any(field.layout.has_borrowed_leaves for field in self.fields)

    @property
    def data_type(self):
        return get_struct_field_storage_type(mlir_data_manager, self.frontend_type)


def tuple_members(typ):
    if isinstance(typ, types.UniTuple):
        return (typ.dtype,) * typ.count
    return tuple(typ.types)


@lru_cache(maxsize=None)
def make_memref_descriptor_ctype(rank):
    fields = [
        ("allocated", ctypes.c_void_p),
        ("aligned", ctypes.c_void_p),
        ("offset", ctypes.c_int64),
    ]
    if rank:
        fields += [("sizes", ctypes.c_int64 * rank), ("strides", ctypes.c_int64 * rank)]
    return type(f"MemRefDescriptor{rank}D", (ctypes.Structure,), {"_fields_": fields})


def native_layout(typ):
    return _native_layout(types.unliteral(typ))


def _structured_layout(typ, members):
    fields = tuple(NativeField(name, native_layout(member)) for name, member in members)
    ctype = type(
        f"Native_{typ}",
        (ctypes.Structure,),
        {"_fields_": [(field.name, field.layout.ctype) for field in fields]},
    )
    return NativeLayout(typ, ctype, fields)


@lru_cache(maxsize=None)
def _native_layout(typ):
    if (
        isinstance(typ, types.Boolean)
        or (isinstance(typ, types.Integer) and typ.bitwidth in (8, 16, 32, 64))
        or (isinstance(typ, types.Float) and typ.bitwidth in (32, 64))
    ):
        return NativeLayout(typ, to_ctypes(typ))
    if isinstance(typ, (types.CPointer, types.RawPointer, types.Record)):
        return NativeLayout(typ, ctypes.c_void_p, borrowed=True)
    if isinstance(typ, types.Array):
        return NativeLayout(typ, make_memref_descriptor_ctype(typ.ndim), borrowed=True)
    if type(typ) in (types.Tuple, types.UniTuple):
        return _structured_layout(
            typ, ((f"field{i}", member) for i, member in enumerate(tuple_members(typ)))
        )
    if isinstance(typ, UnionType):
        variants = tuple(native_layout(member) for _, member in typ.variants)
        bits = typ.size_bits
        if variants and 0 < bits <= 64 and not any(v.has_borrowed_leaves for v in variants):
            width = next(width for width in (8, 16, 32, 64) if bits <= width)
            return NativeLayout(typ, getattr(ctypes, f"c_uint{width}"))
    elif not isinstance(typ, (types.Optional, types.UnicodeType)):
        with native_scope():
            try:
                model = mlir_data_manager.lookup(typ)
            except KeyError:
                model = None
            if isinstance(model, StructModel) and (fields := model.get_abi_fields()):
                if all(name is not None for name, _ in fields):
                    return _structured_layout(typ, fields)
    raise TypeError(f"host_jit does not support native boundary type {typ}")


def native_ctype(typ):
    return native_layout(typ).ctype


def validate_native_layout(layout):
    with native_scope():
        _validate_native_layout(layout)


def _validate_native_layout(layout):
    if layout.fields:
        for field in layout.fields:
            _validate_native_layout(field.layout)
        return
    ty = layout.data_type
    if isinstance(ty, (ir.IntegerType, ir.FloatType)):
        if ctypes.sizeof(layout.ctype) != max(1, (ty.width + 7) // 8):
            raise TypeError(f"host_jit incompatible storage size for {layout.frontend_type}")


def validate_argument_type(typ):
    layout = native_layout(typ)
    validate_native_layout(layout)
    _validate_borrow(layout)


def _validate_borrow(layout):
    typ = layout.frontend_type
    if isinstance(typ, types.Array) and isinstance(typ.dtype, types.Record) and not typ.mutable:
        raise TypeError("host_jit cannot borrow a readonly record array")
    for field in layout.fields:
        _validate_borrow(field.layout)


def validate_return_type(typ, *, public):
    if isinstance(typ, types.NoneType):
        return
    layout = native_layout(typ)
    if public and layout.has_borrowed_leaves:
        raise TypeError(f"host_jit cannot return borrowed data to Python: {typ}")
    validate_native_layout(layout)


def abi_leaves(typ):
    if isinstance(typ, types.NoneType):
        return ()
    if isinstance(typ, types.BaseTuple):
        return tuple(leaf for member in tuple_members(typ) for leaf in abi_leaves(member))
    return (types.unliteral(typ),)
