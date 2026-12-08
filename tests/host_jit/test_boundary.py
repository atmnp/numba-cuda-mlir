# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ctypes

import numpy as np
import pytest

from numba_cuda_mlir import cuda
from numba_cuda_mlir._mlir import ir
from numba_cuda_mlir.cuda.experimental.struct import StructInstance
from numba_cuda_mlir.cuda.experimental.union import UnionInstance
from numba_cuda_mlir.experimental.host import host_jit
from numba_cuda_mlir.experimental.host.abi import native_ctype, native_layout
from numba_cuda_mlir.extending import make_attribute_wrapper, register_model
from numba_cuda_mlir.models import StructModel, mlir_data_manager
from numba_cuda_mlir.numba_cuda import types
from numba_cuda_mlir.numba_cuda.core.errors import TypingError
from numba_cuda_mlir.numba_cuda.np.numpy_support import from_dtype
from numba_cuda_mlir.type_defs.aggregate_types import AggregateType, UnionType


class CollisionType(types.Type):
    def __init__(self):
        super().__init__("HostBoundaryCollision")


@register_model(CollisionType)
class CollisionModel(StructModel):
    def __init__(self, dmm, fe_type):
        super().__init__(dmm, fe_type, [("_value", types.int32), ("value", types.int32)])


make_attribute_wrapper(CollisionType, "_value", "value")


@pytest.mark.parametrize(
    "project,index",
    [
        (lambda a: a.reshape(()), ()),
        (lambda a: a[::-2], (1,)),
        (lambda a: a.reshape(4, 6), (1, 2)),
        (lambda a: a.reshape(4, 6).T, (2, 1)),
        (lambda a: a.reshape(4, 6)[::-1, ::2], (1, 2)),
        (lambda a: a.reshape(2, 3, 4).transpose(2, 0, 1), (2, 1, 0)),
    ],
)
def test_mutates_strided_caller_storage(project, index):
    @host_jit
    def increment(array, index):
        array[index] += 7
        return array[index]

    base = np.arange(24 if index else 1, dtype=np.int32)
    expected = base.copy()
    project(expected)[index] += 7
    assert increment(project(base), index) == project(expected)[index]
    np.testing.assert_array_equal(base, expected)


def test_byte_strided_array():
    @host_jit(opt_level=3)
    def mutate(a):
        a[2] += 6

    raw = bytearray(16)
    array = np.ndarray((3,), dtype=np.int32, buffer=raw, offset=1, strides=(5,))
    mutate(array[::-1])
    np.testing.assert_array_equal(array, [6, 0, 0])


def test_mutable_signature_rejects_readonly():
    array_type = types.Array(types.int32, 1, "A")

    @host_jit
    def read(a: array_type):
        return a[0]

    a = np.arange(4, dtype=np.int32)
    a.flags.writeable = False
    with pytest.raises(TypeError, match="readonly"):
        read(a)


@pytest.mark.skipif(not cuda.is_available(), reason="CUDA driver unavailable")
def test_cuda_interface_requires_host_address():
    class Export:
        def __init__(self, owner):
            self.owner = owner

        @property
        def __cuda_array_interface__(self):
            return self.owner.__cuda_array_interface__

    @host_jit
    def increment(array):
        array[0] += 1

    storage = cuda.mapped_array(3, dtype=np.int32)
    storage[:] = 4
    increment(Export(storage))
    assert storage.tolist() == [5, 4, 4]
    with pytest.raises(TypeError, match="CPU-accessible"):
        increment(cuda.device_array(3, dtype=np.int32))


def test_pointer_argument_and_internal_return():
    ptr = types.CPointer(types.int32)

    @host_jit
    def borrow(p: ptr):
        return p

    @host_jit
    def mutate(p: ptr):
        q = borrow(p) + 1
        q[0] = p[0] + 8
        return q[0]

    storage = (ctypes.c_int32 * 2)(4, 0)
    assert mutate(storage) == storage[1] == 12
    with pytest.raises(TypeError, match="pointee"):
        mutate((ctypes.c_float * 2)())
    with pytest.raises(TypeError, match="cannot return borrowed"):
        borrow(storage)


def test_nested_tuple_sret_and_error_recovery():
    pair = types.Tuple((types.int64, types.Tuple((types.float64, types.boolean))))

    @host_jit
    def divide(a: pair, b):
        return (a[0] // b, (a[1][0], not a[1][1]), ())

    @host_jit
    def caller(b):
        return divide((12, (2.5, True)), b)

    with pytest.raises(ZeroDivisionError):
        caller(0)
    assert caller(3) == (4, (2.5, False), ())
    with pytest.raises(TypeError, match="tuple of length 2"):
        divide((1, ()), 1)


def test_tuple_can_borrow_array_but_not_return_it():
    @host_jit
    def borrow(a):
        return (1, (a,))

    @host_jit
    def mutate(arg):
        _, (a,) = borrow(arg[0])
        a[0] = arg[1]
        return ()

    a = np.arange(8)[::-2]
    assert mutate((a, 15)) == ()
    assert a.tolist() == [15, 5, 3, 1]
    with pytest.raises(TypeError, match="cannot return borrowed"):
        borrow(a)


def test_record_buffer_and_record_array():
    dtype = np.dtype(
        [("value", np.int32), ("items", np.int16, (2,)), ("inner", [("value", np.int32)])],
        align=True,
    )
    record_type = from_dtype(dtype)

    @host_jit
    def write(record):
        record.value += 7
        record.items[1] = 19
        record.inner.value = 12
        return record.value

    @host_jit
    def write_buffer(record: record_type):
        return write(record)

    @host_jit
    def write_array(array):
        return write(array[1])

    record = np.zeros((), dtype=dtype)
    assert write(record) == 7 and record["items"].tolist() == [0, 19]
    raw = bytearray(dtype.itemsize)
    assert write_buffer(raw) == np.frombuffer(raw, dtype=dtype)["value"][0] == 7
    array = np.zeros(5, dtype=dtype)
    assert write_array(array[::-2]) == 7
    assert array["value"].tolist() == [0, 0, 7, 0, 0]
    assert array["inner"]["value"].tolist() == [0, 0, 12, 0, 0]
    record.flags.writeable = False
    with pytest.raises(TypeError, match="writable"):
        write(record)

    @host_jit
    def borrow(record):
        return record

    record.flags.writeable = True
    with pytest.raises(TypeError, match="cannot return borrowed"):
        borrow(record)


def test_nested_aggregate_gep_aliases_and_sret():
    inner = AggregateType("HostBoundaryInner", [("value", types.int32)])
    outer = AggregateType("HostBoundaryOuter", [("inner", inner), ("flag", types.boolean)])

    @host_jit
    def update(a: inner, b: inner):
        a.value += 1
        b.value *= 2

    @host_jit
    def run(arg: outer):
        update(arg.inner, arg.inner)
        return (arg.inner,)

    storage = native_ctype(outer)(native_ctype(inner)(5), True)
    (result,) = run(storage)
    assert result.value == storage.inner.value == 12
    assert "llvm.getelementptr" in next(iter(run.inspect_mlir().values()))
    llvm = next(iter(run.inspect_llvm_dialect().values()))
    assert "_mlir_ciface_" in llvm and "llvm.store" in llvm


def test_struct_model_context_alias_and_conditional_spill():
    point = CollisionType()
    ctype = native_ctype(point)
    assert ctype is native_ctype(point)
    for context in (ir.Context(), ir.Context()):
        with context, ir.Location.unknown():
            assert native_layout(point).data_type.context is context
            assert mlir_data_manager.lookup(point).get_value_type().context is context

    @host_jit
    def bump(point_arg: point):
        point_arg.value += 6

    @host_jit
    def run(a: point, b: point, choose_a):
        selected = a if choose_a else b
        bump(selected)
        return (selected.value, (selected,))

    a, b = ctype(3, 100), ctype(20, 200)
    value, (result,) = run(a, b, False)
    assert (value, result._value, result.value) == (26, 26, 200)
    assert run(a, b, True)[0] == 9
    assert "llvm.alloca" in next(iter(run.inspect_mlir().values()))
    bump(a)
    assert (a._value, a.value) == (9, 100)
    body = bump.inspect_mlir((point,))
    assert "llvm.extractvalue" in body and "llvm.insertvalue" in body


def test_reject_parent_child_overlap():
    inner = AggregateType("HostBoundaryOverlapInner", [("value", types.int32)])
    outer = AggregateType("HostBoundaryOverlapOuter", [("inner", inner)])

    @host_jit
    def use(a, b):
        return a.inner.value + b.value

    @host_jit
    def run(a: outer):
        return use(a, a.inner)

    with pytest.raises(TypingError, match="overlapping aggregate"):
        run(native_ctype(outer)(native_ctype(inner)(1)))


def test_array_descriptor_field_and_borrowed_returns():
    array_type = types.Array(types.int32, 1, "A")
    holder = AggregateType("HostBoundaryArrayHolder", [("array", array_type)])
    descriptor = native_ctype(array_type)
    data = np.arange(8, dtype=np.int32)[::-2]
    address = data.ctypes.data
    obj = native_ctype(holder)(descriptor(address, address, 0, (4,), (-2,)))

    @host_jit
    def borrow(a: holder):
        return a

    @host_jit
    def mutate(a: holder):
        b = borrow(a)
        b.array[1] += 11
        return b.array[1]

    @host_jit
    def rebind(a: holder, b: array_type):
        a.array = b

    assert mutate(obj) == data[1] == 16
    with pytest.raises(TypeError, match="cannot return borrowed"):
        borrow(obj)
    with pytest.raises(TypingError, match="cannot rebind borrowed"):
        rebind(obj, data)
    with pytest.raises(TypeError, match="cannot return borrowed"):
        host_jit(holder(holder))(lambda a: a)


def test_pointer_to_struct_and_bitfield_storage():
    point = AggregateType("HostBoundaryBitfield", [("x", types.uint32, 5)])
    ptr = types.CPointer(point)
    pointee = native_ctype(point)(7)

    @host_jit
    def read(p: ptr):
        return p[0].x

    assert read(ctypes.pointer(pointee)) == 7


def test_union_variants_share_return_bits():
    union = UnionType("HostBoundaryUnion", [("as_int", types.uint32), ("as_float", types.float32)])

    @host_jit
    def update(arg: union):
        old = arg.as_float
        arg.as_float = old + np.float32(1)
        return arg, old

    assert update(0x3F800000) == (0x40000000, 1.0)
    assert update(UnionInstance(union, as_float=1.0)) == (0x40000000, 1.0)
    with pytest.raises(TypeError, match="conflicting variant"):
        update(UnionInstance(union, as_float=1.0, as_int=2))


def test_union_bitfield_variant():
    flags = AggregateType("HostBoundaryFlags", [("value", types.uint32, 5)])
    union = UnionType("HostBoundaryFlagsUnion", [("flags", flags), ("as_int", types.uint32)])

    @host_jit
    def read(arg: union):
        return arg.flags.value

    instance = UnionInstance(union, flags=StructInstance(flags, value=12))
    assert read(instance) == 12


def test_internal_array_slice_return_borrows_original_storage():
    @host_jit
    def project(a, step):
        return a[::step]

    @host_jit
    def mutate(a, step):
        view = project(a, step)
        view[1] += 10
        return len(view)

    a = np.arange(8)
    with pytest.raises(ValueError):
        mutate(a, 0)
    assert mutate(a, -2) == 4
    assert a.tolist() == [0, 1, 2, 3, 4, 15, 6, 7]


def test_dynamic_tuple_index_error_stops_before_array_access():
    @host_jit
    def read(a, b, i):
        return (a, b)[i][0]

    a = np.arange(4)
    with pytest.raises(IndexError):
        read(a, a, 2)
    assert read(a, a[1:], 1) == 1


def test_struct_with_nested_tuple_field():
    pair = types.Tuple((types.int32, types.UniTuple(types.boolean, 2)))
    holder = AggregateType("HostBoundaryTupleHolder", [("pair", pair)])
    pair_ctype = native_ctype(pair)
    flags_ctype = native_ctype(pair.types[1])
    storage = native_ctype(holder)(pair_ctype(5, flags_ctype(True, False)))

    @host_jit
    def update(arg: holder):
        value, (a, b) = arg.pair
        arg.pair = (value + 1, (b, a))
        return arg.pair

    assert update(storage) == (6, (False, True))
    assert storage.pair.field0 == 6
    assert storage.pair.field1.field1 is True


def test_readonly_record_array_cannot_be_mutated():
    @host_jit
    def write(a):
        a[0].value = 77

    storage = np.zeros(1, dtype=[("value", np.int32)])
    storage.flags.writeable = False
    with pytest.raises(TypeError, match="readonly record array"):
        write(storage)
    assert storage["value"][0] == 0


@pytest.mark.parametrize("value,error", [(np.nan, ValueError), (np.inf, OverflowError)])
def test_checked_float_stores(value, error):
    @host_jit
    def write_array(a, value):
        a[0] = value

    @host_jit
    def write_record(a, value):
        a.value = value

    a = np.zeros(1, dtype=np.int32)
    record = np.zeros((), dtype=[("value", np.int32)])
    for write, storage in ((write_array, a), (write_record, record)):
        with pytest.raises(error):
            write(storage, value)
        assert not any(storage.tobytes())
        assert write(storage, 6.75) is None
    assert a[0] == record["value"] == 6


def test_float_store_uses_unsigned_destination_type():
    @host_jit
    def write(a, record, value):
        a[0, 1] = value
        record.value = value

    a = np.zeros((1, 2), dtype=np.uint64)
    record = np.zeros((), dtype=[("value", np.uint64)])
    value = 3 * 2**62
    write(a, record, float(value))
    assert int(a[0, 1]) == int(record["value"]) == value


def test_addressless_aggregate_mutation_across_join():
    point = AggregateType("HostBoundaryJoinPoint", [("value", types.int32)])

    @host_jit
    def copy(a):
        return a

    @host_jit
    def bump(a):
        a.value += 1

    @host_jit
    def run(a: point, mutate):
        copied = copy(a)
        if mutate:
            bump(copied)
        return copied.value

    storage = native_ctype(point)(4)
    assert run(storage, True) == 5
    assert run(storage, False) == storage.value == 4


def test_addressless_nested_aggregate_retains_aliases():
    inner = AggregateType("HostBoundaryLocalInner", [("value", types.int32)])
    outer = AggregateType("HostBoundaryLocalOuter", [("inner", inner)])

    @host_jit
    def copy(a):
        return a

    @host_jit
    def update(a, b):
        a.value += 1
        b.value *= 2

    @host_jit
    def run(a: outer):
        copied = copy(a)
        first = copied.inner
        second = copied.inner
        update(first, second)
        return (copied.inner.value, first.value, second.value)

    storage = native_ctype(outer)(native_ctype(inner)(4))
    assert run(storage) == (10, 10, 10)
    assert storage.inner.value == 4


def test_fixed_array_overloads_accept_contiguous_inputs():
    @host_jit([types.int64(types.int32[:]), types.int64(types.int64[:])])
    def read(a):
        return a[0]

    @host_jit
    def composed(a):
        return read(a)

    for call in (read, composed):
        assert call(np.array([2], dtype=np.int32)) == 2
        assert call(np.array([3], dtype=np.int64)) == 3
