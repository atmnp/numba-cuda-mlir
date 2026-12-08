# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from functools import cached_property

from numba_cuda_mlir.descriptor import MLIRTargetContext, MLIRTypingContext
from numba_cuda_mlir.experimental.host.abi import native_scope
from numba_cuda_mlir.extending import _get_attribute_wrapper
from numba_cuda_mlir.models import StructModel, mlir_data_manager
from numba_cuda_mlir.numba_cuda import types, typing
from numba_cuda_mlir.numba_cuda.core.target_extension import CPU, target_registry


def struct_field(typ, attr):
    with native_scope():
        try:
            model = mlir_data_manager.lookup(typ)
        except KeyError:
            return None
        if not isinstance(model, StructModel) or isinstance(
            typ, (types.Optional, types.UnicodeType)
        ):
            return None
        fields = model.get_abi_fields()
        alias = _get_attribute_wrapper(type(typ), attr)
        for candidate in (alias, attr):
            for i, (name, field_type) in enumerate(fields):
                if name is not None and name == candidate:
                    return i, field_type
        for i, (name, field_type) in enumerate(fields):
            if name is not None and name.lstrip("_") == attr:
                return i, field_type
        return None


class HostTypingContext(MLIRTypingContext):
    def resolve_getattr(self, typ, attr):
        if (field := struct_field(typ, attr)) is not None:
            return field[1]
        return super().resolve_getattr(typ, attr)

    def resolve_setattr(self, target, attr, value):
        if (field := struct_field(target, attr)) is not None:
            return typing.signature(types.void, target, field[1])
        return super().resolve_setattr(target, attr, value)


class TargetDescriptor:
    @cached_property
    def typing_context(self):
        return HostTypingContext()

    @cached_property
    def target_context(self):
        return MLIRTargetContext(self.typing_context, target="numba_cuda_mlir_host")


class Target(CPU):
    pass


target_registry["numba_cuda_mlir_host"] = Target
target = TargetDescriptor()
