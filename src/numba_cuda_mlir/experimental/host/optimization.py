# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from numba_cuda_mlir._mlir import ir
from numba_cuda_mlir._mlir.passmanager import PassManager
from numba_cuda_mlir.experimental.host.callconv import emit_storage_bridges
from numba_cuda_mlir.lowering_utilities import context as mlir_context
from numba_cuda_mlir.lowering_utilities.module_assembly import ModuleAssembly
from numba_cuda_mlir.mlir_lowering import get_mlir_module_str


PREPARE_MEMREF_PIPELINE = [
    "reconcile-unrealized-casts",
    "inline",
    "expand-strided-metadata",
    "lower-affine",
    "convert-scf-to-cf",
    "convert-math-to-llvm",
]

TO_LLVM_DIALECT_PIPELINE = [
    "convert-arith-to-llvm{index-bitwidth=0}",
    "convert-index-to-llvm{index-bitwidth=64}",
    "convert-cf-to-llvm{index-bitwidth=0}",
    "convert-func-to-llvm{index-bitwidth=0 use-bare-ptr-memref-call-conv=false}",
    "canonicalize",
    "cse",
    "reconcile-unrealized-casts",
]


def _run_pipeline(module, passes):
    manager = PassManager("builtin.module")
    for spec in passes:
        manager.add(spec)
    manager.run(module.operation)


def _address_arithmetic(op):
    if op.name in {"llvm.getelementptr", "llvm.add", "llvm.mul"}:
        yield op
    for region in op.regions:
        for block in region.blocks:
            for child in block.operations:
                yield from _address_arithmetic(child.operation)


def _lower_memrefs(module):
    existing = set(_address_arithmetic(module.operation))
    _run_pipeline(module, ["finalize-memref-to-llvm{index-bitwidth=64}"])
    # The memref conversion adds no-wrap flags to address arithmetic even for
    # dynamic strides. Host descriptors may have negative strides.
    for op in list(_address_arithmetic(module.operation)):
        if op in existing:
            continue
        replacement = ir.Operation.create(
            op.name,
            results=[result.type for result in op.results],
            operands=list(op.operands),
            attributes={name: op.attributes[name] for name in op.attributes.keys()},
            loc=op.location,
            ip=ir.InsertionPoint(op),
        )
        op.results[0].replace_all_uses_with(replacement.results[0])
        op.erase()


def _host_module(cres):
    metadata = cres.metadata
    bridge_types = set(metadata.get("host_storage_bridge_types", ()))
    recursive_callees = metadata.get("forward_callees")
    if not recursive_callees:
        host_mlir = get_mlir_module_str(metadata)
        return ir.Module.parse(host_mlir), host_mlir, bridge_types

    # Recursive declarations can only be filled once all linked bodies exist.
    root = metadata["mlir_entry"]
    module = ir.Module.create(ir.Location.unknown())
    for name in root.unit.module.operation.attributes.keys():
        module.operation.attributes[name] = root.unit.module.operation.attributes[name]
    assembly = ModuleAssembly(module, module.body, private=True)
    assembly.declare(root.unit, root.symbol)
    visited = {id(root.unit)}
    backlog = list(recursive_callees)
    while backlog:
        callee, _ = backlog.pop()
        callee_metadata = callee.result.metadata
        entry = callee_metadata["mlir_entry"]
        if id(entry.unit) not in visited:
            visited.add(id(entry.unit))
            assembly.declare(entry.unit, entry.symbol)
            bridge_types.update(callee_metadata.get("host_storage_bridge_types", ()))
            backlog.extend(callee_metadata.get("forward_callees", ()))
    assembly.finish()
    del ir.SymbolTable(module.operation)[root.symbol].attributes["sym_visibility"]
    return module, str(module), bridge_types


def lower_to_llvm_dialect(cres):
    with mlir_context.get_context(), ir.Location.unknown():
        module, host_mlir, bridge_types = _host_module(cres)
        emit_storage_bridges(module, sorted(bridge_types, key=lambda typ: typ._code))
        options = cres.metadata["targetoptions"]
        if options.get("dump_mlir") or options.get("dump"):
            print(f"=============== Host MLIR ===============\n\n{module}\n")
        _run_pipeline(module, PREPARE_MEMREF_PIPELINE)
        _lower_memrefs(module)
        _run_pipeline(module, TO_LLVM_DIALECT_PIPELINE)
        if options.get("dump_llvm_dialect") or options.get("dump"):
            print(f"=============== Host LLVM-Dialect MLIR ===============\n\n{module}\n")
        return module, host_mlir
