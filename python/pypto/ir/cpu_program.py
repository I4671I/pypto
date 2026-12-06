# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compile and call the straight-line CPU kernels emitted by SVE codegen."""

import ctypes
import importlib
import json
import math
import os
import platform
import subprocess
import uuid
import warnings
from functools import cache
from pathlib import Path
from typing import Any

from pypto.pypto_core import ir as _ir

from . import sve_codegen
from .pass_manager import PassDumpLevel


@cache
def _sve_libc() -> ctypes.CDLL:
    """Prepare process-wide function objects, retaining live per-call queries."""
    libc = ctypes.CDLL(None, use_errno=True)
    libc.getauxval.argtypes = [ctypes.c_ulong]
    libc.getauxval.restype = ctypes.c_ulong
    libc.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
    libc.prctl.restype = ctypes.c_int
    return libc


@cache
def _native_cpu_runtime(torch_version: str) -> Any:
    """Load only a native dispatcher built for the current Torch wheel."""
    try:
        module = importlib.import_module("pypto.ir._cpu_runtime")
    except ModuleNotFoundError as error:
        if error.name == "pypto.ir._cpu_runtime":
            return None
        raise
    except ImportError as error:
        warnings.warn(f"CPU native dispatch is unavailable: {error}", RuntimeWarning, stacklevel=2)
        return None
    if getattr(module, "torch_version", None) != torch_version:
        warnings.warn(
            "CPU native dispatch needs rebuilding for this Torch version", RuntimeWarning, stacklevel=2
        )
        return None
    return module


# -march values whose extra instructions the runtime can verify before entering
# a kernel: SVE through HWCAP_SVE and the thread's vector length, SME through
# HWCAP2. Other values (armv9-a implies SVE2, for instance) are source-only.
_EXECUTABLE_MARCHES = ("armv8.2-a+sve", "armv8.2-a+sme", "armv8.2-a+sve+sme")
# Linux arm64 auxv keys, capability bits (asm/hwcap.h) and prctl options.
_AT_HWCAP = 16
_AT_HWCAP2 = 26
_HWCAP_SVE = 1 << 22
_HWCAP2_SME = 1 << 23
_HWCAP2_SME_F32F32 = 1 << 29
_PR_SVE_GET_VL = 51
_PR_SME_GET_VL = 64


def _check_execution_target(target: sve_codegen.SVETargetConfig) -> None:
    """Reject unsupported instructions before entering a native function.

    SME kernels choose their tiling from the streaming vector length when they
    run, so only SME's presence is checked, never a particular length.
    """
    if "+sve" not in target.march and not target.uses_sme:
        if target.march != "native":
            raise ValueError(
                f"Executable CPU targets must use march='native' or one of {', '.join(_EXECUTABLE_MARCHES)}"
            )
        return
    if target.march not in _EXECUTABLE_MARCHES or target.streaming:
        raise ValueError(
            f"CPU runtime supports non-streaming {', '.join(_EXECUTABLE_MARCHES)}; "
            "other targets are source-only"
        )
    if platform.system() != "Linux" or platform.machine() not in ("aarch64", "arm64"):
        raise RuntimeError(f"Cannot execute {target.march} on {platform.system()} {platform.machine()}")
    libc = _sve_libc()
    if "+sve" in target.march:
        if not libc.getauxval(_AT_HWCAP) & _HWCAP_SVE:
            raise RuntimeError("CPU runtime requires SVE, but Linux HWCAP reports no SVE support")
        if target.vector_bits is not None:
            vl = libc.prctl(_PR_SVE_GET_VL, 0, 0, 0, 0)  # Low 16 bits are bytes.
            if vl < 0 or (vl & 0xFFFF) * 8 != target.vector_bits:
                raise RuntimeError(f"SVE thread VL does not match compiled vector_bits={target.vector_bits}")
    if target.uses_sme:
        hwcap2 = libc.getauxval(_AT_HWCAP2)
        if not hwcap2 & _HWCAP2_SME or not hwcap2 & _HWCAP2_SME_F32F32:
            raise RuntimeError(
                "CPU runtime requires SME with FP32 outer products, but Linux HWCAP2 reports "
                f"SME={bool(hwcap2 & _HWCAP2_SME)} SME_F32F32={bool(hwcap2 & _HWCAP2_SME_F32F32)}"
            )
        # As for SVE, confirm that the calling thread has a streaming vector
        # length before any streaming instruction runs.
        if libc.prctl(_PR_SME_GET_VL, 0, 0, 0, 0) < 0:
            raise RuntimeError("CPU runtime requires SME, but prctl(PR_SME_GET_VL) failed")


class CPUCompiledProgram:
    """An in-place CPU callable retaining its shared library and IR program.

    Full calls supply every parameter and return None. Omitting Out parameters
    allocates CPU tensors and returns the IR's return aliases in declared order.
    All tensors are contiguous CPU float32 vectors or single-row matrices, or
    the 2-D matrices of a matmul kernel. Writes must not overlap other
    parameters because fused loops reorder tile accesses and a matmul writes
    its output while it reads the operands. FP32 scalar parameters take a
    Python ``float`` or ``int``, which is rounded to float32 when passed to the
    kernel, as the tile op converts its scalar.
    """

    def __init__(
        self,
        program: _ir.Program,
        output_dir: str,
        config: dict[str, Any],
        target: sve_codegen.SVETargetConfig,
    ) -> None:
        import torch  # noqa: PLC0415

        self.program = program
        self.output_dir = output_dir
        self._config = config
        self._target = target
        self._torch = torch
        self._tensor_type = torch.Tensor
        self._fp32 = torch.float32
        self._names = tuple(p["name"] for p in config["params"])
        self._shapes = tuple(tuple(p["shape"]) for p in config["params"])
        self._is_out = tuple(p["direction"] == "Out" for p in config["params"])
        # Configs written before scalar support have no "kind"; all were tensors.
        self._is_scalar = tuple(p.get("kind", "tensor") == "scalar" for p in config["params"])
        self._input_count = sum(not is_out for is_out in self._is_out)
        self._return_indices = tuple(config["return_indices"])
        # Matmul kernels take only the tensor pointers and return a status;
        # element-wise and RowSum kernels take a trailing length n.
        self._is_matmul = config.get("operation") == "matmul"
        self._n = None if self._is_matmul else config["n"]
        self._buffer_bytes = tuple(math.prod(shape) * ctypes.sizeof(ctypes.c_float) for shape in self._shapes)
        # The validation plan is immutable; tensor metadata and addresses are
        # deliberately NOT cached, since resize_/set_ can change the same object.
        # Scalars are passed by value and own no storage, so they never overlap.
        tensors = [i for i, is_scalar in enumerate(self._is_scalar) if not is_scalar]
        params = config["params"]
        self._overlap_pairs = tuple(
            (i, j)
            for k, i in enumerate(tensors)
            for j in tensors[k + 1 :]
            if params[i]["direction"] != "In" or params[j]["direction"] != "In"
        )
        self._library = ctypes.CDLL(str(Path(output_dir) / "kernels" / "sve" / config["library"]))
        self._kernel = getattr(self._library, config["symbol"])
        # ctypes converts validated integer addresses directly to void pointers;
        # no per-argument cast()/POINTER object is needed on the hot path.
        # c_float rounds a Python float to nearest float32 at the call.
        self._kernel.argtypes = [
            *(ctypes.c_float if is_scalar else ctypes.c_void_p for is_scalar in self._is_scalar),
            *(() if self._is_matmul else (ctypes.c_int64,)),
        ]
        self._kernel.restype = ctypes.c_int if self._is_matmul else None
        self._native_dispatch: Any = None
        # The optional native dispatcher only knows the length-n ABI, and its
        # target check covers SVE alone: for an SME target it would demand SVE
        # and skip the SME checks, so those kernels keep the checked Python path.
        use_native = not self._is_matmul and not target.uses_sme
        native = _native_cpu_runtime(str(torch.__version__)) if use_native else None
        matrix_shapes = any(
            len(shape) != 1 for shape, is_scalar in zip(self._shapes, self._is_scalar) if not is_scalar
        )
        # Older optional modules still serve the unchanged vector ABI. Matrix
        # calls use checked Python dispatch until a shape-aware module is built.
        native_supports_shapes = not matrix_shapes or getattr(native, "supports_row_matrices", False)
        # A module built before the negative-view check would pass such a
        # view's raw memory, so it is not used at all.
        native_checks_sign = getattr(native, "rejects_negative_views", False)
        # The native dispatcher passes every parameter as a tensor pointer, so
        # kernels with scalar parameters use the checked Python path.
        if (
            native is not None
            and native_supports_shapes
            and native_checks_sign
            and not any(self._is_scalar)
            and 1 <= len(self._names) <= 8
        ):
            _check_execution_target(self._target)
            address = ctypes.cast(self._kernel, ctypes.c_void_p).value
            native_args = (
                address,
                self._library,
                list(self._names),
                [math.prod(shape) for shape in self._shapes],
                list(self._overlap_pairs),
                self._n,
                self._target.vector_bits or 0,
                self._target.march != "native",
            )
            if matrix_shapes:
                self._native_dispatch = native.NativeCPUProgram(*native_args, [list(s) for s in self._shapes])
            else:
                self._native_dispatch = native.NativeCPUProgram(*native_args)

    def __str__(self) -> str:
        return self.output_dir

    def __fspath__(self) -> str:
        return self.output_dir

    def _kernel_argument(self, name: str, shape: tuple[int, ...], is_scalar: bool, value: Any) -> Any:
        """Validate one call argument and return what the C kernel receives.

        A scalar is returned as a Python float, which the c_float argtype rounds
        to float32 at the call. A tensor is returned as its data address once
        its type, device, dtype, shape, layout and autograd state are checked
        and it is not a negative view.
        """
        if is_scalar:
            # bool is an int subclass, but a flag is never a meaningful fp32 scale.
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(
                    f"Parameter '{name}' requires a Python float or int, got {type(value).__name__}"
                )
            return float(value)
        if not isinstance(value, self._tensor_type):
            raise TypeError(f"Parameter '{name}' requires a torch.Tensor, got {type(value).__name__}")
        if not value.is_cpu or value.dtype != self._fp32:
            raise ValueError(f"Parameter '{name}' requires CPU float32, got {value.device} {value.dtype}")
        if value.shape != shape or not value.is_contiguous():
            raise ValueError(
                f"Parameter '{name}' requires contiguous shape {list(shape)}; got {list(value.shape)}"
            )
        if value.requires_grad:
            raise ValueError(f"Parameter '{name}' requires requires_grad=False")
        # A negative view (for example complex.conj().imag) is contiguous but
        # stores the negated values, so its raw memory has the wrong sign.
        if value.is_neg():
            raise ValueError(f"Parameter '{name}' is a negative view; pass tensor.resolve_neg() instead")
        return value.data_ptr()

    def __call__(self, *args: Any, config: Any = None) -> Any:
        if (
            self._native_dispatch is not None
            and len(args) == len(self._names)
            and (config is None or config.device_id == 0)
        ):
            result = self._native_dispatch(*args)
            if result is not NotImplemented:
                return result
        # Validate per call: Linux SVE vector length is thread-local and mutable.
        if self._target.march != "native":
            _check_execution_target(self._target)
        if config is not None and config.device_id != 0:
            raise ValueError("CPU execution does not accept an NPU device_id")
        return_style = len(args) != len(self._names)
        if return_style:
            if len(args) != self._input_count:
                raise TypeError(
                    f"Expected {len(self._names)} arguments or {self._input_count} inputs, got {len(args)}"
                )
            supplied = iter(args)
            tensors = tuple(
                self._torch.empty(shape, dtype=self._fp32, device="cpu") if is_out else next(supplied)
                for shape, is_out in zip(self._shapes, self._is_out)
            )
        else:
            tensors = args
        # Arguments are validated in parameter order, so the first bad one is reported.
        addresses = [
            self._kernel_argument(name, shape, is_scalar, value)
            for name, shape, is_scalar, value in zip(self._names, self._shapes, self._is_scalar, tensors)
        ]
        for i, j in self._overlap_pairs:
            if (
                addresses[i] < addresses[j] + self._buffer_bytes[j]
                and addresses[j] < addresses[i] + self._buffer_bytes[i]
            ):
                raise ValueError(
                    f"Parameter '{self._names[i]}' overlaps parameter '{self._names[j]}' "
                    "with writable storage"
                )
        if self._is_matmul:
            if self._kernel(*addresses) != 0:
                raise MemoryError(
                    f"CPU matmul kernel '{self._config['kernel']}' could not allocate its packing workspace"
                )
        else:
            self._kernel(*addresses, self._n)
        if return_style:
            outputs = tuple(tensors[i] for i in self._return_indices)
            return outputs[0] if len(outputs) == 1 else outputs
        return None


def compile_program(
    program: _ir.Program,
    output_dir: str,
    *,
    target: sve_codegen.SVETargetConfig | None = None,
    dump_passes: bool | PassDumpLevel = False,
    lowered_program: _ir.Program | None = None,
) -> CPUCompiledProgram:
    """Compile a single InCore function for execution on the current CPU.

    Source-only cross compilation remains available through compile_to_files.
    A runtime callable is created only for a target the host can execute.
    """
    target = target or sve_codegen.SVETargetConfig.native()
    _check_execution_target(target)
    if len(program.functions) != 1:
        raise ValueError(f"CPU runtime requires one InCore entry function, got {len(program.functions)}")
    output_dir = os.path.abspath(output_dir)
    if lowered_program is None:
        lowered_program = sve_codegen.lower(
            program, dump_passes=dump_passes, passes_dump_dir=os.path.join(output_dir, "passes_dump")
        )
    files = sve_codegen.generate(lowered_program, target)
    for name, content in files.items():
        path = Path(output_dir) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    configs = [json.loads(content) for name, content in files.items() if name.endswith(".json")]
    kernel_config = configs[0]
    directory = Path(output_dir) / "kernels" / "sve"
    # dlopen caches by pathname. A fresh library path prevents recompilation
    # into an explicit output_dir from silently executing an older loaded .so.
    kernel_config["library"] = f"{kernel_config['kernel']}.{uuid.uuid4().hex}.so"
    # The kernel's own flags: the target's plus any its semantics require,
    # such as -ffp-contract=off when a product feeds an add.
    command = [
        target.compiler,
        *kernel_config["flags"],
        "-shared",
        "-fPIC",
        str(directory / kernel_config["source"]),
        "-o",
        str(directory / kernel_config["library"]),
        *kernel_config["link_flags"],
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=True)
    except FileNotFoundError as exc:
        raise RuntimeError(f"CPU compiler '{target.compiler}' was not found") from exc
    except subprocess.CalledProcessError as exc:
        hint = ""
        if "__arm_" in exc.stderr:
            hint = (
                "\nThe SME ABI support routines are missing: link compiler-rt as SVETargetConfig.sme() "
                "does (--rtlib=compiler-rt), or use a GCC 14 or later libgcc."
            )
        raise RuntimeError(f"CPU compilation failed ({exc.returncode}): {exc.stderr}{hint}") from exc
    (directory / "build.json").write_text(
        json.dumps({"command": command, "stdout": result.stdout, "stderr": result.stderr}, indent=2) + "\n"
    )
    return CPUCompiledProgram(program, output_dir, kernel_config, target)
