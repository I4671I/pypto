# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""C code generation for Kunpeng 920F SVE/SME from early Tile IR.

The CPU backend reuses the generic frontend passes and stops at early Tile IR
(``OptimizationStrategy.CPUSVE``). Each InCore function becomes one C kernel.
Element-wise and RowSum loops are auto-vectorized for SVE by the C compiler; a
single FP32 matrix multiplication uses SME outer products (``FMOPA``), a
register-blocked SVE ``FMLA`` kernel, or a portable fused multiply-add loop,
as ``SVETargetConfig.matmul_engine`` selects. See
``docs/en/dev/codegen/03-sve_codegen.md``.
"""

import json
import math
import os
import re
import struct
from dataclasses import dataclass, replace

from pypto.pypto_core import DataType
from pypto.pypto_core import ir as _ir_core
from pypto.pypto_core import passes as _passes

from .pass_manager import OptimizationStrategy, PassDumpLevel, PassManager

# Output layout mirrors the PTO backend's kernels/aiv/ directory.
SVE_KERNEL_DIR = "kernels/sve"

# Validated at import: a renamed operator fails here instead of silently
# matching nothing (see operator-identity rules).
_LOAD_OP = _ir_core.get_op("tile.load").name
_STORE_OP = _ir_core.get_op("tile.store").name
_RELU_OP = _ir_core.get_op("tile.relu").name
_ROW_SUM_OP = _ir_core.get_op("tile.row_sum").name
_CREATE_OP = _ir_core.get_op("tile.create").name
_MATMUL_OP = _ir_core.get_op("tile.matmul").name
_TRANSPOSE_VIEW_OP = _ir_core.get_op("tile.transpose_view").name
# Element-wise binary tile ops and their C operators. All supported dtypes are
# IEEE-754 floating point, where C's operators have the same per-element
# rounding as the tile op, so CPU results stay bit-exact against a float32
# reference.
_BINARY_C_OPERATORS: dict[str, str] = {
    _ir_core.get_op("tile.add").name: "+",
    _ir_core.get_op("tile.sub").name: "-",
    _ir_core.get_op("tile.mul").name: "*",
    _ir_core.get_op("tile.div").name: "/",
}
# Tile-by-scalar ops: tile.<op>s(tile, scalar) computes tile <op> scalar per
# element, with the scalar converted to the tile's fp32 element type.
_SCALAR_C_OPERATORS: dict[str, str] = {
    _ir_core.get_op("tile.adds").name: "+",
    _ir_core.get_op("tile.subs").name: "-",
    _ir_core.get_op("tile.muls").name: "*",
    _ir_core.get_op("tile.divs").name: "/",
}
# Every tile op rounds its result to fp32. A C compiler may otherwise contract
# a product feeding an add/sub into one FMA (Clang within an expression by
# default, GCC across statements), which skips the product's rounding.
# Ordinary simplifications can remove the ops between a product and an add
# (x / 1.0 and x - 0.0 fold to x; division by a power of two becomes a
# multiplication; ReLU becomes a select), so adjacency is not enough: a kernel
# is built with this flag when an add/sub (also by a scalar) or a RowSum
# accumulation has an operand containing a mul/div (also by a scalar) at any
# depth. Other kernels keep exactly the target's flags.
_NO_CONTRACT_FLAG = "-ffp-contract=off"
# Names a parameter must not take: C11 keywords, the GNU keywords asm and
# typeof (GCC and Clang default to a GNU dialect), C23 keywords, NULL, and the
# lowercase macros both compilers predefine for Linux targets in GNU modes (a
# parameter named 'linux' would expand to '1').
_C_RESERVED = frozenset(
    "auto break case char const continue default do double else enum extern float for goto if "
    "inline int long register restrict return short signed sizeof static struct switch typedef "
    "union unsigned void volatile while _Alignas _Alignof _Atomic _Bool _Complex _Generic "
    "_Imaginary _Noreturn _Static_assert _Thread_local asm typeof typeof_unqual alignas alignof "
    "bool constexpr false nullptr static_assert thread_local true NULL linux unix".split()
)
# tile.store kwargs whose value restates a plain overwrite; any other value of
# these, or any other kwarg, changes what the store writes or is Ascend-only.
_NEUTRAL_STORE_OPTIONS: dict[str, object] = {
    "atomic": _ir_core.AtomicType.None_,
    "st_phase": _ir_core.STPhase.Unspecified,
    "pre_relu": False,
}
# Name families a parameter must not take:
# - the <stdint.h> typedefs (int64_t, uint_fast8_t, intptr_t, ...);
# - its limit and constant macros (INT64_MAX, INT_LEAST8_MIN, UINTPTR_MAX,
#   UINT8_C, SIZE_MAX, PTRDIFF_MIN, WCHAR_MAX, ...), as listed by 'gcc -dM -E'
#   of the header on the target, plus the C23 width macros of the same
#   families (INT8_WIDTH, SIZE_WIDTH, ...). Matching the families exactly keeps
#   ordinary names such as INPUT_C, BATCH_MAX or SIZE_MIN verbatim;
# - names reserved to the implementation (a leading underscore followed by an
#   upper-case letter or a second underscore).
# Nothing here matches a letter-initial name ending in '_<digits>', which is
# what _rename_parameter relies on.
_C_RESERVED_RE = re.compile(
    r"u?int(_least|_fast)?\d+_t|u?int(ptr|max)_t"
    r"|U?INT(\d+|_LEAST\d+|_FAST\d+|PTR|MAX)_(MIN|MAX|C|WIDTH)"
    r"|(PTRDIFF|SIG_ATOMIC|WCHAR|WINT)_(MIN|MAX|WIDTH)|SIZE_(MAX|WIDTH)"
    r"|_[A-Z_].*"
)

# -msve-vector-bits accepts the power-of-two SVE lengths only.
_SVE_VECTOR_BITS = (128, 256, 512, 1024, 2048)

# Matmul engines; see _MatmulEmitter. All three compute every output element as
# the same K-ordered chain of fused multiply-adds starting from +0.0, so they
# give identical results (NaN payloads aside) and the portable one is a
# reference for the others. "auto" keeps the historical choice: SME when the
# target enables it, portable otherwise.
MATMUL_ENGINE_AUTO = "auto"
MATMUL_ENGINE_SME = "sme"
MATMUL_ENGINE_SVE = "sve"
MATMUL_ENGINE_PORTABLE = "portable"
_MATMUL_ENGINES = (MATMUL_ENGINE_AUTO, MATMUL_ENGINE_SME, MATMUL_ENGINE_SVE, MATMUL_ENGINE_PORTABLE)
# SVE engine register block: rows of A per packed panel and per block of C.
# With two vectors of columns that is 16 accumulators; one K step adds two
# replicated A quadwords (FMLA by element takes its indexed operand from
# z0-z7) and two B vectors, 20 of the 32 Z registers, so a 4-step unrolled
# round still fits without spills. The code assumes exactly 8: two LD1RQW per
# K step, and the ZIP + ST4W transpose that packs A.
_SVE_MATMUL_ROWS = 8
# K steps per SVE block. One K block of a packed B panel (2T columns, 16 KiB
# at 256 bits, 32 KiB at 512) stays in a 64 KiB L1 while the A panels of a row
# block pass it; one of A (8 rows, 8 KiB) streams from L2.
_SVE_MATMUL_K_BLOCK = 256
# A row panels per SVE row block: 16 x 8 KiB of packed A per K block, which
# stays in L2 while every B panel of the K block passes it. Not tuned.
_SVE_MATMUL_ROW_PANELS = 16
# FP32 lanes of the widest SVE vector (2048 bits). A packed SVE B panel is two
# vectors wide, so it pads N by at most 2 * 64 - 1 columns.
_MAX_SVE_FP32_LANES = 2048 // 32
# Largest SVE packing workspace kept on the entry's stack rather than in the
# cached heap block. For a matmul this small, taking and returning the cached
# block (two atomic exchanges and a call to free) costs about as much as the
# packing. 32 KiB is a small part of a thread stack (8 MiB by default with
# glibc, 128 KiB with musl).
_SVE_MATMUL_STACK_BYTES = 32 * 1024
# The largest SME streaming vector is 2048 bits, 64 FP32 lanes. A packed row
# panel spans two ZA tiles, so it never has more rows than this bound.
_MAX_SME_PANEL_ROWS = 2 * 2048 // 32
# Byte counts the generated kernels compute in uint64_t arithmetic must stay
# far below 2**64; this also keeps every element offset a valid int64.
_MAX_MATMUL_BYTES = 2**62
# K steps per SME block. One K block of a packed panel, 2T rows (A) or columns
# (B) by this many K steps, is 32 KiB at SVL 512. The A and B panels in use
# (64 KiB) fit in L2 but not in the 32 KiB L1D of the SME cores tested so far;
# the value is not tuned. After each K block the routine stores C, and the next
# block loads it back into ZA.
_SME_MATMUL_K_BLOCK = 256
# A row panels per SME row block: at SVL 512, 4 x 32 KiB of packed A per K
# block, which stays in L2 while every B panel of the K block passes it.
_SME_MATMUL_ROW_PANELS = 4

# Names the kernel body itself uses; parameters must not shadow them.
_LOOP_INDEX = "i"
_LOOP_BOUND = "n"
_BLOCK_BASE = "block"
_RELU_HELPER = "pypto_cpu_relu"
# Element index placeholder for RowSum operands, which are emitted once per
# loop with a different index expression. '<' cannot occur in identifiers or
# numeric literals, so only row loads produce this text.
_ROW_INDEX = "<row index>"
_SSA_SUFFIX_RE = re.compile(r"__ssa_v\d+$")
_NON_IDENTIFIER_RE = re.compile(r"\W")


@dataclass(frozen=True)
class SVETargetConfig:
    """Compiler target for generated SVE kernels.

    Attributes:
        vector_bits: Fixed SVE vector length, passed as ``-msve-vector-bits``.
            The default 512 follows the project target configuration; verify
            the actual thread length on the target machine. A fixed-length
            binary is only correct when the executing thread runs at exactly
            that length (``prctl(PR_SVE_SET_VL)`` can lower it). ``None`` emits
            vector-length-agnostic code.
        compiler: C compiler driver recorded in the build config.
        march: ``-march`` value. It must enable SVE, and SME when
            ``streaming`` is set. With ``matmul_engine="auto"``, a matmul
            kernel uses SME outer products when it includes ``+sme`` and a
            portable FMA loop otherwise.
        opt_level: Optimization flag.
        interleave: Emit ``interleave(enable)`` in the loop pragma. Disabled by
            default: the SVE predicated loop already covers the tail without a
            scalar epilogue, and interleaving changes the code the vectorizer
            picks for it.
        streaming: Mark kernels ``__arm_streaming`` so the compiler brackets
            them with ``smstart``/``smstop``. This is the SME hook for future
            matrix kernels; element-wise kernels run in non-streaming mode.
        loop_block_size: Optional fixed-trip-count inner loop, followed by a
            runtime-bounded tail. Zero keeps the original single loop.
        restrict_writes: Qualify writable pointers with C ``restrict``. Enable
            only when callers guarantee disjoint writable buffers, as the CPU
            callable does. Read-only inputs may still alias each other.
        prefetch_distance: Optional lookahead in FP32 elements for read-only
            load windows. Requires loop blocking; zero disables prefetching.
        row_sum_accumulators: Independent partial sums for RowSum, combined
            by a balanced tree. One selects ordered sequential accumulation.
        row_sum_acc_dtype: Internal RowSum accumulator precision. Defaults to
            float64 for accuracy; input and output tensors remain float32.
        link_flags: Extra driver flags placed after the source when the CPU
            runtime links the shared library, e.g. ``--rtlib=compiler-rt``.
        matmul_engine: Kernel for an FP32 matmul. ``"auto"`` (default) picks
            ``"sme"`` when ``march`` enables SME and ``"portable"`` otherwise.
            ``"sve"`` selects register-blocked SVE FMLA code, which needs a
            ``march`` that names SVE; with ``vector_bits=None`` one build
            serves every SVE vector length, e.g. 256-bit Kunpeng 920F and
            512-bit LSKP cores. ``"sme"`` needs an SME-enabled ``march``;
            ``"portable"`` builds for any target. Element-wise and RowSum
            kernels ignore this setting.
    """

    vector_bits: int | None = 512
    compiler: str = "clang"
    march: str = "armv8.2-a+sve"
    opt_level: str = "-O3"
    interleave: bool = False
    streaming: bool = False
    loop_block_size: int = 0
    restrict_writes: bool = False
    prefetch_distance: int = 0
    row_sum_accumulators: int = 64
    row_sum_acc_dtype: str = "float64"
    link_flags: tuple[str, ...] = ()
    matmul_engine: str = MATMUL_ENGINE_AUTO

    @classmethod
    def native(cls) -> "SVETargetConfig":
        """Build for the current CPU, including hosts without SVE."""
        return cls(compiler="cc", march="native", vector_bits=None)

    @classmethod
    def sme(cls, compiler: str = "clang") -> "SVETargetConfig":
        """Build SME matmul kernels for Linux hosts with SME FP32 outer products.

        The kernels use the Arm C Language Extensions for SME (``arm_sme.h``,
        ``__arm_locally_streaming``, ``__arm_new("za")``), which need Clang 18
        or later (BiSheng Clang 19 on Kunpeng). The compiler calls the SME
        ABI support routines ``__arm_tpidr2_save`` and ``__arm_get_current_vg``;
        a libgcc older than GCC 14 lacks them, so the library links Clang's
        ``compiler-rt``, and ``-z defs`` reports a missing routine at build
        time instead of at ``dlopen``. Non-streaming code keeps the baseline
        ISA (no ``+sve``), and the streaming vector length is read at run
        time, so one build serves every SVL.

        Args:
            compiler: Clang driver, e.g. the BiSheng ``clang`` path

        Returns:
            A vector-length-agnostic ``armv8.2-a+sme`` target
        """
        return cls(
            compiler=compiler,
            march="armv8.2-a+sme",
            vector_bits=None,
            link_flags=("--rtlib=compiler-rt", "-Wl,-z,defs"),
        )

    @property
    def uses_sme(self) -> bool:
        """Whether ``march`` leaves SME enabled.

        ``+sme`` and the extensions named after it (``+sme2``, ``+sme-f64f64``)
        or after streaming SVE (``+ssve-fp8fma``) enable SME. Modifiers apply
        left to right, as in GCC and Clang: ``+nosme`` cancels every earlier SME
        extension, while ``+nosme2`` drops only SME2 and leaves the base SME it
        implied. Disabling one of SME's own prerequisites (``+nobf16`` in Clang)
        is not modelled; the executable presets never do it.
        """
        enabled: set[str] = set()
        for modifier in self.march.split("+")[1:]:
            if modifier == "nosme":
                enabled.clear()
            elif modifier.startswith(("nosme", "nossve-")):
                enabled.discard(modifier[2:])
            elif modifier.startswith(("sme", "ssve-")):
                enabled.update(("sme", modifier))
        return "sme" in enabled

    @property
    def uses_sve(self) -> bool:
        """Whether ``march`` names non-streaming SVE.

        An Armv9-A base implies SVE (through SVE2); otherwise ``+sve`` or an
        extension named after it (``+sve2``, ``+sve2-aes``) enables it.
        Modifiers apply left to right: ``+nosve`` cancels every earlier SVE
        extension, while ``+nosve2`` keeps the base SVE. Extensions that imply
        SVE without naming it (``+f32mm``) and ``march="native"`` are not
        modelled, so code that needs SVE must name it; neither is a later
        ``+nofp`` or ``+nosimd``, which would also disable SVE.
        """
        base, *modifiers = self.march.split("+")
        enabled: set[str] = {"sve"} if base.startswith("armv9") else set()
        for modifier in modifiers:
            if modifier == "nosve":
                enabled.clear()
            elif modifier.startswith("nosve"):
                enabled.discard(modifier[2:])
            elif modifier.startswith("sve"):
                enabled.update(("sve", modifier))
        return "sve" in enabled

    def __post_init__(self) -> None:
        # Exact type checks, like the fields below: a list would make the frozen config unhashable.
        if type(self.link_flags) is not tuple or any(type(flag) is not str for flag in self.link_flags):
            raise ValueError(f"link_flags must be a tuple of strings, got {self.link_flags!r}")
        count = self.row_sum_accumulators
        if self.row_sum_acc_dtype not in ("float32", "float64"):
            raise ValueError("row_sum_acc_dtype must be 'float32' or 'float64'")
        if type(count) is not int or count < 1 or count > 256 or count & (count - 1):
            raise ValueError(f"row_sum_accumulators must be a power of two from 1 through 256, got {count!r}")
        if type(self.prefetch_distance) is not int or not 0 <= self.prefetch_distance <= 2**63 - 1:
            raise ValueError(f"prefetch_distance must be a nonnegative int64, got {self.prefetch_distance!r}")
        if self.prefetch_distance and not self.loop_block_size:
            raise ValueError("prefetch_distance requires a nonzero loop_block_size")
        if type(self.loop_block_size) is not int or self.loop_block_size not in (
            0,
            16,
            32,
            64,
            128,
            256,
            512,
            1024,
        ):
            raise ValueError(
                "loop_block_size must be zero or a power of two from 16 through 1024, "
                f"got {self.loop_block_size}"
            )
        if type(self.restrict_writes) is not bool:
            raise ValueError(f"restrict_writes must be bool, got {self.restrict_writes!r}")
        if self.vector_bits is not None and self.vector_bits not in _SVE_VECTOR_BITS:
            raise ValueError(f"vector_bits must be one of {_SVE_VECTOR_BITS} or None, got {self.vector_bits}")
        if self.streaming and not self.uses_sme:
            raise ValueError(
                f"streaming kernels need an SME-enabled march such as 'armv9-a+sme', got '{self.march}'"
            )
        if type(self.matmul_engine) is not str or self.matmul_engine not in _MATMUL_ENGINES:
            raise ValueError(f"matmul_engine must be one of {_MATMUL_ENGINES}, got {self.matmul_engine!r}")
        if self.matmul_engine == MATMUL_ENGINE_SME and not self.uses_sme:
            raise ValueError(
                f"matmul_engine='sme' needs an SME-enabled march such as 'armv8.2-a+sme', got '{self.march}'"
            )
        if self.matmul_engine == MATMUL_ENGINE_SVE and not self.uses_sve:
            raise ValueError(
                "matmul_engine='sve' needs a march that names SVE, such as 'armv8.2-a+sve', "
                f"got '{self.march}'"
            )

    @property
    def resolved_matmul_engine(self) -> str:
        """The matmul engine this target builds: ``matmul_engine`` with "auto" resolved."""
        if self.matmul_engine != MATMUL_ENGINE_AUTO:
            return self.matmul_engine
        return MATMUL_ENGINE_SME if self.uses_sme else MATMUL_ENGINE_PORTABLE

    def compile_flags(self) -> list[str]:
        """Return the compiler flags that select this target."""
        flags = [self.opt_level, f"-march={self.march}"]
        if self.vector_bits is not None:
            flags.append(f"-msve-vector-bits={self.vector_bits}")
        return flags


@dataclass(frozen=True)
class _TileElement:
    """C expression for element ``i`` of a tile.

    Attributes:
        expr: Expression over the loop index, e.g. ``a[i + 16]``.
        extent: Number of elements in the 1-D tile.
        compound: True when ``expr`` is a binary expression, which needs
            parentheses when nested inside another operator.
        multiplies: True when ``expr`` contains a multiplication or division
            at any depth; an add over it can be contracted into an FMA.
    """

    expr: str
    extent: int
    compound: bool = False
    multiplies: bool = False

    def as_operand(self) -> str:
        return f"({self.expr})" if self.compound else self.expr


def _rename_parameter(base: str, used: set[str]) -> str:
    """Return ``base`` as a C parameter name distinct from ``used`` and reserved names.

    A free, unreserved ``base`` that starts with a letter or underscore is
    kept verbatim, so existing kernels keep their signatures. (IR name hints
    are not guaranteed to be identifiers, so one may start with a digit.)
    Otherwise the result is ``<stem>_<k>`` for the smallest
    free k, where the stem is ``base`` without leading underscores, prefixed
    with ``arg_`` when that leaves nothing or a leading digit. A stem that
    starts with a letter followed by '_<digits>' is never a keyword and never
    matches _C_RESERVED_RE, so the search ends once k passes len(used).
    """
    if (
        not base[0].isdigit()
        and base not in used
        and base not in _C_RESERVED
        and not _C_RESERVED_RE.fullmatch(base)
    ):
        return base
    stem = base.lstrip("_")
    if not stem or stem[0].isdigit():
        stem = f"arg_{stem}" if stem else "arg"
    suffix = 1
    while f"{stem}_{suffix}" in used:
        suffix += 1
    return f"{stem}_{suffix}"


def _fp32_literal(value: float, what: str) -> str:
    """Return an exact C literal for ``value`` rounded to fp32.

    IR float constants hold a double (0.1 arrives as 0.1000000000000000055...).
    The tile op uses the constant at the tile's fp32 precision, so round once
    here and print the fp32 value in hexadecimal, which C reads back exactly.

    Raises:
        ValueError: If the value is not finite, or overflows fp32
    """
    if not math.isfinite(value):
        raise ValueError(f"{what} {value} is not finite; non-finite scalar constants are not supported yet")
    try:
        (rounded,) = struct.unpack("f", struct.pack("f", value))
    except OverflowError as exc:
        raise ValueError(f"{what} {value} overflows fp32") from exc
    # Native-order packing may round an out-of-range double to infinity
    # instead of raising, so check the fp32 value as well.
    if not math.isfinite(rounded):
        raise ValueError(f"{what} {value} overflows fp32")
    literal = f"{rounded.hex()}f"
    # Parenthesize negative literals so 'x - -1' never prints as 'x --1'.
    return f"({literal})" if literal.startswith("-") else literal


def _const_int_list(expr: _ir_core.Expr, what: str, func_name: str) -> list[int]:
    """Read a MakeTuple of ConstInt (static offsets / shapes) as Python ints."""
    if not isinstance(expr, _ir_core.MakeTuple):
        raise ValueError(f"SVE codegen in '{func_name}': {what} must be a static tuple, got {expr}")
    values: list[int] = []
    for element in expr.elements:
        if not isinstance(element, _ir_core.ConstInt):
            raise ValueError(
                f"SVE codegen in '{func_name}': dynamic {what} {expr} is not supported yet; use static sizes"
            )
        values.append(element.value)
    return values


def _static_extent(shape: list[_ir_core.Expr], what: str, func_name: str) -> int:
    """Return the length of a 1-D static shape."""
    if len(shape) != 1:
        raise ValueError(
            f"SVE codegen in '{func_name}': only 1-D data is supported, {what} has rank {len(shape)}"
        )
    if not isinstance(shape[0], _ir_core.ConstInt):
        raise ValueError(
            f"SVE codegen in '{func_name}': {what} has dynamic length {shape[0]}; use a static shape"
        )
    return shape[0].value


class _KernelEmitter:
    """Translate one InCore function of early Tile IR into a C kernel.

    The body must be straight-line ``tile.load`` / element-wise arithmetic,
    tile-by-scalar arithmetic or ReLU / ``tile.store`` followed by a return,
    which is exactly what ``ConvertTensorToTileOps`` produces for element-wise
    tensor code. All tiles share one 1-D extent, so the body fuses into a
    single loop over ``i < n``: each tile becomes a C expression of ``i`` and
    each store becomes one assignment. Inlining is valid because tiles are SSA
    values and every supported op is pure; a load from a tensor that an earlier
    store wrote is rejected, because the fused loop would read it before the
    store finished. A tile holds its window as it was at the load, while the
    fused loop interleaves the kernel's stores with its reads, so a load from
    a writable (Out/InOut) parameter is copied into a per-iteration local
    before any store to that tensor, and a store window that starts inside a
    loaded window of the same tensor, ahead of it, is rejected (see
    :meth:`_check_store_after_loads`). FP32 scalar parameters become C
    ``float`` arguments passed by value, and scalar constants become exact
    fp32 literals.
    """

    def __init__(self, func: _ir_core.Function, target: SVETargetConfig):
        self._func = func
        self._target = target
        # Keyed by Var.unique_id: name hints are cosmetic and may repeat.
        self._param_names: dict[int, str] = {}
        self._param_directions: dict[int, _ir_core.ParamDirection] = {}
        # Scalar parameter id -> C name. Scalars have no shape, extent or alias.
        self._scalar_names: dict[int, str] = {}
        self._tiles: dict[int, _TileElement] = {}
        # Tensor var id -> id of the parameter whose memory it names. Each
        # parameter maps to itself; the tensor a tile.store returns maps to the
        # parameter it wrote, so a later store or the return can name it.
        self._tensor_aliases: dict[int, int] = {}
        self._param_extents: dict[int, int] = {}
        self._param_shapes: dict[int, list[int]] = {}
        # Store offsets per output parameter; all windows share self._extent.
        self._store_offsets: dict[str, list[int]] = {}
        # Loads from writable parameters: C name -> {load offset: name of the
        # per-iteration local holding the loaded element}. See _emit_load.
        self._writable_loads: dict[str, dict[int, str]] = {}
        # C identifiers already taken by parameters, reserved names and
        # locals; filled by _bind_params so locals never shadow a parameter.
        self._used_names: set[str] = set()
        self._assignments: list[str] = []
        self._extent: int | None = None
        self._returns: list[int] = []
        self._uses_relu = False
        # Set when an add/sub or accumulation consumes an operand that
        # multiplies; see _NO_CONTRACT_FLAG.
        self._contractible = False
        self._prefetch_sources: set[tuple[str, int]] = set()

    def _error(self, message: str) -> ValueError:
        return ValueError(f"SVE codegen in '{self._func.name}': {message}")

    # ------------------------------------------------------------------ params

    def _parameter_shape(self, param_type: _ir_core.TensorType, name: str) -> list[int]:
        return [_static_extent(list(param_type.shape), f"parameter '{name}'", self._func.name)]

    def _reserved_identifiers(self) -> set[str]:
        return {_LOOP_INDEX, _LOOP_BOUND, _RELU_HELPER, *_C_RESERVED}

    def _bind_params(self) -> list[str]:
        """Map tensor parameters to unique C identifiers and return the C parameter list."""
        used = self._reserved_identifiers()
        if self._target.prefetch_distance:
            used.add("__builtin_prefetch")
        if self._target.loop_block_size:
            used.add(_BLOCK_BASE)
        c_params: list[str] = []
        for param, direction in zip(self._func.params, self._func.param_directions):
            param_type = param.type
            if not isinstance(param_type, (_ir_core.TensorType, _ir_core.ScalarType)):
                raise self._error(
                    f"parameter '{param.name_hint}' has type {param_type}; "
                    "only tensors and scalars are supported"
                )
            if param_type.dtype != DataType.FP32:
                raise self._error(
                    f"parameter '{param.name_hint}' has dtype {param_type.dtype.to_string()}; "
                    "only fp32 is supported"
                )
            name = _rename_parameter(
                _NON_IDENTIFIER_RE.sub("_", _SSA_SUFFIX_RE.sub("", param.name_hint)) or "arg", used
            )
            used.add(name)
            self._param_names[param.unique_id] = name
            self._param_directions[param.unique_id] = direction
            if isinstance(param_type, _ir_core.ScalarType):
                # A scalar is a value, so an Out/InOut scalar has no storage
                # the kernel could write back to.
                if direction != _ir_core.ParamDirection.In:
                    raise self._error(f"scalar parameter '{param.name_hint}' must be an input")
                self._scalar_names[param.unique_id] = name
                c_params.append(f"float {name}")
                continue
            shape = self._parameter_shape(param_type, param.name_hint)
            self._check_dense_layout(param.name_hint, param_type)
            self._param_shapes[param.unique_id] = shape
            self._param_extents[param.unique_id] = shape[-1]  # vectors or one-row matrices
            self._tensor_aliases[param.unique_id] = param.unique_id
            qualifier = (
                "restrict "
                if self._target.restrict_writes and direction != _ir_core.ParamDirection.In
                else ""
            )
            c_params.append(f"{param_type.dtype.to_c_type_string()}* {qualifier}{name}")
        self._used_names = used
        return c_params

    def _check_dense_layout(self, name: str, param_type: _ir_core.TensorType) -> None:
        """Reject tensor views that the generated C would address incorrectly.

        Every kernel indexes a tensor parameter as a dense row-major array of
        its full static shape. A DN (column-major) or strided view keeps the
        elements elsewhere, and a valid_shape smaller than the shape limits
        what may be read, so accepting either would silently read or write
        the wrong elements. A view that restates the default (ND, the
        row-major strides or none, the full valid shape or none) is accepted.
        """
        view = param_type.tensor_view
        if view is None:
            return
        dims = [d.value for d in param_type.shape if isinstance(d, _ir_core.ConstInt)]
        strides = [s.value if isinstance(s, _ir_core.ConstInt) else None for s in view.stride]
        valid = [v.value if isinstance(v, _ir_core.ConstInt) else None for v in view.valid_shape]
        # An axis of extent 1 is never stepped along, so its stride cannot
        # change which elements are addressed ([1, 16] with strides [32, 1] is
        # still the dense row 0..15).
        row_major = [math.prod(dims[i + 1 :]) for i in range(len(dims))]
        misplaced = bool(strides) and (
            len(strides) != len(dims)
            or any(size > 1 and stride != dense for size, stride, dense in zip(dims, strides, row_major))
        )
        if view.layout != _ir_core.TensorLayout.ND or misplaced or (valid and valid != dims):
            raise self._error(
                f"parameter '{name}' has type {param_type}; CPU kernels need dense row-major tensors "
                "(layout ND, row-major strides, valid_shape equal to the shape)"
            )

    def _check_plain_store(self, call: _ir_core.Call) -> None:
        """Reject tile.store forms that do more than overwrite the destination window.

        The kernels write each stored element with a plain assignment, so a
        store option that changes the written value (pre_relu, pre_quant) or
        combines it with the old contents (atomic add) would silently lose
        its meaning. Ascend-only synchronization options are rejected too,
        since such a kernel was not written for the CPU.
        """
        # FlattenTileNdTo2D passes an ND partition shape as a fourth argument.
        if len(call.args) != 3:
            raise self._error("tile.store with an ND partition shape is not supported; store a 2-D tile")
        for key, value in call.kwargs.items():
            # Explicit defaults (a plain overwrite, no unit-flag phase, no ReLU)
            # restate what the kernel does anyway.
            if key in _NEUTRAL_STORE_OPTIONS and value == _NEUTRAL_STORE_OPTIONS[key]:
                continue
            raise self._error(
                f"tile.store option {key}={value!r} is not supported: CPU kernels overwrite the "
                "destination with the stored tile"
            )

    def _param_operand(self, expr: _ir_core.Expr, role: str) -> tuple[int, str, int]:
        """Return (parameter id, C name, extent) of the parameter a tensor operand names."""
        if not isinstance(expr, _ir_core.Var) or expr.unique_id not in self._tensor_aliases:
            raise self._error(f"{role} must be a function parameter, got {expr}")
        param_id = self._tensor_aliases[expr.unique_id]
        return param_id, self._param_names[param_id], self._param_extents[param_id]

    # --------------------------------------------------------------- body ops

    def _use_extent(self, extent: int) -> None:
        if self._extent is None:
            self._extent = extent
        elif extent != self._extent:
            raise self._error(f"all tiles must have the same length, got {self._extent} and {extent}")

    def _tile_operand(self, expr: _ir_core.Expr) -> _TileElement:
        if not isinstance(expr, _ir_core.Var) or expr.unique_id not in self._tiles:
            raise self._error(f"expected a tile produced earlier in the function, got {expr}")
        return self._tiles[expr.unique_id]

    def _scalar_operand(self, expr: _ir_core.Expr, op_name: str) -> str:
        """Return the C expression of an fp32 scalar parameter or constant."""
        if isinstance(expr, _ir_core.Var) and expr.unique_id in self._scalar_names:
            return self._scalar_names[expr.unique_id]
        if isinstance(expr, _ir_core.ConstFloat) and expr.dtype == DataType.FP32:
            try:
                return _fp32_literal(expr.value, f"{op_name} constant")
            except ValueError as exc:
                raise self._error(str(exc)) from exc
        raise self._error(
            f"{op_name} scalar must be an fp32 scalar parameter or fp32 constant, got {expr}; "
            "computed scalar expressions are not supported yet"
        )

    @staticmethod
    def _element(base: str, offset: int) -> str:
        return f"{base}[{_LOOP_INDEX} + {offset}]" if offset else f"{base}[{_LOOP_INDEX}]"

    def _emit_load(self, var: _ir_core.Var, call: _ir_core.Call) -> None:
        # tile.load(tensor, offsets, shapes, valid_shapes)
        tensor, offsets, shapes, valid_shapes = call.args
        param_id, name, tensor_extent = self._param_operand(tensor, "tile.load source")
        if name in self._store_offsets:
            raise self._error(
                f"tile.load reads '{name}' after a tile.store wrote it; the fused loop cannot order that"
            )
        (offset,) = _const_int_list(offsets, "tile.load offset", self._func.name)
        (extent,) = _const_int_list(shapes, "tile.load shape", self._func.name)
        if _const_int_list(valid_shapes, "tile.load valid shape", self._func.name) != [extent]:
            raise self._error("partially valid tiles are not supported yet; load full tiles")
        if offset < 0 or offset + extent > tensor_extent:
            raise self._error(
                f"tile.load window [{offset}, {offset + extent}) exceeds '{name}' of length {tensor_extent}"
            )
        self._use_extent(extent)
        if self._param_directions[param_id] == _ir_core.ParamDirection.In:
            # The kernel never writes an input, so reading it in place at
            # every use sees the loaded value.
            self._tiles[var.unique_id] = _TileElement(self._element(name, offset), extent)
            self._prefetch_sources.add((name, offset))
            return
        # A writable parameter may be stored to later in the same iteration
        # (always at the same element when the offsets are equal). Read the
        # element once, into a local declared where the load stands. That is
        # before any store to this tensor, since a load after a store to it is
        # rejected above; stores to other tensors made earlier cannot change
        # it, because writable parameters must not overlap. Every use then sees
        # the loaded value. Stores to other elements of this window, made by
        # other iterations, are checked by _check_store_after_loads.
        locals_by_offset = self._writable_loads.setdefault(name, {})
        if offset not in locals_by_offset:
            local = _rename_parameter(f"{name}_in", self._used_names)
            self._used_names.add(local)
            locals_by_offset[offset] = local
            self._assignments.append(f"const float {local} = {self._element(name, offset)};")
        self._tiles[var.unique_id] = _TileElement(locals_by_offset[offset], extent)

    def _check_store_after_loads(self, name: str, offset: int) -> None:
        """Reject a store that overwrites part of a loaded window before the loop reads it.

        Iteration ``i`` reads element ``i + load_offset`` of each loaded window
        and then writes element ``i + offset`` of the stored one. For a store
        ``d = offset - load_offset`` elements ahead of a load of the same
        tensor, element ``i + offset`` is loaded by the later iteration
        ``i + d``, which would read the stored value where the tile holds the
        old one (``c[i + 1] = c[i] + c[i]`` turns ``[1, 3, 5]`` into
        ``[1, 2, 4]`` instead of ``[1, 2, 6]``). A store at the load's offset
        reads each element before writing it in the same iteration, a store
        behind the load writes elements earlier iterations already read, and
        windows ``extent`` or more apart never meet, so those are accepted.
        """
        assert self._extent is not None  # a store follows the load that set it
        for load_offset in self._writable_loads.get(name, {}):
            ahead = offset - load_offset
            if 0 < ahead < self._extent:
                raise self._error(
                    f"tile.store window at offset {offset} of '{name}' starts {ahead} element(s) after "
                    f"a tile.load window of the same tensor at offset {load_offset}; the fused loop "
                    "would overwrite elements before later iterations load them. Store at the load's "
                    f"offset, before it, or at least {self._extent} elements after it"
                )

    def _emit_store(self, var: _ir_core.Var, call: _ir_core.Call) -> None:
        # tile.store(tile, offsets, output_tensor) -> the updated output tensor
        self._check_plain_store(call)
        tile, offsets, tensor = call.args
        value = self._tile_operand(tile)
        param_id, name, tensor_extent = self._param_operand(tensor, "tile.store destination")
        if self._param_directions[param_id] == _ir_core.ParamDirection.In:
            raise self._error(f"tile.store writes '{name}', which is an input parameter; declare it pl.Out")
        (offset,) = _const_int_list(offsets, "tile.store offset", self._func.name)
        if offset < 0 or offset + value.extent > tensor_extent:
            raise self._error(
                f"tile.store window [{offset}, {offset + value.extent}) exceeds '{name}' "
                f"of length {tensor_extent}"
            )
        self._check_store_after_loads(name, offset)
        # Fusing reorders stores across iterations: with windows [0, 16) and
        # [8, 24), iteration i + 8 rewrites element i + 8 with the first tile
        # after iteration i stored the second one there. Equal offsets keep
        # program order within each iteration; disjoint windows never meet.
        for previous in self._store_offsets.setdefault(name, []):
            if previous != offset and abs(previous - offset) < value.extent:
                raise self._error(
                    f"tile.store windows at offsets {previous} and {offset} of '{name}' overlap; "
                    "the fused loop cannot keep their order"
                )
        self._store_offsets[name].append(offset)
        self._tensor_aliases[var.unique_id] = param_id
        self._assignments.append(f"{self._element(name, offset)} = {value.expr};")

    def _combine(self, var: _ir_core.Var, c_operator: str, operands: list[_TileElement], rhs: str) -> None:
        """Record ``operands[0] c_operator rhs`` as the C expression of tile ``var``.

        ``operands`` are the tile operands (one for a scalar op, whose ``rhs``
        is the scalar; two for a binary op, where ``rhs`` is the second).
        """
        multiplies = any(operand.multiplies for operand in operands)
        if c_operator in "+-" and multiplies:
            self._contractible = True
        self._tiles[var.unique_id] = _TileElement(
            f"{operands[0].as_operand()} {c_operator} {rhs}",
            operands[0].extent,
            compound=True,
            multiplies=multiplies or c_operator in "*/",
        )

    def _emit_binary(self, var: _ir_core.Var, call: _ir_core.Call, c_operator: str) -> None:
        lhs, rhs = (self._tile_operand(arg) for arg in call.args)
        if lhs.extent != rhs.extent:
            raise self._error(f"{call.op.name} operands have lengths {lhs.extent} and {rhs.extent}")
        self._combine(var, c_operator, [lhs, rhs], rhs.as_operand())

    def _emit_scalar_binary(self, var: _ir_core.Var, call: _ir_core.Call, c_operator: str) -> None:
        tile, scalar = call.args
        value = self._tile_operand(tile)
        self._combine(var, c_operator, [value], self._scalar_operand(scalar, call.op.name))

    def _emit_relu(self, var: _ir_core.Var, call: _ir_core.Call) -> None:
        (operand,) = call.args
        value = self._tile_operand(operand)
        self._uses_relu = True
        # Passing by value avoids duplicating a compound operand's evaluation.
        # The comparison in the helper preserves NaNs and the sign of zero;
        # max-number intrinsics/fmaxf would incorrectly turn a NaN into zero.
        self._tiles[var.unique_id] = _TileElement(
            f"{_RELU_HELPER}({value.expr})", value.extent, multiplies=value.multiplies
        )

    def _emit_elementwise(self, var: _ir_core.Var, call: _ir_core.Call) -> bool:
        """Lower a pure element-wise tile op; return False for any other op."""
        op_name = call.op.name
        if op_name in _BINARY_C_OPERATORS:
            self._emit_binary(var, call, _BINARY_C_OPERATORS[op_name])
        elif op_name in _SCALAR_C_OPERATORS:
            self._emit_scalar_binary(var, call, _SCALAR_C_OPERATORS[op_name])
        elif op_name == _RELU_OP:
            self._emit_relu(var, call)
        else:
            return False
        return True

    def _emit_assign(self, stmt: _ir_core.AssignStmt) -> None:
        call = stmt.value
        if not isinstance(call, _ir_core.Call):
            raise self._error(f"unsupported assignment to '{stmt.var.name_hint}': {call}")
        op_name = call.op.name
        if op_name == _LOAD_OP:
            self._emit_load(stmt.var, call)
        elif op_name == _STORE_OP:
            self._emit_store(stmt.var, call)
        elif not self._emit_elementwise(stmt.var, call):
            raise self._error(f"operator {op_name} is not supported yet")

    def _check_return(self, stmt: _ir_core.ReturnStmt) -> None:
        # Outputs are written in place, so a return only has to name them.
        for value in stmt.value:
            if not isinstance(value, _ir_core.Var) or value.unique_id not in self._tensor_aliases:
                raise self._error(f"return value {value} is not an output tensor")
            self._returns.append(self._tensor_aliases[value.unique_id])

    def _visit_body(self) -> None:
        body = self._func.body
        stmts = list(body) if isinstance(body, _ir_core.SeqStmts) else [body]
        for stmt in stmts:
            if isinstance(stmt, _ir_core.AssignStmt):
                self._emit_assign(stmt)
            elif isinstance(stmt, _ir_core.ReturnStmt):
                self._check_return(stmt)
            else:
                raise self._error(
                    f"{type(stmt).__name__} is not supported yet; only straight-line tile code is"
                )
        # Snapshot locals of writable loads are assignments too; count stores.
        if not self._store_offsets:
            raise self._error("the function stores no tile, so there is nothing to generate")

    # ------------------------------------------------------------------ output

    @property
    def symbol(self) -> str:
        return f"{self._func.name}_kernel"

    def emit(self) -> str:
        """Return the C source of the kernel."""
        c_params = self._bind_params()
        self._visit_body()
        assert self._extent is not None  # a stored tile was required by _visit_body
        interleave = "enable" if self._target.interleave else "disable"
        attributes = " __arm_streaming" if self._target.streaming else ""
        lines = [
            f"// Generated by pypto.ir.sve_codegen from InCore function '{self._func.name}'.",
            f"// Processes elements [0, {_LOOP_BOUND}); "
            f"callers pass {_LOOP_BOUND} <= {self._extent}, the tile length.",
            *self._prelude(),
        ]
        lines.append(f"void {self.symbol}({', '.join([*c_params, f'int64_t {_LOOP_BOUND}'])}){attributes} {{")
        first_index = "0"
        block_size = self._target.loop_block_size
        if block_size and self._extent >= block_size:
            # Keep the original index in every expression so shifted windows,
            # compound ops and multiple stores use the same lowering rules.
            # n - block avoids overflow in the outer loop condition. The final
            # loop handles all lengths, including direct calls with partial n.
            lines += [
                f"    int64_t {_BLOCK_BASE} = 0;",
                f"    for (; {_LOOP_BOUND} - {_BLOCK_BASE} >= {block_size}; "
                f"{_BLOCK_BASE} += {block_size}) {{",
            ]
            distance = self._target.prefetch_distance
            if distance and self._prefetch_sources:
                # Form every hinted pointer within its validated load window,
                # even though a prefetch is non-faulting on common CPUs. The
                # strict comparison excludes one-past-end. Deduplicate windows
                # and hint only read-only inputs; writable arguments are skipped.
                lines.append(f"        if ({_LOOP_BOUND} - {_BLOCK_BASE} > {distance}) {{")
                for name, offset in sorted(self._prefetch_sources):
                    pointer = f"{name} + {_BLOCK_BASE} + {distance}"
                    if offset:
                        pointer += f" + {offset}"
                    lines.append(f"            __builtin_prefetch({pointer}, 0, 3);")
                lines.append("        }")
            lines += [
                f"        #pragma clang loop vectorize(enable) interleave({interleave})",
                f"        for (int64_t {_LOOP_INDEX} = {_BLOCK_BASE}; "
                f"{_LOOP_INDEX} < {_BLOCK_BASE} + {block_size}; {_LOOP_INDEX}++) {{",
                *(f"            {assignment}" for assignment in self._assignments),
                "        }",
                "    }",
            ]
            first_index = _BLOCK_BASE
        lines += [
            f"    #pragma clang loop vectorize(enable) interleave({interleave})",
            f"    for (int64_t {_LOOP_INDEX} = {first_index}; "
            f"{_LOOP_INDEX} < {_LOOP_BOUND}; {_LOOP_INDEX}++) {{",
            *(f"        {assignment}" for assignment in self._assignments),
            "    }",
            "}",
        ]
        return "\n".join(lines) + "\n"

    def _prelude(self) -> list[str]:
        """Return the shared lines between the header comment and the kernel."""
        lines: list[str] = []
        if self._contractible:
            lines.append(
                f"// Build with {_NO_CONTRACT_FLAG}: every tile op rounds to fp32, so no FMA fusion."
            )
        lines += ["#include <stdint.h>", ""]
        if self._uses_relu:
            lines += [
                f"static inline float {_RELU_HELPER}(float value) {{",
                "    return value < 0.0f ? 0.0f : value;",
                "}",
                "",
            ]
        return lines

    def compile_flags(self) -> list[str]:
        """Return the target flags plus any this kernel needs. Call after :meth:`emit`."""
        return [*self._target.compile_flags(), *([_NO_CONTRACT_FLAG] if self._contractible else [])]

    def _param_records(self) -> list[dict[str, object]]:
        """Describe every parameter in call order. Call after :meth:`_bind_params`.

        Each record has ``kind``: ``"tensor"`` (passed as a pointer) or
        ``"scalar"`` (an fp32 value with shape ``[]``).
        """
        params: list[dict[str, object]] = []
        for param, direction in zip(self._func.params, self._func.param_directions):
            param_type = param.type
            assert isinstance(param_type, (_ir_core.TensorType, _ir_core.ScalarType))  # see _bind_params
            is_scalar = param.unique_id in self._scalar_names
            params.append(
                {
                    "name": self._param_names[param.unique_id],
                    "direction": direction.name,
                    "dtype": param_type.dtype.to_string(),
                    "shape": [] if is_scalar else self._param_shapes[param.unique_id],
                    "kind": "scalar" if is_scalar else "tensor",
                }
            )
        return params

    def _return_indices(self) -> list[int]:
        """Return the parameter index each IR return value aliases, in return order."""
        return [
            next(i for i, p in enumerate(self._func.params) if p.unique_id == param_id)
            for param_id in self._returns
        ]

    def build_config(self) -> dict[str, object]:
        """Describe how to compile and call the kernel. Call after :meth:`emit`."""
        return {
            "kernel": self._func.name,
            "symbol": self.symbol,
            "source": f"{self._func.name}.c",
            "params": self._param_records(),
            "n": self._extent,
            "compiler": self._target.compiler,
            "flags": self.compile_flags(),
            "link_flags": list(self._target.link_flags),
            "streaming": self._target.streaming,
            "loop_block_size": self._target.loop_block_size,
            "restrict_writes": self._target.restrict_writes,
            "prefetch_distance": self._target.prefetch_distance,
            "return_indices": self._return_indices(),
        }


class _RowSumEmitter(_KernelEmitter):
    """Lower a single-row reduction: element-wise prologue, one row_sum, one store.

    The body loads full ``[1, N]`` rows of read-only inputs at offset
    ``[0, 0]``, may combine them with the element-wise ops of
    :class:`_KernelEmitter` (``tile.mul`` of two rows gives a dot product),
    reduces one tile with ``tile.row_sum`` into a same-shape ``tile.create``
    scratch, and stores the ``[1, 1]`` result. The prologue fuses into the
    reduction loop, so no intermediate row is materialized. This path
    deliberately does not flatten arbitrary 2-D tensor programs. The scratch
    tile is a typed, same-shape allocation in the IR; the CPU owns its
    reduction temporaries and never reads the uninitialized scratch value.
    """

    def _reserved_identifiers(self) -> set[str]:
        return super()._reserved_identifiers() | {"partial", "lane", "sum"}

    def _row_shape(self, shape: list[_ir_core.Expr], what: str) -> list[int]:
        if len(shape) != 2 or any(not isinstance(x, _ir_core.ConstInt) for x in shape):
            raise self._error(f"RowSum requires a static [1, N] shape for {what}")
        sizes = [x.value for x in shape if isinstance(x, _ir_core.ConstInt)]
        if sizes[0] != 1 or sizes[1] <= 0:
            raise self._error(f"RowSum requires a nonempty single row [1, N] for {what}, got {sizes}")
        return sizes

    def _parameter_shape(self, param_type: _ir_core.TensorType, name: str) -> list[int]:
        return self._row_shape(list(param_type.shape), f"parameter '{name}'")

    def _emit_row_load(self, var: _ir_core.Var, call: _ir_core.Call) -> None:
        tensor, offsets, sizes, valid = call.args
        if (
            not isinstance(tensor, _ir_core.Var)
            or tensor.unique_id not in self._param_shapes
            or self._param_directions[tensor.unique_id] != _ir_core.ParamDirection.In
        ):
            raise self._error("RowSum must load its read-only input tensors directly")
        shape = self._param_shapes[tensor.unique_id]
        if (
            _const_int_list(offsets, "RowSum load offsets", self._func.name) != [0, 0]
            or _const_int_list(sizes, "RowSum load shape", self._func.name) != shape
            or _const_int_list(valid, "RowSum valid shape", self._func.name) != shape
        ):
            raise self._error("RowSum requires a full input row at offset [0, 0]")
        self._use_extent(shape[1])
        # Index placeholder: emit() substitutes the loop's index expression.
        name = self._param_names[tensor.unique_id]
        self._tiles[var.unique_id] = _TileElement(f"{name}[{_ROW_INDEX}]", shape[1])

    def _check_row_scratch(self, var: _ir_core.Var) -> int:
        """Validate an FP32 [1, N] scratch tile and return its width N."""
        tile_type = var.type
        if not isinstance(tile_type, _ir_core.TileType) or tile_type.dtype != DataType.FP32:
            raise self._error("RowSum scratch must be a same-shape FP32 tile.create")
        return self._row_shape(list(tile_type.shape), "scratch")[1]

    def _parse_reduction(self) -> tuple[_TileElement, str]:
        """Validate the body and return the summed element and the output name.

        Statement order follows the SSA body: loads and element-wise ops in any
        order, one scratch create before the row_sum, then the store of the
        reduced value and a final return. The reduced ``[1, 1]`` tile and the
        scratch are never entered in ``self._tiles``, so the element-wise ops
        cannot consume them.
        """
        outputs = [
            p
            for p, d in zip(self._func.params, self._func.param_directions)
            if d != _ir_core.ParamDirection.In
        ]
        if len(outputs) != 1 or self._param_directions[outputs[0].unique_id] != _ir_core.ParamDirection.Out:
            raise self._error("RowSum requires read-only inputs and exactly one Out tensor")
        destination = outputs[0]
        if self._param_shapes[destination.unique_id] != [1, 1]:
            raise self._error("RowSum output must have shape [1, 1]")
        scratch: _ir_core.Var | None = None
        scratch_width = 0
        operand: _TileElement | None = None
        reduced_id: int | None = None
        stored = returned = False
        body = self._func.body
        statements = list(body) if isinstance(body, _ir_core.SeqStmts) else [body]
        for stmt in statements:
            if returned:
                raise self._error("RowSum return must be the final statement")
            if isinstance(stmt, _ir_core.ReturnStmt):
                self._check_return(stmt)
                returned = True
                continue
            if not isinstance(stmt, _ir_core.AssignStmt) or not isinstance(stmt.value, _ir_core.Call):
                raise self._error(
                    "RowSum supports only full-row loads, element-wise ops, a scratch create, "
                    "one sum, and one store"
                )
            call, var = stmt.value, stmt.var
            name = call.op.name
            if reduced_id is not None and name != _STORE_OP:
                raise self._error(f"RowSum does not support operator {name} after the row_sum")
            if name == _LOAD_OP:
                self._emit_row_load(var, call)
            elif name == _CREATE_OP and scratch is None:
                scratch_width = self._check_row_scratch(var)
                scratch = var
            elif name == _ROW_SUM_OP and reduced_id is None:
                operand = self._check_row_sum(call, scratch, scratch_width)
                reduced_id = var.unique_id
            elif name == _STORE_OP and not stored and reduced_id is not None:
                self._check_reduced_store(call, reduced_id, destination)
                self._tensor_aliases[var.unique_id] = destination.unique_id
                stored = True
            elif name in (_LOAD_OP, _CREATE_OP, _ROW_SUM_OP, _STORE_OP) or not self._emit_elementwise(
                var, call
            ):
                raise self._error(f"RowSum does not support surrounding operator {name} or repeated stages")
        if operand is None or not stored or not returned or self._returns != [destination.unique_id]:
            raise self._error("RowSum requires one complete load/create/sum/store returning its output")
        self._check_reduction_inputs(destination, operand.extent)
        return operand, self._param_names[destination.unique_id]

    def _check_row_sum(
        self, call: _ir_core.Call, scratch: _ir_core.Var | None, scratch_width: int
    ) -> _TileElement:
        """Validate a tile.row_sum against the created scratch and return its summed element."""
        value, scratch_arg = call.args
        if (
            scratch is None
            or not isinstance(scratch_arg, _ir_core.Var)
            or scratch_arg.unique_id != scratch.unique_id
        ):
            raise self._error("RowSum requires its created scratch tile as the second operand")
        operand = self._tile_operand(value)
        if scratch_width != operand.extent:
            raise self._error("RowSum scratch must be a same-shape FP32 tile.create")
        # The accumulation is an add: with an fp32 accumulator,
        # 'partial += a * b' may fuse into one FMA.
        self._contractible = self._contractible or operand.multiplies
        return operand

    def _check_reduced_store(self, call: _ir_core.Call, reduced_id: int, destination: _ir_core.Var) -> None:
        """Require the store to write the reduced value to the output at offset [0, 0]."""
        self._check_plain_store(call)
        value, offsets, tensor = call.args
        if (
            not isinstance(value, _ir_core.Var)
            or value.unique_id != reduced_id
            or not isinstance(tensor, _ir_core.Var)
            or tensor.unique_id != destination.unique_id
            or _const_int_list(offsets, "RowSum store offsets", self._func.name) != [0, 0]
        ):
            raise self._error("RowSum must store its reduced value to output offset [0, 0]")

    def _check_reduction_inputs(self, destination: _ir_core.Var, extent: int) -> None:
        """Require every input to have the reduced shape [1, extent].

        n bounds every input prefix, so all inputs share the reduced width,
        including inputs the body never loads.
        """
        for param_id, shape in self._param_shapes.items():
            if param_id != destination.unique_id and shape != [1, extent]:
                raise self._error(
                    f"RowSum input '{self._param_names[param_id]}' has shape {shape}; "
                    f"all inputs must have the reduced shape [1, {extent}]"
                )

    def emit(self) -> str:
        if self._target.streaming:
            raise self._error("RowSum currently supports only non-streaming CPU kernels")
        if self._target.loop_block_size or self._target.prefetch_distance:
            raise self._error("RowSum does not yet support element-wise blocking/prefetch options")
        params = self._bind_params()
        operand, destination = self._parse_reduction()
        assert self._extent is not None  # set by the loads the operand came from

        def element(index: str) -> str:
            return operand.expr.replace(_ROW_INDEX, index)

        count = self._target.row_sum_accumulators
        self._partial_count = count if self._extent >= count else 1
        count = self._partial_count
        accumulator_type = "float" if self._target.row_sum_acc_dtype == "float32" else "double"
        lines = [
            f"// Generated by pypto.ir.sve_codegen from RowSum '{self._func.name}'.",
            f"// Sums input prefix [0, n), 0 <= n <= {self._extent}; writes one FP32 result.",
            *self._prelude(),
            f"void {self.symbol}({', '.join([*params, 'int64_t n'])}) {{",
        ]
        # The element expression is evaluated in fp32, exactly as the prologue
        # tile ops round, and only then widened into the accumulator.
        if count == 1:
            lines += [
                f"    {accumulator_type} sum = 0.0;",
                "    for (int64_t i = 0; i < n; i++) {",
                f"        sum += {element('i')};",
                "    }",
            ]
        else:
            # Each lane retains input order. Reassociation happens explicitly
            # across independent lanes, never through a global fast-math flag.
            lines += [
                f"    {accumulator_type} partial[{count}] = {{0.0}};",
                "    int64_t i = 0;",
                f"    for (; n - i >= {count}; i += {count}) {{",
                "        #pragma clang loop vectorize(enable) interleave(disable)",
                f"        for (int64_t lane = 0; lane < {count}; lane++) {{",
                f"            partial[lane] += {element('i + lane')};",
                "        }",
                "    }",
                "    for (; i < n; i++) {",
                f"        partial[i % {count}] += {element('i')};",
                "    }",
            ]
            terms = [f"partial[{i}]" for i in range(count)]
            while len(terms) > 1:
                terms = [f"({terms[i]} + {terms[i + 1]})" for i in range(0, len(terms), 2)]
            lines.append(f"    {accumulator_type} sum = {terms[0]};")
        lines += [f"    {destination}[0] = sum;", "}"]
        return "\n".join(lines) + "\n"

    def build_config(self) -> dict[str, object]:
        config = super().build_config()
        config.update(
            operation="row_sum",
            row_sum_accumulators=self._partial_count,
            row_sum_acc_dtype=self._target.row_sum_acc_dtype,
        )
        return config


@dataclass(frozen=True)
class _MatrixWindow:
    """A static rectangle of a contiguous row-major 2-D tensor parameter.

    Attributes:
        param_id: ``unique_id`` of the parameter that holds the matrix
        name: C name of that parameter
        row: First row of the window in the parameter
        col: First column of the window in the parameter
        rows: Number of rows in the window (positive)
        cols: Number of columns in the window (positive)
        leading_dim: Elements between consecutive rows: the parameter's column
            count, since CPU tensors are contiguous
    """

    param_id: int
    name: str
    row: int
    col: int
    rows: int
    cols: int
    leading_dim: int

    @property
    def base(self) -> int:
        """Element offset of the window origin from the start of the parameter."""
        return self.row * self.leading_dim + self.col

    def describe(self) -> str:
        return f"{self.name}[{self.row}:{self.row + self.rows}, {self.col}:{self.col + self.cols}]"

    def pointer(self, name: str | None = None) -> str:
        """Return a C pointer expression to the window origin, based on ``name``."""
        name = name or self.name
        return f"{name} + {self.base}" if self.base else name

    def record(self) -> dict[str, object]:
        return {"param": self.name, "offset": [self.row, self.col], "shape": [self.rows, self.cols]}


def _sve_stack_floats(m: int, k: int, n: int) -> int | None:
    """Floats of an SVE packing workspace for any vector length, or None past _SVE_MATMUL_STACK_BYTES.

    A is padded to whole panels of _SVE_MATMUL_ROWS rows, B to whole panels of
    two vectors, at most 2 * _MAX_SVE_FP32_LANES - 1 extra columns.
    """
    padded_rows = (m + _SVE_MATMUL_ROWS - 1) // _SVE_MATMUL_ROWS * _SVE_MATMUL_ROWS
    floats = (padded_rows + n + 2 * _MAX_SVE_FP32_LANES - 1) * k
    return floats if floats * 4 <= _SVE_MATMUL_STACK_BYTES else None


# Identifiers the matmul kernel bodies declare or call. A parameter with one of
# these names would shadow it inside the entry function, so it is renamed.
_MATMUL_IDENTIFIERS = frozenset("i j q panel padded_rows ap a_row a_iq b_row c_row svcntsw fmaf".split())
# Compiler options that fix the SVE or streaming vector length.
_VECTOR_WIDTH_FLAGS = ("-msve-vector-bits", "-msve-streaming-vector-bits")
# Object-like macros that the matmul kernels' extra headers define: <math.h>
# (portable engine), <stdlib.h> (SME and SVE engines) and <arm_sme.h>, as listed by
# 'cc -dM -E' with glibc for GCC 10 and Clang 19, plus the C23 additions to
# glibc's <math.h> (FP_INT_*, FP_LLOGB*, SNAN*) that compilers defaulting to
# C23 expose, less the names _C_RESERVED and _C_RESERVED_RE already cover. A
# parameter named NAN or EXIT_SUCCESS would be macro-expanded into something
# that is not a declarator, so it is renamed. Other C libraries may define
# more (MinGW's SVID DOMAIN, for instance); they are not CPU runtime targets.
_MATMUL_HEADER_MACROS = frozenset(
    "FP_FAST_FMA FP_FAST_FMAF FP_ILOGB0 FP_ILOGBNAN FP_INFINITE FP_NAN FP_NORMAL FP_SUBNORMAL FP_ZERO "
    "HUGE_VAL HUGE_VALF HUGE_VALL INFINITY NAN MATH_ERREXCEPT MATH_ERRNO math_errhandling "
    "FP_INT_UPWARD FP_INT_DOWNWARD FP_INT_TOWARDZERO FP_INT_TONEARESTFROMZERO FP_INT_TONEAREST "
    "FP_LLOGB0 FP_LLOGBNAN SNAN SNANF SNANL "
    "M_1_PI M_2_PI M_2_SQRTPI M_E M_LN10 M_LN2 M_LOG10E M_LOG2E M_PI M_PI_2 M_PI_4 M_SQRT1_2 M_SQRT2 "
    "BIG_ENDIAN BYTE_ORDER LITTLE_ENDIAN PDP_ENDIAN EXIT_FAILURE EXIT_SUCCESS FD_SETSIZE NFDBITS "
    "MB_CUR_MAX RAND_MAX WCONTINUED WEXITED WNOHANG WNOWAIT WSTOPPED WUNTRACED "
    "svcvtnt_bf16_f32_x svcvtnt_bf16_x svcvtnt_f16_f32_x svcvtnt_f16_x svcvtnt_f32_f64_x svcvtnt_f32_x "
    "svcvtxnt_f32_f64_x svcvtxnt_f32_x".split()
)


class _MatmulEmitter(_KernelEmitter):
    """Lower one FP32 ``tile.matmul`` of two loaded windows to a C kernel.

    The body must be what ``ConvertTensorToTileOps`` produces for ``pl.matmul``
    (or the equivalent explicit ``pl.load`` / ``pl.matmul`` / ``pl.store``
    code): ``tile.load`` of two read-only 2-D parameters, one ``tile.matmul``
    of those tiles, one ``tile.store`` of the product into a writable
    parameter, and a return of the stored tensor. Loads may be padded
    (``shape`` larger than ``valid_shape``, as Ascend's Mat and Acc boxes are)
    and may start at any static offset; only the valid rectangles are read,
    multiplied and written. Transposed views, accumulating matmuls, element-wise
    prologues and epilogues are rejected.

    ``tile.matmul`` accumulates FP32 products from zero along K. Every engine
    evaluates each output element as ``acc = fmaf(a[i][q], b[q][j], acc)`` for
    ``q = 0 .. K-1`` from ``acc = +0.0``: FMOPA updates each ZA element with
    one fused multiply-add per outer product, SVE FMLA does the same per
    vector lane, and the portable loop calls ``fmaf`` explicitly, so the
    engines agree bit for bit and no ``-ffp-contract`` setting can change
    them. NaN results are the one exception: FMOPA writes the default NaN,
    whereas ``fmaf`` and FMLA under Linux's default FPCR.DN=0 propagate an
    input NaN's payload and sign. When more than one operand is NaN, which
    one propagates depends on operand order, which the compiler may choose
    (multiplication commutes), so the SVE and portable engines may differ
    there too. The default NaN is 0x7fc00000 under Linux's default FPCR.AH=0; a FEAT_AFP
    core running with FPCR.AH=1 sets its sign bit. Measured on an LSKP SME
    core, subnormal, signed-zero, overflow and invalid-operation results of
    the SME and portable engines agree bit for bit.

    The C entry ``int <func>_kernel(<tensor pointers in parameter order>)``
    returns 0, or 1 when the SME or SVE engine cannot allocate its packing
    workspace (a small SVE workspace is on the stack and cannot fail).
    Inputs may alias each other; the output must not overlap either input,
    since it is written while they are read.
    """

    def __init__(self, func: _ir_core.Function, target: SVETargetConfig):
        super().__init__(func, target)
        self._engine = target.resolved_matmul_engine
        # Loaded tile var id -> the parameter window it holds.
        self._windows: dict[int, _MatrixWindow] = {}
        # Loaded tile var ids the matmul consumes.
        self._used_tiles: set[int] = set()
        self._operands: tuple[_MatrixWindow, _MatrixWindow, _MatrixWindow] | None = None

    def _helper_symbol(self, role: str) -> str:
        """File-scope name of one of the engine's helpers, e.g. ``mm_sme_tiles`` or ``mm_sve_pack_b``."""
        return f"{self._func.name}_{self._engine}_{role}"

    @property
    def _tiles_symbol(self) -> str:
        return self._helper_symbol("tiles")

    @property
    def _pack_symbol(self) -> str:
        return self._helper_symbol("pack_a")

    def _reserved_identifiers(self) -> set[str]:
        # The packing engines' entries declare padded_cols and call the
        # workspace helpers (and the SVE entry svcntw and its B packer). The
        # helpers' own calls (aligned_alloc, free), their locals and the cache
        # variable live outside the entry, where a parameter name cannot hide
        # them.
        engine_names: frozenset[str] = frozenset()
        if self._engine in (MATMUL_ENGINE_SME, MATMUL_ENGINE_SVE):
            _cache, take, give = self._workspace_symbols
            engine_names = frozenset(["padded_cols", take, give, self._tiles_symbol, self._pack_symbol])
        if self._engine == MATMUL_ENGINE_SVE:
            engine_names |= {"svcntw", self._helper_symbol("pack_b")}
        return {*_MATMUL_IDENTIFIERS, *engine_names, *_MATMUL_HEADER_MACROS, *_C_RESERVED}

    def _parameter_shape(self, param_type: _ir_core.TensorType, name: str) -> list[int]:
        dims = list(param_type.shape)
        if len(dims) != 2 or not all(isinstance(d, _ir_core.ConstInt) for d in dims):
            raise self._error(f"matmul parameter '{name}' must be a static 2-D matrix, got shape {dims}")
        shape = [d.value for d in dims if isinstance(d, _ir_core.ConstInt)]
        if min(shape) <= 0 or math.prod(shape) * 4 >= _MAX_MATMUL_BYTES:
            raise self._error(f"matmul parameter '{name}' has unsupported shape {shape}")
        return shape

    def _static_pair(self, expr: _ir_core.Expr, what: str) -> tuple[int, int]:
        values = _const_int_list(expr, what, self._func.name)
        if len(values) != 2:
            raise self._error(f"{what} must have two dimensions, got {values}")
        return values[0], values[1]

    # ------------------------------------------------------------- matching

    def _valid_pair(self, var: _ir_core.Var, what: str) -> tuple[int, int]:
        """Return the static 2-D valid shape of a tile-typed result."""
        tile_type = var.type
        if not isinstance(tile_type, _ir_core.TileType):
            raise self._error(f"{what} must be a tile, got {tile_type}")
        valid = tile_type.get_effective_tile_view().valid_shape
        values = [v.value for v in valid if isinstance(v, _ir_core.ConstInt)]
        if len(valid) != 2 or len(values) != 2:
            raise self._error(f"{what} must have a static 2-D valid shape, got {[str(v) for v in valid]}")
        return values[0], values[1]

    def _load_window(self, var: _ir_core.Var, call: _ir_core.Call) -> None:
        # tile.load(tensor, offsets, shapes, valid_shapes); shapes may be padded.
        tensor, offsets, _shapes, _valid_shapes = call.args
        if not isinstance(tensor, _ir_core.Var) or tensor.unique_id not in self._param_shapes:
            raise self._error(f"matmul operands must be loaded from tensor parameters, got {tensor}")
        name = self._param_names[tensor.unique_id]
        if self._param_directions[tensor.unique_id] != _ir_core.ParamDirection.In:
            raise self._error(
                f"matmul operand '{name}' must be a read-only input: the kernel writes its output "
                "while it still reads the operands"
            )
        row, col = self._static_pair(offsets, "tile.load offset")
        # Type inference intersects the requested valid_shapes argument with
        # the source's valid region, so the result type holds the rectangle
        # the product may use.
        rows, cols = self._valid_pair(var, "tile.load result")
        window = _MatrixWindow(
            tensor.unique_id, name, row, col, rows, cols, self._param_shapes[tensor.unique_id][1]
        )
        self._check_window(window, "tile.load")
        self._windows[var.unique_id] = window

    def _check_window(self, window: _MatrixWindow, op: str) -> None:
        tensor_rows, tensor_cols = self._param_shapes[window.param_id]
        if window.rows <= 0 or window.cols <= 0:
            raise self._error(f"{op} window {window.describe()} is empty")
        if (
            window.row < 0
            or window.col < 0
            or window.row + window.rows > tensor_rows
            or window.col + window.cols > tensor_cols
        ):
            raise self._error(
                f"{op} window {window.describe()} exceeds '{window.name}' "
                f"of shape {[tensor_rows, tensor_cols]}"
            )

    def _operand(self, expr: _ir_core.Expr, side: str) -> _MatrixWindow:
        if not isinstance(expr, _ir_core.Var) or expr.unique_id not in self._windows:
            raise self._error(f"the {side} matmul operand must be a tile loaded from a parameter, got {expr}")
        self._used_tiles.add(expr.unique_id)
        return self._windows[expr.unique_id]

    def _check_matmul(self, var: _ir_core.Var, call: _ir_core.Call) -> tuple[_MatrixWindow, _MatrixWindow]:
        lhs_expr, rhs_expr = call.args
        lhs, rhs = self._operand(lhs_expr, "left"), self._operand(rhs_expr, "right")
        # The product sums over the left operand's valid K. The right operand's
        # valid K only has to cover it (tile.matmul allows a wider one), so the
        # kernel reads its first K rows.
        if lhs.cols > rhs.rows:
            raise self._error(
                f"matmul right operand {rhs.describe()} has {rhs.rows} valid rows, fewer than the "
                f"{lhs.cols} columns of {lhs.describe()}"
            )
        rhs = replace(rhs, rows=lhs.cols)
        result_type = var.type
        if not isinstance(result_type, _ir_core.TileType) or result_type.dtype != DataType.FP32:
            raise self._error(f"matmul must produce an FP32 tile, got {result_type}")
        product = self._valid_pair(var, "tile.matmul result")
        if product != (lhs.rows, rhs.cols):
            raise self._error(
                f"Internal error: tile.matmul result valid shape {list(product)} is not "
                f"[{lhs.rows}, {rhs.cols}] for {lhs.describe()} @ {rhs.describe()}"
            )
        return lhs, rhs

    def _check_store(
        self, var: _ir_core.Var, call: _ir_core.Call, product_id: int, rows: int, cols: int
    ) -> _MatrixWindow:
        # tile.store(tile, offsets, output_tensor) -> the updated output tensor
        self._check_plain_store(call)
        value, offsets, tensor = call.args
        if not isinstance(value, _ir_core.Var) or value.unique_id != product_id:
            raise self._error("a matmul kernel may store only the matmul product")
        if not isinstance(tensor, _ir_core.Var) or tensor.unique_id not in self._param_shapes:
            raise self._error(f"tile.store destination must be a tensor parameter, got {tensor}")
        name = self._param_names[tensor.unique_id]
        if self._param_directions[tensor.unique_id] == _ir_core.ParamDirection.In:
            raise self._error(f"tile.store writes '{name}', which is an input parameter; declare it pl.Out")
        row, col = self._static_pair(offsets, "tile.store offset")
        window = _MatrixWindow(
            tensor.unique_id, name, row, col, rows, cols, self._param_shapes[tensor.unique_id][1]
        )
        self._check_window(window, "tile.store")
        self._tensor_aliases[var.unique_id] = tensor.unique_id
        return window

    def _parse(self) -> tuple[_MatrixWindow, _MatrixWindow, _MatrixWindow]:
        """Match load/load/matmul/store/return and return the (A, B, C) windows."""
        product_id: int | None = None
        operands: tuple[_MatrixWindow, _MatrixWindow] | None = None
        out: _MatrixWindow | None = None
        returned = False
        body = self._func.body
        for stmt in list(body) if isinstance(body, _ir_core.SeqStmts) else [body]:
            if returned:
                raise self._error("the return must be the last statement of a matmul kernel")
            if isinstance(stmt, _ir_core.ReturnStmt):
                self._check_return(stmt)
                returned = True
                continue
            if not isinstance(stmt, _ir_core.AssignStmt) or not isinstance(stmt.value, _ir_core.Call):
                raise self._error(f"{type(stmt).__name__} is not supported in a matmul kernel")
            var, call = stmt.var, stmt.value
            name = call.op.name
            if name == _LOAD_OP and product_id is None:
                self._load_window(var, call)
            elif name == _MATMUL_OP and product_id is None:
                operands = self._check_matmul(var, call)
                product_id = var.unique_id
            elif name == _STORE_OP and product_id is not None and out is None and operands is not None:
                out = self._check_store(var, call, product_id, operands[0].rows, operands[1].cols)
            elif name == _TRANSPOSE_VIEW_OP:
                raise self._error(
                    "transposed matmul operands (a_trans/b_trans) are not supported yet; "
                    "pass row-major [M, K] and [K, N] matrices"
                )
            else:
                raise self._error(
                    f"operator {name} is not supported here: a matmul kernel loads its two operands, "
                    "multiplies them once and stores the product once"
                )
        if operands is None or out is None or not returned:
            raise self._error("a matmul kernel needs one tile.matmul whose product is stored and returned")
        if not self._used_tiles.issuperset(self._windows):
            raise self._error("every tile a matmul kernel loads must be a matmul operand")
        # The callable allocates omitted outputs and returns the IR's return
        # aliases, so returning any other tensor would hand back the wrong data.
        if self._returns != [out.param_id]:
            raise self._error(
                f"a matmul kernel must return exactly the tensor its tile.store writes ('{out.name}')"
            )
        return operands[0], operands[1], out

    # ------------------------------------------------------------------ output

    def emit(self) -> str:
        if self._target.streaming:
            raise self._error("matmul kernels enter streaming mode internally; use streaming=False")
        if self._target.loop_block_size or self._target.prefetch_distance:
            raise self._error("matmul does not support the element-wise blocking/prefetch options")
        # Clang applies -msve-vector-bits to streaming functions too, so the
        # streaming routines could assume that length while the entry sizes the
        # workspace for the streaming length the CPU reports; nothing ties the
        # two together.
        # link_flags reach the same compiler invocation, so they must not fix
        # the length either; "=scalable" restates Clang's agnostic default.
        width_flags = [
            flag
            for flag in self._target.link_flags
            if flag.startswith(_VECTOR_WIDTH_FLAGS) and flag.partition("=")[2] != "scalable"
        ]
        if self._engine == MATMUL_ENGINE_SME and (self._target.vector_bits is not None or width_flags):
            raise self._error(
                "SME matmul needs a vector-length-agnostic target (vector_bits=None and no "
                f"-msve-*vector-bits link flag, got {width_flags}): a fixed length would also fix "
                "the streaming vector length the kernel assumes"
            )
        self._bind_params()
        if self._scalar_names:
            raise self._error("matmul kernels take tensor parameters only")
        self._operands = self._parse()
        lhs, rhs, out = self._operands
        m, n, k = lhs.rows, rhs.cols, lhs.cols
        # The SME and SVE workspaces hold A and B padded to whole row and column
        # panels: at most _MAX_SME_PANEL_ROWS (SME) or 8 and 2 * 64 (SVE at
        # 2048 bits) extra rows and columns.
        if (m + n + 2 * _MAX_SME_PANEL_ROWS) * k * 4 >= _MAX_MATMUL_BYTES:
            raise self._error(f"matmul of {m}x{k} and {k}x{n} is too large")
        params = ", ".join(
            f"{'const ' if direction == _ir_core.ParamDirection.In else ''}float* restrict "
            f"{self._param_names[param.unique_id]}"
            for param, direction in zip(self._func.params, self._func.param_directions)
        )
        # Only the SME entry and an SVE entry with a heap workspace allocate,
        # so only they can fail.
        if self._engine == MATMUL_ENGINE_SVE and _sve_stack_floats(lhs.rows, lhs.cols, rhs.cols) is not None:
            status = "// Returns 0; its packing workspace is on the stack."
        elif self._engine in (MATMUL_ENGINE_SME, MATMUL_ENGINE_SVE):
            status = "// Returns 0, or 1 when the workspace cannot be allocated."
        else:
            status = "// Returns 0; it allocates nothing."
        lines = [
            f"// Generated by pypto.ir.sve_codegen from InCore function '{self._func.name}' "
            f"(matmul, {self._engine} engine).",
            f"// {out.describe()} = {lhs.describe()} @ {rhs.describe()} in FP32. Each output element is",
            "// the K-ordered chain of fused multiply-adds from +0.0. The output must not overlap",
            "// either input.",
            status,
        ]
        if self._engine == MATMUL_ENGINE_SME:
            lines += self._sme_kernel(params, lhs, rhs, out)
        elif self._engine == MATMUL_ENGINE_SVE:
            lines += self._sve_kernel(params, lhs, rhs, out)
        else:
            lines += self._portable_kernel(params, lhs, rhs, out)
        return "\n".join(lines) + "\n"

    def _portable_kernel(
        self, params: str, lhs: _MatrixWindow, rhs: _MatrixWindow, out: _MatrixWindow
    ) -> list[str]:
        """Return a row-by-row FMA loop that the C compiler vectorizes along N.

        Iterating q outside j keeps each output element's K order while the
        inner loop streams one row of B; explicit fmaf fixes the rounding.
        """
        m, n, k = lhs.rows, rhs.cols, lhs.cols
        interleave = "enable" if self._target.interleave else "disable"
        return [
            "#include <math.h>",
            "#include <stdint.h>",
            "",
            f"int {self.symbol}({params}) {{",
            f"    for (int64_t i = 0; i < {m}; i++) {{",
            f"        float* c_row = {out.pointer()} + i * {out.leading_dim};",
            f"        const float* a_row = {lhs.pointer()} + i * {lhs.leading_dim};",
            f"        for (int64_t j = 0; j < {n}; j++) {{",
            "            c_row[j] = 0.0f;",
            "        }",
            f"        for (int64_t q = 0; q < {k}; q++) {{",
            "            const float a_iq = a_row[q];",
            f"            const float* b_row = {rhs.pointer()} + q * {rhs.leading_dim};",
            f"            #pragma clang loop vectorize(enable) interleave({interleave})",
            f"            for (int64_t j = 0; j < {n}; j++) {{",
            "                c_row[j] = fmaf(a_iq, b_row[j], c_row[j]);",
            "            }",
            "        }",
            "    }",
            "    return 0;",
            "}",
        ]

    def _sve_kernel(
        self, params: str, lhs: _MatrixWindow, rhs: _MatrixWindow, out: _MatrixWindow
    ) -> list[str]:
        """Return a packing entry plus routines that pack A and B and multiply with SVE FMLA.

        Let T = ``svcntw()``, the FP32 lanes of one SVE vector, read at run
        time, so with ``vector_bits=None`` one build serves every vector
        length, and R = _SVE_MATMUL_ROWS. The output is computed in blocks of R
        rows by 2T columns, whose 2R accumulators stay in Z registers for a
        whole K block.

        Packing. Read in place, the R rows of A are R separate streams and
        consecutive K steps of a B panel are a row stride apart (4 KiB at
        N = 1024); the kernel that read them so reached 32-38 GFLOPS at
        1000^3-1024^3 on the 920F, against 83 for the FMLA probe. So both
        operands are first copied into a workspace, which makes every load of
        the multiply loop contiguous. A comes first, as K-major panels of R
        rows, ap[i0 * K + q * R + r] = A[i0 + r][q], zero past M, transposed in
        registers T K steps at a time (see the comments in the generated
        routine). B follows as K-major panels of 2T columns,
        bp[j0 * K + q * 2T + c] = B[q][j0 + c], zero past N, copied by vectors.
        A workspace that fits _SVE_MATMUL_STACK_BYTES at the widest vector
        length (see _sve_stack_floats) is an array on the entry's stack; a
        larger one is the cached heap block of _workspace_helpers.

        Multiply. Per K step the block loads the R values A[i .. i + R)[q] as
        two LD1RQW (four rows each, repeated in every 128-bit segment) and two
        vectors of B; each FMLA by element multiplies a B vector by one row's
        value. That is 4 loads per 2R FMLA. On the 920F this inner loop reached
        82.6 GFLOPS with the panels in L1, the FMLA probe's rate, where
        broadcasting A with LD1RW and plain FMLA reached 41-53. When the last
        B panel's right vector starts at or past N (N - j0 <= T), that panel
        is computed in blocks of R rows by one vector instead: R accumulators
        and R FMLA per K step, not 2R of which half multiply zeros.

        Blocking, as for the SME engine: K in blocks of _SVE_MATMUL_K_BLOCK
        steps; within one, A in blocks of _SVE_MATMUL_ROW_PANELS row panels;
        every B panel of the K block passes the A panels of a row block in
        turn. The first K block starts the accumulators from +0.0 and later
        ones reload them from C. Storing and reloading an FP32 value is exact,
        so each output is still the K-ordered chain of fused multiply-adds.
        Rows past M (zero in the packed A) are computed but never loaded or
        stored; columns past N are masked by predicates.
        """
        m, n, k = lhs.rows, rhs.cols, lhs.cols
        lda, ldb, ldc = lhs.leading_dim, rhs.leading_dim, out.leading_dim
        rows, k_block = _SVE_MATMUL_ROWS, _SVE_MATMUL_K_BLOCK
        block_rows = _SVE_MATMUL_ROW_PANELS * rows  # rows of A per row block
        padded_rows = (m + rows - 1) // rows * rows
        stack_floats = _sve_stack_floats(m, k, n)
        _, take, give = self._workspace_symbols
        pack_a, pack_b, tiles = self._pack_symbol, self._helper_symbol("pack_b"), self._tiles_symbol

        def step(indent: str, q: str, suffix: str, vectors: int) -> list[str]:
            """One K step of a block: two A quadwords, then per B vector one load and R FMLA by element."""
            q = q if q == "q" else f"({q})"
            body = [
                f"const svfloat32_t a0{suffix} = svld1rq_f32(all, a_panel + {q} * {rows});",
                f"const svfloat32_t a1{suffix} = svld1rq_f32(all, a_panel + {q} * {rows} + 4);",
                f"const svfloat32_t b0{suffix} = svld1_f32(all, b_panel + {q} * panel);",
            ]
            if vectors == 2:
                body.append(f"const svfloat32_t b1{suffix} = svld1_f32(all, b_panel + {q} * panel + t);")
            for r in range(rows):
                for half in range(vectors):
                    body.append(
                        f"acc{r}_{half} = svmla_lane_f32(acc{r}_{half}, "
                        f"b{half}{suffix}, a{r // 4}{suffix}, {r % 4});"
                    )
            return [f"{indent}{line}" for line in body]

        def block(ind: str, vectors: int) -> list[str]:
            """The i loop's body: R rows of C by ``vectors`` SVE vectors of columns, over one K block."""
            accumulators = [f"acc{r}_{half}" for r in range(rows) for half in range(vectors)]
            # (predicate, first column) of each vector of C. The right vector is
            # only used when it starts before N, so its address stays in the window.
            columns = [("pn0", "j"), ("pn1", "j + t")][:vectors]
            lines = [
                f"{ind}const float* a_panel = ap + i * {k};",
                f"{ind}const uint64_t rows = {m} - i < {rows} ? {m} - i : {rows};"
                "  // rows of C in this block",
                f"{ind}svfloat32_t {', '.join(accumulators)};",
                f"{ind}if (q0 == 0) {{",
                *(f"{ind}    {acc} = svdup_n_f32(0.0f);" for acc in accumulators),
                f"{ind}}} else {{  // continue the chains the previous K block stored",
            ]
            for r in range(rows):
                load = [
                    f"acc{r}_{half} = svld1_f32({pred}, c + (i + {r}) * {ldc} + {col});"
                    for half, (pred, col) in enumerate(columns)
                ]
                if r == 0:  # a block has at least one row
                    lines += [f"{ind}    {line}" for line in load]
                else:
                    lines += [
                        f"{ind}    if (rows > {r}) {{",
                        *(f"{ind}        {line}" for line in load),
                        f"{ind}    }} else {{",
                        *(f"{ind}        acc{r}_{half} = svdup_n_f32(0.0f);" for half in range(vectors)),
                        f"{ind}    }}",
                    ]
            lines += [
                f"{ind}}}",
                f"{ind}uint64_t q = q0;",
                f"{ind}for (; q < q4; q += 4) {{",
            ]
            for s4 in range(4):
                lines += step(ind + "    ", f"q + {s4}" if s4 else "q", f"_{s4}", vectors)
            lines += [
                f"{ind}}}",
                f"{ind}for (; q < q1; ++q) {{  // the K block's steps past a multiple of 4",
                *step(ind + "    ", "q", "", vectors),
                f"{ind}}}",
            ]
            for r in range(rows):
                store = [
                    f"svst1_f32({pred}, c + (i + {r}) * {ldc} + {col}, acc{r}_{half});"
                    for half, (pred, col) in enumerate(columns)
                ]
                if r == 0:
                    lines += [f"{ind}{line}" for line in store]
                else:
                    lines += [f"{ind}if (rows > {r}) {{", *(f"{ind}    {line}" for line in store), f"{ind}}}"]
            return lines

        ind = " " * 24
        lines = [
            "#include <arm_sve.h>",
            "#include <stdint.h>",
            "#include <stdlib.h>",
            "",
            *(self._workspace_helpers() if stack_floats is None else []),
            "// a: origin of the A window; ap: the workspace's A panels, which this fills.",
            f"static __attribute__((noinline)) void {pack_a}(const float* restrict a, float* restrict ap) {{",
            "    const uint64_t t = svcntw();  // FP32 lanes per SVE vector",
            f"    for (uint64_t i0 = 0; i0 < {m}; i0 += {rows}) {{",
            f"        float* ap_panel = ap + i0 * {k};",
            f"        for (uint64_t q0 = 0; q0 < {k}; q0 += t) {{",
            f"            const svbool_t pk = svwhilelt_b32_u64(q0, {k});",
            "            // T K steps of each row; a row past M loads as zero, addressed at",
            "            // row i0 so no pointer leaves the A window.",
            *(
                f"            const svfloat32_t r{r} = svld1_f32({m} - i0 > {r} ? pk : svpfalse_b(), "
                f"a + ({m} - i0 > {r} ? i0 + {r} : i0) * {lda} + q0);"
                if r
                else f"            const svfloat32_t r0 = svld1_f32(pk, a + i0 * {lda} + q0);"
                for r in range(rows)
            ),
            "            // Zipping row r with row r + 4 and storing four such vectors as",
            "            // 4-float structures (ST4W) writes rows 0-3, then rows 4-7, of one",
            "            // K step after another: ap_panel[q * 8 + r]. The ZIP1 half holds",
            "            // K steps q0 .. q0 + T/2, the ZIP2 half the next T/2; a structure",
            "            // is half a K step, so 2 * (K - q0) of them remain in the panel.",
            f"            const uint64_t live = 2 * ({k} - q0);",
            "            svst4_f32(svwhilelt_b32_u64(0, live), ap_panel + q0 * 8,",
            "                      svcreate4_f32(svzip1_f32(r0, r4), svzip1_f32(r1, r5), "
            "svzip1_f32(r2, r6), svzip1_f32(r3, r7)));",
            "            // The ZIP2 half starts T structures in. When live <= T that is at or",
            "            // past the panel's end, possibly past the workspace's, so the store",
            "            // is skipped: forming that address would be undefined in C even",
            "            // though an all-false predicate would write nothing.",
            "            if (live > t) {",
            "                svst4_f32(svwhilelt_b32_u64(t, live), ap_panel + q0 * 8 + 4 * t,",
            "                          svcreate4_f32(svzip2_f32(r0, r4), svzip2_f32(r1, r5), "
            "svzip2_f32(r2, r6), svzip2_f32(r3, r7)));",
            "            }",
            "        }",
            "    }",
            "}",
            "",
            "// b: origin of the B window; bp: the workspace's B panels, which this fills.",
            f"static __attribute__((noinline)) void {pack_b}(const float* restrict b, float* restrict bp) {{",
            "    const uint64_t t = svcntw();  // FP32 lanes per SVE vector",
            "    const uint64_t panel = 2 * t;",
            "    const svbool_t all = svptrue_b32();",
            f"    for (uint64_t j = 0; j < {n}; j += panel) {{",
            f"        const svbool_t pn0 = svwhilelt_b32_u64(j, {n});",
            f"        const svbool_t pn1 = svwhilelt_b32_u64(j + t, {n});",
            "        // The right half is addressed by the intrinsic, one vector past the",
            "        // left; when it starts at or past N its predicate is all false and",
            "        // nothing is read. (Selecting an address inside the window instead,",
            "        // j + t < N ? j + t : j, crashes BiSheng Clang 19.1.7 at -O3 once",
            "        // this loop is fully unrolled, e.g. for 9x37x5.)",
            f"        float* bp_panel = bp + j * {k};",
            f"        for (uint64_t q = 0; q < {k}; ++q) {{",
            f"            svst1_f32(all, bp_panel + q * panel, svld1_f32(pn0, b + q * {ldb} + j));",
            "            svst1_f32(all, bp_panel + q * panel + t, "
            f"svld1_vnum_f32(pn1, b + q * {ldb} + j, 1));",
            "        }",
            "    }",
            "}",
            "",
            "// ap: the workspace, A panels then B panels; c: origin of the C window.",
            f"static __attribute__((noinline)) void {tiles}(const float* restrict ap, float* restrict c) {{",
            "    const uint64_t t = svcntw();  // FP32 lanes per SVE vector",
            "    const uint64_t panel = 2 * t;",
            "    const svbool_t all = svptrue_b32();",
            "    // B's column panels follow A's row panels in the workspace.",
            f"    const float* bp = ap + {padded_rows * k};",
            f"    for (uint64_t q0 = 0; q0 < {k}; q0 += {k_block}) {{",
            f"        const uint64_t q1 = q0 + {k_block} < {k} ? q0 + {k_block} : {k};",
            "        const uint64_t q4 = q0 + (q1 - q0) / 4 * 4;  // end of the 4-step rounds",
            f"        for (uint64_t i0 = 0; i0 < {m}; i0 += {block_rows}) {{",
            f"            const uint64_t i1 = i0 + {block_rows} < {m} ? i0 + {block_rows} : {m};",
            f"            for (uint64_t j = 0; j < {n}; j += panel) {{",
            f"                const svbool_t pn0 = svwhilelt_b32_u64(j, {n});",
            f"                const float* b_panel = bp + j * {k};",
            f"                if (j + t < {n}) {{  // both vectors of the panel hold columns",
            f"                    const svbool_t pn1 = svwhilelt_b32_u64(j + t, {n});",
            f"                    for (uint64_t i = i0; i < i1; i += {rows}) {{",
            *block(ind, 2),
            "                    }",
            "                } else {  // the right vector is all past N: one vector of columns",
            f"                    for (uint64_t i = i0; i < i1; i += {rows}) {{",
            *block(ind, 1),
            "                    }",
            "                }",
            "            }",
            "        }",
            "    }",
            "}",
            "",
            f"int {self.symbol}({params}) {{",
        ]
        if stack_floats is not None:
            lines += [
                f"    // {rows}-row panels of A, then panels of B two SVE vectors wide, sized for",
                "    // 2048-bit vectors, the widest.",
                f"    float ap[{stack_floats}] __attribute__((aligned(64)));",
                f"    {pack_a}({lhs.pointer()}, ap);",
                f"    {pack_b}({rhs.pointer()}, ap + {padded_rows * k});",
                f"    {tiles}(ap, {out.pointer()});",
                "    return 0;",
                "}",
            ]
        else:
            lines += [
                f"    // A row panel spans {rows} rows, a B column panel two SVE vectors of columns.",
                "    const uint64_t panel = 2 * svcntw();",
                f"    const uint64_t padded_rows = {padded_rows};",
                f"    const uint64_t padded_cols = ({n} + panel - 1) / panel * panel;",
                f"    float* ap = {take}((padded_rows + padded_cols) * {k});",
                "    if (ap == NULL) {",
                "        return 1;",
                "    }",
                f"    {pack_a}({lhs.pointer()}, ap);",
                f"    {pack_b}({rhs.pointer()}, ap + padded_rows * {k});",
                f"    {tiles}(ap, {out.pointer()});",
                f"    {give}(ap);",
                "    return 0;",
                "}",
            ]
        return lines

    @property
    def _workspace_symbols(self) -> tuple[str, str, str]:
        """File-scope names of the engine's workspace cache and its take / give helpers."""
        return self._helper_symbol("workspace"), self._helper_symbol("take"), self._helper_symbol("give")

    def _workspace_helpers(self) -> list[str]:
        """Return the file-scope cache that keeps one packing workspace between calls.

        A block is 64-byte aligned: its first 8 bytes hold its capacity in
        floats and the floats start at byte 64. ``take`` empties the cache
        atomically, so two threads never share a block: a call that finds the
        cache empty (another thread holds the block) or too small allocates
        its own, and ``give`` keeps the block returned last and frees the one
        it displaces. At most one block per kernel library outlives a call; it
        is released only when the process exits (unloading the library leaks
        it). The __atomic builtins are GCC's and Clang's, so no header is needed.
        """
        cache, take, give = self._workspace_symbols
        return [
            f"static void* {cache};  // NULL, or a block: its capacity (uint64_t), then floats from byte 64",
            "",
            f"static float* {take}(uint64_t floats) {{",
            f"    void* block = __atomic_exchange_n(&{cache}, NULL, __ATOMIC_ACQUIRE);",
            "    if (block != NULL && *(const uint64_t*)block >= floats) {",
            "        return (float*)((char*)block + 64);",
            "    }",
            "    free(block);",
            "    block = aligned_alloc(64, (floats * sizeof(float) + 64 + 63) / 64 * 64);",
            "    if (block == NULL) {",
            "        return NULL;",
            "    }",
            "    *(uint64_t*)block = floats;",
            "    return (float*)((char*)block + 64);",
            "}",
            "",
            f"static void {give}(float* data) {{",
            f"    free(__atomic_exchange_n(&{cache}, (void*)((char*)data - 64), __ATOMIC_ACQ_REL));",
            "}",
            "",
        ]

    def _sme_kernel(
        self, params: str, lhs: _MatrixWindow, rhs: _MatrixWindow, out: _MatrixWindow
    ) -> list[str]:
        """Return the entry and its two streaming routines: one packs A, the other packs B and multiplies.

        Let T = SVL / 32 FP32 lanes and P = 2T. One pass of the inner loop
        computes a P x P output block in the four FP32 ZA tiles (za0/za1: rows
        [i, i+T), columns [j, j+T) and [j+T, j+P); za2/za3: rows [i+T, i+P)):
        per K step it loads two A and two B vectors and issues four FMOPA outer
        products, one load per FMOPA. Row and column predicates mask everything
        past M and N, so every positive shape uses the same loops.

        Packing. FMOPA needs column vectors of A, which a row-major A stores
        with a stride, so A is transposed into K-major panels of P rows:
        ap[i0 * K + q * P + r] = A[i0 + r][q], zero past M. A second streaming
        routine does this through ZA, which can be written by rows and read by
        columns: for each step of T K values it loads the panel's 2T rows as
        horizontal slices of tiles 0 and 1, then stores vertical slice c of
        each tile, the T values of K step q0 + c, so the two slices form the
        panel's contiguous run of 2T values for that step. Only the K steps
        below K are stored. This replaces a scalar loop of one load and one
        strided store per element in the entry; with that loop, the entry spent
        29-52% of its time outside the multiply routine at 128^3-512^3 on
        SVL 512, mostly in the loop.
        A segment of a B row is contiguous, but consecutive K steps are a row
        stride apart (4 KiB at N = 1024), so a full-K pass over one column
        panel reads memory with a large stride. The multiply routine therefore
        first copies B into K-major panels of P columns after A's:
        bp[j0 * K + q * P + c] = B[q][j0 + c],
        zero past N. Every load of the multiply loop is then a full vector, and
        consecutive K steps are adjacent.

        Blocking. K is split into blocks of _SME_MATMUL_K_BLOCK steps and, within
        one, A into blocks of _SME_MATMUL_ROW_PANELS row panels; every B panel
        of the K block passes the A panels of a row block in turn. The first K
        block starts ZA from +0.0 and later ones load the block's C rows back
        into ZA. Storing and reloading an FP32 value is exact, so every output
        is still the K-ordered chain of fused multiply-adds.

        The workspace (padded A, then padded B) depends on SVL, which the entry
        reads with RDSVL (``svcntsw``, valid outside streaming mode); it is
        64-byte aligned and kept between calls (see _workspace_helpers). The multiply
        routine is ``__arm_locally_streaming`` and ``__arm_new("za")``: it keeps the
        ordinary C calling convention, and the compiler emits SMSTART and SMSTOP
        around its body and owns ZA for its duration (committing any caller's
        lazily saved ZA first). The packing routine has the same attributes;
        each of the two calls switches streaming mode on and off once. Keeping
        the entry non-streaming lets the allocation run as ordinary code.
        """
        m, n, k = lhs.rows, rhs.cols, lhs.cols
        lda, ldb, ldc = lhs.leading_dim, rhs.leading_dim, out.leading_dim
        k_block, row_panels = _SME_MATMUL_K_BLOCK, _SME_MATMUL_ROW_PANELS
        _, take, give = self._workspace_symbols
        return [
            "#include <arm_sme.h>",
            "#include <stdint.h>",
            "#include <stdlib.h>",
            "",
            *self._workspace_helpers(),
            "// a: origin of the A window; ap: the workspace, whose A panels this fills.",
            '__arm_new("za") __arm_locally_streaming',
            f"static __attribute__((noinline)) void {self._pack_symbol}(const float* a, float* ap) {{",
            "    const uint64_t t = svcntw();  // FP32 lanes per streaming vector",
            "    const uint64_t panel = 2 * t;",
            "    const svbool_t all = svptrue_b32();",
            f"    for (uint64_t i0 = 0; i0 < {m}; i0 += panel) {{",
            f"        float* ap_panel = ap + i0 * {k};",
            f"        for (uint64_t q0 = 0; q0 < {k}; q0 += t) {{",
            "            // Rows i0 + r enter tile 0 and rows i0 + t + r tile 1, K values q0 to q0 + t.",
            "            // A predicated-off lane is loaded as +0.0, which pads past K and, for a",
            "            // row at or past M (addressed at row 0 so no pointer leaves the window),",
            "            // past M.",
            f"            const svbool_t pk = svwhilelt_b32_u64(q0, {k});",
            "            for (uint64_t r = 0; r < t; ++r) {",
            "                const uint64_t i = i0 + r;",
            "                const uint64_t i1 = i + t;",
            (
                f"                svld1_hor_za32(0, (uint32_t)r, i < {m} ? pk : svpfalse_b(),"
                f" a + (i < {m} ? i : 0) * {lda} + q0);"
            ),
            (
                f"                svld1_hor_za32(1, (uint32_t)r, i1 < {m} ? pk : svpfalse_b(),"
                f" a + (i1 < {m} ? i1 : 0) * {lda} + q0);"
            ),
            "            }",
            "            // Vertical slice c of a tile holds K step q0 + c of its t rows.",
            f"            const uint64_t steps = {k} - q0 < t ? {k} - q0 : t;",
            "            for (uint64_t c = 0; c < steps; ++c) {",
            "                svst1_ver_za32(0, (uint32_t)c, all, ap_panel + (q0 + c) * panel);",
            "                svst1_ver_za32(1, (uint32_t)c, all, ap_panel + (q0 + c) * panel + t);",
            "            }",
            "        }",
            "    }",
            "}",
            "",
            "// ap: the workspace, with A packed by the pack routine; b, c: origins of the B and C windows.",
            '__arm_new("za") __arm_locally_streaming',
            f"static __attribute__((noinline)) void {self._tiles_symbol}("
            "float* ap, const float* b, float* c) {",
            "    const uint64_t t = svcntw();  // FP32 lanes per streaming vector",
            "    const uint64_t panel = 2 * t;",
            "    const svbool_t all = svptrue_b32();",
            "    // B's column panels follow A's row panels in the workspace.",
            f"    float* bp = ap + ({m} + panel - 1) / panel * panel * {k};",
            f"    for (uint64_t j = 0; j < {n}; j += panel) {{",
            f"        const svbool_t pn0 = svwhilelt_b32_u64(j, {n});",
            f"        const svbool_t pn1 = svwhilelt_b32_u64(j + t, {n});",
            "        // A right half starting at or past N has an all-false predicate;",
            "        // address it at j so no pointer leaves the B window.",
            f"        const uint64_t j1 = j + t < {n} ? j + t : j;",
            f"        float* bp_panel = bp + j * {k};",
            f"        for (uint64_t q = 0; q < {k}; ++q) {{",
            f"            svst1_f32(all, bp_panel + q * panel, svld1_f32(pn0, b + q * {ldb} + j));",
            f"            svst1_f32(all, bp_panel + q * panel + t, svld1_f32(pn1, b + q * {ldb} + j1));",
            "        }",
            "    }",
            f"    for (uint64_t q0 = 0; q0 < {k}; q0 += {k_block}) {{",
            f"        const uint64_t q1 = q0 + {k_block} < {k} ? q0 + {k_block} : {k};",
            f"        for (uint64_t i0 = 0; i0 < {m}; i0 += {row_panels} * panel) {{",
            (
                f"            const uint64_t i1 = i0 + {row_panels} * panel < {m}"
                f" ? i0 + {row_panels} * panel : {m};"
            ),
            f"            for (uint64_t j = 0; j < {n}; j += panel) {{",
            f"                const svbool_t pn0 = svwhilelt_b32_u64(j, {n});",
            f"                const svbool_t pn1 = svwhilelt_b32_u64(j + t, {n});",
            f"                const uint64_t j1 = j + t < {n} ? j + t : j;  // stays in the C window",
            f"                const float* b_panel = bp + j * {k};",
            "                for (uint64_t i = i0; i < i1; i += panel) {",
            f"                    const float* a_panel = ap + i * {k};",
            f"                    const svbool_t pm0 = svwhilelt_b32_u64(i, {m});",
            f"                    const svbool_t pm1 = svwhilelt_b32_u64(i + t, {m});",
            f"                    const uint64_t rows0 = {m} - i < t ? {m} - i : t;",
            (
                f"                    const uint64_t rows1 = {m} - i > t"
                f" ? ({m} - i - t < t ? {m} - i - t : t) : 0;"
            ),
            "                    if (q0 == 0) {",
            "                        svzero_za();",
            "                    } else {  // continue the chains the previous K block stored",
            "                        for (uint64_t r = 0; r < rows0; ++r) {",
            f"                            svld1_hor_za32(0, r, pn0, c + (i + r) * {ldc} + j);",
            f"                            svld1_hor_za32(1, r, pn1, c + (i + r) * {ldc} + j1);",
            "                        }",
            "                        for (uint64_t r = 0; r < rows1; ++r) {",
            f"                            svld1_hor_za32(2, r, pn0, c + (i + t + r) * {ldc} + j);",
            f"                            svld1_hor_za32(3, r, pn1, c + (i + t + r) * {ldc} + j1);",
            "                        }",
            "                    }",
            "                    for (uint64_t q = q0; q < q1; ++q) {",
            "                        const svfloat32_t a0 = svld1_f32(all, a_panel + q * panel);",
            "                        const svfloat32_t a1 = svld1_f32(all, a_panel + q * panel + t);",
            "                        const svfloat32_t b0 = svld1_f32(all, b_panel + q * panel);",
            "                        const svfloat32_t b1 = svld1_f32(all, b_panel + q * panel + t);",
            "                        svmopa_za32_f32_m(0, pm0, pn0, a0, b0);",
            "                        svmopa_za32_f32_m(1, pm0, pn1, a0, b1);",
            "                        svmopa_za32_f32_m(2, pm1, pn0, a1, b0);",
            "                        svmopa_za32_f32_m(3, pm1, pn1, a1, b1);",
            "                    }",
            "                    for (uint64_t r = 0; r < rows0; ++r) {",
            f"                        svst1_hor_za32(0, r, pn0, c + (i + r) * {ldc} + j);",
            f"                        svst1_hor_za32(1, r, pn1, c + (i + r) * {ldc} + j1);",
            "                    }",
            "                    for (uint64_t r = 0; r < rows1; ++r) {",
            f"                        svst1_hor_za32(2, r, pn0, c + (i + t + r) * {ldc} + j);",
            f"                        svst1_hor_za32(3, r, pn1, c + (i + t + r) * {ldc} + j1);",
            "                    }",
            "                }",
            "            }",
            "        }",
            "    }",
            "}",
            "",
            f"int {self.symbol}({params}) {{",
            "    // A row panel spans two streaming vectors of rows, a B column panel as many columns.",
            "    const uint64_t panel = 2 * svcntsw();",
            f"    const uint64_t padded_rows = ({m} + panel - 1) / panel * panel;",
            f"    const uint64_t padded_cols = ({n} + panel - 1) / panel * panel;",
            f"    float* ap = {take}((padded_rows + padded_cols) * {k});",
            "    if (ap == NULL) {",
            "        return 1;",
            "    }",
            f"    {self._pack_symbol}({lhs.pointer()}, ap);",
            f"    {self._tiles_symbol}(ap, {rhs.pointer()}, {out.pointer()});",
            f"    {give}(ap);",
            "    return 0;",
            "}",
        ]

    def _link_flags(self) -> list[str]:
        """Driver flags placed after the source: the target's, plus libm for ``fmaf``.

        AArch64 compiles ``fmaf`` to an inline ``fmadd``, but a host without a
        fused multiply-add instruction (x86 before FMA3) calls libm's ``fmaf``,
        which a ``-Wl,-z,defs`` link would otherwise report as undefined. The
        SME and SVE engines use FMOPA and FMLA intrinsics and need no libm.
        """
        flags = list(self._target.link_flags)
        if self._engine == MATMUL_ENGINE_PORTABLE:
            flags.append("-lm")
        return flags

    def build_config(self) -> dict[str, object]:
        assert self._operands is not None  # set by emit()
        lhs, rhs, out = self._operands
        return {
            "kernel": self._func.name,
            "symbol": self.symbol,
            "source": f"{self._func.name}.c",
            "params": self._param_records(),
            "operation": "matmul",
            "engine": self._engine,
            "matmul": {
                "m": lhs.rows,
                "n": rhs.cols,
                "k": lhs.cols,
                "lhs": lhs.record(),
                "rhs": rhs.record(),
                "out": out.record(),
            },
            "compiler": self._target.compiler,
            "flags": self.compile_flags(),
            "link_flags": self._link_flags(),
            "streaming": False,
            "return_indices": self._return_indices(),
        }


def _cpu_pass_context() -> _passes.PassContext:
    """Build the PassContext for the CPUSVE pipeline.

    Settings come from the active context when there is one (as in
    ``ir.compile``), so callers keep their instruments and verification level.
    ``TileInnermostDimGranularity`` is always disabled: it is an Ascend
    performance hint that queries the configured NPU backend, and the CPU path
    deliberately configures none.
    """
    outer = _passes.PassContext.current()
    cpu_disabled = _passes.DiagnosticCheckSet()
    cpu_disabled.insert(_passes.DiagnosticCheck.TileInnermostDimGranularity)
    if outer is not None:
        return _passes.PassContext(
            list(outer.get_instruments()),
            outer.get_verification_level(),
            outer.get_diagnostic_phase(),
            outer.get_disabled_diagnostics().union_with(cpu_disabled),
            outer.get_memory_planner(),
            outer.get_enable_pypto_l0c_double_buffer(),
            outer.get_runtime(),
            outer.get_enable_buffer_ir(),
        )
    cpu_disabled.insert(_passes.DiagnosticCheck.UnusedControlFlowResult)  # PassContext default
    return _passes.PassContext(
        [],
        _passes.get_default_verification_level(),
        _passes.get_default_diagnostic_phase(),
        cpu_disabled,
    )


def _prepare_cpu_entry(program: _ir_core.Program) -> _ir_core.Program:
    """Treat a single straight-line JIT entry as one CPU kernel.

    CPU execution has no device orchestrator. Only a single unscheduled
    Orchestration function can be reclassified; scopes, calls, and control flow
    remain subject to the existing lowering and codegen rejection rules.
    """
    functions = list(program.functions.values())
    if len(functions) != 1 or functions[0].func_type != _ir_core.FunctionType.Orchestration:
        return program
    func = functions[0]
    # Legacy Orchestration functions are normalized by C++ to CHIP /
    # Orchestrator even when the source specifies neither attribute.
    if func.level not in (None, _ir_core.Level.CHIP) or func.role not in (None, _ir_core.Role.Orchestrator):
        raise ValueError("CPU entry does not support hierarchy levels or orchestrator roles")
    entry = _ir_core.Function(
        func.name,
        list(zip(func.params, func.param_directions)),
        func.return_types,
        func.body,
        func.span,
        type=_ir_core.FunctionType.InCore,
        attrs=func.attrs,
        ir_stage=func.ir_stage,
    )
    return _ir_core.Program([entry], program.name, program.span)


def lower(
    program: _ir_core.Program,
    *,
    dump_passes: bool | PassDumpLevel = False,
    passes_dump_dir: str | None = None,
) -> _ir_core.Program:
    """Run the ``OptimizationStrategy.CPUSVE`` pipeline without an NPU backend.

    Args:
        program: Frontend program whose functions are InCore
        dump_passes: Per-pass IR dump control, as in :func:`pypto.ir.compile`
        passes_dump_dir: Dump directory; required when dumping

    Returns:
        The early Tile IR program that :func:`generate` consumes
    """
    with _cpu_pass_context():
        pm = PassManager.get_strategy(OptimizationStrategy.CPUSVE)
        return pm.run_passes(_prepare_cpu_entry(program), dump_ir=dump_passes, output_dir=passes_dump_dir)


def generate(program: _ir_core.Program, target: SVETargetConfig | None = None) -> dict[str, str]:
    """Generate SVE C kernels for every InCore function of an early Tile IR program.

    Args:
        program: Program after the ``OptimizationStrategy.CPUSVE`` pipeline
        target: Compiler target; defaults to 512-bit SVE with clang

    Returns:
        Mapping from output-relative path to file content: one
        ``kernels/sve/<func>.c`` and one ``kernels/sve/<func>.json`` build
        config per InCore function.

    Raises:
        ValueError: If the program contains IR the CPU backend cannot lower yet
    """
    target = target or SVETargetConfig()
    files: dict[str, str] = {}
    for func in program.functions.values():
        if func.func_type != _ir_core.FunctionType.InCore:
            raise ValueError(
                f"SVE codegen: function '{func.name}' is {func.func_type.name}; "
                "only InCore functions are supported"
            )
        if func.ir_stage != _ir_core.FunctionIRStage.Functional:
            raise ValueError(
                f"SVE codegen: function '{func.name}' is at the {func.ir_stage.name} stage; "
                "lower it with OptimizationStrategy.CPUSVE"
            )
        statements = list(func.body) if isinstance(func.body, _ir_core.SeqStmts) else [func.body]
        op_names = {
            stmt.value.op.name
            for stmt in statements
            if isinstance(stmt, _ir_core.AssignStmt) and isinstance(stmt.value, _ir_core.Call)
        }
        # A matmul or a row_sum selects a dedicated emitter, which rejects any
        # operator outside its pattern (including the other one).
        emitter: _KernelEmitter
        if _MATMUL_OP in op_names:
            emitter = _MatmulEmitter(func, target)
        elif _ROW_SUM_OP in op_names:
            emitter = _RowSumEmitter(func, target)
        else:
            emitter = _KernelEmitter(func, target)
        files[f"{SVE_KERNEL_DIR}/{func.name}.c"] = emitter.emit()
        files[f"{SVE_KERNEL_DIR}/{func.name}.json"] = json.dumps(emitter.build_config(), indent=2) + "\n"
    return files


def compile_to_files(
    program: _ir_core.Program,
    output_dir: str,
    *,
    target: SVETargetConfig | None = None,
    dump_passes: bool | PassDumpLevel = False,
) -> dict[str, str]:
    """Lower a program with the CPUSVE pipeline and write its SVE kernels.

    Args:
        program: Frontend program whose functions are InCore
        output_dir: Directory that receives ``kernels/sve/`` (and
            ``passes_dump/`` when dumping)
        target: Compiler target; defaults to 512-bit SVE with clang
        dump_passes: Per-pass IR dump control, as in :func:`pypto.ir.compile`

    Returns:
        The generated files, keyed by path relative to ``output_dir``
    """
    lowered = lower(program, dump_passes=dump_passes, passes_dump_dir=os.path.join(output_dir, "passes_dump"))
    files = generate(lowered, target)
    for relative_path, content in files.items():
        path = os.path.join(output_dir, relative_path)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
    return files
