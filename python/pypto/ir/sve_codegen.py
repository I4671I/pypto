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
(``OptimizationStrategy.CPUSVE``). Each InCore function becomes one C kernel
whose element-wise loop the C compiler auto-vectorizes for SVE. See
``docs/en/dev/codegen/03-sve_codegen.md``.
"""

import json
import math
import os
import re
import struct
from dataclasses import dataclass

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
            ``streaming`` is set.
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

    @classmethod
    def native(cls) -> "SVETargetConfig":
        """Build for the current CPU, including hosts without SVE."""
        return cls(compiler="cc", march="native", vector_bits=None)

    def __post_init__(self) -> None:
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
        if self.streaming and "+sme" not in self.march:
            raise ValueError(
                f"streaming kernels need an SME-enabled march such as 'armv9-a+sme', got '{self.march}'"
            )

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
    store finished. FP32 scalar parameters become C ``float`` arguments passed
    by value, and scalar constants become exact fp32 literals.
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
            self._param_shapes[param.unique_id] = shape
            self._param_extents[param.unique_id] = shape[-1]  # vectors or one-row matrices
            self._tensor_aliases[param.unique_id] = param.unique_id
            qualifier = (
                "restrict "
                if self._target.restrict_writes and direction != _ir_core.ParamDirection.In
                else ""
            )
            c_params.append(f"{param_type.dtype.to_c_type_string()}* {qualifier}{name}")
        return c_params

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
        self._tiles[var.unique_id] = _TileElement(self._element(name, offset), extent)
        if self._param_directions[param_id] == _ir_core.ParamDirection.In:
            self._prefetch_sources.add((name, offset))

    def _emit_store(self, var: _ir_core.Var, call: _ir_core.Call) -> None:
        # tile.store(tile, offsets, output_tensor) -> the updated output tensor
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
        if not self._assignments:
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

    def build_config(self) -> dict[str, object]:
        """Describe how to compile and call the kernel. Call after :meth:`emit`.

        Each parameter records ``kind``: ``"tensor"`` (passed as a pointer) or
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
        return {
            "kernel": self._func.name,
            "symbol": self.symbol,
            "source": f"{self._func.name}.c",
            "params": params,
            "n": self._extent,
            "compiler": self._target.compiler,
            "flags": self.compile_flags(),
            "streaming": self._target.streaming,
            "loop_block_size": self._target.loop_block_size,
            "restrict_writes": self._target.restrict_writes,
            "prefetch_distance": self._target.prefetch_distance,
            "return_indices": [
                next(i for i, p in enumerate(self._func.params) if p.unique_id == param_id)
                for param_id in self._returns
            ],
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
        is_row_sum = any(
            isinstance(stmt, _ir_core.AssignStmt)
            and isinstance(stmt.value, _ir_core.Call)
            and stmt.value.op.name == _ROW_SUM_OP
            for stmt in statements
        )
        emitter = _RowSumEmitter(func, target) if is_row_sum else _KernelEmitter(func, target)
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
