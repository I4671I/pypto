# SVE Codegen (Kunpeng CPU)

`pypto.ir.sve_codegen` lowers early Tile IR to C kernels for Arm CPUs with SVE,
such as Kunpeng 920F. PyPTO emits portable element-wise or single-row reduction C loops plus the target
flags; the C compiler's loop vectorizer turns the loop into SVE instructions.

## Pipeline

```text
@pl.program with InCore functions
  → OptimizationStrategy.CPUSVE   (generic prefix passes + ConvertTensorToTileOps)
  → sve_codegen.generate()
  → kernels/sve/<func>.c  +  kernels/sve/<func>.json
  → clang -O3 -march=armv8.2-a+sve -msve-vector-bits=512
```

`CPUSVE` runs the same prefix passes as `Default` (`InlineFunctions` through
`FlattenCallExpr`) followed by `ConvertTensorToTileOps`, and stops there. Every
later `Default` pass encodes an Ascend decision — 2-D tile layouts, on-chip
memory spaces and addresses, AIC/AIV splitting, runtime task dependencies — that
a CPU C kernel does not need. `LowerTileToBuffer` is skipped even when Buffer IR
is enabled.

`sve_codegen.lower()` runs the pipeline without configuring an NPU backend. It
inherits the active `PassContext` settings and disables the Ascend-only
`TileInnermostDimGranularity` performance hint, which would otherwise query the
NPU backend.

## Usage

```python
import pypto.language as pl
from pypto.ir import sve_codegen


@pl.program
class VectorAdd:
    @pl.function(type=pl.FunctionType.InCore)
    def vector_add(
        self,
        a: pl.Tensor[[1024], pl.FP32],
        b: pl.Tensor[[1024], pl.FP32],
        c: pl.Out[pl.Tensor[[1024], pl.FP32]],
    ) -> pl.Tensor[[1024], pl.FP32]:
        a_part = pl.tensor.slice(a, [1024], [0])
        b_part = pl.tensor.slice(b, [1024], [0])
        c = pl.tensor.assemble(c, pl.add(a_part, b_part), [0])
        return c


files = sve_codegen.compile_to_files(VectorAdd, "build_output/vector_add")
```

| Function | Purpose |
| -------- | ------- |
| `lower(program, *, dump_passes, passes_dump_dir)` | Run `CPUSVE`; return early Tile IR |
| `generate(program, target)` | Return `{relative_path: content}` for every InCore function |
| `compile_to_files(program, output_dir, *, target, dump_passes)` | `lower` + `generate`, then write the files |

The CPU backend accepts InCore functions and a single straight-line `@pl.jit`
entry without hierarchy scopes or dependent kernels. Such an entry is treated
as one InCore CPU kernel. Multi-function orchestration remains unsupported.

## CPU Compilation and Execution

`ir.compile(program, strategy=ir.OptimizationStrategy.CPUSVE)` returns a CPU
callable. By default it uses `SVETargetConfig.native()` (`cc -O3 -march=native`)
and builds a shared library in `kernels/sve/`. This also works on Arm hosts
without SVE, such as the development Kunpeng 920; it does not provide SVE
execution evidence on those hosts. `cpu_target=SVETargetConfig(...)` selects an
explicit SVE target. Source-only cross compilation uses `compile_to_files` as
before; creating an executable callable requires matching host capabilities.

The callable accepts contiguous CPU `torch.float32` vectors and the single-row
matrices described in the RowSum section below. A `pl.Scalar[pl.FP32]`
parameter takes a Python `float` or `int` (not `bool`) at every call, rounded to
float32 as the tile op converts its scalar; one compiled kernel serves every
value. Kernels with scalar parameters always use the checked Python dispatch.
Passing every argument writes outputs in place and returns `None`. Omitting all
`Out` parameters allocates them and returns the IR return values in declared
order. Writable tensors must not overlap any other argument. Autograd tensors,
wrong shapes, wrong devices, and wrong dtypes are rejected before native entry.

For direct JIT execution, use `RunConfig(strategy=ir.OptimizationStrategy.CPUSVE)`:

```python
import torch
from pypto import ir
from pypto.runtime import RunConfig


@pl.jit
def vector_add_cpu(
    a: pl.Tensor[[17], pl.FP32], b: pl.Tensor[[17], pl.FP32],
    c: pl.Out[pl.Tensor[[17], pl.FP32]],
) -> pl.Tensor[[17], pl.FP32]:
    x = pl.tensor.slice(a, [17], [0])
    y = pl.tensor.slice(b, [17], [0])
    c = pl.tensor.assemble(c, pl.add(x, y), [0])
    return c


a, b, c = torch.randn(17), torch.randn(17), torch.empty(17)
vector_add_cpu(a, b, c, config=RunConfig(strategy=ir.OptimizationStrategy.CPUSVE))
assert torch.equal(c, a + b)
```

CPU JIT reuses in-process compiled objects with the shared specialization key
(source and closure constants, shapes, dtypes, layouts, and compile options).
Explicit output-directory and diagnostic requests compile afresh. CPU libraries
bypass the Ascend disk artifact loader. Each build
uses a unique shared-library pathname so reusing an output directory cannot
reuse an older `dlopen` handle. The callable retains its library for its lifetime.
The callable precomputes only immutable parameter descriptions and overlap
check pairs. Tensor properties and current storage addresses are checked on
every call, including when the same tensor object has been resized or rebound.
`build.json` records the compiler invocation and output. Explicit SVE execution
checks Linux HWCAP and the current thread's VL before every dispatch. The system
library handle and function bindings are prepared lazily and reused within the
process; capability bits and thread-local vector lengths are never cached. Streaming SME
execution is not implemented. NPU platform, distributed execution, compile
profiling, and PTOAS dumps are rejected for this CPU path.

### Optional native CPU dispatch

For repeated preallocated-output calls, an optional C++ dispatcher combines
tensor validation, live SVE capability/VL checks, and the generated kernel call
in one native entry. It uses the installed Torch headers and libraries and is
enabled with `-DPYPTO_BUILD_CPU_RUNTIME=ON`. For an editable build with the build
dependencies and Torch already installed:

```bash
source .claude/skills/testing/load-env.sh
python -m pip install --no-build-isolation -e . \
    -Ccmake.define.PYPTO_BUILD_CPU_RUNTIME=ON "-Cbuild.tool-args=-j$PYPTO_BUILD_JOBS"
```

The optional module requires a C++20-capable compiler for current Torch headers.
The compiler core continues to use C++17. Rebuild the module after changing the
Torch wheel; a missing or mismatched module uses the checked Python path.
Full calls of tensor-only signatures with 1–8 parameters use native dispatch.
Custom tensor subclasses,
allocating calls, and larger signatures retain the Python path. Tensor metadata,
current storage pointers, and writable overlaps are rechecked on every dispatch.
Explicit SVE targets also recheck HWCAP and thread-local VL; no input addresses
or capability query results are cached.
The dispatcher retains the generated library and releases the GIL during the
kernel. Arguments must not be resized or rebound concurrently with execution.

## Element-wise Lowering Rules

The body must be straight-line code, which is what `ConvertTensorToTileOps`
produces for element-wise tensor programs. All tiles share one 1-D extent, so the
whole body fuses into one loop over `i < n`. Each tile is inlined as a C
expression of `i`. This is valid because tiles are SSA values and every
supported op is pure.

| IR | C |
| -- | - |
| Parameter `pl.Tensor[[N], pl.FP32]` | `float* <name>` (the SSA suffix is removed; a name that clashes with a C keyword, a predefined macro such as `linux`, or a `<stdint.h>` name gets a numeric suffix) |
| Parameter `pl.Scalar[pl.FP32]` (input) | `float <name>`, passed by value |
| `tile.load(a, [off], [N], [N])` | `a[i + off]` |
| `tile.add` / `tile.sub` / `tile.mul` / `tile.div` | `+` / `-` / `*` / `/` |
| `tile.adds` / `tile.subs` / `tile.muls` / `tile.divs` | `<t> + s` etc.; `s` is a scalar parameter or an FP32 constant |
| `tile.relu(x)` | Inline helper returning `x < 0.0f ? 0.0f : x` |
| `tile.store(t, [off], c)` | `c[i + off] = <t>;` |
| `return c` | nothing — outputs are written in place |

Generated kernel for the example above:

```c
#include <stdint.h>

void vector_add_kernel(float* a, float* b, float* c, int64_t n) {
    #pragma clang loop vectorize(enable) interleave(disable)
    for (int64_t i = 0; i < n; i++) {
        c[i] = a[i] + b[i];
    }
}
```

The loop bound `n` is a runtime argument, so the kernel never assumes the tile
length is a multiple of the SVE vector length. The SVE predicated loop covers
the tail. Callers pass `n` less than or equal to the tile length that the build
config records.

`pl.mul(x, alpha)` and `pl.add(x, 2.0)` with a scalar operand lower to the
tile-by-scalar ops. A constant is rounded once to FP32 and printed as an exact
hexadecimal literal: `pl.mul(x, 0.1)` becomes `a[i] * 0x1.99999a0000000p-4f`.
Computed scalar expressions such as `alpha * 2.0`, non-FP32 scalars, and
non-finite constants are rejected.

### Floating-point contraction

Each tile op rounds its result to FP32. When a product feeds an add or a
subtraction, a C compiler may fuse the pair into one FMA that skips the
product's rounding: Clang by default within one expression, GCC by default even
across statements. Ordinary simplifications can also remove the ops in between
(`x / 1.0` and `x - 0.0` fold to `x`; division by a power of two becomes a
multiplication; ReLU becomes a select), so adjacency is not enough. A kernel
appends `-ffp-contract=off` to its build flags, and says so in a header
comment, when an `add`/`sub` (also by a scalar) or a RowSum accumulation has an
operand that contains a `mul`/`div` (also by a scalar) at any depth. Every other
kernel keeps exactly the target's flags. AXPY is the typical case:

```python
@pl.jit.incore
def axpy(
    x: pl.Tensor[[1024], pl.FP32], alpha: pl.Scalar[pl.FP32], y: pl.Tensor[[1024], pl.FP32],
    out: pl.Out[pl.Tensor[[1024], pl.FP32]],
) -> pl.Tensor[[1024], pl.FP32]:
    u = pl.load(x, [0], [1024])
    v = pl.load(y, [0], [1024])
    out = pl.store(pl.add(pl.mul(u, alpha), v), [0], out)
    return out
```

```c
// Build with -ffp-contract=off: every tile op rounds to fp32, so no FMA fusion.
void axpy_kernel(float* x, float alpha, float* y, float* out, int64_t n) {
    ...
        out[i] = (x[i] * alpha) + y[i];
```

The squared difference `d = pl.sub(x, y); pl.mul(d, d)` lowers to
`(a[i] - b[i]) * (a[i] - b[i])`; no add consumes its product, so its flags
are unchanged. Both kernels are bit-exact against Torch FP32 element-wise ops.

### ReLU and Add + ReLU fusion

The CPU backend supports `tile.relu`. It maps negative values (including
negative infinity) to positive zero, preserves either zero sign and positive
values, and propagates NaNs. NaN payloads and floating-point exception flags
are not part of the CPU contract. Using `x > 0 ? x : 0` or C `fmaxf(x, 0)`
would lose NaNs; neither is a correct replacement. Fast-math flags can also
change these semantics and are not used by the default target.

ReLU of an Add result is inlined in the same element-wise loop, without a
temporary array. The helper takes its operand by value so an expression such
as `a[i] + b[i]` appears once in the C expression. GCC 10.3 can still duplicate
vector additions during SVE if-conversion, so inspect the final assembly when
tuning; changing the C expression alone does not guarantee fewer instructions.
Existing alias, shape,
and live SVE target checks also apply to ReLU and fused calls.

Write ReLU on an explicit Tile using `pl.load`, `pl.relu`, and `pl.store` in
an `@pl.jit.incore` function. Tensor-level `pl.maximum(x, 0)` is a separate
operator and is not added by this change. For correctness comparisons, some
Torch CPU paths normalize negative zero while others preserve it; compare
zero values numerically, NaNs by class, and other FP32 results bit for bit.

For example, this native CPU JIT entry fuses Add and ReLU:

```python
@pl.jit.incore
def add_relu_cpu(
    a: pl.Tensor[[17], pl.FP32], b: pl.Tensor[[17], pl.FP32],
    c: pl.Out[pl.Tensor[[17], pl.FP32]],
) -> pl.Tensor[[17], pl.FP32]:
    x = pl.load(a, [0], [17])
    y = pl.load(b, [0], [17])
    c = pl.store(pl.relu(pl.add(x, y)), [0], c)
    return c


a, b, c = torch.randn(17), torch.randn(17), torch.empty(17)
compiled = add_relu_cpu.compile(
    a, b, c, config=RunConfig(strategy=ir.OptimizationStrategy.CPUSVE)
)
compiled(a, b, c)
assert torch.equal(c, torch.relu(a + b))
```

This uses the imports from the CPU compilation examples above and needs a C
compiler on the host performing the compile. Compile explicit SVE libraries on
the login node before running on compute nodes without a compiler.

### Optional loop blocking

`SVETargetConfig(loop_block_size=128, restrict_writes=True)` enables an optional
portable C tuning path. Full blocks use a fixed-trip-count inner loop, followed
by the ordinary runtime-bounded tail. The C compiler still generates the vector
instructions; no SVE intrinsics or relaxed floating-point flags are introduced.
Tiles smaller than the block size keep one ordinary loop. Both settings default
to disabled because useful block sizes depend on the CPU and working-set size;
measure the generated kernel and the complete callable separately.

`restrict_writes=True` qualifies writable parameters with C `restrict`.
The CPU callable already enforces the required contract: writable buffers must
be disjoint from every other argument, while read-only inputs may alias each
other. Direct callers of the generated C kernel must also honor this contract
when enabling the option. Blocking alone does not impose an aliasing promise.
`loop_block_size` accepts zero (disabled) or powers of two from 16 through 1024.
The selected settings are recorded in the kernel JSON configuration.

`prefetch_distance=1024` with `loop_block_size=128` additionally emits bounded
read prefetches 1024 FP32 elements (4096 bytes) ahead of each block. Only windows
actually loaded from read-only parameters are hinted, including their static
offsets; duplicate windows are hinted once. The guard `n - block > distance`
keeps every hinted address inside the load window, including partial-length
calls. Writable parameters are not prefetched. This uses GCC/Clang
`__builtin_prefetch(..., 0, 3)` and is disabled by default. Its usefulness depends
on the CPU, working set, and operator, so measure it before selecting a target.

## Target Configuration

`SVETargetConfig` (frozen dataclass):

| Field | Default | Meaning |
| ----- | ------- | ------- |
| `vector_bits` | `512` | `-msve-vector-bits`; `None` builds vector-length-agnostic code |
| `compiler` | `"clang"` | Driver recorded in the build config |
| `march` | `"armv8.2-a+sve"` | `-march`; needs `+sme` when `streaming` |
| `opt_level` | `"-O3"` | Optimization flag |
| `interleave` | `False` | `interleave(enable)` instead of `interleave(disable)` in the pragma |
| `streaming` | `False` | Mark kernels `__arm_streaming` (SME hook) |
| `loop_block_size` | `0` | Fixed inner-loop trip count; zero disables blocking |
| `restrict_writes` | `False` | Qualify writable pointers with `restrict`; requires disjoint writable buffers |
| `prefetch_distance` | `0` | Read-only window lookahead in FP32 elements; nonnegative int64, requires blocking |
| `row_sum_accumulators` | `64` | Independent reduction chains; powers of two 1–256; 1 preserves input order |
| `row_sum_acc_dtype` | `"float64"` | Internal RowSum accumulation precision; also accepts `"float32"`; tensors remain FP32 |

`SVETargetConfig.native()` sets `compiler="cc"`, `march="native"`, and
`vector_bits=None`. It is intended for compiling and running on the same host.

A binary built with a fixed `vector_bits` is only correct when the executing
thread runs at exactly that vector length. Linux `prctl(PR_SVE_SET_VL)` can
lower the length per thread for 128/256-bit experiments.

`streaming=True` is the hook for future SME matrix kernels. The kernel gets the
`__arm_streaming` attribute, and the compiler brackets it with
`smstart`/`smstop`. Element-wise kernels use non-streaming mode.

## Build Config

`kernels/sve/<func>.json` describes how to build and call the kernel:

| Key | Content |
| --- | ------- |
| `kernel` / `symbol` / `source` | IR function name, C symbol (`<func>_kernel`), source file |
| `params` | Name, direction, dtype, shape, and `kind` (`"tensor"`, or `"scalar"` with shape `[]`) of each parameter, in call order |
| `n` | Tile length; the value to pass as the trailing `int64_t n` argument |
| `compiler` / `flags` | Compiler driver and flags: those of `SVETargetConfig`, plus `-ffp-contract=off` when an add/sub or RowSum accumulation consumes a product or quotient |
| `streaming` | Whether the kernel is `__arm_streaming` |
| `loop_block_size` / `restrict_writes` | Optional blocking and writable-pointer aliasing settings |
| `prefetch_distance` | Optional bounded input-prefetch lookahead in FP32 elements |
| `return_indices` | Parameter indices aliased by the IR return values, in order |
| `operation` / `row_sum_accumulators` / `row_sum_acc_dtype` | RowSum-only reduction marker, effective accumulator count, and internal precision |

## Single-row RowSum

`tile.row_sum` additionally supports one full FP32 row: read-only input tensors
`[1, N]` are loaded whole at `[0, 0]`, optionally combined by the element-wise
ops above (binary, tile-by-scalar, ReLU), reduced using a `tile.create` scratch
tile, and stored to a distinct output `[1, 1]` at `[0, 0]`. The scratch argument
remains part of the existing IR API; CPU code uses private accumulators rather
than allocating that NPU scratch tile. The element-wise prologue fuses into the
reduction loop, so a dot product `pl.row_sum(pl.mul(x, y), scratch)` emits
`partial[lane] += a[i + lane] * b[i + lane];` without materializing the
products. Each product is still rounded to FP32, as `tile.mul` specifies, before
it is widened into the accumulator. Every input tensor, loaded or not, must have the
reduced shape `[1, N]`, because the C argument `n` bounds all input prefixes.
Exactly one reduction is accepted, followed
only by its store. Multi-row reductions, subwindows, and operators after the
reduction are not supported yet. Element-wise code remains one-dimensional.

`row_sum_accumulators=64` (the default) distributes input across independent
accumulators and combines them with an explicit balanced tree. Tiles shorter
than this count use an ordered scalar loop. Counts must be powers of two from
1 through 256. Internal accumulation defaults to `row_sum_acc_dtype="float64"`
for accuracy, with a final conversion to FP32; inputs and outputs stay FP32.
Select `row_sum_acc_dtype="float32"` for FP32 intermediate rounding. Combining
that setting with `row_sum_accumulators=1` gives the naive input-order FP32
reference. FP64 accumulation can cost more for cache-resident inputs, so measure
both speed and numerical error when selecting a target.

No global fast-math option is used. Grouping and accumulator precision affect
rounding, cancellation, and intermediate overflow; results are not promised
bit-identical to Torch or sequential FP32 accumulation. FP64 reduces error but
is not an exact summation algorithm for arbitrary FP32 inputs. Check against a
high-precision reference as well as timing. NaNs propagate; opposite infinities
produce NaN; a zero-length direct C prefix writes positive zero. The high-level
RowSum input must have positive length.

The C ABI keeps the final `n` argument as the number of input elements to sum;
direct calls may process `0 <= n <= N`. Runtime calls always process the full
row. The checked dispatcher compares complete matrix shapes, including rejecting
`[N, 1]` in place of `[1, N]`, and computes overlap ranges from all dimensions.
An older optional native module falls back to Python checks for matrices until
rebuilt, while continuing to serve its original vector calls.

Element-wise loop blocking and input-prefetch options are rejected for RowSum;
they do not yet describe a reduction loop's scheduling. Streaming kernels are
also rejected for this initial RowSum path.

For example, summing the integers 1 through 17:

```python
@pl.jit.incore
def row_sum_cpu(
    a: pl.Tensor[[1, 17], pl.FP32], c: pl.Out[pl.Tensor[[1, 1], pl.FP32]],
) -> pl.Tensor[[1, 1], pl.FP32]:
    x = pl.load(a, [0, 0], [1, 17])
    scratch = pl.create_tile([1, 17], pl.FP32)
    c = pl.store(pl.row_sum(x, scratch), [0, 0], c)
    return c


a = torch.arange(1, 18, dtype=torch.float32).reshape(1, 17)
c = torch.empty(1, 1)
compiled = row_sum_cpu.compile(
    a, c, config=RunConfig(strategy=ir.OptimizationStrategy.CPUSVE)
)
compiled(a, c)
assert c.item() == 153
```

## Current Limits

Unsupported IR raises `ValueError` that names the function and the construct:

- dtype other than FP32, dynamic shapes, or shapes outside the supported vector/RowSum paths
- partially valid tiles (`valid_shape != shape`) and windows outside the tensor
- operators outside load/store, ReLU, the four binary and four tile-by-scalar
  ops, and the RowSum pattern above
- control flow (`for`/`if`), non-FP32 or non-input scalar parameters, computed
  scalar expressions, and non-InCore functions
- a load from a tensor that an earlier store in the same function wrote
- two stores to one output at different, overlapping windows, because the fused
  loop would reorder them

## Testing

`tests/ut/codegen/test_sve_codegen.py` checks the generated text, the build
config, the target validation, and the rejection messages. It also compiles the
kernel with the host C compiler and compares the results bit for bit against
`numpy` float32 for lengths around one 512-bit vector (1, 15, 16, 17, 1000).
Squared difference, AXPY with a runtime scalar, constant scalars, and dot
products run on the host as well; an AXPY element whose result differs under
FMA contraction checks that `-ffp-contract=off` is applied. SVE instruction
selection and performance must be verified on the target CPU.
