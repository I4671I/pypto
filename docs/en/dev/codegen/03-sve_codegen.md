# SVE Codegen (Kunpeng CPU)

`pypto.ir.sve_codegen` lowers early Tile IR to C kernels for Arm CPUs with SVE,
such as Kunpeng 920F. PyPTO emits portable element-wise or single-row reduction C loops plus the target
flags; the C compiler's loop vectorizer turns the loop into SVE instructions. A single FP32
matrix multiplication uses SME outer products on SME targets and a portable FMA loop elsewhere
(see [Matrix Multiplication](#matrix-multiplication)).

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

The callable accepts contiguous CPU `torch.float32` vectors, the single-row
matrices described in the RowSum section below, and the 2-D matrices of a matmul
kernel. A `pl.Scalar[pl.FP32]`
parameter takes a Python `float` or `int` (not `bool`) at every call, rounded to
float32 as the tile op converts its scalar; one compiled kernel serves every
value. Kernels with scalar parameters always use the checked Python dispatch.
Passing every argument writes outputs in place and returns `None`. Omitting all
`Out` parameters allocates them and returns the IR return values in declared
order. Writable tensors must not overlap any other argument. Autograd tensors,
negative views (such as `complex.conj().imag`), wrong shapes, wrong devices, and
wrong dtypes are rejected before native entry.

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
process; capability bits and thread-local vector lengths are never cached. SME matmul
targets check SME support the same way. Element-wise kernels built with `streaming=True`
remain source-only. NPU platform, distributed execution, compile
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
Matmul kernels and kernels built for an SME target keep the Python path: the
dispatcher knows only the length-`n` ABI, and its target check covers SVE alone.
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

A tile holds its window as it was when it was loaded, but the fused loop
interleaves the stores with the reads. A load from a writable (`Out`/`InOut`)
parameter is therefore read once per iteration into a local declared before any
store to that tensor, so a store to the same element cannot change what later
uses of the tile see. Stores to other tensors cannot change it either, because
writable parameters must not overlap. Across iterations, a store window that starts `d` elements after
a loaded window of the same tensor, with `0 < d < N`, would overwrite elements
that later iterations still load, so it is rejected. Stores at the load's offset,
before it, or at least `N` elements after it are accepted.

| IR | C |
| -- | - |
| Parameter `pl.Tensor[[N], pl.FP32]` | `float* <name>` (the SSA suffix is removed; a name that clashes with a C keyword, a predefined macro such as `linux`, or a `<stdint.h>` name gets a numeric suffix) |
| Parameter `pl.Scalar[pl.FP32]` (input) | `float <name>`, passed by value |
| `tile.load(a, [off], [N], [N])` | `a[i + off]`; for a writable `a`, a local `const float a_in = a[i + off];` declared before any store to `a` |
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
| `link_flags` | `()` | Tuple of extra driver flags placed after the source when the runtime links the library |
| `matmul_engine` | `"auto"` | Matmul kernel: `"auto"` (SME when `march` enables it, else portable), `"sme"`, `"sve"` or `"portable"` |

`SVETargetConfig.native()` sets `compiler="cc"`, `march="native"`, and
`vector_bits=None`. It is intended for compiling and running on the same host.
`SVETargetConfig.sme(compiler)` selects SME matmul kernels; see
[Matrix Multiplication](#matrix-multiplication).

A binary built with a fixed `vector_bits` is only correct when the executing
thread runs at exactly that vector length. Linux `prctl(PR_SVE_SET_VL)` can
lower the length per thread for 128/256-bit experiments.

`streaming=True` gives element-wise kernels the `__arm_streaming` attribute, so
they must be entered in streaming mode. A `ctypes` caller cannot do that, so the
CPU runtime does not execute such kernels. SME matmul kernels keep an ordinary
non-streaming entry instead and reject `streaming=True`.

## Build Config

`kernels/sve/<func>.json` describes how to build and call the kernel:

| Key | Content |
| --- | ------- |
| `kernel` / `symbol` / `source` | IR function name, C symbol (`<func>_kernel`), source file |
| `params` | Name, direction, dtype, shape, and `kind` (`"tensor"`, or `"scalar"` with shape `[]`) of each parameter, in call order |
| `n` | Tile length; the value to pass as the trailing `int64_t n` argument (absent for matmul, whose entry takes only the tensor pointers) |
| `compiler` / `flags` | Compiler driver and flags: those of `SVETargetConfig`, plus `-ffp-contract=off` when an add/sub or RowSum accumulation consumes a product or quotient |
| `link_flags` | `SVETargetConfig.link_flags`, appended to the link command; a portable matmul adds `-lm` for `fmaf` |
| `streaming` | Whether the kernel is `__arm_streaming` |
| `loop_block_size` / `restrict_writes` | Optional blocking and writable-pointer aliasing settings |
| `prefetch_distance` | Optional bounded input-prefetch lookahead in FP32 elements |
| `return_indices` | Parameter indices aliased by the IR return values, in order |
| `operation` / `row_sum_accumulators` / `row_sum_acc_dtype` | `"row_sum"` marker, effective accumulator count, and internal precision |
| `operation` / `engine` / `matmul` | `"matmul"` marker, `"sme"`, `"sve"` or `"portable"`, and `m`/`n`/`k` with the parameter, offset and shape of the `lhs`, `rhs` and `out` windows |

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

## Matrix Multiplication

A single FP32 `tile.matmul` of two loaded windows is supported. The body must be
what `pl.matmul(a, b)` lowers to, or the same explicit tile code: two
`tile.load`s of read-only 2-D parameters, one `tile.matmul` of those tiles, one
`tile.store` of the product into a writable parameter, and the return of the
stored tensor. Every tensor parameter must be a dense row-major array: a
`TensorView` with a DN layout, a non-row-major stride on an axis longer than 1,
or a `valid_shape` smaller than the shape is rejected. The store must be a plain
overwrite, so `pre_relu=True`, `pre_quant` or `atomic=pl.AtomicType.Add` are
rejected too; the explicit defaults `atomic=None_`, `st_phase=Unspecified` and
`pre_relu=False` are accepted.

```python
@pl.jit.incore
def matmul_cpu(
    a: pl.Tensor[[13, 7], pl.FP32], b: pl.Tensor[[7, 19], pl.FP32],
    c: pl.Out[pl.Tensor[[13, 19], pl.FP32]],
) -> pl.Tensor[[13, 19], pl.FP32]:
    x = pl.load(a, [0, 0], [13, 7])
    y = pl.load(b, [0, 0], [7, 19])
    c = pl.store(pl.matmul(x, y), [0, 0], c)
    return c
```

`ConvertTensorToTileOps` pads `pl.matmul` operands to Ascend box sizes (a
`13x7` operand becomes a `16x7` tile with `valid_shape=[13, 7]`). The CPU kernel
reads, multiplies and writes only the valid rectangles. The product sums over the
left operand's valid K; the right operand's valid K may be wider, as `tile.matmul`
allows, and only its first K rows are read. Loads and the store may
start at any static offset: the kernel addresses each window through its origin
and its parameter's row stride, and leaves the rest of the output untouched.

**Numerics.** Every output element is the K-ordered chain
`acc = fmaf(a[i][q], b[q][j], acc)` for `q = 0 .. K-1`, starting from `acc = +0.0`.
Every engine follows it exactly, so their results are bit-identical and do not
depend on `-ffp-contract`. NaN results are the one exception: every engine
produces a NaN, but `FMOPA` writes the default NaN, while `fmaf` and `FMLA` (with
Linux's default `FPCR.DN=0`) keep an input NaN's payload and sign. When more than
one operand is NaN, which one propagates depends on the operand order, which the
compiler may choose, so the SVE and portable engines may differ there as well.
The default NaN is
`0x7fc00000` under Linux's default `FPCR.AH=0`; a `FEAT_AFP` core running with
`FPCR.AH=1` sets its sign bit.
Subnormal, signed-zero, overflow and invalid-operation results agree bit for bit
on the LSKP SME cores we measured. Torch's CPU matmul sums in a different order;
compare with Torch using an error bound, or with the FMA chain bit for bit.

| Engine | Selected when | Kernel |
| ------ | ------------- | ------ |
| `sme` | `march` enables SME, e.g. `SVETargetConfig.sme()` | `FMOPA` outer products accumulated in the four FP32 ZA tiles |
| `sve` | `matmul_engine="sve"` with a `march` that names SVE | `FMLA` by element on packed A and B panels; vector-length agnostic with `vector_bits=None` |
| `portable` | any other target (`native`, `armv8.2-a+sve`) | Row-by-row `fmaf` loop that the C compiler vectorizes along N |

`matmul_engine="auto"`, the default, picks `sme` or `portable` as the table
says and never `sve`, which is used only when named. Any engine can be named:
`"sme"` needs an SME-enabled `march`, and `"sve"` a `march` that names SVE.

The SME kernel computes one `2T x 2T` output block per pass, where `T = SVL / 32`.
Each K step loads two A and two B vectors and issues four `FMOPA`s into
`za0`–`za3`, one load per outer product. Row and column predicates mask
everything beyond `M` and `N`, so every positive shape uses the same loops.

| Step | Where | What |
| ---- | ----- | ---- |
| Pack A | streaming pack routine | `FMOPA` takes A column vectors, which a row-major A stores with a stride, so A is transposed into K-major panels of `2T` rows, zero past `M`. The transposition goes through ZA: for each step of `T` K values the panel's rows are loaded as horizontal slices of `za0` and `za1`, and each vertical slice, one K step of `T` rows, is stored as a contiguous run |
| Pack B | streaming multiply routine (`mm_sme_tiles`) | consecutive K steps of a B column panel are a row stride apart (4 KiB at N = 1024), so B is copied into K-major panels of `2T` columns, zero past `N`, after A's |
| Multiply | streaming multiply routine | K in blocks of 256 steps; within one, A in blocks of four row panels, which every B panel of the block passes in turn. The first K block starts ZA from zero, later ones load the C rows the previous block stored back into ZA |

Storing an FP32 value and loading it back is exact, so the K blocks keep every
output the K-ordered chain of fused multiply-adds. At SVL 512 a packed panel
holds 32 KiB per K block, so the A and B panels in use (64 KiB) fit in L2 but not
in the 32 KiB L1D of the SME cores tested so far. The workspace (A then B, each
padded to whole panels) depends on the run-time SVL, which the entry reads with
`svcntsw()`; one build serves every SVL. It is 64-byte aligned and kept between
calls in a file-scope slot: a call takes the cached block when it is large
enough and otherwise allocates one, and the call that returns its block last
keeps it. Concurrent calls each get their own block. At most one block per
kernel library outlives a call, until the process exits. Both streaming routines
are `__arm_locally_streaming __arm_new("za")`: each keeps the ordinary C calling
convention, and the compiler enters streaming mode and enables ZA around its
body.

```c
__arm_new("za") __arm_locally_streaming
static __attribute__((noinline)) void mm_sme_tiles(float* ap, const float* b, float* c) {
    ...  // copy B into the panels after A's
    for (uint64_t q0 = 0; q0 < 7; q0 += 256) {
        ...  // zero ZA, or load the C rows of the block (q0 > 0)
                    for (uint64_t q = q0; q < q1; ++q) {
                        const svfloat32_t a0 = svld1_f32(all, a_panel + q * panel);
                        const svfloat32_t a1 = svld1_f32(all, a_panel + q * panel + t);
                        const svfloat32_t b0 = svld1_f32(all, b_panel + q * panel);
                        const svfloat32_t b1 = svld1_f32(all, b_panel + q * panel + t);
                        svmopa_za32_f32_m(0, pm0, pn0, a0, b0);
                        svmopa_za32_f32_m(1, pm0, pn1, a0, b1);
                        svmopa_za32_f32_m(2, pm1, pn0, a1, b0);
                        svmopa_za32_f32_m(3, pm1, pn1, a1, b1);
                    }
        ...  // store the ZA rows of the block to C
    }
}

int mm_kernel(const float* restrict a, const float* restrict b, float* restrict c) {
    const uint64_t panel = 2 * svcntsw();
    ...  // take the workspace, call mm_sme_pack_a and mm_sme_tiles, give the workspace back
}
```

The C entry returns 0, or 1 when the workspace cannot be allocated; the CPU
callable then raises `MemoryError`. Inputs may alias each other, but the output
must not overlap either input. Matmul calls always use the checked Python
dispatch, because the optional native dispatcher only knows the length-`n` ABI.

Compile SME kernels with `ir.compile` and an SME target. They need Clang 18 or
later with `compiler-rt`, such as BiSheng Clang 19 on Kunpeng:

```python
target = sve_codegen.SVETargetConfig.sme("/path/to/bisheng/bin/clang")
compiled = ir.compile(program, strategy=ir.OptimizationStrategy.CPUSVE, cpu_target=target)
compiled(a, b, c)
```

`SVETargetConfig.sme()` sets `march="armv8.2-a+sme"`, `vector_bits=None` and
`link_flags=("--rtlib=compiler-rt", "-Wl,-z,defs")`. Non-streaming code keeps the
baseline ISA, so the entry does not need non-streaming SVE. A fixed `vector_bits`
is rejected for SME matmul: Clang applies `-msve-vector-bits` to streaming code as
well, so the streaming routines would assume that SVL while the entry sizes the
workspace for the SVL the CPU reports. The compiler calls
the SME ABI routines `__arm_tpidr2_save` and `__arm_get_current_vg`, which a
libgcc older than GCC 14 lacks; `-z defs` turns a missing routine into a build
error, reported with a hint. Before every call the runtime requires Linux
`HWCAP2_SME` and `HWCAP2_SME_F32F32` and a successful `prctl(PR_SME_GET_VL)` on
the calling thread; any SVL is accepted. `@pl.jit` CPU compilation uses the
native target and therefore the portable engine.

The SVE kernel keeps an output block of 8 rows by two vectors (`2T` columns,
`T = VL / 32`) in 16 Z-register accumulators. Like the SME kernel it first packs
both operands into a cached workspace, A then B, so that every load of the
multiply loop is contiguous; read in place, the 8 rows of A are 8 streams and
consecutive K steps of B a row stride apart.

| Step | Routine | What |
| ---- | ------- | ---- |
| Pack A | `mm_sve_pack_a` | K-major panels of 8 rows, `ap[i0 * K + q * 8 + r] = A[i0 + r][q]`, zero past `M`. Per round it loads `T` K steps of each of the 8 rows, zips row `r` with row `r + 4` and stores four such vectors as 4-float structures (`ST4W`), which lays out the 8 values of one K step after another |
| Pack B | `mm_sve_pack_b` | K-major panels of `2T` columns, zero past `N`, copied by vectors |
| Multiply | `mm_sve_tiles` | per K step two `svld1rq_f32` (`LD1RQW`, four rows each, repeated in every 128-bit segment) and two B vectors; each `svmla_lane_f32` (`FMLA` by element) multiplies a B vector by one row's value. K in blocks of 256 steps; within one, A in blocks of 16 row panels, which every B panel of the block passes in turn. The first K block starts from zero, later ones reload the partial sums from C, which is exact |

Rows past `M` are computed from the zero padding but never loaded or stored;
column predicates mask everything beyond `N`. The workspace is cached between
calls exactly as for the SME kernel, so the SVE entry also returns 1 when it
cannot be allocated. All routines read the vector length with `svcntw()`, so
with `vector_bits=None` one build serves every SVE length, such as the 256-bit
Kunpeng 920F and the 512-bit LSKP cores:

```c
static __attribute__((noinline)) void mm_sve_tiles(const float* restrict ap, float* restrict c) {
    ...
                    for (; q < q4; q += 4) {
                        const svfloat32_t a0_0 = svld1rq_f32(all, a_panel + q * 8);
                        const svfloat32_t a1_0 = svld1rq_f32(all, a_panel + q * 8 + 4);
                        const svfloat32_t b0_0 = svld1_f32(all, b_panel + q * panel);
                        const svfloat32_t b1_0 = svld1_f32(all, b_panel + q * panel + t);
                        acc0_0 = svmla_lane_f32(acc0_0, b0_0, a0_0, 0);
                        acc0_1 = svmla_lane_f32(acc0_1, b1_0, a0_0, 0);
                        ...
}

int mm_kernel(const float* restrict a, const float* restrict b, float* restrict c) {
    const uint64_t panel = 2 * svcntw();
    ...  // take the workspace, call mm_sve_pack_a, mm_sve_pack_b and mm_sve_tiles, give it back
}
```

```python
target = sve_codegen.SVETargetConfig(
    compiler="/path/to/bisheng/bin/clang", vector_bits=None, matmul_engine="sve"
)
compiled = ir.compile(program, strategy=ir.OptimizationStrategy.CPUSVE, cpu_target=target)
```

GCC 10 or later and Clang both provide these SVE intrinsics. As for element-wise
SVE kernels, the runtime requires Linux `HWCAP_SVE` before every call, and a
thread vector length equal to `vector_bits` when that is fixed.

Not supported yet: transposed operands (`a_trans`/`b_trans`, which lower to
`tile.transpose_view`), `tile.matmul_acc`, batched matmul, element-wise ops
before or after the matmul, scalar or non-2-D parameters, and non-FP32 data.
The element-wise `loop_block_size`/`prefetch_distance` options and
`streaming=True` are rejected for matmul kernels.

## Current Limits

Unsupported IR raises `ValueError` that names the function and the construct:

- dtype other than FP32, dynamic shapes, or shapes outside the supported vector, RowSum
  and matmul paths
- element-wise and RowSum loads of partially valid tiles (`valid_shape != shape`;
  matmul accepts padded loads), and windows outside the tensor
- tensor parameters with a non-default `TensorView` (DN layout, a non-row-major stride
  on an axis longer than 1, or a smaller `valid_shape`), and `tile.store` options other
  than the explicit defaults `atomic=None_`, `st_phase=Unspecified` and `pre_relu=False`
- operators outside load/store, ReLU, the four binary and four tile-by-scalar
  ops, and the RowSum and matmul patterns above
- control flow (`for`/`if`), non-FP32 or non-input scalar parameters, computed
  scalar expressions, and non-InCore functions
- a load from a tensor that an earlier store in the same function wrote
- a store window that starts inside a loaded window of the same tensor, after
  the load's offset, because later iterations would load the stored values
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

Matmul tests check the generated SME and portable sources, the window offsets,
the rejected forms, and the SME capability checks. The portable kernel runs on
the host and must match the FP32 FMA chain bit for bit; an emulated reference
(exact FP64 products, round-to-odd sums) supplies those bits. Setting
`PYPTO_TEST_SME_CC` to an SME-capable Clang on an SME host also runs the SME
kernel at SVLs of 128, 256 and 512 bits where the CPU offers them, including
shapes past the 256-step K block and the four-panel row block, and one library
at changing SVLs, so the cached workspace must follow the SVL. On an SVE
host, one vector-length-agnostic SVE kernel per shape runs at vector lengths of
128, 256 and 512 bits where the CPU offers them, including shapes past the
256-step K block and the 16-panel row block, compiled with
`PYPTO_TEST_SVE_CC` (default `cc`), and must match the FMA chain bit for bit;
the thread running it touches no Torch kernel, which may assume the process's
default length. On any AArch64 host whose compiler has the SVE intrinsics, the
kernel's assembly must contain `FMLA` by element.
