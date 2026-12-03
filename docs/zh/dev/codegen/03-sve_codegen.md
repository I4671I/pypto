# SVE Codegen（鲲鹏 CPU）

`pypto.ir.sve_codegen` 把早期 Tile IR lower 成面向带 SVE（可伸缩向量扩展，Scalable Vector
Extension）的 Arm CPU（如鲲鹏 920F）的 C 内核。PyPTO 输出普通的逐元素或单行归约 C 循环和目标编译参数，
由 C 编译器的循环向量化器把循环翻译成 SVE 指令。

## 流水线

```text
@pl.program with InCore functions
  → OptimizationStrategy.CPUSVE   (generic prefix passes + ConvertTensorToTileOps)
  → sve_codegen.generate()
  → kernels/sve/<func>.c  +  kernels/sve/<func>.json
  → clang -O3 -march=armv8.2-a+sve -msve-vector-bits=512
```

`CPUSVE` 先运行与 `Default` 相同的前缀 Pass（`InlineFunctions` 到 `FlattenCallExpr`），再运行
`ConvertTensorToTileOps`，然后停止。`Default` 中此后的每个 Pass 都在做昇腾相关的决策：2-D Tile
布局、片上存储空间与地址、AIC/AIV 拆分、运行时任务依赖。CPU 的 C 内核不需要这些决策。即使启用了
Buffer IR，也会跳过 `LowerTileToBuffer`。

`sve_codegen.lower()` 运行这条流水线时不配置任何 NPU 后端。它继承当前 `PassContext` 的设置，并关闭
仅适用于昇腾的 `TileInnermostDimGranularity` 性能提示，否则这项检查会查询 NPU 后端。

## 用法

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

| 函数 | 作用 |
| ---- | ---- |
| `lower(program, *, dump_passes, passes_dump_dir)` | 运行 `CPUSVE`，返回早期 Tile IR |
| `generate(program, target)` | 为每个 InCore 函数返回 `{相对路径: 内容}` |
| `compile_to_files(program, output_dir, *, target, dump_passes)` | 依次调用 `lower` 和 `generate`，再写出文件 |

CPU 后端接受 InCore 函数，以及不含层级作用域和依赖内核的单个直线型 `@pl.jit` 入口。
后者按一个 InCore CPU 内核处理。多函数编排暂不支持。

## CPU 编译与执行

`ir.compile(program, strategy=ir.OptimizationStrategy.CPUSVE)` 返回 CPU 可调用对象。
默认使用 `SVETargetConfig.native()`（`cc -O3 -march=native`），在 `kernels/sve/` 生成动态库。
这条路径也能在开发用鲲鹏 920 等不支持 SVE 的 Arm 主机上执行；这类执行结果只证明本机 CPU
正确性。`cpu_target=SVETargetConfig(...)` 用于选择显式 SVE 目标。只生成交叉编译源文件时仍使用
`compile_to_files`；生成可执行调用对象时要求本机支持相应目标。

调用对象接受连续的 CPU `torch.float32` 向量，以及下方 RowSum 章节中的单行矩阵。`pl.Scalar[pl.FP32]`
参数每次调用时接受 Python `float` 或 `int`（不接受 `bool`），并像 Tile 算子转换标量那样舍入为
float32；同一个已编译内核可服务任意取值。含标量参数的内核始终走带检查的 Python 调用路径。传入全部参数时原地写入输出并返回 `None`；
省略全部 `Out` 参数时自动分配这些参数，并按 IR 返回值的顺序返回张量。可写张量不能与其他参数
重叠。Autograd 张量及形状、设备、类型不符的参数会在进入原生代码前报错。

直接调用 JIT 时使用 `RunConfig(strategy=ir.OptimizationStrategy.CPUSVE)`：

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

CPU JIT 使用共享的专门化键复用进程内编译对象，键包含源码与闭包常量、形状、dtype、布局和编译选项。
显式输出目录和诊断请求仍重新编译。CPU 动态库跳过昇腾磁盘产物加载器。
每次构建使用独立的动态库路径，避免复用输出目录时
`dlopen` 取到旧库；调用对象在其存活期间保留库句柄。调用对象只预计算固定的参数描述与重叠检查对，
每次仍检查张量属性及当前存储地址，包括同一对象被调整形状或重新绑定存储的情况。
`build.json` 保存编译命令和输出。
显式 SVE 执行会在每次调用前检查 Linux HWCAP 和当前线程的 VL。系统库句柄和函数绑定按需初始化，
并在进程内复用；CPU 能力查询结果和线程向量长度不会被缓存。流式 SME 执行尚未实现。
CPU 路径拒绝 NPU 平台、分布式执行、编译性能分析及 PTOAS 转换记录选项。

### 可选原生 CPU 调用层

对于反复执行、预分配输出的调用，可选的 C++ 调用层将张量校验、实时 SVE 能力 / VL 检查和生成内核
的调用合并到一个原生入口。它使用当前安装的 Torch 头文件和库，通过 `-DPYPTO_BUILD_CPU_RUNTIME=ON`
启用。已安装构建依赖和 Torch 时，可使用以下命令进行可编辑构建：

```bash
source .claude/skills/testing/load-env.sh
python -m pip install --no-build-isolation -e . \
    -Ccmake.define.PYPTO_BUILD_CPU_RUNTIME=ON "-Cbuild.tool-args=-j$PYPTO_BUILD_JOBS"
```

当前 Torch 头文件要求可选模块使用支持 C++20 的编译器；编译器主体仍使用 C++17。
更换 Torch 安装包后需要重建该模块；模块缺失或版本不匹配时使用带检查的 Python 路径。
仅含张量参数、共 1–8 个参数的完整调用使用原生调用。自定义张量子类、自动分配输出及更多参数的调用保留 Python 路径。
每次调用都会重新检查张量属性、当前存储地址及可写内存重叠；显式 SVE 目标还会实时检查 HWCAP 和
线程 VL，不缓存输入地址或能力查询结果。调用层持有生成动态库的引用，并在内核执行期间释放 GIL；
执行期间不得并发调整张量形状或重新绑定存储。

## 逐元素 Lowering 规则

函数体必须是直线代码，`ConvertTensorToTileOps` 处理逐元素张量程序时产生的正是这种形式。所有 Tile
共用同一个一维长度，因此整个函数体融合成一个 `i < n` 的循环。每个 Tile 被内联成关于 `i` 的 C 表达式。
这样做是正确的，因为 Tile 是 SSA 值，且所有受支持的算子都没有副作用。

| IR | C |
| -- | - |
| 参数 `pl.Tensor[[N], pl.FP32]` | `float* <name>`（去掉 SSA 后缀；与 C 关键字、`linux` 等预定义宏或 `<stdint.h>` 名称冲突时追加数字后缀） |
| 参数 `pl.Scalar[pl.FP32]`（输入） | `float <name>`，按值传递 |
| `tile.load(a, [off], [N], [N])` | `a[i + off]` |
| `tile.add` / `tile.sub` / `tile.mul` / `tile.div` | `+` / `-` / `*` / `/` |
| `tile.adds` / `tile.subs` / `tile.muls` / `tile.divs` | `<t> + s` 等；`s` 为标量参数或 FP32 常量 |
| `tile.relu(x)` | 内联辅助函数，返回 `x < 0.0f ? 0.0f : x` |
| `tile.store(t, [off], c)` | `c[i + off] = <t>;` |
| `return c` | 不生成代码，输出原地写回 |

上例生成的内核：

```c
#include <stdint.h>

void vector_add_kernel(float* a, float* b, float* c, int64_t n) {
    #pragma clang loop vectorize(enable) interleave(disable)
    for (int64_t i = 0; i < n; i++) {
        c[i] = a[i] + b[i];
    }
}
```

循环边界 `n` 是运行时参数，因此内核从不假设 Tile 长度是 SVE 向量长度的整数倍，尾部由 SVE 的谓词循环
处理。调用方传入的 `n` 不超过编译配置中记录的 Tile 长度。

带标量操作数的 `pl.mul(x, alpha)`、`pl.add(x, 2.0)` 会降级为 Tile-标量算子（tile-by-scalar op）。
常量先舍入一次为 FP32，再以精确的十六进制字面量输出：`pl.mul(x, 0.1)` 生成
`a[i] * 0x1.99999a0000000p-4f`。`alpha * 2.0` 这类计算得到的标量表达式、非 FP32 标量以及非有限常量
会被拒绝。

### 浮点收缩（contraction）

每个 Tile 算子都会把结果舍入为 FP32。乘积直接参与加减时，C 编译器可能把两者融合为一条 FMA，
从而跳过乘积的舍入：Clang 默认在同一表达式内融合，GCC 默认甚至跨语句融合。常规化简还可能消去两者
之间的算子（`x / 1.0`、`x - 0.0` 化简为 `x`；除以 2 的幂变为乘法；ReLU 变为选择指令），因此仅看相邻
算子并不够：只要某个 `add`/`sub`（含标量版本）或 RowSum 累加的操作数在任意深度含有 `mul`/`div`
（含标量版本），内核就会在编译参数末尾追加 `-ffp-contract=off`，并在文件头注释中说明；其他内核的
编译参数与目标配置完全一致。AXPY 是典型例子：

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

平方差 `d = pl.sub(x, y); pl.mul(d, d)` 降级为 `(a[i] - b[i]) * (a[i] - b[i])`；其中没有加减运算
使用乘积，因此编译参数不变。两种内核的结果都与 Torch FP32 逐元素运算逐位一致。

### ReLU 与 Add + ReLU 融合

CPU 后端支持 `tile.relu`：负数（含负无穷）变为正零，保留两种零的符号及正值，并传播 NaN。
NaN 载荷和浮点异常标志不属于 CPU 约定。`x > 0 ? x : 0` 或 C `fmaxf(x, 0)`
会丢失 NaN，不能作为等价替代。快速浮点选项也可能改变这些语义，默认目标不使用它们。

Add 结果上的 ReLU 会内联到同一个逐元素循环，不产生临时数组。辅助函数按值接收操作数，
因此 `a[i] + b[i]` 等表达式在 C 代码中只出现一次。GCC 10.3 在 SVE 条件转换时仍可能重复生成
向量加法；调优时应检查最终汇编，不能仅凭 C 表达式的改写推断指令减少。
现有的内存重叠、形状及实时 SVE 目标检查保持适用。

在 `@pl.jit.incore` 中用 `pl.load`、`pl.relu`、`pl.store` 操作显式 Tile。
张量级 `pl.maximum(x, 0)` 是另一种算子，本次不增加它。
部分 Torch CPU 路径会将负零变成正零，另一些路径则保留负零；与 Torch 对照时，
零按数值比较，NaN 按类别比较，其余 FP32 结果逐位比较。

例如，以下原生 CPU JIT 入口会融合 Add 与 ReLU：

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

此例复用上方 CPU 编译示例的导入，需要在执行编译的主机上安装 C 编译器。
对于没有编译器的计算节点，应先在登录节点编译显式 SVE 动态库，再到计算节点运行。

### 可选循环分块

`SVETargetConfig(loop_block_size=128, restrict_writes=True)` 启用可选的普通 C
代码调优路径：完整分块使用固定迭代次数的内层循环，剩余元素由运行时长度控制的尾部循环处理。
向量指令仍由 C 编译器生成，不引入 SVE 内建函数或放宽浮点规则的编译选项。
Tile 长度小于分块长度时保留单个普通循环。两项设置默认均关闭，因为适合的分块长度取决于
CPU 和工作集大小；应分别测量生成内核与完整调用的性能。

`restrict_writes=True` 为可写参数添加 C `restrict` 限定符。CPU 可调用对象已经检查相应约定：
可写缓冲区必须与其他所有参数不重叠，只读输入之间可以共享内存。
启用该选项时，直接调用生成的 C 内核也必须满足这一约定；仅启用分块不会增加别名约束。
`loop_block_size` 接受零（关闭）或 16 至 1024 之间的二次幂。内核 JSON 配置记录这两项设置。

同时设置 `prefetch_distance=1024` 和 `loop_block_size=128` 时，会在每个分块前预取其前方
1024 个 FP32 元素（4096 字节）的输入。仅预取实际从只读参数加载的窗口，并计入静态偏移；
相同窗口只提示一次。`n - block > distance` 的保护条件保证提示地址仍在加载窗口内，
包括直接调用内核处理部分长度的情况。可写参数不会被预取。此功能使用 GCC/Clang
`__builtin_prefetch(..., 0, 3)`，默认关闭；收益取决于 CPU、工作集和算子，应实测后选择。

## 目标配置

`SVETargetConfig`（frozen dataclass）：

| 字段 | 默认值 | 含义 |
| ---- | ------ | ---- |
| `vector_bits` | `512` | `-msve-vector-bits`；`None` 表示生成与向量长度无关的代码 |
| `compiler` | `"clang"` | 写入编译配置的编译器 |
| `march` | `"armv8.2-a+sve"` | `-march`；`streaming` 时需包含 `+sme` |
| `opt_level` | `"-O3"` | 优化参数 |
| `interleave` | `False` | 为真时 pragma 使用 `interleave(enable)`，否则为 `interleave(disable)` |
| `streaming` | `False` | 把内核标记为 `__arm_streaming`（SME 接口） |
| `loop_block_size` | `0` | 内层循环的固定迭代次数；零表示关闭分块 |
| `restrict_writes` | `False` | 为可写指针添加 `restrict`；可写缓冲区必须与其他参数不重叠 |
| `prefetch_distance` | `0` | 只读窗口的预取距离，单位为 FP32 元素；需为非负 int64，且启用分块 |
| `row_sum_accumulators` | `64` | 独立累加链数量，接受 1–256 中的二次幂；1 按输入顺序累加 |
| `row_sum_acc_dtype` | `"float64"` | RowSum 内部累加精度，也接受 `"float32"`；张量仍为 FP32 |

`SVETargetConfig.native()` 设置 `compiler="cc"`、`march="native"` 和 `vector_bits=None`，
用于在同一主机上编译并执行。

用固定 `vector_bits` 编译的程序，只有在执行线程的向量长度恰好等于该值时才正确。Linux 的
`prctl(PR_SVE_SET_VL)` 可以按线程调低向量长度，用于 128/256 位实验。

`streaming=True` 是为后续 SME 矩阵内核预留的接口。内核会带上 `__arm_streaming` 属性，编译器在其前后
插入 `smstart`/`smstop`。逐元素内核使用非流式模式。

## 编译配置

`kernels/sve/<func>.json` 描述如何编译和调用内核：

| 键 | 内容 |
| -- | ---- |
| `kernel` / `symbol` / `source` | IR 函数名、C 符号（`<func>_kernel`）、源文件 |
| `params` | 按调用顺序列出每个参数的名称、方向、dtype、形状和 `kind`（`"tensor"`，或形状为 `[]` 的 `"scalar"`） |
| `n` | Tile 长度，即末尾 `int64_t n` 参数应传入的值 |
| `compiler` / `flags` | 编译器和参数：即 `SVETargetConfig` 的参数，加减运算或 RowSum 累加使用乘积或商时另加 `-ffp-contract=off` |
| `streaming` | 内核是否为 `__arm_streaming` |
| `loop_block_size` / `restrict_writes` | 可选循环分块长度与可写指针的别名约定 |
| `prefetch_distance` | 可选的输入预取距离，单位为 FP32 元素，受窗口边界保护 |
| `return_indices` | IR 返回值对应的参数下标，按返回顺序排列 |
| `operation` / `row_sum_accumulators` / `row_sum_acc_dtype` | 仅 RowSum 提供的归约标记、实际累加链数量与内部精度 |

## 单行 RowSum

`tile.row_sum` 支持完整的一行 FP32 数据：只读输入张量 `[1, N]` 在 `[0, 0]` 处整行加载，
可先用上述逐元素算子（二元、Tile-标量、ReLU）组合，再配合 `tile.create` 创建的临时 Tile 求和，
最后写入独立输出 `[1, 1]` 的 `[0, 0]` 处。临时 Tile 保留既有 IR 接口，CPU 内核使用私有累加器，
不实际分配 NPU 的临时 Tile。逐元素前序计算融合进归约循环，因此点积
`pl.row_sum(pl.mul(x, y), scratch)` 生成 `partial[lane] += a[i + lane] * b[i + lane];`，
不会物化乘积数组。按 `tile.mul` 的语义，每个乘积仍先舍入为 FP32，再扩展进累加器。C 参数 `n`
同时限定所有输入的前缀，因此每个输入张量（无论是否被加载）都必须是归约形状 `[1, N]`。
只接受一次归约，其后只能是对应的 store。暂不支持多行归约、子窗口以及归约之后的算子。
逐元素算子仍限定为一维。

默认 `row_sum_accumulators=64` 将输入分散到独立累加链，最后通过显式平衡树合并。
Tile 小于该数量时使用顺序累加，数量须为 1 到 256 中的二次幂。
内部默认 `row_sum_acc_dtype="float64"`，最后转回 FP32，输入和输出张量均保持 FP32。
选择 `row_sum_acc_dtype="float32"` 可保留 FP32 中间舍入，再搭配
`row_sum_accumulators=1` 即为按输入顺序求和的朴素 FP32 参考实现。
FP64 累加在缓存内的小输入上可能更慢，选择时需同时测量速度和数值误差。

此路径不使用全局 fast-math。分组和累加精度会影响舍入、相消和中间溢出，
因此不保证与 Torch 或顺序 FP32 累加逐位一致。FP64 可降低误差，但对任意 FP32
输入并非精确求和算法，仍应与高精度参考比较。NaN 传播，正负无穷相加产生 NaN。
直接调用 C 内核处理零长度前缀时写入正零，高层输入长度必须大于零。

C 接口最后的 `n` 表示求和的输入元素数量，直接调用可处理 `0 <= n <= N` 的前缀，
运行时固定处理完整的一行。检查器比较完整矩阵形状，拒绝用 `[N, 1]` 替代 `[1, N]`，
并用所有维度计算内存重叠范围。旧版可选原生模块在重编前，矩阵调用回退到 Python 检查，
原有向量调用继续使用原生模块。逐元素分块与预取设置暂不适用于归约，RowSum 会明确拒绝它们，首版也不支持流式（streaming）内核。

例如，计算 1 到 17 的和：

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

## 当前限制

遇到不支持的 IR 时抛出 `ValueError`，错误信息包含函数名和具体结构：

- FP32 以外的 dtype、动态形状，以及上述向量/RowSum 路径以外的形状
- 部分有效的 Tile（`valid_shape != shape`）以及超出张量范围的窗口
- load/store、ReLU、上述四个二元算子和四个 Tile-标量算子以及上述 RowSum 模式以外的算子
- 控制流（`for`/`if`）、非 FP32 或非输入的标量参数、计算得到的标量表达式、非 InCore 函数
- 同一函数中，从此前已被 store 写过的张量再次 load
- 向同一输出写入偏移不同且相互重叠的两个窗口，因为融合后的循环会打乱它们的先后顺序

## 测试

`tests/ut/codegen/test_sve_codegen.py` 检查生成的代码文本、编译配置、目标配置校验和报错信息。它还会用
主机 C 编译器编译内核，并在 512 位向量附近的长度（1、15、16、17、1000）上与 `numpy` float32 结果逐位
比对。平方差、带运行时标量的 AXPY、常量标量和点积同样在主机上执行；其中一个 AXPY 元素在 FMA 收缩下
结果会不同，用于确认 `-ffp-contract=off` 确实生效。SVE 指令选择和性能需要在目标 CPU 上验证。
