# SVE Codegen（鲲鹏 CPU）

`pypto.ir.sve_codegen` 把早期 Tile IR lower 成面向带 SVE（可伸缩向量扩展，Scalable Vector
Extension）的 Arm CPU（如鲲鹏 920F）的 C 内核。PyPTO 只输出普通的逐元素 C 循环和目标编译参数，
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

调用对象接受连续的一维 CPU `torch.float32` 张量。传入全部参数时原地写入输出并返回 `None`；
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
显式 SVE 执行会在调用前检查 Linux HWCAP 和当前线程的 VL。流式 SME 执行尚未实现。
CPU 路径拒绝 NPU 平台、分布式执行、编译性能分析及 PTOAS 转换记录选项。

## Lowering 规则

函数体必须是直线代码，`ConvertTensorToTileOps` 处理逐元素张量程序时产生的正是这种形式。所有 Tile
共用同一个一维长度，因此整个函数体融合成一个 `i < n` 的循环。每个 Tile 被内联成关于 `i` 的 C 表达式。
这样做是正确的，因为 Tile 是 SSA 值，且所有受支持的算子都没有副作用。

| IR | C |
| -- | - |
| 参数 `pl.Tensor[[N], pl.FP32]` | `float* <name>`（去掉 SSA 后缀） |
| `tile.load(a, [off], [N], [N])` | `a[i + off]` |
| `tile.add` / `tile.sub` / `tile.mul` / `tile.div` | `+` / `-` / `*` / `/` |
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
| `params` | 按调用顺序列出每个张量参数的名称、方向、dtype 和形状 |
| `n` | Tile 长度，即末尾 `int64_t n` 参数应传入的值 |
| `compiler` / `flags` | 来自 `SVETargetConfig` 的编译器和参数 |
| `streaming` | 内核是否为 `__arm_streaming` |
| `return_indices` | IR 返回值对应的参数下标，按返回顺序排列 |

## 当前限制

遇到不支持的 IR 时抛出 `ValueError`，错误信息包含函数名和具体结构：

- FP32 以外的 dtype、非一维张量、动态形状
- 部分有效的 Tile（`valid_shape != shape`）以及超出张量范围的窗口
- load、store 和上述四个二元算子以外的算子
- 控制流（`for`/`if`）、标量参数、非 InCore 函数
- 同一函数中，从此前已被 store 写过的张量再次 load
- 向同一输出写入偏移不同且相互重叠的两个窗口，因为融合后的循环会打乱它们的先后顺序

## 测试

`tests/ut/codegen/test_sve_codegen.py` 检查生成的代码文本、编译配置、目标配置校验和报错信息。它还会用
主机 C 编译器编译内核，并在 512 位向量附近的长度（1、15、16、17、1000）上与 `numpy` float32 结果逐位
比对。SVE 指令选择和性能需要在目标 CPU 上验证。
