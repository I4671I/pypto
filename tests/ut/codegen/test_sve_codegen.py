# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Unit tests for the Kunpeng SVE C code generator (pypto.ir.sve_codegen)."""

import ctypes
import json
import platform
import re
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pypto.language as pl
import pytest
import torch
from pypto import CacheConfig, ir
from pypto.ir import cpu_program, sve_codegen
from pypto.ir.cpu_program import _check_execution_target
from pypto.pypto_core import backend, passes
from pypto.runtime import RunConfig


def _vector_add(n: int):
    @pl.program
    class VectorAdd:
        @pl.function(type=pl.FunctionType.InCore)
        def vector_add(
            self,
            a: pl.Tensor[[n], pl.FP32],
            b: pl.Tensor[[n], pl.FP32],
            c: pl.Out[pl.Tensor[[n], pl.FP32]],
        ) -> pl.Tensor[[n], pl.FP32]:
            a_part = pl.tensor.slice(a, [n], [0])
            b_part = pl.tensor.slice(b, [n], [0])
            result = pl.add(a_part, b_part)
            c = pl.tensor.assemble(c, result, [0])
            return c

    return VectorAdd


def _lower(program):
    # sve_codegen.lower never configures an NPU backend; the autouse
    # _reset_backend_singleton fixture guarantees none is left over either.
    return sve_codegen.lower(program)


def _basic_program(n: int, kind: str):
    if kind == "copy":

        @pl.program
        class Copy:
            @pl.function(type=pl.FunctionType.InCore)
            def copy(
                self,
                a: pl.Tensor[[n], pl.FP32],
                c: pl.Out[pl.Tensor[[n], pl.FP32]],
            ) -> pl.Tensor[[n], pl.FP32]:
                x = pl.load(a, [0], [n])
                c = pl.store(x, [0], c)
                return c

        return Copy
    if kind == "sub":

        @pl.program
        class Sub:
            @pl.function(type=pl.FunctionType.InCore)
            def sub(
                self,
                a: pl.Tensor[[n], pl.FP32],
                b: pl.Tensor[[n], pl.FP32],
                c: pl.Out[pl.Tensor[[n], pl.FP32]],
            ) -> pl.Tensor[[n], pl.FP32]:
                x = pl.load(a, [0], [n])
                y = pl.load(b, [0], [n])
                c = pl.store(pl.sub(x, y), [0], c)
                return c

        return Sub
    if kind == "mul":

        @pl.program
        class Mul:
            @pl.function(type=pl.FunctionType.InCore)
            def mul(
                self,
                a: pl.Tensor[[n], pl.FP32],
                b: pl.Tensor[[n], pl.FP32],
                c: pl.Out[pl.Tensor[[n], pl.FP32]],
            ) -> pl.Tensor[[n], pl.FP32]:
                x = pl.load(a, [0], [n])
                y = pl.load(b, [0], [n])
                c = pl.store(pl.mul(x, y), [0], c)
                return c

        return Mul

    @pl.program
    class Div:
        @pl.function(type=pl.FunctionType.InCore)
        def div(
            self,
            a: pl.Tensor[[n], pl.FP32],
            b: pl.Tensor[[n], pl.FP32],
            c: pl.Out[pl.Tensor[[n], pl.FP32]],
        ) -> pl.Tensor[[n], pl.FP32]:
            x = pl.load(a, [0], [n])
            y = pl.load(b, [0], [n])
            c = pl.store(pl.div(x, y), [0], c)
            return c

    return Div


@pytest.mark.parametrize("kind", ["copy", "sub", "mul", "div"])
@pytest.mark.parametrize("n", [1, 15, 16, 17, 31, 32, 33, 129, 513, 1000, 1025, 2049])
@pytest.mark.parametrize("block,distance", [(0, 0), (128, 1024), (64, 512), (128, 256)])
def test_basic_ops_independent_fp32_results_tails_and_checks(tmp_path, kind, n, block, distance):
    target = sve_codegen.SVETargetConfig(
        compiler="cc",
        march="native",
        vector_bits=None,
        loop_block_size=block,
        restrict_writes=bool(block),
        prefetch_distance=distance,
    )
    compiled = ir.compile(
        _basic_program(n, kind),
        strategy=ir.OptimizationStrategy.CPUSVE,
        cpu_target=target,
        output_dir=str(tmp_path),
        dump_passes=False,
    )
    assert isinstance(compiled, cpu_program.CPUCompiledProgram)
    patterns = np.array(
        [
            0,
            0x80000000,
            1,
            0x80000001,
            0x007FFFFF,
            0x00800000,
            0x7F7FFFFF,
            0xFF7FFFFF,
            0x7F800000,
            0xFF800000,
            0x7FC00001,
            0xFFC00001,
            0x3F800000,
            0xBF800000,
            0x40000000,
            0x3EAAAAAB,
        ],
        dtype=np.uint32,
    ).view(np.float32)
    a_values = np.resize(patterns, n).copy()
    b_values = np.resize(np.roll(patterns, 5), n).copy()
    a = torch.from_numpy(np.concatenate((np.zeros(1, dtype=np.float32), a_values)))[1:]
    b = torch.from_numpy(b_values)
    storage = torch.full((n + 2,), -12345.0)
    c = storage[1 : n + 1]
    inputs = (a,) if kind == "copy" else (a, b)
    with np.errstate(all="ignore"):
        reference = {
            "copy": lambda: a_values.copy(),
            "sub": lambda: a_values - b_values,
            "mul": lambda: a_values * b_values,
            "div": lambda: a_values / b_values,
        }[kind]()
    expected = torch.from_numpy(reference)
    original = [x.view(torch.int32).clone() for x in inputs]

    def check(actual, wanted):
        if kind == "copy":
            assert torch.equal(actual.view(torch.int32), wanted.view(torch.int32))
        else:
            nan = torch.isnan(wanted)
            assert torch.equal(torch.isnan(actual), nan)
            assert torch.equal(actual[~nan].view(torch.int32), wanted[~nan].view(torch.int32))

    # Exercise the installed native dispatcher and the checked Python path.
    installed = compiled._native_dispatch
    for dispatch in (installed, None):
        compiled._native_dispatch = dispatch
        compiled(*inputs, c)
        check(c, expected)
        allocated = compiled(*inputs)
        assert isinstance(allocated, torch.Tensor)
        check(allocated, expected)
        with pytest.raises(ValueError, match="overlaps"):
            compiled(*inputs, a)
        with pytest.raises(ValueError, match="shape"):
            compiled(*inputs, torch.empty(n + 1))
        with pytest.raises(ValueError, match="float32"):
            compiled(*inputs, c.double())
        with pytest.raises(ValueError, match="requires_grad"):
            compiled(*inputs, c.clone().requires_grad_())
    for count in sorted({0, 1, min(15, n), min(16, n), min(17, n), n - 1, n}):
        storage.fill_(-12345.0)
        compiled._kernel(*(x.data_ptr() for x in inputs), c.data_ptr(), count)
        check(c[:count], expected[:count])
        assert torch.all(c[count:] == -12345.0)
        assert storage[0].item() == -12345.0 and storage[-1].item() == -12345.0
    for value, before in zip(inputs, original):
        assert torch.equal(value.view(torch.int32), before)


def _row_sum(n: int, rows: int = 1, offset: int = 0):
    @pl.program
    class RowSum:
        @pl.function(type=pl.FunctionType.InCore)
        def row_sum(
            self,
            a: pl.Tensor[[rows, n + offset], pl.FP32],
            c: pl.Out[pl.Tensor[[rows, 1], pl.FP32]],
        ) -> pl.Tensor[[rows, 1], pl.FP32]:
            x = pl.load(a, [0, offset], [rows, n])
            scratch = pl.create_tile([rows, n], pl.FP32)
            c = pl.store(pl.row_sum(x, scratch), [0, 0], c)
            return c

    return RowSum


@pytest.mark.parametrize("count", [1, 16, 64, 256])
@pytest.mark.parametrize("n", [1, 17, 63, 64, 65, 257])
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_row_sum_integer_results_and_partial_prefix(tmp_path, n, count, precision):
    target = sve_codegen.SVETargetConfig(
        compiler="cc",
        march="native",
        vector_bits=None,
        row_sum_accumulators=count,
        row_sum_acc_dtype=precision,
    )
    compiled = ir.compile(
        _row_sum(n),
        strategy=ir.OptimizationStrategy.CPUSVE,
        cpu_target=target,
        output_dir=str(tmp_path),
        dump_passes=False,
    )
    assert isinstance(compiled, cpu_program.CPUCompiledProgram)
    a = torch.arange(1, n + 1, dtype=torch.float32).reshape(1, n)
    storage = torch.full((3,), -12345.0)
    c = storage[1:2].reshape(1, 1)
    compiled(a, c)
    assert c.item() == n * (n + 1) // 2
    allocated = compiled(a)
    assert isinstance(allocated, torch.Tensor)
    assert allocated.shape == (1, 1)
    assert torch.equal(allocated, c)
    for length in sorted({0, 1, min(15, n), min(16, n), min(17, n), n - 1, n}):
        compiled._kernel(a.data_ptr(), c.data_ptr(), length)
        assert c.item() == length * (length + 1) // 2
        assert storage[0].item() == -12345.0 and storage[2].item() == -12345.0


@pytest.mark.parametrize("runtime", ["installed", "missing", "older"])
def test_row_sum_checks_full_shapes_and_storage_on_every_call(tmp_path, monkeypatch, runtime):
    if runtime != "installed":
        module = None if runtime == "missing" else SimpleNamespace()
        monkeypatch.setattr(cpu_program, "_native_cpu_runtime", lambda version: module)
    compiled = ir.compile(
        _row_sum(17),
        strategy=ir.OptimizationStrategy.CPUSVE,
        output_dir=str(tmp_path),
        dump_passes=False,
    )
    assert isinstance(compiled, cpu_program.CPUCompiledProgram)
    a = torch.arange(1, 18, dtype=torch.float32).reshape(1, 17)
    c = torch.empty(1, 1)
    if runtime != "installed":
        assert compiled._native_dispatch is None
    compiled(a, c)
    assert c.item() == 153
    for bad in (a.reshape(17), a.reshape(17, 1), torch.empty(1, 34)[:, ::2]):
        with pytest.raises(ValueError, match="shape"):
            compiled(bad, c)
    with pytest.raises(ValueError, match="shape"):
        compiled(a, c.reshape(1))
    with pytest.raises(ValueError, match="float32"):
        compiled(a.double(), c)
    with pytest.raises(ValueError, match="requires_grad"):
        compiled(a.clone().requires_grad_(), c)
    with pytest.raises(ValueError, match="overlaps"):
        compiled(a, a[:, -1:])
    a.resize_(17, 1)
    with pytest.raises(ValueError, match="shape"):
        compiled(a, c)
    replacement = torch.full((1, 17), 2.0)
    a.set_(replacement.untyped_storage(), 0, (1, 17), (17, 1))
    compiled(a, c)
    assert c.item() == 34
    native = compiled._native_dispatch
    if native is not None:
        del compiled
        native(a, c)
        assert c.item() == 34


def test_row_sum_jit_and_nonfinite_values(tmp_path):
    @pl.jit.incore
    def row_sum(
        a: pl.Tensor[[1, 257], pl.FP32],
        c: pl.Out[pl.Tensor[[1, 1], pl.FP32]],
    ) -> pl.Tensor[[1, 1], pl.FP32]:
        x = pl.load(a, [0, 0], [1, 257])
        scratch = pl.create_tile([1, 257], pl.FP32)
        c = pl.store(pl.row_sum(x, scratch), [0, 0], c)
        return c

    a, c = torch.zeros(1, 257), torch.empty(1, 1)
    compiled = row_sum.compile(
        a, c, config=RunConfig(strategy=ir.OptimizationStrategy.CPUSVE, save_kernels_dir=str(tmp_path))
    )
    for index in (0, 16, 63, 64, 256):
        a.zero_()
        a[0, index] = float("nan")
        compiled(a, c)
        assert torch.isnan(c).item()
    a.zero_()
    a[0, 0] = float("inf")
    compiled(a, c)
    assert c.item() == float("inf")
    a[0, 256] = -float("inf")
    compiled(a, c)
    assert torch.isnan(c).item()
    a.fill_(-0.0)
    compiled(a, c)
    assert c.item() == 0 and not torch.signbit(c).item()


def test_row_sum_codegen_contract_and_rejections():
    files = sve_codegen.generate(_lower(_row_sum(257)))
    config = json.loads(files["kernels/sve/row_sum.json"])
    assert [p["shape"] for p in config["params"]] == [[1, 257], [1, 1]]
    assert config["n"] == 257 and config["return_indices"] == [1]
    assert config["operation"] == "row_sum" and config["row_sum_accumulators"] == 64
    assert config["row_sum_acc_dtype"] == "float64"
    with pytest.raises(ValueError, match="single row"):
        sve_codegen.generate(_lower(_row_sum(17, rows=2)))
    with pytest.raises(ValueError, match="full input row"):
        sve_codegen.generate(_lower(_row_sum(17, offset=1)))
    with pytest.raises(ValueError, match="blocking/prefetch"):
        sve_codegen.generate(_lower(_row_sum(17)), sve_codegen.SVETargetConfig(loop_block_size=128))
    for bad in (0, 3, 512, True):
        with pytest.raises(ValueError, match="row_sum_accumulators"):
            sve_codegen.SVETargetConfig(row_sum_accumulators=bad)
    with pytest.raises(ValueError, match="row_sum_acc_dtype"):
        sve_codegen.SVETargetConfig(row_sum_acc_dtype="float16")
    with pytest.raises(ValueError, match="non-streaming"):
        sve_codegen.generate(
            _lower(_row_sum(17)), sve_codegen.SVETargetConfig(streaming=True, march="armv9-a+sme")
        )


def test_row_sum_fp64_accumulation_recovers_small_terms(tmp_path):
    target = sve_codegen.SVETargetConfig(
        compiler="cc", march="native", vector_bits=None, row_sum_acc_dtype="float64"
    )
    compiled = ir.compile(
        _row_sum(257),
        strategy=ir.OptimizationStrategy.CPUSVE,
        cpu_target=target,
        output_dir=str(tmp_path),
        dump_passes=False,
    )
    a, c = torch.ones(1, 257), torch.empty(1, 1)
    a[0, 0], a[0, -1] = 1e8, -1e8
    compiled(a, c)
    assert c.item() == 255
    # Subnormal FP32 inputs survive widening and the final narrowing.
    a.fill_(torch.finfo(torch.float32).smallest_normal / 2)
    compiled(a, c)
    assert c.item() == 257 * torch.finfo(torch.float32).smallest_normal / 2


def test_row_sum_output_first_and_reserved_identifiers(tmp_path):
    @pl.program
    class Reordered:
        @pl.function(type=pl.FunctionType.InCore)
        def row_sum(
            self,
            sum: pl.Out[pl.Tensor[[1, 1], pl.FP32]],
            partial: pl.Tensor[[1, 17], pl.FP32],
        ) -> pl.Tensor[[1, 1], pl.FP32]:
            x = pl.load(partial, [0, 0], [1, 17])
            scratch = pl.create_tile([1, 17], pl.FP32)
            sum = pl.store(pl.row_sum(x, scratch), [0, 0], sum)
            return sum

    compiled = ir.compile(
        Reordered,
        strategy=ir.OptimizationStrategy.CPUSVE,
        output_dir=str(tmp_path),
        dump_passes=False,
    )
    a, c = torch.ones(1, 17), torch.empty(1, 1)
    compiled(c, a)
    assert c.item() == 17
    allocated = compiled(a)
    assert isinstance(allocated, torch.Tensor) and allocated.item() == 17


def _relu_program(n: int, fused: bool):
    if fused:

        @pl.program
        class AddReLU:
            @pl.function(type=pl.FunctionType.InCore)
            def add_relu(
                self,
                a: pl.Tensor[[n], pl.FP32],
                b: pl.Tensor[[n], pl.FP32],
                c: pl.Out[pl.Tensor[[n], pl.FP32]],
            ) -> pl.Tensor[[n], pl.FP32]:
                x = pl.load(a, [0], [n])
                y = pl.load(b, [0], [n])
                result = pl.relu(pl.add(x, y))
                c = pl.store(result, [0], c)
                return c

        return AddReLU

    @pl.program
    class ReLU:
        @pl.function(type=pl.FunctionType.InCore)
        def relu(
            self,
            a: pl.Tensor[[n], pl.FP32],
            c: pl.Out[pl.Tensor[[n], pl.FP32]],
        ) -> pl.Tensor[[n], pl.FP32]:
            x = pl.load(a, [0], [n])
            c = pl.store(pl.relu(x), [0], c)
            return c

    return ReLU


@pytest.mark.parametrize("fused", [False, True])
def test_relu_codegen_fuses_without_temporary_arrays(fused):
    name = "add_relu" if fused else "relu"
    files = sve_codegen.generate(_lower(_relu_program(17, fused)))
    source = files[f"kernels/sve/{name}.c"]
    assert source.count("static inline float pypto_cpu_relu(") == 1
    assert source.count("for (int64_t i") == 1
    expression = "a[i] + b[i]" if fused else "a[i]"
    assert f"c[i] = pypto_cpu_relu({expression});" in source
    assert "malloc" not in source


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("block_size", [0, 128])
@pytest.mark.parametrize("n", [1, 15, 16, 17, 31, 32, 33, 127, 128, 129, 1000])
def test_relu_cpu_results_and_partial_tail(tmp_path, n, block_size, fused):
    target = sve_codegen.SVETargetConfig(
        compiler="cc",
        march="native",
        vector_bits=None,
        loop_block_size=block_size,
        restrict_writes=bool(block_size),
    )
    compiled = ir.compile(
        _relu_program(n, fused),
        strategy=ir.OptimizationStrategy.CPUSVE,
        cpu_target=target,
        output_dir=str(tmp_path),
        dump_passes=False,
    )
    assert isinstance(compiled, cpu_program.CPUCompiledProgram)
    patterns = np.array(
        [
            0,
            0x80000000,
            1,
            0x80000001,
            0x007FFFFF,
            0x00800000,
            0x7F7FFFFF,
            0xFF7FFFFF,
            0x7F800000,
            0xFF800000,
            0x7FC00001,
            0xFFC00001,
            0x3F800000,
            0xBF800000,
        ],
        dtype=np.uint32,
    ).view(np.float32)
    input_values = np.resize(patterns, n).copy()
    a = torch.from_numpy(np.concatenate((np.zeros(1, dtype=np.float32), input_values)))[1:]
    b = torch.zeros_like(a)
    storage = torch.full((n + 33,), -12345.0)
    c = storage[1 : n + 1]
    inputs = (a, b) if fused else (a,)
    # An FP32 add can change -0 + +0 to +0; the reference rounds before ReLU.
    preactivation = (input_values + np.float32(0)) if fused else input_values
    expected = torch.from_numpy(np.where(preactivation < 0, np.float32(0), preactivation))
    mask = torch.isnan(expected)
    compiled(*inputs, c)
    assert torch.equal(torch.isnan(c), mask)
    assert torch.equal(c[~mask].view(torch.int32), expected[~mask].view(torch.int32))
    assert torch.all(storage[n + 1 :] == -12345.0)
    for count in sorted({0, 1, 15, 16, 17, 127, 128, 129, n}):
        if count > n:
            continue
        storage.fill_(-12345.0)
        compiled._kernel(*(x.data_ptr() for x in inputs), c.data_ptr(), count)
        assert torch.equal(torch.isnan(c[:count]), mask[:count])
        valid = ~mask[:count]
        assert torch.equal(c[:count][valid].view(torch.int32), expected[:count][valid].view(torch.int32))
        assert torch.all(storage[count + 1 :] == -12345.0)
        assert storage[0] == -12345.0
    # Allocating and preallocated-output calls must implement the same math.
    allocated = compiled(*inputs)
    assert isinstance(allocated, torch.Tensor)
    assert torch.equal(torch.isnan(allocated), mask)
    assert torch.equal(allocated[~mask].view(torch.int32), expected[~mask].view(torch.int32))
    with pytest.raises(ValueError, match="overlap"):
        compiled(*inputs, a)


def test_relu_jit_and_helper_identifier_collision(tmp_path):
    @pl.jit.incore
    def shifted_relu(
        pypto_cpu_relu: pl.Tensor[[130], pl.FP32],
        c: pl.Out[pl.Tensor[[129], pl.FP32]],
    ) -> pl.Tensor[[129], pl.FP32]:
        x = pl.load(pypto_cpu_relu, [1], [129])
        c = pl.store(pl.relu(x), [0], c)
        return c

    a, c = torch.randn(130), torch.empty(129)
    config = RunConfig(strategy=ir.OptimizationStrategy.CPUSVE, save_kernels_dir=str(tmp_path))
    compiled = shifted_relu.compile(a, c, config=config)
    assert isinstance(compiled, cpu_program.CPUCompiledProgram)
    compiled(a, c)
    assert torch.equal(c, torch.relu(a[1:]))
    shifted_relu(a, c, config=config)
    assert torch.equal(c, torch.relu(a[1:]))


@pytest.mark.parametrize("block_size", [0, 128])
def test_relu_result_can_be_reused_and_chained(tmp_path, block_size):
    @pl.program
    class Reused:
        @pl.function(type=pl.FunctionType.InCore)
        def reused(
            self,
            a: pl.Tensor[[130], pl.FP32],
            b: pl.Tensor[[129], pl.FP32],
            c: pl.Out[pl.Tensor[[129], pl.FP32]],
            d: pl.Out[pl.Tensor[[129], pl.FP32]],
        ) -> tuple[pl.Tensor[[129], pl.FP32], pl.Tensor[[129], pl.FP32]]:
            x = pl.load(a, [1], [129])
            y = pl.load(b, [0], [129])
            positive = pl.relu(x)
            shifted = pl.add(positive, y)
            c = pl.store(positive, [0], c)
            d = pl.store(shifted, [0], d)
            return c, d

    target = sve_codegen.SVETargetConfig(
        compiler="cc",
        march="native",
        vector_bits=None,
        loop_block_size=block_size,
        restrict_writes=bool(block_size),
    )
    compiled = ir.compile(
        Reused,
        strategy=ir.OptimizationStrategy.CPUSVE,
        cpu_target=target,
        output_dir=str(tmp_path),
        dump_passes=False,
    )
    assert isinstance(compiled, cpu_program.CPUCompiledProgram)
    a, b, c, d = torch.randn(130), torch.randn(129), torch.empty(129), torch.empty(129)
    compiled(a, b, c, d)
    reference = torch.relu(a[1:])
    assert torch.equal(c, reference)
    assert torch.equal(d, reference + b)
    allocated = compiled(a, b)
    assert isinstance(allocated, tuple)
    assert torch.equal(allocated[0], reference)
    assert torch.equal(allocated[1], reference + b)


def test_vector_add_matches_reference_kernel():
    """The default target reproduces the reference Vector Add kernel line for line."""
    files = sve_codegen.generate(_lower(_vector_add(1000)))

    assert sorted(files) == ["kernels/sve/vector_add.c", "kernels/sve/vector_add.json"]
    assert files["kernels/sve/vector_add.c"] == (
        "// Generated by pypto.ir.sve_codegen from InCore function 'vector_add'.\n"
        "// Processes elements [0, n); callers pass n <= 1000, the tile length.\n"
        "#include <stdint.h>\n"
        "\n"
        "void vector_add_kernel(float* a, float* b, float* c, int64_t n) {\n"
        "    #pragma clang loop vectorize(enable) interleave(disable)\n"
        "    for (int64_t i = 0; i < n; i++) {\n"
        "        c[i] = a[i] + b[i];\n"
        "    }\n"
        "}\n"
    )


def test_build_config_records_target_and_signature():
    files = sve_codegen.generate(_lower(_vector_add(16)))
    config = json.loads(files["kernels/sve/vector_add.json"])

    assert config["symbol"] == "vector_add_kernel"
    assert config["source"] == "vector_add.c"
    assert config["n"] == 16
    assert config["compiler"] == "clang"
    assert config["flags"] == ["-O3", "-march=armv8.2-a+sve", "-msve-vector-bits=512"]
    assert config["streaming"] is False
    assert [(p["name"], p["direction"], p["dtype"], p["shape"]) for p in config["params"]] == [
        ("a", "In", "fp32", [16]),
        ("b", "In", "fp32", [16]),
        ("c", "Out", "fp32", [16]),
    ]


@pytest.mark.parametrize("block_size", [-1, 1, 17, 2048, True, 128.0])
def test_loop_block_size_rejects_invalid_settings(block_size):
    with pytest.raises(ValueError, match="loop_block_size"):
        sve_codegen.SVETargetConfig(loop_block_size=block_size)


@pytest.mark.parametrize("restrict_writes", ["yes", 1, None])
def test_restrict_writes_requires_boolean(restrict_writes):
    with pytest.raises(ValueError, match="restrict_writes"):
        sve_codegen.SVETargetConfig(restrict_writes=restrict_writes)


@pytest.mark.parametrize("distance", [-1, True, 1.5, 2**63])
def test_prefetch_distance_rejects_invalid_values(distance):
    with pytest.raises(ValueError, match="prefetch_distance"):
        sve_codegen.SVETargetConfig(loop_block_size=128, prefetch_distance=distance)


def test_prefetch_requires_blocking_and_hints_only_loaded_inputs():
    with pytest.raises(ValueError, match="requires a nonzero loop_block_size"):
        sve_codegen.SVETargetConfig(prefetch_distance=1024)
    target = sve_codegen.SVETargetConfig(loop_block_size=128, prefetch_distance=256)
    files = sve_codegen.generate(_lower(_vector_add(1000)), target)
    source = files["kernels/sve/vector_add.c"]
    assert source.count("__builtin_prefetch") == 2
    assert "__builtin_prefetch(a + block + 256, 0, 3)" in source
    assert "__builtin_prefetch(b + block + 256, 0, 3)" in source
    assert "__builtin_prefetch(c" not in source
    assert json.loads(files["kernels/sve/vector_add.json"])["prefetch_distance"] == 256


def test_prefetched_window_keeps_offsets_and_partial_lengths(tmp_path):
    @pl.program
    class Window:
        @pl.function(type=pl.FunctionType.InCore)
        def window(
            self,
            a: pl.Tensor[[1033], pl.FP32],
            c: pl.Out[pl.Tensor[[1041], pl.FP32]],
        ) -> pl.Tensor[[1041], pl.FP32]:
            x = pl.load(a, [8], [1025])
            c = pl.store(pl.relu(x), [16], c)
            return c

    target = sve_codegen.SVETargetConfig(
        compiler="cc",
        march="native",
        vector_bits=None,
        loop_block_size=128,
        restrict_writes=True,
        prefetch_distance=1024,
    )
    files = sve_codegen.generate(_lower(Window), target)
    assert "__builtin_prefetch(a + block + 1024 + 8, 0, 3)" in files["kernels/sve/window.c"]
    compiled = ir.compile(
        Window,
        strategy=ir.OptimizationStrategy.CPUSVE,
        cpu_target=target,
        output_dir=str(tmp_path),
        dump_passes=False,
    )
    assert isinstance(compiled, cpu_program.CPUCompiledProgram)
    a, c = torch.randn(1033), torch.full((1041,), -12345.0)
    before = a.clone()
    expected = torch.relu(a[8:])
    compiled(a, c)
    assert torch.equal(c[16:], expected)
    for count in (0, 1, 16, 127, 128, 129, 256, 1024, 1025):
        c.fill_(-12345.0)
        compiled._kernel(a.data_ptr(), c.data_ptr(), count)
        assert torch.all(c[:16] == -12345.0)
        assert torch.equal(c[16 : 16 + count], expected[:count])
        assert torch.all(c[16 + count :] == -12345.0)
    assert torch.equal(a, before)


def test_prefetch_deduplicates_read_windows_and_skips_inout(tmp_path):
    @pl.program
    class Accumulate:
        @pl.function(type=pl.FunctionType.InCore)
        def accumulate(
            self,
            a: pl.Tensor[[129], pl.FP32],
            c: pl.InOut[pl.Tensor[[129], pl.FP32]],
        ) -> pl.Tensor[[129], pl.FP32]:
            x = pl.load(a, [0], [129])
            y = pl.load(a, [0], [129])
            z = pl.load(c, [0], [129])
            c = pl.store(pl.add(pl.add(x, y), z), [0], c)
            return c

    target = sve_codegen.SVETargetConfig(
        compiler="cc",
        march="native",
        vector_bits=None,
        loop_block_size=128,
        restrict_writes=True,
        prefetch_distance=16,
    )
    source = sve_codegen.generate(_lower(Accumulate), target)["kernels/sve/accumulate.c"]
    # Two loads of the same read-only window need one hint; the loaded InOut
    # buffer needs none, even though it is also read by the kernel.
    assert source.count("__builtin_prefetch(") == 1
    assert "__builtin_prefetch(a + block + 16, 0, 3)" in source
    compiled = ir.compile(
        Accumulate,
        strategy=ir.OptimizationStrategy.CPUSVE,
        cpu_target=target,
        output_dir=str(tmp_path),
        dump_passes=False,
    )
    assert isinstance(compiled, cpu_program.CPUCompiledProgram)
    a, c = torch.randn(129), torch.randn(129)
    expected = (a + a) + c
    compiled(a, c)
    assert torch.equal(c, expected)


def test_optional_blocking_records_config_and_preserves_small_loop():
    target = sve_codegen.SVETargetConfig(loop_block_size=128, restrict_writes=True)
    files = sve_codegen.generate(_lower(_vector_add(1000)), target)
    source = files["kernels/sve/vector_add.c"]
    assert "float* a, float* b, float* restrict c" in source
    assert "n - block >= 128" in source
    assert "int64_t i = block; i < block + 128" in source
    assert "int64_t i = block; i < n" in source
    config = json.loads(files["kernels/sve/vector_add.json"])
    assert config["loop_block_size"] == 128
    assert config["restrict_writes"] is True
    small = sve_codegen.generate(_lower(_vector_add(17)), target)["kernels/sve/vector_add.c"]
    assert "int64_t block" not in small
    assert "float* restrict c" in small


@pytest.mark.parametrize("n", [17, 127, 128, 129, 1000])
def test_blocked_cpu_kernel_handles_partial_lengths_and_shared_inputs(tmp_path, n):
    target = sve_codegen.SVETargetConfig(
        compiler="cc", march="native", vector_bits=None, loop_block_size=128, restrict_writes=True
    )
    compiled = ir.compile(
        _vector_add(n),
        strategy=ir.OptimizationStrategy.CPUSVE,
        cpu_target=target,
        output_dir=str(tmp_path),
        dump_passes=False,
    )
    assert isinstance(compiled, cpu_program.CPUCompiledProgram)
    # Offset views exercise unaligned addresses. The guard after the logical
    # output also detects writes from an incorrectly rounded-up final block.
    a, b = torch.randn(n + 1)[1:], torch.randn(n + 1)[1:]
    storage = torch.full((n + 33,), -12345.0)
    c = storage[1 : n + 1]
    compiled(a, b, c)
    reference = a + b
    assert torch.equal(c.view(torch.int32), reference.view(torch.int32))
    assert torch.all(storage[n + 1 :] == -12345.0)
    for count in sorted({0, 1, 15, 16, 17, 127, 128, 129, n}):
        if count > n:
            continue
        storage.fill_(-12345.0)
        compiled._kernel(a.data_ptr(), b.data_ptr(), c.data_ptr(), count)
        assert torch.equal(c[:count].view(torch.int32), reference[:count].view(torch.int32))
        assert torch.all(storage[count + 1 :] == -12345.0)
        assert storage[0] == -12345.0
    compiled(a, a, c)
    assert torch.equal(c.view(torch.int32), (a + a).view(torch.int32))
    with pytest.raises(ValueError, match="overlap"):
        compiled(a, b, a)


def test_blocked_multiple_stores_keep_offsets(tmp_path):
    target = sve_codegen.SVETargetConfig(
        compiler="cc", march="native", vector_bits=None, loop_block_size=16, restrict_writes=True
    )
    compiled = ir.compile(
        _two_stores(16),
        strategy=ir.OptimizationStrategy.CPUSVE,
        cpu_target=target,
        output_dir=str(tmp_path),
        dump_passes=False,
    )
    assert isinstance(compiled, cpu_program.CPUCompiledProgram)
    a, b, c = torch.randn(16), torch.randn(16), torch.empty(32)
    compiled(a, b, c)
    assert torch.equal(c[:16], a + b)
    assert torch.equal(c[16:], a - b)


def test_blocked_compound_ops_and_parameter_name_collision(tmp_path):
    @pl.program
    class Shifted:
        @pl.function(type=pl.FunctionType.InCore)
        def shifted(
            self,
            block: pl.Tensor[[130], pl.FP32],
            b: pl.Tensor[[129], pl.FP32],
            c: pl.Out[pl.Tensor[[129], pl.FP32]],
        ) -> pl.Tensor[[129], pl.FP32]:
            x = pl.tensor.slice(block, [129], [1])
            y = pl.tensor.slice(b, [129], [0])
            total = pl.add(x, y)
            difference = pl.sub(total, y)
            product = pl.mul(difference, y)
            result = pl.div(product, y)
            c = pl.tensor.assemble(c, result, [0])
            return c

    target = sve_codegen.SVETargetConfig(
        compiler="cc", march="native", vector_bits=None, loop_block_size=128, restrict_writes=True
    )
    compiled = ir.compile(
        Shifted,
        strategy=ir.OptimizationStrategy.CPUSVE,
        cpu_target=target,
        output_dir=str(tmp_path),
        dump_passes=False,
    )
    assert isinstance(compiled, cpu_program.CPUCompiledProgram)
    a, b, c = torch.randn(130), torch.arange(1, 130, dtype=torch.float32), torch.empty(129)
    compiled(a, b, c)
    reference = (((a[1:] + b) - b) * b) / b
    assert torch.equal(c.view(torch.int32), reference.view(torch.int32))


def test_vector_length_agnostic_target_omits_vector_bits():
    target = sve_codegen.SVETargetConfig(vector_bits=None, interleave=True)
    files = sve_codegen.generate(_lower(_vector_add(16)), target)

    assert json.loads(files["kernels/sve/vector_add.json"])["flags"] == ["-O3", "-march=armv8.2-a+sve"]
    assert "#pragma clang loop vectorize(enable) interleave(enable)" in files["kernels/sve/vector_add.c"]


def test_streaming_target_marks_kernel_for_sme():
    target = sve_codegen.SVETargetConfig(march="armv9-a+sme", streaming=True)
    source = sve_codegen.generate(_lower(_vector_add(16)), target)["kernels/sve/vector_add.c"]

    assert "void vector_add_kernel(float* a, float* b, float* c, int64_t n) __arm_streaming {" in source


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"vector_bits": 384}, "vector_bits must be one of"),
        ({"streaming": True}, "SME-enabled march"),
    ],
)
def test_target_config_rejects_invalid_settings(kwargs, message):
    with pytest.raises(ValueError, match=message):
        sve_codegen.SVETargetConfig(**kwargs)


def test_offsets_and_chained_ops_fuse_into_one_loop():
    """Offsets become index shifts, and nested binary ops keep their grouping."""

    @pl.program
    class Window:
        @pl.function(type=pl.FunctionType.InCore)
        def axpy(
            self,
            a: pl.Tensor[[32], pl.FP32],
            b: pl.Tensor[[32], pl.FP32],
            c: pl.Out[pl.Tensor[[16], pl.FP32]],
        ) -> pl.Tensor[[16], pl.FP32]:
            a_part = pl.tensor.slice(a, [16], [16])
            b_part = pl.tensor.slice(b, [16], [16])
            total = pl.add(a_part, b_part)
            scaled = pl.mul(total, a_part)
            c = pl.tensor.assemble(c, scaled, [0])
            return c

    source = sve_codegen.generate(_lower(Window))["kernels/sve/axpy.c"]

    assert "        c[i] = (a[i + 16] + b[i + 16]) * a[i + 16];\n" in source


def _two_stores(second_offset: int):
    """Store a + b at offset 0 and a - b at ``second_offset`` of a 32-element output."""

    @pl.program
    class TwoStores:
        @pl.function(type=pl.FunctionType.InCore)
        def sum_and_diff(
            self,
            a: pl.Tensor[[16], pl.FP32],
            b: pl.Tensor[[16], pl.FP32],
            c: pl.Out[pl.Tensor[[32], pl.FP32]],
        ) -> pl.Tensor[[32], pl.FP32]:
            a_part = pl.tensor.slice(a, [16], [0])
            b_part = pl.tensor.slice(b, [16], [0])
            c = pl.tensor.assemble(c, pl.add(a_part, b_part), [0])
            c = pl.tensor.assemble(c, pl.sub(a_part, b_part), [second_offset])
            return c

    return TwoStores


def test_disjoint_stores_to_one_output_fuse():
    """The second store's destination is the tensor the first store returned."""
    source = sve_codegen.generate(_lower(_two_stores(16)))["kernels/sve/sum_and_diff.c"]

    assert "        c[i] = a[i] + b[i];\n        c[i + 16] = a[i] - b[i];\n" in source


def test_rejects_overlapping_stores_to_one_output():
    """Windows [0, 16) and [8, 24) overlap.

    Sequentially, c[8:16] ends up holding a - b. The fused loop would let
    iteration i + 8 overwrite c[i + 8] with a + b after iteration i stored
    a - b there, so codegen must refuse instead of emitting it.
    """
    with pytest.raises(ValueError, match="overlap"):
        sve_codegen.generate(_lower(_two_stores(8)))


def test_rejects_non_fp32_tensors():
    @pl.program
    class Half:
        @pl.function(type=pl.FunctionType.InCore)
        def add_fp16(
            self,
            a: pl.Tensor[[16], pl.FP16],
            b: pl.Tensor[[16], pl.FP16],
            c: pl.Out[pl.Tensor[[16], pl.FP16]],
        ) -> pl.Tensor[[16], pl.FP16]:
            a_part = pl.tensor.slice(a, [16], [0])
            b_part = pl.tensor.slice(b, [16], [0])
            c = pl.tensor.assemble(c, pl.add(a_part, b_part), [0])
            return c

    with pytest.raises(ValueError, match="only fp32 is supported"):
        sve_codegen.generate(_lower(Half))


def test_rejects_multidimensional_tensors():
    @pl.program
    class Matrix:
        @pl.function(type=pl.FunctionType.InCore)
        def add_2d(
            self,
            a: pl.Tensor[[4, 8], pl.FP32],
            b: pl.Tensor[[4, 8], pl.FP32],
            c: pl.Out[pl.Tensor[[4, 8], pl.FP32]],
        ) -> pl.Tensor[[4, 8], pl.FP32]:
            a_part = pl.tensor.slice(a, [4, 8], [0, 0])
            b_part = pl.tensor.slice(b, [4, 8], [0, 0])
            c = pl.tensor.assemble(c, pl.add(a_part, b_part), [0, 0])
            return c

    with pytest.raises(ValueError, match="only 1-D data is supported"):
        sve_codegen.generate(_lower(Matrix))


def test_compile_to_files_writes_kernel_and_config(tmp_path):
    files = sve_codegen.compile_to_files(_vector_add(64), str(tmp_path))

    for relative_path, content in files.items():
        assert (tmp_path / relative_path).read_text(encoding="utf-8") == content


def _host_c_compiler() -> str | None:
    return next((cc for cc in ("cc", "gcc", "clang") if shutil.which(cc)), None)


@pytest.mark.skipif(_host_c_compiler() is None, reason="no host C compiler available")
@pytest.mark.parametrize("n", [1, 15, 16, 17, 1000])
def test_generated_kernel_is_bit_exact_on_host(tmp_path, n):
    """Run the generated C on the host CPU and compare with a float32 reference.

    The host build omits the SVE flags: this checks the kernel's semantics and
    tail handling, while SVE code generation is checked on the target. Lengths
    around 16 cover tails for 512-bit vectors (16 fp32 lanes).
    """
    sve_codegen.compile_to_files(_vector_add(n), str(tmp_path))
    library = tmp_path / "vector_add.so"
    compiler = _host_c_compiler()
    assert compiler is not None
    source = tmp_path / "kernels/sve/vector_add.c"
    subprocess.run([compiler, "-O2", "-shared", "-fPIC", "-o", str(library), str(source)], check=True)

    rng = np.random.default_rng(n)
    a = rng.standard_normal(n).astype(np.float32)
    b = rng.standard_normal(n).astype(np.float32)
    c = np.zeros(n, dtype=np.float32)
    kernel = ctypes.CDLL(str(library)).vector_add_kernel
    pointer = ctypes.POINTER(ctypes.c_float)
    kernel.argtypes = [pointer, pointer, pointer, ctypes.c_int64]
    kernel(*(x.ctypes.data_as(pointer) for x in (a, b, c)), n)

    # np.add with float32 operands rounds every element to float32, like C.
    expected = np.add(a, b, dtype=np.float32)
    assert np.array_equal(c.view(np.uint32), expected.view(np.uint32))


@pytest.mark.parametrize("n", [1, 15, 16, 17, 1000])
def test_cpu_compile_entry_executes_and_allocates_outputs(tmp_path, n):
    assert not backend.is_backend_configured()
    compiled = ir.compile(
        _vector_add(n),
        strategy=ir.OptimizationStrategy.CPUSVE,
        output_dir=str(tmp_path),
        dump_passes=False,
    )
    a, b = torch.randn(n), torch.randn(n)
    c = torch.empty_like(a)
    assert compiled(a, b, c) is None
    assert torch.equal(c.view(torch.int32), (a + b).view(torch.int32))
    assert torch.equal(compiled(a, b).view(torch.int32), c.view(torch.int32))
    with torch.device("meta"):
        output = compiled(a, b)
    assert output.device.type == "cpu"
    assert torch.equal(output, a + b)
    assert list((tmp_path / "kernels/sve").glob("vector_add.*.so"))
    assert not backend.is_backend_configured()


def test_cpu_runtime_rejects_invalid_buffers(tmp_path):
    compiled = ir.compile(
        _vector_add(16),
        strategy=ir.OptimizationStrategy.CPUSVE,
        output_dir=str(tmp_path),
        dump_passes=False,
    )
    a, b, c = (torch.randn(16) for _ in range(3))
    with pytest.raises(ValueError, match="overlaps"):
        compiled(a, b, a)
    with pytest.raises(ValueError, match="float32"):
        compiled(a.double(), b, c)
    with pytest.raises(ValueError, match="CPU float32"):
        compiled(torch.empty(16, device="meta"), b, c)
    with pytest.raises(ValueError, match="contiguous"):
        compiled(torch.randn(32)[::2], b, c)
    with pytest.raises(ValueError, match="shape"):
        compiled(a[:15], b, c)
    with pytest.raises(ValueError, match="requires_grad"):
        compiled(a.requires_grad_(), b, c)
    with pytest.raises(TypeError, match="Expected"):
        compiled(b)


def test_cpu_runtime_rechecks_mutated_tensor_objects(tmp_path):
    compiled = ir.compile(
        _vector_add(16),
        strategy=ir.OptimizationStrategy.CPUSVE,
        output_dir=str(tmp_path),
        dump_passes=False,
    )
    a, b, c = (torch.randn(16) for _ in range(3))
    compiled(a, b, c)
    a.resize_(15)
    with pytest.raises(ValueError, match="shape"):
        compiled(a, b, c)
    a.resize_(16)
    a.set_(torch.randn(32), 0, (16,), (2,))
    with pytest.raises(ValueError, match="contiguous"):
        compiled(a, b, c)
    a.set_(c)
    with pytest.raises(ValueError, match="overlaps"):
        compiled(a, b, c)
    # Valid storage replacement must use the new address, not a saved pointer.
    replacement = torch.full((16,), 7.0)
    a.set_(replacement)
    compiled(a, b, c)
    assert torch.equal(c, replacement + b)
    a.requires_grad_()
    with pytest.raises(ValueError, match="requires_grad"):
        compiled(a, b, c)


@pytest.mark.parametrize("entry_kind", ["incore", "orchestration"])
def test_cpu_jit_compiles_and_executes(tmp_path, entry_kind):
    decorator = pl.jit.incore if entry_kind == "incore" else pl.jit

    @decorator
    def vector_add(
        a: pl.Tensor[[17], pl.FP32],
        b: pl.Tensor[[17], pl.FP32],
        c: pl.Out[pl.Tensor[[17], pl.FP32]],
    ) -> pl.Tensor[[17], pl.FP32]:
        x = pl.tensor.slice(a, [17], [0])
        y = pl.tensor.slice(b, [17], [0])
        c = pl.tensor.assemble(c, pl.add(x, y), [0])
        return c

    config = RunConfig(strategy=ir.OptimizationStrategy.CPUSVE, save_kernels_dir=str(tmp_path))
    a, b, c = (torch.randn(17) for _ in range(3))
    compiled = vector_add.compile(a, b, c, config=config)
    compiled(a, b, c)
    assert torch.equal(c, a + b)
    c.zero_()
    vector_add(a, b, c, config=config)
    assert torch.equal(c, a + b)


def test_cpu_jit_reuses_specialization_and_invalidates_closure(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # The suite enables dumps and pass instruments globally. Ordinary cache
    # reuse must be exercised without those intentional rebuild requests.
    monkeypatch.delenv("PYPTO_PROG_BUILD_DIR", raising=False)
    offset = 0

    @pl.jit.incore
    def window_add(
        a: pl.Tensor[[17], pl.FP32],
        b: pl.Tensor[[16], pl.FP32],
        c: pl.Out[pl.Tensor[[16], pl.FP32]],
    ) -> pl.Tensor[[16], pl.FP32]:
        x = pl.tensor.slice(a, [16], [offset])
        y = pl.tensor.slice(b, [16], [0])
        c = pl.tensor.assemble(c, pl.add(x, y), [0])
        return c

    config = RunConfig(strategy=ir.OptimizationStrategy.CPUSVE)
    a, b, c = torch.arange(17, dtype=torch.float32), torch.randn(16), torch.empty(16)
    original = window_add._compile
    builds = []

    def counted(*args, **kwargs):
        builds.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(window_add, "_compile", counted)
    with passes.PassContext([]):
        first = window_add.compile(a, b, c, config=config)
        assert window_add.compile(a, b, c, config=config) is first
        window_add(a, b, c, config=config)
        assert len(builds) == 1
        assert torch.equal(c, a[:16] + b)
        offset = 1
        second = window_add.compile(a, b, c, config=config)
        assert second is not first
        assert len(builds) == 2
        second(a, b, c)
        assert torch.equal(c, a[1:] + b)
        disk_root = tmp_path / "unused-npu-cache"
        disk_enabled = RunConfig(
            strategy=ir.OptimizationStrategy.CPUSVE,
            cache_config=CacheConfig(enabled=True, root=disk_root),
        )
        assert window_add.compile(a, b, c, config=disk_enabled) is second
        assert not disk_root.exists()
        forced = RunConfig(strategy=ir.OptimizationStrategy.CPUSVE, save_kernels_dir=str(tmp_path / "forced"))
        rebuilt = window_add.compile(a, b, c, config=forced)
        assert window_add.compile(a, b, c, config=forced) is not rebuilt
        instrument = passes.CallbackInstrument(before_pass=lambda *_: None, name="CpuCacheDiagnostics")
        with passes.PassContext([instrument]):
            diagnostic = window_add.compile(a, b, c, config=config)
            assert window_add.compile(a, b, c, config=config) is not diagnostic
        assert window_add.compile(a, b, c, config=config) is second


def test_cpu_recompilation_keeps_loaded_handles_independent(tmp_path):
    @pl.program
    class Subtract:
        @pl.function(type=pl.FunctionType.InCore)
        def vector_add(
            self,
            a: pl.Tensor[[16], pl.FP32],
            b: pl.Tensor[[16], pl.FP32],
            c: pl.Out[pl.Tensor[[16], pl.FP32]],
        ) -> pl.Tensor[[16], pl.FP32]:
            x = pl.tensor.slice(a, [16], [0])
            y = pl.tensor.slice(b, [16], [0])
            c = pl.tensor.assemble(c, pl.sub(x, y), [0])
            return c

    options = dict(strategy=ir.OptimizationStrategy.CPUSVE, output_dir=str(tmp_path), dump_passes=False)
    add = ir.compile(_vector_add(16), **options)
    subtract = ir.compile(Subtract, **options)
    a, b = torch.randn(16), torch.randn(16)
    assert torch.equal(add(a, b), a + b)
    assert torch.equal(subtract(a, b), a - b)
    assert torch.equal(add(a, b), a + b)


def test_cpu_return_order_and_compiler_error(tmp_path):
    @pl.program
    class Pair:
        @pl.function(type=pl.FunctionType.InCore)
        def pair(
            self,
            a: pl.Tensor[[16], pl.FP32],
            b: pl.Tensor[[16], pl.FP32],
            c: pl.Out[pl.Tensor[[16], pl.FP32]],
            d: pl.Out[pl.Tensor[[16], pl.FP32]],
        ) -> tuple[pl.Tensor[[16], pl.FP32], pl.Tensor[[16], pl.FP32]]:
            x = pl.tensor.slice(a, [16], [0])
            y = pl.tensor.slice(b, [16], [0])
            c = pl.tensor.assemble(c, pl.add(x, y), [0])
            d = pl.tensor.assemble(d, pl.sub(x, y), [0])
            return d, c

    compiled = ir.compile(
        Pair, strategy=ir.OptimizationStrategy.CPUSVE, output_dir=str(tmp_path), dump_passes=False
    )
    a, b = torch.randn(16), torch.randn(16)
    difference, total = compiled(a, b)
    assert torch.equal(difference, a - b)
    assert torch.equal(total, a + b)
    c, d = torch.empty_like(a), torch.empty_like(a)
    assert compiled(a, b, c, d) is None
    assert torch.equal(c, a + b)
    assert torch.equal(d, a - b)
    with pytest.raises(RuntimeError, match="was not found"):
        ir.compile(
            _vector_add(16),
            strategy=ir.OptimizationStrategy.CPUSVE,
            cpu_target=sve_codegen.SVETargetConfig(
                compiler="missing-ktile-compiler", march="native", vector_bits=None
            ),
            output_dir=str(tmp_path),
            dump_passes=False,
        )


@pytest.mark.skipif(platform.machine() != "aarch64", reason="Requires AArch64 GCC SVE code generation")
def test_generated_kernel_compiles_to_sve_assembly(tmp_path):
    files = sve_codegen.compile_to_files(_vector_add(1000), str(tmp_path))
    assert "kernels/sve/vector_add.c" in files
    assembly = tmp_path / "vector_add.s"
    subprocess.run(
        [
            "gcc",
            "-O3",
            "-march=armv8.2-a+sve",
            "-msve-vector-bits=512",
            "-S",
            str(tmp_path / "kernels/sve/vector_add.c"),
            "-o",
            str(assembly),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    source = assembly.read_text()
    assert re.search(r"\bld1w\b", source)
    assert re.search(r"\bst1w\b", source)
    assert re.search(r"\bfadd\s+z", source)


def test_cpu_runtime_rejects_sve_before_execution_on_unsupported_host(tmp_path, monkeypatch):
    native = sve_codegen.SVETargetConfig.native()
    assert native.vector_bits is None
    assert native.march == "native"
    _check_execution_target(native)
    # Mock only the capability query; the other tests execute real compiled code.
    monkeypatch.setattr("pypto.ir.cpu_program.platform.machine", lambda: "x86_64")
    with pytest.raises(RuntimeError, match="Cannot execute"):
        ir.compile(
            _vector_add(16),
            strategy=ir.OptimizationStrategy.CPUSVE,
            cpu_target=sve_codegen.SVETargetConfig(),
            output_dir=str(tmp_path),
            dump_passes=False,
        )


def test_cpu_sve_queries_reuse_bindings_but_recheck_mutable_results(monkeypatch):
    """Caching the binding must not cache HWCAP or the current thread's VL."""
    state = {"hwcap": 1 << 22, "vl": 64}
    calls = {"load": 0, "hwcap": 0, "vl": 0}

    def getauxval(option):
        assert option == 16
        calls["hwcap"] += 1
        return state["hwcap"]

    def prctl(option, *arguments):
        assert option == 51 and arguments == (0, 0, 0, 0)
        calls["vl"] += 1
        return state["vl"]

    libc = SimpleNamespace(getauxval=getauxval, prctl=prctl)

    def load_library(name, *, use_errno):
        assert name is None and use_errno
        calls["load"] += 1
        return libc

    monkeypatch.setattr(cpu_program.platform, "system", lambda: "Linux")
    monkeypatch.setattr(cpu_program.platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(cpu_program.ctypes, "CDLL", load_library)
    cpu_program._sve_libc.cache_clear()
    try:
        target = sve_codegen.SVETargetConfig()
        _check_execution_target(target)
        state["vl"] = 32
        with pytest.raises(RuntimeError, match="VL does not match"):
            _check_execution_target(target)
        state["vl"] = -1
        with pytest.raises(RuntimeError, match="VL does not match"):
            _check_execution_target(target)
        state["vl"] = 64 | (1 << 17)
        _check_execution_target(target)  # PR_SVE_GET_VL includes flags above the length bits.
        state["hwcap"] = 0
        with pytest.raises(RuntimeError, match="no SVE support"):
            _check_execution_target(target)
        state["hwcap"] = 1 << 22
        _check_execution_target(target)
        assert calls == {"load": 1, "hwcap": 6, "vl": 5}
    finally:
        cpu_program._sve_libc.cache_clear()


def test_cpu_native_target_does_not_initialize_sve_bindings(monkeypatch):
    def unexpected_library(*args, **kwargs):
        pytest.fail("A native target must not need the Linux SVE API")

    monkeypatch.setattr(cpu_program.ctypes, "CDLL", unexpected_library)
    _check_execution_target(sve_codegen.SVETargetConfig.native())


def test_cpu_native_dispatch_keeps_library_alive(tmp_path):
    compiled = ir.compile(
        _vector_add(17),
        strategy=ir.OptimizationStrategy.CPUSVE,
        output_dir=str(tmp_path),
        dump_passes=False,
    )
    assert isinstance(compiled, cpu_program.CPUCompiledProgram)
    native = compiled._native_dispatch
    if native is None:
        pytest.skip("Optional Torch CPU dispatch extension is not built")
    a, b, c = (torch.randn(17) for _ in range(3))
    del compiled
    assert native(a, b, c) is None
    assert torch.equal(c, a + b)


def test_cpu_tensor_subclass_uses_checked_fallback(tmp_path):
    class UserTensor(torch.Tensor):
        pass

    compiled = ir.compile(
        _vector_add(17),
        strategy=ir.OptimizationStrategy.CPUSVE,
        output_dir=str(tmp_path),
        dump_passes=False,
    )
    a = torch.arange(17, dtype=torch.float32).as_subclass(UserTensor)
    b, c = torch.randn(17), torch.empty(17)
    assert compiled(a, b, c) is None
    assert torch.equal(c, a + b)


def test_cpu_runtime_without_native_extension_remains_checked(tmp_path, monkeypatch):
    monkeypatch.setattr(cpu_program, "_native_cpu_runtime", lambda version: None)
    compiled = ir.compile(
        _vector_add(17),
        strategy=ir.OptimizationStrategy.CPUSVE,
        output_dir=str(tmp_path),
        dump_passes=False,
    )
    assert isinstance(compiled, cpu_program.CPUCompiledProgram)
    a, b, c = (torch.randn(17) for _ in range(3))
    assert compiled._native_dispatch is None
    compiled(a, b, c)
    assert torch.equal(c, a + b)
    with pytest.raises(ValueError, match="shape"):
        compiled(a[:16], b, c)


def test_cpu_native_extension_requires_matching_torch_version(monkeypatch):
    monkeypatch.setattr(
        cpu_program,
        "importlib",
        SimpleNamespace(import_module=lambda name: SimpleNamespace(torch_version="different-build")),
    )
    with pytest.warns(RuntimeWarning, match="needs rebuilding"):
        assert cpu_program._native_cpu_runtime.__wrapped__(str(torch.__version__)) is None


# ----------------------------------------------------- operator expansion


def _squared_difference(n: int):
    @pl.program
    class SquaredDifference:
        @pl.function(type=pl.FunctionType.InCore)
        def squared_difference(
            self,
            a: pl.Tensor[[n], pl.FP32],
            b: pl.Tensor[[n], pl.FP32],
            c: pl.Out[pl.Tensor[[n], pl.FP32]],
        ) -> pl.Tensor[[n], pl.FP32]:
            x = pl.load(a, [0], [n])
            y = pl.load(b, [0], [n])
            d = pl.sub(x, y)
            c = pl.store(pl.mul(d, d), [0], c)
            return c

    return SquaredDifference


def _axpy(n: int):
    @pl.program
    class Axpy:
        @pl.function(type=pl.FunctionType.InCore)
        def axpy(
            self,
            x: pl.Tensor[[n], pl.FP32],
            alpha: pl.Scalar[pl.FP32],
            y: pl.Tensor[[n], pl.FP32],
            out: pl.Out[pl.Tensor[[n], pl.FP32]],
        ) -> pl.Tensor[[n], pl.FP32]:
            u = pl.load(x, [0], [n])
            v = pl.load(y, [0], [n])
            out = pl.store(pl.add(pl.mul(u, alpha), v), [0], out)
            return out

    return Axpy


def _axpy_through_division(n: int):
    """AXPY with a division by 1.0 between the product and the add.

    GCC folds x / 1.0 to x, so the product reaches the add after all: the
    contraction guard must hold for the kernel, not only for adjacent ops.
    """

    @pl.program
    class AxpyDivision:
        @pl.function(type=pl.FunctionType.InCore)
        def axpy(
            self,
            x: pl.Tensor[[n], pl.FP32],
            alpha: pl.Scalar[pl.FP32],
            y: pl.Tensor[[n], pl.FP32],
            out: pl.Out[pl.Tensor[[n], pl.FP32]],
        ) -> pl.Tensor[[n], pl.FP32]:
            u = pl.load(x, [0], [n])
            v = pl.load(y, [0], [n])
            out = pl.store(pl.add(pl.div(pl.mul(u, alpha), 1.0), v), [0], out)
            return out

    return AxpyDivision


def _dot(n: int):
    @pl.program
    class Dot:
        @pl.function(type=pl.FunctionType.InCore)
        def dot(
            self,
            a: pl.Tensor[[1, n], pl.FP32],
            b: pl.Tensor[[1, n], pl.FP32],
            c: pl.Out[pl.Tensor[[1, 1], pl.FP32]],
        ) -> pl.Tensor[[1, 1], pl.FP32]:
            x = pl.load(a, [0, 0], [1, n])
            y = pl.load(b, [0, 0], [1, n])
            scratch = pl.create_tile([1, n], pl.FP32)
            c = pl.store(pl.row_sum(pl.mul(x, y), scratch), [0, 0], c)
            return c

    return Dot


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.view(torch.int32)


def _compile_cpu(program, tmp_path, target=None):
    """Compile for the host CPU (default native target) without pass dumps."""
    return ir.compile(
        program,
        strategy=ir.OptimizationStrategy.CPUSVE,
        cpu_target=target,
        output_dir=str(tmp_path),
        dump_passes=False,
    )


@pytest.mark.parametrize("n", [1, 15, 16, 17, 1000])
def test_squared_difference_fuses_and_is_bit_exact(tmp_path, n):
    files = sve_codegen.generate(_lower(_squared_difference(n)))
    source = files["kernels/sve/squared_difference.c"]
    # The difference tile is inlined twice; the C compiler shares the loads.
    assert "        c[i] = (a[i] - b[i]) * (a[i] - b[i]);\n" in source
    # A product that feeds no add/sub cannot contract, so the flags are unchanged.
    config = json.loads(files["kernels/sve/squared_difference.json"])
    assert config["flags"] == sve_codegen.SVETargetConfig().compile_flags()
    compiled = _compile_cpu(_squared_difference(n), tmp_path)
    a, b = torch.randn(n), torch.randn(n)
    c = torch.empty(n)
    compiled(a, b, c)
    difference = a - b
    assert torch.equal(_bits(c), _bits(difference * difference))


def test_scalar_parameter_codegen_signature_and_contraction_guard():
    files = sve_codegen.generate(_lower(_axpy(16)))
    source = files["kernels/sve/axpy.c"]
    assert "void axpy_kernel(float* x, float alpha, float* y, float* out, int64_t n) {" in source
    assert "        out[i] = (x[i] * alpha) + y[i];\n" in source
    # x * alpha + y would otherwise fuse into one FMA and skip the product's rounding.
    assert source.startswith(
        "// Generated by pypto.ir.sve_codegen from InCore function 'axpy'.\n"
        "// Processes elements [0, n); callers pass n <= 16, the tile length.\n"
        "// Build with -ffp-contract=off: every tile op rounds to fp32, so no FMA fusion.\n"
    )
    config = json.loads(files["kernels/sve/axpy.json"])
    assert config["flags"] == [*sve_codegen.SVETargetConfig().compile_flags(), "-ffp-contract=off"]
    assert [(p["name"], p["direction"], p["dtype"], p["shape"], p["kind"]) for p in config["params"]] == [
        ("x", "In", "fp32", [16], "tensor"),
        ("alpha", "In", "fp32", [], "scalar"),
        ("y", "In", "fp32", [16], "tensor"),
        ("out", "Out", "fp32", [16], "tensor"),
    ]
    assert config["return_indices"] == [3]


@pytest.mark.parametrize("make_program", [_axpy, _axpy_through_division])
def test_scalar_parameter_executes_without_fma_and_checks_arguments(tmp_path, make_program):
    n = 33
    compiled = _compile_cpu(make_program(n), tmp_path)
    assert isinstance(compiled, cpu_program.CPUCompiledProgram)
    # Native dispatch passes only tensor pointers; scalar kernels stay checked.
    assert compiled._native_dispatch is None
    x, y, out = torch.randn(n), torch.randn(n), torch.empty(n)
    # Element 0 distinguishes separate rounding from an FMA: the exact product
    # (1 + 2^-23)^2 = 1 + 2^-22 + 2^-46 rounds to 1 + 2^-22, so x * alpha + y is
    # exactly zero, while a fused multiply-add would return 2^-46.
    one_ulp = 1.0 + 2.0**-23
    x[0], y[0] = one_ulp, -(1.0 + 2.0**-22)
    for alpha in (one_ulp, -0.5, 3):
        compiled(x, alpha, y, out)
        product = x * torch.tensor(alpha, dtype=torch.float32)
        assert torch.equal(_bits(out), _bits(product + y))
    assert out[0].item() != 0.0  # alpha == 3 no longer cancels element 0
    compiled(x, one_ulp, y, out)
    assert out[0].item() == 0.0
    # Return style still takes the scalar positionally among the inputs. A
    # double that is not a float32 is rounded once, like the tile op's scalar.
    allocated = compiled(x, 0.1, y)
    assert torch.equal(_bits(allocated), _bits(x * torch.tensor(0.1, dtype=torch.float32) + y))
    for bad in (True, torch.tensor(2.0), None, "2"):
        with pytest.raises(TypeError, match="Python float or int"):
            compiled(x, bad, y, out)
    # Scalars own no storage: an output may be any tensor not overlapping x or y.
    with pytest.raises(ValueError, match="overlaps"):
        compiled(x, 2.0, y, x)


def test_scalar_constants_become_exact_fp32_literals(tmp_path):
    @pl.program
    class Affine:
        @pl.function(type=pl.FunctionType.InCore)
        def affine(
            self,
            a: pl.Tensor[[17], pl.FP32],
            c: pl.Out[pl.Tensor[[17], pl.FP32]],
        ) -> pl.Tensor[[17], pl.FP32]:
            x = pl.load(a, [0], [17])
            c = pl.store(pl.sub(pl.mul(x, 0.1), -2.0), [0], c)
            return c

    source = sve_codegen.generate(_lower(Affine))["kernels/sve/affine.c"]
    # 0.1 is rounded once to fp32 (0x3dcccccd) and printed exactly in hex.
    assert "        c[i] = (a[i] * 0x1.99999a0000000p-4f) - (-0x1.0000000000000p+1f);\n" in source
    assert "-ffp-contract=off" in source
    compiled = _compile_cpu(Affine, tmp_path)
    a, c = torch.randn(17), torch.empty(17)
    compiled(a, c)
    expected = a * torch.tensor(0.1, dtype=torch.float32) - torch.tensor(-2.0, dtype=torch.float32)
    assert torch.equal(_bits(c), _bits(expected))


def test_scalar_parameters_reject_unsupported_forms():
    @pl.program
    class IntegerScalar:
        @pl.function(type=pl.FunctionType.InCore)
        def int_scalar(
            self,
            a: pl.Tensor[[16], pl.FP32],
            k: pl.Scalar[pl.INT32],
            c: pl.Out[pl.Tensor[[16], pl.FP32]],
        ) -> pl.Tensor[[16], pl.FP32]:
            c = pl.store(pl.load(a, [0], [16]), [0], c)
            return c

    with pytest.raises(ValueError, match="'k__ssa_v0' has dtype int32; only fp32 is supported"):
        sve_codegen.generate(_lower(IntegerScalar))

    @pl.program
    class ComputedScalar:
        @pl.function(type=pl.FunctionType.InCore)
        def computed(
            self,
            a: pl.Tensor[[16], pl.FP32],
            alpha: pl.Scalar[pl.FP32],
            c: pl.Out[pl.Tensor[[16], pl.FP32]],
        ) -> pl.Tensor[[16], pl.FP32]:
            c = pl.store(pl.mul(pl.load(a, [0], [16]), alpha * 2.0), [0], c)
            return c

    with pytest.raises(ValueError, match="computed scalar expressions are not supported yet"):
        sve_codegen.generate(_lower(ComputedScalar))

    # 1e39 is finite as a double but has no fp32 value; never emit 'inff'.
    for value in (1e39, -1e39):

        @pl.program
        class Overflow:
            @pl.function(type=pl.FunctionType.InCore)
            def overflow(
                self,
                a: pl.Tensor[[16], pl.FP32],
                c: pl.Out[pl.Tensor[[16], pl.FP32]],
            ) -> pl.Tensor[[16], pl.FP32]:
                c = pl.store(pl.mul(pl.load(a, [0], [16]), value), [0], c)
                return c

        with pytest.raises(ValueError, match=r"SVE codegen in 'overflow': .*overflows fp32"):
            sve_codegen.generate(_lower(Overflow))


def test_parameter_names_avoid_c_keywords_and_stdint_names(tmp_path):
    # Each renamed name would break the C signature verbatim: a <stdint.h>
    # typedef, a macro GCC and Clang predefine ('linux' expands to 1), a
    # <stdint.h> limit macro, C keywords and the GNU keywords asm and typeof.
    # INPUT_C only resembles a <stdint.h> constant macro and is kept.
    @pl.program
    class Names:
        @pl.function(type=pl.FunctionType.InCore)
        def names(
            self,
            int64_t: pl.Tensor[[16], pl.FP32],
            linux: pl.Scalar[pl.FP32],
            SIZE_MAX: pl.Scalar[pl.FP32],
            restrict: pl.Out[pl.Tensor[[16], pl.FP32]],
        ) -> pl.Tensor[[16], pl.FP32]:
            scaled = pl.mul(pl.mul(pl.load(int64_t, [0], [16]), linux), SIZE_MAX)
            restrict = pl.store(scaled, [0], restrict)
            return restrict

    @pl.program
    class GnuNames:
        @pl.function(type=pl.FunctionType.InCore)
        def gnu_names(
            self,
            asm: pl.Tensor[[16], pl.FP32],
            typeof: pl.Scalar[pl.FP32],
            INPUT_C: pl.Scalar[pl.FP32],
            float: pl.Out[pl.Tensor[[16], pl.FP32]],
        ) -> pl.Tensor[[16], pl.FP32]:
            scaled = pl.mul(pl.mul(pl.load(asm, [0], [16]), typeof), INPUT_C)
            float = pl.store(scaled, [0], float)
            return float

    for program, function, signature in (
        (Names, "names", "float* int64_t_1, float linux_1, float SIZE_MAX_1, float* restrict_1"),
        (GnuNames, "gnu_names", "float* asm_1, float typeof_1, float INPUT_C, float* float_1"),
    ):
        source = sve_codegen.generate(_lower(program))[f"kernels/sve/{function}.c"]
        assert f"void {function}_kernel({signature}, int64_t n) {{" in source
        compiled = _compile_cpu(program, tmp_path / function)
        a, c = torch.randn(16), torch.empty(16)
        compiled(a, 1.5, 0.5, c)
        assert torch.equal(_bits(c), _bits(a * 1.5 * 0.5))


@pytest.mark.parametrize(
    ("hints", "expected"),
    [
        # A second '_' cannot become '__1' (reserved); it used to loop forever.
        (["_", "_"], ["_", "arg_1"]),
        # Stripping '__' from '__2x' would leave the invalid identifier '2x';
        # a direct-IR name hint may also start with a digit itself.
        (["__2x", "2x"], ["arg_2x_1", "arg_2x_2"]),
        (["__x", "_X", "_x"], ["x_1", "X_1", "_x"]),
        (["a", "a", "a_1"], ["a", "a_1", "a_1_1"]),
        (["INT64_MAX", "uintptr_t", "i"], ["INT64_MAX_1", "uintptr_t_1", "i_1"]),
        # Only the real <stdint.h> macro families are renamed.
        (
            ["SIZE_MAX", "INT_FAST8_MIN", "INT_FAST8_WIDTH", "INPUT_C", "BATCH_MAX", "SIZE_MIN"],
            ["SIZE_MAX_1", "INT_FAST8_MIN_1", "INT_FAST8_WIDTH_1", "INPUT_C", "BATCH_MAX", "SIZE_MIN"],
        ),
        (["asm", "typeof", "bool"], ["asm_1", "typeof_1", "bool_1"]),
    ],
)
def test_parameter_renaming_terminates_with_valid_unique_names(hints, expected):
    # The DSL rejects duplicate parameter names, but IR built directly or by a
    # pass may carry them, so the emitter's renaming step is exercised alone,
    # with the names the kernel body reserves already taken.
    used = {"i", "n", "pypto_cpu_relu"}
    names = []
    for hint in hints:
        name = sve_codegen._rename_parameter(hint, used)
        used.add(name)
        names.append(name)
    assert names == expected
    assert all(re.fullmatch(r"[A-Za-z_]\w*", name) for name in names)


def test_scalar_parameter_jit_uses_runtime_values(tmp_path, monkeypatch):
    @pl.jit.incore
    def scale(
        a: pl.Tensor[[17], pl.FP32],
        alpha: pl.Scalar[pl.FP32],
        c: pl.Out[pl.Tensor[[17], pl.FP32]],
    ) -> pl.Tensor[[17], pl.FP32]:
        x = pl.load(a, [0], [17])
        c = pl.store(pl.mul(x, alpha), [0], c)
        return c

    # As in test_cpu_jit_reuses_specialization_and_invalidates_closure: an
    # explicit output directory or the suite's global dump setting would force
    # a rebuild per call, hiding whether the cache key ignores scalar values.
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PYPTO_PROG_BUILD_DIR", raising=False)
    config = RunConfig(strategy=ir.OptimizationStrategy.CPUSVE)
    a, c = torch.randn(17), torch.empty(17)
    with passes.PassContext([]):
        compiled = scale.compile(a, 2.5, c, config=config)
        # A pl.Scalar stays a runtime parameter: one artifact serves every value.
        assert scale.compile(a, -0.75, c, config=config) is compiled
        for alpha in (2.5, -0.75):
            compiled(a, alpha, c)
            assert torch.equal(_bits(c), _bits(a * alpha))
        c.zero_()
        scale(a, 4.0, c, config=config)
    assert torch.equal(_bits(c), _bits(a * 4.0))


@pytest.mark.parametrize("count", [1, 64])
@pytest.mark.parametrize("n", [1, 17, 64, 65, 257])
def test_dot_fuses_product_into_row_sum(tmp_path, n, count):
    target = sve_codegen.SVETargetConfig(
        compiler="cc", march="native", vector_bits=None, row_sum_accumulators=count
    )
    files = sve_codegen.generate(_lower(_dot(n)), target)
    source = files["kernels/sve/dot.c"]
    if count == 1 or n < count:
        assert "        sum += a[i] * b[i];\n" in source
    else:
        assert "            partial[lane] += a[i + lane] * b[i + lane];\n" in source
        assert "        partial[i % 64] += a[i] * b[i];\n" in source
    config = json.loads(files["kernels/sve/dot.json"])
    assert config["flags"][-1] == "-ffp-contract=off"
    assert [p["shape"] for p in config["params"]] == [[1, n], [1, n], [1, 1]]
    compiled = _compile_cpu(_dot(n), tmp_path, target)
    assert isinstance(compiled, cpu_program.CPUCompiledProgram)
    # Small integers keep every product and partial sum exact in fp32.
    a = torch.arange(1, n + 1, dtype=torch.float32).reshape(1, n)
    b = torch.full((1, n), 2.0)
    storage = torch.full((3,), -12345.0)
    c = storage[1:2].reshape(1, 1)
    compiled(a, b, c)
    assert c.item() == n * (n + 1)
    allocated = compiled(a, b)
    assert isinstance(allocated, torch.Tensor) and allocated.item() == n * (n + 1)
    for length in sorted({0, 1, min(16, n), n - 1, n}):
        compiled._kernel(a.data_ptr(), b.data_ptr(), c.data_ptr(), length)
        assert c.item() == length * (length + 1)
        assert storage[0].item() == -12345.0 and storage[2].item() == -12345.0


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_dot_rounds_each_product_before_accumulating(tmp_path, precision):
    # Ordered two-term dot: -(1 + 2^-22) * 1, then (1 + 2^-23)^2, whose exact
    # value 1 + 2^-22 + 2^-46 rounds to 1 + 2^-22 as a tile.mul result. The
    # sum is exactly zero; fusing the second product into the accumulation, or
    # widening before multiplying, would leave 2^-46.
    target = sve_codegen.SVETargetConfig(
        compiler="cc", march="native", vector_bits=None, row_sum_acc_dtype=precision
    )
    compiled = _compile_cpu(_dot(2), tmp_path, target)
    a = torch.tensor([[-(1.0 + 2.0**-22), 1.0 + 2.0**-23]])
    b = torch.tensor([[1.0, 1.0 + 2.0**-23]])
    c = torch.empty(1, 1)
    compiled(a, b, c)
    assert c.item() == 0.0


def test_dot_matches_fp64_sum_of_fp32_products(tmp_path):
    # Each product is a tile.mul result, rounded to fp32 before row_sum adds
    # it; the default fp64 accumulator then leaves only the final rounding.
    compiled = _compile_cpu(_dot(257), tmp_path)
    a, b = torch.randn(1, 257), torch.randn(1, 257)
    c = torch.empty(1, 1)
    compiled(a, b, c)
    products = (a * b).double()
    reference = products.sum().item()
    assert abs(c.item() - reference) <= 1e-6 * products.abs().sum().item()


def test_row_sum_prologue_supports_relu_and_scalars_but_rejects_other_forms():
    @pl.program
    class ScaledReluSum:
        @pl.function(type=pl.FunctionType.InCore)
        def scaled_relu_sum(
            self,
            a: pl.Tensor[[1, 64], pl.FP32],
            alpha: pl.Scalar[pl.FP32],
            c: pl.Out[pl.Tensor[[1, 1], pl.FP32]],
        ) -> pl.Tensor[[1, 1], pl.FP32]:
            x = pl.load(a, [0, 0], [1, 64])
            scratch = pl.create_tile([1, 64], pl.FP32)
            c = pl.store(pl.row_sum(pl.relu(pl.mul(x, alpha)), scratch), [0, 0], c)
            return c

    source = sve_codegen.generate(_lower(ScaledReluSum))["kernels/sve/scaled_relu_sum.c"]
    assert "static inline float pypto_cpu_relu(float value) {" in source
    assert "void scaled_relu_sum_kernel(float* a, float alpha, float* c, int64_t n) {" in source
    assert "            partial[lane] += pypto_cpu_relu(a[i + lane] * alpha);\n" in source
    # ReLU may compile to a select, so the product still reaches the accumulation.
    assert "-ffp-contract=off" in source

    @pl.program
    class LoadsOutput:
        @pl.function(type=pl.FunctionType.InCore)
        def loads_output(
            self,
            a: pl.Tensor[[1, 16], pl.FP32],
            c: pl.Out[pl.Tensor[[1, 1], pl.FP32]],
        ) -> pl.Tensor[[1, 1], pl.FP32]:
            x = pl.load(a, [0, 0], [1, 16])
            _unused_output = pl.load(c, [0, 0], [1, 1])
            scratch = pl.create_tile([1, 16], pl.FP32)
            c = pl.store(pl.row_sum(x, scratch), [0, 0], c)
            return c

    with pytest.raises(ValueError, match="read-only input tensors"):
        sve_codegen.generate(_lower(LoadsOutput))

    @pl.program
    class MismatchedRows:
        @pl.function(type=pl.FunctionType.InCore)
        def mismatched(
            self,
            a: pl.Tensor[[1, 16], pl.FP32],
            b: pl.Tensor[[1, 32], pl.FP32],
            c: pl.Out[pl.Tensor[[1, 1], pl.FP32]],
        ) -> pl.Tensor[[1, 1], pl.FP32]:
            x = pl.load(a, [0, 0], [1, 16])
            _unused_row = pl.load(b, [0, 0], [1, 32])
            scratch = pl.create_tile([1, 16], pl.FP32)
            c = pl.store(pl.row_sum(x, scratch), [0, 0], c)
            return c

    with pytest.raises(ValueError, match="same length"):
        sve_codegen.generate(_lower(MismatchedRows))

    @pl.program
    class UnusedWiderInput:
        @pl.function(type=pl.FunctionType.InCore)
        def unused_wider(
            self,
            a: pl.Tensor[[1, 16], pl.FP32],
            b: pl.Tensor[[1, 32], pl.FP32],
            c: pl.Out[pl.Tensor[[1, 1], pl.FP32]],
        ) -> pl.Tensor[[1, 1], pl.FP32]:
            x = pl.load(a, [0, 0], [1, 16])
            scratch = pl.create_tile([1, 16], pl.FP32)
            c = pl.store(pl.row_sum(x, scratch), [0, 0], c)
            return c

    # n bounds every input prefix, so an unused input must share the width too.
    with pytest.raises(ValueError, match=r"input 'b' has shape \[1, 32\]"):
        sve_codegen.generate(_lower(UnusedWiderInput))

    @pl.program
    class OpAfterSum:
        @pl.function(type=pl.FunctionType.InCore)
        def op_after_sum(
            self,
            a: pl.Tensor[[1, 16], pl.FP32],
            c: pl.Out[pl.Tensor[[1, 1], pl.FP32]],
        ) -> pl.Tensor[[1, 1], pl.FP32]:
            x = pl.load(a, [0, 0], [1, 16])
            scratch = pl.create_tile([1, 16], pl.FP32)
            total = pl.row_sum(x, scratch)
            _late = pl.mul(x, x)
            c = pl.store(total, [0, 0], c)
            return c

    with pytest.raises(ValueError, match="does not support operator tile.mul after the row_sum"):
        sve_codegen.generate(_lower(OpAfterSum))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
