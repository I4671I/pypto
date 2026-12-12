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
import functools
import json
import os
import platform
import re
import shutil
import subprocess
import tempfile
import threading
from dataclasses import replace
from pathlib import Path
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


def _shifted_in_place(load_offset: int, store_offset: int, length: int = 3):
    """c[store_offset : store_offset + 2] = 2 * c[load_offset : load_offset + 2] on one InOut tensor."""

    @pl.program
    class ShiftedInPlace:
        @pl.function(type=pl.FunctionType.InCore)
        def shifted(self, c: pl.InOut[pl.Tensor[[length], pl.FP32]]) -> pl.Tensor[[length], pl.FP32]:
            x = pl.load(c, [load_offset], [2])
            c = pl.store(pl.add(x, x), [store_offset], c)
            return c

    return ShiftedInPlace


def test_rejects_store_ahead_of_a_loaded_window_of_the_same_tensor():
    """A store one element ahead of the load would read its own writes.

    Tile semantics load c[0:2] before storing, so [1, 3, 5] becomes [1, 2, 6].
    The fused loop 'c[i + 1] = c_in + c_in' with 'c_in = c[i]' reads, in
    iteration 1, the c[1] that iteration 0 just wrote and gives [1, 2, 4], so
    codegen must refuse. (Before the check, the kernel was emitted and passed
    the runtime overlap check, which only compares different arguments.)
    """
    with pytest.raises(ValueError, match="starts 1 element"):
        sve_codegen.generate(_lower(_shifted_in_place(0, 1)))


@pytest.mark.parametrize(
    ("length", "load_offset", "store_offset", "expected"),
    [
        (3, 0, 0, [2.0, 6.0, 5.0]),  # same window: each element is read, then written
        (3, 1, 0, [6.0, 10.0, 5.0]),  # store behind the load: iteration i writes c[i] after reading it
        # A store exactly one window (2 elements) ahead writes only elements that
        # no iteration loads, so the rule's boundary is accepted.
        (4, 0, 2, [1.0, 3.0, 2.0, 6.0]),
    ],
)
def test_in_place_store_at_or_behind_the_load_matches_tile_semantics(
    tmp_path, length, load_offset, store_offset, expected
):
    program = _shifted_in_place(load_offset, store_offset, length)
    source = sve_codegen.generate(_lower(program))["kernels/sve/shifted.c"]
    element = f"c[i + {load_offset}]" if load_offset else "c[i]"
    assert f"        const float c_in = {element};\n" in source
    compiled = _compile_cpu(program, tmp_path)
    c = torch.tensor([1.0, 3.0, 5.0, 7.0][:length])
    compiled(c)
    assert c.tolist() == expected


@pytest.mark.parametrize("block_size", [0, 128])
def test_writable_load_keeps_its_value_after_a_store_to_the_same_element(tmp_path, block_size):
    """Later uses of a tile see the loaded value, not what a store wrote since.

    'x' is loaded from c before c is updated in place. Inlining it as 'c[i]'
    would make the second store read the element the first store just wrote
    (d = (c + a) * 2); tile semantics give d = 2 * c. The input 'a' is never
    written, so its load stays inline.
    """

    @pl.program
    class UpdateAndScale:
        @pl.function(type=pl.FunctionType.InCore)
        def update_and_scale(
            self,
            a: pl.Tensor[[129], pl.FP32],
            c: pl.InOut[pl.Tensor[[129], pl.FP32]],
            d: pl.Out[pl.Tensor[[129], pl.FP32]],
        ) -> tuple[pl.Tensor[[129], pl.FP32], pl.Tensor[[129], pl.FP32]]:
            y = pl.load(a, [0], [129])
            x = pl.load(c, [0], [129])
            c = pl.store(pl.add(x, y), [0], c)
            d = pl.store(pl.mul(x, 2.0), [0], d)
            return c, d

    target = sve_codegen.SVETargetConfig(
        compiler="cc",
        march="native",
        vector_bits=None,
        loop_block_size=block_size,
        restrict_writes=bool(block_size),
    )
    source = sve_codegen.generate(_lower(UpdateAndScale), target)["kernels/sve/update_and_scale.c"]
    assert "const float c_in = c[i];\n" in source
    assert "c[i] = c_in + a[i];\n" in source
    assert "d[i] = c_in * 0x1.0000000000000p+1f;\n" in source
    compiled = _compile_cpu(UpdateAndScale, tmp_path, target)
    a, c, d = torch.randn(129), torch.randn(129), torch.empty(129)
    before = c.clone()
    compiled(a, c, d)
    assert torch.equal(c, before + a)
    assert torch.equal(d, before * 2.0)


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


def _negative_view(value: complex, shape: tuple[int, ...]) -> torch.Tensor:
    """A float32 view whose memory holds imag(value) while its value is -imag(value).

    conj().imag of a complex tensor is a negative view with stride 2, so it is
    contiguous only when it has a single element, which is what these tests use.
    """
    view = torch.full(shape, value, dtype=torch.complex64).conj().imag
    assert view.is_neg() and view.is_contiguous()
    return view


def test_cpu_runtime_rejects_negative_views(tmp_path):
    compiled = ir.compile(
        _vector_add(1),
        strategy=ir.OptimizationStrategy.CPUSVE,
        output_dir=str(tmp_path),
        dump_passes=False,
    )
    assert isinstance(compiled, cpu_program.CPUCompiledProgram)
    # Handing the kernel the raw memory of a negative view would flip the sign.
    negative, negative_out = _negative_view(1 + 2j, (1,)), _negative_view(0j, (1,))
    b, c = torch.randn(1), torch.zeros(1)
    installed = compiled._native_dispatch
    for dispatch in (installed, None):
        compiled._native_dispatch = dispatch
        with pytest.raises(ValueError, match="'a' is a negative view"):
            compiled(negative, b, c)
        with pytest.raises(ValueError, match="'c' is a negative view"):
            compiled(b, b, negative_out)
        compiled(negative.resolve_neg(), b, c)
        assert torch.equal(c, b - 2)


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


def test_cpu_runtime_skips_native_extension_without_negative_view_check(tmp_path, monkeypatch):
    # A module built before the negative-view check would hand such a view's
    # raw memory to the kernel, so the checked Python path is used instead.
    stale = SimpleNamespace(supports_row_matrices=True)
    monkeypatch.setattr(cpu_program, "_native_cpu_runtime", lambda version: stale)
    compiled = _compile_cpu(_vector_add(1), tmp_path)
    assert isinstance(compiled, cpu_program.CPUCompiledProgram)
    assert compiled._native_dispatch is None
    with pytest.raises(ValueError, match="negative view"):
        compiled(_negative_view(1 + 2j, (1,)), torch.ones(1), torch.empty(1))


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


# ----------------------------------------------------------------------- matmul


def _matmul(m: int, k: int, n: int):
    @pl.program
    class Matmul:
        @pl.function(type=pl.FunctionType.InCore)
        def mm(
            self,
            a: pl.Tensor[[m, k], pl.FP32],
            b: pl.Tensor[[k, n], pl.FP32],
            c: pl.Out[pl.Tensor[[m, n], pl.FP32]],
        ) -> pl.Tensor[[m, n], pl.FP32]:
            product = pl.matmul(a, b)
            c = pl.tensor.assemble(c, product, [0, 0])
            return c

    return Matmul


def _windowed_matmul():
    """C[4:17, 6:25] = A[3:16, 2:9] @ B[1:8, 5:24] with explicit tile code."""

    @pl.program
    class WindowedMatmul:
        @pl.function(type=pl.FunctionType.InCore)
        def window_mm(
            self,
            a: pl.Tensor[[20, 12], pl.FP32],
            b: pl.Tensor[[9, 40], pl.FP32],
            c: pl.Out[pl.Tensor[[30, 50], pl.FP32]],
        ) -> pl.Tensor[[30, 50], pl.FP32]:
            x = pl.load(a, [3, 2], [13, 7])
            y = pl.load(b, [1, 5], [7, 19])
            c = pl.store(pl.matmul(x, y), [4, 6], c)
            return c

    return WindowedMatmul


def _fma_fp32(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Return fmaf(a, b, c) element-wise for float32 arrays, correctly rounded.

    The product of two float32 values is exact in float64. Their sum with c is
    rounded to odd (Boldo and Melquiond): an inexact float64 sum moves to the
    neighbour with an odd significand. With 53 >= 24 + 2 bits, rounding that
    value to float32 gives the correctly rounded fused result, which plain
    float64 rounding followed by float32 rounding would not always do.
    """
    product = a.astype(np.float64) * b.astype(np.float64)
    addend = c.astype(np.float64)
    total = product + addend
    # TwoSum: the exact rounding error of product + addend.
    addend_part = total - product
    error = (product - (total - addend_part)) + (addend - addend_part)
    even = (total.view(np.int64) & 1) == 0
    toward = np.where(error > 0, np.inf, -np.inf)
    total = np.where((error != 0) & even, np.nextafter(total, toward), total)
    return total.astype(np.float32)


def _matmul_reference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """K-ordered fused multiply-add chain from +0.0, the tile.matmul contract."""
    acc = np.zeros((a.shape[0], b.shape[1]), dtype=np.float32)
    for q in range(a.shape[1]):
        acc = _fma_fp32(a[:, q : q + 1], b[q : q + 1, :], acc)
    return acc


def test_matmul_reference_is_fused_and_k_ordered():
    # (1 + 2^-12)^2 = 1 + 2^-11 + 2^-24 rounds to 1 + 2^-11 in float32. Added
    # to -(1 + 2^-11) in K order, a fused step keeps 2^-24; rounding the
    # product first, or adding in the other order, gives exactly zero.
    a = np.array([[-(1 + 2.0**-11), 1 + 2.0**-12]], dtype=np.float32)
    b = np.array([[1.0], [1 + 2.0**-12]], dtype=np.float32)
    assert _matmul_reference(a, b)[0, 0] == 2.0**-24
    assert _matmul_reference(a[:, ::-1].copy(), b[::-1].copy())[0, 0] == 0.0


def test_matmul_sme_codegen_and_config():
    target = sve_codegen.SVETargetConfig.sme()
    files = sve_codegen.generate(_lower(_matmul(13, 7, 19)), target)
    source = files["kernels/sve/mm.c"]
    config = json.loads(files["kernels/sve/mm.json"])

    assert "#include <arm_sme.h>" in source
    assert '__arm_new("za") __arm_locally_streaming' in source
    assert "int mm_kernel(const float* restrict a, const float* restrict b, float* restrict c) {" in source
    # Four ZA tiles per 2T x 2T block, masked by row and column predicates.
    for tile, rows, cols, lhs, rhs in [(0, 0, 0, 0, 0), (1, 0, 1, 0, 1), (2, 1, 0, 1, 0), (3, 1, 1, 1, 1)]:
        assert f"svmopa_za32_f32_m({tile}, pm{rows}, pn{cols}, a{lhs}, b{rhs});" in source
    assert "const uint64_t panel = 2 * svcntsw();" in source  # SVL is read at run time
    # A is transposed through ZA: rows go in as horizontal slices of tiles 0
    # and 1, and each vertical slice (one K step) is stored to the panel.
    # Rows past M (13) load with an all-false predicate, which writes +0.0.
    assert (
        "svld1_hor_za32(0, (uint32_t)r, i < 13 ? pk : svpfalse_b(), a + (i < 13 ? i : 0) * 7 + q0);" in source
    )
    assert "svst1_ver_za32(0, (uint32_t)c, all, ap_panel + (q0 + c) * panel);" in source
    assert "svst1_ver_za32(1, (uint32_t)c, all, ap_panel + (q0 + c) * panel + t);" in source
    # Only K steps below K are stored: the panel holds K steps, so storing all
    # T slices of the last step would run past it (at M = K = N = 1 and SVL 512
    # the workspace has 64 floats and the stores would reach float 512).
    assert "const uint64_t steps = 7 - q0 < t ? 7 - q0 : t;" in source
    assert "for (uint64_t c = 0; c < steps; ++c) {" in source
    # The pack routine and the multiply routine each own ZA and stream.
    assert source.count('__arm_new("za") __arm_locally_streaming') == 2
    assert "mm_sme_pack_a(a, ap);" in source
    assert "mm_sme_tiles(ap, b, c);" in source
    assert "// Returns 0, or 1 when the workspace cannot be allocated." in source
    assert config["operation"] == "matmul"
    assert config["engine"] == sve_codegen.MATMUL_ENGINE_SME
    assert config["matmul"] == {
        "m": 13,
        "n": 19,
        "k": 7,
        "lhs": {"param": "a", "offset": [0, 0], "shape": [13, 7]},
        "rhs": {"param": "b", "offset": [0, 0], "shape": [7, 19]},
        "out": {"param": "c", "offset": [0, 0], "shape": [13, 19]},
    }
    assert config["flags"] == ["-O3", "-march=armv8.2-a+sme"]
    assert config["link_flags"] == ["--rtlib=compiler-rt", "-Wl,-z,defs"]
    assert "n" not in config and config["return_indices"] == [2]
    assert [p["shape"] for p in config["params"]] == [[13, 7], [7, 19], [13, 19]]


def test_matmul_sme_codegen_blocks_k_and_caches_the_workspace():
    """K = 300 spans two SME K blocks of 256 steps.

    The streaming routine first copies B into K-major panels after A's, then
    multiplies K block by K block. The first block starts ZA from zero; the
    second must load the C rows the first stored, or it would drop 256 terms of
    every chain. The entry takes its workspace from a file-scope cache only
    when the cached block is large enough (the size depends on the run-time
    SVL) and gives it back afterwards.
    """
    files = sve_codegen.generate(_lower(_matmul(70, 300, 37)), sve_codegen.SVETargetConfig.sme())
    source = files["kernels/sve/mm.c"]
    assert "float* bp = ap + (70 + panel - 1) / panel * panel * 300;" in source
    assert "svst1_f32(all, bp_panel + q * panel, svld1_f32(pn0, b + q * 37 + j));" in source
    assert "for (uint64_t q0 = 0; q0 < 300; q0 += 256) {" in source
    assert "for (uint64_t i0 = 0; i0 < 70; i0 += 4 * panel) {" in source
    assert "if (q0 == 0) {" in source and "svzero_za();" in source
    assert "svld1_hor_za32(0, r, pn0, c + (i + r) * 37 + j);" in source
    assert "svld1_hor_za32(3, r, pn1, c + (i + t + r) * 37 + j1);" in source
    assert "static void* mm_sme_workspace;" in source
    assert "if (block != NULL && *(const uint64_t*)block >= floats) {" in source
    assert "float* ap = mm_sme_take((padded_rows + padded_cols) * 300);" in source
    assert "mm_sme_give(ap);" in source


def test_matmul_rejects_a_workspace_past_the_byte_limit():
    # Each operand stays under 2**62 bytes (A and B 2**61, C 2**60), but the SME
    # workspace, A and B padded to whole panels, would reach 2**62 bytes; past
    # the limit the kernel's uint64_t byte counts are no longer known to be safe.
    with pytest.raises(ValueError, match="too large"):
        sve_codegen.generate(_lower(_matmul(2**29, 2**30, 2**29)), sve_codegen.SVETargetConfig.sme())


def test_matmul_portable_codegen_uses_explicit_fma():
    files = sve_codegen.generate(_lower(_matmul(13, 7, 19)))
    source = files["kernels/sve/mm.c"]
    config = json.loads(files["kernels/sve/mm.json"])

    assert config["engine"] == sve_codegen.MATMUL_ENGINE_PORTABLE
    assert "c_row[j] = fmaf(a_iq, b_row[j], c_row[j]);" in source
    assert "arm_sme" not in source and "malloc" not in source
    # fmaf fixes the rounding, so no contraction flag is needed. A host without
    # a fused multiply-add instruction calls libm's fmaf instead of inlining it.
    assert config["flags"] == ["-O3", "-march=armv8.2-a+sve", "-msve-vector-bits=512"]
    assert config["link_flags"] == ["-lm"]


def test_matmul_windows_use_offsets_and_leading_dimensions():
    sme = sve_codegen.generate(_lower(_windowed_matmul()), sve_codegen.SVETargetConfig.sme())
    source = sme["kernels/sve/window_mm.c"]
    # Window origins: A 3 * 12 + 2, B 1 * 40 + 5, C 4 * 50 + 6.
    # The pack routine gets the A window origin and steps rows by A's leading dimension.
    assert "window_mm_sme_pack_a(a + 38, ap);" in source
    assert "a + (i1 < 13 ? i1 : 0) * 12 + q0);" in source
    assert "window_mm_sme_tiles(ap, b + 45, c + 206);" in source
    assert "svld1_f32(pn0, b + q * 40 + j)" in source
    assert "svst1_hor_za32(0, r, pn0, c + (i + r) * 50 + j);" in source
    config = json.loads(sme["kernels/sve/window_mm.json"])
    assert config["matmul"]["lhs"] == {"param": "a", "offset": [3, 2], "shape": [13, 7]}
    assert config["matmul"]["out"] == {"param": "c", "offset": [4, 6], "shape": [13, 19]}
    portable = sve_codegen.generate(_lower(_windowed_matmul()))["kernels/sve/window_mm.c"]
    assert "float* c_row = c + 206 + i * 50;" in portable
    assert "const float* b_row = b + 45 + q * 40;" in portable


def test_matmul_parameter_names_avoid_kernel_identifiers():
    @pl.program
    class Clash:
        @pl.function(type=pl.FunctionType.InCore)
        def mm(
            self,
            ap: pl.Tensor[[4, 3], pl.FP32],
            panel: pl.Tensor[[3, 5], pl.FP32],
            mm_sme_tiles: pl.Out[pl.Tensor[[4, 5], pl.FP32]],
        ) -> pl.Tensor[[4, 5], pl.FP32]:
            mm_sme_tiles = pl.tensor.assemble(mm_sme_tiles, pl.matmul(ap, panel), [0, 0])
            return mm_sme_tiles

    source = sve_codegen.generate(_lower(Clash), sve_codegen.SVETargetConfig.sme())["kernels/sve/mm.c"]
    assert "int mm_kernel(const float* restrict ap_1, const float* restrict panel_1, " in source
    assert "float* restrict mm_sme_tiles_1) {" in source
    assert "mm_sme_tiles(ap, panel_1, mm_sme_tiles_1);" in source

    # The SME entry also declares padded_cols and calls the file-scope helpers
    # that take and give back the cached workspace; a parameter with one of
    # these names would hide it inside the entry and break the build.
    @pl.program
    class WorkspaceClash:
        @pl.function(type=pl.FunctionType.InCore)
        def mm(
            self,
            padded_cols: pl.Tensor[[4, 3], pl.FP32],
            mm_sme_take: pl.Tensor[[3, 5], pl.FP32],
            mm_sme_give: pl.Out[pl.Tensor[[4, 5], pl.FP32]],
        ) -> pl.Tensor[[4, 5], pl.FP32]:
            mm_sme_give = pl.tensor.assemble(mm_sme_give, pl.matmul(padded_cols, mm_sme_take), [0, 0])
            return mm_sme_give

    files = sve_codegen.generate(_lower(WorkspaceClash), sve_codegen.SVETargetConfig.sme())
    source = files["kernels/sve/mm.c"]
    assert "const float* restrict padded_cols_1" in source
    assert "const float* restrict mm_sme_take_1" in source
    assert "float* restrict mm_sme_give_1) {" in source
    assert "float* ap = mm_sme_take((padded_rows + padded_cols) * 3);" in source
    assert "mm_sme_tiles(ap, mm_sme_take_1, mm_sme_give_1);" in source
    assert "mm_sme_give(ap);" in source

    # The entry calls the streaming routine that packs A, too.
    @pl.program
    class PackClash:
        @pl.function(type=pl.FunctionType.InCore)
        def mm(
            self,
            mm_sme_pack_a: pl.Tensor[[4, 3], pl.FP32],
            b: pl.Tensor[[3, 5], pl.FP32],
            c: pl.Out[pl.Tensor[[4, 5], pl.FP32]],
        ) -> pl.Tensor[[4, 5], pl.FP32]:
            c = pl.tensor.assemble(c, pl.matmul(mm_sme_pack_a, b), [0, 0])
            return c

    source = sve_codegen.generate(_lower(PackClash), sve_codegen.SVETargetConfig.sme())["kernels/sve/mm.c"]
    assert "const float* restrict mm_sme_pack_a_1" in source
    assert "mm_sme_pack_a(mm_sme_pack_a_1, ap);" in source


def test_matmul_parameter_names_avoid_header_macros():
    # <math.h> defines NAN and math_errhandling, and <stdlib.h> EXIT_SUCCESS, as
    # macros; kept verbatim, they would expand inside the parameter list.
    @pl.program
    class Macros:
        @pl.function(type=pl.FunctionType.InCore)
        def mm(
            self,
            NAN: pl.Tensor[[4, 3], pl.FP32],
            EXIT_SUCCESS: pl.Tensor[[3, 5], pl.FP32],
            math_errhandling: pl.Out[pl.Tensor[[4, 5], pl.FP32]],
        ) -> pl.Tensor[[4, 5], pl.FP32]:
            math_errhandling = pl.tensor.assemble(math_errhandling, pl.matmul(NAN, EXIT_SUCCESS), [0, 0])
            return math_errhandling

    lowered = _lower(Macros)
    expected = (
        "(const float* restrict NAN_1, const float* restrict EXIT_SUCCESS_1, "
        "float* restrict math_errhandling_1)"
    )
    for target in (sve_codegen.SVETargetConfig(), sve_codegen.SVETargetConfig.sme(), _SVE_MATMUL_TARGET):
        assert f"int mm_kernel{expected} {{" in sve_codegen.generate(lowered, target)["kernels/sve/mm.c"]


# Vector-length agnostic, so one build runs at every SVE vector length.
_SVE_MATMUL_TARGET = sve_codegen.SVETargetConfig(
    vector_bits=None, matmul_engine=sve_codegen.MATMUL_ENGINE_SVE
)


def test_matmul_sve_codegen_and_config():
    files = sve_codegen.generate(_lower(_matmul(13, 7, 19)), _SVE_MATMUL_TARGET)
    source = files["kernels/sve/mm.c"]
    config = json.loads(files["kernels/sve/mm.json"])

    assert "#include <arm_sve.h>" in source and "arm_sme" not in source
    assert "int mm_kernel(const float* restrict a, const float* restrict b, float* restrict c) {" in source
    assert "const uint64_t t = svcntw();" in source  # the vector length is read at run time
    # The entry packs both operands into the cached workspace (A's 8-row
    # panels, M = 13 padded to 16 rows, then B's 2T-column panels), so it can
    # fail to allocate.
    assert "// Returns 0, or 1 when the workspace cannot be allocated." in source
    assert "const uint64_t padded_rows = 16;" in source
    assert "float* ap = mm_sve_take((padded_rows + padded_cols) * 7);" in source
    assert "mm_sve_pack_a(a, ap);" in source
    assert "mm_sve_pack_b(b, ap + padded_rows * 7);" in source
    assert "mm_sve_tiles(ap, c);" in source and "mm_sve_give(ap);" in source
    # Packed A is K-major in panels of 8 rows, transposed T K steps at a time:
    # rows past M load as zero (addressed at the panel's first row), and the
    # ST4W predicates stop at K, counted in half K steps.
    assert "const svfloat32_t r0 = svld1_f32(pk, a + i0 * 7 + q0);" in source
    assert (
        "const svfloat32_t r5 = svld1_f32(13 - i0 > 5 ? pk : svpfalse_b(), "
        "a + (13 - i0 > 5 ? i0 + 5 : i0) * 7 + q0);"
    ) in source
    assert "const uint64_t live = 2 * (7 - q0);" in source
    assert "svst4_f32(svwhilelt_b32_u64(t, live), ap_panel + q0 * 8 + 4 * t," in source
    # With live <= T the ZIP2 store's address would lie past the panel, and for
    # K = 1 at 512 bits past the workspace too, so the store is skipped.
    assert "            if (live > t) {\n                svst4_f32(svwhilelt_b32_u64(t, live)," in source
    # Packed B holds 2T columns per K step; columns past N load as zero.
    assert "svst1_f32(all, bp_panel + q * panel + t, svld1_vnum_f32(pn1, b + q * 19 + j, 1));" in source
    assert "const float* bp = ap + 112;" in source  # B's panels follow A's 16 x 7 floats
    # Each K step loads the 8 rows' values as two quadwords and multiplies
    # each B vector by one row's value: FMLA by element, in 4-step rounds and
    # a tail loop for the K block's last steps.
    assert "const svfloat32_t a1_3 = svld1rq_f32(all, a_panel + (q + 3) * 8 + 4);" in source
    assert source.count("acc7_1 = svmla_lane_f32(acc7_1, b1_3, a1_3, 3);") == 1
    assert "const svfloat32_t a0 = svld1rq_f32(all, a_panel + q * 8);" in source
    assert "acc4_1 = svmla_lane_f32(acc4_1, b1, a1, 0);" in source
    # Later K blocks continue each output's chain from the stored partial sum;
    # rows of the last block past M are neither loaded nor stored.
    assert "const uint64_t rows = 13 - i < 8 ? 13 - i : 8;" in source
    assert "acc0_0 = svld1_f32(pn0, c + (i + 0) * 19 + j);" in source
    assert "acc0_0 = svdup_n_f32(0.0f);" in source
    assert "if (rows > 4) {" in source
    assert "svst1_f32(pn1, c + (i + 4) * 19 + j1, acc4_1);" in source
    assert config["engine"] == sve_codegen.MATMUL_ENGINE_SVE
    assert config["flags"] == ["-O3", "-march=armv8.2-a+sve"]
    assert config["link_flags"] == []  # FMLA intrinsics need no libm
    assert config["matmul"]["m"] == 13 and config["return_indices"] == [2]


def test_matmul_sve_codegen_blocks_k_and_rows():
    # K = 300 is a full 256-step block plus 44 steps; M = 150 is a row block of
    # 16 panels (128 rows) plus 22 rows, the last panel padded to 24.
    source = sve_codegen.generate(_lower(_matmul(150, 300, 57)), _SVE_MATMUL_TARGET)["kernels/sve/mm.c"]
    assert "for (uint64_t q0 = 0; q0 < 300; q0 += 256) {" in source
    assert "const uint64_t q1 = q0 + 256 < 300 ? q0 + 256 : 300;" in source
    assert "for (uint64_t i0 = 0; i0 < 150; i0 += 128) {" in source
    assert "const uint64_t padded_rows = 152;" in source
    assert "const float* bp = ap + 45600;" in source  # 152 x 300
    # A row count that fills its panels leaves no padding.
    small = sve_codegen.generate(_lower(_matmul(16, 4, 5)), _SVE_MATMUL_TARGET)["kernels/sve/mm.c"]
    assert "const uint64_t padded_rows = 16;" in small


def test_matmul_sve_windows_use_offsets_and_leading_dimensions():
    files = sve_codegen.generate(_lower(_windowed_matmul()), _SVE_MATMUL_TARGET)
    source = files["kernels/sve/window_mm.c"]
    # Window origins: A 3 * 12 + 2, B 1 * 40 + 5, C 4 * 50 + 6. The packing
    # routines and the multiply take the origins and use the leading dimensions.
    assert "window_mm_sve_pack_a(a + 38, ap);" in source
    assert "window_mm_sve_pack_b(b + 45, ap + padded_rows * 7);" in source
    assert "window_mm_sve_tiles(ap, c + 206);" in source
    assert "const svfloat32_t r0 = svld1_f32(pk, a + i0 * 12 + q0);" in source
    assert "svld1_vnum_f32(pn1, b + q * 40 + j, 1)" in source
    assert "svst1_f32(pn1, c + (i + 4) * 50 + j1, acc4_1);" in source
    assert "svwhilelt_b32_u64(j + t, 19)" in source


def test_matmul_sve_parameter_names_avoid_kernel_identifiers():
    # The SVE entry calls svcntw, its packing and multiply routines, and the
    # workspace helpers, and declares padded_cols; a parameter with one of
    # these names would hide it inside the entry and break the build.
    @pl.program
    class Clash:
        @pl.function(type=pl.FunctionType.InCore)
        def mm(
            self,
            svcntw: pl.Tensor[[4, 3], pl.FP32],
            mm_sve_pack_b: pl.Tensor[[3, 5], pl.FP32],
            mm_sve_tiles: pl.Out[pl.Tensor[[4, 5], pl.FP32]],
        ) -> pl.Tensor[[4, 5], pl.FP32]:
            mm_sve_tiles = pl.tensor.assemble(mm_sve_tiles, pl.matmul(svcntw, mm_sve_pack_b), [0, 0])
            return mm_sve_tiles

    lowered = _lower(Clash)
    source = sve_codegen.generate(lowered, _SVE_MATMUL_TARGET)["kernels/sve/mm.c"]
    assert "int mm_kernel(const float* restrict svcntw_1, const float* restrict mm_sve_pack_b_1, " in source
    assert "float* restrict mm_sve_tiles_1) {" in source
    assert "mm_sve_pack_b(mm_sve_pack_b_1, ap + padded_rows * 3);" in source
    assert "mm_sve_tiles(ap, mm_sve_tiles_1);" in source
    # These names are reserved for the SVE engine only.
    portable = sve_codegen.generate(lowered)["kernels/sve/mm.c"]
    assert "int mm_kernel(const float* restrict svcntw, const float* restrict mm_sve_pack_b, " in portable

    @pl.program
    class WorkspaceClash:
        @pl.function(type=pl.FunctionType.InCore)
        def mm(
            self,
            padded_cols: pl.Tensor[[4, 3], pl.FP32],
            mm_sve_take: pl.Tensor[[3, 5], pl.FP32],
            mm_sve_give: pl.Out[pl.Tensor[[4, 5], pl.FP32]],
        ) -> pl.Tensor[[4, 5], pl.FP32]:
            mm_sve_give = pl.tensor.assemble(mm_sve_give, pl.matmul(padded_cols, mm_sve_take), [0, 0])
            return mm_sve_give

    source = sve_codegen.generate(_lower(WorkspaceClash), _SVE_MATMUL_TARGET)["kernels/sve/mm.c"]
    assert (
        "int mm_kernel(const float* restrict padded_cols_1, const float* restrict mm_sve_take_1, " in source
    )
    assert "float* ap = mm_sve_take((padded_rows + padded_cols) * 3);" in source
    assert "mm_sve_pack_a(padded_cols_1, ap);" in source
    assert "mm_sve_tiles(ap, mm_sve_give_1);" in source and "mm_sve_give(ap);" in source

    @pl.program
    class PackClash:
        @pl.function(type=pl.FunctionType.InCore)
        def mm(
            self,
            mm_sve_pack_a: pl.Tensor[[4, 3], pl.FP32],
            b: pl.Tensor[[3, 5], pl.FP32],
            c: pl.Out[pl.Tensor[[4, 5], pl.FP32]],
        ) -> pl.Tensor[[4, 5], pl.FP32]:
            c = pl.tensor.assemble(c, pl.matmul(mm_sve_pack_a, b), [0, 0])
            return c

    source = sve_codegen.generate(_lower(PackClash), _SVE_MATMUL_TARGET)["kernels/sve/mm.c"]
    assert "mm_sve_pack_a(mm_sve_pack_a_1, ap);" in source


def test_matmul_engine_selection_and_validation():
    lowered = _lower(_matmul(4, 3, 5))

    def engine(target):
        return json.loads(sve_codegen.generate(lowered, target)["kernels/sve/mm.json"])["engine"]

    # "auto" keeps the earlier choice: SME when the target enables it, else portable.
    assert engine(sve_codegen.SVETargetConfig()) == sve_codegen.MATMUL_ENGINE_PORTABLE
    assert engine(sve_codegen.SVETargetConfig.sme()) == sve_codegen.MATMUL_ENGINE_SME
    assert engine(_SVE_MATMUL_TARGET) == sve_codegen.MATMUL_ENGINE_SVE
    portable_on_sme = replace(sve_codegen.SVETargetConfig.sme(), matmul_engine="portable")
    assert engine(portable_on_sme) == sve_codegen.MATMUL_ENGINE_PORTABLE
    # A fixed vector length is allowed: the kernel is then correct only at that length.
    fixed = replace(_SVE_MATMUL_TARGET, vector_bits=256)
    assert json.loads(sve_codegen.generate(lowered, fixed)["kernels/sve/mm.json"])["flags"][-1] == (
        "-msve-vector-bits=256"
    )
    with pytest.raises(ValueError, match="matmul_engine must be one of"):
        sve_codegen.SVETargetConfig(matmul_engine="neon")
    with pytest.raises(ValueError, match="matmul_engine='sve' needs a march that names SVE"):
        sve_codegen.SVETargetConfig(march="armv8.2-a+sme", vector_bits=None, matmul_engine="sve")
    with pytest.raises(ValueError, match="matmul_engine='sve' needs a march that names SVE"):
        sve_codegen.SVETargetConfig(compiler="cc", march="native", vector_bits=None, matmul_engine="sve")
    with pytest.raises(ValueError, match="matmul_engine='sme' needs an SME-enabled march"):
        sve_codegen.SVETargetConfig(matmul_engine="sme")


@pytest.mark.parametrize(
    "march,expected",
    [
        ("armv8.2-a+sve", True),
        ("armv8.2-a+sve2", True),
        ("armv8.2-a+sve+sme", True),
        ("armv8.2-a+sme", False),
        ("armv8.2-a", False),
        ("native", False),
        ("armv9-a", True),  # Armv9-A includes SVE2
        ("armv9-a+nosve", False),
        ("armv8.2-a+sve2+nosve2", True),  # the base SVE that +sve2 implied stays
        ("armv8.2-a+sve+nosve", False),
        ("armv8.2-a+nosve+sve", True),
        ("armv9-a+ssve-fp8fma", True),  # streaming-SVE extensions do not cancel SVE
    ],
)
def test_sve_modifiers_apply_left_to_right(march, expected):
    assert sve_codegen.SVETargetConfig(march=march, vector_bits=None).uses_sve is expected


@functools.cache
def _sve_intrinsics_compiler() -> str | None:
    """Return $PYPTO_TEST_SVE_CC (default cc) when it compiles SVE intrinsics on this AArch64 host.

    GCC 10 and later and Clang provide the intrinsics the SVE matmul engine
    uses; an older or SVE-less compiler makes the SVE tests skip instead of fail.
    """
    if platform.machine() != "aarch64":
        return None
    compiler = os.environ.get("PYPTO_TEST_SVE_CC", "cc")
    if shutil.which(compiler) is None:
        return None
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / "probe.c"
        source.write_text(
            "#include <arm_sve.h>\n"
            "svfloat32_t probe(svfloat32_t a, svfloat32_t b, svfloat32_t c) {\n"
            "    return svmla_lane_f32(a, b, svld1rq_f32(svptrue_b32(), (const float*)0), 1);\n"
            "}\n"
        )
        command = [
            compiler,
            "-march=armv8.2-a+sve",
            "-c",
            str(source),
            "-o",
            str(Path(directory) / "probe.o"),
        ]
        result = subprocess.run(command, capture_output=True, check=False)
    return compiler if result.returncode == 0 else None


@pytest.mark.skipif(
    _sve_intrinsics_compiler() is None, reason="needs an AArch64 compiler with SVE intrinsics"
)
def test_matmul_sve_compiles_to_fmla_by_element(tmp_path):
    compiler = _sve_intrinsics_compiler()
    assert compiler is not None
    source = tmp_path / "mm.c"
    source.write_text(
        sve_codegen.generate(_lower(_matmul(13, 7, 19)), _SVE_MATMUL_TARGET)["kernels/sve/mm.c"]
    )
    assembly = tmp_path / "mm.s"
    subprocess.run(
        [compiler, "-O3", "-march=armv8.2-a+sve", "-S", str(source), "-o", str(assembly)],
        check=True,
        capture_output=True,
        text=True,
    )
    # Only the multiply is checked: a compiler may load the four A values with
    # LD1RQW or with LDR Q plus a quadword DUP.
    assert re.search(r"\bfmla\s+z\d+\.s,\s*z\d+\.s,\s*z[0-7]\.s\[[0-3]\]", assembly.read_text())


def _padded_k_matmul():
    """A whose valid K (2) is narrower than its physical K (4) and B's valid K."""

    @pl.program
    class PaddedK:
        @pl.function(type=pl.FunctionType.InCore)
        def mm(
            self,
            a: pl.Tensor[[3, 4], pl.FP32],
            b: pl.Tensor[[4, 5], pl.FP32],
            c: pl.Out[pl.Tensor[[3, 5], pl.FP32]],
        ) -> pl.Tensor[[3, 5], pl.FP32]:
            x = pl.load(a, [0, 0], [3, 4], valid_shape=[3, 2])
            y = pl.load(b, [0, 0], [4, 5])
            c = pl.store(pl.matmul(x, y), [0, 0], c)
            return c

    return PaddedK


def test_matmul_uses_left_valid_k_when_right_is_wider():
    # tile.matmul sums over the left operand's valid K and only requires the
    # right operand's valid K to cover it, so B's rows 2-3 must not contribute.
    files = sve_codegen.generate(_lower(_padded_k_matmul()), sve_codegen.SVETargetConfig.sme())
    config = json.loads(files["kernels/sve/mm.json"])
    assert config["matmul"]["k"] == 2
    assert config["matmul"]["rhs"] == {"param": "b", "offset": [0, 0], "shape": [2, 5]}


def test_matmul_padded_k_executes_bit_exact(tmp_path):
    compiled = _compile_cpu(_padded_k_matmul(), tmp_path)
    generator = torch.Generator().manual_seed(11)
    a, b = torch.randn(3, 4, generator=generator), torch.randn(4, 5, generator=generator)
    c = torch.full((3, 5), float("nan"))
    compiled(a, b, c)
    expected = torch.from_numpy(_matmul_reference(a[:, :2].numpy(), b[:2].numpy()))
    assert torch.equal(_bits(c), _bits(expected))


def test_element_wise_kernels_reject_store_options_and_strided_views():
    # The shared parameter and store checks guard the element-wise emitter too.
    @pl.program
    class ReluStore:
        @pl.function(type=pl.FunctionType.InCore)
        def copy(
            self, a: pl.Tensor[[16], pl.FP32], c: pl.Out[pl.Tensor[[16], pl.FP32]]
        ) -> pl.Tensor[[16], pl.FP32]:
            x = pl.load(a, [0], [16])
            c = pl.tile.store(x, [0], c, pre_relu=True)
            return c

    @pl.program
    class StridedInput:
        @pl.function(type=pl.FunctionType.InCore)
        def copy(
            self,
            a: pl.Tensor[[16], pl.FP32, pl.TensorView(stride=[2], layout=pl.TensorLayout.ND)],
            c: pl.Out[pl.Tensor[[16], pl.FP32]],
        ) -> pl.Tensor[[16], pl.FP32]:
            x = pl.load(a, [0], [16])
            c = pl.store(x, [0], c)
            return c

    with pytest.raises(ValueError, match="tile.store option pre_relu=True"):
        sve_codegen.generate(_lower(ReluStore))
    with pytest.raises(ValueError, match="dense row-major tensors"):
        sve_codegen.generate(_lower(StridedInput))


def test_row_sum_rejects_store_options_and_accepts_unit_axis_strides():
    @pl.program
    class AtomicRowSum:
        @pl.function(type=pl.FunctionType.InCore)
        def row_sum(
            self, a: pl.Tensor[[1, 16], pl.FP32], c: pl.Out[pl.Tensor[[1, 1], pl.FP32]]
        ) -> pl.Tensor[[1, 1], pl.FP32]:
            x = pl.load(a, [0, 0], [1, 16])
            scratch = pl.create_tile([1, 16], pl.FP32)
            c = pl.tile.store(pl.row_sum(x, scratch), [0, 0], c, atomic=pl.AtomicType.Add)
            return c

    # Row 0 of a [1, 16] tensor is elements 0..15 whatever the row stride is.
    @pl.program
    class PaddedRowStride:
        @pl.function(type=pl.FunctionType.InCore)
        def row_sum(
            self,
            a: pl.Tensor[[1, 16], pl.FP32, pl.TensorView(stride=[32, 1], layout=pl.TensorLayout.ND)],
            c: pl.Out[pl.Tensor[[1, 1], pl.FP32]],
        ) -> pl.Tensor[[1, 1], pl.FP32]:
            x = pl.load(a, [0, 0], [1, 16])
            scratch = pl.create_tile([1, 16], pl.FP32)
            c = pl.store(pl.row_sum(x, scratch), [0, 0], c)
            return c

    # Accumulating into the output would need the old value, which the kernel never reads.
    with pytest.raises(ValueError, match="tile.store option atomic=1"):
        sve_codegen.generate(_lower(AtomicRowSum))
    assert "kernels/sve/row_sum.c" in sve_codegen.generate(_lower(PaddedRowStride))


class _ExplicitStoreKwargs(ir.IRMutator):
    """Set the given kwargs on every tile.store, counting the stores rewritten."""

    def __init__(self, kwargs: dict[str, object]):
        super().__init__()
        self.kwargs = kwargs
        self.rewritten = 0

    def visit_call(self, op: ir.Call) -> ir.Expr:
        if op.op.name != ir.get_op("tile.store").name:
            return super().visit_call(op)
        self.rewritten += 1
        return ir.Call(op.op, list(op.args), {**op.kwargs, **self.kwargs}, None, op.type, op.span)


@pytest.mark.parametrize(
    "make_program",
    [lambda: _vector_add(16), lambda: _row_sum(16), lambda: _matmul(4, 3, 5)],
    ids=["element_wise", "row_sum", "matmul"],
)
def test_store_accepts_explicit_neutral_options(make_program):
    # The DSL store builder drops neutral kwargs, so they are injected into the
    # IR the way another front end or a pass could spell them. A non-neutral
    # value on the same path must still fail, which shows the kwargs reach the
    # emitter.
    lowered = _lower(make_program())
    neutral = _ExplicitStoreKwargs(
        {"atomic": pl.AtomicType.None_, "st_phase": pl.STPhase.Unspecified, "pre_relu": False}
    )
    sve_codegen.generate(neutral.visit_program(lowered))
    assert neutral.rewritten == 1
    accumulate = _ExplicitStoreKwargs({"atomic": pl.AtomicType.Add}).visit_program(lowered)
    with pytest.raises(ValueError, match="tile.store option atomic=1"):
        sve_codegen.generate(accumulate)


def test_dense_layout_rejects_padded_matrix_rows():
    # A padded row stride on a multi-row matrix moves row 1 to element 4.
    @pl.program
    class PaddedMatrixRows:
        @pl.function(type=pl.FunctionType.InCore)
        def mm(
            self,
            a: pl.Tensor[[2, 2], pl.FP32, pl.TensorView(stride=[4, 1], layout=pl.TensorLayout.ND)],
            b: pl.Tensor[[2, 2], pl.FP32],
            c: pl.Out[pl.Tensor[[2, 2], pl.FP32]],
        ) -> pl.Tensor[[2, 2], pl.FP32]:
            x = pl.load(a, [0, 0], [2, 2])
            y = pl.load(b, [0, 0], [2, 2])
            c = pl.store(pl.matmul(x, y), [0, 0], c)
            return c

    with pytest.raises(ValueError, match="dense row-major tensors"):
        sve_codegen.generate(_lower(PaddedMatrixRows), sve_codegen.SVETargetConfig.sme())


def test_matmul_clamped_load_uses_inferred_valid_rows(tmp_path):
    # A [3, 2] window at row 1 of a 3-row input is clamped to rows 1-2, so the
    # product has two valid rows; the third output row must stay untouched.
    @pl.program
    class ClampedLoad:
        @pl.function(type=pl.FunctionType.InCore)
        def mm(
            self,
            a: pl.Tensor[[3, 2], pl.FP32],
            b: pl.Tensor[[2, 4], pl.FP32],
            c: pl.Out[pl.Tensor[[3, 4], pl.FP32]],
        ) -> pl.Tensor[[3, 4], pl.FP32]:
            x = pl.load(a, [1, 0], [3, 2], clamp=True)
            y = pl.load(b, [0, 0], [2, 4])
            c = pl.store(pl.matmul(x, y), [0, 0], c)
            return c

    compiled = _compile_cpu(ClampedLoad, tmp_path)
    generator = torch.Generator().manual_seed(5)
    a, b = torch.randn(3, 2, generator=generator), torch.randn(2, 4, generator=generator)
    c = torch.full((3, 4), -7.0)
    compiled(a, b, c)
    expected = torch.full((3, 4), -7.0)
    expected[:2] = torch.from_numpy(_matmul_reference(a[1:].numpy(), b.numpy()))
    assert torch.equal(_bits(c), _bits(expected))


def _matmul_with(body: str):
    """Build matmul variants that the CPU backend must reject."""
    if body == "transposed":

        @pl.program
        class Transposed:
            @pl.function(type=pl.FunctionType.InCore)
            def mm(
                self,
                a: pl.Tensor[[7, 13], pl.FP32],
                b: pl.Tensor[[7, 19], pl.FP32],
                c: pl.Out[pl.Tensor[[13, 19], pl.FP32]],
            ) -> pl.Tensor[[13, 19], pl.FP32]:
                c = pl.tensor.assemble(c, pl.matmul(a, b, a_trans=True), [0, 0])
                return c

        return Transposed
    if body == "inout":

        @pl.program
        class InOutOperand:
            @pl.function(type=pl.FunctionType.InCore)
            def mm(
                self,
                a: pl.InOut[pl.Tensor[[4, 3], pl.FP32]],
                b: pl.Tensor[[3, 5], pl.FP32],
                c: pl.Out[pl.Tensor[[4, 5], pl.FP32]],
            ) -> pl.Tensor[[4, 5], pl.FP32]:
                x = pl.load(a, [0, 0], [4, 3])
                y = pl.load(b, [0, 0], [3, 5])
                c = pl.store(pl.matmul(x, y), [0, 0], c)
                return c

        return InOutOperand
    if body == "unused_load":

        @pl.program
        class UnusedLoad:
            @pl.function(type=pl.FunctionType.InCore)
            def mm(
                self,
                a: pl.Tensor[[4, 3], pl.FP32],
                b: pl.Tensor[[3, 5], pl.FP32],
                c: pl.Out[pl.Tensor[[4, 5], pl.FP32]],
            ) -> pl.Tensor[[4, 5], pl.FP32]:
                x = pl.load(a, [0, 0], [4, 3])
                y = pl.load(b, [0, 0], [3, 5])
                _z = pl.load(b, [0, 0], [3, 5])
                c = pl.store(pl.matmul(x, y), [0, 0], c)
                return c

        return UnusedLoad
    if body == "prologue":

        @pl.program
        class Prologue:
            @pl.function(type=pl.FunctionType.InCore)
            def mm(
                self,
                a: pl.Tensor[[4, 3], pl.FP32],
                b: pl.Tensor[[3, 5], pl.FP32],
                c: pl.Out[pl.Tensor[[4, 5], pl.FP32]],
            ) -> pl.Tensor[[4, 5], pl.FP32]:
                x = pl.load(a, [0, 0], [4, 3])
                y = pl.load(b, [0, 0], [3, 5])
                c = pl.store(pl.matmul(pl.relu(x), y), [0, 0], c)
                return c

        return Prologue
    if body == "scalar":

        @pl.program
        class ScalarParam:
            @pl.function(type=pl.FunctionType.InCore)
            def mm(
                self,
                a: pl.Tensor[[4, 3], pl.FP32],
                alpha: pl.Scalar[pl.FP32],
                b: pl.Tensor[[3, 5], pl.FP32],
                c: pl.Out[pl.Tensor[[4, 5], pl.FP32]],
            ) -> pl.Tensor[[4, 5], pl.FP32]:
                c = pl.tensor.assemble(c, pl.matmul(a, b), [0, 0])
                return c

        return ScalarParam
    if body == "pre_relu":

        @pl.program
        class PreReluStore:
            @pl.function(type=pl.FunctionType.InCore)
            def mm(
                self,
                a: pl.Tensor[[2, 2], pl.FP32],
                b: pl.Tensor[[2, 2], pl.FP32],
                c: pl.Out[pl.Tensor[[2, 2], pl.FP32]],
            ) -> pl.Tensor[[2, 2], pl.FP32]:
                x = pl.load(a, [0, 0], [2, 2])
                y = pl.load(b, [0, 0], [2, 2])
                c = pl.tile.store(pl.matmul(x, y), [0, 0], c, pre_relu=True)
                return c

        return PreReluStore
    if body == "atomic":

        @pl.program
        class AtomicStore:
            @pl.function(type=pl.FunctionType.InCore)
            def mm(
                self,
                a: pl.Tensor[[2, 2], pl.FP32],
                b: pl.Tensor[[2, 2], pl.FP32],
                c: pl.Out[pl.Tensor[[2, 2], pl.FP32]],
            ) -> pl.Tensor[[2, 2], pl.FP32]:
                x = pl.load(a, [0, 0], [2, 2])
                y = pl.load(b, [0, 0], [2, 2])
                c = pl.tile.store(pl.matmul(x, y), [0, 0], c, atomic=pl.AtomicType.Add)
                return c

        return AtomicStore
    if body == "column_major":

        @pl.program
        class ColumnMajor:
            @pl.function(type=pl.FunctionType.InCore)
            def mm(
                self,
                a: pl.Tensor[[2, 2], pl.FP32, pl.TensorView(stride=[1, 2], layout=pl.TensorLayout.DN)],
                b: pl.Tensor[[2, 2], pl.FP32],
                c: pl.Out[pl.Tensor[[2, 2], pl.FP32]],
            ) -> pl.Tensor[[2, 2], pl.FP32]:
                x = pl.load(a, [0, 0], [2, 2])
                y = pl.load(b, [0, 0], [2, 2])
                c = pl.store(pl.matmul(x, y), [0, 0], c)
                return c

        return ColumnMajor
    if body == "valid_view":

        @pl.program
        class PartlyValidParam:
            @pl.function(type=pl.FunctionType.InCore)
            def mm(
                self,
                a: pl.Tensor[[4, 2], pl.FP32, pl.TensorView(valid_shape=[2, 2], layout=pl.TensorLayout.ND)],
                b: pl.Tensor[[2, 2], pl.FP32],
                c: pl.Out[pl.Tensor[[4, 2], pl.FP32]],
            ) -> pl.Tensor[[4, 2], pl.FP32]:
                x = pl.load(a, [0, 0], [4, 2])
                y = pl.load(b, [0, 0], [2, 2])
                c = pl.store(pl.matmul(x, y), [0, 0], c)
                return c

        return PartlyValidParam
    if body == "returns_input":

        @pl.program
        class ReturnsInput:
            @pl.function(type=pl.FunctionType.InCore)
            def mm(
                self,
                a: pl.Tensor[[2, 2], pl.FP32],
                b: pl.Tensor[[2, 2], pl.FP32],
                c: pl.Out[pl.Tensor[[2, 2], pl.FP32]],
            ) -> pl.Tensor[[2, 2], pl.FP32]:
                x = pl.load(a, [0, 0], [2, 2])
                y = pl.load(b, [0, 0], [2, 2])
                _stored = pl.store(pl.matmul(x, y), [0, 0], c)
                return a

        return ReturnsInput

    @pl.program
    class VectorParam:
        @pl.function(type=pl.FunctionType.InCore)
        def mm(
            self,
            a: pl.Tensor[[4, 3], pl.FP32],
            b: pl.Tensor[[3, 5], pl.FP32],
            bias: pl.Tensor[[5], pl.FP32],
            c: pl.Out[pl.Tensor[[4, 5], pl.FP32]],
        ) -> pl.Tensor[[4, 5], pl.FP32]:
            c = pl.tensor.assemble(c, pl.matmul(a, b), [0, 0])
            return c

    return VectorParam


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("transposed", "transposed matmul operands"),
        ("inout", "must be a read-only input"),
        ("unused_load", "every tile a matmul kernel loads"),
        ("prologue", "operator tile.relu is not supported here"),
        ("scalar", "tensor parameters only"),
        ("vector", "must be a static 2-D matrix"),
        # A store option that changes or combines the written value would be lost.
        ("pre_relu", "tile.store option pre_relu=True is not supported"),
        ("atomic", "tile.store option atomic=1 is not supported"),
        # The kernel indexes parameters as dense row-major arrays: a DN view
        # [[1, 3], [2, 4]] stored as 1, 2, 3, 4 would be read as [[1, 2], [3, 4]],
        # and a partly valid parameter would let rows 2-3 of 'a' into the product.
        ("column_major", "dense row-major tensors"),
        ("valid_view", "dense row-major tensors"),
        # The two-input call returns the IR's return alias; 'a' would come back
        # in place of the product.
        ("returns_input", "must return exactly the tensor its tile.store writes"),
    ],
)
def test_matmul_rejects_unsupported_forms(body, message):
    with pytest.raises(ValueError, match=message):
        sve_codegen.generate(_lower(_matmul_with(body)), sve_codegen.SVETargetConfig.sme())


@pytest.mark.parametrize(
    ("target", "message"),
    [
        (sve_codegen.SVETargetConfig(march="armv8.2-a+sme", streaming=True), "streaming mode internally"),
        (sve_codegen.SVETargetConfig(loop_block_size=128), "blocking/prefetch"),
        # Clang would fix the streaming vector length at 512 bits as well, while
        # the entry sizes the workspace for whatever SVL the CPU reports.
        (
            sve_codegen.SVETargetConfig(march="armv8.2-a+sve+sme", vector_bits=512),
            "vector-length-agnostic",
        ),
        # Link flags reach the same compiler invocation as the source.
        (
            sve_codegen.SVETargetConfig(
                march="armv8.2-a+sme", vector_bits=None, link_flags=("-msve-vector-bits=512",)
            ),
            "vector-length-agnostic",
        ),
    ],
)
def test_matmul_rejects_element_wise_target_options(target, message):
    with pytest.raises(ValueError, match=message):
        sve_codegen.generate(_lower(_matmul(4, 3, 5)), target)


def test_sme_target_preset_and_validation():
    target = sve_codegen.SVETargetConfig.sme("/opt/bisheng/bin/clang")
    assert target.compiler == "/opt/bisheng/bin/clang"
    assert target.uses_sme and target.vector_bits is None
    assert sve_codegen.SVETargetConfig(march="armv9-a+sme2").uses_sme
    assert not sve_codegen.SVETargetConfig().uses_sme
    # "=scalable" restates the vector-length-agnostic default.
    scalable = sve_codegen.SVETargetConfig.sme()
    scalable = replace(scalable, link_flags=(*scalable.link_flags, "-msve-vector-bits=scalable"))
    config = json.loads(sve_codegen.generate(_lower(_matmul(4, 3, 5)), scalable)["kernels/sve/mm.json"])
    assert config["engine"] == sve_codegen.MATMUL_ENGINE_SME


@pytest.mark.parametrize(
    "march,expected",
    [
        ("armv8.2-a+sme", True),
        ("armv8.2-a+sme-f64f64", True),
        ("armv8.2-a+sve", False),
        ("armv8.2-a+sme+nosme", False),
        ("armv8.2-a+nosme+sme", True),
        ("armv8.2-a+sme2+nosme", False),
        # +nosme2 drops SME2 only; the base SME that +sme2 implied stays.
        ("armv8.2-a+sme2+nosme2", True),
        # Streaming-SVE extensions imply SME2.
        ("armv9-a+ssve-fp8fma", True),
        ("armv9-a+ssve-fp8fma+nosme", False),
    ],
)
def test_sme_modifiers_apply_left_to_right(march, expected):
    assert sve_codegen.SVETargetConfig(march=march, vector_bits=None).uses_sme is expected


@pytest.mark.parametrize("link_flags", [["--rtlib=compiler-rt"], "-lm", (1,)])
def test_link_flags_require_a_tuple_of_strings(link_flags):
    with pytest.raises(ValueError, match="link_flags must be a tuple"):
        sve_codegen.SVETargetConfig(link_flags=link_flags)


def _check_matmul_result(compiled, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Call compiled(a, b, c) and require the bits of the fused K-ordered reference."""
    c = torch.full((a.shape[0], b.shape[1]), float("nan"))
    assert compiled(a, b, c) is None
    expected = torch.from_numpy(_matmul_reference(a.numpy(), b.numpy()))
    assert torch.equal(_bits(c), _bits(expected))
    return c


@pytest.mark.parametrize(("m", "k", "n"), [(1, 1, 1), (13, 7, 19), (17, 33, 31), (33, 65, 47)])
def test_matmul_portable_executes_bit_exact(tmp_path, m, k, n):
    compiled = _compile_cpu(_matmul(m, k, n), tmp_path)
    assert isinstance(compiled, cpu_program.CPUCompiledProgram)
    assert compiled._native_dispatch is None  # the native dispatcher has no matmul ABI
    generator = torch.Generator().manual_seed(m * 1000 + k * 10 + n)
    a = torch.randn(m, k, generator=generator)
    b = torch.randn(k, n, generator=generator)
    _check_matmul_result(compiled, a, b)
    # Small integers are exact in any order, so Torch must agree too.
    a_int = torch.randint(-4, 5, (m, k), generator=generator).float()
    b_int = torch.randint(-4, 5, (k, n), generator=generator).float()
    assert torch.equal(_check_matmul_result(compiled, a_int, b_int), a_int @ b_int)
    assert torch.equal(compiled(a_int, b_int), a_int @ b_int)  # allocating call


def test_matmul_portable_is_fused_in_k_order(tmp_path):
    compiled = _compile_cpu(_matmul(1, 2, 1), tmp_path)
    a = torch.tensor([[-(1 + 2.0**-11), 1 + 2.0**-12]])
    b = torch.tensor([[1.0], [1 + 2.0**-12]])
    product = compiled(a, b)
    assert isinstance(product, torch.Tensor) and product.item() == 2.0**-24


def test_matmul_portable_special_values(tmp_path):
    compiled = _compile_cpu(_matmul(1, 1, 1), tmp_path)
    # Subnormal products are kept, not flushed to zero.
    _check_matmul_result(compiled, torch.tensor([[2.0**-130]]), torch.ones(1, 1))
    c = torch.zeros(1, 1)
    compiled(torch.tensor([[float("inf")]]), torch.zeros(1, 1), c)
    assert torch.isnan(c).all()
    # A NaN operand gives a NaN; its payload may differ between engines.
    compiled(torch.tensor([[float("nan")]]), torch.ones(1, 1), c)
    assert torch.isnan(c).all()


def test_matmul_window_writes_only_its_output_rectangle(tmp_path):
    compiled = _compile_cpu(_windowed_matmul(), tmp_path)
    generator = torch.Generator().manual_seed(7)
    a, b = torch.randn(20, 12, generator=generator), torch.randn(9, 40, generator=generator)
    c = torch.full((30, 50), -7.0)
    compiled(a, b, c)
    expected = torch.full((30, 50), -7.0)
    window = _matmul_reference(a[3:16, 2:9].numpy(), b[1:8, 5:24].numpy())
    expected[4:17, 6:25] = torch.from_numpy(window)
    assert torch.equal(_bits(c), _bits(expected))


def test_matmul_runtime_checks_shapes_and_overlap(tmp_path):
    compiled = _compile_cpu(_matmul(4, 4, 4), tmp_path)
    a, b, c = torch.randn(4, 4), torch.randn(4, 4), torch.empty(4, 4)
    compiled(a, a, c)  # inputs may alias each other
    expected = torch.from_numpy(_matmul_reference(a.numpy(), a.numpy()))
    assert torch.equal(_bits(c), _bits(expected))
    with pytest.raises(ValueError, match="overlaps"):
        compiled(a, b, a)
    with pytest.raises(ValueError, match="overlaps"):
        compiled(a, b, b)
    with pytest.raises(ValueError, match="shape"):
        compiled(a.t().contiguous()[:, :3], b, c)
    with pytest.raises(ValueError, match="contiguous"):
        compiled(a.t(), b, c)
    # A contiguous negative view stores the negated values.
    single = _compile_cpu(_matmul(1, 1, 1), tmp_path / "single")
    with pytest.raises(ValueError, match="'a' is a negative view"):
        single(_negative_view(1 + 2j, (1, 1)), torch.ones(1, 1), torch.empty(1, 1))


def test_matmul_jit_uses_portable_engine(tmp_path):
    @pl.jit.incore
    def mm_jit(
        a: pl.Tensor[[5, 3], pl.FP32],
        b: pl.Tensor[[3, 4], pl.FP32],
        c: pl.Out[pl.Tensor[[5, 4], pl.FP32]],
    ) -> pl.Tensor[[5, 4], pl.FP32]:
        x = pl.load(a, [0, 0], [5, 3])
        y = pl.load(b, [0, 0], [3, 4])
        c = pl.store(pl.matmul(x, y), [0, 0], c)
        return c

    a = torch.arange(15, dtype=torch.float32).reshape(5, 3)
    b = torch.arange(12, dtype=torch.float32).reshape(3, 4) - 5
    c = torch.empty(5, 4)
    config = RunConfig(strategy=ir.OptimizationStrategy.CPUSVE, save_kernels_dir=str(tmp_path))
    mm_jit(a, b, c, config=config)
    assert torch.equal(c, a @ b)


def test_cpu_runtime_checks_sme_capabilities(monkeypatch):
    """SME targets check HWCAP2 and PR_SME_GET_VL on every call, never a fixed SVL."""
    state = {"hwcap2": (1 << 23) | (1 << 29), "svl": 64}
    queries: list[tuple[str, int]] = []

    def getauxval(option):
        queries.append(("auxv", option))
        return state["hwcap2"] if option == 26 else 0

    def prctl(option, *arguments):
        queries.append(("prctl", option))
        return state["svl"]

    monkeypatch.setattr(cpu_program.platform, "system", lambda: "Linux")
    monkeypatch.setattr(cpu_program.platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(cpu_program, "_sve_libc", lambda: SimpleNamespace(getauxval=getauxval, prctl=prctl))
    target = sve_codegen.SVETargetConfig.sme()
    _check_execution_target(target)
    assert queries == [("auxv", 26), ("prctl", 64)]  # no SVE query for a non-SVE march
    state["svl"] = 16
    _check_execution_target(target)  # any SVL is acceptable
    state["svl"] = -1
    with pytest.raises(RuntimeError, match="PR_SME_GET_VL"):
        _check_execution_target(target)
    state["svl"], state["hwcap2"] = 64, 1 << 23
    with pytest.raises(RuntimeError, match="SME_F32F32=False"):
        _check_execution_target(target)
    with pytest.raises(ValueError, match="source-only"):
        _check_execution_target(sve_codegen.SVETargetConfig(march="armv9-a+sme", vector_bits=None))


def _sme_test_compiler() -> str | None:
    """Return $PYPTO_TEST_SME_CC when this host can execute SME kernels.

    SME execution needs an SME CPU and a Clang 18+ with compiler-rt, which
    ordinary CI hosts lack; set PYPTO_TEST_SME_CC to that Clang on such a host.
    """
    compiler = os.environ.get("PYPTO_TEST_SME_CC")
    if not compiler or platform.system() != "Linux" or platform.machine() != "aarch64":
        return None
    libc = ctypes.CDLL(None)
    libc.getauxval.argtypes = [ctypes.c_ulong]
    libc.getauxval.restype = ctypes.c_ulong
    return compiler if libc.getauxval(26) & (1 << 23) else None


_PR_SVE_SET_VL = 50
_PR_SME_SET_VL = 63


def _run_with_svl(svl_bytes: int, function, set_option: int = _PR_SME_SET_VL) -> None:
    """Run function in a new thread whose streaming (or, with PR_SVE_SET_VL, SVE) vector length is svl_bytes.

    Both prctl options change only the calling thread, so the test thread's
    lengths are left alone. Raises pytest.skip when the CPU does not offer that
    length (the kernel then grants a shorter one).
    """
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
    libc.prctl.restype = ctypes.c_int
    errors: list[BaseException] = []
    skips: list[str] = []

    def body() -> None:
        try:
            granted = libc.prctl(set_option, svl_bytes, 0, 0, 0)
            if granted < 0 or granted & 0xFFFF != svl_bytes:
                skips.append(f"vector length {svl_bytes * 8} is not available (prctl returned {granted})")
                return
            function()
        except BaseException as error:  # re-raised in the test thread below
            errors.append(error)

    worker = threading.Thread(target=body)
    worker.start()
    worker.join()
    if errors:
        raise errors[0]
    if skips:
        pytest.skip(skips[0])


@pytest.mark.skipif(_sme_test_compiler() is None, reason="needs an SME host and PYPTO_TEST_SME_CC")
@pytest.mark.parametrize("svl_bits", [128, 256, 512])
def test_matmul_sme_executes_bit_exact_at_each_svl(tmp_path, svl_bits):
    """Tails at T - 1, T and T + 1 rows and columns for T = SVL / 32, plus multi-block shapes."""
    compiler = _sme_test_compiler()
    assert compiler is not None
    target = sve_codegen.SVETargetConfig.sme(compiler)
    shapes = [(1, 1, 1), (13, 7, 19), (15, 3, 17), (16, 16, 16), (17, 9, 31), (31, 5, 33), (33, 65, 47)]
    programs = [_compile_cpu(_matmul(*shape), tmp_path / f"mm{i}", target) for i, shape in enumerate(shapes)]
    window = _compile_cpu(_windowed_matmul(), tmp_path / "window", target)
    fused = _compile_cpu(_matmul(1, 2, 1), tmp_path / "fused", target)

    def check() -> None:
        for (m, k, n), compiled in zip(shapes, programs):
            assert isinstance(compiled, cpu_program.CPUCompiledProgram)
            assert compiled._config["engine"] == sve_codegen.MATMUL_ENGINE_SME
            generator = torch.Generator().manual_seed(m * 1000 + k * 10 + n)
            a, b = torch.randn(m, k, generator=generator), torch.randn(k, n, generator=generator)
            for _ in range(2):  # a second call starts from fresh ZA state
                _check_matmul_result(compiled, a, b)
        a, b = torch.randn(20, 12), torch.randn(9, 40)
        c = torch.full((30, 50), -7.0)
        window(a, b, c)
        expected = torch.full((30, 50), -7.0)
        window_ref = _matmul_reference(a[3:16, 2:9].numpy(), b[1:8, 5:24].numpy())
        expected[4:17, 6:25] = torch.from_numpy(window_ref)
        assert torch.equal(_bits(c), _bits(expected))
        # FMOPA fuses each step in K order, like the portable fmaf chain.
        lhs = torch.tensor([[-(1 + 2.0**-11), 1 + 2.0**-12]])
        product = fused(lhs, torch.tensor([[1.0], [1 + 2.0**-12]]))
        assert isinstance(product, torch.Tensor) and product.item() == 2.0**-24
        # Subnormal products are kept, not flushed to zero.
        _check_matmul_result(programs[0], torch.tensor([[2.0**-130]]), torch.ones(1, 1))
        # FMOPA writes the default NaN whatever the input NaN's payload and sign
        # (the portable fmaf loop may keep them; see the docs). Linux starts
        # threads with FPCR.AH=0, under which the default NaN is positive.
        payload_nan = torch.tensor([[-0x3FEDCC]], dtype=torch.int32).view(torch.float32)  # 0xffc01234
        c = torch.zeros(1, 1)
        programs[0](payload_nan, torch.ones(1, 1), c)
        assert _bits(c).item() == 0x7FC00000

    _run_with_svl(svl_bits // 8, check)


def _windowed_blocked_matmul():
    """C[4:137, 6:76] = A[3:136, 2:302] @ B[1:301, 5:75]: K spans two SME K blocks."""

    @pl.program
    class WindowedBlockedMatmul:
        @pl.function(type=pl.FunctionType.InCore)
        def window_mm(
            self,
            a: pl.Tensor[[150, 310], pl.FP32],
            b: pl.Tensor[[305, 90], pl.FP32],
            c: pl.Out[pl.Tensor[[140, 80], pl.FP32]],
        ) -> pl.Tensor[[140, 80], pl.FP32]:
            x = pl.load(a, [3, 2], [133, 300])
            y = pl.load(b, [1, 5], [300, 70])
            c = pl.store(pl.matmul(x, y), [4, 6], c)
            return c

    return WindowedBlockedMatmul


@pytest.mark.skipif(_sme_test_compiler() is None, reason="needs an SME host and PYPTO_TEST_SME_CC")
@pytest.mark.parametrize("svl_bits", [128, 256, 512])
def test_matmul_sme_blocked_shapes_execute_bit_exact(tmp_path, svl_bits):
    """Shapes past the SME K block (256 steps) and the row block (4 panels of 2T rows).

    A later K block loads the C rows the previous one stored back into ZA, so a
    wrong reload offset, a missed tail row or a reload of the first block's
    uninitialized C (the output starts as NaN) changes the bits. With T = SVL /
    32, a row block is 32, 64 or 128 rows: M = 130 and 129 leave a partial row
    block at every SVL, and the windowed case reloads through C's leading
    dimension and offset. At SVL 512 (T = 16) only M = 150, N = 57 reloads a
    partly filled second tile row (6 of 16 rows) and column (9 of 16 columns);
    at 128 bits M = 70 and the window do. Each program runs twice, so the
    second call takes the workspace the first one cached.
    """
    compiler = _sme_test_compiler()
    assert compiler is not None
    target = sve_codegen.SVETargetConfig.sme(compiler)
    # K = 257: one tail step in the second block; 513: three blocks; 1000: four.
    shapes = [(130, 257, 37), (70, 513, 65), (129, 300, 1), (1, 1000, 3), (150, 300, 57)]
    programs = [_compile_cpu(_matmul(*shape), tmp_path / f"mm{i}", target) for i, shape in enumerate(shapes)]
    window = _compile_cpu(_windowed_blocked_matmul(), tmp_path / "window", target)

    def check() -> None:
        for (m, k, n), compiled in zip(shapes, programs):
            assert isinstance(compiled, cpu_program.CPUCompiledProgram)
            assert compiled._config["engine"] == sve_codegen.MATMUL_ENGINE_SME
            generator = torch.Generator().manual_seed(m * 1000 + k * 10 + n)
            a, b = torch.randn(m, k, generator=generator), torch.randn(k, n, generator=generator)
            for _ in range(2):
                _check_matmul_result(compiled, a, b)
        generator = torch.Generator().manual_seed(7)
        a, b = torch.randn(150, 310, generator=generator), torch.randn(305, 90, generator=generator)
        expected = torch.full((140, 80), -7.0)
        expected[4:137, 6:76] = torch.from_numpy(
            _matmul_reference(a[3:136, 2:302].numpy(), b[1:301, 5:75].numpy())
        )
        for _ in range(2):
            c = torch.full((140, 80), -7.0)
            window(a, b, c)
            assert torch.equal(_bits(c), _bits(expected))

    _run_with_svl(svl_bits // 8, check)


@pytest.mark.skipif(_sme_test_compiler() is None, reason="needs an SME host and PYPTO_TEST_SME_CC")
def test_matmul_sme_workspace_follows_svl_changes(tmp_path):
    """One library called at 128, 512, 128 and 256 bits keeps its results exact.

    The kernel keeps its packing workspace between calls. Its size depends on
    SVL (M = 33 pads to 40 rows at 128 bits and to 64 at 512, N = 47 to 48 and
    64), so a call at a longer SVL than the cached block was sized for must not
    reuse that block. K = 2000 makes the 128-bit block 704,000 bytes, past
    glibc's 128 KiB mmap threshold, so it gets a mapping of its own: a 512-bit
    call reusing it would write about 0.3 MB past that mapping and most
    likely fault, where a block on the heap could be overrun silently. An SVL
    the CPU does not offer skips the test.
    """
    compiler = _sme_test_compiler()
    assert compiler is not None
    compiled = _compile_cpu(_matmul(33, 2000, 47), tmp_path, sve_codegen.SVETargetConfig.sme(compiler))
    generator = torch.Generator().manual_seed(33)
    a, b = torch.randn(33, 2000, generator=generator), torch.randn(2000, 47, generator=generator)
    for svl_bits in (128, 512, 128, 256):
        _run_with_svl(svl_bits // 8, lambda: _check_matmul_result(compiled, a, b))


def _sve_test_compiler() -> str | None:
    """Return the C compiler for SVE execution tests when this Linux host has SVE."""
    compiler = _sve_intrinsics_compiler()
    if compiler is None or platform.system() != "Linux":
        return None
    libc = ctypes.CDLL(None)
    libc.getauxval.argtypes = [ctypes.c_ulong]
    libc.getauxval.restype = ctypes.c_ulong
    if not libc.getauxval(16) & (1 << 22):  # AT_HWCAP, HWCAP_SVE
        return None
    return compiler


@pytest.mark.skipif(_sve_test_compiler() is None, reason="needs an SVE host")
@pytest.mark.parametrize("vl_bits", [128, 256, 512])
def test_matmul_sve_executes_bit_exact_at_each_vector_length(tmp_path, vl_bits):
    """One vector-length-agnostic build per shape, run at each SVE length the CPU offers.

    With T = VL / 32 lanes and 2T-column panels, the shapes put N at and around
    T and 2T for 128 to 512 bits; M at every remainder 0-7 of the 8-row panel
    (8, 9, 10, 11, 12, 13, 14, 7), whose padding rows are computed but never
    stored; K below and past a multiple of 4; and K past the 256-step block,
    where later blocks reload the partial sums: 257 (the second block is one
    tail step), 262 (one 4-step round and two tail steps) and 300 (4-step
    rounds only). 150 x 300 x 57 also spans two row blocks of 128 rows. 9 x 37 x
    5 made BiSheng Clang 19.1.7 crash at -O3 with an earlier way of packing B.

    Torch runs only in this thread, at the process's default vector length:
    some Torch builds carry SVE kernels for one fixed length, chosen once per
    process, which would compute garbage in the worker thread at another
    length. The worker only calls the kernels on tensors prepared here.
    """
    compiler = _sve_test_compiler()
    assert compiler is not None
    target = replace(_SVE_MATMUL_TARGET, compiler=compiler)
    shapes = [
        (1, 1, 1),
        (13, 7, 19),
        (8, 4, 16),
        (9, 5, 33),
        (10, 6, 17),
        (11, 9, 31),
        (12, 3, 65),
        (14, 262, 9),
        (7, 3, 65),
        (33, 65, 47),
        (16, 257, 8),
        (5, 300, 9),
        (150, 300, 57),
        (9, 37, 5),
    ]
    # (callable, a, b, preallocated output, expected bits; None means any NaN)
    calls: list[
        tuple[cpu_program.CPUCompiledProgram, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]
    ] = []
    for i, (m, k, n) in enumerate(shapes):
        compiled = _compile_cpu(_matmul(m, k, n), tmp_path / f"mm{i}", target)
        assert isinstance(compiled, cpu_program.CPUCompiledProgram)
        assert compiled._config["engine"] == sve_codegen.MATMUL_ENGINE_SVE
        generator = torch.Generator().manual_seed(m * 1000 + k * 10 + n)
        a, b = torch.randn(m, k, generator=generator), torch.randn(k, n, generator=generator)
        expected = torch.from_numpy(_matmul_reference(a.numpy(), b.numpy()))
        calls.append((compiled, a, b, torch.full((m, n), float("nan")), expected))
    window = _compile_cpu(_windowed_matmul(), tmp_path / "window", target)
    assert isinstance(window, cpu_program.CPUCompiledProgram)
    a, b = torch.randn(20, 12), torch.randn(9, 40)
    expected = torch.full((30, 50), -7.0)
    expected[4:17, 6:25] = torch.from_numpy(_matmul_reference(a[3:16, 2:9].numpy(), b[1:8, 5:24].numpy()))
    calls.append((window, a, b, torch.full((30, 50), -7.0), expected))
    # K = 1 and 2 take the tail loop, K = 4 (zero-padded) one 4-step round;
    # both multiply with FMLA by element, which must fuse each step in K
    # order, like fmaf: from -(1 + 2^-11), adding (1 + 2^-12)^2 =
    # 1 + 2^-11 + 2^-24 keeps 2^-24.
    # Subnormal products are kept, not flushed to zero; inf * 0 is NaN.
    singles = {k: _compile_cpu(_matmul(1, k, 1), tmp_path / f"k{k}", target) for k in (1, 2, 4)}
    lhs, rhs = [-(1 + 2.0**-11), 1 + 2.0**-12], [1.0, 1 + 2.0**-12]
    for k, row, column, value in [
        (2, lhs, rhs, 2.0**-24),
        (4, [*lhs, 0.0, 0.0], [*rhs, 0.0, 0.0], 2.0**-24),
        (1, [2.0**-130], [1.0], 2.0**-130),
        (4, [2.0**-130, 0.0, 0.0, 0.0], [1.0] * 4, 2.0**-130),
        (1, [float("inf")], [0.0], None),
        (4, [float("inf"), 0.0, 0.0, 0.0], [0.0] * 4, None),
    ]:
        compiled = singles[k]
        assert isinstance(compiled, cpu_program.CPUCompiledProgram)
        product = None if value is None else torch.tensor([[value]])
        out = torch.full((1, 1), float("nan") if value is not None else 0.0)
        calls.append((compiled, torch.tensor([row]), torch.tensor([column]).t().contiguous(), out, product))

    def run_kernels() -> None:
        for compiled, a, b, c, _ in calls:
            assert compiled(a, b, c) is None  # a full call allocates no tensor

    _run_with_svl(vl_bits // 8, run_kernels, set_option=_PR_SVE_SET_VL)
    for compiled, a, b, c, expected in calls:
        if expected is None:
            assert torch.isnan(c).all(), compiled._config["matmul"]
        else:
            assert torch.equal(_bits(c), _bits(expected)), compiled._config["matmul"]


@pytest.mark.skipif(_sme_test_compiler() is None, reason="needs an SME host and PYPTO_TEST_SME_CC")
def test_sme_target_element_wise_kernel_uses_checked_dispatch(tmp_path):
    # The optional native dispatcher checks SVE only, so it would demand SVE of
    # an SME target and skip the SME checks; such kernels stay on Python dispatch.
    compiler = _sme_test_compiler()
    assert compiler is not None
    compiled = _compile_cpu(_vector_add(32), tmp_path, sve_codegen.SVETargetConfig.sme(compiler))
    assert isinstance(compiled, cpu_program.CPUCompiledProgram)
    assert compiled._native_dispatch is None
    a, b, c = torch.randn(32), torch.randn(32), torch.empty(32)
    compiled(a, b, c)
    assert torch.equal(c, a + b)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
