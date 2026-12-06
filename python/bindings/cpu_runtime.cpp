/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */

// Optional, version-matched Torch interoperability. No TensorImpl layout is
// re-created here: tensors are unpacked with Torch's own matching headers.
#include <nanobind/nanobind.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <torch/csrc/autograd/python_variable.h>

#include <array>
#include <cstdint>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#if defined(__linux__) && defined(__aarch64__)
#include <sys/auxv.h>
#include <sys/prctl.h>
#endif

namespace nb = nanobind;

namespace {

constexpr std::size_t kMaxParameters = 8;
template <std::size_t>
using FloatPointer = float*;

[[noreturn]] void RaiseRuntimeError(const std::string& message) {
  PyErr_SetString(PyExc_RuntimeError, message.c_str());
  throw nb::python_error();
}

class NativeCPUProgram {
 public:
  NativeCPUProgram(std::uintptr_t address, nb::object library_owner, std::vector<std::string> names,
                   std::vector<std::int64_t> lengths,
                   std::vector<std::pair<std::size_t, std::size_t>> overlap_pairs, std::int64_t n,
                   int vector_bits, bool requires_sve, std::vector<std::vector<std::int64_t>> shapes)
      : address_(address),
        library_owner_(std::move(library_owner)),
        names_(std::move(names)),
        lengths_(std::move(lengths)),
        shapes_(std::move(shapes)),
        overlap_pairs_(std::move(overlap_pairs)),
        n_(n),
        vector_bits_(vector_bits),
        requires_sve_(requires_sve) {
    if (!address_ || names_.empty() || names_.size() > kMaxParameters || names_.size() != lengths_.size() ||
        n_ < 0) {
      throw nb::value_error("Invalid native CPU kernel address or parameter description");
    }
    for (auto length : lengths_) {
      if (length < 0 ||
          static_cast<std::uint64_t>(length) > std::numeric_limits<std::uintptr_t>::max() / sizeof(float)) {
        throw nb::value_error("CPU parameter length exceeds the addressable float32 range");
      }
      bytes_.push_back(static_cast<std::uintptr_t>(length) * sizeof(float));
    }
    if (!shapes_.empty()) {
      if (shapes_.size() != names_.size()) {
        throw nb::value_error("CPU shape descriptions must match the parameter count");
      }
      for (std::size_t i = 0; i < shapes_.size(); ++i) {
        const auto& shape = shapes_[i];
        // Keep this extension narrow: contiguous vectors and one-row matrices
        // have the same linear address range, but different valid rank/shape.
        bool valid = (shape.size() == 1 && shape[0] == lengths_[i]) ||
                     (shape.size() == 2 && shape[0] == 1 && shape[1] == lengths_[i]);
        if (!valid) {
          throw nb::value_error("CPU parameters require a vector or a [1, N] matrix shape");
        }
      }
    }
    for (const auto& pair : overlap_pairs_) {
      if (pair.first >= names_.size() || pair.second >= names_.size()) {
        throw nb::value_error("CPU overlap check refers to an invalid parameter index");
      }
    }
  }

  nb::object Call(nb::args args) const {
    if (args.size() != names_.size()) {
      throw nb::type_error("Native CPU dispatch requires all input and output tensors");
    }
    // Tensor subclasses can override Python metadata and dispatch semantics.
    // Returning a sentinel routes them through the existing Python checks.
    for (nb::handle argument : args) {
      if (!THPVariable_CheckExact(argument.ptr())) {
        return nb::borrow<nb::object>(Py_NotImplemented);
      }
    }
    CheckTarget();
    std::array<float*, kMaxParameters> pointers{};
    for (std::size_t i = 0; i < names_.size(); ++i) {
      const auto& tensor = THPVariable_Unpack(args[i].ptr());
      if (!tensor.device().is_cpu() || tensor.scalar_type() != at::kFloat) {
        throw nb::value_error(("Parameter '" + names_[i] + "' requires CPU float32, got " +
                               tensor.device().str() + " " + c10::toString(tensor.scalar_type()))
                                  .c_str());
      }
      bool shape_matches;
      if (shapes_.empty()) {
        // Preserve the existing vector constructor and its inexpensive checks.
        shape_matches = tensor.dim() == 1 && tensor.size(0) == lengths_[i];
      } else {
        const auto& shape = shapes_[i];
        shape_matches = tensor.dim() == static_cast<std::int64_t>(shape.size());
        if (shape_matches) {
          for (std::size_t dim = 0; dim < shape.size(); ++dim) {
            shape_matches = shape_matches && tensor.size(static_cast<std::int64_t>(dim)) == shape[dim];
          }
        }
      }
      if (!shape_matches || !tensor.is_contiguous()) {
        std::ostringstream actual_shape;
        actual_shape << tensor.sizes();
        std::ostringstream expected_shape;
        expected_shape << '[';
        if (shapes_.empty()) {
          expected_shape << lengths_[i];
        } else {
          for (std::size_t dim = 0; dim < shapes_[i].size(); ++dim) {
            if (dim) expected_shape << ", ";
            expected_shape << shapes_[i][dim];
          }
        }
        expected_shape << ']';
        throw nb::value_error(("Parameter '" + names_[i] + "' requires contiguous shape " +
                               expected_shape.str() + "; got " + actual_shape.str())
                                  .c_str());
      }
      if (tensor.requires_grad()) {
        throw nb::value_error(("Parameter '" + names_[i] + "' requires requires_grad=False").c_str());
      }
      // A negative view (for example complex.conj().imag) is contiguous but
      // stores the negated values, so its raw memory has the wrong sign.
      if (tensor.is_neg()) {
        throw nb::value_error(
            ("Parameter '" + names_[i] + "' is a negative view; pass tensor.resolve_neg() instead").c_str());
      }
      // Read current pointers on every call: resize_/set_ can change the storage
      // of an existing Tensor object between executions.
      pointers[i] = static_cast<float*>(tensor.data_ptr());
    }
    for (const auto& pair : overlap_pairs_) {
      auto i = pair.first;
      auto j = pair.second;
      auto a = reinterpret_cast<std::uintptr_t>(pointers[i]);
      auto b = reinterpret_cast<std::uintptr_t>(pointers[j]);
      if (a < b + bytes_[j] && b < a + bytes_[i]) {
        throw nb::value_error(
            ("Parameter '" + names_[i] + "' overlaps parameter '" + names_[j] + "' with writable storage")
                .c_str());
      }
    }
    // Match ctypes/Torch's GIL handoff. Arguments and the library handle stay
    // alive; callers must not resize/rebind tensors concurrently with a kernel.
    {
      nb::gil_scoped_release release;
      switch (names_.size()) {
        case 1:
          Invoke(pointers, std::make_index_sequence<1>{});
          break;
        case 2:
          Invoke(pointers, std::make_index_sequence<2>{});
          break;
        case 3:
          Invoke(pointers, std::make_index_sequence<3>{});
          break;
        case 4:
          Invoke(pointers, std::make_index_sequence<4>{});
          break;
        case 5:
          Invoke(pointers, std::make_index_sequence<5>{});
          break;
        case 6:
          Invoke(pointers, std::make_index_sequence<6>{});
          break;
        case 7:
          Invoke(pointers, std::make_index_sequence<7>{});
          break;
        case 8:
          Invoke(pointers, std::make_index_sequence<8>{});
          break;
      }
    }
    return nb::none();
  }

 private:
  void CheckTarget() const {
    if (!requires_sve_) return;
#if defined(__linux__) && defined(__aarch64__)
    constexpr std::uint64_t kHwcapSve = std::uint64_t{1} << 22;
    constexpr int kGetSveVectorLength = 51;
    if (!(getauxval(AT_HWCAP) & kHwcapSve)) {
      RaiseRuntimeError("CPU runtime requires SVE, but Linux HWCAP reports no SVE support");
    }
    if (vector_bits_) {
      int vl = prctl(kGetSveVectorLength, 0UL, 0UL, 0UL, 0UL);
      if (vl < 0 || (vl & 0xffff) * 8 != vector_bits_) {
        RaiseRuntimeError("SVE thread VL does not match compiled vector_bits=" +
                          std::to_string(vector_bits_));
      }
    }
#else
    RaiseRuntimeError("Cannot execute SVE on this platform");
#endif
  }

  template <std::size_t... Index>
  void Invoke(const std::array<float*, kMaxParameters>& pointers, std::index_sequence<Index...>) const {
    using Kernel = void (*)(FloatPointer<Index>..., std::int64_t);
    reinterpret_cast<Kernel>(address_)(pointers[Index]..., n_);
  }

  std::uintptr_t address_;
  nb::object library_owner_;  // Keep the CDLL alive for the full callable lifetime.
  std::vector<std::string> names_;
  std::vector<std::int64_t> lengths_;
  std::vector<std::vector<std::int64_t>> shapes_;
  std::vector<std::uintptr_t> bytes_;
  std::vector<std::pair<std::size_t, std::size_t>> overlap_pairs_;
  std::int64_t n_;
  int vector_bits_;
  bool requires_sve_;
};

}  // namespace

NB_MODULE(_cpu_runtime, module) {
  module.attr("torch_version") = PYPTO_CPU_TORCH_VERSION;
  module.attr("supports_row_matrices") = true;
  // Python falls back to checked dispatch for modules built before this check.
  module.attr("rejects_negative_views") = true;
  nb::class_<NativeCPUProgram>(module, "NativeCPUProgram")
      .def(nb::init<std::uintptr_t, nb::object, std::vector<std::string>, std::vector<std::int64_t>,
                    std::vector<std::pair<std::size_t, std::size_t>>, std::int64_t, int, bool,
                    std::vector<std::vector<std::int64_t>>>(),
           nb::arg(), nb::arg(), nb::arg(), nb::arg(), nb::arg(), nb::arg(), nb::arg(), nb::arg(),
           nb::arg() = std::vector<std::vector<std::int64_t>>{})
      .def("__call__", &NativeCPUProgram::Call);
}
