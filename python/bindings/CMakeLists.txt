# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# nanobind Python bindings

# Collect all binding source files
set(PYPTO_BINDING_SOURCES
    bindings.cpp
    modules/error.cpp
    modules/core.cpp
    modules/logging.cpp
    modules/testing.cpp
    modules/ir.cpp
    modules/ir_builder.cpp
    modules/passes.cpp
    modules/codegen.cpp
    modules/backend.cpp
    modules/sync.cpp
    modules/arith.cpp
    modules/functor.cpp
)

# Make paths absolute
list(TRANSFORM PYPTO_SOURCES PREPEND "${CMAKE_SOURCE_DIR}/")

# Make paths absolute
list(TRANSFORM PYPTO_BINDING_SOURCES PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/")

# Export to parent scope
set(PYPTO_BINDING_SOURCES ${PYPTO_BINDING_SOURCES} PARENT_SCOPE)

# Set binding include directory
set(PYPTO_BINDING_INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR} PARENT_SCOPE)

# Create the nanobind module
nanobind_add_module(${LIBRARY_NAME}
    ${PYPTO_BINDING_SOURCES}
    ${PYPTO_SOURCES}
)

# Set visibility to hidden by default (best practice for Python modules)
set_target_properties(${LIBRARY_NAME} PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)

# Define PYPTO_DEBUG only for Debug builds so nanobind leak warnings are
# suppressed in RelWithDebInfo (the default) and Release. Uses a generator
# expression for multi-config generator compatibility.
target_compile_definitions(${LIBRARY_NAME} PRIVATE $<$<CONFIG:Debug>:PYPTO_DEBUG>)

# Link with libbacktrace and msgpack.
# runtime/src/common is added so distributed codegen can consume the runtime
# ABI header `platform_comm/comm_context.h` for compile-time layout asserts
# (see include/pypto/codegen/distributed/comm_layout.h).
target_include_directories(${LIBRARY_NAME} PRIVATE
    ${LIBBACKTRACE_INSTALL_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/runtime/src/common
)
target_link_libraries(${LIBRARY_NAME} PRIVATE
    libbacktrace
    msgpackc-cxx
)

# Handle installation based on build mode
if(SKBUILD_MODE)
    # scikit-build-core: install to the wheel
    install(TARGETS ${LIBRARY_NAME} DESTINATION .)
    # Install dSYM debug symbols on macOS
    if(APPLE)
        install(DIRECTORY $<TARGET_FILE:${LIBRARY_NAME}>.dSYM
            DESTINATION .
            OPTIONAL
        )
    endif()
else()
    # Native CMake: output to local python directory for development
    set_target_properties(${LIBRARY_NAME} PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/python/pypto
    )
endif()

# Generate dSYM on macOS for libbacktrace debug symbols
pypto_add_apple_dsymutil(${LIBRARY_NAME})

# The CPU fast path is separate from the compiler module: its Torch C++ ABI is
# optional and must match the Torch wheel in the build environment.
option(PYPTO_BUILD_CPU_RUNTIME "Build the version-matched Torch CPU dispatch extension" OFF)
if(PYPTO_BUILD_CPU_RUNTIME)
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -c "import torch; print(torch.utils.cmake_prefix_path)"
        OUTPUT_VARIABLE _torch_cmake_prefix OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE _torch_prefix_result
    )
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -c "import torch; print(torch.__version__)"
        OUTPUT_VARIABLE _torch_python_version OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE _torch_version_result
    )
    if(NOT _torch_prefix_result EQUAL 0 OR NOT _torch_version_result EQUAL 0)
        message(FATAL_ERROR "The CPU dispatch extension requires Torch in the build Python environment")
    endif()
    list(APPEND CMAKE_PREFIX_PATH "${_torch_cmake_prefix}")
    # A reused build directory must not select a different environment's cached
    # Torch/Caffe2 configs while stamping this environment's Torch version.
    set(Torch_DIR "${_torch_cmake_prefix}/Torch" CACHE PATH "Matching Torch config" FORCE)
    set(Caffe2_DIR "${_torch_cmake_prefix}/Caffe2" CACHE PATH "Matching Torch dependency config" FORCE)
    find_package(Torch CONFIG REQUIRED)
    unset(_torch_python_library CACHE)
    find_library(_torch_python_library torch_python PATHS "${TORCH_INSTALL_PREFIX}/lib" NO_DEFAULT_PATH)
    if(NOT _torch_python_library)
        message(FATAL_ERROR "The CPU dispatch extension requires the matching Torch Python library")
    endif()
    nanobind_add_module(_cpu_runtime NOMINSIZE cpu_runtime.cpp)
    # Recent Torch headers use C++20; do not raise the compiler core's standard.
    set_target_properties(_cpu_runtime PROPERTIES CXX_STANDARD 20)
    target_include_directories(_cpu_runtime SYSTEM PRIVATE ${TORCH_INCLUDE_DIRS})
    target_link_libraries(_cpu_runtime PRIVATE ${TORCH_LIBRARIES} "${_torch_python_library}")
    separate_arguments(_torch_cxx_flags NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
    target_compile_options(_cpu_runtime PRIVATE ${_torch_cxx_flags})
    target_compile_definitions(_cpu_runtime PRIVATE PYPTO_CPU_TORCH_VERSION="${_torch_python_version}")
    set_target_properties(_cpu_runtime PROPERTIES
        BUILD_RPATH "${TORCH_INSTALL_PREFIX}/lib"
        INSTALL_RPATH "$ORIGIN/../../torch/lib"
    )
    if(SKBUILD_MODE)
        install(TARGETS _cpu_runtime DESTINATION ir)
    else()
        set_target_properties(_cpu_runtime PROPERTIES
            LIBRARY_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/python/pypto/ir)
    endif()
endif()
