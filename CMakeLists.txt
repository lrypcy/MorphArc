cmake_minimum_required(VERSION 3.20)
project(MorphArc LANGUAGES CXX)
option(MORPH_BUILD_PYTHON "Build the Python API and integration tests" ON)

add_library(morph_compiler STATIC
  src/native/compiler/graph.cpp
  src/native/compiler/assembly.cpp
  src/native/compiler/mlir.cpp
  src/native/compiler/bytecode.cpp
  src/native/compiler/optimization.cpp
  src/native/compiler/cost.cpp
  src/native/compiler/decoder.cpp
  src/native/compiler/partition.cpp
  src/native/compiler/reshard.cpp
)
target_include_directories(morph_compiler PUBLIC src/native/compiler)
target_compile_features(morph_compiler PUBLIC cxx_std_20)
set_target_properties(morph_compiler PROPERTIES POSITION_INDEPENDENT_CODE ON)

find_package(Threads REQUIRED)
add_library(morph_runtime STATIC
  src/native/runtime/scheduler.cpp
  src/native/runtime/rank.cpp
  src/native/runtime/profile.cpp
  src/native/runtime/tuner.cpp
)
target_include_directories(morph_runtime PUBLIC src/native/runtime)
target_link_libraries(morph_runtime PUBLIC morph_compiler Threads::Threads)
set_target_properties(morph_runtime PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(morph STATIC src/native/kernels.cpp src/native/decoder.cpp)
target_compile_features(morph PRIVATE cxx_std_20)
set_target_properties(morph PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(APPLE)
  enable_language(OBJCXX)
  target_sources(morph PRIVATE src/native/metal.mm)
  set_source_files_properties(src/native/metal.mm PROPERTIES COMPILE_FLAGS "-fobjc-arc -std=c++20")
endif()
enable_testing()
add_executable(compiler_tests src/tests/test_native.cpp)
target_link_libraries(compiler_tests PRIVATE morph_compiler)
add_executable(runtime_tests src/tests/test_runtime.cpp)
target_link_libraries(runtime_tests PRIVATE morph_runtime)
add_test(NAME native_runtime COMMAND runtime_tests)
add_test(NAME native_compiler COMMAND compiler_tests)

if(MORPH_BUILD_PYTHON)
  find_package(Python3 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
  Python3_add_library(_morpharc_core MODULE
    src/native/bindings/python.cpp
    src/native/bindings/runtime.cpp
    src/native/bindings/partition.cpp
    src/native/bindings/cost.cpp
    src/native/bindings/optimization.cpp
  )
  target_compile_definitions(_morpharc_core PRIVATE Py_LIMITED_API=0x030a0000)
  target_link_libraries(_morpharc_core PRIVATE morph_runtime)
  add_test(NAME integration COMMAND ${Python3_EXECUTABLE} -m unittest discover -s src/tests -v)
  set_tests_properties(integration PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    ENVIRONMENT "MORPH_BUILD=${CMAKE_CURRENT_BINARY_DIR};PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/src/python"
  )
endif()
