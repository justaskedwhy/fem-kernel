# Modules of a dev or a release build, made as those of a user: with the installed SDK.
# ../count_allocs.cmake builds this in both, as the test `count_allocs`.
cmake_minimum_required(VERSION 3.24)
project(count_allocs LANGUAGES CXX)

find_package(FemSDK 1.0 REQUIRED)
enable_testing()

# <name>: takes memory TIMES times per batch.
function(add name times)
  fem_add_module(${name} SOURCES mass.cpp)
  target_compile_definitions(${name} PRIVATE "TIMES=${times}" ${ARGN})
endfunction()
add(quiet 0)
add(three 3)
add(five 5)
add(forms 0 EVERY_FORM)
# Links next to the operator new of the SDK, and with FEM_SDK_COUNT_ALLOCS=OFF.
add(own 2 OWN_NEW)

fem_add_module_test(test_counts SOURCES test_counts.cpp)
foreach(m quiet three five forms own)
  add_dependencies(test_counts ${m})
  string(TOUPPER ${m} M)
  target_compile_definitions(test_counts PRIVATE "${M}=\"$<TARGET_FILE:${m}>\"")
endforeach()
target_compile_definitions(test_counts PRIVATE "MANIFEST=\"${CMAKE_CURRENT_SOURCE_DIR}/fem-module.toml\""
  "COUNTS=$<AND:$<BOOL:${FEM_SDK_COUNT_ALLOCS}>,$<CONFIG:Debug,RelWithDebInfo>>")
