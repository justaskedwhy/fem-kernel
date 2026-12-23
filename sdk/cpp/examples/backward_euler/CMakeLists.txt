cmake_minimum_required(VERSION 3.24)
project(backward_euler LANGUAGES CXX)

find_package(FemSDK 1.0 REQUIRED)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

fem_add_module(backward_euler SOURCES src/backward_euler.cpp TIER T2)

enable_testing()
fem_add_module_test(test_backward_euler SOURCES test/test_backward_euler.cpp MODULE backward_euler)
