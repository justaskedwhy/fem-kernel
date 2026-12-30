cmake_minimum_required(VERSION 3.24)
project(diffusion LANGUAGES CXX)

find_package(FemSDK 1.0 REQUIRED)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

fem_add_module(diffusion SOURCES src/diffusion.cpp TIER T2)

enable_testing()
fem_add_module_test(test_diffusion SOURCES test/test_diffusion.cpp MODULE diffusion)
fem_add_conformance_tests()
