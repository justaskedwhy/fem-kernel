cmake_minimum_required(VERSION 3.24)
project(@package@ LANGUAGES CXX)

find_package(FemSDK 1.0 REQUIRED)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# TIER T1 makes a program instead, build/@package@, which runs in its own process;
# then the manifest needs: tier = "T1", command = ["build/@package@"].
fem_add_module(@package@ SOURCES src/@package@.cpp TIER T2)

enable_testing()
fem_add_module_test(test_@package@ SOURCES test/test_@package@.cpp MODULE @package@)

# Tests with the real kernel, when `fem` is on the PATH.
fem_add_conformance_tests()
