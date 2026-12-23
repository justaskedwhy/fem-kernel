cmake_minimum_required(VERSION 3.24)
project(eigen_direct LANGUAGES CXX)

find_package(FemSDK 1.0 REQUIRED)
find_package(Eigen3 REQUIRED NO_MODULE)  # 3.4 or 5; no version covers both

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

fem_add_module(eigen_direct SOURCES src/eigen_direct.cpp TIER T2 LIBRARIES Eigen3::Eigen)
fem_add_module(eigen_direct_t1 SOURCES src/eigen_direct.cpp TIER T1 LIBRARIES Eigen3::Eigen)

enable_testing()
fem_add_module_test(test_eigen_direct SOURCES test/test_eigen_direct.cpp MODULE eigen_direct)
fem_add_module_test(test_eigen_direct_t1 SOURCES test/test_eigen_direct.cpp MODULE eigen_direct_t1)
