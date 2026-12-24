# The C++ SDK for FEM modules: libfem_sdk.a, its headers and the CMake package
# FemSDK. In this repository:
#
#   cmake -S sdk/cpp -B build/cpp -DCMAKE_INSTALL_PREFIX=<prefix>
#   cmake --build build/cpp && ctest --test-dir build/cpp && cmake --install build/cpp
cmake_minimum_required(VERSION 3.24)
project(FemSDK VERSION 1.0.0 LANGUAGES CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(FEM_SDK_TESTS "Build the SDK's own tests" ${PROJECT_IS_TOP_LEVEL})
option(FEM_SDK_WERROR "Treat warnings as errors" OFF)
set(FEM_UNITS_LIBRARY "" CACHE FILEPATH "A libfem_units_capi.a that is already built")
set(FEM_REFERENCE_LIBRARY "" CACHE FILEPATH "A libfem_reference_capi that is already built, for tests")

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(repo "${CMAKE_CURRENT_SOURCE_DIR}/../..")

# Two small libraries written in Rust: the kernel's unit rules (D-109), which become
# part of every module, and its reference evaluator (D-030), which only tests load.
if(NOT FEM_UNITS_LIBRARY)
  find_program(CARGO cargo REQUIRED)
  set(rust_dir "${CMAKE_CURRENT_BINARY_DIR}/cargo")
  set(FEM_UNITS_LIBRARY "${rust_dir}/release/libfem_units_capi.a")
  set(FEM_REFERENCE_LIBRARY "${rust_dir}/release/libfem_reference_capi${CMAKE_SHARED_LIBRARY_SUFFIX}")
  # Always runs: cargo knows best what has changed.
  add_custom_target(fem_rust ALL
    COMMAND "${CMAKE_COMMAND}" -E env --unset=MAKEFLAGS --unset=MFLAGS "CARGO_TARGET_DIR=${rust_dir}"
            "${CARGO}" build --quiet --release --locked -p fem-units-capi -p fem-reference-capi
    WORKING_DIRECTORY "${repo}"
    BYPRODUCTS "${FEM_UNITS_LIBRARY}" "${FEM_REFERENCE_LIBRARY}"
    COMMENT "Building fem-units and the reference evaluator"
    VERBATIM)
else()
  add_custom_target(fem_rust)
endif()
add_library(fem_units STATIC IMPORTED)
set_target_properties(fem_units PROPERTIES IMPORTED_LOCATION "${FEM_UNITS_LIBRARY}")
add_dependencies(fem_units fem_rust)

file(GLOB_RECURSE sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp")
add_library(fem_sdk STATIC ${sources})
add_library(FemSDK::sdk ALIAS fem_sdk)
target_compile_features(fem_sdk PUBLIC cxx_std_20)
target_include_directories(fem_sdk PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_include_directories(fem_sdk SYSTEM PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/third_party/mdspan/include>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/third_party/nlohmann/include>
  $<BUILD_INTERFACE:${repo}/crates/fem-units-capi/include>
  $<BUILD_INTERFACE:${repo}/crates/fem-host/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/fem/third_party>)
# It goes into shared libraries, which must show nothing but their C entry point.
set_target_properties(fem_sdk PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  CXX_EXTENSIONS OFF
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
  EXPORT_NAME sdk)
target_compile_options(fem_sdk PRIVATE -Wall -Wextra $<$<BOOL:${FEM_SDK_WERROR}>:-Werror>)
find_package(Threads REQUIRED)
target_link_libraries(fem_sdk PUBLIC $<BUILD_INTERFACE:fem_units> $<INSTALL_INTERFACE:FemSDK::units>
                                     Threads::Threads ${CMAKE_DL_LIBS})

# ------------------------------------------------------------------- package

set(package_dir "${CMAKE_INSTALL_LIBDIR}/cmake/FemSDK")
install(TARGETS fem_sdk EXPORT FemSDKTargets ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
install(FILES "${FEM_UNITS_LIBRARY}" DESTINATION "${CMAKE_INSTALL_LIBDIR}" RENAME libfem_units.a)
if(FEM_REFERENCE_LIBRARY)
  install(FILES "${FEM_REFERENCE_LIBRARY}" DESTINATION "${CMAKE_INSTALL_LIBDIR}"
          RENAME "libfem_reference${CMAKE_SHARED_LIBRARY_SUFFIX}")
endif()
install(DIRECTORY include/fem DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(DIRECTORY third_party/mdspan/include/ third_party/nlohmann/include/
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/fem/third_party")
install(FILES third_party/mdspan/LICENSE DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/FemSDK" RENAME mdspan.txt)
install(FILES third_party/nlohmann/LICENSE.MIT DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/FemSDK"
        RENAME nlohmann-json.txt)
install(FILES "${repo}/crates/fem-units-capi/include/fem_units.h" "${repo}/crates/fem-host/include/fem_module.h"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/fem/third_party")
# for `fem new --lang cpp`
install(DIRECTORY templates DESTINATION share/FemSDK)
install(EXPORT FemSDKTargets NAMESPACE FemSDK:: DESTINATION "${package_dir}")
configure_package_config_file(cmake/FemSDKConfig.cmake.in FemSDKConfig.cmake INSTALL_DESTINATION "${package_dir}"
                              PATH_VARS CMAKE_INSTALL_LIBDIR)
write_basic_package_version_file(FemSDKConfigVersion.cmake COMPATIBILITY SameMajorVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/FemSDKConfig.cmake" "${CMAKE_CURRENT_BINARY_DIR}/FemSDKConfigVersion.cmake"
              cmake/FemModule.cmake cmake/exports.map cmake/count_allocs.cpp
        DESTINATION "${package_dir}")

include(cmake/FemModule.cmake)
if(FEM_SDK_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
