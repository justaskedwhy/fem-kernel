# The SDK's own tests, and those of the examples in both tiers.
find_package(Python3 3.11 COMPONENTS Interpreter)
find_package(Eigen3 NO_MODULE)  # 3.4 or 5; no version covers both

fem_add_module_test(test_base SOURCES test_base.cpp)
fem_add_module_test(test_transport SOURCES test_transport.cpp)

if(Python3_FOUND)
  # The kernel's examples are TOML and JSON, and the SDK only reads JSON.
  file(GLOB_RECURSE golden_sources CONFIGURE_DEPENDS "${repo}/schemas/examples/*")
  add_custom_command(OUTPUT golden.json
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/golden.py" "${repo}/schemas/examples" golden.json
    DEPENDS golden.py ${golden_sources}
    VERBATIM)
  add_custom_target(golden DEPENDS golden.json)
  fem_add_module_test(test_golden SOURCES test_golden.cpp)
  add_dependencies(test_golden golden)
  target_compile_definitions(test_golden PRIVATE "FEM_GOLDEN=\"${CMAKE_CURRENT_BINARY_DIR}/golden.json\""
                                                 "FEM_FRAMES=\"${repo}/schemas/examples/frames/frames.bin\"")
else()
  message(STATUS "Python 3.11 not found: the golden files are not tested")
endif()

# In both tiers: add_both(<name> <folder> [libraries...])
function(add_both name dir)
  foreach(tier T1 T2)
    set(module ${name}_${tier})
    fem_add_module(${module} SOURCES ${dir}/src/${name}.cpp TIER ${tier} LIBRARIES ${ARGN}
                   MANIFEST ${dir}/fem-module.toml)
    fem_add_module_test(test_${module} SOURCES ${dir}/test/test_${name}.cpp MODULE ${module} LIBRARIES ${ARGN})
  endforeach()
endfunction()

add_both(probe modules/probe)
add_both(services modules/services)
fem_add_module_test(test_abi SOURCES test_abi.cpp MODULE probe_T2)
add_both(history modules/history)
add_both(slow modules/slow)
add_both(between modules/between)

add_test(NAME count_allocs
  COMMAND "${CMAKE_COMMAND}" "-DSDK=${CMAKE_BINARY_DIR}" "-DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}"
          "-DWORK=${CMAKE_CURRENT_BINARY_DIR}/count_allocs" "-DCXX=${CMAKE_CXX_COMPILER}"
          -P "${CMAKE_CURRENT_SOURCE_DIR}/count_allocs.cmake")
add_both(diffusion ../examples/diffusion)
add_both(backward_euler ../examples/backward_euler)
if(Eigen3_FOUND)
  add_both(eigen_direct ../examples/eigen_direct Eigen3::Eigen)
  fem_add_module_test(test_eigen SOURCES test_eigen.cpp LIBRARIES Eigen3::Eigen)
else()
  message(STATUS "Eigen not found: its adapter is not tested")
endif()

find_package(HDF5 COMPONENTS C)
if(HDF5_FOUND)
  fem_add_module_test(test_replay SOURCES test_replay.cpp MODULE services_T1 LIBRARIES hdf5::hdf5)
  if(Python3_FOUND)
    fem_add_module_test(test_objects SOURCES test_objects.cpp LIBRARIES hdf5::hdf5)
    add_dependencies(test_objects golden)
    target_compile_definitions(test_objects PRIVATE "FEM_GOLDEN=\"${CMAKE_CURRENT_BINARY_DIR}/golden.json\""
                                                    "FEM_OBJECTS=\"${repo}/schemas/examples/pxf\"")
  endif()
else()
  message(STATUS "HDF5 not found: the replay of kept calls is not tested")
endif()

find_package(PkgConfig)
find_package(MPI COMPONENTS CXX)
if(PkgConfig_FOUND AND MPI_FOUND)
  pkg_search_module(PETSC IMPORTED_TARGET PETSc petsc)
endif()
if(TARGET PkgConfig::PETSC)
  fem_add_module_test(test_petsc SOURCES test_petsc.cpp LIBRARIES PkgConfig::PETSC MPI::MPI_CXX)
else()
  message(STATUS "PETSc not found: its adapter is not tested")
endif()
