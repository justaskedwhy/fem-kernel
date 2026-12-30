# fem_add_module(<name> SOURCES <files...> [TIER T1|T2] [LIBRARIES <targets...>]
#                [MANIFEST <fem-module.toml>])
#
# Builds a FEM module. TIER T2 (the default) makes the shared library
# lib<name>.so, which the kernel loads into its own process; T1 makes the
# program <name>, which it starts. Both land in the build folder, where the
# manifest looks for them. The module's id and version come from the manifest,
# next to CMakeLists.txt unless MANIFEST says otherwise.
#
# In the build types Debug and RelWithDebInfo the module also counts the memory that
# eval_cells takes from the heap, and says so with --dev. FEM_SDK_COUNT_ALLOCS=OFF turns
# that off, for a module with an operator new of its own.
#
# fem_add_module_test(<name> SOURCES <files...> [MODULE <module>] [LIBRARIES <targets...>])
#
# Builds a test program for ctest, unless BUILD_TESTING is OFF, as in `fem modules add`. FEM_MODULE_FILE is the path of the module, for
# fem::testing::FakeKernel.
#
# fem_add_conformance_tests([FOLDER <module folder>])
#
# With the program `fem` on the PATH (or named by FEM_PROGRAM), adds tests of the built
# module with the real kernel: conformance_basic, conformance_strict, and the standard
# examples, which take minutes and have the label `examples`:
#     ctest --test-dir build -LE examples       all but the examples
#     ctest --test-dir build -L examples        only them

option(FEM_SDK_COUNT_ALLOCS
  "In Debug and RelWithDebInfo builds, count the memory that eval_cells takes, for a warning with --dev" ON)

set(_fem_cmake_dir "${CMAKE_CURRENT_LIST_DIR}")

function(_fem_manifest_value out manifest key)
  file(STRINGS "${manifest}" lines REGEX "^ *(\\[|${key} *=)")
  set(section "")
  foreach(line IN LISTS lines)
    if(line MATCHES "^ *\\[+ *([A-Za-z0-9_.]+)")
      set(section "${CMAKE_MATCH_1}")
    elseif(section STREQUAL "module" AND line MATCHES "= *[\"']([^\"']*)[\"']")
      set(${out} "${CMAKE_MATCH_1}" PARENT_SCOPE)
      return()
    endif()
  endforeach()
  message(FATAL_ERROR "${manifest} has no ${key} in its [module] table")
endfunction()

function(fem_add_module name)
  cmake_parse_arguments(PARSE_ARGV 1 arg "" "TIER;MANIFEST" "SOURCES;LIBRARIES")
  if(arg_UNPARSED_ARGUMENTS)
    message(FATAL_ERROR "fem_add_module(${name}): unknown argument ${arg_UNPARSED_ARGUMENTS}")
  endif()
  if(NOT arg_SOURCES)
    message(FATAL_ERROR "fem_add_module(${name}): SOURCES is missing")
  endif()
  if(NOT arg_TIER)
    set(arg_TIER T2)
  endif()
  if(NOT arg_MANIFEST)
    set(arg_MANIFEST "${CMAKE_CURRENT_SOURCE_DIR}/fem-module.toml")
  endif()
  get_filename_component(arg_MANIFEST "${arg_MANIFEST}" ABSOLUTE)
  _fem_manifest_value(id "${arg_MANIFEST}" id)
  _fem_manifest_value(version "${arg_MANIFEST}" version)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${arg_MANIFEST}")

  if(arg_TIER STREQUAL "T2")
    add_library(${name} MODULE ${arg_SOURCES})
    set_target_properties(${name} PROPERTIES PREFIX lib SUFFIX .so)
  elseif(arg_TIER STREQUAL "T1")
    add_executable(${name} ${arg_SOURCES})
  else()
    message(FATAL_ERROR "fem_add_module(${name}): TIER must be T1 or T2, not ${arg_TIER}")
  endif()
  target_compile_definitions(${name} PRIVATE
    "FEM_MODULE_ID=\"${id}\"" "FEM_MODULE_VERSION=\"${version}\"" FEM_TIER_${arg_TIER})
  set_target_properties(${name} PROPERTIES
    FEM_MANIFEST "${arg_MANIFEST}"
    POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET hidden
    C_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
  target_link_libraries(${name} PRIVATE FemSDK::sdk ${arg_LIBRARIES})
  if(FEM_SDK_COUNT_ALLOCS)
    # Replaces operator new and delete in this module; never in a release build.
    target_sources(${name} PRIVATE
      "$<$<CONFIG:Debug,RelWithDebInfo>:${_fem_cmake_dir}/count_allocs.cpp>")
  endif()
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # The module brings its own C++ runtime, so that it runs next to modules and a
    # kernel built with other compilers, and shows only its C entry point.
    target_link_options(${name} PRIVATE -static-libgcc -static-libstdc++)
    if(arg_TIER STREQUAL "T2")
      target_link_options(${name} PRIVATE LINKER:--no-undefined
                          "LINKER:--version-script,${_fem_cmake_dir}/exports.map")
    endif()
  elseif(APPLE AND arg_TIER STREQUAL "T2")
    target_link_options(${name} PRIVATE LINKER:-exported_symbol,_fem_module_open_v1)
  endif()
endfunction()

function(fem_add_module_test name)
  cmake_parse_arguments(PARSE_ARGV 1 arg "" "MODULE" "SOURCES;LIBRARIES")
  if(DEFINED BUILD_TESTING AND NOT BUILD_TESTING)
    return()
  endif()
  add_executable(${name} ${arg_SOURCES})
  target_link_libraries(${name} PRIVATE FemSDK::sdk ${arg_LIBRARIES})
  target_compile_definitions(${name} PRIVATE "FEM_REFERENCE_LIBRARY=\"${FEM_REFERENCE_LIBRARY}\"")
  if(arg_MODULE)
    add_dependencies(${name} ${arg_MODULE})
    target_compile_definitions(${name} PRIVATE
      "FEM_MODULE_FILE=\"$<TARGET_FILE:${arg_MODULE}>\""
      "FEM_MODULE_MANIFEST=\"$<TARGET_PROPERTY:${arg_MODULE},FEM_MANIFEST>\"")
  endif()
  add_test(NAME ${name} COMMAND ${name})
endfunction()

function(fem_add_conformance_tests)
  cmake_parse_arguments(PARSE_ARGV 0 arg "" "FOLDER" "")
  if(DEFINED BUILD_TESTING AND NOT BUILD_TESTING)
    return()
  endif()
  if(NOT arg_FOLDER)
    set(arg_FOLDER "${CMAKE_CURRENT_SOURCE_DIR}")
  endif()
  find_program(FEM_PROGRAM fem DOC "The FEM kernel")
  if(NOT FEM_PROGRAM)
    message(STATUS "fem is not on the PATH: no conformance tests")
    return()
  endif()
  foreach(level IN ITEMS basic strict)
    add_test(NAME conformance_${level}
             COMMAND "${FEM_PROGRAM}" test --conformance "${arg_FOLDER}" --level ${level})
  endforeach()
  # No standard example has a place for modules of these types.
  file(STRINGS "${arg_FOLDER}/fem-module.toml" type
       REGEX "^type *= *\"(bc|formulation|monolithic)\"" LIMIT_COUNT 1)
  if(type)
    return()
  endif()
  add_test(NAME examples COMMAND "${FEM_PROGRAM}" test --examples "${arg_FOLDER}")
  set_tests_properties(examples PROPERTIES LABELS examples)
endfunction()
