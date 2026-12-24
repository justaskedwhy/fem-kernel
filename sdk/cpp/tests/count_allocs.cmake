# cmake -D SDK=<build folder> -D SOURCE=<this folder> -D WORK=<folder> -D CXX=<compiler> -P count_allocs.cmake
#
# Builds count_allocs/ with the installed SDK: as a dev build, as a release build and with
# the counter turned off, runs its tests, and looks for the counter in the modules.
function(run)
  execute_process(COMMAND ${ARGN} RESULT_VARIABLE code OUTPUT_VARIABLE said ERROR_VARIABLE said)
  if(code)
    message(FATAL_ERROR "${ARGN}:\n${said}")
  endif()
endfunction()

file(REMOVE_RECURSE "${WORK}")
run("${CMAKE_COMMAND}" --install "${SDK}" --prefix "${WORK}/sdk")

foreach(kind "Debug;ON" "RelWithDebInfo;ON" "Release;ON" "Debug;OFF")
  list(GET kind 0 type)
  list(GET kind 1 count)
  set(build "${WORK}/${type}_${count}")
  run("${CMAKE_COMMAND}" -S "${SOURCE}/count_allocs" -B "${build}" "-DCMAKE_BUILD_TYPE=${type}"
      "-DCMAKE_CXX_COMPILER=${CXX}" "-DCMAKE_PREFIX_PATH=${WORK}/sdk" "-DFEM_SDK_COUNT_ALLOCS=${count}")
  run("${CMAKE_COMMAND}" --build "${build}" --parallel 4)
  run("${CMAKE_CTEST_COMMAND}" --test-dir "${build}" --output-on-failure)

  # The names of its functions are in the table of symbols of a module that has them.
  file(STRINGS "${build}/libthree.so" found REGEX "fem_count_allocs")
  if(count AND NOT type STREQUAL "Release")
    if(NOT found)
      message(FATAL_ERROR "the ${type} build does not count")
    endif()
  elseif(found)
    message(FATAL_ERROR "the ${type} build with FEM_SDK_COUNT_ALLOCS=${count} has the counter: ${found}")
  endif()
endforeach()
