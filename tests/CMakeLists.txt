# The oracle is its own target without the engine's include directories, so it cannot reach them.
add_library(sora-oracle STATIC oracle/oracle.cpp)

foreach(name shared restir film qoi frame_writer furnace statistics parity scene_sync scene_export time fast)
  add_executable(test_${name} test_${name}.cpp)
  target_include_directories(test_${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(test_${name} PRIVATE sora sora-oracle)
  add_test(NAME ${name} COMMAND test_${name})
  # Each test already uses every core and the GPU.
  set_tests_properties(${name} PROPERTIES RUN_SERIAL ON TIMEOUT 1200)
endforeach()

add_test(NAME oracle_independence
  COMMAND ${CMAKE_COMMAND} -DORACLE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/oracle
          -P ${CMAKE_CURRENT_SOURCE_DIR}/check_oracle_independence.cmake)

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_test(NAME cuda_compile_only
    COMMAND ${CMAKE_CXX_COMPILER} -x cuda -std=c++20 -nogpuinc -nogpulib --cuda-device-only
            -Wall -Wextra -Werror -fsyntax-only -I ${PROJECT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/shared_headers.cu)
endif()

add_test(NAME cli_usage_error COMMAND sora-cli --scene no_such_scene)
set_tests_properties(cli_usage_error PROPERTIES WILL_FAIL ON)

# The benchmark harness needs numpy and Pillow; it is skipped, loudly, without them. The python3
# on PATH is the one the documented commands run, so that is the one tested.
find_program(SORA_PYTHON python3)
if(SORA_PYTHON)
  execute_process(COMMAND ${SORA_PYTHON} -c "import numpy, PIL" RESULT_VARIABLE bench_modules OUTPUT_QUIET ERROR_QUIET)
endif()
if(SORA_PYTHON AND bench_modules EQUAL 0)
  add_test(NAME bench_harness
    COMMAND ${SORA_PYTHON} -B ${CMAKE_CURRENT_SOURCE_DIR}/test_bench_harness.py)
  set_tests_properties(bench_harness PROPERTIES RUN_SERIAL ON TIMEOUT 1200
    ENVIRONMENT "SORA_CLI=$<TARGET_FILE:sora-cli>")
else()
  message(WARNING "bench_harness test skipped: python3 with numpy and Pillow not found")
endif()
