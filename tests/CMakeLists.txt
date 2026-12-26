# The oracle is its own target without the engine's include directories, so it cannot reach them.
add_library(sora-oracle STATIC oracle/oracle.cpp)

set(sora_tests shared restir filter qoi frame_writer scene_export cuda_bvh skinning)
if(APPLE)
  list(APPEND sora_tests film furnace statistics parity scene_sync time fast fast_changes memory_guard cinema scene_file gltf_loader)
elseif(SORA_ENABLE_CUDA)
  list(APPEND sora_tests cuda_backend parity)
endif()
foreach(name IN LISTS sora_tests)
  add_executable(test_${name} test_${name}.cpp)
  target_include_directories(test_${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(test_${name} PRIVATE sora sora-oracle)
  add_test(NAME ${name} COMMAND test_${name})
  # Each test already uses every core and the GPU.
  set_tests_properties(${name} PROPERTIES RUN_SERIAL ON TIMEOUT 1200)
endforeach()

# Scene files are read with the system's frameworks, which only exist on Apple platforms.
if(APPLE)
  target_compile_definitions(test_scene_file PRIVATE SORA_EXAMPLES="${PROJECT_SOURCE_DIR}/examples")
  add_test(NAME cli_scene_file COMMAND sora-cli --scene-file ${PROJECT_SOURCE_DIR}/examples/still_life.json
    --width 160 --height 90 --spp 4 --out ${CMAKE_CURRENT_BINARY_DIR}/still_life.png)
endif()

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

# The Python scripts. The python3 on PATH is the one the documented commands run, so that is the one tested.
# The benchmark harness needs numpy and Pillow; it is skipped, loudly, without them.
find_program(SORA_PYTHON python3)
set(script_tests)
if(SORA_PYTHON AND (APPLE OR SORA_ENABLE_CUDA))
  list(APPEND script_tests distributed_render export_blender)
  execute_process(COMMAND ${SORA_PYTHON} -c "import numpy, PIL" RESULT_VARIABLE bench_modules OUTPUT_QUIET ERROR_QUIET)
endif()
if(SORA_PYTHON AND bench_modules EQUAL 0)
  list(APPEND script_tests bench_harness)
elseif(APPLE OR SORA_ENABLE_CUDA)
  message(WARNING "bench_harness test skipped: python3 with numpy and Pillow not found")
endif()
foreach(name ${script_tests})
  add_test(NAME ${name} COMMAND ${SORA_PYTHON} -B ${CMAKE_CURRENT_SOURCE_DIR}/test_${name}.py)
  set_tests_properties(${name} PROPERTIES RUN_SERIAL ON TIMEOUT 1200
    ENVIRONMENT "SORA_CLI=$<TARGET_FILE:sora-cli>")
endforeach()
