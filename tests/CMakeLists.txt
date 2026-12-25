# The oracle is its own target without the engine's include directories, so it cannot reach them.
add_library(sora-oracle STATIC oracle/oracle.cpp)

foreach(name shared furnace statistics parity scene_sync time)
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
