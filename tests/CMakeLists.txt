# The oracle is its own target without the engine's include directories, so it cannot reach them.
add_library(sora-oracle STATIC oracle/oracle.cpp)

set(sora_tests shared restir filter qoi frame_writer scene_export cuda_bvh skinning ai_director temporal_check asset_cache scene_load image_qa light_tree)
if(APPLE)
  list(APPEND sora_tests film furnace statistics parity scene_sync time fast fast_changes fast_cinema_parity memory_guard cinema layers scene_file gltf_loader camera_optics film_and_lens cinema_lighting motion_blur assets_mip_bevel scene_compose aov_and_exr gltf_extensions_refit sun_godrays manifold_nee studio shadow_stages adaptive temporal_pt)
elseif(SORA_ENABLE_CUDA)
  list(APPEND sora_tests cuda_backend parity)
endif()
# Lights, edges and changes have to look the same with either backend. test_fast.cpp is only half of use here: any
# change of the scene starts a new sequence with CUDA, and without a GPU it takes ten minutes.
function(add_cuda_fast_test library)
  add_executable(test_cuda_fast test_cuda_fast.cpp)
  target_compile_definitions(test_cuda_fast PRIVATE SORA_TESTS="test_fast_changes.cpp")
  target_include_directories(test_cuda_fast PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(test_cuda_fast PRIVATE ${library} sora-oracle)
  add_test(NAME cuda_fast COMMAND test_cuda_fast)
  set_tests_properties(cuda_fast PROPERTIES RUN_SERIAL ON TIMEOUT 1200)
endfunction()
if(SORA_ENABLE_CUDA)
  add_cuda_fast_test(sora)
endif()
foreach(name IN LISTS sora_tests)
  add_executable(test_${name} test_${name}.cpp)
  target_include_directories(test_${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(test_${name} PRIVATE sora sora-oracle)
  if(name STREQUAL "manifold_nee")  # by far the longest, so its parts are tests of their own
    foreach(part unbiased_1 unbiased_2)
      add_test(NAME ${name}_${part} COMMAND test_${name} ${part})
      set_tests_properties(${name}_${part} PROPERTIES RUN_SERIAL ON TIMEOUT 1200)
    endforeach()
    add_test(NAME ${name} COMMAND test_${name} other)
  else()
    add_test(NAME ${name} COMMAND test_${name})
  endif()
  # Each test already uses every core and the GPU.
  set_tests_properties(${name} PROPERTIES RUN_SERIAL ON TIMEOUT 1200)
endforeach()

target_compile_definitions(test_scene_load PRIVATE SORA_EXAMPLES="${PROJECT_SOURCE_DIR}/examples")
# The CUDA backend refuses the glass, the sky and the fog of this scene.
if(APPLE)
  set(scene_file_backend)
else()
  set(scene_file_backend --backend cpu)
endif()
add_test(NAME cli_scene_file COMMAND sora-cli --scene-file ${PROJECT_SOURCE_DIR}/examples/still_life.json
  ${scene_file_backend} --width 160 --height 90 --spp 4 --out ${CMAKE_CURRENT_BINARY_DIR}/still_life.png)
if(APPLE)
  target_compile_definitions(test_scene_file PRIVATE SORA_EXAMPLES="${PROJECT_SOURCE_DIR}/examples")
  target_compile_definitions(test_film_and_lens PRIVATE SORA_EXAMPLES="${PROJECT_SOURCE_DIR}/examples")
  target_compile_definitions(test_fast_cinema_parity PRIVATE SORA_EXAMPLES="${PROJECT_SOURCE_DIR}/examples")
  add_test(NAME cli_shutter_angle COMMAND sora-cli --scene cornell --frame 3 --shutter-angle 180 --handheld 1
    --width 160 --height 90 --spp 4 --out ${CMAKE_CURRENT_BINARY_DIR}/shutter_angle.png)

  # The image reader that Linux uses, against ImageIO.
  find_package(PNG QUIET)
  find_package(JPEG QUIET)
  if(PNG_FOUND AND JPEG_FOUND)
    add_executable(test_portable_image test_portable_image.cpp ${PROJECT_SOURCE_DIR}/src/io/portable_image.cpp)
    target_include_directories(test_portable_image PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(test_portable_image PRIVATE sora sora-oracle PNG::PNG JPEG::JPEG)
    add_test(NAME portable_image COMMAND test_portable_image)
  else()
    message(WARNING "portable_image test skipped: libpng or libjpeg not found")
  endif()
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

# The CUDA backend without a GPU: clang checks its types, and its kernels run on the CPU, see cuda_host/cuda_runtime.h.
if(NOT SORA_ENABLE_CUDA)
  if(APPLE)  # the compiler itself does not know where its headers are
    execute_process(COMMAND xcrun --show-sdk-path OUTPUT_VARIABLE sdk OUTPUT_STRIP_TRAILING_WHITESPACE)
    set(sdk -isysroot ${sdk})
  endif()
  foreach(name cuda_backend cuda_bvh cuda_wavefront cuda_fast)
    set(source ${PROJECT_SOURCE_DIR}/src/hal/cuda/${name}.cu)
    set(output ${CMAKE_CURRENT_BINARY_DIR}/cuda_host/${name}.cpp)
    add_custom_command(OUTPUT ${output}
      COMMAND ${CMAKE_COMMAND} -DSOURCE=${source} -DOUTPUT=${output}
              -P ${CMAKE_CURRENT_SOURCE_DIR}/cuda_host/HostKernels.cmake
      DEPENDS ${source} cuda_host/HostKernels.cmake
      VERBATIM)
    list(APPEND host_kernels ${output})
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
      add_test(NAME ${name}_syntax
        COMMAND ${CMAKE_CXX_COMPILER} -x cuda -std=c++20 -nogpuinc -nogpulib --cuda-device-only
                -Wall -Wextra -Werror -fsyntax-only ${sdk} -I ${PROJECT_SOURCE_DIR}/include -I ${PROJECT_SOURCE_DIR}/src
                -I ${CMAKE_CURRENT_SOURCE_DIR}/cuda_host ${source})
    endif()
  endforeach()
  add_library(sora-cuda-host STATIC ${host_kernels})
  target_include_directories(sora-cuda-host PRIVATE cuda_host)
  target_compile_options(sora-cuda-host PRIVATE -ffp-contract=off)  # as --fmad=false
  target_link_libraries(sora-cuda-host PUBLIC sora)
  add_executable(test_cuda_backend test_cuda_backend.cpp)
  target_link_libraries(test_cuda_backend PRIVATE sora-cuda-host sora-oracle)
  add_test(NAME cuda_backend COMMAND test_cuda_backend)
  set_tests_properties(cuda_backend PROPERTIES RUN_SERIAL ON TIMEOUT 1200)
  if(APPLE)  # where Metal renders the reference images
    add_cuda_fast_test(sora-cuda-host)
  endif()
endif()

add_test(NAME cli_usage_error COMMAND sora-cli --scene no_such_scene)
set_tests_properties(cli_usage_error PROPERTIES WILL_FAIL ON)

# The Python scripts. The python3 on PATH is the one the documented commands run, so that is the one tested.
# The benchmark harness needs numpy and Pillow; it is skipped, loudly, without them.
find_program(SORA_PYTHON python3)
set(script_tests)
if(SORA_PYTHON)
  list(APPEND script_tests temporal_qa)  # the standard library only
endif()
if(SORA_PYTHON AND (APPLE OR SORA_ENABLE_CUDA))
  list(APPEND script_tests distributed_render export_blender cli polyhaven)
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
