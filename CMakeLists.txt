cmake_minimum_required(VERSION 3.24)
project(sora-render VERSION 0.9.0 LANGUAGES CXX)

option(SORA_ENABLE_CUDA "Build the NVIDIA CUDA backend (CUDA Toolkit 12+)" OFF)
if(SORA_ENABLE_CUDA)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
    set(CMAKE_CUDA_ARCHITECTURES 80 86 89 90)
  endif()
  enable_language(CUDA)
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12)
    message(FATAL_ERROR "CUDA 12 or later is required for C++20")
  endif()
endif()

option(SORA_ENABLE_OIDN "Enable OpenImageDenoise for --mode pt" OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_EXTENSIONS OFF)
add_compile_options("$<$<COMPILE_LANGUAGE:CXX,OBJCXX>:-Wall;-Wextra>")

if(APPLE)
enable_language(OBJCXX)

# --- Embedded Metal shaders ------------------------------------------------------------------
set(shared_headers  # dependency order
  include/sora/shared/platform.h
  include/sora/shared/vec.h
  include/sora/shared/rng.h
  include/sora/shared/sampling.h
  include/sora/shared/brdf.h
  include/sora/shared/surface.h
  include/sora/shared/texture.h
  include/sora/shared/layers.h
  include/sora/shared/volume.h
  include/sora/shared/wave_types.h
  include/sora/shared/film.h
  include/sora/shared/tonemap.h
  src/hal/metal/metal_types.h)

# Shaders are compiled when the program starts, which needs no extra download. The system keeps the result, so
# only the first start on a machine takes noticeably longer. This option compiles them ahead of time instead.
option(SORA_PRECOMPILE_SHADERS "Compile the shaders at build time; needs the offline Metal toolchain" OFF)
if(SORA_PRECOMPILE_SHADERS)
  execute_process(COMMAND xcrun metal --version RESULT_VARIABLE no_metal_toolchain OUTPUT_QUIET ERROR_QUIET)
  if(no_metal_toolchain)
    message(FATAL_ERROR "SORA_PRECOMPILE_SHADERS needs the offline Metal toolchain: "
                        "run 'xcodebuild -downloadComponent MetalToolchain', or leave the option off")
  endif()
endif()

# Flattens the given files, in order, into ${CMAKE_CURRENT_BINARY_DIR}/generated/<name>_shader.h. `math` is
# strict or relaxed and matters only for shaders that are compiled now.
function(embed_shader name variable math)
  list(TRANSFORM ARGN PREPEND ${CMAKE_CURRENT_SOURCE_DIR}/)
  list(JOIN ARGN "|" sources)
  set(header ${CMAKE_CURRENT_BINARY_DIR}/generated/${name}_shader.h)
  add_custom_command(
    OUTPUT ${header}
    COMMAND ${CMAKE_COMMAND} -DOUTPUT=${header} -DVARIABLE=${variable} "-DSOURCES=${sources}"
            -DPRECOMPILE=${SORA_PRECOMPILE_SHADERS} -DMATH=${math}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/EmbedShader.cmake
    DEPENDS ${ARGN} cmake/EmbedShader.cmake
    VERBATIM)
  set(embedded_shaders ${embedded_shaders} ${header} PARENT_SCOPE)
endfunction()
embed_shader(present kPresentShader strict ${shared_headers} include/sora/shared/optics.h src/hal/metal/present.metal)
embed_shader(wavefront kWavefrontShader strict ${shared_headers}
  include/sora/shared/restir.h
  include/sora/shared/lights.h
  include/sora/shared/light_tree.h
  include/sora/shared/adaptive.h
  include/sora/shared/shutter.h
  include/sora/shared/manifold.h
  src/hal/metal/manifold_types.h
  src/hal/metal/gpu_common.metal
  src/hal/metal/textures.metal
  src/hal/metal/wavefront.metal
  src/hal/metal/manifold.metal)
set(fast_sources ${shared_headers}
  src/hal/metal/gpu_common.metal
  include/sora/shared/restir.h
  include/sora/shared/layered_point.h
  include/sora/shared/lights.h
  include/sora/shared/filter.h
  include/sora/shared/coverage.h
  src/hal/metal/fast_types.h
  src/hal/metal/textures.metal
  src/hal/metal/fast_common.metal
  src/hal/metal/fast_light.metal
  src/hal/metal/fast_filter.metal)
embed_shader(fast kFastShader relaxed ${fast_sources})
# The same with code for normal maps, the sun, spots and materials that the camera does not see.
embed_shader(fast_studio kFastStudioShader relaxed src/hal/metal/fast_studio.metal ${fast_sources})
# And that with coats, sheen and light below the surface.
embed_shader(fast_layers kFastLayersShader relaxed src/hal/metal/fast_layers.metal ${fast_sources})

endif()

# --- Engine ----------------------------------------------------------------------------------
add_library(sora STATIC
  src/core/scene.cpp
  src/core/asset_cache.cpp
  src/core/temporal_qa.cpp
  src/core/lighting.cpp
  src/core/light_tree.cpp
  src/core/manifold.cpp
  src/core/texture.cpp
  src/core/baked_texture.cpp
  src/core/bevel.cpp
  src/core/builtin_scenes.cpp
  src/core/review.cpp
  src/core/cinema_rain.cpp
  src/core/skinning.cpp
  src/hal/render_backend.cpp
  src/hal/look.cpp
  src/hal/temporal.cpp
  src/hal/refit_schedule.cpp
  src/hal/denoise.cpp
  src/hal/cpu_ref/cpu_backend.cpp
  src/io/diagnostics.cpp
  src/io/scene_export.cpp
  src/io/gltf_loader.cpp
  src/io/qoi.cpp
  src/io/contact_sheet.cpp
  src/io/exr_writer.cpp
  src/io/frame_writer.cpp
  src/io/image_qa.cpp
  src/io/lut.cpp
  src/io/obj.cpp
  src/io/scene_file.cpp)
target_include_directories(sora PUBLIC include src PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
if(APPLE)
target_sources(sora PRIVATE
  src/hal/metal/metal_context.mm
  src/hal/metal/metal_scene.mm
  src/hal/metal/metal_present.mm
  src/hal/metal/metal_fast.mm
  src/hal/metal/metal_backend.mm
  src/io/apple_io.mm
  ${embedded_shaders})
target_compile_definitions(sora PUBLIC SORA_HAS_METAL)
set_source_files_properties(
  src/hal/metal/metal_context.mm src/hal/metal/metal_scene.mm src/hal/metal/metal_present.mm
  src/hal/metal/metal_fast.mm src/hal/metal/metal_backend.mm src/io/apple_io.mm
  PROPERTIES COMPILE_OPTIONS -fobjc-arc)
target_link_libraries(sora PUBLIC
  "-framework Foundation" "-framework Metal" "-framework CoreGraphics" "-framework ImageIO")

else()
  find_package(PNG REQUIRED)
  find_package(JPEG REQUIRED)
  find_package(Threads REQUIRED)
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(JSONC REQUIRED IMPORTED_TARGET json-c)
  target_sources(sora PRIVATE src/io/linux_io.cpp src/io/portable_image.cpp)
  target_link_libraries(sora PRIVATE PNG::PNG JPEG::JPEG PkgConfig::JSONC Threads::Threads)
endif()

if(SORA_ENABLE_CUDA)
  target_sources(sora PRIVATE
    src/hal/cuda/cuda_backend.cu
    src/hal/cuda/cuda_bvh.cu
    src/hal/cuda/cuda_wavefront.cu
    src/hal/cuda/cuda_fast.cu)
  set_target_properties(sora PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES)
  target_compile_options(sora PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>")
  target_compile_definitions(sora PUBLIC SORA_HAS_CUDA)
endif()

if(SORA_ENABLE_OIDN)
  find_package(OpenImageDenoise 2 QUIET)
  if(OpenImageDenoise_FOUND)
    target_link_libraries(sora PRIVATE OpenImageDenoise)
    target_compile_definitions(sora PUBLIC SORA_HAS_OIDN)
  else()
    message(WARNING "OpenImageDenoise 2 not found: built without --denoise oidn. "
                    "Set CMAKE_PREFIX_PATH to where it is installed.")
  endif()
endif()

add_executable(sora-cli src/cli/main.cpp src/cli/spec.cpp)
target_link_libraries(sora-cli PRIVATE sora)

include(CTest)
if(BUILD_TESTING)
  add_subdirectory(tests)
endif()
