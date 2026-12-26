cmake_minimum_required(VERSION 3.24)
project(sora-render VERSION 0.2.0 LANGUAGES CXX)

if(NOT APPLE)
  message(FATAL_ERROR "sora-render v0.2 builds on macOS only (Metal, ImageIO)")
endif()
enable_language(OBJCXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_EXTENSIONS OFF)
add_compile_options(-Wall -Wextra)

# --- Embedded Metal shaders ------------------------------------------------------------------
set(shared_headers  # dependency order
  include/sora/shared/platform.h
  include/sora/shared/vec.h
  include/sora/shared/rng.h
  include/sora/shared/sampling.h
  include/sora/shared/brdf.h
  include/sora/shared/wave_types.h
  include/sora/shared/tonemap.h
  include/sora/shared/film.h
  src/hal/metal/metal_types.h)

# Flattens the given files, in order, into ${CMAKE_CURRENT_BINARY_DIR}/generated/<name>_source.h.
function(embed_shader name variable)
  list(TRANSFORM ARGN PREPEND ${CMAKE_CURRENT_SOURCE_DIR}/)
  list(JOIN ARGN "|" sources)
  set(header ${CMAKE_CURRENT_BINARY_DIR}/generated/${name}_source.h)
  add_custom_command(
    OUTPUT ${header}
    COMMAND ${CMAKE_COMMAND} -DOUTPUT=${header} -DVARIABLE=${variable} "-DSOURCES=${sources}"
            -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/EmbedShader.cmake
    DEPENDS ${ARGN} cmake/EmbedShader.cmake
    VERBATIM)
  set(embedded_shaders ${embedded_shaders} ${header} PARENT_SCOPE)
endfunction()
embed_shader(present kPresentSource ${shared_headers} src/hal/metal/present.metal)
embed_shader(wavefront kWavefrontSource ${shared_headers} src/hal/metal/gpu_common.metal src/hal/metal/wavefront.metal)
embed_shader(fast kFastSource ${shared_headers} src/hal/metal/gpu_common.metal
  include/sora/shared/restir.h
  include/sora/shared/filter.h
  src/hal/metal/fast_types.h
  src/hal/metal/fast_common.metal
  src/hal/metal/fast_light.metal
  src/hal/metal/fast_filter.metal)

# --- Engine ----------------------------------------------------------------------------------
add_library(sora STATIC
  src/core/scene.cpp
  src/core/builtin_scenes.cpp
  src/hal/render_backend.cpp
  src/hal/look.cpp
  src/hal/cpu_ref/cpu_backend.cpp
  src/hal/metal/metal_context.mm
  src/hal/metal/metal_scene.mm
  src/hal/metal/metal_present.mm
  src/hal/metal/metal_fast.mm
  src/hal/metal/metal_backend.mm
  src/io/diagnostics.cpp
  src/io/scene_export.cpp
  src/io/qoi.cpp
  src/io/frame_writer.cpp
  src/io/lut.cpp
  src/io/apple_io.mm
  ${embedded_shaders})
target_include_directories(sora PUBLIC include src PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
target_compile_definitions(sora PUBLIC SORA_HAS_METAL)
set_source_files_properties(
  src/hal/metal/metal_context.mm src/hal/metal/metal_scene.mm src/hal/metal/metal_present.mm
  src/hal/metal/metal_fast.mm src/hal/metal/metal_backend.mm src/io/apple_io.mm
  PROPERTIES COMPILE_OPTIONS -fobjc-arc)
target_link_libraries(sora PUBLIC
  "-framework Foundation" "-framework Metal" "-framework CoreGraphics" "-framework ImageIO")

add_executable(sora-cli src/cli/main.cpp)
target_link_libraries(sora-cli PRIVATE sora)

include(CTest)
if(BUILD_TESTING)
  add_subdirectory(tests)
endif()
