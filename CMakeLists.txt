cmake_minimum_required(VERSION 3.24)
project(sora-render VERSION 0.1.0 LANGUAGES CXX)

if(NOT APPLE)
  message(FATAL_ERROR "sora-render v0.1 builds on macOS only (Metal, ImageIO)")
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

# --- Embedded Metal shader -------------------------------------------------------------------
set(shader_sources  # dependency order
  include/sora/shared/platform.h
  include/sora/shared/vec.h
  include/sora/shared/rng.h
  include/sora/shared/sampling.h
  include/sora/shared/brdf.h
  include/sora/shared/wave_types.h
  include/sora/shared/tonemap.h
  src/hal/metal/metal_types.h
  src/hal/metal/wavefront.metal)
list(TRANSFORM shader_sources PREPEND ${CMAKE_CURRENT_SOURCE_DIR}/)
list(JOIN shader_sources "|" shader_sources_arg)
set(shader_header ${CMAKE_CURRENT_BINARY_DIR}/generated/wavefront_source.h)
add_custom_command(
  OUTPUT ${shader_header}
  COMMAND ${CMAKE_COMMAND} -DOUTPUT=${shader_header} "-DSOURCES=${shader_sources_arg}"
          -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/EmbedShader.cmake
  DEPENDS ${shader_sources} cmake/EmbedShader.cmake
  VERBATIM)

# --- Engine ----------------------------------------------------------------------------------
add_library(sora STATIC
  src/core/scene.cpp
  src/core/builtin_scenes.cpp
  src/hal/render_backend.cpp
  src/hal/cpu_ref/cpu_backend.cpp
  src/hal/metal/metal_backend.mm
  src/io/diagnostics.cpp
  src/io/scene_export.cpp
  src/io/apple_io.mm
  ${shader_header})
target_include_directories(sora PUBLIC include src PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
target_compile_definitions(sora PUBLIC SORA_HAS_METAL)
set_source_files_properties(src/hal/metal/metal_backend.mm src/io/apple_io.mm
  PROPERTIES COMPILE_OPTIONS -fobjc-arc)
target_link_libraries(sora PUBLIC
  "-framework Foundation" "-framework Metal" "-framework CoreGraphics" "-framework ImageIO")

add_executable(sora-cli src/cli/main.cpp)
target_link_libraries(sora-cli PRIVATE sora)

include(CTest)
if(BUILD_TESTING)
  add_subdirectory(tests)
endif()
