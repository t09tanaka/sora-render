# Flattens a shader and the headers it uses into one C++ constant of type sora::hal::Shader. The Metal compiler
# service has no include path at run time, and this keeps the build free of the separately downloaded offline
# Metal toolchain. With PRECOMPILE, which needs that toolchain, the compiled libraries are embedded as well.
#
# cmake -DOUTPUT=<header> -DVARIABLE=<name> -DSOURCES=<a|b|c, in dependency order> [-DPRECOMPILE=ON -DMATH=<mode>]
#       -P EmbedShader.cmake
string(REPLACE "|" ";" files "${SOURCES}")
set(code "")
foreach(file IN LISTS files)
  file(READ "${file}" text)
  string(REGEX REPLACE "#include \"[^\n]*\n" "" text "${text}")
  get_filename_component(name "${file}" NAME)
  string(APPEND code "#line 1 \"${name}\"\n${text}\n")
endforeach()

set(binaries "")
set(compiled "")
if(PRECOMPILE)
  # The same settings as MetalContext::compile().
  if(MATH STREQUAL "strict")
    set(math -fmetal-math-mode=safe -fmetal-math-fp32-functions=precise)
  else()
    set(math -fmetal-math-mode=relaxed -fmetal-math-fp32-functions=fast)
  endif()
  file(WRITE "${OUTPUT}.metal" "${code}")
  foreach(motion 0 1)
    set(base "${OUTPUT}.${motion}")
    execute_process(COMMAND xcrun metal -std=metal3.0 ${math} -DSORA_MOTION=${motion} -c "${OUTPUT}.metal"
                            -o "${base}.air" COMMAND_ERROR_IS_FATAL ANY)
    execute_process(COMMAND xcrun metallib "${base}.air" -o "${base}.metallib" COMMAND_ERROR_IS_FATAL ANY)
    file(READ "${base}.metallib" bytes HEX)
    string(REGEX REPLACE "(..)" "0x\\1," bytes "${bytes}")
    string(APPEND binaries "inline constexpr unsigned char ${VARIABLE}${motion}[] = {${bytes}};\n")
  endforeach()
  set(compiled "${VARIABLE}0, ${VARIABLE}1")
endif()
file(WRITE "${OUTPUT}" "#pragma once
#include \"hal/metal/metal_context.hpp\"
namespace sora::hal {
${binaries}inline constexpr Shader ${VARIABLE} = {R\"SORAMSL(
${code})SORAMSL\", {${compiled}}};
}
")
