# Flattens the shader and the headers it uses into one C++ string literal. The Metal compiler
# service has no include path at run time, and this keeps the build free of the separately
# downloaded offline Metal toolchain.
#
# cmake -DOUTPUT=<header> -DVARIABLE=<name> -DSOURCES=<a|b|c> -P EmbedShader.cmake   (in dependency order)
string(REPLACE "|" ";" files "${SOURCES}")
set(code "")
foreach(file IN LISTS files)
  file(READ "${file}" text)
  string(REGEX REPLACE "#include \"[^\n]*\n" "" text "${text}")
  get_filename_component(name "${file}" NAME)
  string(APPEND code "#line 1 \"${name}\"\n${text}\n")
endforeach()
file(WRITE "${OUTPUT}" "#pragma once\ninline constexpr char ${VARIABLE}[] = R\"SORAMSL(\n${code})SORAMSL\";\n")
