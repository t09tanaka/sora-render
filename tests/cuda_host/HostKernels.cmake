# Turns a CUDA source into C++ that cuda_runtime.h of this directory can run: SOURCE -> OUTPUT.
file(READ ${SOURCE} text)
string(REGEX REPLACE "([a-z_]+)<<<([^>]*[^ >]), *([a-z0-9_]+)>>>\\(" "host_kernel(\\1, \\2, \\3)(" text "${text}")
if(text MATCHES "<<<")
  message(FATAL_ERROR "${SOURCE}: a launch that HostKernels.cmake cannot rewrite")
endif()
file(WRITE ${OUTPUT} "#line 1 \"${SOURCE}\"\n${text}")
