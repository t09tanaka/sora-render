// Goes in front of the fast shader for its second build, for scenes with normal maps, the sun, spots or materials that the
// camera does not see. It is a build of its own because code that a function constant switches off still changes what the compiler makes of the rest, and
// with relaxed math the last bits of the images of all other scenes with that.
#define SORA_STUDIO 1
