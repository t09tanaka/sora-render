// Goes in front of the fast shader for its third build, for scenes with coats, sheen, light below the surface or
// multiscatter. It has all that the second build has; see fast_studio.metal for why there are several.
#define SORA_STUDIO 1
#define SORA_LAYERS 1
