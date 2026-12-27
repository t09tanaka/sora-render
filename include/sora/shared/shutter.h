// The camera while the shutter is open: it travels along a line and turns at a constant rate around one axis, which is
// spherical interpolation. Every path sees it at its own time, so lights draw unbroken lines. Only the path tracing mode
// uses this.
#ifndef SORA_SHARED_SHUTTER_H
#define SORA_SHARED_SHUTTER_H

#include "sora/shared/sampling.h"

namespace sora {

// From shutter open to shutter close.
struct CameraMotion {
    Vec3 axis;  // in world space, a unit vector unless `angle` is zero
    float angle;
    Vec3 travel;
    float focus;  // change of the focus distance
};
static_assert(sizeof(CameraMotion) == 32, "CameraMotion layout");

SORA_HD Vec3 rotate(Vec3 v, Vec3 axis, float angle) {
    const float s = f_sin(angle), h = f_sin(0.5f * angle);
    return v + cross(axis, v) * s + (axis * dot(axis, v) - v) * (2.0f * h * h);
}

// `open` is the camera at shutter open, `t` the shutter time from 0 to 1.
SORA_HD CameraBasis camera_at(CameraBasis open, CameraMotion m, float t) {
    CameraBasis c = open;
    c.position = open.position + m.travel * t;
    if (m.angle != 0.0f) {
        c.forward = rotate(open.forward, m.axis, m.angle * t);
        c.right = rotate(open.right, m.axis, m.angle * t);
        c.up = rotate(open.up, m.axis, m.angle * t);
    }
    return c;
}
SORA_HD Lens lens_at(Lens open, CameraMotion m, float t) {
    Lens l = open;
    l.focus_distance = open.focus_distance + m.focus * t;
    return l;
}

}  // namespace sora

#endif
