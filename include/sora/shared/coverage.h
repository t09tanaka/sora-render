// Exact area of a polygon inside one pixel. Used for the outlines of lights, which are so bright that
// even a small error of their coverage shows.
#ifndef SORA_SHARED_COVERAGE_H
#define SORA_SHARED_COVERAGE_H

#include "sora/shared/platform.h"

namespace sora {

// Part of a polygon's edge inside the row 0 <= y <= 1, from bottom to top or from top to bottom.
struct RowCrossing {
    float height;  // y covered, negative when the edge runs downwards, zero when it misses the row
    float x0, x1;  // where it enters and leaves
};
SORA_HD RowCrossing cross_row(float x0, float y0, float x1, float y1) {
    RowCrossing r;
    float a = f_clamp(y0, 0.0f, 1.0f), b = f_clamp(y1, 0.0f, 1.0f);
    r.height = b - a;
    float slope = r.height != 0.0f ? (x1 - x0) / (y1 - y0) : 0.0f;
    r.x0 = x0 + (a - y0) * slope;
    r.x1 = x0 + (b - y0) * slope;
    return r;
}

// Integral of clamp(x, 0, 1).
SORA_HD float ramp_integral(float x) { return x <= 0.0f ? 0.0f : x >= 1.0f ? x - 0.5f : 0.5f * x * x; }

// What such a crossing adds to the area of its polygon within the square 0 <= x, y <= 1: the integral of
// clamp(x, 0, 1) dy along it. Over the whole outline of a polygon these add up to the area that is left
// after clipping it against the four sides of the square (Sutherland & Hodgman 1974), with a sign that
// tells which way the outline turns, but there is no list of vertices to keep.
SORA_HD float crossing_area(RowCrossing c) {
    float lo = f_min(c.x0, c.x1), hi = f_max(c.x0, c.x1), mean;
    if (hi <= 0.0f) mean = 0.0f;
    else if (lo >= 1.0f) mean = 1.0f;
    else if (hi - lo < 1e-3f) mean = f_clamp(0.5f * (lo + hi), 0.0f, 1.0f);
    else mean = (ramp_integral(hi) - ramp_integral(lo)) / (hi - lo);
    return mean * c.height;
}

}  // namespace sora

#endif
