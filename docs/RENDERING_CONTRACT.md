# Rendering contract (v0.2)

This document is the *definition* of the image `sora-render` computes. The production
backends (Metal, Layer A) and the independent oracle (Layer B) are written against this
text, never against each other. All quantities are linear, scene-referred RGB. Sections 1 to 7
define the reference mode (`--mode pt`); section 8 says what the fast mode may do differently.

## 1. Geometry

- The world is a set of triangles. Units are arbitrary; right-handed coordinates.
- Shutter time `t` is normalised to `[0, 1)`. Object-to-world matrices are given at `t = 0`
  and `t = 1` and interpolated **linearly per matrix element**, so world-space vertices are
  also linear in `t`.
- Geometric normal: `ng = normalize(cross(v1 - v0, v2 - v0))` from world-space vertices at
  time `t`. The *front* side is the side `ng` points to (counter-clockwise winding).
- Barycentrics `(b1, b2)` weight `v1` and `v2`; `b0 = 1 - b1 - b2`.
- Meshes may carry vertex normals. The shading normal is then
  `ns = normalize(b0 n0 + b1 n1 + b2 n2)`; otherwise `ns = ng`.
  Object-space normals are transformed by the cofactor matrix of the transform at time `t`.
  (The oracle interpolates world-space normals instead, which is identical for translation; do
  not compare against it for smooth meshes that rotate or scale within the shutter.)
- Surfaces are two-sided for scattering. With `wo` the unit direction back along the ray:
  1. if `dot(ng, wo) < 0`, negate `ng`;
  2. if `dot(ns, ng) < 0`, negate `ns`;
  3. if `dot(ns, wo) <= 0`, use `ns = ng`.
- A scattered direction `wi` carries energy only if `dot(ng, wi) > 0` **and**
  `dot(ns, wi) > 0`. Otherwise the BRDF is zero.

## 2. Emission

- A material with non-zero `emission` radiates that constant radiance from its **front side
  only** (decided with the original, unflipped `ng`: visible iff `dot(ng, wo) > 0`).
- Emitters also scatter light according to their BRDF.
- A ray that leaves the scene receives the constant `environment` radiance.

## 3. BRDF

Parameters: `base_color` (RGB), `roughness`, `metallic`, `specular`, `ior`.
`a = max(roughness^2, 0.002)`; cosines are measured against `ns`; `h = normalize(wo + wi)`.

- `r0 = ((ior - 1) / (ior + 1))^2`
- Dielectric Fresnel (Schlick): `Fd(c) = specular * (r0 + (1 - r0) (1 - c)^5)`
- Conductor Fresnel (Schlick): `Fc(c) = base_color + (1 - base_color) (1 - c)^5`
- Specular Fresnel: `F(c) = (1 - metallic) Fd(c) + metallic Fc(c)`
- Diffuse: `f_d = (1 - metallic) * base_color / pi * (1 - Fd(cos_i)) * (1 - Fd(cos_o))`
- Specular: `f_s = D(h) G2(wo, wi) F(dot(wo, h)) / (4 cos_i cos_o)`, with the isotropic
  GGX distribution `D` of width `a` and the **height-correlated** Smith masking-shadowing
  `G2 = 1 / (1 + Lambda(wo) + Lambda(wi))`.
- `f = f_d + f_s`. With `specular = 0, metallic = 0` this is exactly Lambert.

Single scattering only: no multiple-scattering compensation. The surface is opaque; there is
no transmission.

## 4. Camera and film

- Pinhole at `position`, looking at `target`; `forward = normalize(target - position)`,
  `right = normalize(cross(forward, up))`, `true_up = cross(right, forward)`.
- `vfov_deg` is the full vertical field of view; pixels are square.
- Pixel `(0, 0)` is the **top-left** corner. A sample at continuous film position
  `(x + jx, y + jy)`, `jx, jy` uniform in `[0, 1)`, has
  `u = (2 (x + jx) / width - 1) * tan(vfov / 2) * width / height`,
  `v = (1 - 2 (y + jy) / height) * tan(vfov / 2)` and direction
  `normalize(forward + u right + v true_up)`.
- Box filter: a pixel is the plain mean of its samples. No clamping of any kind.

## 5. Time

Every path draws one `t` uniform in `[0, 1)`. All rays of that path — camera, scattered and
shadow rays — and all of its shading see the world at that same `t`.

## 6. Path length

`max_bounces = N` keeps every light path with at most `N` scattering events. `N = 0` shows
directly visible emission and environment only; `N = 1` adds direct lighting. Russian
roulette, where used, must be unbiased.

## 7. Display

AgX is applied only when producing 8-bit images. Every statistic (`mean_luminance`, tests)
uses linear radiance. Luminance is Rec. 709: `0.2126 R + 0.7152 G + 0.0722 B`.

LUT and film grain (`RenderConfig::look`) follow AgX and also reach the 8-bit image only. Grain
multiplies the decoded sRGB value by `exp(a g - a^2 / 2)` with a standard normal `g`, so the mean light
stays the same; `a` is the strength times `2 sqrt(v (1 - v))`.

## 8. Fast mode

`--mode fast` estimates the image of sections 1 to 6 with the same surfaces, lights, BRDF, times and
path lengths. Its output is linear radiance as well, finite and never clamped. It differs in this:

- **Pixels.** Light is computed for the surface at the pixel centre only. Pixels that show several
  surfaces then average 8 more primary rays (32 with motion blur, 128 on the outline of a light), each
  of which takes the light of its own surface from the pixel centres around. Detail of the light
  itself below the size of a pixel is lost.
- **Reuse.** A light sample may come from another pixel or an earlier frame. Weights that sum to one
  (balance heuristic between frames, pairwise MIS between pixels) keep the estimate unbiased. For that
  - the stored target of an old sample is evaluated again with the lights of today, or the weights
    would not match after a light has changed;
  - an occluded sample is not removed from its reservoir: it may be visible from the pixel that
    reuses it, and the weights, which ignore visibility, count on finding it there.

  With `--denoise off` the result is therefore an unbiased estimate of the light at pixel centres.
- **Filter.** The denoiser averages over pixels and frames, which is a bias. It must not change the
  brightness of an image by more than 1%. Signals never mix across instances or across the two sides
  of a surface. An instance has one material, so this includes every edge of the albedo.
- **Length of the history.** An image may depend on earlier frames only as far as those agree with the
  new samples. History is cut where the difference is statistically significant (4.5 standard
  deviations in 8 x 8 pixels, 3 in 40 x 40).
- **Samples.** `spp` is a lower limit. Noisy pixels get up to 32 more, the first frame of a sequence
  64 in total and surfaces that have just come into view 16.
