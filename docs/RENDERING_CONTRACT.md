# Rendering contract (v0.1)

This document is the *definition* of the image `sora-render` computes. The production
backends (Metal, Layer A) and the independent oracle (Layer B) are written against this
text, never against each other. All quantities are linear, scene-referred RGB.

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
