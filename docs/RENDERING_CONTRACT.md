# Rendering contract (v0.4)

This document is the *definition* of the image `sora-render` computes. The production
backends (Metal, Layer A) and the independent oracle (Layer B) are written against this
text, never against each other. The oracle covers opaque, untextured scenes in clear air; everything
else (sections 3.1 to 3.3, 9 and environment maps) is tested against closed-form results. All quantities are linear, scene-referred RGB. Sections 1 to 7
and 9 define the reference mode (`--mode pt`); section 8 says what the fast mode may do differently.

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
  3. if `dot(ns, wo) <= 0`, or if the vertex normals add up to nothing, use `ns = ng`.
- A scattered direction `wi` carries energy only if `dot(ng, wi) > 0` **and**
  `dot(ns, wi) > 0`. Otherwise the BRDF is zero.

## 2. Emission

- A material with non-zero `emission` radiates that constant radiance from its **front side
  only** (decided with the original, unflipped `ng`: visible iff `dot(ng, wo) > 0`).
- Emitters also scatter light according to their BRDF.
- A ray that leaves the scene receives the constant `environment` radiance plus, if there is one, that of the
  environment map in its direction `d`. The map is equirectangular, with its upper edge at `+y`:
  `u = 1/2 + atan2(d.x, -d.z) / (2 pi)`, `v = 1 - acos(d.y) / pi`. It is found by scattered rays only, so small bright
  spots in it are noisy; use an emitter for the sun.

## 3. BRDF

Parameters: `base_color` (RGB), `roughness`, `metallic`, `specular`, `ior`. All are finite, and `ior > 0`.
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

Single scattering only: no multiple-scattering compensation.

### 3.1 Textures

Meshes may carry texture coordinates `(u, v)`, interpolated like positions; without them they are `(0, 0)`. `(0, 0)` is
the lower left corner of the image and `(1, 1)` the upper right one. Images repeat. Values are interpolated bilinearly
between texel centres, after sRGB data have been decoded. There is no other filter: samples within the pixel do that.
The base colour is multiplied by the RGB of its texture, the roughness by green, the emission by RGB.

### 3.2 Holes

`a = opacity * alpha`, with the alpha of the base colour texture. With `alpha_cutoff = 0`, a ray meets the surface with
the probability `a` and otherwise passes as if there was none. With a cutoff above zero it meets the surface if and only
if `a >= alpha_cutoff`. Passing is not a scattering event. This holds for every ray, shadow rays included.

### 3.3 Glass

The part `transmission` of a surface is perfectly smooth glass, the rest is the BRDF above. `roughness`, `metallic` and
`specular` do not apply to the glass.

- Meshes of glass are closed. The front side borders on air, the back side on the inside with the index `ior`. Glass
  within glass is not supported.
- Light is reflected with the exact unpolarised Fresnel reflectance (one under total internal reflection) and refracted
  by Snell's law otherwise. Refracted light is multiplied by `base_color` at every crossing.
- Normals are the shading normals; where these would send light to the wrong side, the geometric one.
- Light loses `1 - exp(-absorption * distance)` on its way inside.
- Radiance inside is given divided by `ior^2`, which leaves it unchanged by refraction. It makes no difference unless
  a camera or an emitter is inside.
- Glass blocks shadow rays. Light through it is found by scattered rays, and small bright lamps behind it are noisy.

## 4. Camera and film

- Pinhole at `position`, looking at `target`; `forward = normalize(target - position)`,
  `right = normalize(cross(forward, up))`, `true_up = cross(right, forward)`.
- `position` and `target` differ and `up` is not parallel to the view. Other cameras are refused.
- `vfov_deg` is the full vertical field of view; pixels are square.
- Pixel `(0, 0)` is the **top-left** corner. A sample at continuous film position
  `(x + jx, y + jy)`, `jx, jy` uniform in `[0, 1)`, has
  `u = (2 (x + jx) / width - 1) * tan(vfov / 2) * width / height`,
  `v = (1 - 2 (y + jy) / height) * tan(vfov / 2)` and direction
  `normalize(forward + u right + v true_up)`.
- Box filter: a pixel is the plain mean of its samples. No clamping of any kind.
- Thin lens, only with an aperture radius `r > 0`: the ray above, `d`, meets the plane of focus at
  `F = position + d * focus_distance / dot(d, forward)`. The path starts instead at a uniform point `o` of the
  aperture — the disk of radius `r`, or a regular polygon of 5 to 9 corners on that circle — in the plane of
  `right` and `true_up` through `position`, towards `F`. `focus_distance` is that of the target unless given.
  An f-number `N` stands for `r = f / (2 N)` with `f = 0.012 / tan(vfov / 2)`: 35 mm film, scene units in
  metres. The fast mode refuses an aperture.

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

Bloom, halation, vignetting and lateral chromatic aberration act on linear radiance before AgX and reach the 8-bit
image only; `include/sora/shared/optics.h` defines them. All are off at strength 0. The CUDA backend refuses them.

## 8. Fast mode

`--mode fast` does not support textures, holes, glass, environment maps and fog yet, and refuses scenes that use them.
It estimates the image of sections 1 to 6 with the same surfaces, lights, BRDF, times and
path lengths. Its output is linear radiance as well, finite and never clamped. It differs in this:

- **Pixels.** Light is computed for the surface at the pixel centre only. Pixels that show several surfaces
  then average 8 more primary rays (32 with motion blur), each of which takes the light of its own surface
  from the pixel centres around; where none of them shows that surface, it is computed for the ray, with up
  to two scattering events. A light covers exactly the part of a pixel that its projection covers, averaged
  over 16 times if it moves. There are two exceptions, in which 64 rays decide: the pixels around show
  something in front of the light, be it a part of its own mesh, or another light; or the light also
  scatters light, so that both have to be seen together. Detail of the light on a surface below the size of
  a pixel is lost.
- **Reuse.** A light sample may come from the previous frame, where another pixel of the same surface has
  used it. Weights that sum to one (balance heuristic) keep the estimate unbiased, provided that whatever can
  be chosen now could have been chosen then. For that
  - nothing is reused in a frame in which a material or the shape or place of a light has changed, nor while
    a light moves within the shutter;
  - a surface that scatters nothing leaves an empty reservoir, which stands for no candidates;
  - an occluded sample is not removed from its reservoir: it may be visible from the pixel that
    reuses it, and the weights, which ignore visibility, count on finding it there.
- **Thinning.** Of the scattered rays that sample the diffuse lobe, only a part may be traced, at least a
  quarter. The others count as black and the traced ones for more, so this is Russian roulette. The density
  that weighs them against light samples stays that of all rays.

  With `--denoise off` the result is therefore an unbiased estimate of the light at pixel centres.
- **Light from the previous frame.** A path that meets a surface point the previous frame shows may end there
  and take its filtered diffuse light. Not if the ray was shorter than 16 pixels, except in mirrors: in corners
  the error of the filter would feed itself. After a change of anything but the camera it must be a pixel whose
  history has reached 8 samples since. In the first frame of a change, or if a light has changed, none will do.
  Such light has been scattered any number of times, so the limit of section 6 only holds approximately where it
  is used. With `max_bounces` below 6 it is not.
- **Filter.** The denoiser averages over pixels and frames, which is a bias. It must not change the
  brightness of an image by more than 1%. Signals never mix across instances or across the two sides
  of a surface. An instance has one material, so this includes every edge of the albedo.
- **Length of the history.** An image may depend on earlier frames only as far as those agree with the
  new samples. For 8 frames after a change of the scene, both are compared in every tile of 8 x 8 pixels:
  - History is cut where they differ significantly (5 standard deviations in one tile, 4 in 5 x 5).
  - The light samples of the previous frame are evaluated a second time, shadow rays included. Any
    difference is due to the change, and shortens the history to where lag and noise together are least.
- **Settings.** A change of `max_bounces` or of `--denoise` starts a new sequence.
- **Samples.** `spp`, at most 1024, is a lower limit. Noisy pixels get up to 8 more, the first frame of a sequence
  64 in total and surfaces that have just come into view 4. A hidden frame (`--warmup`) starts a sequence
  with 4 instead.

## 9. Fog

- The extinction at height `y` is `density * exp(-height_falloff * (y - base_height))` per unit of length. `density = 0`
  means no fog, down to the last bit of the image. Fog fills everything but the inside of glass.
- Any segment of a path, shadow rays included, is dimmed by `T = exp(-integral of the extinction)`, in closed form.
- The part `scatter_albedo` of what is lost is scattered, once. It comes
  - from emitters, by the Henyey-Greenstein phase function with the mean cosine `anisotropy_g` (positive: forward), and
  - from `inscatter_radiance`, the same from all directions, which stands for all other light, such as the sky and light
    scattered more than once.
- Scattering in the fog counts as an event of section 6, after which the path ends. Light that reaches the fog through
  glass is missing.
