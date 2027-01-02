# Rendering contract (v0.9)

This document is the *definition* of the image `sora-render` computes. The production
backends (Metal, Layer A) and the independent oracle (Layer B) are written against this
text, never against each other. The oracle covers opaque, untextured scenes in clear air; everything
else (sections 2.1, 3.1 to 3.8, 9, environment maps and the sun) is tested against closed-form results. All quantities are linear, scene-referred RGB. Sections 1 to 7
and 9 define the reference mode (`--mode pt`), but for section 4.2, which is optional and has a bias; section 8 says what the fast mode may do differently.

## 1. Geometry

- The world is a set of triangles. Units are arbitrary; right-handed coordinates.
- Shutter time `t` is normalised to `[0, 1)`. Object-to-world matrices are given at `t = 0`
  and `t = 1` and interpolated **linearly per matrix element**, so world-space vertices are
  also linear in `t`.
- The camera has a pose, a pose one frame later, and a shutter that is open for the part `[shutter_open, shutter_close]`
  of that frame. At time `t` it is `u = shutter_open + t (shutter_close - shutter_open)` of the way: the position is
  interpolated linearly, the orientation spherically (at a constant rate around one axis, the shorter way), and so is the
  distance of the target, linearly, where it decides the focus. Every path has its own `t`, so a light draws an unbroken
  line. The matrices of instances are those at `t = 0` and `t = 1` whatever the shutter is. What breathing (section 9)
  makes of a changing focus within the interval is left out.
- A frame may be rendered in parts, whose intervals lie side by side; the image is the mean of the parts, each weighted by
  its length. Within a part the rules above hold. This is how animated files turn things: the matrices of a part are at
  most 5 degrees apart, however unevenly things turn, which keeps lengths to 0.1%. Points of skinned meshes stand still
  within a part, at its middle. That takes a sample per part, and there are at most 64 parts. With fewer, the shortest are
  joined, and what turns by more than 100 degrees within one stands still in it.
- Keys of animated files without interpolation (`STEP`) are jumps, for the camera as well as for things. A part begins at
  each of them, so nothing is ever between two places. A joined part shows what holds at its middle.
- Animated materials have within a part the colour, opacity and emission of its middle. Only their jumps begin a part; a
  smooth fade adds none.
- The camera of an animated file goes from its pose at the beginning of a part to that at its end, both read from the file
  at those very times. What it does while the shutter is closed does not show.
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
- Rays that start at the camera pass through surfaces whose material is not `camera_visible`. All other rays, shadow rays
  included, find them, and light samples aim at them as at any other lamp. The CUDA backend refuses such scenes.
- A ray that leaves the scene receives the constant `environment` radiance plus, if there is one, that of the
  environment map in its direction `d`. The map is equirectangular, with its upper edge at `+y`:
  `u = 1/2 + atan2(d.x, -d.z) / (2 pi)`, `v = 1 - atan2(sqrt(d.x^2 + d.z^2), d.y) / pi`. The angle comes from both
  components, because `d.y` alone rounds to one near the poles.
- The sun, if there is one, adds its constant `radiance` to every direction within `angular_diameter_deg / 2` of its
  `direction`: a disc with a hard rim, on top of the environment. It is as large as the real one by default, 0.53
  degrees. Fog dims it on its infinite way (section 9): without `height_falloff`, nothing of it is left.

### 2.1 Spots

The emission of a material with a spot is multiplied by a factor for the angle `a` between the normal `ng` of the lamp
and the direction in which the light leaves. The lamp stays a surface with an area, which blurs all of this nearby. A
curved lamp shines along the normals of its triangles. The factor is the product of

- the cone: 1 for `a <= beam_angle_deg / 2`, 0 for `a >= falloff_angle_deg / 2`, and in between `s^2 (3 - 2 s)`, where `s`
  goes linearly in `cos a` from 0 at the outer to 1 at the inner cone;
- the curve, if there is one: values from 0 to 1 at evenly spaced angles from 0 to 90 degrees, linearly interpolated.
  It scales radiance. Photometric files, such as IES, list intensities, which already contain the smaller area that a
  flat lamp shows from the side: divide those by `cos a` and then by the largest result;
- the bars, if `gobo_period > 0`: `x` is the position, on a wall at distance one in front of the lamp, along the x axis of
  its instance, turned around `ng` by `gobo_angle_deg`. The share `gobo_open` of every period is a slit, one of which is
  centred at `x = 0`. `gobo_softness` spreads the edges, at 1 until slits or bars have no even part left.

### 2.2 Light samples

At every scattering event, one light sample goes to a point on an emitter, to the environment map or to the sun, each
with a fixed chance above zero if it has any light. Each kind is combined with scattered rays by the power heuristic on
its own, with a density that includes that chance. The uniform `environment` is found by scattered rays only. None of this
changes the mean of an image. A texel of the map is chosen by `sin(theta)` times the largest luminance among the 3 x 3
texels around it. Bilinear interpolation reaches no farther, so the rim of a bright spot is never sampled as if it were
dark.

### 2.3 Light samples by way of mirrors

Optional (`--manifold-nee on`, path tracing mode, Metal and CPU). Light that a glossy surface throws onto a rough one is
otherwise found only by scattered rays that happen to meet the mirror in the right place, which makes bright dots.

- **Which.** Mirrors are triangles, flat or with interpolated normals, that stand still while the shutter is open, of a
  material with a GGX lobe or coat of roughness 0.2 at most, or of smooth glass, of which only the reflection counts. Not
  those with images on anything but the emission, with holes, anisotropy or `thin`. Lights are the sun, up to 3.6 degrees
  wide, and lamps that seen from the mirror are smaller than about 2e-3 sr. Only one mirror on the way, seen from its front.
  All other light is found as before.
- **Samples.** A quarter of the rough surfaces that a path meets choose a point of a light and an offset of the slope,
  distributed like the slopes of the GGX lobe. Every point of every mirror whose half vector has the slope of its normal
  plus that offset is a solution. A tree over boxes of points and normals leaves out most triangles. In the rest,
  the equation is linear up to a known error, which rules parts of the triangle out or shows that a part has one solution
  at most (Krawczyk). Flat triangles have a formula. One solution is traced, chosen by the light that it would bring.
- **Weights.** Each solution has a known density over the directions at both ends, for smooth glass over the first one:
  that of the light sample and of the offset, times the change of the offset along the triangle over the solid angle that
  this covers. The power heuristic combines it with both other ways to find the same path, a scattered ray to the mirror
  followed by a light sample or by another scattered ray. Where solutions meet (the bright edge of a caustic) the density
  goes to zero, and the weight with it, so no sample is unbounded.

The mean of an image does not change. Without the option, or in scenes with no such mirror or light, no bit does.

### 2.4 Which lamp a light sample takes

Path tracing mode, unless `--light-tree off`. With more than one emissive triangle, lamps are chosen with a binary tree over all of
them. A node knows a sphere around its lamps and a cone around their normals, both for as long as the shutter is open, the widest
angle at which they shine, and their share of all light. The chance of each half of a node goes by an estimate of what it brings:

- to a surface: by distance, cosine at the lamp, and what the surface makes of light from there: the cosine against its shading
  normal for the matt part and the GGX distribution for the highlight, each by its share. Where light may come from both
  sides (`thin` sheets with `subsurface`, rough glass) only distance and the cosine at the lamp count.
- to a segment of a path in fog (section 9): what it scatters towards the start of the segment, that is distance and cosine at the
  lamp integrated over the segment, and the phase function.

Below a node that is seen under a small angle (a radius of less than 0.2 of the distance, and less than that for narrow highlights),
all but the way that lamps face is taken from that node, unless there are only spots in it.

That chance is never below 1/16, and goes by the share of light where the estimate is zero for both. So every lamp has a chance
above zero, the density of a sample is the exact product of the chances on the way to it, and the mean of an image does not
depend on the estimate or on the tree, but for the three cases below. That is as exact as the 24 bits of a random number: with hundreds of thousands of lamps,
those with a chance below 2^-24 are met a little more or less often than their density says, by about 0.1% of all choices at
100,000.

A scattered ray that hits a lamp is weighed against the light sample of the surface that it left. The chance which that sample had to
choose this lamp is computed again, by the same function of the same numbers, which the path keeps until then, also on its way straight on
through panes. Light samples by way of mirrors (2.3) choose lamps by area times luminance, as does everything with
`--light-tree off`. All weights count each kind with its own chance.

There are three places where the mean does depend on how lamps are chosen, as the weights of both ways to find one do not add up
to one there. None of them is new, but the tree changes how much each way counts.

- Rays leave a surface, and light samples end, 1e-4 (times the largest coordinate, if that is above one) in front of the triangle.
  So both ways see distances that differ by that much. Where a lamp is only a few hundred times that away, the brightness
  depends on the way that found it, by up to 6e-4 in `multilight` on the wall right behind its lamps.
- Behind panes, scattered rays take the small step to the side that light samples leave out (3.8), which counts where a lamp is
  close to the pane.
- Behind panes at the limit of section 6, scattered rays end earlier than light samples (3.8). In a test scene with panes close
  to its lamps, the mean of the image differs by 0.4% between `--light-tree on` and `off` with `max_bounces` of 1 or 2, by 0.1%
  with 4, and by less than the noise of that test with the default of 8. That is the mean of the whole image; in single parts of
  it, lit through a pane, it was up to 8% with 1 or 2.

## 3. BRDF

Parameters: `base_color` (RGB), `roughness`, `metallic`, `specular`, `ior`. All are finite, and `ior > 0`.
The `ior` of 0 that `KHR_materials_ior` allows in glTF files, a reflectance of one for other extensions to replace, is not
supported: the loader warns and takes 1.5. Values between 0 and 1 count as 1 there.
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

Single scattering only, unless `multiscatter` (3.5) asks for more.

### 3.1 Textures

Meshes may carry texture coordinates `(u, v)`, interpolated like positions; without them they are `(0, 0)`. `(0, 0)` is
the lower left corner of the image and `(1, 1)` the upper right one. Images repeat. Values are interpolated bilinearly
between texel centres, after sRGB data have been decoded.
The base colour is multiplied by the RGB of its texture, the roughness by green, metallic by blue, the emission by RGB.

Every path carries a cone, and base colour, roughness, metallic and normals are averaged over what it covers. With `n`
samples per pixel the cone from the camera is `1 / sqrt(n)` as wide as the pixel, so the image converges to that of the
image textures at the points that rays hit, which is what `--texture-filter off` shows with any number of samples.

`n` is the number that `--texture-filter-spp` gives, if it does: images of different `--spp` have the same expectation only
with the same `n`.

- A scattering event with the density `p` widens the cone by `1 / (4 sqrt(n p))` per unit of length. A perfect mirror does
  not widen it, nor does its curvature.
  `p` is the density of the lobes with all visible normals and the cosine, a part of the definition of the image:
  `BrdfSample::filter_pdf`. A sampler that draws directions with another density `q` divides by `q` and weighs with `q`,
  but widens the cone by `p`, as `pt` does for GGX reflections, whose normals come from a smaller part of the sphere.
- A cone of width `w` covers an ellipse with the axes `w` and `w / cosine`. Only `w` is filtered: the samples of a pixel hit
  points all along the longer axis anyway. One lookup takes the level at which a texel is as large as `w`; between two
  levels, it takes one of them at random, by how near they are. Where `w` is not larger than a texel, that is the image
  itself, unfiltered.
- Each level has half the width and height of the one before, rounded down, and the mean of the area that a texel covers.
  Colours are averaged linearly, weighted by alpha. Roughness is averaged as `alpha^2 = roughness^4`, the measure in
  which the variances of slopes add up. Normals are added up; the length `L` of the mean, before it is normalised, says
  how far they spread, `s = 2 (1 - L) / L` (Toksvig), and the widths of the specular lobe and the coat become
  `sqrt(alpha^2 + normal_strength^2 s)`, one at most.
- Levels store `(1 - L)^(1/4)` in 8 bits, which is never cut off, however far normals spread.
- Holes, emission and the environment map are always read from the image itself. The first are decisions of single rays,
  and light samples have to see the same light as the rays that find it.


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
- Glass blocks shadow rays, except for panes (3.8). Light through it is found by scattered rays, and small bright lamps
  behind it are noisy.

Sections 3.4 to 3.8 add to this. With the default of every parameter in them the image is the same, bit by bit.

### 3.4 Normal maps

`normal_tex` holds directions in tangent space, `n = 2 c - 1` for the colour `c`, read as linear data. `x` points where
`u` grows, `y` where `v` grows (upwards in the image, the convention of OpenGL) and `z` along the shading normal of
section 1; `x` and `y` are multiplied by `normal_strength`. `u` and `v` are made orthonormal around the normal, `u` first.

- Triangles whose texture coordinates span no area keep the normal they have.
- `u` and `v` always follow from the texture coordinates of the triangle. The `TANGENT` attribute of glTF files is not
  read; the loader warns if a normal map comes with one. Files with MikkTSpace tangents may differ slightly at seams.
- If the mirror direction of `wo` would point below `ng`, the normal is bent towards `ng` just as far as it takes for that
  direction to be above it. Otherwise bumps turn black at grazing angles.
- Light that reaches the surface only according to the mapped normal, or only according to `ng`, counts for nothing.

### 3.5 Layers

From the outside in. `c` is a cosine to the shading normal and `S(c) = (1 - c)^5`.

- **Coat**, a film with an index of 1.5 on the share `clearcoat` of the surface: a GGX lobe of width
  `max(clearcoat_roughness^2, 0.002)` with the Fresnel term `Fc(c) = clearcoat (0.04 + 0.96 S(c))`. Everything below it is
  multiplied by `(1 - Fc(cos_o)) (1 - Fc(cos_i))`.
- **Sheen**, the soft white rim of cloth and fur: `sheen 10 / pi r(cos_o) r(cos_i)` with `r(c) = (1 - c)^3`, which reflects
  exactly the share `sheen r(cos_o)`. Everything below is multiplied by `(1 - sheen r(cos_o)) (1 - sheen r(cos_i))`.
- **Specular**, as in section 3, with two changes. With `anisotropy`, the widths are `a / s` along `u` and `a s` along `v`
  with `s = sqrt(1 - 0.9 anisotropy)`, which stretches highlights along `u`: hair and brush marks run along `v`. With
  `multiscatter`, the lobe is multiplied by `1 + multiscatter F0 (1 - E) / E` (Turquin 2019), where `E` is the albedo of
  the lobe for `F = 1` and `F0` its Fresnel term at `c = 1`. `E` is a fit for the smaller of the two widths, never below
  the true value, so no light is invented. The factor depends on `wo`, so this lobe is not reciprocal.
- **Diffuse**, as in section 3, see 3.6.

### 3.6 Light below the surface

The share `subsurface` of the diffuse light has the albedo `subsurface_color` instead of `base_color` and

- with `thin = 1` (leaves, petals, paper) leaves on the other side, as a Lambertian lobe there;
- with `thin = 0` (wax, skin) leaves on the same side with `1 / pi` replaced by `0.6 (3 - 2 cos_i) / pi`: flatter, with the
  same albedo. This is an approximation of the look. Light does not move sideways and does not pass through the object.

### 3.7 Rough glass

With `transmission_roughness > 0`, the glass of 3.3 has GGX microfacets of width `max(transmission_roughness^2, 0.002)`
(Walter et al. 2007). `roughness` stays that of the opaque part. Microfacets shadow each other with the height-correlated
`G2` in reflection and with the product of both `G1` in transmission. Single scattering only: very rough white glass loses
light. Light samples are taken on both sides. An index within 0.01 of one counts as smooth.

### 3.8 Panes

Smooth glass with `thin = 1` and without a normal map is a pane: a closed mesh with parallel faces. Shadow rays, those in
fog included, go straight through it and are multiplied, at each of its faces, by `transmission`, `base_color` and one minus
the Fresnel reflectance, and by the absorption along the refracted path inside. This is not a scattering event of section 6.

- Paths still refract through panes. If one has done nothing else since it was scattered outside of glass, an emitter it
  meets is weighed (MIS) against the light sample of that point, so nothing counts twice. All other paths through glass,
  such as those reflected within the pane, have no such rival and count in full.
- Refraction also moves light to the side by a part of the thickness, which shadow rays leave out. The error is of the
  order of the thickness over the distance to the lamp. Do not set `thin` for lenses, balls or water: light that they
  focus would be lost.
- At the limit of section 6, paths that needed two more events for a pane are missing while the light sample is not.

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
  An f-number `N` stands for `r = f / (2 N)`, scene units in metres, with `f` the focal length, or
  `h / (2000 tan(vfov / 2))` on a sensor `h` mm high; the default `h = 24` is full frame. A focal length `F` mm
  replaces the field of view by `tan(vfov / 2) = h / (2 F)`. `h` and `F` are at least 0.001 mm, and `tan(vfov / 2)` is at
  least `1e-9`; smaller ones are refused. The fast mode refuses an aperture.
- Breathing `b` divides `tan(vfov / 2)` by `1 + b f / max(focus_distance - f, f)`; `r` stays as above.
- Distortion `(k1, k2)`, `pt` only: with `t_u = tan(vfov / 2) * width / height`, `t_v = tan(vfov / 2)` and
  `s = sqrt((u^2 + v^2) / (t_u^2 + t_v^2))` of the pixel, `d` uses `(u, v) * r_u / s`, where `r_u` solves
  `r (1 + k1 r^2 + k2 r^4) = s`.
- Anamorphic squeeze `q` divides the `right` part of the point `o` of the aperture by `q`. Cat's eye `c` first
  maps the disk into its overlap with a second one, the two `c * p` radii apart along the direction of the pixel,
  `p` being its distance from the centre of the picture as a part of that of the corners.

### 4.1 Adaptive sampling

Optional (`--adaptive on`, path tracing mode, Metal and CPU). Pixels then differ in their number of samples; the expected
value of every one of them stays what it is without. `include/sora/shared/adaptive.h` defines it:

- Every pixel takes samples `0 .. m - 1`, its pilot; `m` is `--adaptive-min-spp`. Pixel `p` goes on up to sample `n_p - 1` of
  the same sequence and is the plain mean of its `n_p` samples, `m <= n_p <= --spp`.
- `n_p` is a function of the pilots of the other pixels in the 7 x 7 square around `p`, **never of a sample of `p`**, and is
  decided once. Pixels draw independent random numbers, so `n_p` is independent of the samples `X_pi` of `p`, and for every `n`

      E[ (X_p0 + .. + X_p(n-1)) / n | n_p = n ] = (E[X_p0] + .. + E[X_p(n-1)]) / n = mu_p,

  hence `E[pixel p] = mu_p` whatever the function. Two things would break this and are ruled out: a pixel that looks at its
  own samples (it would stop where it has missed rare light, and come out too dark), and a second decision (the later
  samples of a neighbour depend on its `n`, which depends on the pilot of `p`).
- `--sampler blue-noise` shares its points out among neighbours, so their samples are not independent: refused.
- The function: with `y_q` the mean over the pilot of `q` of the Rec. 709 luminance of the samples after exposure and AgX,
  `v_p = m Var(y_q)` over the ring, `n_p = v_p / e^2`, rounded up to `m` plus a multiple of 4 (of 2 if `m < 4`; of more if
  `--spp - m > 64`). `e` is `--adaptive-threshold`; exposure thus changes the noise of the linear image, but not its mean.
- A single pixel that differs from all of its neighbours goes unnoticed by itself: it keeps the pilot and is noisier than
  with `--spp` samples everywhere, not wrong. Its neighbours do see it.
- Textures are blurred as with `--spp` samples (section 3.1), or the number of samples would show in the mean.
- Albedo and normals of `SurfaceAov` are means over the same `n_p` samples.
- A frame rendered in parts of the shutter interval decides for each part alone; the parts share `m` by their length, at
  least one sample each.

### 4.2 Reuse of the frames before

Optional (`--temporal on`, path tracing mode, Metal and CPU), for sequences. **This is a filter with a bias, not an estimator of
the image that the rest of sections 1 to 7 defines**, and the only part of the reference mode of which that is true. Without
the option, which is the default, no bit of an image depends on it, and all that is said of the expected value holds. Do not
render references with it. `include/sora/shared/temporal.h` has the arithmetic and `src/hal/temporal.cpp` the steps:

- **Once per frame**, on the finished linear image, after all parts of the shutter interval are added up and before any
  denoiser, look or tone mapping. What is kept for the next frame is this image and nothing that is made of it later.
- **Motion.** One ray through the middle of each pixel, by a pinhole at the middle of the shutter interval, finds the triangle
  there. The same point of the same triangle in the frame before, with the points and the transform that it had at the middle
  of its interval, seen by the camera of that time, is where the old light is taken from. The sky moves with the camera alone.
- **Same surface.** An old pixel counts only if it shows the same instance from the same side, with a normal within 26 degrees,
  within 0.5% of the distance from the tangent plane. Nothing is reused of instances that are new or whose triangles
  have changed, outside of the picture, or between sky and surface. A pixel next to an outline takes no old light if the image
  has moved by a part of a pixel, as the share of the pixel that the outline covers has changed.
- **Between pixels** the old light is interpolated by Catmull-Rom splines, within the range of the four pixels around the place,
  or bilinearly where some of the sixteen show something else. If one of the four is more than 8 times as bright as the others,
  the nearest is taken instead, so that a dot stays a dot and keeps its light. What has not moved is taken as it is.
- **How much it counts.** The mean of old and new light is weighted by samples. Old light counts for four frames at most, for 0.7 times
  as much each time it is taken from between pixels, and for less or nothing where a surface that reflects or refracts clearly
  has moved or turned relative to the eye, as what it shows does not move along with it: glass, and roughness below 0.4,
  textures included, of the surface or its coat. With adaptive sampling every pixel of a frame counts for `--spp`, however many
  samples it took, as that number depends on the light around it.
- **Light that changes.** In 5 x 5 and 3 x 3 pixels of the same surface, the mean of new minus old light is compared with its
  standard error. Beyond that, old light counts for no more samples than would be equally far off by noise, and is clamped to
  2.5 standard deviations of the new light around it, the more so the less it counts. Both happen on the scale
  `x / (1 + x)`, or in relation to the light there is, not in linear light.
- **Rare bright paths** are not changes. Where one or two pixels make up the difference and the noise allows no judgement, old light
  is left alone. A clamp that always applies would cut off such paths, and darken an image that lives on them by 40%.
- Albedo and normals of `SurfaceAov` are averaged in the same way, but outlast changes of the light. They are not reused where they
  differ from the new ones.
- A frame that does not continue another one, by a cut or another size, is the plain image to the bit. `sora-cli` gives the
  first frame of a sequence more samples (`--temporal-first-spp`) and none of section 4.1.

What remains: light that changes by less than the noise lags behind by up to four frames, and what moves in a mirror or behind
glass, or thinner than a pixel, may smear a little. An image that gets most of its light by paths that one sample in hundreds
finds comes out up to 7% darker, as some of them are taken for a change. With `--adaptive on`, the samples of a pixel are chosen as in 4.1, without
regard to what is reused.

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

`standard` leaves out AgX: linear light is clipped to `[0, 1]` and encoded as sRGB. The rest of this section holds for it.

## 8. Fast mode

`--mode fast` leaves out the `anisotropy` of section 3.5, the `thin` surfaces of section 3.6, sections 3.7 and 3.8, and the
light samples towards the environment map of section 2.2. Scenes that use them are drawn as if they did not: with round
highlights, with sheets that have no `subsurface`, with rough glass as smooth glass and with panes that block
shadow rays, and with the camera where it is at shutter open. It finds environment maps with scattered rays only. `sora-cli` says so on stderr.
Everything else, coats, sheen, `multiscatter`, light below thick surfaces, textures, holes, glass, environment maps, fog, normal maps, the sun, spots and `camera_visible` included, is supported on
Metal. The CUDA backend
refuses scenes with any of these in both modes. The fast mode estimates the image of sections 1 to 6 with the same surfaces, lights, BRDF, times and
path lengths. Its output is linear radiance as well, finite and never clamped. It differs in this:

- **Pixels.** Light is computed for the surface at the pixel centre only. Pixels that show several surfaces
  then average 8 more primary rays (32 with motion blur), each of which takes the light of its own surface
  from the pixel centres around; where none of them shows that surface, it is computed for the ray, with up
  to two scattering events. A light covers exactly the part of a pixel that its projection covers, averaged
  over 16 times if it moves. There are two exceptions, in which 64 rays decide: the pixels around show
  something in front of the light, be it a part of its own mesh, or another light; or the light also
  scatters light, so that both have to be seen together. Detail of the light on a surface below the size of
  a pixel is lost.
- **Textures and glass.** Colour, roughness, metallic and emission of a textured surface are averaged over the whole pixel as in
  3.1, whatever `spp` is, without random choices: over the ellipse, with up to 8 lookups along its longer axis, each of
  them between two levels. A normal map bends the shading normal as in the path tracing mode, and its spread widens highlights in the distance. A pixel that shows glass follows the way that takes more of the light, up to 8 scattering events, to the
  surface that is lit and filtered as if it were seen directly.
- **Layers.** The diffuse part of 3.5 and 3.6 is one signal of the filter, with the colour
  `(1 - subsurface) base_color + subsurface subsurface_color`. Its brightness is exact for every direction, its hue only on
  average where the two colours differ. The specular lobe, the coat and the sheen are the other signal. That is filtered as a
  reflection in the coat if this takes a fair part of it, and as a softer one the more of it is sheen.
- **Veil.** Light of lamps scattered in fog on the way to that surface, and whatever glass shows besides it, are
  estimated apart from it, with a history and a filter of their own.
- **Sun.** Every first hit takes a light sample of the sun next to that of the lamps. Later hits take one of the two, by
  chance. Both weigh it against scattered rays that find the sun by themselves. A pixel of the sky at the rim of the disc
  gets the part of it that the disc covers.
- **Spots.** Every evaluation of a lamp, of a light sample or a ray that finds it, has the factor of section 2.1. The
  outlines of such lamps are not drawn exactly, as those of textured lamps are not.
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
  - A surface whose normal map or its strength has changed starts without one.
  - A scene that gets its first holes or its first shaped lamp starts a new sequence. A material whose alpha or emission is
    animated counts as such from the beginning, so a fade does not start one half way.
- **Settings.** A change of `max_bounces` or of `--denoise` starts a new sequence.
- **Samples.** `spp`, at most 1024, is a lower limit. Noisy pixels get up to 8 more, the first frame of a sequence
  64 in total and surfaces that have just come into view 4. A hidden frame (`--warmup`) starts a sequence
  with 4 instead.

## 9. Fog

- The extinction at height `y` is `density * exp(-height_falloff * (y - base_height))` per unit of length, with an exponent
  of at most 60: from there on down it is the same everywhere. `density = 0`
  means no fog, down to the last bit of the image. Fog fills everything but the inside of glass.
- Any segment of a path, shadow rays included, is dimmed by `T = exp(-integral of the extinction)`, in closed form.
- The part `scatter_albedo` of what is lost is scattered, once. It comes
  - from emitters, spots included, and from the sun, by the Henyey-Greenstein phase function with the mean cosine
    `anisotropy_g` (positive: forward), and
  - from `inscatter_radiance`, the same from all directions, which stands for all other light, such as the sky, the
    environment map included, and light scattered more than once.
- The sun shines through all of the fog above, so it makes shafts of light only if `height_falloff` is above zero. The fast
  mode dims the sun but does not scatter its light in fog.
- Along a segment, one point of a lamp is tested for being hidden, chosen among several (2.4) by the light that it would bring, and
  the sun from up to four points. Later segments do so by chance, more often the more light they may bring; the light that
  is found counts for more in turn, so none of this changes the mean of an image.
- Scattering in the fog counts as an event of section 6, after which the path ends. Light that reaches the fog through
  glass is missing, unless the glass is a pane (3.8).
