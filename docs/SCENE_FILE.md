# Scene files

`sora-cli --scene-file scene.json` renders a scene of your own. [examples/still_life.json](../examples/still_life.json)
is a small one to start from, and [examples/sun_and_spots.json](../examples/sun_and_spots.json) shows the sun and spots, and
[examples/make_workshop.py](../examples/make_workshop.py) writes one with the maps of scanned materials and bevels. What the parameters mean exactly is in the
[rendering contract](RENDERING_CONTRACT.md).

Every key is optional unless stated otherwise, and unknown keys are errors. File names are relative to the scene file.
Where a colour is expected, a single number stands for three equal ones, except in `environment` and `sky`.

| Key | Content |
|---|---|
| `gltf` | a glTF 2.0 file with its animation, to which everything else here is added, see [below](#a-gltf-file-in-a-scene) |
| `camera` | `position`, `target`, `up`, `vfov_deg`; thin lens: `aperture` (radius) or `f_stop`, `focus_distance`, `aperture_blades` (0 or 5 to 9); motion blur, see below |
| `environment` | uniform radiance `[r, g, b]` from everywhere |
| `environment_map` | `image` (equirectangular, for example Radiance HDR), `sky` or `gradient`, and `scale`. Added to `environment` |
| `sun` | `direction` (towards it), `angular_diameter_deg` (0.53), `radiance`, `enabled` (1 or 0) |
| `fog` | `density`, `height_falloff`, `base_height`, `scatter_albedo`, `inscatter_radiance`, `anisotropy_g` |
| `textures` | by name: `image` (required), `color_space`: `"srgb"` (default) or `"linear"` for data such as roughness |
| `materials` | by name, see below |
| `meshes` | by name, each with exactly one of `obj`, `primitive` (`"quad"`, `"box"`, `"sphere"`) and `positions`; `size`, `bevel_width` |
| `instances` | list of `mesh` (required), `material`, `transform`, `transform_close`, `name`, `subject` |
| `look` | display settings, by the names of the flags: `tone_map`, `film_stock`, `film_gamut`, `lut`, `exposure_ev`, `grain`, `bloom`, `bloom_threshold`, `halation`, `vignette`, `chromatic_aberration` (`--ca`). Flags win, and the `exposure_ev` of a shot file |

- **motion blur** of the `camera`, `--mode pt` only: `position_end`, `target_end` and `up_end` say where it is one frame
  later; what is left out stays. `shutter_angle` from 0 to 360 is the part of the frame that the shutter is open, 180 for
  film; `shutter_open` and `shutter_close`, from 0 to 1, say the same as shares of the frame. With `--frame` or `--frames`
  the camera track decides about the motion instead of the `_end` keys.
- **sky**: `zenith`, `horizon`, `ground`, `sun_direction`, `sun_glow`, and `overcast` from 0 to 1. The glow has no disc in
  it; add a `sun` in the same direction for that.
- **gradient**: `top` and `bottom`, two colours for a studio backdrop that lights the scene as well. `from_deg` (-90) and
  `to_deg` (90) are the elevations at which the one starts and the other is reached; in between, the colour is linear in the
  height of the direction, the sine of its elevation. A view that is 30 degrees high sees only a quarter of the whole range,
  so set them to -15 and 15 to have both colours in the picture. For one colour, `environment` is enough.
- **sun**: a white surface that faces it reflects its `radiance` times `(angular_diameter_deg / 114.6)^2`. At the default size
  that is 1 / 47,000, so useful values are around 100,000.
- **materials**: `base_color`, `roughness`, `metallic`, `specular`, `ior`, `emission`, `transmission`, `absorption`,
  `opacity`, `alpha_cutoff`. `base_color_tex`, `roughness_tex`, `metallic_tex` and `emission_tex` name textures,
  which multiply the values. Roughness is read from green and metallic from blue, so one combined image serves both. All of the following are zero or neutral by default:
  - `normal_texture` names a normal map (`"color_space": "linear"`, green is up), `normal_strength` scales it.
  - `clearcoat` and `clearcoat_roughness` (0.05): a film of water or lacquer. This, `sheen`, `multiscatter` and `subsurface`
    without `thin` work in both modes, the others of this list in `--mode pt` only, but for `normal_texture` and `camera_visible`.
  - `subsurface` and `subsurface_color` (1): light below the surface. With `"thin": 1` it comes out on the other side, as
    in leaves.
  - `sheen`: the soft rim of cloth and fur. `anisotropy`: highlights stretched along `u`, for hair and brushed metal.
  - `multiscatter`: 1 gives back the light that rough metals lose.
  - `transmission_roughness`: frosted glass. `"thin": 1` on smooth glass is for window panes, which then let the light of
    lamps through without noise. Not for lenses or water.
  - `camera_visible` (true): with `false`, the camera looks through surfaces of this material, while they light the scene,
    cast shadows and show in mirrors and behind glass as before. For lamps in the picture; Metal and CPU.
- **spot** in a material with `emission`: makes its lamps shine unevenly. Its light leaves along the front
  normal of the mesh, which is +y for a `quad`.
  - `beam_angle_deg` and `falloff_angle_deg`: full angles of the cones of full brightness and of any light at all. One
    alone means a hard edge (`beam_angle_deg`) or a soft one from the middle on (`falloff_angle_deg`).
  - `curve`: 2 to 32 factors from 0 to 1, at evenly spaced angles from 0 to 90 degrees off the normal.
  - `gobo`: bars like those of a blind. `period` (required) is the width of a slit and a bar on a wall at distance one,
    `open` (0.5) the share of the slit, `softness` (0) goes to 1, `angle_deg` turns them.
- **meshes** with `positions` also need `indices`, three per triangle, and may have `normals` and `uvs`, one per
  position: `{"positions": [[0,0,0], [1,0,0], [0,1,0]], "uvs": [[0,0], [1,0], [0,1]], "indices": [0,1,2]}`.
- **meshes** may have a `bevel_width`: their hard edges, where faces meet at more than 30 degrees, then become narrow strips
  that start this far from the edge and catch the light like the rounded edges of real things. A millimetre or two is
  enough for furniture, a centimetre for masonry. The width is in the units of the mesh, so a `transform` that stretches
  the mesh stretches the strips as well. Give a `quad` or `box` its `size` (`[x, y, z]`, 1 by default) instead. Edges between
  parts of an OBJ file that have different materials stay sharp.
- **transform**: `scale`, then `rotate_deg` around x, y and z in this order, then `translate`; or `columns`, the four
  columns of the matrix. `transform_close` is the transform at the end of the shutter interval, for motion blur,
  whatever `shutter_angle` is. Matrices are interpolated linearly, so this is for moves and small turns only. An instance
  that its `transform` makes flat or a point, as with a `scale` of 0, is left out.

Images are PNG, JPEG, QOI and Radiance HDR on every platform. macOS reads whatever else its ImageIO does, such as
OpenEXR or TIFF; Linux refuses those. JPEG decoders round differently, so pixels of a JPEG may differ by a few steps of
8 bits between the platforms.

## Checking a scene

```sh
sora-cli --scene-file scene.json --dry-run --strict --lint --check-framing
sora-cli --scene-file scene.json --contact-sheet sheet.png
```

`--lint` adds `"lint": {"ok": true}` to the JSON, or the issues that it found, each with the slot of the mesh.
`--strict` refuses (exit code 4) a scene with vertices that are no numbers, with a file that is missing, or whose
meshes all have no area; everything else is a warning. `--check-framing` adds where the subject is in each frame:
a box in shares of the picture with 0,0 at the bottom left. `--preview` renders one quick image and `--contact-sheet`
six views; `sora-cli spec qa` lists all the rules and codes.

What the subject is, for the framing check and for the views of the sheet, is decided in this order:

1. `--subject hero,sidekick` (or the flag twice): every instance with one of these names, which is its `"name"` here or
   the name of the node or of the mesh that a glTF file draws it with. Names are matched exactly and nodes below a
   named one are not included. A name that nothing has is an error (exit code 2).
2. Without the flag, the instances with `"subject": true`.
3. Without either, a guess: the instances that are neither lamps nor scenery (flat meshes, what surrounds the camera,
   thin slabs that reach behind it). Name the subject in shots of a whole environment.

A subject that is small in the picture by design, as in a wide shot, needs a lower `--min-fill` than the default 0.15.

```json
"instances": [{"mesh": "body", "name": "hero", "subject": true}, {"mesh": "house"}]
```

Ready-made assets come with `scripts/polyhaven.py fetch`, which prints the keys to paste into a scene file.

## A glTF file in a scene

```json
{
  "gltf": { "path": "car.glb", "material_overrides": { "paint": { "base_color": [0.03, 0.2, 0.32], "clearcoat": 1 } } },
  "sun": { "direction": [-0.9, 0.4, 0.25] },
  "fog": { "density": 0.02, "inscatter_radiance": [0.16, 0.12, 0.12] }
}
```

`"gltf": "car.glb"` is the short form. Shapes, skins, morph targets, the animation and, unless the scene file has one, the camera come from
the glTF file; light, air, further objects and the look come from the scene file. Frame `k` shows the time k / 24 s, or
k / `--fps` (`fps` in a shot file), and
`--frame`, `--frames`, `--shutter-angle` and `--shutter-steps` do what they do with `--gltf`.
[examples/evening_drive.json](../examples/evening_drive.json) is a whole one.

- **Materials.** A change in `material_overrides` belongs to all materials of the glTF file that have this name, in every
  frame and while the shutter is open. It takes the keys of `materials` and leaves alone what it does not mention, textures
  included. These multiply the values; `"base_color_tex": null` takes one away. A name that nothing in the file is drawn with
  is an error. An entry of `materials` with the name of a glTF material does the same, and `instances` may use it as well. One
  that neither changes nor is used gives a warning. With an `emission` and a `spot`, a mesh of the file becomes a lamp.
- **Light.** By itself, a glTF file without an emissive surface or a light is lit by a uniform environment of 0.8. A scene file that has
  `sun`, `environment` or `environment_map`, whatever their values, or a lamp among its instances or the changed materials
  gets no such light. `fog` alone does not count.
- **Camera.** With `camera` in the scene file, that of the glTF file is not used at all, nor its animation. `position` and
  `target` are then required. This camera stands still from frame to frame: there is no camera track, and `position_end` and
  the like only blur each frame. Without `camera`, that of the glTF file is used, or one that frames its shapes. To give that
  one a lens or a shutter, use a lens profile, a shot file or flags.

### Extensions

This holds for `--gltf` as well. What a file asks for and does not get is reported as a warning.

- Morph targets, the shape keys of Blender, move positions and normals by their `weights`, animated or not, before the skin
  does its part. Their tangents and colours are not read.
- `KHR_animation_pointer` animates the visibility of nodes and, for `/materials/<i>`, these properties. Other pointers are not
  followed, and a warning names them.
  - `/pbrMetallicRoughness/baseColorFactor`: the base color and, with the `alphaMode` `BLEND` or `MASK`, the opacity. With
    `BLEND` a surface fades, with `MASK` it is there or not. In a file that says `OPAQUE`, or nothing, alpha does nothing.
  - `/emissiveFactor` and `/extensions/KHR_materials_emissive_strength/emissiveStrength`, which are multiplied. A lamp may
    start at zero. If any key makes it shine, the file gets no uniform environment, also while it is dark.

  What `materials` or `material_overrides` say about `base_color`, `opacity` or `emission` replaces the animation of just that.
  While the shutter is open, a material stays as it is in the middle of the interval. `pt` begins a new interval where a
  key without interpolation makes it jump; the fast mode, which has no shutter, shows one of the two, and `--strict` accepts that.
- `KHR_node_visibility` hides a node and those below it. Nodes with a scale of 0 are left out as well. Neither fades with motion blur: what jumps does not blur.
  In the fast mode, noise is higher for a few frames when the first or last thing with textures, glass or the like comes or goes.
- `KHR_materials_clearcoat` becomes `clearcoat` and `clearcoat_roughness`, without its textures.
- `KHR_materials_transmission` becomes `transmission`, with the roughness of the surface as `transmission_roughness` and, as
  the extension means thin sheets, `"thin": 1`, or 0 if `KHR_materials_volume` gives it a thickness. The mesh has to be
  closed: a window made of a single plate is not. A `metallicRoughnessTexture` does not change glass: it has the roughness of
  the factor, and lets light through as if there were no metal in it.
- `KHR_materials_sheen` becomes `sheen`, which is white and has one shape. Its strength is chosen so that it reflects as much
  light as that of the file with its brightness and roughness, at most 1.
- `KHR_texture_transform` moves the texture coordinates of the mesh. All textures of a material share the one of its first.
- `KHR_lights_punctual`: the first directional light becomes the `sun`, 0.53 degrees wide. A point light becomes a ball with a
  radius of 0.02, a spot a square of the same area with the cones of the file, both visible. Lux and candela are taken
  as they are, like the nits of emissive surfaces: 1 cd lights a surface at distance 1 with an irradiance of 1. `range`
  is ignored. Programs that export 683 lumens per watt need a lower `exposure_ev`, by about 9.4 stops.
  A `sun` in the scene file replaces that of the glTF file, animation included.
- `KHR_materials_emissive_strength` and `KHR_materials_ior` do what they say.
- `KHR_materials_unlit` becomes a matte surface without reflections (`roughness` 1, `metallic` and `specular` 0) with the
  base color, its texture and the alpha of the file; everything else of that material is left out. Unlike in a viewer
  without lights, it takes light and shadows of the scene and does not light anything itself. A file without a light of its
  own gets the uniform environment described above and looks close to flat. Vertex colors (`COLOR_0`) are not read.

### From Blender

`blender -b scene.blend --python-exit-code 1 -P scripts/export_blender_to_sora.py -- --out <dir>` writes a glTF file with its
scene file and shot file. Keyframes and drivers of `Alpha` and `Emission Strength` of a Principled BSDF become
`KHR_animation_pointer`, if nothing is connected to these inputs. Of the nodes behind a material, only images come along.

`--bake-procedural` bakes noise, ramps, mixes, bumps, images behind a Mapping node and whatever else is connected to `Base Color`, `Roughness` or `Normal`
with Cycles into square images of `--bake-res` pixels (default 1024) in `<name>_textures/`, and the scene file refers to them.
A mesh without UVs within 0 and 1 gets new ones by Smart UV Project. What such nodes do over time is not baked: the images show
one frame. `<name>.export.json` lists the baked materials under `baked`, and what was left out under `warnings`.

`--export-scene-json` does not take such scenes. `distributed_render.py` renders them with local processes; SSH nodes refuse
them, as all scenes in more than one file.

## OBJ and MTL

Read are `v`, `vt`, `vn`, `f`, `usemtl` and `mtllib`. Faces with more than three corners must be convex. An instance
without a `material` uses those of the file.

| MTL | Material |
|---|---|
| `Kd`, `Ke`, `Ks`, `Ni` | base colour, emission, specular (its largest component), index of refraction |
| `Pr`, `Pm` | roughness, metallic |
| `Ns` | roughness `(2 / (Ns + 2))^(1/4)` |
| `d`, `Tr` | opacity |
| `illum` 4, 6, 7, 9 | glass, tinted by `Tf`; `d` below one then is the part that is not glass |
| `map_Kd`, `map_Ke`, `map_Pr`, `map_Pm` | textures. As the format defines it, they multiply `Kd`, `Ke`, `Pr` and `Pm` |
| `map_d` | holes, with a cutoff at one half |
| `norm` | normal map |
| `map_Bump`, `bump` | grey images are heights, where white is 1% of the width of the image; all others are normal maps |
| `-bm` of these | `normal_strength` |

Other statements are ignored. Other image options such as `-s` are skipped.
