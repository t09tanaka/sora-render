# sora-render

A headless, AI-native path tracer in C++20. No GUI, no Python, no scene DSL: scenes are typed
C++ code, renders are one command, and every run can explain itself in machine-readable JSON.

**Status: v0.9.** Triangles, a PBR material (Lambert + GGX) with mipmapped textures,
normal maps, bevelled edges, cutouts, clear coats, sheen, anisotropy, light below the surface, smooth and rough glass, area
lights, spots with cones, curves and gobos, environment maps, a sun, fog with shafts of sunlight, caustics of small lights, a thin lens, bloom and halation, skinned glTF animation, continuous motion blur of camera and objects, AgX, and a Metal 3 backend with
two integrators:

- `--mode pt`, the default: a wavefront path tracer that converges to the exact image, validated against two CPU renderers.
- `--mode fast`: ReSTIR DI, adaptive path tracing and a spatiotemporal denoiser. With 1 sample per
  pixel, about 1.1 including the adaptive ones, it passes all quality gates of the
  [benchmark](#benchmark-against-blender-cycles), whose limits come from Blender Cycles at 64 spp
  with OIDN. A frame of 1280 x 720 takes about 8 ms on an M2 Max. Textures,
  cutouts, smooth glass, environment maps, fog, normal maps, the sun, shaped spots, clear coats, sheen and light below the
  surface cost more, but only in scenes that have them. It leaves out anisotropy, leaves that let light through, rough glass, light through thin panes, sunlight scattered in fog, motion blur of the camera and lens distortion,
  and says so; it refuses an aperture.

A CUDA backend for Linux has both integrators for opaque, untextured scenes in clear air. It is experimental:
see [Known limits](#known-limits-in-v08).

## Build and test

Requires macOS 13+ on a Metal 3 device with ray tracing, CMake 3.24+ and Xcode. There are no
third-party dependencies, unless you ask for [OpenImageDenoise](#denoising-openexr-and-the-images-of-the-first-surface).

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Shaders are compiled when the program starts. macOS keeps the result, so only the first start on a machine
takes long: about half a second instead of 40 ms. `cmake -DSORA_PRECOMPILE_SHADERS=ON` compiles them at build
time instead. That needs the offline Metal toolchain, a separate download
(`xcodebuild -downloadComponent MetalToolchain`).

On Linux, `scripts/build_cuda.sh` builds and tests the CUDA backend. It needs the CUDA Toolkit 12+, a C++20
compiler, pkg-config, libpng, libjpeg and json-c. Scene files and image textures are read there as on macOS, see
[docs/SCENE_FILE.md](docs/SCENE_FILE.md), but the CUDA backend draws only some of them; `--backend cpu` draws all that
`--mode pt` can.

## Render

```sh
./build/sora-cli --scene cornell --backend metal --width 1280 --height 720 --spp 64 \
  --out out/cornell.png --diagnostics-json out/cornell.json

# a wet street at night: textures, glass, leaves that let light through, normal maps, wet coats and fog
./build/sora-cli --scene cinema_rain --mode pt --spp 64 --out out/cinema_rain.png
# the same in the fast mode, where no light passes the leaves
./build/sora-cli --scene cinema_rain --mode fast --spp 1 --out out/cinema_rain_fast.png

# a scene of your own
./build/sora-cli --scene-file examples/still_life.json --spp 64 --out out/still_life.png
./build/sora-cli --scene-file examples/sun_and_spots.json --spp 1024 --max-bounces 5 --out out/sun_and_spots.png

# scanned-style materials and bevelled edges, from images that the script paints
python3 examples/make_workshop.py out/workshop
./build/sora-cli --scene-file out/workshop/workshop.json --spp 512 --out out/workshop.png

# a glTF 2.0 file with its camera, textures and animation; Blender scenes become one with scripts/export_blender_to_sora.py
./build/sora-cli --gltf scene.glb --spp 64 --frames 48 --out out/scene.png
# images on Blender's materials, lights, the world and the frame rate need the files that the exporter writes beside it
./build/sora-cli --scene-file scene.scene.json --shot-json scene.sora_shot.json --frames 48 --out out/scene.png
# the exporter keeps keyframes of Alpha and Emission Strength; with --bake-procedural it also bakes noise, ramps, bumps and
# other nodes behind the base colour, roughness and normal into images (off by default; --bake-res is 1024)
blender -b scene.blend --python-exit-code 1 -P scripts/export_blender_to_sora.py -- --out out/scene --bake-procedural

# shafts of sunlight in a dusty room
./build/sora-cli --scene-file examples/sun_shafts.json --spp 512 --out out/sun_shafts.png

# the same kind of file in a scene of your own, with a sun, fog, a spot and other materials
python3 examples/make_night_drive.py out/night_drive.glb
./build/sora-cli --strict --scene-file examples/evening_drive.json --frame 24 --shutter-angle 180 --spp 512 \
  --width 1280 --height 536 --out out/evening_drive.png

# a sequence in the fast mode
./build/sora-cli --scene multilight --mode fast --spp 1 --frames 8 --out out/frame.qoi
```

| Option | Meaning |
|---|---|
| `--scene` | `furnace`, `cornell`, `multilight` (64 area lights), `moving_shadow` or `cinema_rain` |
| `--scene-file` | a JSON scene of your own with OBJ meshes, images and a glTF file, see [docs/SCENE_FILE.md](docs/SCENE_FILE.md) |
| `--gltf` | a `.glb` or `.gltf` file; frame `k` shows the time k / 24 s, or k / `--fps` |
| `--backend` | `metal` (default on macOS), `cuda` (default where it is built) or `cpu` |
| `--mode` | `pt` (default) or `fast`; the latter needs Metal or CUDA and is meant for 1 to 4 spp |
| `--texture-filter` | `on` (default) or `off`: `pt` averages textures over what a sample stands for, less the more samples there are |
| `--texture-filter-spp` | `--spp` by default: blur textures as an image of so many samples does. Set it to the same number to compare images of different `--spp`, which otherwise converge to slightly different ones |
| `--light-tree` | `on` (default) or `off`: `pt` chooses lamps by where they are and which way they face, not by their power alone. The mean of the image is the same, but for [rare cases](docs/RENDERING_CONTRACT.md#24-which-lamp-a-light-sample-takes) |
| `--manifold-nee` | `off` (default) or `on`: `pt` also aims at small lamps and the sun by way of glossy surfaces, see [below](#caustics); Metal and CPU |
| `--adaptive` | `off` (default) or `on`: `pt` takes `--spp` samples only where neighbouring pixels differ, and fewer elsewhere. The mean of every pixel is the same, see [below](#adaptive-sampling); Metal and CPU |
| `--adaptive-min-spp`, `--adaptive-threshold` | with `--adaptive on`: samples that every pixel gets, default 4, and the noise to aim at, default 0.02, or 0.035 with `--denoise oidn` |
| `--temporal` | `off` (default) or `on`: in a sequence, `pt` also counts the light that the frames before have gathered on the same surfaces, see [below](#reuse-of-the-frames-before). Less noise, but with a bias; Metal and CPU |
| `--temporal-first-spp` | with `--temporal on`: samples of the first frame, which has nothing to reuse; default twice `--spp`, or `--spp` with `--adaptive on` |
| `--restir`, `--denoise` | `on` (default) or `off`, parts of the fast mode; `--denoise oidn` is for `pt`, see below |
| `--width`, `--height` | default 1280 x 720 |
| `--spp` | samples per pixel, default 16, or 1 in the `fast` mode, which takes at most 1024 |
| `--max-bounces` | scattering events per path, default 8 |
| `--out` | tone-mapped image (AgX unless `--tone-map` says otherwise), PNG or, if the name ends in `.qoi`, [QOI](https://qoiformat.org) |
| `--out-qoi` | the same image as QOI under any name |
| `--out-hdr` | linear float32 RGB, raw, row 0 at the top (`numpy.fromfile(p, "<f4").reshape(h, w, 3)`) |
| `--tone-map <agx\|film\|standard>` | display transform, default `agx`; `standard` is plain sRGB, clipped at 1, for flat and pastel colours; for `film` see [below](#film-and-cinema-lenses) |
| `--film-stock <name>` | with `--tone-map film`: `neutral` (default), `vision_500t`, `vision_250d`, `bleach_bypass`, `log` |
| `--film-gamut <name>` | with `--film-stock log`: `rec709` (default) or `awg3`, the primaries of the picture that the LUT gets |
| `--lut <file.cube>` | 3D LUT for the tone-mapped image, trilinear; default none |
| `--grain <strength>` | film grain that keeps the mean light, 0 (default) to 1; try 0.1 |
| `--bloom <strength>`, `--halation <strength>` | glow around highlights, and the wide red-orange glow of film; 0 (default) to 1 |
| `--bloom-threshold <l>` | luminance from which both take their light, default 1 |
| `--vignette <strength>`, `--ca <strength>` | cos^4 falloff to the corners, lateral chromatic aberration; 0 (default) to 1 |
| `--aperture <radius>`, `--f-stop <n>` | thin lens for depth of field, as a radius in scene units or as an f-number on the sensor (scene units in metres); `pt` only |
| `--sensor <gate>`, `--focal-length <mm>` | `full_frame` (24 mm high, default), `super35` (14), `aps_c` (15.6) or a height in mm; the focal length decides the view |
| `--lens-profile <file.json>`, `--anamorphic`, `--catseye`, `--distortion`, `--distortion-k2`, `--breathing`, `--handheld` | cinema lens and hand-held camera, see [below](#film-and-cinema-lenses) |
| `--shutter-angle <deg>` | motion blur: how much of a frame the shutter is open, 0 (default) to 360, 180 for film; `pt` only, see [below](#motion-blur) |
| `--shutter-steps <n>` | poses of skinned meshes in that time, 1 to 64, default 8 |
| `--focus-distance <d>` | distance of the sharp plane, default that of the camera target |
| `--aperture-blades <n>` | shape of the bokeh: 0 (default) round, 5 to 9 a polygon |
| `--seed` | sampler seed, default 1 |
| `--sampler` | `sobol` (default), `blue-noise` or `pcg`: `pt` only, see [below](#samplers) |
| `--frame <k>` | frame `k` of the camera track, which goes back and forth without end; uses seed + k |
| `--frames <n>` | frames 0 to n - 1; adds `_0000` and so on to file names |
| `--fps <rate>` | frames per second of the animation, 1 to 1000, default 24; may be a fraction, such as 29.97 |
| `--frame-range <start>:<n>` | the same for `n` frames from `start` on, see [below](#long-sequences-and-several-machines) |
| `--warmup <n>` | `fast` mode: up to `n` frames before the first one are rendered, but not written |
| `--check-temporal`, `--freeze-frames <n>` | look for flashes, frozen runs and broken frames while a sequence is rendered |
| `--batch <jobs.json>`, `--cache-mib <n>` | several shots in one process, see [below](#long-sequences-and-several-machines) |
| `--export-scene-json` | scene, materials and camera track for other renderers |
| `--diagnostics-json` | statistics file; the same JSON always goes to stdout |
| `--profile on` | time every stage (`pt`) or kernel (`fast`), which makes the frame a little slower |
| `--strict` | takes no value. Exits with code 4 before rendering if the mode leaves something out or the memory will not do, see [below](#before-rendering) |
| `--dry-run` | takes no value. Renders nothing and reports the same |
| `--shot-json` | overrides, see below. Values in this file win over the command line |

Bloom, halation, vignetting and chromatic aberration work with Metal and the CPU, not with CUDA, and change only
the displayed image, as LUT and grain do. The lens changes what is rendered, so it shows in every output; the fast
mode and `--export-scene-json` do not have it.

### Samplers

`--sampler` says where `pt` takes its random numbers from. All three are unbiased and the same with every backend.

- `sobol`, the default: Owen-scrambled Sobol points, on their own for every pixel.
- `blue-noise`: Sobol points that neighbouring pixels share out among themselves, so that their errors tend to cancel.
- `pcg`: independent random numbers.

`blue-noise` is for images of very few samples that will be blurred or scaled down. Its noise is as strong as that of
`sobol` in each pixel, and only lies differently. Error of `blue-noise` compared with `sobol`, as RMSE of the displayed
image against 4096 spp, mean of 8 seeds at 320 x 180; negative is better:

| scene | spp | as rendered | blurred (Gaussian, sigma 1.5) | scaled to half size | `--denoise oidn` |
|---|---|---|---|---|---|
| `cornell` | 1 | 0% | -3% | -10% | -10% |
| `cornell` | 2 | 0% | -2% | -6% | -4% |
| `examples/still_life.json` | 1 | 0% | -8% | -23% | +2% |
| `examples/still_life.json` | 2 | 0% | -10% | -21% | +4% |

At 4 and 16 spp no difference could be measured, blurred or denoised, so there is no reason to use it there.

### Adaptive sampling

With `--adaptive on`, `--spp` is the most that a pixel may get, not what all of them do: every pixel starts with a few
samples, and goes on where the pixels around it came out different from each other. Sky, plain walls and lit fog without
much noise stop early. The expected value of every pixel stays the same, as none has a say in its own number of samples;
section 4.1 of the [contract](docs/RENDERING_CONTRACT.md) has the proof.

```sh
./build/sora-cli --gltf scene.glb --spp 16 --adaptive on --denoise oidn --frames 48 --out out/scene.png
```

It is made for images that are denoised afterwards. Three shots of 1080 x 1920 with `--denoise oidn`, against 16 samples
everywhere, whole frames:

| shot | samples per pixel | speed, M6 | speed, M2 Max | PSNR | worst tile |
|---|---|---|---|---|---|
| street at night, lamps in fog | 6.1 | 1.69x | 1.68x | 37.8 to 37.4 dB | -0.7 dB |
| town by day | 11.1 | 1.31x | 1.36x | 39.0 to 38.7 dB | 0.0 dB |
| portrait under a roof by day | 12.2 | 1.18x | 1.20x | 38.7 to 38.6 dB | -0.1 dB |

What does not depend on the samples, the denoiser above all, takes about 0.2 s of every frame here.

`--adaptive-threshold` trades the one for the other. A shot in which noise is spread evenly has little to gain: without a
denoiser, `cinema_rain` needs nearly all of its 16 samples to look the same. A frame that is rendered in many parts of the
shutter interval has few samples in each to choose from. Not with `--sampler blue-noise`, `--mode fast` or the CUDA backend.

### Reuse of the frames before

With `--temporal on`, each frame of a sequence also counts what up to four frames before it gathered on the same surfaces,
wherever things and the camera have moved to since. Unlike all else in this mode that is a filter with a bias: it judges by
the noise whether light has changed, and may be a little late. Section 4.2 of the [contract](docs/RENDERING_CONTRACT.md) says
what it does, so do not render references with it. It is made to go with `--adaptive on` and a denoiser:

```sh
./build/sora-cli --gltf scene.glb --spp 16 --adaptive on --adaptive-threshold 0.04 --temporal on --denoise oidn \
    --frames 48 --out out/scene.png
```

The shots of the table above, again against 16 samples everywhere, without the first frame of each:

| shot | `--adaptive-threshold` | samples per pixel | speed, M6 | PSNR | the same without reuse, at 0.035 |
|---|---|---|---|---|---|
| town by day | 0.04 | 10.0 | 1.37x | 38.9 to 39.1 dB | 1.33x, 38.7 dB |
| portrait under a roof by day | 0.05 | 9.7 | 1.37x | 38.7 to 38.6 dB | 1.18x, 38.6 dB |
| street at night, lamps in fog | 0.035 | 6.1 | 1.50x | 37.8 to 37.5 dB | 1.60x, 37.4 dB |

- It pays off by day, where the threshold may go up to 0.04 or 0.05. Look at fine detail while the camera moves: over 12 frames
  of the town, a few tiles lose more of it than the gates allow. In fog and at night it is hardly worth its time.
- `--spp 8 --temporal on` is 1.7 times as fast as 16 samples, but not as good: 0.4 to 0.6 dB less in these shots, 1.1 dB in
  `cinema_rain`. The samples are better spent where the noise is.
- Mirrors, wet ground and glass reuse nothing while the camera moves, or reflections would smear.
- Frames depend on those before them. A shot that is split up for several machines starts anew in every part.
- It adds about 50 ms to a frame of 1080 x 1920 and 140 bytes of host memory per pixel, 280 MiB there.

### Caustics

Polished metal, coats and glass throw light of the sun and of small lamps onto what is around them. Plain path tracing finds
that light by chance and leaves bright dots that take tens of thousands of samples to fade. With `--manifold-nee on`, paths aim at it:

```sh
./build/sora-cli --scene-file examples/mirror_caustics.json --spp 256 --manifold-nee on --out out/mirror_caustics.png
```

The mean stays the same, and so does every bit of images without the option. It pays off where such light is what is noisy.
It costs time in any scene with glossy surfaces and small lights: 1.4 times as much with a few flat ones, about
20 times in this example, whose ring has long curved triangles. Left out are light
that passes through glass, more than one mirror on the way, mirrors rougher than 0.2, with images or normal maps on them
or in motion, and large lamps; those look as before. See section 2.3 of the
[contract](docs/RENDERING_CONTRACT.md).

### Film and cinema lenses

`--tone-map film` develops the picture instead of AgX: exposure in stops around 18% grey, one S-shaped curve per
layer with a soft shoulder and a crisp toe, interimage crosstalk that pushes colours apart and keeps greys grey,
then the LUT and the grain. Black is 10 stops under middle grey, white 10 stops above. The stocks are **uncalibrated
presets made by eye**, not measurements of any film, and work on Rec. 709 primaries; the names only say which look
they lean towards. `--film-stock log` leaves the curve to you: it writes ARRI LogC (EI 800) for a `--lut` that takes
it. Most of those also expect the primaries of ARRI Wide Gamut 3 and shift the hues of anything else: add
`--film-gamut awg3`. That converts the light just before the curve; rendering stays in Rec. 709, and greys stay as they are.

The camera has a sensor gate, so an f-number gives the depth of field of that format, and a lens profile
([examples/lenses](examples/lenses), also uncalibrated) may set, any key left out: `sensor_height_mm`,
`focal_length_mm`, `f_stop`, `focus_distance`, `aperture_blades`, `anamorphic_squeeze`, `catseye`,
`distortion_k1`, `distortion_k2`, `breathing`, `handheld`. Flags win over the profile, a shot file, whose `camera` takes the same keys, over both.

- `--anamorphic 2` makes out-of-focus points twice as tall as wide. The picture is the desqueezed one: its width
  of view follows from its aspect ratio, so ask for a wide `--width` to get a scope frame.
- `--catseye` turns bokeh towards the edges into lemons. It only shapes it; `--vignette` darkens the corners.
- `--distortion` is Brown-Conrady with radius 1 in the corners, so -0.06 bends the corners by 6%.
- `--breathing 1` narrows the view by `f / (d - f)` when the lens focuses at `d`, as a simple lens does.
- `--handheld 1` adds up to half a degree of slow shake; it depends on the frame number only, not on `--seed`.

Anamorphic bokeh and cat's eye need an aperture, so `pt`. The `fast` mode also leaves distortion out. CUDA builds
have the film transform and the lens, but have not run them on an NVIDIA GPU.

```sh
./build/sora-cli --scene cinema_rain --mode pt --spp 64 --sensor super35 --focal-length 35 --f-stop 2 \
  --focus-distance 6.5 --anamorphic 1.8 --catseye 0.45 --distortion -0.06 --tone-map film --film-stock vision_500t \
  --bloom 0.15 --halation 0.22 --vignette 0.25 --grain 0.08 --out film.png
```

### Motion blur

`--shutter-angle 180` leaves the shutter open for half of every frame, as film cameras do. What blurs then:

- the camera, on its way to its pose in the next frame: the camera track, `--handheld`, the camera of a glTF file, or
  `position_end`, `target_end` and `up_end` of a [scene file](docs/SCENE_FILE.md). Every path sees it at its own time, so
  lamps draw unbroken lines at no extra cost;
- the animation of a glTF file. Turning parts are rendered over a few degrees at a time and stay round. Keys that jump
  (`STEP`), such as cuts between shots, do not blur: each side counts by the time it is seen. Skinned meshes
  blur as `--shutter-steps` poses, each with its share of `--spp`, so give them enough samples.

`transform_close` in a scene file is a move while the shutter is open and works without a shutter angle.

```sh
python3 examples/make_night_drive.py out/night_drive.glb
./build/sora-cli --gltf out/night_drive.glb --frame 24 --shutter-angle 180 --spp 512 --out out/night_drive.png
```

LUT and grain never touch `--out-hdr` or any statistic; together they cost 0.2 ms at 1280 x 720 on an M2
Max. QOI files are about as large as PNG and take about 7 ms to write instead of 45.

Exit codes: `0` success, `1` failure, `2` usage error, `3` rendered, but NaN / Inf samples or
inconsistent ray times were found, `4` refused by `--strict` before rendering.

A shot file may contain any subset of these keys; unknown keys are errors. `camera` also takes `aperture` or
`f_stop`, `focus_distance` and `aperture_blades`; next to it may stand `shutter_angle` and `shutter_steps`. `time` picks an instant in seconds instead of a frame.

```json
{
  "camera": { "position": [0, 1, 3.85], "target": [0, 1, 0], "up": [0, 1, 0], "vfov_deg": 38 },
  "exposure_ev": 0.5, "spp": 32, "max_bounces": 8, "seed": 1, "fps": 30
}
```

### Denoising, OpenEXR and the images of the first surface

```sh
# linear half-float OpenEXR with the layers albedo.R/G/B and normal.X/Y/Z
./build/sora-cli --scene cinema_rain --spp 64 --out-exr beauty.exr --aov on
python3 scripts/denoise_exr_blender.py beauty.exr denoised.exr   # with the OpenImageDenoise of Blender 5+

# or inside sora-cli, before the tone mapping
cmake -B build-oidn -DSORA_ENABLE_OIDN=ON -DCMAKE_PREFIX_PATH=/path/to/oidn && cmake --build build-oidn -j
./build-oidn/sora-cli --scene cinema_rain --spp 64 --denoise oidn --out beauty.png
```

All of this is for `--mode pt`. `--out-exr` writes R, G and B without compression and needs no library; values
above 65504 are clamped. `--out-albedo` and `--out-normal` write the two images on their own, as raw float32 or,
with a name that ends in `.exr`, as EXR. Both are means over the samples of a pixel of what the first hit is:

- albedo: the base colour with its textures. Glass and mirrors are not looked through, so what is seen in them
  has no guide of its own.
- normal: the shading normal in world space, turned towards the viewer. At edges the mean is shorter than 1.
- both are zero where a ray leaves the scene. Without them asked for, images are exactly as before.

`--out-clay` writes a grey picture of the same frame, shaded from the normals by fixed lights, to tell problems of
shapes and camera from those of lights and materials. As the two images above, it needs the Metal or CPU backend. The diagnostics of every frame also say how much of the
displayed image is clipped: `clipped_white_pct` (R, G and B all 250 or more) and `crushed_black_pct` (all 5 or
less), in percent, in both modes.

`--denoise oidn` denoises with both as noisy guides, then tone-maps the result; `--out-hdr` and
`--out-exr` get the denoised linear image. It runs on a GPU where the installed OpenImageDenoise has a device
for it, and else on the CPU; `SORA_OIDN_DEVICE=cpu` keeps it on the CPU, so that it takes no GPU memory beyond
what `SORA_MAX_GPU_MIB` accounts for. In a sequence on the CPU, the next frame renders meanwhile. A build without `SORA_ENABLE_OIDN`, the default, or without
an OpenImageDenoise 2 to be found, refuses the flag.

### Before rendering

The JSON on stdout says what an image lacks and what it takes. `--dry-run` prints that part alone, without rendering.

```sh
./build/sora-cli --dry-run --scene-file examples/sun_and_spots.json --mode fast --width 3840 --height 2160
```

- `dropped_features`: what the scene or the shot asks for and `--mode fast` leaves out, each with a `feature` and a `detail`:
  `anisotropy`, `thin_subsurface`, `rough_glass`, `panes`, `sun_in_fog`, `motion_blur`, `lens_distortion`, `depth_of_field`.
- `memory_estimate`: GPU memory by what it is for (`framebuffer_bytes`, `path_state_bytes`, `fast_state_bytes`,
  `texture_bytes`, `geometry_bytes`, `acceleration_structure_bytes`, `update_bytes`), `total_bytes`, the safety budget in
  `budget_bytes` (`SORA_MAX_GPU_MIB`) and `fits_budget`. It is made of the sizes that are asked for later on and comes within
  a few percent of `peak_gpu_bytes`; for sequences it counts three images, which slow files may need. Metal only, else null.
- `warnings`: what was left out or filled in while the files were read, and an estimate above the budget.

By default all of this is only said, on stderr as well. `--strict` stops with exit code 4 before anything is rendered if
`dropped_features` is not empty or the estimate is above the budget. The JSON then has `"status": "refused"` and names the
reasons in `problems`. Other `warnings`, such as glTF extensions that the loader does not know, do not stop it. Scenes that
another backend refuses altogether still fail with exit code 1.

### Working with an agent

An agent that writes scenes gets what it needs without reading this file:

```sh
./build/sora-cli spec          # flags, the scene file and recipes, in about 500 tokens
./build/sora-cli spec qa       # one topic in detail: scene, camera, film, lighting, motion or qa

# one quick image, 400 x 225; --mode pt on its own if the fast mode would leave something out
./build/sora-cli --scene-file scene.json --preview --out out/preview.png
# front, left, back, top, 45 degrees and the camera, fitted to the subject, in one image
./build/sora-cli --scene-file scene.json --contact-sheet out/sheet.png
# what is wrong with the meshes, and where the subject is in each frame; exit 4 if it is not good enough
./build/sora-cli --scene-file scene.json --dry-run --strict --lint --check-framing --frames 48

# the same as the next command, on the frames as they are rendered: "temporal_qa" in the JSON, exit 4 with --strict
./build/sora-cli --scene-file scene.json --frames 48 --check-temporal --strict --out out/seq/f.qoi
# flashes, frozen runs and blank frames in a finished sequence (PNG or QOI) or video; video needs ffmpeg and ffprobe
python3 scripts/temporal_qa.py out/seq --strict
# CC0 HDRIs, models and textures of Poly Haven, with the snippet of scene.json that uses them
python3 scripts/polyhaven.py search rock --type models
python3 scripts/polyhaven.py fetch <asset_id> --res 1k --out assets
```

`--lint` and `--check-framing` add `lint` and `framing` to the JSON, and nothing else to it. `spec qa` says what
they look at. The framing check does not know what hides what. `--subject <name>` or `"subject": true` on an
instance says what the subject is; without them, floors, walls and other scenery are not taken for it. In the sheet, flat walls between a view and the subject are left out; lamps are not, so a
ceiling light can block the view from above.

### Long sequences and several machines

```sh
# a part of a long sequence, after 8 frames that only build up the history
./build/sora-cli --scene multilight --mode fast --spp 1 --frame-range 128:64 --warmup 8 --out out/frame.qoi

# all of it, on this machine and two others
python3 scripts/distributed_render.py --local 1 --ssh user@node-1 --ssh node-2:/opt/sora/sora-cli \
  --frame-range 0:1024 --out out/frame.qoi --baseline bench/blender_baseline.json \
  -- --scene multilight --mode fast --spp 1
```

Several shots in one process, which decodes and mipmaps each image file only once, however many shots use it:

```sh
cat > jobs.json <<'JSON'
[{"scene_file": "examples/still_life.json", "out": "out/a/f.qoi", "frames": 48, "mode": "fast", "warmup": 8},
 {"scene_file": "examples/sun_shafts.json", "out": "out/b/f.qoi", "frames": 48, "extra_args": ["--spp", "64"]}]
JSON
./build/sora-cli --batch jobs.json --check-temporal --strict
```

`sora-cli spec motion` lists the keys of a job and what comes out. The images are kept in host memory, up to
`--cache-mib` (default 2048); every job still has a renderer of its own, so GPU memory and `SORA_MAX_GPU_MIB` are as
for a single run. Images inside a `.glb` or a data URI are not shared.

The fast mode lives on its history. A sequence that starts without one takes 64 samples per pixel for its first
frame; `--warmup` replaces that frame, wherever the sequence has earlier ones, by cheap ones that nobody sees, 16
samples for the first and the usual number for the rest. After 8 of them, frames are as good as after 98.

`distributed_render.py` cuts the range into chunks of 64 to 256 frames, longer ones for longer ranges, and hands them
to local processes and to other machines; `--chunk-size` sets another length. Each node fetches the next chunk when
it has delivered one. A chunk that fails is tried again, on another node if there is one. Only a node that cannot be reached or does not run `sora-cli` is given up, after two
failures in a row; chunks that fail by themselves, such as those with invalid samples (exit code 3), cost no node.
Nodes need the same build of `sora-cli` and an SSH login without a password. The frames come back through that
connection and get the names that a single process would give them. `--out-hdr`, `--out-exr`, `--out-albedo`,
`--out-normal` and `--out-clay` work as `--out` does, in front of the `--`. Two processes on one GPU (`--local 2`) save a
little, because one renders while the other starts or ends. Naming an SSH node twice saves more, because one sends
its frames while the other renders. A frame of 1280 x 720 is about 0.6 MB as QOI: a network that carries less than
80 MB/s takes longer for it than the GPU.

At the end it reports `effective_ms_per_frame`, the time from the start to the last file in its place per frame,
with everything that chunks cost, and where the time of the nodes went (`--report` writes it all as JSON). `S_c`
is the time that one machine with Blender Cycles needs per frame, divided by it. It is null unless the baseline is
valid and of the same scene, camera and size and no frame is missing; the quotient is then only in
`raw_S_c_unverified`. `complete` and `missing` tell whether all frames are there. The script does not judge the
quality of the frames: `S_c` means something for settings that pass the benchmark below.

### Diagnostics

- `total_ms` is backend setup (including shader compilation) + scene upload + `warmup_ms` + `render_ms`;
  file output is not included. In a sequence, all but `render_ms` count towards the first frame only.
- A frame is made of `sync_ms` (uploads and acceleration structures, wall-clock) and four GPU times:
  `trace_ms`, `restir_ms`, `denoise_ms` and `post_ms` (tone mapping, look). `fixed_ms` is the frame
  without `trace_ms` and `restir_ms`, the part that fewer samples cannot reduce.
- `blas_ms` is the part of `sync_ms` that builds or refits acceleration structures of meshes, as skinned ones need in every
  frame and for every part of the shutter interval. `blas_builds` and `blas_refits` count both.
- `io_ms` is the time spent writing files. A second thread does that while the next frame renders, so
  it is not part of any other number. In a sequence of `--mode pt` that thread also tone-maps,
  checks and, on the CPU, denoises: `denoise_ms`, `post_ms` and `render_ms` still count it, `frame_ms`
  does not, and `sequence_ms` divided by the number of frames says how fast it all was. The report of a sequence also has the number of its `first_frame`, a
  list of `frame_ms`, one of `behind_ms`, one of `io_ms`, and the wall-clock time of it all, warm-up included, in `sequence_ms`.
  `behind_ms` is what that second thread spent on a frame and `frame_ms` leaves out: with `--denoise oidn`, the
  tone mapping of the denoised image and, unless OIDN uses the GPU, the denoising (0 without OIDN): `frame_ms` + `behind_ms` counts every part of a frame once.
- GPU times come from hardware time stamps and include whatever other processes run in between.
- `stage_ms` holds `build` and, with `--profile on` or on the CPU backend, every stage of the path
  tracer or every kernel of the fast mode. `fog_shadow` is the shadow rays that fog sends to lights, which the CPU backend
  counts as part of `medium`.
- `mean_spp` counts what was really taken: the extra samples of the fast mode, and with `--adaptive on` those that pixels
  got on average. `spp` does not.
- `mrays_per_sec` = (`path_rays` + `shadow_rays`) / `render_ms`.
- `mean_luminance` is linear radiance before tone mapping.
- `vertex_reupload_bytes` counts vertex data sent again for a mesh the backend already had. The
  CLI always applies `evaluate(time)` on top of the uploaded scene, so this is a live measurement.
- NaN / Inf samples are excluded from the image and counted, never clamped away silently.

## Benchmark against Blender Cycles

```sh
python3 scripts/bench_vs_blender.py --lock                       # once: golden + Cycles baseline
python3 scripts/bench_vs_blender.py --label my_change --spp 64   # exit 0 only if quality holds
python3 scripts/bench_vs_blender.py --label my_fast --mode fast  # the fast mode at 1 spp
```

Needs numpy, Pillow and Blender (`--blender`, `$BLENDER` or `PATH`). Both renderers draw the same
exported `multilight` scene, 8 frames at 1280 x 720, and both outputs go through the same AgX
code. Every gate must pass against the golden reference, the path tracer at 4096 spp; limits are
relative to Cycles at 64 spp with OIDN unless noted.

| Gate | Limit |
|---|---|
| NaN, Inf, negative radiance, ray time mismatches | none |
| PSNR over all frames / worst frame | -0.5 dB / -1 dB |
| SSIM | -0.015, and at least 0.92 |
| frame-to-frame change of the error, luma and per RGB channel: RMS / worst transition | x 1.15 / x 1.25 |
| relative MSE of linear radiance: mean / worst frame | x 1.25 / x 1.5 |
| mean radiance per RGB channel: sequence / worst frame | within 2% / 3% of the golden |
| bias in each of four brightness bands | + 2 percentage points |
| worst 64 x 64 tile, partial edge tiles included | -1 dB; same tile at most 3 dB worse |
| detail (gradient residual) per tile | same tile at most 2 dB worse |

`speedup_vs_blender` is a number only when `QUALITY_PASS` and `TIMING_VALID` both hold, and null
otherwise; the unchecked quotient is then in `raw_speedup_unverified`. Timing is invalid when other
processes load the machine or frame times jitter (max / median above 1.25). `--lock` refuses such
timings, and any Cycles image that does not line up with the golden, and then leaves the previous
lock untouched. `--allow-contended` locks a baseline that never yields an official speedup. `--lock
--rescore` keeps the golden and the saved Cycles frames and only computes their scores again; its
timings count as unverified as well.

`steady_ms_per_frame` is the mean of all frames but the first and `breakdown_ms` its parts;
`fastest_frame_ms` suffers least from other programs that use the GPU. The first frame of a sequence is
reported apart as `warmup_frame_ms`: in the fast mode it has no history and takes 64 samples per pixel.
`--cli-args='--restir off'` passes more options to the run under test. The comparison sheet shows the
worst frame of the run.

Exit codes: `0` quality holds, `1` a gate failed, `2` the benchmark could not run. Results land in
`bench/` (`history.jsonl`, `runs/<label>/`, `compare_<label>.jpg`).

## Gate of the path tracer against itself

`multilight` has no fog, holes, glass or textures, so a change of the path tracer is also checked on
`cinema_rain`, which has them all. This needs no Blender, only numpy.

```bash
python3 scripts/bench_pt_gate.py --lock                 # once, with the build from before the change
python3 scripts/bench_pt_gate.py --label my_change      # exit 0 only if quality holds
python3 scripts/bench_pt_gate.py --label my_change --baseline-cli old/sora-cli --min-speedup 1.2
```

Both builds have to report `behind_ms`, so neither can be older than this gate. `--lock` renders a golden (8 frames of 360x640 at 1024 spp, about 7 minutes on an M2 Max)
and a baseline at 16 spp, and keeps both under `bench/pt_gate/<scene>/`. The noise of the golden is 1/64
of such a candidate's; raise `--golden-spp` along with `--spp`. A candidate may take fewer samples than
the baseline, not more. A candidate is scored against
the golden with the gates of the Blender benchmark (PSNR, worst frame, `rel_mse`, worst 64x64 tile,
bias by brightness, temporal flicker, NaN / Inf / negative / time-mismatch counts), with the baseline in
the place of Cycles; SSIM only has to stay within 0.015 of the baseline's, as a scene in fog at few
samples is far from the golden whatever renders it, and a band of brightness with less than 0.1% of the
golden's pixels is not judged. The gates of `rel_mse` leave out the worst 0.1% of the pixels: a few
fireflies move the plain value threefold from seed to seed, so it only has to stay within 5 times the
baseline's. Fireflies that add light raise the mean, which the gates of exposure and bias see; a change
that only makes the noise more uneven, in less than 0.1% of the pixels, can pass. Speed is measured in renders of their own with
`--profile off`. With `--baseline-cli` the two builds take turns (`--rounds`, default 3), without it
the candidate is compared with the time that was locked. Either way the other side renders at the samples of
the lock, so a candidate with fewer samples is faster by what they save too. It decides the exit code only with
`--min-speedup`. Decide on speed with `--baseline-cli`: the time that was locked moves with whatever
else runs on the machine (the same build measured 1.0x to 1.3x against it). On a busy machine that is exit 2 unless `--allow-contended`. Exit codes are as above.
`--scene-file` gates a scene of your own; the files that it refers to are not checked for changes.

A shot of your own usually needs more than the scene file. These are given while locking and kept with
the lock, so that every later run uses them: `--shot-args` (optics and motion only, such as
`--shutter-angle`, `--f-stop`, `--focus-distance`, `--sensor`, `--fps`), `--first-frame` (a part of a longer
sequence) and `--denoise oidn` (every render but the golden; needs a build with `SORA_ENABLE_OIDN`).
`--golden-cli` renders the golden with another build than the one that locks the baseline. `--lock --force`
keeps those that are not given again.

```bash
python3 scripts/bench_pt_gate.py --scene-file shot/scene.json --cli old/sora-cli --golden-cli build/sora-cli \
    --shot-args='--shutter-angle 180 --f-stop 2.8' --first-frame 48 --denoise oidn --lock
python3 scripts/bench_pt_gate.py --scene-file shot/scene.json --label spp8 --spp 8 --rounds 5 \
    --current-cli build/sora-cli --baseline-cli old/sora-cli
```

`--current-cli` adds a second reference: that build at the samples of the lock, against the same golden.
The candidate then also has to keep `temporal_flicker` within 1.15 times and `worst_tile_psnr_db` within
1 dB of it. The verdicts against the lock and against the current build are reported apart
(`PASS_vs_locked`, `PASS_vs_current`), and `QUALITY_PASS` needs both. A lock of a scene file is named after
its directory and file plus a part that tells paths apart (`--name` chooses another), so shots that are all
called `scene.json` do not overwrite each other. `--min-speedup` is judged against the lock or
`--baseline-cli`, not against `--current-cli`.

## Design

```
include/sora/shared/   by-value maths, one source for C++20, Metal and CUDA
src/core/              Scene IR: handles, dirty bits, deltas, snapshots, built-in scenes
src/hal/               backend interface, film look on the CPU
src/hal/metal/         Metal 3: wavefront.metal and manifold.metal (path tracer), fast_*.metal (fast mode), present.metal
src/hal/cuda/          CUDA: BVH, path tracer and fast mode
src/hal/cpu_ref/       Layer A: the path tracer with the same pipeline and headers on the CPU
src/io/, src/cli/      PNG, QOI, .cube, shot and diagnostics JSON, frame writer, command line
tests/oracle/          Layer B: independent reference path tracer
```

- **Wavefront.** `RayGen -> Intersect -> Medium -> Shade -> Shadow -> Accumulate` over SOA path state in
  fixed batches of at most 1,048,576 paths. Larger frames are tiled; small frames trace several
  samples per batch. Random numbers depend only on (seed, pixel, sample, dimension), so neither
  batching nor queue order changes the image. Eight batches share one compute encoder, separated by
  buffer barriers, and queues are filled in two steps, per threadgroup and then globally.
- **One time per path.** Every ray carries a `path_id`; intersection, shading and shadow rays all
  use `time[path_id]`. Shadow rays also store their `shutter_t`, and the shadow stage counts
  any disagreement.
- **Incremental scenes.** `commit(SceneDelta)` returns an immutable snapshot. A transform-only
  change re-sends no vertex data and rebuilds only the top-level acceleration structure; a
  camera-only change rebuilds nothing.
- **Two layers of validation.** Layer A shares the maths with the GPU and catches porting and ABI
  errors. Layer B shares nothing: it is written from
  [docs/RENDERING_CONTRACT.md](docs/RENDERING_CONTRACT.md) and catches errors in the shared maths
  itself. A failing comparison writes a difference heatmap next to the test's working directory.

### The fast mode

1. **G-buffer.** One primary ray through each pixel centre: position, normals, material, motion vector.
2. **ReSTIR DI.** 16 light candidates per pixel from an alias table, merged with a reservoir of the previous
   frame, up to 20 candidates' worth. That comes from another pixel on the same surface, 6 to 8 pixels away: closer
   ones would share noise that the filter cannot remove. If a material or the shape of a light has changed, or a light
   moves within the shutter, there is no merging: this stage is unbiased, and tested to be, even while lights change.
3. **Paths.** Indirect light is path traced as in `pt`, but where the history is good, only a part of the diffuse
   rays, each with a larger weight. Paths that reach something the previous frame shows take the diffuse light from
   there, unless it has just changed. Pixels that the previous frame left noisy get extra samples, 0.3 on average.
4. **Denoiser.** Diffuse and specular light are separated from the albedo and accumulated along motion
   vectors; reflections follow their mirror image instead of the surface. Samples form two independent
   chains whose difference measures the noise; with one sample per frame they take turns. Four a-trous passes
   follow, which know how much noise neighbours already have in common.
5. **Changes.** After a change of the scene, new samples are compared with the history, and the light samples of
   the previous frame are taken a second time, which shows a change without any noise. History that does not fit is
   dropped or shortened. That is what keeps moving shadows and switched lights free of ghosts.
6. **Edges.** Pixels that show several surfaces are resolved by 8 more primary rays, which take their light from
   the denoised pixels around. The outlines of lights are not sampled at all: their triangles are clipped to the
   pixel, which gives the exact area. Only where something hides a part of a light, or where it reflects light as
   well, 64 rays decide.

Because light is computed at pixel centres, `--denoise off` is not quite the image of `pt`: pixels that
hold an edge or a small highlight differ, by up to 0.8% of the mean at 96 x 54 and by less than 0.05% at
960 x 540. `tests/test_fast.cpp` therefore tests the light transport against `pt` on a view without
edges, reuse against no reuse on the built-in scenes, and the denoised brightness against `pt` on all of
them; `tests/test_fast_changes.cpp` does so for lights that move, turn, overlap or reflect. To render
sequences through the API, set `RenderConfig::continues` for every frame that follows the one rendered
before, and `hidden` for frames that only build up a history.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (Japanese) for the full design and roadmap.

### Known limits in v0.9

- Light below a thick surface is an approximation that does not move sideways, and rough glass is single-scattering.
- The CUDA fast mode has been rewritten since the backend last ran on an NVIDIA GPU (an L4). Since then its kernels
  have been checked for syntax and run on a CPU only, so their speed is not known. The backend
  refuses textures, cutouts, glass, environment maps, fog, layered materials, a sun and spots.
- The fast mode draws scenes with anisotropy, thin sheets that let light through, rough glass or
  thin panes without them, see section 8 of the [contract](docs/RENDERING_CONTRACT.md).
- Light of the sun or a small lamp that reaches a matte surface by way of a shiny one is found by chance only, and shows as
  bright specks at low spp, unless `--manifold-nee on` looks for it, in `--mode pt` with Metal or on the CPU. That finds
  one reflection, not what glass refracts, and takes longer. Fog scatters light of the sun in `--mode pt` only, and only if it thins out with height (`height_falloff`).
- On Linux, images are PNG, JPEG, QOI or Radiance HDR.
- The glTF loader ignores occlusion maps, reads no
  `TANGENT` and no `ior` of 0, textures always repeat, and all textures of a material share one `KHR_texture_transform`;
  it says so where it matters. For what becomes of the extensions, see [docs/SCENE_FILE.md](docs/SCENE_FILE.md#extensions).
- Bumps that are smaller than what a sample stands for turn into roughness, which is only about as wide as what they really
  do. With many samples the difference goes away; `--texture-filter off` shows the plain image.
- GGX is single-scattering by default, so rough metals lose some energy; `multiscatter` gives it back.
- In the fast mode a smooth coat shows as much grain at 1 spp as any other polished surface, about three times that of a
  matte one. Where `subsurface_color` differs from `base_color`, the hue is right on average over the light, not for each lamp.
- Only the Metal backend refits the acceleration structure of a mesh whose points move; the others rebuild it.
- Transforms have two keys per shutter interval, and matrices are interpolated linearly. Animated files are rendered in
  parts instead, so that wheels stay round; `transform_close` in a scene file is not.
- Skinned meshes blur as `--shutter-steps` still poses. The fast mode and CUDA have no motion blur of the camera.
- In the fast mode, light candidates are drawn by power, not by distance. Resampling makes up for it with the 64 lights
  of `multilight`; scenes with thousands will need the light tree of `pt`.
- The fast mode has a filter and is therefore biased: brightness stays within about 1% of `pt` in the tests,
  noise and sub-pixel detail do not. It takes about 0.6 KB of GPU memory per pixel at 1 spp, which makes
  0.5 GiB at 1280 x 720 and 4.7 GiB at 4K (6.4 GiB at 2 spp), and it does not split large frames into tiles.
- The benchmark passes with its own seed. With others, the worst tile may miss its limit: 1 of 12 did.
- The benchmark moves only the camera. In a sequence where something else changes in every frame, looking for
  what has changed takes about 2.5 ms more. Such frames miss the limit for the worst tile now and then: 3 of 36
  runs did. Light that something suddenly blocks in the middle of such motion fades over a few frames.
- On the benchmark scene, denoised frames score the same with `--restir off`: adaptive sampling and
  the denoiser do the work there. Without the denoiser, reuse is worth 0.7 dB at 1 spp.
- Unless the subject is named, `--check-framing` takes every solid object in front of the camera for it, props at the
  edge of the picture included. Shots of an environment, such as `cinema_rain` or `evening_drive`, then fail it, and
  `--strict` refuses them: name the subject with `--subject` or `"subject": true`. The built-in scenes have no names.
- `distributed_render.py` has been tested with one other machine so far, not with a larger cluster. `sora-cli`
  starts anew for every chunk, which costs about 40 ms.

## License

Licensed under either of [Apache License 2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT) at your
option. Contributions are dual-licensed in the same way unless stated otherwise.

The AgX display transform is by Troy Sobotka; the polynomial fit follows Benjamin Wrensch's
minimal implementation
(MIT, see [THIRD-PARTY-NOTICES](THIRD-PARTY-NOTICES)).
