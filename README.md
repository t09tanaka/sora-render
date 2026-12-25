# sora-render

A headless, AI-native path tracer in C++20. No GUI, no Python, no scene DSL: scenes are typed
C++ code, renders are one command, and every run can explain itself in machine-readable JSON.

**Status: v0.1.** Triangles, an opaque PBR material (Lambert + GGX), area lights with NEE + MIS,
instance motion blur, AgX, and a Metal 3 wavefront backend validated against two CPU renderers.

## Build and test

Requires macOS 13+ on a Metal 3 device with ray tracing, CMake 3.24+ and Xcode. There are no
third-party dependencies, and the separately downloaded offline Metal toolchain is not needed.

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## Render

```sh
./build/sora-cli --scene cornell --backend metal --width 1280 --height 720 --spp 64 \
  --out out/cornell.png --diagnostics-json out/cornell.json
```

| Option | Meaning |
|---|---|
| `--scene` | `furnace`, `cornell`, `multilight` (64 area lights) or `moving_shadow` |
| `--backend` | `metal` (default) or `cpu` |
| `--width`, `--height`, `--spp` | default 1280 x 720, 16 samples per pixel |
| `--max-bounces` | scattering events per path, default 8 |
| `--out` | PNG, AgX tone-mapped |
| `--diagnostics-json` | statistics file; the same JSON always goes to stdout |
| `--shot-json` | overrides, see below. Values in this file win over the command line |

Exit codes: `0` success, `1` failure, `2` usage error, `3` rendered, but NaN / Inf samples or
inconsistent ray times were found.

A shot file may contain any subset of these keys; unknown keys are errors.

```json
{
  "camera": { "position": [0, 1, 3.85], "target": [0, 1, 0], "up": [0, 1, 0], "vfov_deg": 38 },
  "exposure_ev": 0.5, "spp": 32, "max_bounces": 8, "seed": 1, "time": 0.0
}
```

### Diagnostics

- `total_ms` is backend setup (including shader compilation) + scene upload + `render_ms`; file
  output is not included.
- `stage_ms.build` is wall-clock time for uploads and acceleration structures. The other Metal
  stages are GPU timestamps, so they include time taken by other processes sharing the GPU. On
  the CPU backend all stages are wall-clock.
- `mrays_per_sec` = (`path_rays` + `shadow_rays`) / `render_ms`.
- `mean_luminance` is linear radiance before tone mapping.
- `vertex_reupload_bytes` counts vertex data sent again for a mesh the backend already had. The
  CLI always applies `evaluate(time)` on top of the uploaded scene, so this is a live measurement.
- NaN / Inf samples are excluded from the image and counted, never clamped away silently.

## Design

```
include/sora/shared/   by-value maths, one source for C++20, Metal and CUDA
src/core/              Scene IR: handles, dirty bits, deltas, snapshots, built-in scenes
src/hal/               backend interface
src/hal/metal/         Metal 3 wavefront path tracer
src/hal/cpu_ref/       Layer A: the same pipeline and headers on the CPU
src/io/, src/cli/      PNG, shot and diagnostics JSON, command line
tests/oracle/          Layer B: independent reference path tracer
```

- **Wavefront.** `RayGen -> Intersect -> Shade -> Shadow -> Accumulate` over SOA path state in
  fixed batches of at most 1,048,576 paths. Larger frames are tiled; small frames trace several
  samples per batch. Random numbers depend only on (seed, pixel, sample, dimension), so neither
  batching nor queue order changes the image.
- **One time per path.** Every ray carries a `path_id`; intersection, shading and shadow rays all
  use `time[path_id]`. Shadow rays also store their `shutter_t`, and the shadow stage counts
  any disagreement.
- **Incremental scenes.** `commit(SceneDelta)` returns an immutable snapshot. A transform-only
  change re-sends no vertex data and rebuilds only the top-level acceleration structure.
- **Two layers of validation.** Layer A shares the maths with the GPU and catches porting and ABI
  errors. Layer B shares nothing: it is written from
  [docs/RENDERING_CONTRACT.md](docs/RENDERING_CONTRACT.md) and catches errors in the shared maths
  itself. A failing comparison writes a difference heatmap next to the test's working directory.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (Japanese) for the full design and roadmap.

### Known limits in v0.1

- Surfaces are opaque: "rough dielectric" means a diffuse base under a dielectric GGX coat.
- GGX is single-scattering, so rough metals lose some energy.
- Editing points rebuilds the mesh's acceleration structure; refitting is planned.
- Transforms have two keys per shutter interval, and matrices are interpolated linearly.
- Lights are picked by power only; `multilight` is the baseline for a future light tree.

## License

Licensed under either of [Apache License 2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT) at your
option. Contributions are dual-licensed in the same way unless stated otherwise.

The AgX display transform is by Troy Sobotka; the polynomial fit follows Benjamin Wrensch's
minimal implementation
(MIT, see [THIRD-PARTY-NOTICES](THIRD-PARTY-NOTICES)).
