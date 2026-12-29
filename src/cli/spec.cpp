#include "cli/spec.hpp"

#include <utility>

namespace sora::cli {

namespace {

// The overview is meant to fit in about 500 tokens. Topics say more; docs/SCENE_FILE.md says everything.
constexpr std::string_view kOverview = R"(sora-cli: ray tracer. Topics: sora-cli spec <scene|camera|film|lighting|motion|qa>
input (one): --scene <furnace|cornell|multilight|moving_shadow|cinema_rain> | --scene-file s.json | --gltf m.glb
output: --out a.png|a.qoi  --out-exr a.exr  --out-hdr a.bin  --diagnostics-json d.json  (diagnostics also on stdout)
render: --mode pt(default)|fast  --width 1280 --height 720  --spp n  --seed n  --max-bounces 8  --backend metal|cuda|cpu
frames: --frame k | --frames n | --frame-range s:n   (--fps 24, names get _0000; fast: --warmup n)
  --check-temporal (spec qa);  many shots in one process: --batch jobs.json (spec motion)
check before rendering: --dry-run  --strict  --lint  --check-framing
look at it: --preview (400x225, quick)  --contact-sheet sheet.png (6 views)
exit: 0 ok, 1 failed, 2 usage, 3 NaN/Inf in image, 4 refused by --strict

scene.json (every key optional, unknown keys are errors, paths relative to the file, +y up, metres):
{"camera":{"position":[0,1.5,6],"target":[0,1,0],"vfov_deg":35},
 "environment":[0.2,0.25,0.3],
 "materials":{"red":{"base_color":[0.6,0.05,0.03],"roughness":0.4},"lamp":{"base_color":0,"emission":[20,18,15]}},
 "meshes":{"floor":{"primitive":"quad"},"ball":{"primitive":"sphere"}},
 "instances":[{"mesh":"floor","transform":{"scale":[20,1,20]}},
   {"mesh":"ball","material":"red","transform":{"translate":[0,1,0],"scale":1}},
   {"mesh":"floor","material":"lamp","transform":{"translate":[0,4,0],"rotate_deg":[180,0,0]}}]}

recipes:
  draft:  sora-cli --scene-file s.json --preview --lint --check-framing --out p.png
  review: sora-cli --scene-file s.json --contact-sheet sheet.png
  final:  sora-cli --scene-file s.json --mode pt --spp 512 --strict --lint --out f.png
  shot:   sora-cli --scene-file s.json --frames 48 --mode fast --warmup 8 --out seq/f.png
          python3 scripts/temporal_qa.py seq --strict
  assets: python3 scripts/polyhaven.py search rock --type models; ... fetch <id> --res 1k --out assets
)";

constexpr std::string_view kScene = R"(scene.json keys: gltf, camera, environment, environment_map, sun, fog, textures, materials, meshes, instances, look
gltf: "file.glb" or {"path":"file.glb","material_overrides":{"<name>":{...}}}; without "camera" the file's camera is used
environment: [r,g,b] uniform radiance.  environment_map: {"image":"sky.hdr"|"sky":{...}
  |"gradient":{"top":[r,g,b],"bottom":[r,g,b],"from_deg":-90,"to_deg":90},"scale":1}  (gradient: studio backdrop, spec lighting)
textures: {"wood":{"image":"wood.jpg","color_space":"srgb"}}  ("linear" for roughness and normal maps)
materials: base_color, roughness, metallic, specular, ior, emission, transmission, absorption, opacity, alpha_cutoff,
  clearcoat, subsurface, sheen, anisotropy, transmission_roughness, thin, multiscatter, spot, camera_visible,
  (fast mode: no anisotropy, transmission_roughness, thin; the rest works in both modes)
  base_color_tex, roughness_tex (green), metallic_tex (blue), emission_tex, normal_texture (green up), normal_strength
meshes: exactly one of "primitive":"quad"|"box"|"sphere", "obj":"m.obj", "positions"+"indices"(+normals, uvs);
  optional size, bevel_width
instances: [{"mesh":name,"material":name,"transform":{"scale","rotate_deg","translate"}|{"columns"},"transform_close",
  "name":"hero","subject":true}]  name/subject pick what --check-framing and --contact-sheet look at (spec qa)
quad lies in xz, front +y; box and sphere: box edge 1, sphere radius 1, at the origin
)";

constexpr std::string_view kCamera = R"(camera (scene.json): position, target, up, vfov_deg
lens: aperture (radius) or f_stop, focus_distance, aperture_blades 0|5..9   (pt only)
flags: --focal-length mm --sensor full_frame|super35|aps_c|mm --f-stop n --focus-distance d --anamorphic 1..4
  --catseye 0..1 --distortion k1 (pt) --breathing 0..1 --handheld 0..4 --lens-profile file.json (examples/lenses)
--shot-json file.json: camera, exposure_ev, spp, seed, time, fps, shutter_angle; wins over flags
)";

constexpr std::string_view kFilm = R"(look (scene.json "look" or flags; never changes the linear image):
  --tone-map agx(default)|film|standard (plain sRGB, clipped: keeps flat and pastel colours)
  --film-stock neutral|vision_500t|vision_250d|bleach_bypass|log  --film-gamut rec709|awg3
  --lut f.cube  --grain 0..1  --bloom 0..1 --bloom-threshold l  --halation 0..1  --vignette 0..1  --ca 0..1
  exposure_ev: in "look" or a shot file
linear outputs: --out-exr (--aov on adds albedo and normal, pt), --out-hdr; denoise: pt --denoise oidn (optional build)
  --sampler sobol(default)|blue-noise|pcg (pt)
)";

constexpr std::string_view kLighting = R"(light: emissive materials, "sun", "environment", "environment_map", "fog"
sun: {"direction":[x,y,z] towards it,"angular_diameter_deg":0.53,"radiance":[1e5,9e4,8e4]} (useful values ~1e5)
emissive lamps: a small quad with emission; front is +y, turn it with rotate_deg. 180 about x points it down
spot (in an emissive material): {"beam_angle_deg","falloff_angle_deg","curve":[..],"gobo":{"period",...}}
lamps out of the picture: "camera_visible":false in the material; they light, cast shadows and show in mirrors and glass
studio backdrop: "environment":[r,g,b], or environment_map gradient: from the bottom colour at elevation from_deg to the
  top one at to_deg; it lights the scene as well. Narrow views see little of it: try from_deg -20, to_deg 20
fog: {"density","height_falloff","base_height","scatter_albedo","inscatter_radiance","anisotropy_g"}
caustics and small lamps in glossy surfaces: --manifold-nee on (pt)
)";

constexpr std::string_view kMotion = R"(animation: glTF nodes, skins, morph targets (shape keys), KHR_node_visibility and camera. --frames n or --frame-range s:n
  materials: KHR_animation_pointer to baseColorFactor (alpha needs alphaMode BLEND or MASK), emissiveFactor, emissiveStrength
  a value given in "materials" or "material_overrides" wins over its animation
  frame k is time k/24 s, or k/fps with --fps 30 or "fps" in a shot file. Scale 0 hides an instance as well
camera moves: camera.position_end/target_end/up_end (pose one frame later); --frame/--frames use the built-in track
motion blur (pt): --shutter-angle 180, --shutter-steps n; instances: transform_close
fast sequences: --mode fast --warmup n, history carries over; parts of a long shot: --frame-range
check the frames: --check-temporal while rendering, or later python3 scripts/temporal_qa.py <dir|video.mp4>
  [--strict] [--freeze-frames 15]; the script reads a directory of PNG or QOI frames
many shots: --batch jobs.json [--strict] [--check-temporal] [--freeze-frames n] [--cache-mib 2048]
  [{"scene_file":"a.json","out":"a/f.qoi","frames":48,"width":1080,"height":1920,"mode":"fast","warmup":8,
    "extra_args":["--shot-json","shot.json"]}]   also: scene, gltf, frame_range, spp, seed
  one process; image files (not those inside a .glb) are decoded and mipmapped once. stdout: {ok,total_ms,cache,
  jobs:[{index,ok,exit_code,ms,error,temporal_qa}]}; a job's full JSON: --diagnostics-json in extra_args.
  every job is parsed before the first renders (exit 2); one that fails does not stop the rest, and the exit
  code is the first failure's. paths are relative to the working directory
)";

constexpr std::string_view kQa = R"(--out-clay f.png|qoi (pt; metal or cpu): grey picture of shapes and camera, without the scene's lights and materials
diagnostics of every frame: clipped_white_pct (R,G,B all >=250), crushed_black_pct (all <=5), 0..100
--lint: JSON "lint": {"ok":true} or {"ok":false,"issues":[{code,fatal,mesh(slot),count}]}
  fatal (--strict exits 4): nonfinite_vertices, missing_texture, missing_file, load_failed, nothing_but_degenerate_meshes
  warnings: degenerate_triangles, extreme_scale (<1e-4 or >1e5), missing_uvs, open_edges (flat meshes may be open),
  flipped_winding, inside_out, normals_against_winding
--check-framing [--safe L,B,R,T (0.05,0.05,0.95,0.95)] [--min-fill 0.15]
  JSON "framing": {"ok","frames":[{frame,ok,bbox:[min_x,min_y,max_x,max_y],fill,clipped_edges,behind_camera,
  near_clipped}]}; 0,0 is the bottom left. --strict exits 4 if a frame fails. Occlusion is not looked at.
  subject: --subject <name>[,<name>] (repeatable): instances with that "name", or glTF node or mesh name (exact; a
  name that nothing has is a usage error). Else those with "subject": true. Else a guess: visible instances that are
  not lamps and not scenery (flat meshes, what surrounds the camera, thin slabs that reach behind it); what is wholly
  behind counts only if nothing is in front; if none remain, flat ones too. The guess takes every other solid object,
  so name the subject in shots of a whole environment (and lower --min-fill if it is small)
--check-temporal [--freeze-frames 15] with --frames/--frame-range: "temporal_qa": {"ok","frames","flicker":
  [{frame,ratio,x,y}],"frozen":[{start,end,length}],"abnormal":[{kind,start,end}],"non_finite":[frame]}; lists
  with nothing in them are left out. --strict exits 4 once all frames are written
--contact-sheet p.png: FRONT LEFT BACK TOP / ISO 45 CAMERA (3x2, --width/--height per cell, default 400x225); views are
  fitted to the subject, and flat walls between a view and the subject are left out of it
--preview: 400x225, fast mode, or pt at 16 spp if the fast mode would leave something out
add --dry-run to check without rendering
)";

constexpr std::pair<std::string_view, std::string_view> kTopics[] = {
    {"", kOverview},   {"scene", kScene},       {"camera", kCamera}, {"film", kFilm},
    {"lighting", kLighting}, {"motion", kMotion}, {"qa", kQa},
};

}  // namespace

std::optional<std::string_view> spec_text(std::string_view topic) {
    for (const auto& [name, text] : kTopics)
        if (name == topic) return text;
    return {};
}

}  // namespace sora::cli
