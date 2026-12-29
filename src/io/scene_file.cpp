// Scene files: JSON that names meshes, textures and materials and places them. Format: docs/SCENE_FILE.md.
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <utility>

#include "core/bevel.hpp"
#include "core/builtin_scenes.hpp"
#include "core/scene_builder.hpp"
#include "io/io.hpp"
#include "core/asset_cache.hpp"
#include "io/json_object.hpp"
#include "io/obj.hpp"
#include "io/scene_file.hpp"

namespace sora::io {

namespace {

using namespace scene;

template <class T>
void assign(T& target, const std::optional<T>& value) {
    if (value) target = *value;
}

// Height that white stands for in a bump map, as a share of the width of the image. The format does not say.
constexpr float kBumpHeight = 0.01f;

class Reader {
public:
    explicit Reader(const std::string& path) : directory_(std::filesystem::path(path).parent_path()) {}

    SceneFile load(JsonObject root) {
        SceneFile file;
        auto camera = root.object("camera");
        // First, so that everything else may add to it or change it.
        std::optional<JsonObject> overrides;
        if (root.is_string("gltf")) {
            gltf_ = add_gltf(builder_, resolve(*root.string("gltf")), camera.has_value());
        } else if (auto o = root.object("gltf")) {
            const auto path = o->string("path");
            if (!path) o->fail("path", "is missing");
            overrides = o->object("material_overrides");
            o->finish();
            gltf_ = add_gltf(builder_, resolve(*path), camera.has_value());
        }
        file.own_camera = camera.has_value() || !gltf_.data;
        if (camera) read_camera(*camera);
        bool lit = assign_environment(root);
        if (auto fog = root.object("fog")) read_fog(*fog);
        if (auto sun = root.object("sun")) {
            read_sun(*sun);
            lit = true;
            if (gltf_.data) gltf_.data->sun_node.reset();  // whose animation would bring that of the glTF file back
        }
        if (auto look = root.object("look")) file.look = read_look(*look);
        each(root, "textures", [&](const std::string& name, JsonObject& o) { read_texture(name, o); });
        each(root, "materials", [&](const std::string& name, JsonObject& o) { read_material(name, o); });
        if (overrides) read_overrides(*overrides);
        each(root, "meshes", [&](const std::string& name, JsonObject& o) { read_mesh(name, o); });
        for (JsonObject& o : root.objects("instances")) read_instance(o, file);
        root.finish();
        if (!gltf_.data) {
            file.scene.program = builder_.finish();
            return file;
        }
        file.scene.program = builder_.finish(gltf_animation(gltf_.data));
        file.scene.data = gltf_.data;
        file.warnings = gltf_.data->warnings;
        for (const auto& [name, handle] : materials_)
            if (!used_materials_.contains(name))
                file.warnings.push_back("the material \"" + name + "\" changes nothing: no instance has it, and the glTF file "
                                        "draws nothing with a material of that name");
        // Whoever says how the scene is lit gets no other light.
        if (!lit && !gltf_.data->sun_node && !gltf_.data->lamps_change()) light_if_dark(file.scene.program.session, file.warnings);
        return file;
    }

private:
    // Without a name for a part, it is drawn with the default material.
    struct Part {
        Handle<Mesh> mesh;
        std::optional<Handle<MaterialDesc>> material;
    };

    template <class Read>
    static void each(JsonObject& root, const std::string& key, Read read) {
        auto group = root.object(key);
        if (!group) return;
        for (const std::string& name : group->keys()) {
            std::optional<JsonObject> item = group->object(name);
            if (!item) group->fail(name, "cannot be read");
            read(name, *item);
            item->finish();
        }
    }

    std::string resolve(const std::string& file) const { return (directory_ / file).string(); }

    std::uint32_t texture(const std::string& path, bool srgb) {
        const auto [it, inserted] = images_.try_emplace({path, srgb}, 0u);
        if (inserted)
            it->second = builder_.share_texture(cached_image(path, srgb ? "srgb" : "linear",
                                                             [&] { return compact(load_image(path, srgb)); }));
        return it->second;
    }

    // The format says that these are heights, but many programs write normal maps instead, which are never grey.
    std::uint32_t bump_texture(const std::string& path) {
        const auto [it, inserted] = bumps_.try_emplace(path, 0u);
        if (!inserted) return it->second;
        const auto load = [&] {
            TextureDesc image = load_image(path, false);
            const std::vector<Texel> values = texels(image);
            const bool heights = std::all_of(values.begin(), values.end(), [](const Texel& t) {
                return t.color.x == t.color.y && t.color.y == t.color.z;
            });
            if (heights) image = normals_from_height(image, kBumpHeight * static_cast<float>(image.width));
            return image;
        };
        return it->second = builder_.share_texture(cached_image(path, "bump", load));
    }

    void read_camera(JsonObject& o) {
        Camera c;
        assign(c.position, o.triple("position"));
        assign(c.target, o.triple("target"));
        assign(c.up, o.triple("up"));
        // Half a camera would silently be completed by defaults that have nothing to do with the file.
        for (const char* key : {"position", "target"})
            if (gltf_.data && !o.triple(key))
                o.fail(key, "is missing: beside \"gltf\", \"camera\" stands for the camera of that file altogether. Leave "
                            "\"camera\" out to keep that one, and set its lens and shutter with a lens profile or flags");
        const auto position_end = o.triple("position_end"), target_end = o.triple("target_end"), up_end = o.triple("up_end");
        if (position_end || target_end || up_end)
            c.end = CameraPose{position_end.value_or(c.position), target_end.value_or(c.target), up_end.value_or(c.up)};
        const auto angle = o.number("shutter_angle"), open = o.number("shutter_open"), close = o.number("shutter_close");
        if (angle && (open || close)) o.fail("shutter_angle", "excludes shutter_open and shutter_close");
        if (angle && !(*angle >= 0.0f && *angle <= 360.0f)) o.fail("shutter_angle", "must be from 0 to 360");
        if (angle) c.shutter_close = *angle / 360.0f;
        assign(c.shutter_open, open);
        assign(c.shutter_close, close);
        if (!(c.shutter_open >= 0.0f && c.shutter_open <= c.shutter_close && c.shutter_close <= 1.0f))
            o.fail("shutter_close", "must be from shutter_open to 1, and shutter_open not below 0");
        assign(c.vfov_deg, o.number("vfov_deg"));
        if (!(c.vfov_deg > 0.0f && c.vfov_deg < 180.0f)) o.fail("vfov_deg", "must be between 0 and 180");
        const auto aperture = o.number("aperture"), f_stop = o.number("f_stop");
        if (aperture && f_stop) o.fail("f_stop", "and aperture exclude each other");
        if (f_stop && !(*f_stop > 0.0f)) o.fail("f_stop", "must be positive");
        assign(c.aperture_radius, aperture);
        assign(c.f_stop, f_stop);
        assign(c.focus_distance, o.number("focus_distance"));
        assign(c.aperture_blades, o.integer("aperture_blades"));
        o.finish();
        builder_.delta.set_camera(c);
    }

    // Does the file say anything about it?
    bool assign_environment(JsonObject& root) {
        const auto radiance = root.triple("environment");
        if (radiance) builder_.delta.set_environment(*radiance);
        auto o = root.object("environment_map");
        if (!o) return radiance.has_value();
        const auto image = o->string("image");
        auto sky = o->object("sky"), gradient = o->object("gradient");
        if (image.has_value() + sky.has_value() + gradient.has_value() != 1)
            o->fail("image", "or \"sky\" or \"gradient\" is needed, and only one of them");
        const std::optional<Vec3> scale = o->scale("scale");
        const auto scaled = [&scale](TextureDesc map) {
            if (!scale) return map;
            TextureDesc out{map.width, map.height, {}, {}};
            for (const Texel& t : texels(map)) {
                const Vec3 c = t.color * *scale;
                out.linear.insert(out.linear.end(), {c.x, c.y, c.z, t.alpha});
            }
            return out;
        };
        std::shared_ptr<const TextureDesc> map;
        if (image) {
            const std::string path = resolve(*image);
            char variant[96] = "environment";
            if (scale) std::snprintf(variant, sizeof variant, "environment %a %a %a", scale->x, scale->y, scale->z);
            map = cached_image(path, variant, [&] { return scaled(load_image(path, true)); });
        } else if (gradient) {
            GradientDesc d;
            for (const char* key : {"top", "bottom"}) {
                const auto color = gradient->scale(key);
                if (!color) gradient->fail(key, "is missing");
                (key[0] == 't' ? d.top : d.bottom) = *color;
            }
            assign(d.from_deg, gradient->number("from_deg"));
            assign(d.to_deg, gradient->number("to_deg"));
            if (!(d.from_deg >= -90.0f && d.from_deg < d.to_deg && d.to_deg <= 90.0f))
                gradient->fail("from_deg", "must be below to_deg, and both from -90 to 90");
            gradient->finish();
            map = std::make_shared<const TextureDesc>(scaled(make_gradient(d)));
        } else {
            SkyDesc d;
            assign(d.zenith, sky->triple("zenith"));
            assign(d.horizon, sky->triple("horizon"));
            assign(d.ground, sky->triple("ground"));
            assign(d.sun_direction, sky->triple("sun_direction"));
            assign(d.sun_glow, sky->triple("sun_glow"));
            assign(d.overcast, sky->number("overcast"));
            sky->finish();
            map = std::make_shared<const TextureDesc>(scaled(make_sky(d)));
        }
        o->finish();
        builder_.delta.share_environment_map(std::move(map));
        return true;
    }

    LookSettings read_look(JsonObject& o) {
        LookSettings l;
        l.tone_map = o.string("tone_map");
        if (l.tone_map && *l.tone_map != "agx" && *l.tone_map != "film" && *l.tone_map != "standard")
            o.fail("tone_map", "must be \"agx\", \"film\" or \"standard\"");
        l.film_stock = o.string("film_stock");
        if (l.film_stock && l.tone_map != "film") o.fail("film_stock", "needs \"tone_map\": \"film\"");
        if (l.film_stock && !film_stock(*l.film_stock)) o.fail("film_stock", "is unknown: " + *l.film_stock);
        l.film_gamut = o.string("film_gamut");
        if (l.film_gamut && *l.film_gamut != "rec709" && *l.film_gamut != "awg3")
            o.fail("film_gamut", "must be \"rec709\" or \"awg3\"");
        if (l.film_gamut && l.film_stock != "log") o.fail("film_gamut", "needs \"film_stock\": \"log\"");
        if (const auto lut = o.string("lut")) l.lut = resolve(*lut);
        l.exposure_ev = o.number("exposure_ev");
        l.bloom_threshold = o.number("bloom_threshold");
        if (l.bloom_threshold && !(*l.bloom_threshold >= 0.0f)) o.fail("bloom_threshold", "must not be negative");
        const auto strength = [&](const char* key) {
            const auto value = o.number(key);
            if (value && !(*value >= 0.0f && *value <= 1.0f)) o.fail(key, "must be from 0 to 1");
            return value;
        };
        l.grain = strength("grain");
        l.bloom = strength("bloom");
        l.halation = strength("halation");
        l.vignette = strength("vignette");
        l.chromatic_aberration = strength("chromatic_aberration");
        o.finish();
        return l;
    }

    void read_fog(JsonObject& o) {
        FogDesc f{};
        f.scatter_albedo = vec3(1.0f);
        assign(f.density, o.number("density"));
        assign(f.height_falloff, o.number("height_falloff"));
        assign(f.base_height, o.number("base_height"));
        assign(f.scatter_albedo, o.scale("scatter_albedo"));
        assign(f.inscatter_radiance, o.scale("inscatter_radiance"));
        assign(f.anisotropy_g, o.number("anisotropy_g"));
        o.finish();
        builder_.delta.set_fog(f);
    }

    void read_sun(JsonObject& o) {
        SunDesc s;
        assign(s.direction, o.triple("direction"));
        assign(s.angular_diameter_deg, o.number("angular_diameter_deg"));
        assign(s.radiance, o.scale("radiance"));
        if (const auto enabled = o.integer("enabled")) {
            if (*enabled > 1u) o.fail("enabled", "must be 0 or 1");
            s.enabled = *enabled == 1u;
        }
        o.finish();
        builder_.delta.set_sun(s);
    }

    static SpotDesc read_spot(JsonObject& o) {
        SpotDesc s;
        // The outer cone alone means a soft edge from the middle on, the inner one alone a hard edge.
        const auto beam = o.number("beam_angle_deg"), falloff = o.number("falloff_angle_deg");
        if (beam || falloff) {
            s.beam_angle_deg = beam.value_or(0.0f);
            s.falloff_angle_deg = falloff.value_or(s.beam_angle_deg);
        }
        s.curve = o.numbers("curve");
        if (auto gobo = o.object("gobo")) {
            const auto period = gobo->number("period");
            if (!period) gobo->fail("period", "is missing");
            s.gobo_period = *period;
            assign(s.gobo_open, gobo->number("open"));
            assign(s.gobo_softness, gobo->number("softness"));
            assign(s.gobo_angle_deg, gobo->number("angle_deg"));
            gobo->finish();
        }
        o.finish();
        return s;
    }

    void read_texture(const std::string& name, JsonObject& o) {
        const auto image = o.string("image");
        if (!image) o.fail("image", "is missing");
        const std::string space = o.string("color_space").value_or("srgb");
        if (space != "srgb" && space != "linear") o.fail("color_space", "must be \"srgb\" or \"linear\"");
        textures_[name] = texture(resolve(*image), space == "srgb");
    }

    // A name that the glTF file draws with stands for its material there, which keeps what the scene file does not mention.
    void read_material(const std::string& name, JsonObject& o) {
        if (change_gltf_material(name, o)) return;
        const Surface s = read_surface(o, make_material(vec3(0.8f)));
        const auto handle = builder_.material(s.values);
        set_extras(handle, s);
        materials_.insert({name, handle});
    }

    void read_overrides(JsonObject& overrides) {
        for (const std::string& name : overrides.keys()) {
            auto o = overrides.object(name);
            if (!o) overrides.fail(name, "must be an object");
            if (materials_.contains(name)) overrides.fail(name, "is changed by \"materials\" as well");
            if (!change_gltf_material(name, *o)) {
                std::string known;
                for (const GltfMaterialSlot& m : gltf_.materials)
                    if (!m.name.empty()) known += (known.empty() ? "" : ", ") + m.name;
                overrides.fail(name, "names no material that the glTF file draws with; its names are: " +
                                         (known.empty() ? "none" : known));
            }
            o->finish();
        }
    }

    // Changes all materials of the glTF file that have this name, if there are any. Its animation edits nothing but what it has
    // keys for, so this holds in every frame and in every part of the shutter interval.
    bool change_gltf_material(const std::string& name, JsonObject& o) {
        for (const GltfMaterialSlot& m : gltf_.materials) {
            if (name.empty() || m.name != name) continue;
            GltfMaterialTracks* tracks = nullptr;
            for (GltfMaterialTracks& t : gltf_.data->materials)
                if (t.handle == m.handle) tracks = &t;
            const Surface s = read_surface(o, m.values, tracks && tracks->changes().emission);
            if (tracks) {  // what is said here holds in every frame
                tracks->base_color = tracks->base_color && !o.has("base_color");
                tracks->opacity = tracks->opacity && !o.has("opacity");
                tracks->emission = tracks->emission && !o.has("emission");
                builder_.delta.expect_changes(m.handle, tracks->changes());
            }
            builder_.delta.set_material(m.handle, s.values);
            set_extras(m.handle, s);
            materials_.insert({name, m.handle});
            used_materials_.insert(name);
        }
        return materials_.contains(name);
    }

    // A material and what a scene keeps beside it.
    struct Surface {
        MaterialDesc values;
        std::optional<SpotDesc> spot;
        std::optional<bool> camera_visible;
    };
    void set_extras(Handle<MaterialDesc> handle, const Surface& s) {
        if (s.spot) builder_.delta.set_spot(handle, *s.spot);
        if (s.camera_visible) builder_.delta.set_camera_visible(handle, *s.camera_visible);
    }

    // `shines_later` tells that an animation gives it an emission.
    Surface read_surface(JsonObject& o, MaterialDesc m, bool shines_later = false) {
        assign(m.base_color, o.scale("base_color"));
        assign(m.roughness, o.number("roughness"));
        assign(m.metallic, o.number("metallic"));
        assign(m.specular, o.number("specular"));
        assign(m.ior, o.number("ior"));
        assign(m.emission, o.scale("emission"));
        assign(m.transmission, o.number("transmission"));
        assign(m.absorption, o.scale("absorption"));
        assign(m.opacity, o.number("opacity"));
        assign(m.alpha_cutoff, o.number("alpha_cutoff"));
        assign(m.normal_strength, o.number("normal_strength"));
        assign(m.clearcoat, o.number("clearcoat"));
        assign(m.clearcoat_roughness, o.number("clearcoat_roughness"));
        assign(m.subsurface, o.number("subsurface"));
        assign(m.subsurface_color, o.scale("subsurface_color"));
        assign(m.sheen, o.number("sheen"));
        assign(m.anisotropy, o.number("anisotropy"));
        assign(m.multiscatter, o.number("multiscatter"));
        assign(m.transmission_roughness, o.number("transmission_roughness"));
        assign(m.thin, o.integer("thin"));
        const auto reference = [&](const std::string& key, std::uint32_t& target) {
            if (o.null(key)) {  // without the texture that a glTF file has there
                target = kNoTexture;
                return;
            }
            const auto texture_name = o.string(key);
            if (!texture_name) return;
            const auto it = textures_.find(*texture_name);
            if (it == textures_.end()) o.fail(key, "names no texture: " + *texture_name);
            target = it->second;
        };
        reference("base_color_tex", m.base_color_tex);
        reference("roughness_tex", m.roughness_tex);
        reference("metallic_tex", m.metallic_tex);
        reference("emission_tex", m.emission_tex);
        reference("normal_texture", m.normal_tex);
        auto spot = o.object("spot");
        if (spot && is_black(m.emission) && !(shines_later && !o.has("emission"))) o.fail("spot", "needs an emission");
        return {m, spot ? std::optional(read_spot(*spot)) : std::nullopt, o.boolean("camera_visible")};
    }

    Handle<MaterialDesc> obj_material(const ObjMaterial& source) {
        MaterialDesc m = source.values;
        if (!source.roughness_map.empty()) m.roughness_tex = texture(source.roughness_map, false);
        if (!source.metallic_map.empty()) m.metallic_tex = texture(source.metallic_map, false);
        if (!source.emission_map.empty()) m.emission_tex = texture(source.emission_map, true);
        if (!source.opacity_map.empty()) m.alpha_cutoff = 0.5f;
        if (!source.normal_map.empty()) m.normal_tex = texture(source.normal_map, false);
        else if (!source.bump_map.empty()) m.normal_tex = bump_texture(source.bump_map);
        if (source.opacity_map.empty() || source.opacity_map == source.base_color_map) {
            if (!source.base_color_map.empty()) m.base_color_tex = texture(source.base_color_map, true);
            return builder_.material(m);
        }
        // Holes in an image of their own become the alpha of the colours.
        const TextureDesc mask = load_image(source.opacity_map, false);
        TextureDesc colors{mask.width, mask.height, {}, {}};
        if (source.base_color_map.empty()) colors.unorm8.assign(std::size_t{mask.width} * mask.height * 4, 255);
        else colors = load_image(source.base_color_map, true);
        if (colors.width != mask.width || colors.height != mask.height)
            throw std::runtime_error(source.opacity_map + ": must have the size of " + source.base_color_map);
        TextureDesc both{mask.width, mask.height, {}, {}};
        const std::vector<Texel> color_texels = texels(colors), mask_texels = texels(mask);
        for (std::size_t i = 0; i < color_texels.size(); ++i) {
            const Vec3 c = color_texels[i].color;
            both.linear.insert(both.linear.end(), {c.x, c.y, c.z, mask_texels[i].color.x});
        }
        m.base_color_tex = builder_.texture(std::move(both));
        return builder_.material(m);
    }

    void read_mesh(const std::string& name, JsonObject& o) {
        std::vector<Part>& parts = meshes_[name];
        const float bevel = o.number("bevel_width").value_or(0.0f);
        if (!(bevel >= 0.0f)) o.fail("bevel_width", "must not be negative");
        const auto size = o.scale("size");
        const auto obj = o.string("obj");
        const auto primitive = o.string("primitive");
        Mesh mesh{o.triples("positions"), o.triples("normals"), o.integers("indices"), o.pairs("uvs")};
        if (obj.has_value() + primitive.has_value() + !mesh.positions.empty() != 1)
            throw std::runtime_error("scene JSON: mesh \"" + name + "\" needs one of obj, primitive and positions");
        if (size && (!primitive || !(size->x > 0.0f && size->y > 0.0f && size->z > 0.0f)))
            o.fail("size", "must be positive and belongs to a primitive");
        const Vec3 stretch = size.value_or(vec3(1.0f));
        if (obj) {
            ObjFile file = load_obj(resolve(*obj));
            for (ObjFile::Part& part : file.parts) {
                std::optional<Handle<MaterialDesc>> material;
                if (const auto it = file.materials.find(part.material); it != file.materials.end())
                    material = obj_material(it->second);
                else if (!part.material.empty())
                    throw std::runtime_error(resolve(*obj) + ": unknown material " + part.material);
                parts.push_back({builder_.mesh(bevel_mesh(part.mesh, bevel)), material});
            }
            return;
        }
        if (primitive) {
            if (*primitive == "quad") mesh = box_mapped(make_quad(), stretch);
            else if (*primitive == "box") mesh = box_mapped(make_box(), stretch);
            else if (*primitive == "sphere" && !size) mesh = make_sphere(5);
            else if (*primitive == "sphere") o.fail("size", "is for quads and boxes");
            else o.fail("primitive", "must be \"quad\", \"box\" or \"sphere\"");
        }
        parts.push_back({builder_.mesh(bevel_mesh(mesh, bevel)), {}});
    }

    static Affine read_transform(JsonObject& o) {
        const std::vector<Vec3> columns = o.triples("columns");
        const auto translate = o.triple("translate"), rotate = o.triple("rotate_deg"), scale = o.scale("scale");
        o.finish();
        if (columns.empty()) {
            const Vec3 r = rotate.value_or(vec3(0.0f)) * (kPi / 180.0f);
            return translation(translate.value_or(vec3(0.0f))) * rotation_z(r.z) * rotation_y(r.y) * rotation_x(r.x) *
                   scaling(scale.value_or(vec3(1.0f)));
        }
        if (columns.size() != 4 || translate || rotate || scale)
            o.fail("columns", "must be four triples and stand alone");
        return {columns[0], columns[1], columns[2], columns[3]};
    }

    void read_instance(JsonObject& o, SceneFile& file) {
        const auto mesh_name = o.string("mesh"), material_name = o.string("material");
        const auto mesh = meshes_.find(mesh_name.value_or(""));
        if (!mesh_name || mesh == meshes_.end()) o.fail("mesh", "must name a mesh");
        const auto material = materials_.find(material_name.value_or(""));
        if (material_name && material == materials_.end()) o.fail("material", "names no material: " + *material_name);
        if (material_name) used_materials_.insert(*material_name);
        MotionTransform transform = still(identity());
        if (auto open = o.object("transform")) transform = still(read_transform(*open));
        if (auto close = o.object("transform_close")) transform.close = read_transform(*close);
        const auto name = o.string("name");
        if (name && name->empty()) o.fail("name", "must not be empty");
        const bool subject = o.boolean("subject").value_or(false);
        o.finish();
        for (const Part& part : mesh->second) {
            if (!material_name && !part.material && !default_material_)
                default_material_ = builder_.material(make_material(vec3(0.8f)));
            const Handle<Instance> instance = builder_.instance(
                part.mesh, material_name ? material->second : part.material ? *part.material : *default_material_,
                transform);
            if (name) file.names.push_back({instance.index, *name});
            if (subject) file.subjects.push_back(instance.index);
        }
    }

    std::filesystem::path directory_;
    Builder builder_;
    GltfPart gltf_;  // without data if the file has no "gltf" key
    std::map<std::pair<std::string, bool>, std::uint32_t> images_;  // by path and whether it is sRGB
    std::map<std::string, std::uint32_t> bumps_;
    std::map<std::string, std::uint32_t> textures_;
    std::map<std::string, Handle<MaterialDesc>> materials_;
    std::set<std::string> used_materials_;
    std::map<std::string, std::vector<Part>> meshes_;
    std::optional<Handle<MaterialDesc>> default_material_;
};

}  // namespace

SceneFile load_scene_file(const std::string& path) {
    std::optional<SceneFile> file;
    in_memory_pool([&] { file = Reader(path).load(JsonObject::load(path, "scene JSON")); });
    return std::move(*file);
}

scene::Program load_scene(const std::string& path) { return std::move(load_scene_file(path).scene.program); }

}  // namespace sora::io
