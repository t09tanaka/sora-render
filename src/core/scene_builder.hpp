#pragma once

#include <functional>
#include <utility>

#include "core/scene.hpp"

namespace sora::scene {

// Collects the initial delta while handing out handles.
struct Builder {
    Program program;
    SceneDelta delta;

    Handle<Mesh> mesh(Mesh m) {
        auto h = program.session.reserve_mesh();
        delta.set_mesh(h, std::move(m));
        return h;
    }
    Handle<MaterialDesc> material(MaterialDesc m) {
        auto h = program.session.reserve_material();
        delta.set_material(h, m);
        return h;
    }
    std::uint32_t texture(TextureDesc t) {  // as materials refer to it
        auto h = program.session.reserve_texture();
        delta.set_texture(h, std::move(t));
        return h.index;
    }
    std::uint32_t share_texture(std::shared_ptr<const TextureDesc> t) {
        auto h = program.session.reserve_texture();
        delta.share_texture(h, std::move(t));
        return h.index;
    }
    Handle<Instance> instance(Handle<Mesh> mesh, Handle<MaterialDesc> material, MotionTransform transform) {
        auto h = program.session.reserve_instance();
        delta.set_instance(h, {mesh, material, transform, true});
        return h;
    }
    Handle<Instance> instance(Handle<Mesh> mesh, Handle<MaterialDesc> material, const Affine& m) {
        return instance(mesh, material, still(m));
    }
    Program finish(std::function<SceneDelta(float)> evaluate = [](float) { return SceneDelta{}; }) {
        program.session.commit(delta);
        program.session.commit(evaluate(0.0f));
        program.evaluate = std::move(evaluate);
        return std::move(program);
    }
};

}  // namespace sora::scene
