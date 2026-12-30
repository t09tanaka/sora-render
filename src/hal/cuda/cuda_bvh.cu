#include "hal/cuda/cuda_backend.hpp"

namespace sora::hal::gpu {

UploadStats Geometry::upload(const scene::Snapshot& snapshot) {
    const auto start = std::chrono::steady_clock::now();
    UploadStats stats;
    if (!snapshot.state) throw std::invalid_argument("empty snapshot");
    if (!scene::only_view_changed(state, snapshot)) {
        state.reset();  // a failed upload must not leave a renderable mix of two scenes
        const auto& src = *snapshot.state;
        storage.resize(src.meshes.size());
        std::vector<MeshView> views(storage.size());
        for (std::size_t i = 0; i < storage.size(); ++i) {
            auto& dst = storage[i];
            const auto& slot = src.meshes[i].value;
            if (!slot) {
                dst = {};
                continue;
            }
            if (slot->topology_version != dst.topology || slot->points_version != dst.points) {
                const auto& mesh = *slot->data;
                const bool topology_changed = slot->topology_version != dst.topology;
                (dst.topology ? stats.vertex_reupload_bytes : stats.vertex_upload_bytes) +=
                    (mesh.positions.size() + mesh.normals.size()) * sizeof(Vec3);
                dst.topology = 0;
                dst.positions.upload(mesh.positions);
                dst.normals.upload(mesh.normals);
                if (topology_changed) {
                    dst.indices.upload(mesh.indices);
                    stats.index_bytes += mesh.indices.size() * sizeof(u32);
                }
                dst.nodes.upload(build_blas(mesh));
                ++stats.blas_builds;
                dst.topology = slot->topology_version;
                dst.points = slot->points_version;
            }
            views[i] = {dst.nodes.get(), dst.positions.get(), dst.normals.get(), dst.indices.get()};
        }
        meshes.upload(views);
        std::vector<Material> table(src.materials.size());
        for (std::size_t i = 0; i < table.size(); ++i)
            if (src.materials[i].value) table[i] = *src.materials[i].value;
        materials.upload(table);
        const auto list = scene::build_draw_list(src);
        instances.upload(list.instances);
        lights.upload(list.lights);
        light_tree = {};
        light_trails = {};
        light_count = static_cast<u32>(list.lights.size());
        brightest_light = 0;
        for (const auto& l : list.lights)
            brightest_light = std::max(brightest_light, max_component(table[list.instances[l.instance].material].emission));
        motion = std::any_of(list.instances.begin(), list.instances.end(), [](const auto& in) {
            return !(in.transform.open == in.transform.close);
        });
        nodes.upload(build_tlas(src, list));
        stats.tlas_builds = 1;
    }
    state = snapshot.state;
    stats.build_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return stats;
}

void Geometry::sync_light_tree() {
    if (light_tree.get()) return;
    const auto tree = scene::build_light_tree(scene::light_bounds(*state, scene::build_draw_list(*state)));
    light_trails.upload(tree.trails);
    light_tree.upload(tree.nodes);  // last, as it tells that both are there
}

std::size_t Geometry::bytes() const {
    std::size_t total = nodes.bytes() + meshes.bytes() + instances.bytes() + materials.bytes() + lights.bytes() +
                        light_tree.bytes() + light_trails.bytes();
    for (const auto& m : storage)
        total += m.nodes.bytes() + m.positions.bytes() + m.normals.bytes() + m.indices.bytes();
    return total;
}

}  // namespace sora::hal::gpu
