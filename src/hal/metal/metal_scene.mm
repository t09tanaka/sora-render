#include "core/asset_cache.hpp"
#include "hal/metal/metal_scene.hpp"

#include <algorithm>
#include <utility>

namespace sora::hal {

namespace {

MTLPixelFormat pixel_format(scene::TexelFormat format) {
    switch (format) {
        case scene::TexelFormat::R8: return MTLPixelFormatR8Unorm;
        case scene::TexelFormat::RG8: return MTLPixelFormatRG8Unorm;
        case scene::TexelFormat::RGBA8: return MTLPixelFormatRGBA8Unorm;
        case scene::TexelFormat::R16: return MTLPixelFormatR16Unorm;
        case scene::TexelFormat::RG16: return MTLPixelFormatRG16Unorm;
        case scene::TexelFormat::RGBA16: return MTLPixelFormatRGBA16Unorm;
        case scene::TexelFormat::R32F: return MTLPixelFormatR32Float;
        case scene::TexelFormat::RG32F: return MTLPixelFormatRG32Float;
        case scene::TexelFormat::RGBA32F: return MTLPixelFormatRGBA32Float;
    }
    return MTLPixelFormatInvalid;
}

id<MTLTexture> make_texture(MetalContext& context, scene::TexelFormat format, std::uint32_t width, std::uint32_t height,
                            const std::vector<std::vector<std::uint8_t>>& levels) {
    id<MTLTexture> texture = context.texture(pixel_format(format), width, height, levels.size());
    for (std::uint32_t k = 0; k < levels.size(); ++k) {
        const std::uint32_t w = level_side(width, k), h = level_side(height, k);
        [texture replaceRegion:MTLRegionMake2D(0, 0, w, h)
                   mipmapLevel:k
                     withBytes:levels[k].data()
                   bytesPerRow:std::size_t{w} * scene::bytes_per_texel(format)];
    }
    return texture;
}

// The buffers may be nil if only the size matters.
MTLPrimitiveAccelerationStructureDescriptor* describe_mesh(id<MTLBuffer> positions, id<MTLBuffer> indices,
                                                           std::size_t triangles, bool refits) {
    MTLAccelerationStructureTriangleGeometryDescriptor* geometry =
        [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
    geometry.vertexBuffer = positions;
    geometry.vertexStride = sizeof(Vec3);
    geometry.vertexFormat = MTLAttributeFormatFloat3;
    geometry.indexBuffer = indices;
    geometry.indexType = MTLIndexTypeUInt32;
    geometry.triangleCount = triangles;
    geometry.opaque = YES;
    MTLPrimitiveAccelerationStructureDescriptor* descriptor = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
    descriptor.geometryDescriptors = @[ geometry ];
    // Also builds several times faster and takes half the memory, but traces a little slower, so still meshes go without.
    if (refits) descriptor.usage = MTLAccelerationStructureUsageRefit;
    return descriptor;
}

bool any_motion(const scene::DrawList& list) {
    return std::any_of(list.instances.begin(), list.instances.end(),
                       [](const scene::DrawInstance& in) { return !(in.transform.open == in.transform.close); });
}

}  // namespace

void MetalScene::estimate(const scene::SceneState& state, const MemoryDemand& demand, MemoryEstimate& sum) const {
    const auto contains = [](const std::vector<std::uint32_t>& slots, std::uint32_t i) {
        return std::find(slots.begin(), slots.end(), i) != slots.end();
    };
    const auto buffer = [](std::uint64_t count, std::size_t size) { return MetalContext::buffer_size(count * size); };
    const scene::DrawList list = scene::build_draw_list(state);
    std::uint64_t scratch = 0;  // the largest: structures are built one after the other
    for (std::uint32_t i = 0; i < state.meshes.size(); ++i) {
        if (!state.meshes[i].value) continue;
        const scene::Mesh& mesh = *state.meshes[i].value->data;
        const auto sizes_of = [&](bool refits) {
            return [context_->device
                accelerationStructureSizesWithDescriptor:describe_mesh(nil, nil, mesh.indices.size() / 3, refits)];
        };
        const MTLAccelerationStructureSizes sizes = sizes_of(false);
        std::uint64_t points = buffer(mesh.positions.size(), sizeof(Vec3));
        if (!mesh.normals.empty()) points += buffer(mesh.normals.size(), sizeof(Vec3));
        const std::uint64_t indices = buffer(mesh.indices.size(), sizeof(u32));
        const std::uint64_t uvs = mesh.uvs.empty() ? 0 : buffer(mesh.uvs.size(), sizeof(Vec2));
        sum.geometry += points + indices + uvs;
        sum.acceleration_structures += buffer(sizes.accelerationStructureSize, 1);
        scratch = std::max(scratch, buffer(sizes.buildScratchBufferSize, 1));
        if (!contains(demand.deforming_meshes, i)) continue;
        // The first structure that can be refitted is built beside the one that cannot. When triangles turn over, one that
        // cannot is built beside any other, together with the triangles.
        const MTLAccelerationStructureSizes refitted = sizes_of(true);
        std::uint64_t beside = refitted.accelerationStructureSize;
        if (contains(demand.turning_meshes, i)) {
            beside = std::max<std::uint64_t>(beside, sizes.accelerationStructureSize);
            sum.updates += indices + uvs;
        }
        sum.updates += points + buffer(beside, 1);
        scratch = std::max(scratch, buffer(refitted.buildScratchBufferSize, 1));
        if (refitted.refitScratchBufferSize > 0) sum.updates += buffer(refitted.refitScratchBufferSize, 1);
    }
    MTLInstanceAccelerationStructureDescriptor* top = [MTLInstanceAccelerationStructureDescriptor descriptor];
    top.instanceCount = list.instances.size();
    std::uint64_t descriptors = buffer(list.instances.size(), sizeof(MTLAccelerationStructureInstanceDescriptor));
    if (any_motion(list)) {
        descriptors = buffer(list.instances.size(), sizeof(MTLAccelerationStructureMotionInstanceDescriptor)) +
                      buffer(2 * list.instances.size(), sizeof(Affine));
        top.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeMotion;
        top.instanceDescriptorStride = sizeof(MTLAccelerationStructureMotionInstanceDescriptor);
        top.motionTransformCount = 2 * list.instances.size();
    }
    const MTLAccelerationStructureSizes sizes = [context_->device accelerationStructureSizesWithDescriptor:top];
    sum.acceleration_structures += buffer(sizes.accelerationStructureSize, 1);
    // The structure of the frame before is still there while the next one is made.
    if (!demand.deforming_meshes.empty()) sum.updates += buffer(sizes.accelerationStructureSize, 1);
    sum.updates += descriptors + std::max(scratch, buffer(sizes.buildScratchBufferSize, 1));

    const std::uint64_t lights = list.lights.size();
    sum.geometry += buffer(list.instances.size(), sizeof(GpuInstance)) + buffer(state.materials.size(), sizeof(Material)) +
                    buffer(state.materials.size(), sizeof(EmissionProfile)) + buffer(lights, sizeof(LightItem)) +
                    buffer(lights, sizeof(AliasEntry)) + buffer(lights, sizeof(LightTriangle)) + buffer(lights, sizeof(LightMotion));
    for (const scene::TextureView& view : scene::texture_views(state).list) {
        if (!view.image) continue;
        const scene::BakedLayout t = scene::baked_layout(view);
        sum.textures += context_->texture_size(pixel_format(t.format), t.width, t.height, t.levels);
        if (view.use == scene::TextureUse::Normal && t.levels > 1)
            sum.textures += context_->texture_size(MTLPixelFormatR8Unorm, level_side(t.width, 1), level_side(t.height, 1),
                                                   t.levels - 1);
    }
    if (const auto& map = state.environment_map)
        sum.textures += buffer((std::uint64_t{map->width} + 1) * map->height, sizeof(SkyTexel));
}

UploadStats MetalScene::upload(const scene::Snapshot& snapshot) {
    const auto start = Clock::now();
    UploadStats stats;
    if (scene::only_view_changed(state_, snapshot)) {
        state_ = snapshot.state;  // render() reads the camera and environment from here
        stats.build_ms = ms_since(start);
        return stats;
    }
    // Built aside: if an allocation fails, this one still is what state() says.
    MetalScene next = *this;
    try {
        next.replace(snapshot, stats);
    } catch (...) {
        if (next.changed_in_place_) {  // structures that both share
            const std::uint64_t revision = light_revision_;
            *this = MetalScene(*context_);
            light_revision_ = revision + 1;
        }
        throw;
    }
    next.changed_in_place_ = false;
    *this = std::move(next);
    stats.build_ms = ms_since(start);
    return stats;
}

void MetalScene::replace(const scene::Snapshot& snapshot, UploadStats& stats) {
    const scene::SceneState& state = *snapshot.state;
    const scene::DrawList list = scene::build_draw_list(state);
    meshes_.resize(state.meshes.size());
    for (std::size_t i = 0; i < meshes_.size(); ++i) sync_mesh(state.meshes[i], meshes_[i], stats);
    poses_ahead_ = 1;
    const scene::TextureViews views = scene::texture_views(state);
    sync_textures(views.list, stats);
    materials = context_->shared_buffer(views.materials);
    moving_ = any_motion(list);
    build_lights(state, list);
    sync_sky(state, list);
    build_instances(list);
    bound_panes(state, list);
    const Build top = allocate(describe_tlas(state, list));
    // Refits change structures that the scene before still uses, so they wait until nothing is left to be allocated.
    run_refits(stats);
    run(top);
    tlas_ = top.structure;
    stats.tlas_builds = 1;
    state_ = snapshot.state;
}

void MetalScene::bind_tlas(id<MTLComputeCommandEncoder> encoder, NSUInteger index) const {
    [encoder setAccelerationStructure:tlas_ atBufferIndex:index];
    if (!resident_.empty()) [encoder useResources:resident_.data() count:resident_.size() usage:MTLResourceUsageRead];
}

MetalScene::Build MetalScene::allocate(MTLAccelerationStructureDescriptor* descriptor) {
    const MTLAccelerationStructureSizes sizes = [context_->device accelerationStructureSizesWithDescriptor:descriptor];
    // Both at once, and before either exists: the structure itself is not made by the context, which checks its buffers.
    const std::uint64_t size = sizes.accelerationStructureSize;
    const std::uint64_t scratch_size = std::max<std::uint64_t>(sizes.buildScratchBufferSize, 16);
    context_->check_budget(scratch_size > UINT64_MAX - size ? UINT64_MAX : size + scratch_size,
                           "Metal acceleration structure");
    id<MTLAccelerationStructure> structure =
        [context_->device newAccelerationStructureWithSize:sizes.accelerationStructureSize];
    id<MTLBuffer> scratch = context_->buffer(scratch_size, MTLResourceStorageModePrivate);
    if (!structure) throw std::runtime_error("acceleration structure allocation failed");
    context_->track_memory();
    return {descriptor, structure, scratch};
}

void MetalScene::run(const Build& build) {
    id<MTLCommandBuffer> commands = [context_->queue commandBuffer];
    id<MTLAccelerationStructureCommandEncoder> encoder = [commands accelerationStructureCommandEncoder];
    [encoder buildAccelerationStructure:build.structure
                             descriptor:build.descriptor
                          scratchBuffer:build.scratch
                    scratchBufferOffset:0];
    [encoder endEncoding];
    [commands commit];
    wait_for(commands);
}

void MetalScene::run_refits(UploadStats& stats) {
    if (refits_.empty()) return;
    const auto start = Clock::now();
    id<MTLCommandBuffer> commands = [context_->queue commandBuffer];
    id<MTLAccelerationStructureCommandEncoder> encoder = [commands accelerationStructureCommandEncoder];
    for (const Build& r : refits_)
        [encoder refitAccelerationStructure:r.structure
                                 descriptor:r.descriptor
                                destination:r.structure
                              scratchBuffer:r.scratch
                        scratchBufferOffset:0];
    [encoder endEncoding];
    changed_in_place_ = true;
    [commands commit];
    wait_for(commands);
    stats.blas_refits += static_cast<std::uint32_t>(refits_.size());
    stats.blas_ms += ms_since(start);
    refits_.clear();
}

void MetalScene::sync_mesh(const scene::Slot<scene::MeshState>& slot, Mesh& dst, UploadStats& stats) {
    if (!slot.value) {
        dst = {};
        return;
    }
    const scene::MeshState& src = *slot.value;
    const bool known = dst.topology_version != 0;
    const bool new_topology = dst.topology_version != src.topology_version;
    if (!new_topology && dst.points_version == src.points_version) return;

    const scene::Mesh& mesh = *src.data;
    std::uint64_t& vertex_bytes = known ? stats.vertex_reupload_bytes : stats.vertex_upload_bytes;
    dst.positions = context_->shared_buffer(mesh.positions);
    vertex_bytes += mesh.positions.size() * sizeof(Vec3);
    dst.normals = mesh.normals.empty() ? nil : context_->shared_buffer(mesh.normals);
    vertex_bytes += mesh.normals.size() * sizeof(Vec3);
    if (new_topology) {
        dst.uvs = mesh.uvs.empty() ? nil : context_->shared_buffer(mesh.uvs);
        stats.vertex_upload_bytes += mesh.uvs.size() * sizeof(Vec2);
        dst.indices = context_->shared_buffer(mesh.indices);
        stats.index_bytes += mesh.indices.size() * sizeof(std::uint32_t);
    }

    dst.topology_version = src.topology_version;
    dst.points_version = src.points_version;

    // A mesh whose points have moved once will move again.
    const auto start = Clock::now();
    const std::size_t triangles = mesh.indices.size() / 3;
    const bool moved = known && !new_topology;
    MTLPrimitiveAccelerationStructureDescriptor* descriptor =
        describe_mesh(dst.positions, dst.indices, triangles, moved);
    if (moved && dst.proxy) {
        const double excess_ms = refit_excess_ms(dst.proxy->slowdown(mesh.positions), rays_);
        // The poses to come are about as far away as this one. If they are going to need a rebuild, it is best done now:
        // from the middle of the interval, none of them is far away.
        if (!rebuild_is_due(dst.excess_ms + excess_ms * poses_ahead_, triangles)) {
            const std::uint64_t scratch_size =
                [context_->device accelerationStructureSizesWithDescriptor:descriptor].refitScratchBufferSize;
            context_->check_budget(scratch_size, "Metal acceleration structure refit");
            id<MTLBuffer> scratch = nil;
            if (scratch_size > 0) scratch = context_->buffer(scratch_size, MTLResourceStorageModePrivate);
            refits_.push_back({descriptor, dst.blas, scratch});
            dst.excess_ms += excess_ms;
            stats.blas_ms += ms_since(start);
            return;
        }
    }
    const Build build = allocate(descriptor);
    run(build);
    dst.blas = build.structure;
    dst.proxy = moved ? std::make_shared<const RefitProxy>(mesh) : nullptr;
    dst.excess_ms = 0.0;
    stats.blas_ms += ms_since(start);
    ++stats.blas_builds;
}

void MetalScene::sync_textures(const std::vector<scene::TextureView>& views, UploadStats& stats) {
    std::vector<Texture> next;
    std::vector<GpuTexture> data;
    for (const scene::TextureView& view : views) {
        const auto old = std::find_if(textures_.begin(), textures_.end(), [&](const Texture& t) { return t.source == view; });
        Texture& t = next.emplace_back(old != textures_.end() ? *old : Texture{view, nil, nil, {}});
        if (view.image && !t.image) {
            const std::shared_ptr<const scene::BakedTexture> shared = scene::cached_bake(view);
            const scene::BakedTexture& baked = *shared;
            t.image = make_texture(*context_, baked.format, baked.width, baked.height, baked.levels);
            t.gpu = {t.image.gpuResourceID._impl, 0, baked.width, baked.height, static_cast<u32>(baked.levels.size()),
                     baked.srgb ? kTexelSrgb : baked.use == scene::TextureUse::Normal ? kTexelDirection : 0u};
            if (!baked.spread.empty()) {
                t.spread = make_texture(*context_, scene::TexelFormat::R8, level_side(baked.width, 1),
                                        level_side(baked.height, 1), baked.spread);
                t.gpu.spread = t.spread.gpuResourceID._impl;
            }
            stats.texture_bytes += baked.bytes();
        }
        data.push_back(t.gpu);
    }
    textures_ = std::move(next);
    textures = context_->shared_buffer(data);
}

void MetalScene::sync_sky(const scene::SceneState& state, const scene::DrawList& list) {
    scene::SkyTable table;
    if (!sky_table || state.environment_map != sky_source_) {
        if (const auto& map = state.environment_map) {
            const std::uint64_t entries = (std::uint64_t{map->width} + 1) * map->height;
            context_->check_budget(entries * sizeof(SkyTexel), "Metal environment map table");  // it takes a while to build
            table = scene::build_sky_table(*map);
        }
        sky_table = context_->shared_buffer(table.entries);
        sky_integral_ = table.integral;
        sky_source_ = state.environment_map;
    }
    table.integral = sky_integral_;
    sky = scene::build_sky_lights(state, list, table);
    profiles = context_->shared_buffer(scene::build_emission_profiles(state));
}

void MetalScene::build_instances(const scene::DrawList& list) {
    std::vector<GpuInstance> data;
    for (const scene::DrawInstance& in : list.instances) {
        const Mesh& m = meshes_[in.mesh];
        data.push_back({in.transform.open, in.transform.close, m.positions.gpuAddress,
                        m.normals ? m.normals.gpuAddress : 0, m.indices.gpuAddress,
                        m.uvs ? m.uvs.gpuAddress : 0, in.material, in.first_light});
    }
    instances = context_->shared_buffer(data);
}

void MetalScene::bound_panes(const scene::SceneState& state, const scene::DrawList& list) {
    pane_low_ = vec3(1e30f);
    pane_high_ = vec3(-1e30f);
    for (const scene::DrawInstance& in : list.instances) {
        if (!is_pane(*state.materials[in.material].value)) continue;
        // Points move along straight lines from one key to the other, so they stay within a box around both.
        for (const Vec3 p : state.meshes[in.mesh].value->data->positions)
            for (const Affine& key : {in.transform.open, in.transform.close}) {
                const Vec3 q = transform_point(key, p);
                pane_low_ = {std::min(pane_low_.x, q.x), std::min(pane_low_.y, q.y), std::min(pane_low_.z, q.z)};
                pane_high_ = {std::max(pane_high_.x, q.x), std::max(pane_high_.y, q.y), std::max(pane_high_.z, q.z)};
            }
    }
}

static std::uint32_t ray_mask(const scene::SceneState& state, const scene::DrawInstance& in) {
    const scene::MaterialDesc& m = *state.materials[in.material].value;
    const std::uint32_t kind = is_pane(m) ? kPaneRays : scene::has_holes(state, m) ? kCutoutRays : kOpaqueRays;
    return kind | (in.camera_visible ? kCameraRays : 0u);
}

MTLInstanceAccelerationStructureDescriptor* MetalScene::describe_tlas(const scene::SceneState& state,
                                                                    const scene::DrawList& list) {
    NSMutableArray<id<MTLAccelerationStructure>>* blases = [NSMutableArray array];
    std::vector<std::uint32_t> blas_index(meshes_.size(), 0);
    resident_.clear();
    for (std::size_t i = 0; i < meshes_.size(); ++i) {
        const Mesh& m = meshes_[i];
        if (!m.blas) continue;
        blas_index[i] = static_cast<std::uint32_t>(blases.count);
        [blases addObject:m.blas];
        resident_.insert(resident_.end(), {m.blas, m.positions, m.indices});
        if (m.normals) resident_.push_back(m.normals);
        if (m.uvs) resident_.push_back(m.uvs);
    }
    for (const Texture& t : textures_) {
        if (t.image) resident_.push_back(t.image);
        if (t.spread) resident_.push_back(t.spread);
    }

    static_assert(sizeof(MTLPackedFloat4x3) == sizeof(Affine));
    MTLInstanceAccelerationStructureDescriptor* descriptor = [MTLInstanceAccelerationStructureDescriptor descriptor];
    descriptor.instancedAccelerationStructures = blases;
    descriptor.instanceCount = list.instances.size();
    if (moving_) {
        std::vector<MTLAccelerationStructureMotionInstanceDescriptor> descriptors;
        std::vector<Affine> keys;
        for (const scene::DrawInstance& in : list.instances) {
            MTLAccelerationStructureMotionInstanceDescriptor d{};
            d.mask = ray_mask(state, in);
            d.options = MTLAccelerationStructureInstanceOptionOpaque;
            d.accelerationStructureIndex = blas_index[in.mesh];
            d.motionTransformsStartIndex = static_cast<std::uint32_t>(keys.size());
            d.motionTransformsCount = 2;
            d.motionStartBorderMode = d.motionEndBorderMode = MTLMotionBorderModeClamp;
            d.motionStartTime = 0.0f;
            d.motionEndTime = 1.0f;
            descriptors.push_back(d);
            keys.push_back(in.transform.open);
            keys.push_back(in.transform.close);
        }
        descriptor.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeMotion;
        descriptor.instanceDescriptorBuffer = context_->shared_buffer(descriptors);
        descriptor.instanceDescriptorStride = sizeof descriptors[0];
        descriptor.motionTransformBuffer = context_->shared_buffer(keys);
        descriptor.motionTransformCount = keys.size();
    } else {
        std::vector<MTLAccelerationStructureInstanceDescriptor> descriptors;
        for (const scene::DrawInstance& in : list.instances) {
            MTLAccelerationStructureInstanceDescriptor d{};
            d.mask = ray_mask(state, in);
            d.options = MTLAccelerationStructureInstanceOptionOpaque;
            d.accelerationStructureIndex = blas_index[in.mesh];
            std::memcpy(&d.transformationMatrix, &in.transform.open, sizeof(Affine));
            descriptors.push_back(d);
        }
        descriptor.instanceDescriptorBuffer = context_->shared_buffer(descriptors);
        descriptor.instanceDescriptorStride = sizeof descriptors[0];
    }
    return descriptor;
}

void MetalScene::build_lights(const scene::SceneState& state, const scene::DrawList& list) {
    std::vector<LightKey> keys;
    for (const LightItem& item : list.lights) {
        const scene::DrawInstance& in = list.instances[item.instance];
        keys.push_back({in.slot, state.instances[in.slot].generation, state.meshes[in.mesh].value->topology_version,
                        item.primitive});
    }
    if (keys != light_keys_) ++light_revision_;
    light_keys_ = std::move(keys);
    light_count_ = static_cast<std::uint32_t>(list.lights.size());
    lights = context_->shared_buffer(list.lights);
    light_table = context_->shared_buffer(scene::build_alias_table(list.lights));
    std::vector<LightTriangle> triangles;
    std::vector<LightMotion> motion;
    brightest_light_ = 0.0f;
    for (std::size_t i = 0; i < list.lights.size(); ++i) {
        const LightItem& item = list.lights[i];
        const scene::DrawInstance& in = list.instances[item.instance];
        const scene::Mesh& mesh = *state.meshes[in.mesh].value->data;
        const auto corner = [&](const Affine& m, std::uint32_t k) {
            return transform_point(m, mesh.positions[mesh.indices[item.primitive * 3 + k]]);
        };
        const auto light = [&](const Affine& m) {
            const Vec3 v0 = corner(m, 0);
            return light_triangle(v0, corner(m, 1) - v0, corner(m, 2) - v0,
                                  state.materials[in.material].value->emission, item.pick_pdf);
        };
        const LightTriangle open = light(in.transform.open), close = light(in.transform.close);
        triangles.push_back(open);
        motion.push_back({close.v0 - open.v0, close.edge1 - open.edge1, close.edge2 - open.edge2});
        brightest_light_ = std::max(brightest_light_, max_component(triangles.back().emission));
    }
    light_triangles = context_->shared_buffer(triangles);
    light_motion = context_->shared_buffer(motion);
}

}  // namespace sora::hal
