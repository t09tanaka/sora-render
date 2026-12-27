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
                                                           std::size_t triangles) {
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
    return descriptor;
}

bool any_motion(const scene::DrawList& list) {
    return std::any_of(list.instances.begin(), list.instances.end(),
                       [](const scene::DrawInstance& in) { return !(in.transform.open == in.transform.close); });
}

}  // namespace

void MetalScene::estimate(const scene::SceneState& state, const std::vector<std::uint32_t>& deforming,
                          MemoryEstimate& sum) const {
    const auto buffer = [](std::uint64_t count, std::size_t size) { return MetalContext::buffer_size(count * size); };
    const scene::DrawList list = scene::build_draw_list(state);
    std::uint64_t scratch = 0;  // the largest: structures are built one after the other
    for (std::uint32_t i = 0; i < state.meshes.size(); ++i) {
        if (!state.meshes[i].value) continue;
        const scene::Mesh& mesh = *state.meshes[i].value->data;
        const MTLAccelerationStructureSizes sizes = [context_->device
            accelerationStructureSizesWithDescriptor:describe_mesh(nil, nil, mesh.indices.size() / 3)];
        std::uint64_t points = buffer(mesh.positions.size(), sizeof(Vec3));
        if (!mesh.normals.empty()) points += buffer(mesh.normals.size(), sizeof(Vec3));
        sum.geometry += points + buffer(mesh.indices.size(), sizeof(u32));
        if (!mesh.uvs.empty()) sum.geometry += buffer(mesh.uvs.size(), sizeof(Vec2));
        const std::uint64_t structure = buffer(sizes.accelerationStructureSize, 1);
        sum.acceleration_structures += structure;
        scratch = std::max(scratch, buffer(sizes.buildScratchBufferSize, 1));
        if (std::find(deforming.begin(), deforming.end(), i) != deforming.end()) sum.updates += points + structure;
    }
    MTLInstanceAccelerationStructureDescriptor* top = [MTLInstanceAccelerationStructureDescriptor descriptor];
    top.instanceCount = list.instances.size();
    if (any_motion(list)) {
        top.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeMotion;
        top.instanceDescriptorStride = sizeof(MTLAccelerationStructureMotionInstanceDescriptor);
        top.motionTransformCount = 2 * list.instances.size();
    }
    const MTLAccelerationStructureSizes sizes = [context_->device accelerationStructureSizesWithDescriptor:top];
    sum.acceleration_structures += buffer(sizes.accelerationStructureSize, 1);
    sum.updates += std::max(scratch, buffer(sizes.buildScratchBufferSize, 1));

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
    next.replace(snapshot, stats);
    *this = std::move(next);
    stats.build_ms = ms_since(start);
    return stats;
}

void MetalScene::replace(const scene::Snapshot& snapshot, UploadStats& stats) {
    const scene::SceneState& state = *snapshot.state;
    const scene::DrawList list = scene::build_draw_list(state);
    meshes_.resize(state.meshes.size());
    for (std::size_t i = 0; i < meshes_.size(); ++i) sync_mesh(state.meshes[i], meshes_[i], stats);
    const scene::TextureViews views = scene::texture_views(state);
    sync_textures(views.list, stats);
    materials = context_->shared_buffer(views.materials);
    moving_ = any_motion(list);
    build_lights(state, list);
    sync_sky(state, list);
    build_instances(list);
    build_tlas(list);
    stats.tlas_builds = 1;
    state_ = snapshot.state;
}

void MetalScene::bind_tlas(id<MTLComputeCommandEncoder> encoder, NSUInteger index) const {
    [encoder setAccelerationStructure:tlas_ atBufferIndex:index];
    if (!resident_.empty()) [encoder useResources:resident_.data() count:resident_.size() usage:MTLResourceUsageRead];
}

id<MTLAccelerationStructure> MetalScene::build(MTLAccelerationStructureDescriptor* descriptor) {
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
    id<MTLCommandBuffer> commands = [context_->queue commandBuffer];
    id<MTLAccelerationStructureCommandEncoder> encoder = [commands accelerationStructureCommandEncoder];
    [encoder buildAccelerationStructure:structure descriptor:descriptor scratchBuffer:scratch scratchBufferOffset:0];
    [encoder endEncoding];
    [commands commit];
    wait_for(commands);
    return structure;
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

    const auto start = Clock::now();
    dst.blas = build(describe_mesh(dst.positions, dst.indices, mesh.indices.size() / 3));
    stats.blas_ms += ms_since(start);
    ++stats.blas_builds;
    dst.topology_version = src.topology_version;
    dst.points_version = src.points_version;
}

void MetalScene::sync_textures(const std::vector<scene::TextureView>& views, UploadStats& stats) {
    std::vector<Texture> next;
    std::vector<GpuTexture> data;
    for (const scene::TextureView& view : views) {
        const auto old = std::find_if(textures_.begin(), textures_.end(), [&](const Texture& t) { return t.source == view; });
        Texture& t = next.emplace_back(old != textures_.end() ? *old : Texture{view, nil, nil, {}});
        if (view.image && !t.image) {
            const scene::BakedTexture baked = scene::bake(view);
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

void MetalScene::build_tlas(const scene::DrawList& list) {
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
            d.options = MTLAccelerationStructureInstanceOptionOpaque;
            d.mask = 0xff;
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
            d.options = MTLAccelerationStructureInstanceOptionOpaque;
            d.mask = 0xff;
            d.accelerationStructureIndex = blas_index[in.mesh];
            std::memcpy(&d.transformationMatrix, &in.transform.open, sizeof(Affine));
            descriptors.push_back(d);
        }
        descriptor.instanceDescriptorBuffer = context_->shared_buffer(descriptors);
        descriptor.instanceDescriptorStride = sizeof descriptors[0];
    }
    tlas_ = build(descriptor);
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
