#pragma once

#include "mgfx/vk/Context.h"
#include "mgfx/vk/Image.h"
#include "mgfx/core/TaskGraph.h"
#include <memory>
#include <string>
#include <future>

namespace mgfx {

class TextureLoader {
public:
    static std::unique_ptr<vk::Image> load2D(vk::Context& ctx, const std::string& path, bool srgb = true, bool generateMips = true);

    // Asynchronously loads a texture, enqueuing work to the provided TaskGraph
    static std::future<std::unique_ptr<vk::Image>> load2DAsync(vk::Context* ctx, core::TaskGraph* taskGraph, const std::string& path, bool srgb = true, bool generateMips = true);
};

} // namespace mgfx
