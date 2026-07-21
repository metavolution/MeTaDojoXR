#include "mgfx/TextureLoader.h"
#include <stdexcept>

// stb_image is bundled in third_party
#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_STATIC
#include <stb_image.h>

namespace mgfx {

std::unique_ptr<vk::Image> TextureLoader::load2D(vk::Context& ctx, const std::string& path, bool srgb, bool generateMips) {
    int w, h, channels;
    // Always force 4 channels (RGBA)
    stbi_uc* pixels = stbi_load(path.c_str(), &w, &h, &channels, STBI_rgb_alpha);
    if (!pixels) {
        throw std::runtime_error("TextureLoader: Failed to load image: " + path);
    }

    const VkFormat format = srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;

    vk::Image::CreateInfo info{};
    info.width = static_cast<std::uint32_t>(w);
    info.height = static_cast<std::uint32_t>(h);
    info.format = format;
    info.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    info.generateMips = generateMips;

    if (generateMips) {
        info.usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        info.maxAnisotropy = 16.0f; 
    }

    auto img = std::make_unique<vk::Image>(ctx, info);
    img->uploadStaged(pixels, w * h * 4);

    stbi_image_free(pixels);
    return img;
}

std::future<std::unique_ptr<vk::Image>> TextureLoader::load2DAsync(vk::Context* ctx, core::TaskGraph* taskGraph, const std::string& path, bool srgb, bool generateMips) {
    if (taskGraph) {
        std::string p(path);
        return taskGraph->enqueue([ctx, p, srgb, generateMips]() {
            return load2D(*ctx, p, srgb, generateMips);
        });
    } else {
        std::promise<std::unique_ptr<vk::Image>> p;
        try {
            p.set_value(load2D(*ctx, path, srgb, generateMips));
        } catch (...) {
            p.set_exception(std::current_exception());
        }
        return p.get_future();
    }
}

} // namespace mgfx
