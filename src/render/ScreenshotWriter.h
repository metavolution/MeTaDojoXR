#pragma once

// Minimal PPM (P6) writer for one-shot frame captures (--screenshot).
// PPM keeps this dependency-free and trivially inspectable; convert to
// PNG externally when needed. Pure CPU, testable without Vulkan.

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace mdojo {

// `pixels` is tightly packed 4 bytes/pixel; `swapRB` converts BGRA (the
// usual swapchain order) to the RGB the file format wants.
inline bool writeScreenshotPpm(const std::string& path,
                               uint32_t width, uint32_t height,
                               const uint8_t* pixels, bool swapRB) {
    if (width == 0 || height == 0 || pixels == nullptr) return false;

    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;

    std::fprintf(f, "P6\n%u %u\n255\n", width, height);

    std::vector<uint8_t> row(static_cast<size_t>(width) * 3);
    bool ok = true;
    for (uint32_t y = 0; y < height && ok; ++y) {
        const uint8_t* src = pixels + static_cast<size_t>(y) * width * 4;
        for (uint32_t x = 0; x < width; ++x) {
            row[x * 3 + 0] = src[x * 4 + (swapRB ? 2 : 0)];
            row[x * 3 + 1] = src[x * 4 + 1];
            row[x * 3 + 2] = src[x * 4 + (swapRB ? 0 : 2)];
        }
        ok = std::fwrite(row.data(), 1, row.size(), f) == row.size();
    }
    ok = (std::fclose(f) == 0) && ok;
    return ok;
}

}  // namespace mdojo
