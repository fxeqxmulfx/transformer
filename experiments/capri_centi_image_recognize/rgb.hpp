#pragma once
#include "records.hpp"
#include <algorithm>
#include <png.h>
#include <string_view>

namespace centi {
inline std::vector<uint8_t> resized_png(std::string_view bytes, int w, int h) {
    png_image image{};
    image.version = PNG_IMAGE_VERSION;
    require(png_image_begin_read_from_memory(&image, bytes.data(), bytes.size()), "Invalid PNG image");
    image.format = PNG_FORMAT_RGB;
    const size_t sw = image.width, sh = image.height;
    std::vector<uint8_t> rgb(PNG_IMAGE_SIZE(image));
    const bool decoded = png_image_finish_read(&image, nullptr, rgb.data(), 0, nullptr);
    const std::string message = image.message;
    png_image_free(&image);
    require(decoded, message);
    std::vector<uint8_t> out(size_t(w) * h * 3);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            size_t sy = (2 * y + 1) * sh / (2 * h), sx = (2 * x + 1) * sw / (2 * w);
            std::copy_n(&rgb[3 * (sy * sw + sx)], 3, &out[3 * (y * w + x)]);
        }
    return out;
}
} // namespace centi
