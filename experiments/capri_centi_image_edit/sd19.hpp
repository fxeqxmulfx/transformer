#pragma once
#include "records.hpp"
#include <algorithm>
#include <png.h>
#include <random>
#include <string_view>

namespace centi {
constexpr int digitSide = 128;

inline std::vector<uint8_t> read_digit_png(const std::filesystem::path &path) {
    png_image image{};
    image.version = PNG_IMAGE_VERSION;
    if (!png_image_begin_read_from_file(&image, path.c_str()))
        throw std::runtime_error("Cannot read " + path.string());
    if (image.width != digitSide || image.height != digitSide) {
        png_image_free(&image);
        throw std::runtime_error("Expected a native 128x128 digit: " + path.string());
    }
    image.format = PNG_FORMAT_GRAY;
    std::vector<uint8_t> pixels(digitSide * digitSide);
    bool ok = png_image_finish_read(&image, nullptr, pixels.data(), 0, nullptr);
    std::string message = image.message;
    png_image_free(&image);
    require(ok, path.string() + ": " + message);
    return pixels;
}

struct DigitExample {
    std::filesystem::path file;
    int label;
};

// The aggregated train_XX directories repeat individual writer partitions.
inline std::vector<DigitExample> digit_split(const std::filesystem::path &root, bool training,
                                             int seed) {
    std::vector<DigitExample> rows;
    for (int label = 0; label < 10; ++label) {
        for (char partition : std::string_view(training ? "012367" : "4")) {
            auto directory =
                root / "by_class" / ("3" + std::to_string(label)) / (std::string("hsf_") + partition);
            auto before = rows.size();
            for (const auto &entry : std::filesystem::directory_iterator(directory)) {
                if (entry.path().extension() == ".png" && entry.is_regular_file())
                    rows.push_back({entry.path(), label});
            }
            require(rows.size() > before, "Missing digit images in " + directory.string());
        }
    }
    std::sort(rows.begin(), rows.end(), [](const auto &a, const auto &b) { return a.file < b.file; });
    std::mt19937 rng(training ? seed : 0);
    std::shuffle(rows.begin(), rows.end(), rng);
    return rows;
}
} // namespace centi
