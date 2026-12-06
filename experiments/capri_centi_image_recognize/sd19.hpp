#pragma once
#include "records.hpp"
#include <algorithm>
#include <iterator>
#include <map>
#include <png.h>
#include <random>
#include <string_view>
#include <atomic>
#include <thread>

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
    int64_t slot = -1; // row of the decoded pixels in its DigitPixels
};

// Decode every listed PNG once, in parallel, and number each example by its row.
struct DigitPixels {
    static constexpr int side = digitSide;
    std::vector<uint8_t> data;
    const uint8_t *at(int64_t slot) const {
        return data.data() + size_t(slot) * side * side;
    }
};
inline DigitPixels decode_digits(std::vector<std::vector<DigitExample> *> sets) {
    constexpr int side = digitSide;
    std::vector<DigitExample *> all;
    for (auto *set : sets)
        for (auto &row : *set)
            all.push_back(&row);
    DigitPixels result{std::vector<uint8_t>(all.size() * side * side)};
    std::atomic<size_t> next{0};
    std::vector<std::exception_ptr> errors(std::max(1u, std::thread::hardware_concurrency()));
    std::vector<std::thread> workers;
    for (size_t w = 0; w < errors.size(); ++w)
        workers.emplace_back([&, w] {
            try {
                for (size_t i; (i = next++) < all.size();) {
                    auto pixels = read_digit_png(all[i]->file);
                    std::copy(pixels.begin(), pixels.end(), result.data.begin() + i * side * side);
                    all[i]->slot = int64_t(i);
                }
            } catch (...) {
                errors[w] = std::current_exception();
                next = all.size();
            }
        });
    for (auto &t : workers)
        t.join();
    for (auto &e : errors)
        if (e)
            std::rethrow_exception(e);
    return result;
}

inline void shuffle_digits(std::vector<DigitExample> &rows, uint32_t seed) {
    std::sort(rows.begin(), rows.end(), [](const auto &a, const auto &b) { return a.file < b.file; });
    std::mt19937 rng(seed);
    std::shuffle(rows.begin(), rows.end(), rng);
}

struct DigitHoldout {
    std::vector<DigitExample> train, validation;
};

// NIST's .mit files map each class PNG back to the originating writer and form.
inline DigitHoldout digit_holdout(const std::filesystem::path &root, int trainingSeed) {
    std::map<std::string, std::vector<DigitExample>> writers;
    int total = 0;
    for (int label = 0; label < 10; ++label) {
        auto cls = "3" + std::to_string(label);
        for (char partition : std::string_view("012367")) {
            auto hsf = std::string("hsf_") + partition;
            auto index = root / "writer-index" / cls / (hsf + ".mit");
            std::ifstream in(index);
            int declared;
            require(bool(in >> declared) && declared > 0,
                    "Missing writer index: " + index.string() + " (run fetch-sd19.sh)");
            std::string file, origin;
            int count = 0;
            while (in >> file >> origin) {
                auto writerEnd = origin.find('_');
                require(origin.starts_with("f") && writerEnd < origin.find('/'),
                        "Invalid writer path: " + origin);
                writers[origin.substr(0, writerEnd)].push_back(
                    {root / "by_class" / cls / hsf / file, label});
                ++count;
            }
            require(count == declared, "Incomplete writer index: " + index.string());
            total += count;
        }
    }
    // A fixed random writer order keeps split membership independent of model seeds.
    std::mt19937 rng(17);
    std::vector<std::pair<uint32_t, std::string>> order;
    for (const auto &[writer, images] : writers)
        order.emplace_back(rng(), writer);
    std::sort(order.begin(), order.end());
    // Reach the nearest whole-image 20% with whole writers (0/1 subset sum).
    const int target = (total + 2) / 5;
    std::vector<int> parent(target + 1, -1);
    parent[0] = 0;
    for (int i = 0; i < static_cast<int>(order.size()) && parent[target] < 0; ++i) {
        const int count = writers.at(order[i].second).size();
        for (int n = target; n >= count; --n)
            if (parent[n] < 0 && parent[n - count] >= 0)
                parent[n] = i;
    }
    require(target > 0 && parent[target] >= 0, "No whole-writer subset matches the validation size");
    std::vector<bool> heldOut(order.size());
    for (int n = target; n > 0;) {
        int i = parent[n];
        heldOut[i] = true;
        n -= writers.at(order[i].second).size();
    }
    DigitHoldout result;
    result.train.reserve(total - target);
    result.validation.reserve(target);
    for (size_t i = 0; i < order.size(); ++i) {
        auto &group = writers.at(order[i].second);
        auto &rows = heldOut[i] ? result.validation : result.train;
        std::move(group.begin(), group.end(), std::back_inserter(rows));
    }
    shuffle_digits(result.train, trainingSeed);
    shuffle_digits(result.validation, 0);
    return result;
}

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
    shuffle_digits(rows, training ? seed : 0);
    return rows;
}
} // namespace centi
