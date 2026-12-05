#pragma once
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace centi {
inline void require(bool ok, const std::string &message) {
    if (!ok)
        throw std::runtime_error(message);
}
inline uint32_t number(const std::string &str, uint32_t limit = 1000000) {
    size_t end = 0;
    auto value = std::stoll(str, &end);
    require(end == str.size() && value > 0 && value <= limit, "Invalid positive number: " + str);
    return static_cast<uint32_t>(value);
}
inline void write32(std::ostream &out, uint32_t value) {
    for (int i = 0; i < 4; ++i)
        out.put(char(value >> (8 * i)));
}
inline uint32_t read32(std::istream &in) {
    uint32_t value = 0;
    for (int i = 0; i < 4; ++i) {
        int byte = in.get();
        require(byte != EOF, "Truncated dataset");
        value |= uint32_t(byte) << (8 * i);
    }
    return value;
}
struct Sample {
    std::string text;
    std::vector<uint8_t> source, target;
};
struct Data {
    int width, height;
    std::vector<Sample> rows;
};

inline Data read_data(const std::filesystem::path &file) {
    std::ifstream in(file, std::ios::binary);
    std::array<char, 4> magic{};
    in.read(magic.data(), 4);
    require(std::string(magic.data(), 4) == "CEN1", "Invalid dataset: " + file.string());
    uint32_t w = read32(in), h = read32(in);
    require(w && h && uint64_t(w) * h <= (1U << 24), "Invalid dataset dimensions");
    Data data{int(w), int(h), {}};
    while (in.peek() != EOF) {
        const auto n = read32(in);
        require(n <= (1U << 22), "Instruction exceeds dataset record limit");
        Sample r;
        r.text.resize(n);
        in.read(r.text.data(), n);
        for (auto *img : {&r.source, &r.target}) {
            img->resize(size_t(w) * h * 3);
            in.read(reinterpret_cast<char *>(img->data()), img->size());
        }
        require(bool(in), "Truncated record in " + file.string());
        data.rows.push_back(std::move(r));
    }
    require(!data.rows.empty(), "Empty split: " + file.string());
    return data;
}
} // namespace centi
