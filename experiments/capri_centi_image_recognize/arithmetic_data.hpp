#pragma once
#include "sd19.hpp"
#include <numeric>
#include <set>

extern "C" void centi_expression_rgb(const uint8_t *, const uint8_t *, uint32_t, uint64_t, size_t, uint8_t *);
extern "C" void centi_numeral_rgb(size_t, size_t, uint8_t *);

namespace centi {
constexpr int Modulus = 7;
constexpr char ArithmeticInstruction[] = "mod 7";
constexpr std::string_view Operators = "+-*/";

struct Expression {
    int64_t left, right;
    int op;
};
inline int residue(int left, int right, int op) {
    int value;
    switch (op) {
    case 0:
        value = left + right;
        break;
    case 1:
        value = left - right;
        break;
    case 2:
        value = left * right;
        break;
    case 3:
        require(right != 0, "Division by zero");
        value = left / right;
        break;
    default:
        throw std::runtime_error("Unknown operation");
    }
    return (value % Modulus + Modulus) % Modulus;
}
inline uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
struct ArithmeticCorpus {
    std::vector<DigitExample> scans;
    std::vector<int64_t> nonzero;
    int64_t size, stride, offset;
    uint64_t fingerprint = 14695981039346656037ULL, seed;

    ArithmeticCorpus(std::vector<DigitExample> rows, uint64_t dataSeed, const std::filesystem::path &root)
        : scans(std::move(rows)), seed(dataSeed) {
        for (size_t i = 0; i < scans.size(); ++i) {
            if (scans[i].label != 0)
                nonzero.push_back(i);
            for (unsigned char c : scans[i].file.lexically_relative(root).generic_string())
                fingerprint = (fingerprint ^ c) * 1099511628211ULL;
            fingerprint = (fingerprint ^ (128 + scans[i].label)) * 1099511628211ULL;
        }
        const __int128 n = scans.size();
        const __int128 records = n * (3 * n + nonzero.size());
        require(records > 0 && records <= INT64_MAX, "Arithmetic corpus exceeds 64-bit indexing");
        size = static_cast<int64_t>(records);
        stride = mix64(seed) % size;
        while (std::gcd(stride, size) != 1)
            stride = (stride + 1) % size;
        offset = mix64(seed + 1) % size;
    }

    Expression at(int64_t ordinal) const {
        require(ordinal >= 0 && ordinal < size, "Arithmetic ordinal outside split");
        int64_t k = (static_cast<__int128>(ordinal) * stride + offset) % size;
        int64_t n = scans.size(), pairs = n * n;
        int op = k / pairs;
        k %= pairs;
        if (op == 3)
            return {k / int64_t(nonzero.size()), nonzero[k % nonzero.size()], op};
        return {k / n, k % n, op};
    }

    Sample example(const Expression &e, int side) const {
        auto &a = scans[e.left], &b = scans[e.right];
        auto left = read_digit_png(a.file), right = read_digit_png(b.file);
        auto seedForSign = mix64(seed ^ (4 * (uint64_t(e.left) * scans.size() + e.right) + e.op));
        Sample s;
        s.text = ArithmeticInstruction;
        s.source.resize(9 * side * side);
        s.target.resize(s.source.size());
        centi_expression_rgb(left.data(), right.data(), e.op, seedForSign, side, s.source.data());
        centi_numeral_rgb(residue(a.label, b.label, e.op), side, s.target.data());
        return s;
    }
};

inline void check_arithmetic_index() {
    std::vector<DigitExample> rows{{"a", 0}, {"b", 0}, {"c", 2}, {"d", 7}, {"e", 9}};
    ArithmeticCorpus pool(rows, 123, ".");
    std::set<std::tuple<int64_t, int64_t, int>> seen;
    for (int64_t i = 0; i < pool.size; ++i) {
        auto e = pool.at(i);
        require(e.op != 3 || rows[e.right].label != 0, "Invalid divisor in enumeration");
        require(seen.emplace(e.left, e.right, e.op).second, "Repeated arithmetic record");
    }
    require(seen.size() == (3 * 25 + 5 * 3) && residue(2, 7, 1) == 2 && residue(7, 2, 3) == 3 &&
                residue(9, 9, 2) == 4,
            "Arithmetic coverage or labels differ");
}
} // namespace centi
