#pragma once
#include "records.hpp"
#include <memory>

extern "C" {
struct CentiDiv97;
CentiDiv97 *centi_div97_open(const char *, bool, size_t, uint32_t, uint64_t, size_t *, uint64_t *, char *);
void centi_div97_close(CentiDiv97 *);
bool centi_div97_skip(CentiDiv97 *, size_t, size_t, char *);
size_t centi_div97_batch(CentiDiv97 *, size_t, char *);
bool centi_div97_example(const CentiDiv97 *, size_t, uint32_t *, uint8_t *, uint8_t *);
bool centi_div97_gallery(const CentiDiv97 *, size_t, uint8_t *, char *);
}

namespace centi {
constexpr int Modulus = 97;
constexpr char ArithmeticInstruction[] = "divide mod 97";
struct DivisionExample {
    std::array<uint32_t, 3> equation;
    Sample sample;
};

class DivisionCorpus {
    int side;
    std::unique_ptr<CentiDiv97, decltype(&centi_div97_close)> stream{nullptr, centi_div97_close};
    std::array<char, 512> error{};

  public:
    size_t size;
    uint64_t fingerprint;
    DivisionCorpus(const std::filesystem::path &root, bool heldout, int panel, uint32_t splitSeed,
                   uint64_t renderSeed)
        : side(panel) {
        stream.reset(centi_div97_open(root.c_str(), heldout, side, splitSeed, renderSeed, &size, &fingerprint,
                                      error.data()));
        require(bool(stream), error.data());
    }
    void skip(size_t count, size_t batch) {
        const bool ok = centi_div97_skip(stream.get(), count, batch, error.data());
        require(ok, error.data());
    }
    size_t batch(size_t requested) {
        auto count = centi_div97_batch(stream.get(), requested, error.data());
        require(count > 0, error.data());
        return count;
    }
    DivisionExample example(size_t i) const {
        DivisionExample ex;
        ex.sample.text = ArithmeticInstruction;
        ex.sample.source.resize(9 * side * side);
        ex.sample.target.resize(ex.sample.source.size());
        require(centi_div97_example(stream.get(), i, ex.equation.data(), ex.sample.source.data(),
                                    ex.sample.target.data()),
                "Division example outside current batch");
        return ex;
    }
    std::vector<uint8_t> gallery(size_t variants) {
        std::vector<uint8_t> out(Modulus * variants * side * side);
        const bool ok = centi_div97_gallery(stream.get(), variants, out.data(), error.data());
        require(ok, error.data());
        return out;
    }
};
} // namespace centi
