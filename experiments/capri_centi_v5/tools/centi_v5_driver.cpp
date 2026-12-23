// One gradient of centi-v5 (C++) on images and labels from files, for `matches_cpp` of src/reference.rs:
//   centi_v5_driver width heads depth inner height image_width seed fp32|tf32|bf16 images.bin labels.bin out.bin
// It writes the four loss sums as doubles, then the first parameters and the gradient as floats. Built from the
// sources of capri_centi_image_recognize, with S that directory:
//   nvcc -O2 -std=c++20 -arch=sm_120 -I$S tools/centi_v5_driver.cpp $S/v5.cu $S/v5_ffn.cu $S/v5_qkv.cu $S/v5_out.cu \
//     $S/v5_wgrad.cu $S/v5_logits.cu $S/two_pass_attention.cu $S/two_pass_mma.cu $S/flash_mma.cu $S/two_pass_rows.cu \
//     -lcublas -o centi_v5_driver
#include "v5.hpp"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
int main(int argc, char **argv) {
    if (argc != 12) {
        std::fprintf(stderr, "usage: centi_v5_driver width heads depth inner height image_width seed precision "
                             "images.bin labels.bin out.bin\n");
        return 2;
    }
    centi_v5::Config config;
    config.d = std::stoi(argv[1]), config.heads = std::stoi(argv[2]), config.depth = std::stoi(argv[3]);
    config.inner = std::stoi(argv[4]), config.loops = 1, config.version = 5;
    const int height = std::stoi(argv[5]), width = std::stoi(argv[6]);
    const uint32_t seed = uint32_t(std::stoul(argv[7]));
    const std::string precision = argv[8];
    std::ifstream image_file(argv[9], std::ios::binary), label_file(argv[10], std::ios::binary);
    std::vector<uint8_t> images((std::istreambuf_iterator<char>(image_file)), {});
    std::vector<char> label_bytes((std::istreambuf_iterator<char>(label_file)), {});
    const int batch = int(label_bytes.size() / 4);
    std::vector<int> labels(batch);
    std::memcpy(labels.data(), label_bytes.data(), label_bytes.size());
    auto *network = centi_v5::create(config, height, width, batch, 4096, seed, 0);
    centi_v5::tf32(network, precision == "tf32");
    centi_v5::bf16(network, precision == "bf16");
    const auto update = centi_v5::gradient(network, images.data(), labels.data(), batch, false);
    const auto parameters = centi_v5::parameters(network);
    const auto gradient = centi_v5::gradient_values(network);
    std::ofstream output(argv[11], std::ios::binary);
    output.write(reinterpret_cast<const char *>(update.sums), 4 * sizeof(double));
    output.write(reinterpret_cast<const char *>(parameters.data()), parameters.size() * sizeof(float));
    output.write(reinterpret_cast<const char *>(gradient.data()), gradient.size() * sizeof(float));
    std::printf("sums %.9g %.9g %.9g %.9g distinct %d parameters %zu\n", update.sums[0], update.sums[1],
                update.sums[2], update.sums[3], update.distinct, parameters.size());
    centi_v5::destroy(network);
}
