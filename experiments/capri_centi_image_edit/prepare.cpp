#include "rgb.hpp"
#include <algorithm>
#include <arrow/api.h>
#include <arrow/io/file.h>
#include <parquet/arrow/reader.h>
#include <png.h>
#include <iostream>
#include <numeric>
#include <unistd.h>

namespace fs = std::filesystem;
using namespace centi;

template <class T> T checked(arrow::Result<T> r) {
    require(r.ok(), r.status().ToString());
    return std::move(r).ValueUnsafe();
}
static std::shared_ptr<arrow::BinaryArray> images(const arrow::RecordBatch &batch, const char *name) {
    auto col = std::dynamic_pointer_cast<arrow::StructArray>(batch.GetColumnByName(name));
    require(bool(col), std::string("Missing image: ") + name);
    auto bytes = std::dynamic_pointer_cast<arrow::BinaryArray>(col->GetFieldByName("bytes"));
    require(bool(bytes) && bytes->null_count() == 0 && col->null_count() == 0,
            "Missing embedded image bytes");
    return bytes;
}
static int append(std::ostream &out, const fs::path &path, int w, int h) {
    auto input = checked(arrow::io::ReadableFile::Open(path.string()));
    auto reader = checked(parquet::arrow::OpenFile(input, arrow::default_memory_pool()));
    reader->set_batch_size(4);
    auto meta = reader->parquet_reader()->metadata();
    std::vector<int> groups(meta->num_row_groups()), columns;
    std::iota(groups.begin(), groups.end(), 0);
    for (int i = 0; i < meta->num_columns(); ++i) {
        auto key = meta->schema()->Column(i)->path()->ToDotString();
        if (key == "source.bytes" || key == "target.bytes" || key == "edit_instruction")
            columns.push_back(i);
    }
    require(columns.size() == 3, "Expected source, target and edit_instruction in " + path.string());
    auto stream = checked(reader->GetRecordBatchReader(groups, columns));
    int rows = 0;
    while (auto batch = checked(stream->Next())) {
        auto text =
            std::dynamic_pointer_cast<arrow::StringArray>(batch->GetColumnByName("edit_instruction"));
        require(bool(text) && text->null_count() == 0, "Missing instructions");
        auto src = images(*batch, "source"), dst = images(*batch, "target");
        for (int i = 0; i < batch->num_rows(); ++i) {
            auto instruction = text->GetView(i);
            write32(out, instruction.size());
            out.write(instruction.data(), instruction.size());
            for (auto col : {src, dst}) {
                auto rgb = resized_png(col->GetView(i), w, h);
                out.write(reinterpret_cast<const char *>(rgb.data()), rgb.size());
            }
            ++rows;
        }
    }
    return rows;
}

int main(int argc, char **argv) try {
    require(argc == 5, "Usage: centi-prepare SCENE_PARQUET_DIR NEW_OUTPUT_DIR WIDTH HEIGHT");
    const fs::path input = argv[1], output = argv[2];
    int w = number(argv[3], 4096), h = number(argv[4], 4096);
    require(!fs::exists(output), "Output already exists: " + output.string());
    fs::path tmp = output.string() + ".tmp." + std::to_string(getpid());
    require(fs::create_directories(tmp), "Cannot create temporary output");
    try {
        for (std::string split : {"train", "test"}) {
            std::vector<fs::path> files;
            for (auto &f : fs::directory_iterator(input))
                if (f.path().extension() == ".parquet" &&
                    f.path().filename().string().starts_with(split + "-"))
                    files.push_back(f.path());
            require(!files.empty(), "No " + split + " shards under " + input.string());
            std::sort(files.begin(), files.end());
            std::ofstream out(tmp / (split + ".cen"), std::ios::binary);
            out.exceptions(std::ios::failbit | std::ios::badbit);
            out.write("CEN1", 4);
            write32(out, w);
            write32(out, h);
            int rows = 0;
            for (auto &file : files)
                rows += append(out, file, w, h);
            out.close();
            require(rows > 0, "Empty " + split);
            std::cout << split << " " << rows << " pairs at " << w << "x" << h << "\n";
        }
        fs::rename(tmp, output);
    } catch (...) {
        fs::remove_all(tmp);
        throw;
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
