#pragma once
// A sheet of drawings in a PNG file, in rows of ten, gray between them, under the digit asked for in each column
// and after the number of the sample of each row, in white margins.
#include "records.hpp"
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <png.h>
#include <string>
#include <vector>

namespace centi {
namespace glyphs {
// A 5 × 7 bitmap font for the labels of a sheet: per glyph seven rows, bit 4 the leftmost column.
inline constexpr int GlyphW = 5, GlyphH = 7;
inline constexpr uint8_t Digits[10][GlyphH] = {
    {0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E}, {0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E},
    {0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F}, {0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E},
    {0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02}, {0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E},
    {0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E}, {0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08},
    {0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E}, {0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C}};
inline constexpr uint8_t Letters[26][GlyphH] = {
    {0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F}, {0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x1E}, // a b
    {0x00, 0x00, 0x0E, 0x10, 0x10, 0x11, 0x0E}, {0x01, 0x01, 0x0D, 0x13, 0x11, 0x11, 0x0F}, // c d
    {0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E}, {0x06, 0x09, 0x08, 0x1C, 0x08, 0x08, 0x08}, // e f
    {0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x0E}, {0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x11}, // g h
    {0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E}, {0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0C}, // i j
    {0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12}, {0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E}, // k l
    {0x00, 0x00, 0x1A, 0x15, 0x15, 0x11, 0x11}, {0x00, 0x00, 0x16, 0x19, 0x11, 0x11, 0x11}, // m n
    {0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E}, {0x00, 0x00, 0x1E, 0x11, 0x1E, 0x10, 0x10}, // o p
    {0x00, 0x00, 0x0D, 0x13, 0x0F, 0x01, 0x01}, {0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10}, // q r
    {0x00, 0x00, 0x0E, 0x10, 0x0E, 0x01, 0x1E}, {0x08, 0x08, 0x1C, 0x08, 0x08, 0x09, 0x06}, // s t
    {0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D}, {0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04}, // u v
    {0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A}, {0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11}, // w x
    {0x00, 0x00, 0x11, 0x11, 0x0F, 0x01, 0x0E}, {0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F}}; // y z
} // namespace glyphs

class Sheet {
  public:
    // A sheet of `count` drawings of height × width bytes.
    Sheet(int64_t count, int64_t height, int64_t width)
        : drawingHeight(height), drawingWidth(width), columns(std::min<int64_t>(10, count)) {
        const std::string across = "asked digit", down = "sample";
        const int64_t rows = (count + columns - 1) / columns;
        const int64_t gridHeight = rows * (height + Gap) - Gap, gridWidth = columns * (width + Gap) - Gap;
        top = 2 * (Margin + TextHeight) + Margin;
        left = Margin + TextHeight + Margin + text_width(std::to_string(rows)) + Margin;
        sheetHeight = top + std::max(gridHeight, text_width(down)) + Margin;
        sheetWidth = left + std::max(gridWidth, text_width(across)) + Margin;
        gray.assign(sheetHeight * sheetWidth, 255);
        for (int64_t y = 0; y < gridHeight; ++y)
            std::fill_n(gray.begin() + (top + y) * sheetWidth + left, gridWidth, uint8_t(128));
        text(across, Margin, left + std::max<int64_t>(0, gridWidth - text_width(across)) / 2, false);
        for (int64_t column = 0; column < columns; ++column) {
            const auto digit = std::to_string(column);
            text(digit, 2 * Margin + TextHeight, left + column * (width + Gap) + (width - text_width(digit)) / 2, false);
        }
        text(down, top + std::max<int64_t>(0, gridHeight - text_width(down)) / 2, Margin, true);
        for (int64_t row = 0; row < rows; ++row) {
            const auto number = std::to_string(row + 1);
            text(number, top + row * (height + Gap) + (height - TextHeight) / 2, left - Margin - text_width(number), false);
        }
    }
    // Drawing `index` of the sheet, height × width bytes.
    void put(int64_t index, const uint8_t *image) {
        const int64_t y = top + index / columns * (drawingHeight + Gap), x = left + index % columns * (drawingWidth + Gap);
        for (int64_t row = 0; row < drawingHeight; ++row)
            std::memcpy(gray.data() + (y + row) * sheetWidth + x, image + row * drawingWidth, drawingWidth);
    }
    void write(const std::string &file) const {
        std::vector<uint8_t> colors;
        for (uint8_t value : gray)
            colors.insert(colors.end(), 3, value);
        png_image image{};
        image.version = PNG_IMAGE_VERSION;
        image.width = png_uint_32(sheetWidth);
        image.height = png_uint_32(sheetHeight);
        image.format = PNG_FORMAT_RGB;
        require(png_image_write_to_file(&image, file.c_str(), 0, colors.data(), 0, nullptr), image.message);
    }

  private:
    static constexpr int64_t TextScale = 3, TextHeight = glyphs::GlyphH * TextScale, Margin = 8, Gap = 4;
    int64_t drawingHeight, drawingWidth, columns, top, left, sheetHeight, sheetWidth;
    std::vector<uint8_t> gray;

    // The width in pixels of `words` at TextScale: GlyphW columns and one blank per character.
    static int64_t text_width(const std::string &words) {
        return std::max<int64_t>(0, int64_t(words.size()) * (glyphs::GlyphW + 1) - 1) * TextScale;
    }
    // `words` (digits, lowercase letters and spaces) in black, the top left corner at (y, x). Upright they read
    // left to right; turned, bottom to top from (y, x) as the top left corner after the turn.
    void text(const std::string &words, int64_t y, int64_t x, bool turned) {
        const int64_t width = text_width(words);
        for (size_t position = 0; position < words.size(); ++position) {
            const char letter = words[position];
            require(letter == ' ' || std::isdigit(letter) || std::islower(letter), std::string("No glyph for ") + letter);
            if (letter == ' ')
                continue;
            const uint8_t *glyph = std::isdigit(letter) ? glyphs::Digits[letter - '0'] : glyphs::Letters[letter - 'a'];
            for (int64_t down = 0; down < TextHeight; ++down)
                for (int64_t across = 0; across < glyphs::GlyphW * TextScale; ++across) {
                    if (!(glyph[down / TextScale] >> (glyphs::GlyphW - 1 - across / TextScale) & 1))
                        continue;
                    const int64_t along = int64_t(position) * (glyphs::GlyphW + 1) * TextScale + across;
                    const int64_t row = turned ? y + width - 1 - along : y + down, column = turned ? x + down : x + along;
                    gray[row * sheetWidth + column] = 0;
                }
        }
    }
};
} // namespace centi
