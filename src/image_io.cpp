// Copyright 2026 CUDA at Scale course project.

#include "image_io.h"

#include <cctype>
#include <fstream>
#include <stdexcept>

namespace batchfilter {
namespace {

// Reads the next whitespace-separated header token, skipping # comments.
bool ReadToken(std::istream* in, std::string* token) {
  token->clear();
  char c;
  while (in->get(c)) {
    if (c == '#' && token->empty()) {
      std::string comment;
      std::getline(*in, comment);
      continue;
    }
    if (std::isspace(static_cast<unsigned char>(c))) {
      if (!token->empty()) return true;
      continue;
    }
    token->push_back(c);
  }
  return !token->empty();
}

}  // namespace

bool ReadPnm(const std::string& path, GrayImage* image, std::string* error) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    *error = "cannot open file";
    return false;
  }
  std::string magic, width_text, height_text, maxval_text;
  if (!ReadToken(&in, &magic) || !ReadToken(&in, &width_text) ||
      !ReadToken(&in, &height_text) || !ReadToken(&in, &maxval_text)) {
    *error = "incomplete header";
    return false;
  }
  if (magic != "P5" && magic != "P6") {
    *error = "unsupported format " + magic;
    return false;
  }
  int maxval = 0;
  try {
    image->width = std::stoi(width_text);
    image->height = std::stoi(height_text);
    maxval = std::stoi(maxval_text);
  } catch (const std::exception&) {
    *error = "invalid header numbers";
    return false;
  }
  if (image->width <= 0 || image->height <= 0 || maxval != 255) {
    *error = "unsupported size or maxval";
    return false;
  }
  const size_t num_pixels =
      static_cast<size_t>(image->width) * static_cast<size_t>(image->height);
  const size_t channels = (magic == "P6") ? 3 : 1;
  std::vector<unsigned char> raw(num_pixels * channels);
  in.read(reinterpret_cast<char*>(raw.data()),
          static_cast<std::streamsize>(raw.size()));
  if (in.gcount() != static_cast<std::streamsize>(raw.size())) {
    *error = "file is truncated";
    return false;
  }
  if (channels == 1) {
    image->pixels.swap(raw);
    return true;
  }
  image->pixels.resize(num_pixels);
  for (size_t i = 0; i < num_pixels; ++i) {
    const float luma = 0.299f * raw[3 * i] + 0.587f * raw[3 * i + 1] +
                       0.114f * raw[3 * i + 2];
    image->pixels[i] = static_cast<unsigned char>(luma + 0.5f);
  }
  return true;
}

bool WritePgm(const std::string& path, const GrayImage& image) {
  std::ofstream out(path, std::ios::binary);
  if (!out) return false;
  out << "P5\n" << image.width << " " << image.height << "\n255\n";
  out.write(reinterpret_cast<const char*>(image.pixels.data()),
            static_cast<std::streamsize>(image.pixels.size()));
  return out.good();
}

}  // namespace batchfilter
