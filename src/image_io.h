// Copyright 2026 CUDA at Scale course project.
//
// Minimal reader/writer for binary PGM (P5) and PPM (P6) images.

#ifndef SRC_IMAGE_IO_H_
#define SRC_IMAGE_IO_H_

#include <string>
#include <vector>

namespace batchfilter {

// 8-bit single-channel image stored row by row.
struct GrayImage {
  int width = 0;
  int height = 0;
  std::vector<unsigned char> pixels;
};

// Reads a binary PGM (P5) or PPM (P6) file with maxval 255. Colour images
// are converted to grayscale. Returns false and fills *error on failure.
bool ReadPnm(const std::string& path, GrayImage* image, std::string* error);

// Writes the image as a binary PGM (P5) file. Returns false on failure.
bool WritePgm(const std::string& path, const GrayImage& image);

}  // namespace batchfilter

#endif  // SRC_IMAGE_IO_H_
