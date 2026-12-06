// Copyright 2026 CUDA at Scale course project.

#include "cpu_reference.h"

#include <algorithm>
#include <cmath>

namespace batchfilter {
namespace {

const float kTaps[5] = {1.0f, 4.0f, 6.0f, 4.0f, 1.0f};

int Clamp(int value, int low, int high) {
  return std::min(std::max(value, low), high);
}

int At(const GrayImage& image, int x, int y) {
  const int cx = Clamp(x, 0, image.width - 1);
  const int cy = Clamp(y, 0, image.height - 1);
  return image.pixels[static_cast<size_t>(cy) * image.width + cx];
}

void PrepareOutput(const GrayImage& input, GrayImage* output) {
  output->width = input.width;
  output->height = input.height;
  output->pixels.assign(input.pixels.size(), 0);
}

void CpuBlur(const GrayImage& input, GrayImage* output) {
  PrepareOutput(input, output);
  for (int y = 0; y < input.height; ++y) {
    for (int x = 0; x < input.width; ++x) {
      float sum = 0.0f;
      for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
          const float weight = kTaps[dy + 2] * kTaps[dx + 2] / 256.0f;
          sum += weight * static_cast<float>(At(input, x + dx, y + dy));
        }
      }
      output->pixels[static_cast<size_t>(y) * input.width + x] =
          static_cast<unsigned char>(std::min(sum + 0.5f, 255.0f));
    }
  }
}

void CpuSobel(const GrayImage& input, int threshold, GrayImage* output) {
  PrepareOutput(input, output);
  for (int y = 0; y < input.height; ++y) {
    for (int x = 0; x < input.width; ++x) {
      const int gx = -At(input, x - 1, y - 1) - 2 * At(input, x - 1, y) -
                     At(input, x - 1, y + 1) + At(input, x + 1, y - 1) +
                     2 * At(input, x + 1, y) + At(input, x + 1, y + 1);
      const int gy = -At(input, x - 1, y - 1) - 2 * At(input, x, y - 1) -
                     At(input, x + 1, y - 1) + At(input, x - 1, y + 1) +
                     2 * At(input, x, y + 1) + At(input, x + 1, y + 1);
      const float magnitude =
          std::sqrt(static_cast<float>(gx * gx + gy * gy));
      int value = std::min(static_cast<int>(magnitude + 0.5f), 255);
      if (threshold > 0) value = (value >= threshold) ? 255 : 0;
      output->pixels[static_cast<size_t>(y) * input.width + x] =
          static_cast<unsigned char>(value);
    }
  }
}

void CpuInvert(const GrayImage& input, GrayImage* output) {
  PrepareOutput(input, output);
  for (size_t i = 0; i < input.pixels.size(); ++i) {
    output->pixels[i] = static_cast<unsigned char>(255 - input.pixels[i]);
  }
}

}  // namespace

void RunFilterOnCpu(FilterType type, const GrayImage& input, int threshold,
                    GrayImage* output) {
  switch (type) {
    case FilterType::kBlur:
      CpuBlur(input, output);
      break;
    case FilterType::kSobel:
      CpuSobel(input, threshold, output);
      break;
    case FilterType::kEdges: {
      GrayImage blurred;
      CpuBlur(input, &blurred);
      CpuSobel(blurred, threshold, output);
      break;
    }
    case FilterType::kInvert:
      CpuInvert(input, output);
      break;
  }
}

}  // namespace batchfilter
