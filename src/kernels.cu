// Copyright 2026 CUDA at Scale course project.

#include "kernels.h"

namespace batchfilter {

// 5x5 Gaussian weights, read by every thread, so kept in constant memory.
__constant__ float c_gaussian[25];

__device__ inline int ClampIndex(int value, int low, int high) {
  return value < low ? low : (value > high ? high : value);
}

// Reads a pixel, repeating the border pixels for out-of-range positions.
__device__ inline int PixelAt(const unsigned char* image, int x, int y,
                              int width, int height) {
  return image[ClampIndex(y, 0, height - 1) * width +
               ClampIndex(x, 0, width - 1)];
}

// One thread per output pixel: 5x5 Gaussian blur.
__global__ void GaussianBlurKernel(const unsigned char* input,
                                   unsigned char* output, int width,
                                   int height) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  float sum = 0.0f;
  for (int dy = -2; dy <= 2; ++dy) {
    for (int dx = -2; dx <= 2; ++dx) {
      sum += c_gaussian[(dy + 2) * 5 + (dx + 2)] *
             static_cast<float>(PixelAt(input, x + dx, y + dy, width, height));
    }
  }
  output[y * width + x] =
      static_cast<unsigned char>(fminf(sum + 0.5f, 255.0f));
}

// One thread per output pixel: Sobel gradient magnitude, optional threshold.
__global__ void SobelKernel(const unsigned char* input, unsigned char* output,
                            int width, int height, int threshold) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  const int top_left = PixelAt(input, x - 1, y - 1, width, height);
  const int top = PixelAt(input, x, y - 1, width, height);
  const int top_right = PixelAt(input, x + 1, y - 1, width, height);
  const int left = PixelAt(input, x - 1, y, width, height);
  const int right = PixelAt(input, x + 1, y, width, height);
  const int bottom_left = PixelAt(input, x - 1, y + 1, width, height);
  const int bottom = PixelAt(input, x, y + 1, width, height);
  const int bottom_right = PixelAt(input, x + 1, y + 1, width, height);
  const int gx = -top_left - 2 * left - bottom_left + top_right + 2 * right +
                 bottom_right;
  const int gy = -top_left - 2 * top - top_right + bottom_left + 2 * bottom +
                 bottom_right;
  const float magnitude = sqrtf(static_cast<float>(gx * gx + gy * gy));
  int value = min(static_cast<int>(magnitude + 0.5f), 255);
  if (threshold > 0) value = (value >= threshold) ? 255 : 0;
  output[y * width + x] = static_cast<unsigned char>(value);
}

// One thread per pixel: photographic negative.
__global__ void InvertKernel(const unsigned char* input, unsigned char* output,
                             int width, int height) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  output[y * width + x] = static_cast<unsigned char>(255 - input[y * width + x]);
}

bool ParseFilterType(const std::string& name, FilterType* type) {
  if (name == "blur") {
    *type = FilterType::kBlur;
  } else if (name == "sobel") {
    *type = FilterType::kSobel;
  } else if (name == "edges") {
    *type = FilterType::kEdges;
  } else if (name == "invert") {
    *type = FilterType::kInvert;
  } else {
    return false;
  }
  return true;
}

cudaError_t InitGaussianKernel() {
  const float kTaps[5] = {1.0f, 4.0f, 6.0f, 4.0f, 1.0f};
  float weights[25];
  for (int row = 0; row < 5; ++row) {
    for (int col = 0; col < 5; ++col) {
      weights[row * 5 + col] = kTaps[row] * kTaps[col] / 256.0f;
    }
  }
  return cudaMemcpyToSymbol(c_gaussian, weights, sizeof(weights));
}

cudaError_t RunFilterOnDevice(FilterType type, const unsigned char* d_in,
                              unsigned char* d_tmp, unsigned char* d_out,
                              int width, int height, int threshold,
                              int block_size) {
  const dim3 block(block_size, block_size);
  const dim3 grid((width + block.x - 1) / block.x,
                  (height + block.y - 1) / block.y);
  switch (type) {
    case FilterType::kBlur:
      GaussianBlurKernel<<<grid, block>>>(d_in, d_out, width, height);
      break;
    case FilterType::kSobel:
      SobelKernel<<<grid, block>>>(d_in, d_out, width, height, threshold);
      break;
    case FilterType::kEdges:
      GaussianBlurKernel<<<grid, block>>>(d_in, d_tmp, width, height);
      SobelKernel<<<grid, block>>>(d_tmp, d_out, width, height, threshold);
      break;
    case FilterType::kInvert:
      InvertKernel<<<grid, block>>>(d_in, d_out, width, height);
      break;
  }
  return cudaGetLastError();
}

}  // namespace batchfilter
