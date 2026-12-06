// Copyright 2026 CUDA at Scale course project.
//
// CUDA image filters: Gaussian blur, Sobel edge detection and invert.

#ifndef SRC_KERNELS_H_
#define SRC_KERNELS_H_

#include <cuda_runtime.h>

#include <string>

namespace batchfilter {

enum class FilterType { kBlur, kSobel, kEdges, kInvert };

// Converts "blur", "sobel", "edges" or "invert" to a FilterType.
// Returns false for an unknown name.
bool ParseFilterType(const std::string& name, FilterType* type);

// Copies the 5x5 Gaussian weights into GPU constant memory. Call once.
cudaError_t InitGaussianKernel();

// Runs the filter on an image already in device memory. All three buffers
// must hold width * height bytes. d_tmp is used by the two-step pipeline.
cudaError_t RunFilterOnDevice(FilterType type, const unsigned char* d_in,
                              unsigned char* d_tmp, unsigned char* d_out,
                              int width, int height, int threshold,
                              int block_size);

}  // namespace batchfilter

#endif  // SRC_KERNELS_H_
