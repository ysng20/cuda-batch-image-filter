// Copyright 2026 CUDA at Scale course project.
//
// CPU versions of the GPU filters, used only to verify GPU output.

#ifndef SRC_CPU_REFERENCE_H_
#define SRC_CPU_REFERENCE_H_

#include "image_io.h"
#include "kernels.h"

namespace batchfilter {

// Applies the same filter as RunFilterOnDevice, but on the CPU.
void RunFilterOnCpu(FilterType type, const GrayImage& input, int threshold,
                    GrayImage* output);

}  // namespace batchfilter

#endif  // SRC_CPU_REFERENCE_H_
