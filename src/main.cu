// Copyright 2026 CUDA at Scale course project.
//
// batch_filter: applies a GPU image filter (Gaussian blur, Sobel edges,
// blur + Sobel pipeline, or invert) to every PGM/PPM image in a folder,
// writes the results, and logs per-image GPU timing.

#include <cuda_runtime.h>
#include <dirent.h>
#include <sys/stat.h>
#include <sys/types.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "cpu_reference.h"
#include "image_io.h"
#include "kernels.h"

namespace batchfilter {
namespace {

struct Options {
  std::string input_dir;
  std::string output_dir;
  std::string log_path = "logs/run_log.txt";
  std::string filter_name = "edges";
  FilterType filter = FilterType::kEdges;
  int threshold = 0;
  int block_size = 16;
  bool verify = false;
};

void PrintUsage(const char* program) {
  std::printf(
      "Usage: %s --input DIR --output DIR [options]\n"
      "  --input DIR      folder with .pgm/.ppm images (required)\n"
      "  --output DIR     folder for filtered .pgm images (required)\n"
      "  --filter NAME    blur | sobel | edges | invert (default: edges)\n"
      "  --threshold N    0-255, binarize edge output (0 = off)\n"
      "  --block N        threads per block side, 1-32 (default: 16)\n"
      "  --log FILE       log file (default: logs/run_log.txt)\n"
      "  --verify         compare every GPU result with a CPU version\n"
      "  --help           show this message\n",
      program);
}

bool ParseArgs(int argc, char** argv, Options* options) {
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    const bool has_value = i + 1 < argc;
    if (arg == "--help") {
      return false;
    } else if (arg == "--verify") {
      options->verify = true;
    } else if (arg == "--input" && has_value) {
      options->input_dir = argv[++i];
    } else if (arg == "--output" && has_value) {
      options->output_dir = argv[++i];
    } else if (arg == "--log" && has_value) {
      options->log_path = argv[++i];
    } else if (arg == "--filter" && has_value) {
      options->filter_name = argv[++i];
    } else if (arg == "--threshold" && has_value) {
      options->threshold = std::atoi(argv[++i]);
    } else if (arg == "--block" && has_value) {
      options->block_size = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown or incomplete argument: %s\n",
                   arg.c_str());
      return false;
    }
  }
  if (options->input_dir.empty() || options->output_dir.empty()) {
    std::fprintf(stderr, "--input and --output are required.\n");
    return false;
  }
  if (!ParseFilterType(options->filter_name, &options->filter)) {
    std::fprintf(stderr, "Unknown filter: %s\n",
                 options->filter_name.c_str());
    return false;
  }
  if (options->threshold < 0 || options->threshold > 255) {
    std::fprintf(stderr, "--threshold must be between 0 and 255.\n");
    return false;
  }
  if (options->block_size < 1 || options->block_size > 32) {
    std::fprintf(stderr, "--block must be between 1 and 32.\n");
    return false;
  }
  return true;
}

bool EndsWith(const std::string& text, const std::string& suffix) {
  return text.size() >= suffix.size() &&
         text.compare(text.size() - suffix.size(), suffix.size(), suffix) ==
             0;
}

// Returns the sorted names of all .pgm/.ppm files in a folder.
std::vector<std::string> ListImageFiles(const std::string& dir) {
  std::vector<std::string> files;
  DIR* handle = opendir(dir.c_str());
  if (handle == nullptr) return files;
  while (dirent* entry = readdir(handle)) {
    const std::string name = entry->d_name;
    if (EndsWith(name, ".pgm") || EndsWith(name, ".ppm")) {
      files.push_back(name);
    }
  }
  closedir(handle);
  std::sort(files.begin(), files.end());
  return files;
}

// Creates every folder along the path, like "mkdir -p".
void MakeDirs(const std::string& path) {
  for (size_t pos = 1; pos <= path.size(); ++pos) {
    if (pos == path.size() || path[pos] == '/') {
      mkdir(path.substr(0, pos).c_str(), 0755);
    }
  }
}

std::string DirName(const std::string& path) {
  const size_t slash = path.find_last_of('/');
  return slash == std::string::npos ? "." : path.substr(0, slash);
}

std::string ToPgmName(const std::string& name) {
  return name.substr(0, name.find_last_of('.')) + ".pgm";
}

// Writes each line to stdout and to the log file.
class Logger {
 public:
  explicit Logger(const std::string& path) : file_(path) {}

  void Write(const std::string& line) {
    std::printf("%s\n", line.c_str());
    if (file_) file_ << line << "\n";
  }

 private:
  std::ofstream file_;
};

bool CheckCuda(cudaError_t status, const char* what, Logger* logger) {
  if (status == cudaSuccess) return true;
  logger->Write(std::string("CUDA error in ") + what + ": " +
                cudaGetErrorString(status));
  return false;
}

// Owns the three device buffers and grows them only when a bigger image
// arrives, so buffers are reused across the whole batch.
class DeviceBuffers {
 public:
  DeviceBuffers() = default;
  DeviceBuffers(const DeviceBuffers&) = delete;
  DeviceBuffers& operator=(const DeviceBuffers&) = delete;
  ~DeviceBuffers() { Free(); }

  cudaError_t Reserve(size_t bytes) {
    if (bytes <= capacity_) return cudaSuccess;
    Free();
    cudaError_t status = cudaMalloc(&input_, bytes);
    if (status == cudaSuccess) status = cudaMalloc(&temp_, bytes);
    if (status == cudaSuccess) status = cudaMalloc(&output_, bytes);
    if (status == cudaSuccess) capacity_ = bytes;
    return status;
  }

  unsigned char* input() const { return input_; }
  unsigned char* temp() const { return temp_; }
  unsigned char* output() const { return output_; }

 private:
  void Free() {
    cudaFree(input_);
    cudaFree(temp_);
    cudaFree(output_);
    input_ = temp_ = output_ = nullptr;
    capacity_ = 0;
  }

  unsigned char* input_ = nullptr;
  unsigned char* temp_ = nullptr;
  unsigned char* output_ = nullptr;
  size_t capacity_ = 0;
};

int Run(const Options& options) {
  MakeDirs(options.output_dir);
  MakeDirs(DirName(options.log_path));
  Logger logger(options.log_path);
  char line[512];

  const std::vector<std::string> files = ListImageFiles(options.input_dir);
  if (files.empty()) {
    logger.Write("No .pgm/.ppm images found in " + options.input_dir);
    return 1;
  }

  int device = 0;
  cudaDeviceProp prop;
  if (!CheckCuda(cudaGetDevice(&device), "cudaGetDevice", &logger) ||
      !CheckCuda(cudaGetDeviceProperties(&prop, device),
                 "cudaGetDeviceProperties", &logger) ||
      !CheckCuda(InitGaussianKernel(), "InitGaussianKernel", &logger)) {
    return 1;
  }
  std::snprintf(line, sizeof(line), "GPU: %s (compute %d.%d, %d SMs)",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);
  logger.Write(line);
  std::snprintf(line, sizeof(line),
                "Filter: %s | threshold: %d | block: %dx%d | images: %zu | "
                "input: %s",
                options.filter_name.c_str(), options.threshold,
                options.block_size, options.block_size, files.size(),
                options.input_dir.c_str());
  logger.Write(line);

  DeviceBuffers buffers;
  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  double total_kernel_ms = 0.0;
  double total_pixels = 0.0;
  int processed = 0;
  int failed = 0;
  int verify_failures = 0;
  int worst_diff = 0;
  const auto wall_start = std::chrono::steady_clock::now();

  for (size_t i = 0; i < files.size(); ++i) {
    GrayImage input;
    std::string error;
    if (!ReadPnm(options.input_dir + "/" + files[i], &input, &error)) {
      logger.Write("Skipping " + files[i] + ": " + error);
      ++failed;
      continue;
    }
    const size_t bytes = input.pixels.size();
    GrayImage output;
    output.width = input.width;
    output.height = input.height;
    output.pixels.resize(bytes);

    if (!CheckCuda(buffers.Reserve(bytes), "cudaMalloc", &logger) ||
        !CheckCuda(cudaMemcpy(buffers.input(), input.pixels.data(), bytes,
                              cudaMemcpyHostToDevice),
                   "copy to device", &logger)) {
      ++failed;
      continue;
    }
    cudaEventRecord(start);
    const cudaError_t launch = RunFilterOnDevice(
        options.filter, buffers.input(), buffers.temp(), buffers.output(),
        input.width, input.height, options.threshold, options.block_size);
    cudaEventRecord(stop);
    if (!CheckCuda(launch, "kernel launch", &logger) ||
        !CheckCuda(cudaEventSynchronize(stop), "kernel run", &logger) ||
        !CheckCuda(cudaMemcpy(output.pixels.data(), buffers.output(), bytes,
                              cudaMemcpyDeviceToHost),
                   "copy to host", &logger)) {
      ++failed;
      continue;
    }
    float kernel_ms = 0.0f;
    cudaEventElapsedTime(&kernel_ms, start, stop);

    if (!WritePgm(options.output_dir + "/" + ToPgmName(files[i]), output)) {
      logger.Write("Could not write output for " + files[i]);
      ++failed;
      continue;
    }

    std::string verify_note;
    if (options.verify) {
      GrayImage expected;
      RunFilterOnCpu(options.filter, input, options.threshold, &expected);
      int max_diff = 0;
      for (size_t p = 0; p < bytes; ++p) {
        max_diff = std::max(max_diff, std::abs(static_cast<int>(
                                          output.pixels[p]) -
                                      static_cast<int>(expected.pixels[p])));
      }
      worst_diff = std::max(worst_diff, max_diff);
      if (max_diff > 1) ++verify_failures;
      verify_note = (max_diff <= 1)
                        ? " | CPU check OK"
                        : " | CPU check DIFF " + std::to_string(max_diff);
    }

    ++processed;
    total_kernel_ms += kernel_ms;
    total_pixels += static_cast<double>(bytes);
    std::snprintf(line, sizeof(line), "[%4zu/%zu] %-22s %5dx%-5d kernel %8.3f ms%s",
                  i + 1, files.size(), files[i].c_str(), input.width,
                  input.height, kernel_ms, verify_note.c_str());
    logger.Write(line);
  }

  const double wall_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                    wall_start)
          .count();
  cudaEventDestroy(start);
  cudaEventDestroy(stop);

  logger.Write("---------------- Summary ----------------");
  std::snprintf(line, sizeof(line), "Images processed: %d | failed: %d",
                processed, failed);
  logger.Write(line);
  std::snprintf(line, sizeof(line), "Total pixels: %.0f (%.2f megapixels)",
                total_pixels, total_pixels / 1.0e6);
  logger.Write(line);
  std::snprintf(line, sizeof(line), "Total GPU kernel time: %.3f ms",
                total_kernel_ms);
  logger.Write(line);
  if (total_kernel_ms > 0.0) {
    std::snprintf(line, sizeof(line), "Kernel throughput: %.1f megapixels/s",
                  (total_pixels / 1.0e6) / (total_kernel_ms / 1000.0));
    logger.Write(line);
  }
  std::snprintf(line, sizeof(line), "Wall time incl. file I/O: %.2f s",
                wall_seconds);
  logger.Write(line);
  if (options.verify) {
    std::snprintf(line, sizeof(line),
                  "CPU verification: %d/%d images matched (max diff %d)",
                  processed - verify_failures, processed, worst_diff);
    logger.Write(line);
  }
  logger.Write("Output folder: " + options.output_dir);
  return (processed > 0 && failed == 0) ? 0 : 1;
}

}  // namespace
}  // namespace batchfilter

int main(int argc, char** argv) {
  batchfilter::Options options;
  if (!batchfilter::ParseArgs(argc, argv, &options)) {
    batchfilter::PrintUsage(argv[0]);
    return 1;
  }
  return batchfilter::Run(options);
}
