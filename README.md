# GPU Batch Image Filter (CUDA at Scale Project)

## What this project does
`batch_filter` is a command-line program that runs image filters on the GPU
for a whole folder of images in one run. I tested it on two datasets:

* **500 small images**: handwritten digits from the MNIST test set (28x28).
* **8 large images**: generated 1024x1024 grayscale patterns.

The main filter is an **edge detection pipeline**: a 5x5 Gaussian blur to
remove noise, followed by a Sobel filter that finds edges. Blur only, Sobel
only and invert are also available from the command line.

## GPU work (CUDA kernels)
All filters are custom CUDA kernels in `src/kernels.cu`, using one thread per
output pixel on a 2D grid of 2D thread blocks:

| Kernel | What it does |
|---|---|
| `GaussianBlurKernel` | 5x5 weighted average. The 25 weights are in `__constant__` memory, since every thread reads the same weights. |
| `SobelKernel` | Computes the horizontal and vertical gradients and outputs the edge strength `sqrt(gx^2 + gy^2)`, with an optional threshold to make a black/white edge map. |
| `InvertKernel` | Negative image (`255 - pixel`). |

The device buffers are allocated once and reused for every image of the same
or smaller size, instead of calling `cudaMalloc` for every image. Kernel time
is measured with CUDA events. With `--verify`, every GPU result is compared
with a plain CPU version of the same filter (`src/cpu_reference.cpp`) to
prove it is correct.

## Project structure

    src/main.cu             CLI, batch loop, timing, logging
    src/kernels.cu/.h       CUDA kernels and launch code
    src/image_io.cpp/.h     PGM/PPM reader and PGM writer
    src/cpu_reference.*     CPU version of the filters (for verification)
    scripts/get_data.py     downloads MNIST digits + generates large images
    scripts/make_preview.py makes PNG previews of inputs and outputs
    Makefile, run.sh        build and run everything
    logs/                   log files from my runs (proof of execution)
    docs/                   PNG previews of inputs and outputs
    data/input_small, data/output_small   small images before/after

## Requirements
* NVIDIA GPU with the CUDA toolkit (`nvcc`). Tested in the Coursera lab (NVIDIA L4).
* Python 3 (standard library only) for the data and preview scripts.
* No other libraries needed.

## How to build and run
Everything (build, data, both runs, previews):

    ./run.sh

Build only:

    make build

Run on any folder of `.pgm` / `.ppm` images:

    ./bin/batch_filter --input data/input_small --output data/output_small --filter edges --verify

### Command-line arguments
| Argument | Meaning | Default |
|---|---|---|
| `--input DIR` | folder with `.pgm`/`.ppm` images | required |
| `--output DIR` | folder for the results | required |
| `--filter NAME` | `blur`, `sobel`, `edges` (blur + Sobel) or `invert` | `edges` |
| `--threshold N` | 0-255, turns the edges into black/white (0 = off) | `0` |
| `--block N` | thread block is N x N threads (1-32) | `16` |
| `--log FILE` | where to write the log | `logs/run_log.txt` |
| `--verify` | check each GPU result against the CPU version | off |

## Results / proof of execution
* `logs/run_small_edges.txt`: all 500 small images in one run, with the time for each image, a summary and the CPU check.
* `logs/run_large_edges.txt`: the 8 large images.
* `docs/small_input.png` vs `docs/small_output.png`: the first 64 digits before and after.
* `docs/large_input.png` vs `docs/large_output.png`: large images before and after.

## What I learned
* For tiny 28x28 images, the GPU finishes each kernel in microseconds, so the
  total time is dominated by reading files and copying memory. The GPU really
  pays off on the large images, where there are about a million pixels per launch.
* Allocating the GPU buffers once and reusing them is much cheaper than
  calling `cudaMalloc`/`cudaFree` for every image.
* GPU and CPU results can differ by 1 grey level because the GPU merges
  multiply and add into one FMA instruction. Compiling with `-fmad=false`
  makes them match exactly.
* Running the blur before Sobel removes a lot of the noisy small edges, which
  is why the pipeline gives cleaner outlines than Sobel alone.
