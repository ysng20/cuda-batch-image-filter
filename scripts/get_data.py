#!/usr/bin/env python3
"""Prepares input data.

Small images: the first N MNIST test digits (28x28), downloaded once.
If there is no internet, N synthetic 64x64 shape images are generated.
Large images: synthetic grayscale patterns (default 1024x1024).
"""
import argparse
import gzip
import math
import os
import random
import struct
import urllib.request

MNIST_URLS = [
    "https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz",
    "https://storage.googleapis.com/cvdf-datasets/mnist/"
    "t10k-images-idx3-ubyte.gz",
]


def write_pgm(path, width, height, data):
    with open(path, "wb") as f:
        f.write(b"P5\n%d %d\n255\n" % (width, height))
        f.write(bytes(data))


def clear_folder(folder):
    os.makedirs(folder, exist_ok=True)
    for name in os.listdir(folder):
        if name.endswith(".pgm"):
            os.remove(os.path.join(folder, name))


def download_mnist(cache_path):
    if os.path.exists(cache_path):
        return True
    for url in MNIST_URLS:
        try:
            print("Downloading", url)
            urllib.request.urlretrieve(url, cache_path)
            return True
        except Exception as err:  # pylint: disable=broad-except
            print("  download failed:", err)
    return False


def save_mnist(cache_path, out_dir, count):
    with gzip.open(cache_path, "rb") as f:
        _, total, rows, cols = struct.unpack(">IIII", f.read(16))
        count = min(count, total)
        for i in range(count):
            write_pgm(os.path.join(out_dir, "mnist_%05d.pgm" % i), cols, rows,
                      f.read(rows * cols))
    return count


def synthetic_small(out_dir, count, size=64):
    for i in range(count):
        rnd = random.Random(i)
        img = bytearray(rnd.randint(0, 40) for _ in range(size * size))
        x0, y0 = rnd.randint(4, size // 2), rnd.randint(4, size // 2)
        x1, y1 = rnd.randint(x0 + 8, size - 4), rnd.randint(y0 + 8, size - 4)
        cx, cy, r = rnd.randint(16, 48), rnd.randint(16, 48), rnd.randint(6, 14)
        level = rnd.randint(180, 255)
        for y in range(size):
            for x in range(size):
                if x0 <= x <= x1 and y0 <= y <= y1:
                    img[y * size + x] = level
                if (x - cx) ** 2 + (y - cy) ** 2 <= r * r:
                    img[y * size + x] = 255 - level // 2
        write_pgm(os.path.join(out_dir, "shape_%05d.pgm" % i), size, size, img)
    return count


def synthetic_large(out_dir, count, size):
    for i in range(count):
        fx, fy = 0.01 + 0.004 * i, 0.013 + 0.003 * i
        cell = 64 + 32 * (i % 4)
        rows = []
        for y in range(size):
            wave_y = math.cos(y * fy)
            rows.append(bytes(
                max(0, min(255, int(128 + 60 * math.sin(x * fx) * wave_y +
                                    (50 if ((x // cell + y // cell + i) % 2)
                                     else -50))))
                for x in range(size)))
        write_pgm(os.path.join(out_dir, "large_%02d.pgm" % i), size, size,
                  b"".join(rows))
        print("  generated large_%02d.pgm (%dx%d)" % (i, size, size))
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-small", type=int, default=500)
    parser.add_argument("--num-large", type=int, default=8)
    parser.add_argument("--large-size", type=int, default=1024)
    args = parser.parse_args()

    small_dir, large_dir = "data/input_small", "data/input_large"
    clear_folder(small_dir)
    clear_folder(large_dir)

    cache = "data/t10k-images-idx3-ubyte.gz"
    if download_mnist(cache):
        made = save_mnist(cache, small_dir, args.num_small)
        print("Saved %d MNIST digit images to %s" % (made, small_dir))
    else:
        made = synthetic_small(small_dir, args.num_small)
        print("No internet: generated %d synthetic images in %s"
              % (made, small_dir))

    print("Generating %d large images..." % args.num_large)
    synthetic_large(large_dir, args.num_large, args.large_size)


if __name__ == "__main__":
    main()
