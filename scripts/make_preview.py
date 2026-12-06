#!/usr/bin/env python3
"""Builds PNG contact sheets of inputs and GPU outputs (no extra libraries)."""
import os
import struct
import zlib


def read_pgm(path):
    with open(path, "rb") as f:
        raw = f.read()
    parts, i = [], 0
    while len(parts) < 4:
        while raw[i:i + 1].isspace():
            i += 1
        if raw[i:i + 1] == b"#":
            while raw[i:i + 1] not in (b"\n", b""):
                i += 1
            continue
        j = i
        while not raw[j:j + 1].isspace():
            j += 1
        parts.append(raw[i:j])
        i = j
    i += 1
    width, height = int(parts[1]), int(parts[2])
    return width, height, raw[i:i + width * height]


def resize(width, height, data, new_w, new_h):
    return bytes(data[(y * height // new_h) * width + (x * width // new_w)]
                 for y in range(new_h) for x in range(new_w))


def write_png(path, width, height, pixels):
    raw = b"".join(b"\x00" + pixels[y * width:(y + 1) * width]
                   for y in range(height))

    def chunk(tag, body):
        return (struct.pack(">I", len(body)) + tag + body +
                struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF))

    png = (b"\x89PNG\r\n\x1a\n" +
           chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))
    with open(path, "wb") as f:
        f.write(png)


def contact_sheet(paths, tile, cols, out_path):
    rows = (len(paths) + cols - 1) // cols
    gap = 2
    sheet_w, sheet_h = cols * (tile + gap), rows * (tile + gap)
    sheet = bytearray([128]) * (sheet_w * sheet_h)
    for k, path in enumerate(paths):
        w, h, data = read_pgm(path)
        small = resize(w, h, data, tile, tile)
        ox, oy = (k % cols) * (tile + gap), (k // cols) * (tile + gap)
        for y in range(tile):
            start = (oy + y) * sheet_w + ox
            sheet[start:start + tile] = small[y * tile:(y + 1) * tile]
    write_png(out_path, sheet_w, sheet_h, bytes(sheet))
    print("Wrote", out_path)


def pgm_files(folder, limit):
    names = sorted(n for n in os.listdir(folder) if n.endswith(".pgm"))
    return names[:limit]


def main():
    os.makedirs("docs", exist_ok=True)
    small = pgm_files("data/input_small", 64)
    contact_sheet([os.path.join("data/input_small", n) for n in small],
                  56, 8, "docs/small_input.png")
    contact_sheet([os.path.join("data/output_small", n) for n in small],
                  56, 8, "docs/small_output.png")
    large = pgm_files("data/input_large", 4)
    contact_sheet([os.path.join("data/input_large", n) for n in large],
                  384, 2, "docs/large_input.png")
    contact_sheet([os.path.join("data/output_large", n) for n in large],
                  384, 2, "docs/large_output.png")


if __name__ == "__main__":
    main()
