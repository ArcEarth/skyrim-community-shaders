"""Zero-dependency (stdlib + NumPy) GIF89a animated GIF encoder for raw RGB24 frames."""

from __future__ import annotations

import argparse
import heapq
import struct
import sys
from pathlib import Path

import numpy as np

MAX_SAMPLE_PIXELS = 250_000
MAX_LZW_TABLE_SIZE = 4096
LZW_MIN_CODE_SIZE = 8
LZW_CLEAR_CODE = 256
LZW_EOI_CODE = 257
LZW_FIRST_CODE = 258


def read_raw_header(fh) -> tuple[int, int, int]:
    """Read and validate the 12-byte little-endian (width, height, num_frames) header."""
    hdr = fh.read(12)
    if len(hdr) != 12:
        raise ValueError(f"Expected 12-byte raw header, got {len(hdr)} bytes")
    width, height, num_frames = struct.unpack("<III", hdr)
    if not (1 <= width <= 65535 and 1 <= height <= 65535):
        raise ValueError(f"Dimensions out of GIF89a range: {width}x{height}")
    if num_frames == 0:
        raise ValueError("num_frames must be >= 1")
    return width, height, num_frames


def sample_pixels_uniformly(
    fh, width: int, height: int, num_frames: int, max_samples: int = MAX_SAMPLE_PIXELS
) -> np.ndarray:
    """Subsample RGB24 pixels uniformly across all frames up to max_samples."""
    frame_pixels = width * height
    frame_bytes = frame_pixels * 3
    total_pixels = num_frames * frame_pixels

    fh.seek(12)
    if total_pixels <= max_samples:
        all_bytes = np.fromfile(fh, dtype=np.uint8, count=num_frames * frame_bytes)
        if all_bytes.size != num_frames * frame_bytes:
            raise ValueError("Raw file truncated before expected frame data end")
        return all_bytes.reshape(-1, 3)

    samples_per_frame = max(1, max_samples // num_frames)
    step = max(1, frame_pixels // samples_per_frame)
    chunks: list[np.ndarray] = []

    if num_frames > max_samples:
        frame_step = num_frames / max_samples
        for i in range(max_samples):
            frame_idx = min(num_frames - 1, int(i * frame_step))
            pixel_idx = (i * 37) % frame_pixels
            fh.seek(12 + frame_idx * frame_bytes + pixel_idx * 3)
            px = np.fromfile(fh, dtype=np.uint8, count=3)
            if px.size != 3:
                raise ValueError("Raw file truncated during pixel sampling")
            chunks.append(px.reshape(1, 3))
        return np.vstack(chunks)

    for frame_idx in range(num_frames):
        raw_frame = np.fromfile(fh, dtype=np.uint8, count=frame_bytes)
        if raw_frame.size != frame_bytes:
            raise ValueError(f"Raw file truncated at frame {frame_idx}")
        flat = raw_frame.reshape(frame_pixels, 3)
        offset = (frame_idx * 37) % step if step > 1 else 0
        chunks.append(flat[offset::step][:samples_per_frame].copy())

    return np.vstack(chunks)


def median_cut_palette(samples: np.ndarray, max_colors: int = 256) -> tuple[np.ndarray, int]:
    """Quantize sampled RGB pixels into up to max_colors via NumPy median-cut.

    Returns (palette_256, active_colors) where palette_256 has shape (256, 3) uint8.
    """
    if not (1 <= max_colors <= 256):
        raise ValueError(f"max_colors must be in [1, 256], got {max_colors}")
    if samples.size == 0:
        raise ValueError("Cannot build palette from empty pixel samples")

    def make_entry(box: np.ndarray, box_id: int):
        mins = box.min(axis=0).astype(np.int32)
        maxs = box.max(axis=0).astype(np.int32)
        ptp = maxs - mins
        ch = int(np.argmax(ptp))
        max_range = int(ptp[ch])
        score = max_range * len(box)
        return score, ch, (-score, box_id, ch, box)

    heap: list[tuple[int, int, int, np.ndarray]] = []
    finished: list[np.ndarray] = []
    next_id = 0

    score, _, entry = make_entry(samples, next_id)
    next_id += 1
    if score > 0 and len(samples) > 1:
        heapq.heappush(heap, entry)
    else:
        finished.append(samples)

    while heap and (len(heap) + len(finished)) < max_colors:
        _, _, ch, box = heapq.heappop(heap)
        mid = len(box) // 2
        order = np.argpartition(box[:, ch], mid)
        left = box[order[:mid]]
        right = box[order[mid:]]

        for half in (left, right):
            h_score, _, h_entry = make_entry(half, next_id)
            next_id += 1
            if h_score > 0 and len(half) > 1:
                heapq.heappush(heap, h_entry)
            else:
                finished.append(half)

    boxes = [item[3] for item in heap] + finished
    active_colors = len(boxes)
    palette = np.zeros((256, 3), dtype=np.uint8)
    for i, box in enumerate(boxes):
        palette[i] = np.round(box.mean(axis=0)).astype(np.uint8)

    return palette, active_colors


def build_bayer_matrix(width: int, height: int) -> np.ndarray:
    """Build a (height, width, 1) int16 2x2 ordered Bayer offset map (+-5 levels)."""
    bayer_2x2 = np.array([[-5, 2], [5, -2]], dtype=np.int16)
    reps_y = (height + 1) // 2
    reps_x = (width + 1) // 2
    return np.tile(bayer_2x2, (reps_y, reps_x))[:height, :width, None]


def map_frame_to_indices(
    frame: np.ndarray,
    pal_f_t: np.ndarray,
    half_pal_norm2: np.ndarray,
    bayer_tile: np.ndarray | None = None,
) -> np.ndarray:
    """Vectorized nearest-palette mapping using BLAS matrix multiply in row chunks."""
    height, width, _ = frame.shape
    indices = np.empty((height, width), dtype=np.uint8)
    chunk_rows = max(1, min(height, 65536 // max(1, width)))

    for y0 in range(0, height, chunk_rows):
        y1 = min(height, y0 + chunk_rows)
        if bayer_tile is not None:
            chunk_i16 = frame[y0:y1].astype(np.int16)
            chunk_i16 += bayer_tile[y0:y1]
            np.clip(chunk_i16, 0, 255, out=chunk_i16)
            pixels_f = chunk_i16.reshape(-1, 3).astype(np.float32)
        else:
            pixels_f = frame[y0:y1].reshape(-1, 3).astype(np.float32)

        # Minimizing ||x - p||^2 is equivalent to maximizing x . p - 0.5 * ||p||^2.
        scores = pixels_f @ pal_f_t
        scores -= half_pal_norm2
        indices[y0:y1] = np.argmax(scores, axis=1).astype(np.uint8).reshape(y1 - y0, width)

    return indices


def lzw_encode(indexed_pixels: bytes | bytearray | memoryview) -> bytearray:
    """Encode 8-bit indexed pixel bytes into a GIF89a LZW byte stream (min_code_size=8)."""
    data = memoryview(indexed_pixels)
    n = len(data)
    out = bytearray()
    out_append = out.append

    acc = LZW_CLEAR_CODE
    acc_bits = 9

    if n == 0:
        acc |= LZW_EOI_CODE << acc_bits
        acc_bits += 9
        while acc_bits >= 8:
            out_append(acc & 0xFF)
            acc >>= 8
            acc_bits -= 8
        if acc_bits:
            out_append(acc & 0xFF)
        return out

    table: dict[int, int] = {}
    table_get = table.get
    table_clear = table.clear
    next_code = LZW_FIRST_CODE
    code_size = 9
    max_code = 512

    prefix = data[0]
    for sym in data[1:]:
        key = (prefix << 8) | sym
        found = table_get(key)
        if found is not None:
            prefix = found
        else:
            acc |= prefix << acc_bits
            acc_bits += code_size
            while acc_bits >= 8:
                out_append(acc & 0xFF)
                acc >>= 8
                acc_bits -= 8

            if next_code < MAX_LZW_TABLE_SIZE:
                table[key] = next_code
                next_code += 1
                if next_code > max_code and code_size < 12:
                    code_size += 1
                    max_code <<= 1
            else:
                acc |= LZW_CLEAR_CODE << acc_bits
                acc_bits += code_size
                while acc_bits >= 8:
                    out_append(acc & 0xFF)
                    acc >>= 8
                    acc_bits -= 8
                table_clear()
                next_code = LZW_FIRST_CODE
                code_size = 9
                max_code = 512

            prefix = sym

    acc |= prefix << acc_bits
    acc_bits += code_size
    acc |= LZW_EOI_CODE << acc_bits
    acc_bits += code_size
    while acc_bits >= 8:
        out_append(acc & 0xFF)
        acc >>= 8
        acc_bits -= 8
    if acc_bits:
        out_append(acc & 0xFF)

    return out


def write_lzw_subblocks(out_fh, lzw_bytes: bytearray | bytes) -> None:
    """Write LZW payload split into <=255-byte GIF sub-blocks followed by 0x00."""
    mv = memoryview(lzw_bytes)
    total = len(mv)
    buf = bytearray()
    for i in range(0, total, 255):
        chunk = mv[i : i + 255]
        buf.append(len(chunk))
        buf.extend(chunk)
    buf.append(0)
    out_fh.write(buf)


def pack_gif(
    raw_path: str | Path,
    out_path: str | Path,
    fps: float = 20.0,
    dither: bool = False,
    max_colors: int = 256,
) -> None:
    """Quantize and encode a raw RGB24 video file into an animated GIF89a."""
    if fps <= 0:
        raise ValueError(f"fps must be > 0, got {fps}")
    if not (1 <= max_colors <= 256):
        raise ValueError(f"max_colors must be in [1, 256], got {max_colors}")

    raw_path = Path(raw_path)
    out_path = Path(out_path)
    delay_cs = max(2, round(100.0 / fps))

    with open(raw_path, "rb") as in_fh:
        width, height, num_frames = read_raw_header(in_fh)
        frame_bytes = width * height * 3
        expected_size = 12 + num_frames * frame_bytes
        file_size = raw_path.stat().st_size
        if file_size < expected_size:
            raise ValueError(
                f"Raw file too small: expected {expected_size} bytes, got {file_size}"
            )

        samples = sample_pixels_uniformly(in_fh, width, height, num_frames)
        palette, active_colors = median_cut_palette(samples, max_colors=max_colors)

        pal_active = palette[:active_colors].astype(np.float32)
        pal_f_t = np.ascontiguousarray(pal_active.T)
        half_pal_norm2 = 0.5 * np.sum(pal_active * pal_active, axis=1)
        bayer_tile = build_bayer_matrix(width, height) if dither else None

        gce_header = struct.pack("<BBBBHBB", 0x21, 0xF9, 0x04, 0x04, delay_cs, 0, 0)
        img_desc = struct.pack("<BHHHHB", 0x2C, 0, 0, width, height, 0)
        netscape_ext = b"\x21\xFF\x0BNETSCAPE2.0\x03\x01\x00\x00\x00"

        out_path.parent.mkdir(parents=True, exist_ok=True)
        in_fh.seek(12)

        with open(out_path, "wb") as out_fh:
            out_fh.write(b"GIF89a")
            out_fh.write(struct.pack("<HHBBB", width, height, 0xF7, 0, 0))
            out_fh.write(palette.tobytes())
            out_fh.write(netscape_ext)

            for frame_idx in range(num_frames):
                raw_frame = np.fromfile(in_fh, dtype=np.uint8, count=frame_bytes)
                if raw_frame.size != frame_bytes:
                    raise ValueError(f"Raw file truncated reading frame {frame_idx}")
                frame = raw_frame.reshape(height, width, 3)
                indices = map_frame_to_indices(
                    frame, pal_f_t, half_pal_norm2, bayer_tile=bayer_tile
                )
                lzw_stream = lzw_encode(indices.tobytes())

                out_fh.write(gce_header)
                out_fh.write(img_desc)
                out_fh.write(bytes((LZW_MIN_CODE_SIZE,)))
                write_lzw_subblocks(out_fh, lzw_stream)

            out_fh.write(b"\x3B")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pack raw RGB24 frames into GIF89a.")
    parser.add_argument("--raw", required=True, help="Input raw RGB24 file path")
    parser.add_argument("--out", required=True, help="Output GIF89a file path")
    parser.add_argument("--fps", type=float, default=20.0, help="Frames per second (default: 20)")
    parser.add_argument("--dither", action="store_true", help="Enable 2x2 Bayer dithering")
    parser.add_argument(
        "--max-colors",
        type=int,
        default=256,
        help="Maximum palette colors in [1, 256] (default: 256)",
    )
    args = parser.parse_args(argv)

    pack_gif(
        raw_path=args.raw,
        out_path=args.out,
        fps=args.fps,
        dither=args.dither,
        max_colors=args.max_colors,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
