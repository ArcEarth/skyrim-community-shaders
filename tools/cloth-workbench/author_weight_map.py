#!/usr/bin/env python3
"""Author a 1024x1024 RGBA UV cloth weight map from ClothWorkbench inspect CSV output.

Uses only Python stdlib (csv, struct, zlib, argparse) + numpy (no Pillow required).

Runtime RGBA channel contract (matches ClothConfig.cpp / ClothTopology.cpp):
  R = Free / MaxDistance multiplier  (0 = pinned, >0 = free cloth)
  G = Backstop depth multiplier      (0 = tight against body, 1 = full backstop freedom)
  B = Stiffness                      (0 = soft/fluid, 0.5 = neutral, 1 = stiff/structured)
  A = Wind responsiveness            (0 = immune to wind, 1 = full wind)
"""

from __future__ import annotations

import argparse
import csv
import json
import struct
import zlib
from pathlib import Path

import numpy as np


def write_png_rgba(path: Path, rgba: np.ndarray) -> None:
    """Write an HxWx4 uint8 numpy array to a PNG file using stdlib zlib/struct."""
    h, w, c = rgba.shape
    assert c == 4 and rgba.dtype == np.uint8

    def chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    raw = np.concatenate([np.zeros((h, 1), dtype=np.uint8), rgba.reshape(h, w * 4)], axis=1)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw.tobytes(), level=6))
        + chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def dilate_islands(rgba: np.ndarray, valid: np.ndarray, iterations: int = 10) -> np.ndarray:
    """Dilate valid UV island texels outward to prevent bilinear bleed across UV seams."""
    out = rgba.copy()
    mask = valid.copy()
    for _ in range(iterations):
        # 4-connected neighbor average among currently valid pixels
        acc = np.zeros_like(out, dtype=np.float32)
        cnt = np.zeros(mask.shape, dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            sm = np.roll(mask, (dy, dx), axis=(0, 1))
            sc = np.roll(out, (dy, dx), axis=(0, 1)).astype(np.float32)
            # Prevent wrap-around bleeding across image edges
            if dy == 1:
                sm[0, :] = False
            elif dy == -1:
                sm[-1, :] = False
            if dx == 1:
                sm[:, 0] = False
            elif dx == -1:
                sm[:, -1] = False
            acc += sc * sm[..., None]
            cnt += sm
        fill = (~mask) & (cnt > 0)
        if not np.any(fill):
            break
        out[fill] = np.clip(acc[fill] / cnt[fill, None] + 0.5, 0, 255).astype(np.uint8)
        mask[fill] = True
    return out


def make_channel_preview(rgba: np.ndarray) -> np.ndarray:
    """Build a 2x2 grayscale preview image (TL=R MaxDist, TR=G Backstop, BL=B Stiff, BR=A Wind)."""
    h, w, _ = rgba.shape
    half_h, half_w = h // 2, w // 2
    ds = rgba[::2, ::2]  # fast 2x downsample
    preview = np.zeros((half_h * 2 + 4, half_w * 2 + 4, 4), dtype=np.uint8)
    preview[..., 3] = 255
    preview[..., :3] = 28  # dark divider border

    def place(ch_idx: int, y0: int, x0: int, tint: tuple[float, float, float]) -> None:
        g = ds[:half_h, :half_w, ch_idx].astype(np.float32)
        panel = np.zeros((half_h, half_w, 4), dtype=np.uint8)
        panel[..., 0] = np.clip(g * tint[0], 0, 255).astype(np.uint8)
        panel[..., 1] = np.clip(g * tint[1], 0, 255).astype(np.uint8)
        panel[..., 2] = np.clip(g * tint[2], 0, 255).astype(np.uint8)
        panel[..., 3] = 255
        preview[y0 : y0 + half_h, x0 : x0 + half_w] = panel

    place(0, 0, 0, (1.0, 0.35, 0.25))                 # R: MaxDist (warm red)
    place(1, 0, half_w + 4, (0.35, 1.0, 0.45))        # G: Backstop (green)
    place(2, half_h + 4, 0, (0.35, 0.65, 1.0))        # B: Stiffness (blue)
    place(3, half_h + 4, half_w + 4, (1.0, 0.85, 0.3))  # A: Wind (amber)
    return preview


def author_buckingham_mask(csv_path: Path, out_png: Path, preview_png: Path | None, params: dict, size: int = 1024) -> None:
    """Paint the 1024x1024 RGBA weight map tailored to Buckingham Gala_DressI_1.nif (10_dress)."""
    with csv_path.open("r", newline="") as f:
        rows = list(csv.DictReader(f))

    # Measure exact UV island bounds per shell directly from the real NIF vertex table
    shell_bounds: dict[int, tuple[float, float, float, float]] = {}
    for sid in (1, 2):
        us = np.array([float(r["u"]) for r in rows if int(r["shellId"]) == sid])
        vs = np.array([float(r["v"]) for r in rows if int(r["shellId"]) == sid])
        shell_bounds[sid] = (float(us.min()), float(us.max()), float(vs.min()), float(vs.max()))

    # Direct UV grid matching UvMaskTexture::Sample (u -> x, v -> y)
    u = (np.arange(size, dtype=np.float32) + 0.5) / float(size)
    v = (np.arange(size, dtype=np.float32) + 0.5) / float(size)
    uu, vv = np.meshgrid(u, v)

    # Default pinned/rigid cloth everywhere (bodice shell[0], straps [3,4], off-shoulder ruffle [5])
    r = np.zeros((size, size), dtype=np.float32)
    g = np.full((size, size), 0.15, dtype=np.float32)
    b = np.full((size, size), 0.90, dtype=np.float32)
    a = np.zeros((size, size), dtype=np.float32)
    valid = np.zeros((size, size), dtype=bool)

    # Helper to paint a waist-to-hem skirt panel where U runs hem (u_min) -> waist (u_max)
    def paint_skirt_panel(
        sid: int,
        u_pad: float,
        v_pad: float,
        waist_pin: float,
        r_floor: float,
        r_mid_t: float,
        r_mid: float,
        r_hem: float,
        g_waist: float,
        g_hem: float,
        b_waist: float,
        b_mid: float,
        b_hem: float,
        a_waist: float,
        a_mid: float,
        a_hem: float,
    ) -> None:
        u0, u1, v0, v1 = shell_bounds[sid]
        in_panel = (
            (uu >= u0 - u_pad) & (uu <= u1 + u_pad)
            & (vv >= v0 - v_pad) & (vv <= v1 + v_pad)
        )
        # t = 0 at waist seam (u = u1), t = 1 at bottom hem (u = u0)
        t = np.clip((u1 - uu) / max(u1 - u0, 1e-6), 0.0, 1.0)
        # Two-stage piecewise smoothstep curve: keeps inner skirt shielded under outer ruffle
        seg1 = smoothstep(waist_pin, r_mid_t, t)
        seg2 = smoothstep(r_mid_t, 1.0, t)
        r_val = np.where(t <= r_mid_t, r_floor + (r_mid - r_floor) * seg1, r_mid + (r_hem - r_mid) * seg2)
        r_val = np.where(t <= waist_pin, 0.0, np.clip(r_val, 0.0, 1.0))

        g_val = g_waist + (g_hem - g_waist) * smoothstep(waist_pin, 0.90, t)
        b_val = np.where(t <= r_mid_t, b_waist + (b_mid - b_waist) * seg1, b_mid + (b_hem - b_mid) * seg2)
        a_val = np.where(t <= r_mid_t, a_waist + (a_mid - a_waist) * seg1, a_mid + (a_hem - a_mid) * seg2)

        r[in_panel] = r_val[in_panel]
        g[in_panel] = g_val[in_panel]
        b[in_panel] = b_val[in_panel]
        a[in_panel] = a_val[in_panel]
        valid[in_panel] = True

    # shell[1]: Lower main skirt (full length, z=44.2..83.7; covered by shell[2] from t=0..0.62)
    paint_skirt_panel(
        sid=1,
        u_pad=0.002,
        v_pad=0.002,
        waist_pin=params["s1_waist_pin"],
        r_floor=params["s1_r_floor"],
        r_mid_t=params["s1_mid_t"],
        r_mid=params["s1_r_mid"],
        r_hem=params["s1_r_hem"],
        g_waist=params["s1_g_waist"],
        g_hem=params["s1_g_hem"],
        b_waist=params["s1_b_waist"],
        b_mid=params["s1_b_mid"],
        b_hem=params["s1_b_hem"],
        a_waist=params["s1_a_waist"],
        a_mid=params["s1_a_mid"],
        a_hem=params["s1_a_hem"],
    )

    # shell[2]: Upper overskirt tier (shorter bell ruffle, z=59.1..84.2)
    paint_skirt_panel(
        sid=2,
        u_pad=0.002,
        v_pad=0.002,
        waist_pin=params["s2_waist_pin"],
        r_floor=params["s2_r_floor"],
        r_mid_t=params["s2_mid_t"],
        r_mid=params["s2_r_mid"],
        r_hem=params["s2_r_hem"],
        g_waist=params["s2_g_waist"],
        g_hem=params["s2_g_hem"],
        b_waist=params["s2_b_waist"],
        b_mid=params["s2_b_mid"],
        b_hem=params["s2_b_hem"],
        a_waist=params["s2_a_waist"],
        a_mid=params["s2_a_mid"],
        a_hem=params["s2_a_hem"],
    )

    # Explicitly mark bodice/ruffle/strap islands as valid rigid (0, 0.15, 0.90, 0) before dilation
    for sid in (0, 3, 4, 5):
        us = np.array([float(r_row["u"]) for r_row in rows if int(r_row["shellId"]) == sid])
        vs = np.array([float(r_row["v"]) for r_row in rows if int(r_row["shellId"]) == sid])
        u0, u1, v0, v1 = float(us.min()), float(us.max()), float(vs.min()), float(vs.max())
        in_rigid = (uu >= u0) & (uu <= u1) & (vv >= v0) & (vv <= v1)
        valid[in_rigid] = True

    rgba = np.stack([
        np.clip(r * 255.0 + 0.5, 0, 255).astype(np.uint8),
        np.clip(g * 255.0 + 0.5, 0, 255).astype(np.uint8),
        np.clip(b * 255.0 + 0.5, 0, 255).astype(np.uint8),
        np.clip(a * 255.0 + 0.5, 0, 255).astype(np.uint8),
    ], axis=-1)

    rgba = dilate_islands(rgba, valid, iterations=6)
    write_png_rgba(out_png, rgba)
    if preview_png is not None:
        write_png_rgba(preview_png, make_channel_preview(rgba))
    print(f"Wrote {size}x{size} RGBA mask -> {out_png}")
    if preview_png is not None:
        print(f"Wrote 2x2 channel preview -> {preview_png}")


DEFAULT_PARAMS = {
    # Lower main skirt (shell[1]): tightly structured under upper overskirt (t <= 0.62), fluid at hem
    "s1_waist_pin": 0.025,
    "s1_r_floor": 0.12,
    "s1_mid_t": 0.62,
    "s1_r_mid": 0.34,
    "s1_r_hem": 0.64,
    "s1_g_waist": 0.08,
    "s1_g_hem": 0.80,
    "s1_b_waist": 0.96,
    "s1_b_mid": 0.72,
    "s1_b_hem": 0.44,
    "s1_a_waist": 0.03,
    "s1_a_mid": 0.20,
    "s1_a_hem": 0.62,
    # Upper overskirt tier (shell[2]): freer outer bell ruffle so it rides cleanly over shell[1]
    "s2_waist_pin": 0.025,
    "s2_r_floor": 0.14,
    "s2_mid_t": 0.45,
    "s2_r_mid": 0.50,
    "s2_r_hem": 0.88,
    "s2_g_waist": 0.20,
    "s2_g_hem": 0.98,
    "s2_b_waist": 0.92,
    "s2_b_mid": 0.58,
    "s2_b_hem": 0.34,
    "s2_a_waist": 0.05,
    "s2_a_mid": 0.42,
    "s2_a_hem": 0.88,
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Author Buckingham 10_dress RGBA UV cloth weight mask.")
    ap.add_argument("--verts-csv", type=Path, required=True)
    ap.add_argument("--out-mask", type=Path, required=True)
    ap.add_argument("--out-preview", type=Path, default=None)
    ap.add_argument("--params-json", type=Path, default=None)
    ap.add_argument("--size", type=int, default=1024)
    args = ap.parse_args()

    params = dict(DEFAULT_PARAMS)
    if args.params_json and args.params_json.exists():
        params.update(json.loads(args.params_json.read_text(encoding="utf-8")))
    author_buckingham_mask(args.verts_csv, args.out_mask, args.out_preview, params, size=args.size)


if __name__ == "__main__":
    main()
