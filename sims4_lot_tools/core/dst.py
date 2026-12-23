# -*- coding: utf-8 -*-

import os
import struct
from typing import Optional, Tuple

import numpy as np

DDS_MAGIC = 0x20534444      # b"DDS "
DDSD_MIPMAPCOUNT = 0x20000
DDSD_LINEARSIZE = 0x80000
DDSD_PITCH = 0x8
DDSCAPS_COMPLEX = 0x8
DDSCAPS_TEXTURE = 0x1000
DDSCAPS_MIPMAP = 0x400000
DDSCAPS2_CUBEMAP = 0x200

DDPF_FOURCC = 0x4
DDPF_RGB = 0x40
DDPF_ALPHAPIXELS = 0x1

FOURCC_DST1 = b"DST1"
FOURCC_DST3 = b"DST3"
FOURCC_DST5 = b"DST5"
FOURCC_DXT1 = b"DXT1"
FOURCC_DXT3 = b"DXT3"
FOURCC_DXT5 = b"DXT5"

BGRA8_R = 0x00FF0000
BGRA8_G = 0x0000FF00
BGRA8_B = 0x000000FF
BGRA8_A = 0xFF000000


def _mip0_block_count(w: int, h: int) -> int:
    return max(1, (w + 3) // 4) * max(1, (h + 3) // 4)


def _is_bgra8(pf_flags: int, bpp: int, rmask: int, gmask: int, bmask: int, amask: int) -> bool:
    return (
        (pf_flags & DDPF_RGB) != 0
        and bpp == 32
        and rmask == BGRA8_R
        and gmask == BGRA8_G
        and bmask == BGRA8_B
        and (amask == BGRA8_A or (pf_flags & DDPF_ALPHAPIXELS) == 0)
    )


def _patch_dds_header_mip0(hdr: bytearray, out_fourcc: Optional[bytes], linear_or_pitch: int, is_compressed: bool) -> bytes:
    flags = struct.unpack_from("<I", hdr, 8)[0]
    flags &= ~(DDSD_MIPMAPCOUNT | DDSD_LINEARSIZE | DDSD_PITCH)
    flags |= DDSD_LINEARSIZE if is_compressed else DDSD_PITCH
    struct.pack_into("<I", hdr, 8, flags)
    struct.pack_into("<I", hdr, 20, linear_or_pitch)  # dwPitchOrLinearSize
    struct.pack_into("<I", hdr, 28, 1)                # dwMipMapCount = 1
    if out_fourcc is not None:
        hdr[84:88] = out_fourcc
    caps = struct.unpack_from("<I", hdr, 108)[0]
    caps = (caps & ~(DDSCAPS_COMPLEX | DDSCAPS_MIPMAP)) | DDSCAPS_TEXTURE
    struct.pack_into("<I", hdr, 108, caps)
    struct.pack_into("<I", hdr, 112, 0)  # dwCaps2 = 0
    return bytes(hdr)


def dst_to_dds_mip0(raw: bytes) -> Optional[bytes]:
    if not raw or len(raw) < 128:
        return None
    magic, dw_size, dw_flags, height, width, _pitch, _depth, mip_count = struct.unpack_from("<8I", raw, 0)
    if magic != DDS_MAGIC or dw_size != 0x7C or (dw_flags & 0x1007) != 0x1007:
        return None
    if width <= 0 or height <= 0 or mip_count >= 16:
        return None
    pf_size, pf_flags = struct.unpack_from("<2I", raw, 76)
    if pf_size != 0x20:
        return None
    fourcc = raw[84:88]
    bpp, rmask, gmask, bmask, amask = struct.unpack_from("<5I", raw, 88)

    data_len = len(raw) - 128
    caps2 = struct.unpack_from("<I", raw, 112)[0]
    is_cubemap = (caps2 & DDSCAPS2_CUBEMAP) != 0
    hdr = bytearray(raw[:128])

    if fourcc == FOURCC_DST1:
        if is_cubemap:
            return None
        nblk = _mip0_block_count(width, height)
        mip0_bytes = nblk * 8
        off_c = 128
        off_cidx = 128 + (data_len >> 1)
        if off_c + nblk * 4 > len(raw) or off_cidx + nblk * 4 > len(raw):
            return None
        c01 = np.frombuffer(raw, dtype=np.uint8, count=nblk * 4, offset=off_c).reshape(nblk, 4)
        cidx = np.frombuffer(raw, dtype=np.uint8, count=nblk * 4, offset=off_cidx).reshape(nblk, 4)
        out = np.empty((nblk, 8), dtype=np.uint8)
        out[:, 0:4] = c01
        out[:, 4:8] = cidx
        return _patch_dds_header_mip0(hdr, FOURCC_DXT1, mip0_bytes, True) + out.tobytes()

    if fourcc == FOURCC_DST3:
        if is_cubemap:
            return None
        nblk = _mip0_block_count(width, height)
        mip0_bytes = nblk * 16
        off_a = 128
        off_c = 128 + (data_len >> 1)
        off_cidx = off_c + (data_len >> 2)
        if off_a + nblk * 8 > len(raw) or off_c + nblk * 4 > len(raw) or off_cidx + nblk * 4 > len(raw):
            return None
        alpha = np.frombuffer(raw, dtype=np.uint8, count=nblk * 8, offset=off_a).reshape(nblk, 8)
        c01 = np.frombuffer(raw, dtype=np.uint8, count=nblk * 4, offset=off_c).reshape(nblk, 4)
        cidx = np.frombuffer(raw, dtype=np.uint8, count=nblk * 4, offset=off_cidx).reshape(nblk, 4)
        out = np.empty((nblk, 16), dtype=np.uint8)
        out[:, 0:8] = alpha
        out[:, 8:12] = c01
        out[:, 12:16] = cidx
        return _patch_dds_header_mip0(hdr, FOURCC_DXT3, mip0_bytes, True) + out.tobytes()

    if fourcc == FOURCC_DST5:
        if is_cubemap:
            return None
        nblk = _mip0_block_count(width, height)
        mip0_bytes = nblk * 16
        off_a = 128
        off_c = 128 + (data_len >> 3)
        off_aidx = off_c + (data_len >> 2)
        off_cidx = off_aidx + ((data_len * 6) >> 4)
        if (
            off_a + nblk * 2 > len(raw)
            or off_c + nblk * 4 > len(raw)
            or off_aidx + nblk * 6 > len(raw)
            or off_cidx + nblk * 4 > len(raw)
        ):
            return None
        a01 = np.frombuffer(raw, dtype=np.uint8, count=nblk * 2, offset=off_a).reshape(nblk, 2)
        c01 = np.frombuffer(raw, dtype=np.uint8, count=nblk * 4, offset=off_c).reshape(nblk, 4)
        aidx = np.frombuffer(raw, dtype=np.uint8, count=nblk * 6, offset=off_aidx).reshape(nblk, 6)
        cidx = np.frombuffer(raw, dtype=np.uint8, count=nblk * 4, offset=off_cidx).reshape(nblk, 4)
        out = np.empty((nblk, 16), dtype=np.uint8)
        out[:, 0:2] = a01
        out[:, 2:8] = aidx
        out[:, 8:12] = c01
        out[:, 12:16] = cidx
        return _patch_dds_header_mip0(hdr, FOURCC_DXT5, mip0_bytes, True) + out.tobytes()

    if (pf_flags & DDPF_FOURCC) != 0 and fourcc in (FOURCC_DXT1, FOURCC_DXT3, FOURCC_DXT5):
        block_sz = 8 if fourcc == FOURCC_DXT1 else 16
        mip0_bytes = _mip0_block_count(width, height) * block_sz
        if 128 + mip0_bytes > len(raw):
            return None
        return _patch_dds_header_mip0(hdr, fourcc, mip0_bytes, True) + raw[128:128 + mip0_bytes]

    if _is_bgra8(pf_flags, bpp, rmask, gmask, bmask, amask):
        pitch = width * 4
        mip0_bytes = pitch * height
        if 128 + mip0_bytes > len(raw):
            return None
        return _patch_dds_header_mip0(hdr, None, pitch, False) + raw[128:128 + mip0_bytes]

    return None


def ensure_dds_cached(store, inst: int, cache_dir: str, group_id: Optional[int] = None) -> Optional[str]:
    if not inst or not cache_dir or store is None or not store.ready:
        return None
    inst_u64 = int(inst) & 0xFFFFFFFFFFFFFFFF
    out_path = os.path.join(cache_dir, f"{inst_u64:016x}.dds")
    if os.path.isfile(out_path) and os.path.getsize(out_path) > 128:
        try:
            with open(out_path, "rb") as f:
                hdr = f.read(32)
            if len(hdr) >= 32 and struct.unpack_from("<I", hdr, 0x1C)[0] == 1:
                return out_path
        except OSError:
            pass
    # T_DST = 0x00B2D882
    raw = store.read(0x00B2D882, inst_u64, group_id=group_id)
    if not raw:
        return None
    dds = dst_to_dds_mip0(raw)
    if not dds:
        return None
    os.makedirs(cache_dir, exist_ok=True)
    tmp_path = out_path + ".tmp"
    try:
        with open(tmp_path, "wb") as f:
            f.write(dds)
        os.replace(tmp_path, out_path)
        return out_path
    except OSError:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass
        return None


def dds_has_translucent_alpha(dds_path: str) -> bool:
    if not dds_path or not os.path.isfile(dds_path):
        return False
    try:
        with open(dds_path, "rb") as f:
            hdr = f.read(128)
            if len(hdr) < 128:
                return False
            magic, _dw_size, _dw_flags, height, width = struct.unpack_from("<5I", hdr, 0)
            if magic != DDS_MAGIC or width <= 0 or height <= 0:
                return False
            pf_flags = struct.unpack_from("<I", hdr, 80)[0]
            fourcc = hdr[84:88]
            bpp, rmask, gmask, bmask, amask = struct.unpack_from("<5I", hdr, 88)
            if (pf_flags & DDPF_FOURCC) != 0:
                if fourcc == FOURCC_DXT1:
                    return False
                if fourcc == FOURCC_DXT5:
                    nblk = _mip0_block_count(width, height)
                    body = f.read(nblk * 16)
                    if len(body) < nblk * 16:
                        return False
                    arr = np.frombuffer(body, dtype=np.uint8).reshape(nblk, 16)
                    a0 = arr[:, 0]
                    a1 = arr[:, 1]
                    return bool(np.any((a0 < 250) | (a1 < 250)))
                if fourcc == FOURCC_DXT3:
                    nblk = _mip0_block_count(width, height)
                    body = f.read(nblk * 16)
                    if len(body) < nblk * 16:
                        return False
                    arr = np.frombuffer(body, dtype=np.uint8).reshape(nblk, 16)
                    alpha = arr[:, 0:8]
                    return bool(np.any(alpha != 0xFF))
                return False
            if (pf_flags & DDPF_ALPHAPIXELS) != 0 and _is_bgra8(pf_flags, bpp, rmask, gmask, bmask, amask):
                body = f.read(width * height * 4)
                if len(body) < width * height * 4:
                    return False
                arr = np.frombuffer(body, dtype=np.uint8).reshape(-1, 4)
                return bool(np.any(arr[:, 3] < 250))
    except OSError:
        return False
    return False


def dds_has_semitransparent_glass_alpha(dds_path: str, min_mid_frac: float = 0.10, max_zero_frac: float = 0.01) -> bool:
    if not dds_path or not os.path.isfile(dds_path):
        return False
    try:
        with open(dds_path, "rb") as f:
            dds_bytes = f.read()
        rgba = decode_dds_rgba_mip0(dds_bytes)
        if rgba is None:
            return False
        a = rgba[:, :, 3]
        if not bool(np.any(a < 250)):
            return False
        zero_frac = float((a < 10).mean())
        if zero_frac > max_zero_frac:
            return False
        mid_frac = float(((a >= 10) & (a <= 245)).mean())
        return mid_frac >= min_mid_frac
    except OSError:
        return False


def _decode_dxt_color_blocks(cb: np.ndarray, force_four: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    c0 = cb[:, 0].astype(np.uint16) | (cb[:, 1].astype(np.uint16) << 8)
    c1 = cb[:, 2].astype(np.uint16) | (cb[:, 3].astype(np.uint16) << 8)

    def _rgb(c: np.ndarray) -> np.ndarray:
        r = ((c >> 11) & 31).astype(np.int32)
        g = ((c >> 5) & 63).astype(np.int32)
        b = (c & 31).astype(np.int32)
        return np.stack([(r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2)], axis=1)

    p0, p1 = _rgb(c0), _rgb(c1)
    four = np.ones((len(c0), 1), dtype=bool) if force_four else (c0 > c1)[:, None]
    p2 = np.where(four, (2 * p0 + p1) // 3, (p0 + p1) // 2)
    p3 = np.where(four, (p0 + 2 * p1) // 3, 0)
    pal = np.stack([p0, p1, p2, p3], axis=1)
    idx32 = (
        cb[:, 4].astype(np.uint32)
        | (cb[:, 5].astype(np.uint32) << 8)
        | (cb[:, 6].astype(np.uint32) << 16)
        | (cb[:, 7].astype(np.uint32) << 24)
    )
    shifts = (2 * np.arange(16, dtype=np.uint32))[None, :]
    idx = ((idx32[:, None] >> shifts) & 3).astype(np.intp)
    col = np.take_along_axis(pal, idx[:, :, None], axis=1).astype(np.uint8)
    alpha1 = np.where((~four) & (idx == 3), 0, 255).astype(np.uint8)
    return col, alpha1


def decode_dds_rgba_mip0(dds_bytes: bytes) -> Optional[np.ndarray]:
    if not dds_bytes or len(dds_bytes) < 128:
        return None
    magic, _dw_size, _dw_flags, height, width = struct.unpack_from("<5I", dds_bytes, 0)
    if magic != DDS_MAGIC or width <= 0 or height <= 0:
        return None
    pf_flags = struct.unpack_from("<I", dds_bytes, 80)[0]
    fourcc = dds_bytes[84:88]
    bpp, rmask, gmask, bmask, amask = struct.unpack_from("<5I", dds_bytes, 88)
    body = dds_bytes[128:]

    if (pf_flags & DDPF_FOURCC) != 0:
        bw, bh = (width + 3) // 4, (height + 3) // 4
        n = bw * bh
        if fourcc == FOURCC_DXT1:
            if len(body) < n * 8:
                return None
            cb = np.frombuffer(body, dtype=np.uint8, count=n * 8).reshape(n, 8)
            col, alpha = _decode_dxt_color_blocks(cb)
        elif fourcc == FOURCC_DXT5:
            if len(body) < n * 16:
                return None
            blk = np.frombuffer(body, dtype=np.uint8, count=n * 16).reshape(n, 16)
            a0 = blk[:, 0].astype(np.int32)
            a1 = blk[:, 1].astype(np.int32)
            ai = blk[:, 2:8].astype(np.uint64)
            a64 = (
                ai[:, 0]
                | (ai[:, 1] << 8)
                | (ai[:, 2] << 16)
                | (ai[:, 3] << 24)
                | (ai[:, 4] << 32)
                | (ai[:, 5] << 40)
            )
            abits = np.stack([((a64 >> (3 * k)) & 7).astype(np.int32) for k in range(16)], axis=1)
            ap = np.empty((n, 8), dtype=np.int32)
            ap[:, 0], ap[:, 1] = a0, a1
            gt = a0 > a1
            for k in range(1, 7):
                ap[:, k + 1] = np.where(gt, ((7 - k) * a0 + k * a1) // 7, 0)
            for k in range(1, 5):
                ap[:, k + 1] = np.where(gt, ap[:, k + 1], ((5 - k) * a0 + k * a1) // 5)
            ap[:, 6] = np.where(gt, ap[:, 6], 0)
            ap[:, 7] = np.where(gt, ap[:, 7], 255)
            alpha = np.take_along_axis(ap, abits, axis=1).astype(np.uint8)
            col, _ = _decode_dxt_color_blocks(blk[:, 8:16], force_four=True)
        elif fourcc == FOURCC_DXT3:
            if len(body) < n * 16:
                return None
            blk = np.frombuffer(body, dtype=np.uint8, count=n * 16).reshape(n, 16)
            ab = blk[:, 0:8]
            alpha = np.empty((n, 16), dtype=np.uint8)
            for k in range(8):
                alpha[:, 2 * k] = (ab[:, k] & 0x0F) * 17
                alpha[:, 2 * k + 1] = ((ab[:, k] >> 4) & 0x0F) * 17
            col, _ = _decode_dxt_color_blocks(blk[:, 8:16], force_four=True)
        else:
            return None
        rgba = np.concatenate([col, alpha[:, :, None]], axis=2)
        return rgba.reshape(bh, bw, 4, 4, 4).transpose(0, 2, 1, 3, 4).reshape(bh * 4, bw * 4, 4)[:height, :width]

    if _is_bgra8(pf_flags, bpp, rmask, gmask, bmask, amask):
        need = width * height * 4
        if len(body) < need:
            return None
        bgra = np.frombuffer(body, dtype=np.uint8, count=need).reshape(height, width, 4)
        rgba = bgra[:, :, [2, 1, 0, 3]].copy()
        return rgba
    return None


def extract_ridge_strip_rgba(
    rgba: np.ndarray,
    row0: int = 128,
    row1: int = 172,
    tile_row: int = 140,
    margin: int = 3,
    min_w: int = 48,
) -> Tuple[np.ndarray, int, int]:
    h, w = rgba.shape[:2]
    r0 = max(0, min(h - 1, int(row0)))
    r1 = max(r0 + 1, min(h, int(row1)))
    if h < 200 or w < 64:
        strip = rgba.copy()
        strip[..., 3] = 255
        return strip, 0, w

    lim = w
    for r in range(max(0, r0 - 40), max(0, r0 - 4)):
        xs = np.nonzero(rgba[r, :, 3] > 10)[0]
        if len(xs):
            lim = min(lim, int(xs[0]) + (tile_row - r))
    lim = max(min(min_w, w), min(w, lim - margin))

    col = rgba[r0:r1, :lim, :3].astype(np.float32).transpose(1, 0, 2).reshape(lim, -1)
    best = None
    if lim >= min_w * 2:
        d_mat = np.abs(col[:, None, :] - col[None, :, :]).mean(axis=2)
        nat = float(np.median([d_mat[i, i + 1] for i in range(lim - 1)])) + 1.0
        mw = max(min_w, lim // 2)
        cands = [
            (float(d_mat[b - 1, a]), a, b)
            for a in range(0, lim - mw + 1)
            for b in range(a + mw, lim + 1)
        ]
        good = [c for c in cands if c[0] <= nat * 1.5]
        best = (
            max(good, key=lambda c: (c[2] - c[1], -c[0]))
            if good
            else min(cands, key=lambda c: (c[0], -(c[2] - c[1])))
        )
    a, b = (best[1], best[2]) if best else (0, lim)
    strip = rgba[r0:r1, a:b].copy()
    strip[..., 3] = 255
    return strip, a, b
