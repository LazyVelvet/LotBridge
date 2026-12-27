# -*- coding: utf-8 -*-

import json
import os
import struct
from typing import Dict, List, Optional, Tuple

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

DEFAULT_MAX_CC_TEXTURE_SIZE = 1024
_MAX_VALID_DIM = 16384
FOURCC_DX10 = b"DX10"


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def default_mods_dds_dir(dds_dir: str) -> str:
    if not dds_dir:
        return ""
    norm = os.path.normpath(dds_dir)
    parent = os.path.dirname(norm)
    return os.path.join(parent, "dds_mods") if parent else (norm + "_mods")


def clear_mods_dds_cache(dds_mods_dir: str) -> int:
    if not dds_mods_dir or not os.path.isdir(dds_mods_dir):
        return 0
    removed = 0
    for name in os.listdir(dds_mods_dir):
        low = name.lower()
        if low.endswith(".dds") or low.endswith(".tmp") or low == _ALPHA_CACHE_FILE:
            fp = os.path.join(dds_mods_dir, name)
            try:
                if os.path.isfile(fp):
                    os.remove(fp)
                    removed += 1
            except OSError:
                pass
    return removed


def inspect_dds_issue(raw: bytes) -> Optional[str]:
    if not raw or len(raw) < 128:
        return "empty_or_truncated_header"
    magic, dw_size, dw_flags, height, width, _pitch, _depth, mip_count = struct.unpack_from("<8I", raw, 0)
    if magic != DDS_MAGIC or dw_size != 0x7C or (dw_flags & 0x1007) != 0x1007:
        return "invalid_magic_or_header"
    if width <= 0 or height <= 0 or width > _MAX_VALID_DIM or height > _MAX_VALID_DIM or mip_count >= 16:
        return f"invalid_dimensions_{width}x{height}_mips{mip_count}"
    pf_size, pf_flags = struct.unpack_from("<2I", raw, 76)
    if pf_size != 0x20:
        return f"invalid_pf_size_{pf_size}"
    fourcc = raw[84:88]
    bpp, rmask, gmask, bmask, amask = struct.unpack_from("<5I", raw, 88)
    caps2 = struct.unpack_from("<I", raw, 112)[0]
    if (caps2 & DDSCAPS2_CUBEMAP) != 0 and fourcc in (FOURCC_DST1, FOURCC_DST3, FOURCC_DST5):
        return "unsupported_cubemap"
    if fourcc == FOURCC_DX10:
        return "unsupported_dx10"
    if fourcc in (FOURCC_DST1, FOURCC_DST3, FOURCC_DST5):
        return "truncated_data"
    if (pf_flags & DDPF_FOURCC) != 0:
        if fourcc in (FOURCC_DXT1, FOURCC_DXT3, FOURCC_DXT5):
            return "truncated_data"
        tag = "".join(chr(b) if 32 <= b < 127 else "?" for b in fourcc)
        return f"unsupported_fourcc_{tag}"
    if _is_bgra8(pf_flags, bpp, rmask, gmask, bmask, amask):
        return "truncated_data"
    return f"unsupported_uncompressed_{bpp}bpp"


def _encode_bgra8_dds(rgba: np.ndarray) -> bytes:
    h, w = int(rgba.shape[0]), int(rgba.shape[1])
    pitch = w * 4
    hdr = bytearray(128)
    struct.pack_into(
        "<8I",
        hdr,
        0,
        DDS_MAGIC,
        0x7C,
        0x1007 | DDSD_PITCH,
        h,
        w,
        pitch,
        0,
        1,
    )
    struct.pack_into(
        "<8I",
        hdr,
        76,
        0x20,
        DDPF_RGB | DDPF_ALPHAPIXELS,
        0,
        32,
        BGRA8_R,
        BGRA8_G,
        BGRA8_B,
        BGRA8_A,
    )
    struct.pack_into("<I", hdr, 108, DDSCAPS_TEXTURE)
    bgra = np.ascontiguousarray(rgba[:, :, [2, 1, 0, 3]], dtype=np.uint8)
    return bytes(hdr) + bgra.tobytes()


def _downscale_rgba_to_max(rgba: np.ndarray, max_size: int) -> np.ndarray:
    cur = rgba
    while max(cur.shape[0], cur.shape[1]) > max_size:
        h, w = cur.shape[0], cur.shape[1]
        if h >= 2 and w >= 2 and (h > max_size * 1.5 or w > max_size * 1.5):
            h2 = (h // 2) * 2
            w2 = (w // 2) * 2
            if h2 * w2 > 4096 * 4096:
                cur = np.ascontiguousarray(cur[:h2:2, :w2:2])
            else:
                blk = cur[:h2, :w2].reshape(h2 // 2, 2, w2 // 2, 2, 4).astype(np.uint16)
                cur = ((blk.sum(axis=(1, 3)) + 2) >> 2).astype(np.uint8)
        else:
            scale = float(max_size) / float(max(h, w))
            nh = max(1, int(round(h * scale)))
            nw = max(1, int(round(w * scale)))
            ys = np.clip((np.arange(nh) * h) // nh, 0, h - 1)
            xs = np.clip((np.arange(nw) * w) // nw, 0, w - 1)
            cur = np.ascontiguousarray(cur[ys][:, xs])
            break
    return cur


def process_cc_dds_mip0(
    dds_bytes: bytes,
    max_size: int = DEFAULT_MAX_CC_TEXTURE_SIZE,
) -> Tuple[Optional[bytes], bool, bool, Optional[str]]:
    if not dds_bytes or len(dds_bytes) < 128 or dds_bytes[:4] != b"DDS ":
        return None, False, False, "empty_dds"
    height, width = struct.unpack_from("<2I", dds_bytes, 12)
    if width <= 0 or height <= 0 or width > _MAX_VALID_DIM or height > _MAX_VALID_DIM:
        return None, False, False, f"invalid_dimensions_{width}x{height}"
    was_npot = not (_is_power_of_two(width) and _is_power_of_two(height))
    if max_size and max_size > 0 and (width > max_size or height > max_size):
        rgba = decode_dds_rgba_mip0(dds_bytes)
        if rgba is None:
            return None, False, was_npot, "downscale_decode_failed"
        small = _downscale_rgba_to_max(rgba, int(max_size))
        return _encode_bgra8_dds(small), True, was_npot, None
    pf_flags = struct.unpack_from("<I", dds_bytes, 80)[0]
    fourcc = dds_bytes[84:88]
    if pf_flags & DDPF_FOURCC:
        if fourcc == b"DXT1":
            exp = _mip0_block_count(width, height) * 8
        elif fourcc in (b"DXT3", b"DXT5"):
            exp = _mip0_block_count(width, height) * 16
        else:
            exp = 0
        if exp and len(dds_bytes) < 128 + exp:
            return None, False, was_npot, "truncated_mip0"
    elif pf_flags & DDPF_RGB:
        bpp = struct.unpack_from("<I", dds_bytes, 88)[0]
        if bpp in (24, 32):
            exp = width * height * (bpp // 8)
            if len(dds_bytes) < 128 + exp:
                return None, False, was_npot, "truncated_mip0"
    return dds_bytes, False, was_npot, None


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
    if width <= 0 or height <= 0 or width > _MAX_VALID_DIM or height > _MAX_VALID_DIM or mip_count >= 16:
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


def _dds_cache_valid(out_path: str) -> bool:
    if not os.path.isfile(out_path) or os.path.getsize(out_path) <= 128:
        return False
    try:
        with open(out_path, "rb") as f:
            hdr = f.read(32)
        return len(hdr) >= 32 and struct.unpack_from("<I", hdr, 0x1C)[0] == 1
    except OSError:
        return False


def _write_dds_atomic(out_path: str, data: bytes) -> bool:
    tmp_path = out_path + ".tmp"
    try:
        with open(tmp_path, "wb") as f:
            f.write(data)
        os.replace(tmp_path, out_path)
        return True
    except OSError:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass
        return False


def _dds_cache_path(
    cache_dir: str,
    mods_cache_dir: str,
    inst_u64: int,
    is_mod: bool,
    actual_grp: int,
) -> str:
    if is_mod and mods_cache_dir:
        return os.path.join(mods_cache_dir, f"{inst_u64:016x}_{int(actual_grp) & 0xFFFFFFFF:08x}.dds")
    return os.path.join(cache_dir, f"{inst_u64:016x}.dds")


def prefetch_dds_cache(
    store,
    requests: List[Tuple[int, Optional[int]]],
    cache_dir: str,
    mods_cache_dir: str = "",
    max_cc_texture_size: int = DEFAULT_MAX_CC_TEXTURE_SIZE,
    stats: Optional[Dict[str, int]] = None,
    failed_out: Optional[set] = None,
) -> int:
    if not cache_dir or store is None or not store.ready or not requests:
        return 0
    if not hasattr(store, "batch_read_grouped"):
        return 0
    mods_dir = mods_cache_dir if mods_cache_dir else default_mods_dds_dir(cache_dir)
    has_src_api = hasattr(store, "resolve_source") and hasattr(store, "batch_read_grouped_with_source")

    T_DST = 0x00B2D882
    dedup: List[Tuple[int, Optional[int]]] = []
    seen = set()
    for inst, grp in requests:
        if not inst:
            continue
        inst_u64 = int(inst) & 0xFFFFFFFFFFFFFFFF
        g = int(grp) if grp else None
        rk = (inst_u64, g)
        if rk in seen:
            continue
        seen.add(rk)
        dedup.append(rk)
    if not dedup:
        return 0

    if has_src_api and hasattr(store, "prefetch"):
        store.prefetch(T_DST, [inst_u64 for inst_u64, _g in dedup])

    todo: List[Tuple[int, Optional[int], str, bool, int]] = []
    for inst_u64, g in dedup:
        if has_src_api:
            src = store.resolve_source(T_DST, inst_u64, g)
            if src is None and g is not None:
                if hasattr(store, "is_deleted_in_overlay") and store.is_deleted_in_overlay(T_DST, inst_u64, g):
                    continue
                src = store.resolve_source(T_DST, inst_u64, None)
                g_use = None
            else:
                g_use = g
            if src is None:
                continue
            is_mod, actual_grp = src
            out_path = _dds_cache_path(cache_dir, mods_dir, inst_u64, is_mod, actual_grp)
            if _dds_cache_valid(out_path):
                continue
            todo.append((inst_u64, g_use, out_path, is_mod, actual_grp))
        else:
            out_path = _dds_cache_path(cache_dir, mods_dir, inst_u64, False, 0)
            if _dds_cache_valid(out_path):
                continue
            todo.append((inst_u64, g, out_path, False, 0))

    if not todo:
        return 0

    if has_src_api:
        raw_src_map = store.batch_read_grouped_with_source([(T_DST, inst_u64, g) for inst_u64, g, _p, _m, _ag in todo])
    else:
        raw_map = store.batch_read_grouped([(T_DST, inst_u64, g) for inst_u64, g, _p, _m, _ag in todo])
        raw_src_map = {k: (v, False, 0) for k, v in raw_map.items()}

    written = 0
    for inst_u64, g, _out_path, _is_mod, _actual_grp in todo:
        item = raw_src_map.get((T_DST, inst_u64, g))
        if not item:
            continue
        raw, is_mod, actual_grp = item
        if not raw:
            continue
        dds = dst_to_dds_mip0(raw)
        if not dds:
            issue = inspect_dds_issue(raw)
            if failed_out is not None:
                failed_out.add((inst_u64, g))
            if stats is not None:
                stats["unsupported_dst"] = stats.get("unsupported_dst", 0) + 1
            print(f"[sims4] unsupported_dst inst=0x{inst_u64:016x} grp=0x{actual_grp:08x} mod={int(is_mod)}: {issue}")
            continue
        if is_mod:
            dds, was_downscaled, was_npot, cc_issue = process_cc_dds_mip0(dds, max_size=max_cc_texture_size)
            if dds is None:
                if failed_out is not None:
                    failed_out.add((inst_u64, g))
                if stats is not None:
                    stats["unsupported_dst"] = stats.get("unsupported_dst", 0) + 1
                print(f"[sims4] unsupported_dst (CC) inst=0x{inst_u64:016x} grp=0x{actual_grp:08x}: {cc_issue}")
                continue
            if was_downscaled and stats is not None:
                stats["cc_tex_downscaled"] = stats.get("cc_tex_downscaled", 0) + 1
            if was_npot:
                if stats is not None:
                    stats["cc_npot_tex"] = stats.get("cc_npot_tex", 0) + 1
                print(f"[sims4] CC NPOT texture inst=0x{inst_u64:016x} grp=0x{actual_grp:08x} (downscaled={was_downscaled})")
        target_dir = mods_dir if (is_mod and mods_dir) else cache_dir
        out_path = _dds_cache_path(cache_dir, mods_dir, inst_u64, is_mod, actual_grp)
        os.makedirs(target_dir, exist_ok=True)
        if _write_dds_atomic(out_path, dds):
            written += 1
    return written


def ensure_dds_cached(
    store,
    inst: int,
    cache_dir: str,
    group_id: Optional[int] = None,
    mods_cache_dir: str = "",
    max_cc_texture_size: int = DEFAULT_MAX_CC_TEXTURE_SIZE,
    stats: Optional[Dict[str, int]] = None,
) -> Optional[str]:
    if not inst or not cache_dir or store is None or not store.ready:
        return None
    inst_u64 = int(inst) & 0xFFFFFFFFFFFFFFFF
    mods_dir = mods_cache_dir if mods_cache_dir else default_mods_dds_dir(cache_dir)
    T_DST = 0x00B2D882

    if hasattr(store, "resolve_source") and hasattr(store, "read_with_source"):
        src = store.resolve_source(T_DST, inst_u64, group_id=group_id)
        if src is None:
            return None
        is_mod, actual_grp = src
        out_path = _dds_cache_path(cache_dir, mods_dir, inst_u64, is_mod, actual_grp)
        if _dds_cache_valid(out_path):
            return out_path
        item = store.read_with_source(T_DST, inst_u64, group_id=group_id)
        if not item:
            return None
        raw, is_mod, actual_grp = item
    else:
        is_mod, actual_grp = False, 0
        out_path = _dds_cache_path(cache_dir, mods_dir, inst_u64, False, 0)
        if _dds_cache_valid(out_path):
            return out_path
        raw = store.read(T_DST, inst_u64, group_id=group_id)

    if not raw:
        return None
    dds = dst_to_dds_mip0(raw)
    if not dds:
        issue = inspect_dds_issue(raw)
        if stats is not None:
            stats["unsupported_dst"] = stats.get("unsupported_dst", 0) + 1
        print(f"[sims4] unsupported_dst inst=0x{inst_u64:016x} grp=0x{actual_grp:08x} mod={int(is_mod)}: {issue}")
        return None
    if is_mod:
        dds, was_downscaled, was_npot, cc_issue = process_cc_dds_mip0(dds, max_size=max_cc_texture_size)
        if dds is None:
            if stats is not None:
                stats["unsupported_dst"] = stats.get("unsupported_dst", 0) + 1
            print(f"[sims4] unsupported_dst (CC) inst=0x{inst_u64:016x} grp=0x{actual_grp:08x}: {cc_issue}")
            return None
        if was_downscaled:
            if stats is not None:
                stats["cc_tex_downscaled"] = stats.get("cc_tex_downscaled", 0) + 1
            print(f"[sims4] CC texture downscaled to <={max_cc_texture_size}px inst=0x{inst_u64:016x} grp=0x{actual_grp:08x}")
        if was_npot:
            if stats is not None:
                stats["cc_npot_tex"] = stats.get("cc_npot_tex", 0) + 1
            print(f"[sims4] CC NPOT texture inst=0x{inst_u64:016x} grp=0x{actual_grp:08x} (downscaled={was_downscaled})")

    target_dir = mods_dir if (is_mod and mods_dir) else cache_dir
    out_path = _dds_cache_path(cache_dir, mods_dir, inst_u64, is_mod, actual_grp)
    os.makedirs(target_dir, exist_ok=True)
    return out_path if _write_dds_atomic(out_path, dds) else None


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
                    cand = (a0 < 250) | (a1 < 250)
                    if not bool(np.any(cand)):
                        return False
                    # Check actual referenced 3-bit alpha indices so opaque blocks
                    # with unused endpoints (e.g. a0=255, a1=0, all idx=0) are not flagged.
                    sub = arr[cand]
                    sa0 = sub[:, 0].astype(np.int32)
                    sa1 = sub[:, 1].astype(np.int32)
                    bits = np.zeros(sub.shape[0], dtype=np.uint64)
                    for k in range(6):
                        bits |= sub[:, 2 + k].astype(np.uint64) << np.uint64(8 * k)
                    pal = np.empty((sub.shape[0], 8), dtype=np.int32)
                    pal[:, 0] = sa0
                    pal[:, 1] = sa1
                    m = sa0 > sa1
                    for j in range(1, 7):
                        pal[m, j + 1] = ((7 - j) * sa0[m] + j * sa1[m] + 3) // 7
                    nm = ~m
                    for j in range(1, 5):
                        pal[nm, j + 1] = ((5 - j) * sa0[nm] + j * sa1[nm] + 2) // 5
                    pal[nm, 6] = 0
                    pal[nm, 7] = 255
                    row_idx = np.arange(sub.shape[0])
                    for p in range(16):
                        idx = ((bits >> np.uint64(3 * p)) & np.uint64(7)).astype(np.int32)
                        if bool(np.any(pal[row_idx, idx] < 250)):
                            return True
                    return False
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


_ALPHA_CACHE_FILE = "_alpha_flags.json"
_ALPHA_CACHE_VERSION = 2


class AlphaFlagsCache:

    def __init__(self, cache_dir: str):
        self.cache_dir = cache_dir
        self.path = os.path.join(cache_dir, _ALPHA_CACHE_FILE) if cache_dir else ""
        self._entries: Dict[str, List] = {}
        self._dirty = False
        self._load()

    def _load(self):
        if not self.path or not os.path.isfile(self.path):
            return
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and data.get("v") == _ALPHA_CACHE_VERSION:
                entries = data.get("entries")
                if isinstance(entries, dict):
                    self._entries = entries
        except (OSError, ValueError, TypeError):
            self._entries = {}

    def _key_and_sig(self, dds_path: str) -> Optional[Tuple[str, int, int]]:
        if not dds_path:
            return None
        try:
            st = os.stat(dds_path)
        except OSError:
            return None
        size = int(st.st_size)
        mtime_ns = int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9)))
        if self.cache_dir:
            try:
                norm_dir = os.path.normcase(os.path.abspath(self.cache_dir))
                norm_fp = os.path.normcase(os.path.abspath(dds_path))
                if os.path.dirname(norm_fp) == norm_dir:
                    return (os.path.basename(dds_path).lower(), size, mtime_ns)
            except Exception:
                pass
        return (os.path.normcase(os.path.abspath(dds_path)), size, mtime_ns)

    def _get_entry(self, dds_path: str) -> Optional[Tuple[str, List]]:
        ks = self._key_and_sig(dds_path)
        if ks is None:
            return None
        key, size, mtime_ns = ks
        ent = self._entries.get(key)
        if isinstance(ent, list) and len(ent) == 4 and ent[0] == size and ent[1] == mtime_ns:
            return (key, ent)
        return (key, [size, mtime_ns, None, None])

    def get_translucent(self, dds_path: str) -> bool:
        item = self._get_entry(dds_path)
        if item is None:
            return False
        key, ent = item
        if ent[2] is not None:
            return bool(ent[2])
        val = bool(dds_has_translucent_alpha(dds_path))
        ent[2] = 1 if val else 0
        self._entries[key] = ent
        self._dirty = True
        return val

    def get_semitransparent_glass(self, dds_path: str, min_mid_frac: float = 0.10, max_zero_frac: float = 0.01) -> bool:
        use_cache = (min_mid_frac == 0.10 and max_zero_frac == 0.01)
        if not use_cache:
            return dds_has_semitransparent_glass_alpha(dds_path, min_mid_frac=min_mid_frac, max_zero_frac=max_zero_frac)
        item = self._get_entry(dds_path)
        if item is None:
            return False
        key, ent = item
        if ent[3] is not None:
            return bool(ent[3])
        val = bool(dds_has_semitransparent_glass_alpha(dds_path, min_mid_frac=min_mid_frac, max_zero_frac=max_zero_frac))
        ent[3] = 1 if val else 0
        self._entries[key] = ent
        self._dirty = True
        return val

    def save(self):
        if not self._dirty or not self.path:
            return
        try:
            os.makedirs(self.cache_dir, exist_ok=True)
            tmp_path = self.path + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump({"v": _ALPHA_CACHE_VERSION, "entries": self._entries}, f, separators=(",", ":"))
            os.replace(tmp_path, self.path)
            self._dirty = False
        except OSError:
            try:
                if os.path.exists(self.path + ".tmp"):
                    os.remove(self.path + ".tmp")
            except OSError:
                pass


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
        if (pf_flags & DDPF_ALPHAPIXELS) == 0:
            rgba[:, :, 3] = 255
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
