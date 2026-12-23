# -*- coding: utf-8 -*-

import re
import struct
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

BLUEPRINT_MAGIC = 0xFEA1BAAD
BLUEPRINT_MAGIC_BYTES = b"\xAD\xBA\xA1\xFE"


# =============================================================================
# =============================================================================

def snappy_decompress(src: bytes) -> bytes:
    n = len(src)
    pos = 0
    uncomp_len = 0
    shift = 0
    while pos < n:
        b = src[pos]
        pos += 1
        uncomp_len |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            break
        shift += 7
    out = bytearray()
    out_extend = out.extend
    while pos < n:
        tag = src[pos]
        pos += 1
        tt = tag & 3
        if tt == 0:
            lit = tag >> 2
            if lit >= 60:
                eb = lit - 59
                lit = int.from_bytes(src[pos:pos + eb], "little")
                pos += eb
            lit += 1
            out_extend(src[pos:pos + lit])
            pos += lit
        else:
            if tt == 1:
                length = ((tag >> 2) & 7) + 4
                offset = ((tag >> 5) << 8) | src[pos]
                pos += 1
            elif tt == 2:
                length = (tag >> 2) + 1
                offset = src[pos] | (src[pos + 1] << 8)
                pos += 2
            else:
                length = (tag >> 2) + 1
                offset = int.from_bytes(src[pos:pos + 4], "little")
                pos += 4
            if offset <= 0 or offset > len(out):
                raise ValueError(f"Corrupted Snappy offset={offset} at len={len(out)}")
            start = len(out) - offset
            if offset >= length:
                out_extend(out[start:start + length])
            else:
                chunk = out[start:]
                reps, rem = divmod(length, len(chunk))
                out_extend(chunk * reps)
                if rem:
                    out_extend(chunk[:rem])
    if len(out) != uncomp_len:
        raise ValueError(f"Snappy size mismatch {len(out)} != {uncomp_len}")
    return bytes(out)


def unwrap_blueprint_bytes(raw: bytes) -> bytes:
    if len(raw) >= 4 and struct.unpack_from("<I", raw, 0)[0] == BLUEPRINT_MAGIC:
        return raw
    if len(raw) >= 12:
        disk_ver, comp_len = struct.unpack_from("<II", raw, 0)
        if disk_ver == 1 and 8 + comp_len <= len(raw):
            dec = snappy_decompress(raw[8:8 + comp_len])
            if len(dec) >= 4 and struct.unpack_from("<I", dec, 0)[0] == BLUEPRINT_MAGIC:
                return dec
    raise ValueError("Unknown file format (expected a .blueprint with Snappy or 0xFEA1BAAD)")


# =============================================================================
# =============================================================================

_KEY_RE = re.compile(r"(0x[0-9a-f]{16})$", re.I)


def _instance_key(name: str) -> str:
    stem = Path(name).stem
    m = _KEY_RE.search(stem)
    return m.group(1).lower() if m else re.split(r"[!_]", stem)[-1].lower()


def _read_varint(d: bytes, o: int) -> Tuple[int, int]:
    r = s = 0
    n = len(d)
    while o < n:
        b = d[o]
        o += 1
        r |= (b & 0x7F) << s
        if b < 0x80:
            return r, o
        s += 7
    return r, o


def pb_fields(d: bytes) -> List[Tuple[int, int, object]]:
    out = []
    o = 0
    n = len(d)
    while o < n:
        k, o = _read_varint(d, o)
        f, w = k >> 3, k & 7
        if w == 0:
            v, o = _read_varint(d, o)
        elif w == 1:
            if o + 8 > n:
                break
            v = d[o:o + 8]; o += 8
        elif w == 5:
            if o + 4 > n:
                break
            v = d[o:o + 4]; o += 4
        elif w == 2:
            ln, o = _read_varint(d, o)
            if o + ln > n:
                break
            v = d[o:o + ln]; o += ln
        else:
            break
        out.append((f, w, v))
    return out


def _lot_size_from_tray_bytes(data: bytes) -> Optional[Tuple[int, int]]:
    try:
        if len(data) > 8 and struct.unpack_from("<I", data, 0)[0] == 0:
            plen = struct.unpack_from("<I", data, 4)[0]
            if plen <= len(data) - 8:
                for f, w, v in pb_fields(data[8:8 + plen]):
                    if f == 10 and w == 2:
                        for f2, w2, v2 in pb_fields(v):
                            if f2 == 1 and w2 == 2:
                                sz = {ff: vv for ff, ww, vv in pb_fields(v2) if ww == 0}
                                if 2 in sz and 3 in sz and 5 <= sz[2] <= 64 and 5 <= sz[3] <= 64:
                                    return int(sz[2]), int(sz[3])
    except Exception:
        pass
    return None


def extract_lot_size_from_tray(bp_path: Path) -> Optional[Tuple[int, int]]:
    key = _instance_key(bp_path.name)
    try:
        for f in bp_path.parent.iterdir():
            if f.is_file() and f.suffix.lower() == ".trayitem":
                if _instance_key(f.name) == key or f.stem.lower() == bp_path.stem.lower():
                    r = _lot_size_from_tray_bytes(f.read_bytes())
                    if r:
                        return r
    except Exception:
        pass
    return None


def load_blueprint_file(path: str) -> Tuple[bytes, str, Optional[Tuple[int, int]]]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {path}")
    lot_size = extract_lot_size_from_tray(p)
    suf = p.suffix.lower()
    if suf == ".zip":
        with zipfile.ZipFile(p, "r") as zf:
            bps = [n for n in zf.namelist() if n.lower().endswith(".blueprint")]
            if not bps:
                raise ValueError(f"{p.name}: no .blueprint found in ZIP archive")
            bp_name = bps[0]
            if not lot_size:
                key = _instance_key(bp_name)
                for tn in zf.namelist():
                    if tn.lower().endswith(".trayitem") and _instance_key(tn) == key:
                        lot_size = _lot_size_from_tray_bytes(zf.read(tn))
                        if lot_size:
                            break
            return unwrap_blueprint_bytes(zf.read(bp_name)), bp_name, lot_size
    if suf in (".blueprint", ".bin"):
        return unwrap_blueprint_bytes(p.read_bytes()), p.name, lot_size
    raise ValueError("Expected a .blueprint, .bin, or .zip file")


# =============================================================================
# =============================================================================

class BinReader:
    __slots__ = ("data", "pos", "end")

    def __init__(self, data: bytes, pos: int = 0, end: Optional[int] = None):
        self.data = data
        self.pos = pos
        self.end = len(data) if end is None else end

    def rem(self) -> int:
        return self.end - self.pos

    def skip(self, n: int):
        self.pos += n

    def read_bytes(self, n: int) -> bytes:
        p = self.pos
        self.pos = p + n
        return self.data[p:p + n]

    def u8(self) -> int:
        v = self.data[self.pos]; self.pos += 1; return v

    def i8(self) -> int:
        v = self.data[self.pos]; self.pos += 1
        return v - 256 if v > 127 else v

    def u16(self) -> int:
        v = struct.unpack_from("<H", self.data, self.pos)[0]; self.pos += 2; return v

    def i16(self) -> int:
        v = struct.unpack_from("<h", self.data, self.pos)[0]; self.pos += 2; return v

    def u32(self) -> int:
        v = struct.unpack_from("<I", self.data, self.pos)[0]; self.pos += 4; return v

    def i32(self) -> int:
        v = struct.unpack_from("<i", self.data, self.pos)[0]; self.pos += 4; return v

    def u64(self) -> int:
        v = struct.unpack_from("<Q", self.data, self.pos)[0]; self.pos += 8; return v

    def f32(self) -> float:
        v = struct.unpack_from("<f", self.data, self.pos)[0]; self.pos += 4; return v

    def rkey_tgi(self) -> Tuple[int, int, int]:
        t, g, inst = struct.unpack_from("<IIQ", self.data, self.pos)
        self.pos += 16
        return (t, g, inst)

    def rkey_itg(self) -> Tuple[int, int, int]:
        inst, t, g = struct.unpack_from("<QII", self.data, self.pos)
        self.pos += 16
        return (t, g, inst)


def read_material_palette(r: BinReader) -> dict:
    def_key = r.rkey_itg()
    n = r.u32()
    entries = {}
    for _ in range(n):
        key = r.rkey_itg()
        idx = r.u32()
        ref_cnt = r.u32()
        entries[idx] = key
    return {"default": def_key, "entries": entries}


def read_edge_style_map(r: BinReader) -> dict:
    pal = read_material_palette(r)
    n = r.u32()
    edges = {}
    for _ in range(n):
        eid = r.u32()
        pidx = r.u32()
        edges[eid] = pidx
    return {"palette": pal, "edges": edges}


def read_bndl_v3(data: bytes, offset: int) -> Dict[int, bytes]:
    magic_le = struct.unpack_from("<I", data, offset)[0]
    if magic_le == 0x424E444C:
        endian = "<"
    elif magic_le == 0x4C444E42:
        endian = ">"
    else:
        raise ValueError(f"Invalid BNDL signature @ 0x{offset:x}: {data[offset:offset+4]!r}")

    magic, ver, _r2, _r3, num_entries, _t1_off, t3_off, data_off, num_keys, t2_off = struct.unpack_from(
        endian + "10I", data, offset
    )
    if ver != 3 or num_entries != num_keys:
        raise ValueError(f"Unsupported BNDL ver={ver}, entries={num_entries}, keys={num_keys}")

    t3_abs = offset + t3_off
    raw_offs = [
        (data[t3_abs + i * 3] << 16) | (data[t3_abs + i * 3 + 1] << 8) | data[t3_abs + i * 3 + 2]
        for i in range(num_entries + 1)
    ]
    offs = [o & 0x7FFFFF for o in raw_offs]
    packed = [bool(o & 0x800000) for o in raw_offs]

    t2_abs = offset + t2_off
    data_abs = offset + data_off
    chunks: Dict[int, bytes] = {}
    for i in range(num_keys):
        h, _hi, idx = struct.unpack_from(endian + "III", data, t2_abs + i * 12)
        body = data[data_abs + offs[idx]:data_abs + offs[idx + 1]]
        if packed[idx]:
            body = refpack_decompress(body)
        chunks[h] = body
    return chunks


def refpack_decompress(src: bytes) -> bytes:
    if len(src) < 5 or (src[0] & 0x1F) != 0x10 or src[1] != 0xFB:
        raise ValueError("Not RefPack data")
    p = 2
    n = 4 if (src[0] & 0x80) else 3
    size = int.from_bytes(src[p:p + n], "big")
    p += n
    out = bytearray()
    ln = len(src)
    while p < ln and len(out) < size:
        c0 = src[p]
        p += 1
        if c0 < 0x80:
            c1 = src[p]; p += 1
            nplain = c0 & 3
            ncopy = ((c0 & 0x1C) >> 2) + 3
            off = ((c0 & 0x60) << 3) + c1 + 1
        elif c0 < 0xC0:
            c1 = src[p]; c2 = src[p + 1]; p += 2
            nplain = (c1 >> 6) & 3
            ncopy = (c0 & 0x3F) + 4
            off = ((c1 & 0x3F) << 8) + c2 + 1
        elif c0 < 0xE0:
            c1 = src[p]; c2 = src[p + 1]; c3 = src[p + 2]; p += 3
            nplain = c0 & 3
            ncopy = ((c0 & 0x0C) << 6) + c3 + 5
            off = ((c0 & 0x10) << 12) + (c1 << 8) + c2 + 1
        elif c0 < 0xFC:
            nplain = ((c0 & 0x1F) << 2) + 4
            ncopy = 0
            off = 0
        else:
            nplain = c0 & 3
            ncopy = 0
            off = 0
        if nplain:
            out += src[p:p + nplain]
            p += nplain
        if ncopy:
            st = len(out) - off
            for _ in range(ncopy):
                out.append(out[st]); st += 1
    return bytes(out[:size])


# =============================================================================
# =============================================================================

@dataclass
class RawLotObject:
    guid: int
    pos: Tuple[float, float, float]       # Sims 4 (x, y_up, z)
    quat: Tuple[float, float, float, float]
    scale: float
    level: int
    obj_id: int = 0
    model_idx: int = 0
    parent_id: int = 0
    slot_hash: int = 0


def parse_lot_objects_proto(proto_bytes: bytes) -> List[RawLotObject]:
    res: List[RawLotObject] = []
    for f, w, v in pb_fields(proto_bytes):
        if f != 2 or w != 2:
            continue
        guid = 0
        obj_id = 0
        model_idx = 0
        parent_id = 0
        slot_hash = 0
        pos = (0.0, 0.0, 0.0)
        quat = (0.0, 0.0, 0.0, 1.0)
        scale = 1.0
        level = 0
        for ff, ww, vv in pb_fields(v):
            if ff == 1 and ww == 0:
                obj_id = vv
            elif ff == 6 and ww == 0:
                parent_id = vv
            elif ff == 7 and ww == 0:
                slot_hash = vv
            elif ff == 9 and ww == 0:
                model_idx = int(vv)
            elif ff == 15 and ww == 0:
                guid = vv
            elif ff == 5 and ww == 0:
                level = vv - (1 << 64) if vv >= (1 << 63) else vv
                if level > 127:
                    level = struct.unpack("<i", struct.pack("<I", level & 0xFFFFFFFF))[0]
            elif ff == 13 and ww == 5:
                scale = struct.unpack("<f", vv)[0]
            elif ff == 3 and ww == 2:
                for tf, tw, tv in pb_fields(vv):
                    if tw != 2:
                        continue
                    fl = {a: struct.unpack("<f", c)[0] for a, b, c in pb_fields(tv) if b == 5}
                    if tf == 1:
                        pos = (fl.get(1, 0.0), fl.get(2, 0.0), fl.get(3, 0.0))
                    elif tf == 2:
                        quat = (fl.get(1, 0.0), fl.get(2, 0.0), fl.get(3, 0.0), fl.get(4, 1.0))
        if guid:
            res.append(RawLotObject(
                guid=guid, pos=pos, quat=quat, scale=scale, level=level,
                obj_id=obj_id, model_idx=model_idx, parent_id=parent_id, slot_hash=slot_hash,
            ))
    return res


def parse_outer_blueprint(dec: bytes) -> Tuple[int, bytes, Dict[int, bytes]]:
    r = BinReader(dec)
    magic = r.u32()
    if magic != BLUEPRINT_MAGIC:
        raise ValueError(f"Invalid blueprint signature: 0x{magic:08X}")
    bp_ver = r.u32()
    if bp_ver < 1 or bp_ver > 16:
        raise ValueError(f"Unsupported blueprint version: {bp_ver}")
    proto_len = r.u32()
    proto_bytes = r.read_bytes(proto_len)

    if bp_ver >= 11:
        _unk_type = r.u32()
    if bp_ver >= 14:
        _unk_v14 = r.u32()

    if bp_ver >= 13:
        cnt = r.u32()
        r.skip(cnt * 16)
    elif bp_ver >= 9:
        cnt = r.u32()
        r.skip(cnt * 16)

    if bp_ver >= 12:
        n_emb = r.u32()
        for _ in range(n_emb):
            r.skip(16)  # TGI
            sz = r.u32()
            r.skip(sz)

    bndl_off = r.pos
    if dec[bndl_off:bndl_off + 4] not in (b"LDNB", b"BNDL"):
        found = -1
        for tag in (b"LDNB", b"BNDL"):
            i = dec.find(tag, bndl_off, min(len(dec), bndl_off + 4096))
            if i != -1:
                found = i
                break
        if found == -1:
            for tag in (b"LDNB", b"BNDL"):
                i = dec.find(tag, bndl_off)
                if i != -1:
                    found = i
                    break
        if found == -1:
            raise ValueError(f"BNDL v3 container not found inside blueprint (pos=0x{bndl_off:x})")
        bndl_off = found

    chunks = read_bndl_v3(dec, bndl_off)
    return bp_ver, proto_bytes, chunks


# =============================================================================
# =============================================================================

def parse_lot_header(buf: bytes) -> dict:
    r = BinReader(buf)
    lot_ver = r.u32()
    flags = r.u32() if lot_ver >= 13 else 0
    min_level = r.i8()
    max_level = r.i8()
    num_levels = max(0, max_level - min_level + 1)
    wall_heights = [r.f32() for _ in range(num_levels)]
    f_2d0 = r.f32() if (lot_ver >= 6 and r.rem() >= 4) else 0.0
    f_2d4 = r.f32() if (lot_ver >= 16 and r.rem() >= 4) else 0.0
    return {
        "lot_ver": lot_ver,
        "flags": flags,
        "min_level": min_level,
        "max_level": max_level,
        "num_levels": num_levels,
        "wall_heights": wall_heights,
        "f_2d0": f_2d0,
        "f_2d4": f_2d4,
    }


def parse_wall_graph(buf: bytes, lot_ver: int) -> dict:
    r = BinReader(buf)
    wall_ver = r.u32() if lot_ver > 2 else 1
    if wall_ver < 3:
        n_layers = 1
    elif wall_ver == 3:
        n_layers = 2
    elif wall_ver < 8:
        n_layers = 3
    else:
        n_layers = 4

    layers = []
    for _ in range(n_layers):
        sub_ver = r.u32()
        tag_v = r.u32()
        n_verts = r.u32()
        verts = {}
        for _ in range(n_verts):
            vid = r.u32()
            vx = r.u8()
            vy = r.u8()
            vl = r.i8()
            verts[vid] = (vx, vy, vl)
        tag_e = r.u32()
        n_edges = r.u32()
        edges = {}
        for _ in range(n_edges):
            eid = r.u32()
            v0 = r.u32()
            v1 = r.u32()
            edges[eid] = (v0, v1)
        layers.append({"sub_ver": sub_ver, "verts": verts, "edges": edges})
    return {"wall_ver": wall_ver, "layers": layers}


def parse_wall_materials(buf: bytes, wall_ver: int) -> dict:
    r = BinReader(buf)
    n_sides = r.u32()
    wall_sides = {}
    for _ in range(n_sides):
        eid = r.u32()
        sa = r.u16()
        sb = r.u16()
        wall_sides[eid] = (sa, sb)
    side_palette = read_material_palette(r)
    style_map1 = read_edge_style_map(r) if wall_ver >= 2 and r.rem() >= 20 else None
    if wall_ver == 6 and r.rem() >= 4:
        cnt = r.u32()
        r.skip(cnt * 5)
    style_map2 = read_edge_style_map(r) if wall_ver >= 9 and r.rem() >= 20 else None
    return {
        "wall_sides": wall_sides,
        "side_palette": side_palette,
        "style_map1": style_map1,
        "style_map2": style_map2,
    }


def parse_grids(chunks: Dict[int, bytes], min_level: int) -> dict:
    if 0x44E749F6 not in chunks:
        return {}
    r = BinReader(chunks[0x44E749F6])
    grid_ver = r.u32()
    W = r.u8()
    H = r.u8()
    L = r.u8()

    palette = read_material_palette(BinReader(chunks[0xF8B7FD69])) if 0xF8B7FD69 in chunks else {"entries": {}}

    u16_specs = [
        ("layer0", 0x251D6FDC, L),
        ("layer1", 0xAB53B0C5, 1),
        ("layer2", 0x1DE7B2AC, L),
        ("layer3", 0x3E0A3111, 1 if grid_ver < 9 else L),
        ("layer4", 0xA276970B, 1),
        ("layer5", 0x90A9C827, L),
        ("layer6", 0x659EFBF4, L),
    ]
    u16_grids: Dict[str, np.ndarray] = {}
    for name, h_id, l_cnt in u16_specs:
        if h_id in chunks:
            raw = chunks[h_id]
            expected = l_cnt * W * H * 4
            if len(raw) == expected * 2:
                arr = np.frombuffer(raw, dtype="<u2").reshape(l_cnt, W, H, 4)
                u16_grids[name] = arr

    rot_specs = [
        ("layer0", 0x42F8F4BA, L),
        ("layer1", 0xC59B5293, 1),
        ("layer2", 0x65859EB2, L),
        ("layer5", 0xD2AF154F, L),
        ("layer6", 0xE6405EFA, L),
    ]
    rot_grids: Dict[str, np.ndarray] = {}
    for name, h_id, l_cnt in rot_specs:
        if h_id in chunks:
            raw = chunks[h_id]
            if len(raw) == l_cnt * W * H:
                rot_grids[name] = np.frombuffer(raw, dtype=np.uint8).reshape(l_cnt, W, H)

    terrain = {}
    if 0xE17A612D in chunks:
        tr = BinReader(chunks[0xE17A612D])
        n_verts = (W + 1) * (H + 1)
        if grid_ver < 10 and min_level < 0:
            tr.skip((-min_level) * n_verts * 4)
        if tr.rem() >= n_verts * 4:
            hm1 = np.frombuffer(tr.read_bytes(n_verts * 4), dtype="<f4").reshape(W + 1, H + 1).copy()
            terrain["heightmap"] = hm1
        if grid_ver >= 10 and tr.rem() >= n_verts * 4:
            tr.skip(n_verts * 4)
        if grid_ver >= 12 and tr.rem() >= W * H * 4 * 4:
            pq = np.frombuffer(tr.read_bytes(W * H * 4 * 4), dtype="<i4").reshape(W, H, 4).copy()
            terrain["pond_cutout_q"] = pq

    return {
        "grid_ver": grid_ver,
        "W": W, "H": H, "L": L,
        "palette": palette,
        "u16_grids": u16_grids,
        "rot_grids": rot_grids,
        "terrain": terrain,
    }


def _skip_block_legacy_tail(r: BinReader, blk_ver: int):
    if blk_ver < 0x1B:
        r.u8()
    if blk_ver < 0x16:
        r.u8()
    if blk_ver < 0x1B:
        r.rkey_tgi()
    if blk_ver < 0x15:
        for _ in range(5):
            r.rkey_tgi()
    if blk_ver < 0x1B:
        r.rkey_tgi(); r.rkey_tgi()
    if blk_ver < 0x15:
        r.rkey_tgi()
    if blk_ver < 0x1B:
        for _ in range(6):
            r.rkey_tgi()
        r.u8(); r.u8()


def parse_blocks(buf: bytes) -> List[dict]:
    r = BinReader(buf)
    ver = r.u32()
    if ver >= 3:
        raise ValueError(f"Unsupported 0x908c01c8 chunk version: {ver}")
    if ver >= 2:
        _next_id = r.u32()
    count = r.u16()
    blocks = []
    for _ in range(count):
        _outer_id = r.u16()
        blk_ver = r.u16()
        if not (0x12 <= blk_ver <= 0x24):
            raise ValueError(f"Unsupported block version: 0x{blk_ver:x}")
        blk_id = r.u16()
        level = r.i8()
        kind = r.u8() if blk_ver > 0x18 else 0
        flags = r.u16() if blk_ver > 0x23 else 0
        b80 = r.u8()
        b81 = r.u8() if blk_ver > 0x1B else 0
        base_z = r.f32()
        floor_offset = r.f32() if blk_ver > 0x21 else 0.0
        if 0x1F <= blk_ver <= 0x20:
            _legacy_b = r.u8()
        if blk_ver != 0x24:
            _skip_block_legacy_tail(r, blk_ver)
        num_contours = r.u16() if blk_ver > 0x17 else 1
        contours = []
        for _ in range(num_contours):
            n_pts = r.u16()
            pts = [(r.u8(), r.u8()) for _ in range(n_pts)]
            edges = []
            for _ in range(n_pts):
                tag = r.u8()
                if blk_ver < 0x17:
                    _ = r.u8()
                if blk_ver < 0x14:
                    styles = [0] * 9
                elif blk_ver < 0x1B:
                    styles = [r.u32() for _ in range(4)] + [0] * 5
                elif blk_ver < 0x1D:
                    styles = [r.u32() for _ in range(7)] + [0] * 2
                elif 0x1E <= blk_ver <= 0x1F:
                    styles = [r.u32() for _ in range(9)]
                    if kind == 3:
                        styles[7] = styles[8]
                elif blk_ver < 0x23:
                    styles = [r.u32() for _ in range(8)] + [0]
                else:
                    styles = [r.u32() for _ in range(9)]
                if blk_ver > 0x19:
                    extra0 = r.u32()
                    extra1 = r.u32()
                else:
                    extra0 = extra1 = 0
                edges.append((tag, styles, extra0, extra1))
            contours.append({"pts": pts, "edges": edges})
        if blk_ver < 0x13:
            _ = r.u8()
        if blk_ver > 0x13:
            palette = read_material_palette(r)
        else:
            palette = {"default": (0, 0, 0), "entries": {}}
        if 0x0C <= blk_ver < 0x1A:
            extra_val = r.u32()
            for c in contours:
                c["edges"] = [(t, s, extra_val, extra_val) for (t, s, _, _) in c["edges"]]
        if blk_ver < 0x1B:
            _ = r.u16()
            _ = r.u8()
            _ = r.u8()
        blocks.append({
            "ver": blk_ver, "id": blk_id, "level": level, "kind": kind,
            "flags": flags, "b80": b80, "b81": b81,
            "base_z": base_z, "floor_offset": floor_offset,
            "contours": contours, "palette": palette,
        })
    return blocks


def parse_roofs(buf: bytes) -> List[dict]:
    r = BinReader(buf)
    ver = r.u32()
    if ver == 0:
        return []
    if ver < 8:
        _legacy_key = r.rkey_tgi()
    _global_key = r.rkey_tgi()
    _global_f = r.f32()
    _global_u32 = r.u32()
    _global_u8 = r.u8()
    count = r.u32()
    roofs = []
    for _ in range(count):
        roof_id = r.u32()
        if ver < 10:
            p0 = (r.u8(), r.u8(), r.i8())
            p1 = (r.u8(), r.u8(), r.i8())
        else:
            p0 = p1 = None
        style_key = r.rkey_tgi()
        trim1_key = r.rkey_tgi() if ver > 3 else (0, 0, 0)
        trim2_key = r.rkey_tgi() if ver > 4 else (0, 0, 0)
        pattern_key = r.rkey_tgi() if ver > 5 else (0, 0, 0)
        gable_key = r.rkey_tgi() if ver > 10 else (0, 0, 0)
        if ver < 10:
            rot = r.u8() if ver > 1 else 0
            eave_b = 0
            curve_f = 0.0
            if ver > 2:
                eave_b = r.u8()
                curve_f = r.f32()
            pitch = r.f32()
            base_z = r.f32() if ver >= 9 else 1e9
            geom = {
                "gver": 0, "pt_min": p0, "pt_max": p1,
                "eaves": [0, 0, 0, 0], "rot": rot, "pitch": pitch,
                "curves": [curve_f], "base_z": base_z,
                "eave_flags": [eave_b] * 4, "extra_u32": 0,
            }
        else:
            gver = r.u32()
            pt_min = r.u32()
            pt_max = r.u32()
            eaves = [r.u32() for _ in range(4)]
            rot = r.u8()
            pitch = r.f32()
            curve0 = r.f32()
            curves = [r.f32() for _ in range(4)] if gver > 2 else []
            base_z = r.f32()
            eave_flags = [r.u8()] * 4 if gver < 2 else [r.u8() for _ in range(4)]
            extra_u32 = r.u32()
            def _u32_pt(val: int):
                return (val & 0xFF, (val >> 8) & 0xFF, struct.unpack("b", bytes([(val >> 16) & 0xFF]))[0])

            p_min_t = _u32_pt(pt_min)
            p_max_t = _u32_pt(pt_max)
            eave_pts = [_u32_pt(ev) for ev in eaves]
            all_6_pts = [(p_min_t[0], p_min_t[1]), (p_max_t[0], p_max_t[1])] + [(ep[0], ep[1]) for ep in eave_pts]
            geom = {
                "gver": gver,
                "pt_min": p_min_t,
                "pt_max": p_max_t,
                "diag_pts": tuple(all_6_pts),
                "eaves": eaves, "rot": rot, "pitch": pitch,
                "curves": [curve0] + curves, "base_z": base_z,
                "eave_flags": eave_flags, "extra_u32": extra_u32,
            }
        roofs.append({
            "id": roof_id,
            "style_key": style_key,
            "trim1_key": trim1_key,
            "trim2_key": trim2_key,
            "trim_key": trim2_key if trim2_key[2] else trim1_key,
            "pattern_key": pattern_key,
            "gable_key": gable_key,
            "geom": geom,
        })
    return roofs


def parse_stairs(buf: bytes) -> dict:
    r = BinReader(buf)
    ver = r.u32()
    if ver >= 16:
        raise ValueError(f"Unsupported stairs chunk version: {ver}")
    n_lists = 1 if ver < 11 else 2
    _flag_v9 = r.u8() if ver >= 9 else 1
    lists = [[], []]
    for li in range(n_lists):
        cnt = r.u8() if ver < 9 else r.u16()
        for _ in range(cnt):
            if ver < 7:
                _tx, _ty, _tl = r.f32(), r.f32(), r.i32()
            bx, by, blvl = r.f32(), r.f32(), r.i32()
            lvl_delta = r.i8() if ver >= 7 else 1
            height = r.f32() if ver >= 7 else 0.0
            width = r.u8()
            segs = []
            if ver >= 7:
                n_segs = 1 if ver < 10 else r.u16()
                for _ in range(n_segs):
                    segs.append([r.u16() & 0x3FF, r.u8() & 0x3F])
            stair_id = r.u16()
            obj_id = r.u64()
            key_stair = r.rkey_tgi()
            key_rail = r.rkey_tgi()
            key_wall = r.rkey_tgi()
            key_trim = r.rkey_tgi() if ver >= 12 else (0, 0, 0)
            flags16 = 0
            flag_b = 0
            f_extra = (0.0, 0.0, 0.0, 0.0)
            b7c = 0
            u80 = 0
            u82 = 0
            if ver >= 8:
                flags16 = r.u16()
                flag_b = r.u8()
                if ver >= 13:
                    if ver < 15:
                        _legacy_b = r.u8()
                    f_extra = (r.f32(), r.f32(), r.f32(), r.f32())
                    b7c = r.u8() if ver >= 15 else 0
                    for s in segs:
                        s_a = r.u16() & 0x3FF
                        s_b = r.u16() & 0x3FF
                        s_c = (r.u8() & 0x0F) if ver >= 15 else 0
                        s.extend([s_a, s_b, s_c])
                if ver >= 14:
                    u80 = r.u16()
                    u82 = r.u16()
            else:
                r.skip(5)
                if ver >= 5:
                    r.f32()
                if ver >= 6:
                    r.skip(2)
            lists[li].append({
                "is_ladder": (li == 1),
                "top_x": bx, "top_z": by, "top_lvl": blvl,
                "level_delta": lvl_delta, "top_z_m": height,
                "width": width, "segs": segs,
                "stair_id": stair_id, "obj_id": obj_id,
                "key_stair": key_stair, "key_rail": key_rail,
                "key_wall": key_wall, "key_trim": key_trim,
                "flags16": flags16, "flag_b": flag_b, "f_extra": f_extra,
                "b7c": b7c, "u80": u80, "u82": u82,
            })
    return {"ver": ver, "stairs": lists[0], "ladders": lists[1]}


def parse_terrain_paint(buf: bytes) -> Optional[dict]:
    r = BinReader(buf)
    if r.rem() < 12:
        return None
    ver = r.u32()
    recs = []
    n_groups = 2 - (ver < 3)
    for gi in range(n_groups):
        grp = (1 if gi == 0 else 0) if ver < 4 else gi
        cnt = r.u32()
        for _ in range(cnt):
            t, g, inst = r.rkey_tgi()
            px_cnt = r.u32()
            recs.append((grp, t, g, inst, px_cnt))
    if ver < 3:
        r.u32()
    tex_w = r.u32()
    tex_h = r.u32()
    img_bytes = tex_w * tex_h
    layers = []
    for grp, t, g, inst, px_cnt in recs:
        flag = r.u8() if ver >= 3 else 0
        if r.rem() < img_bytes:
            break
        grid = np.frombuffer(r.read_bytes(img_bytes), dtype=np.uint8).reshape(tex_w, tex_h).copy()
        layers.append({"group": grp, "type": t, "group_id": g, "id": inst, "count": px_cnt, "flag": flag, "grid": grid})
    return {"ver": ver, "wn": tex_w, "hn": tex_h, "layers": layers}


def parse_ponds(buf: bytes) -> List[dict]:
    r = BinReader(buf)
    if r.rem() < 6:
        return []
    ver = r.u32()
    cnt = r.u16() if ver >= 2 else 0
    ponds = []
    for _ in range(cnt):
        pid = r.u16()
        water_q = r.i32()
        key = r.rkey_tgi()
        n_cells = r.u16()
        cells = []
        for _ in range(n_cells):
            cell = r.u32()
            mask = r.u8() if ver >= 3 else 0x0F
            cells.append((cell, mask))
        if ver >= 3:
            n_extra = r.u16()
            r.skip(n_extra * 2)
        ponds.append({"id": pid, "water_q": water_q, "water_z": water_q * 0.25, "style_key": key, "cells": cells})
    return ponds
