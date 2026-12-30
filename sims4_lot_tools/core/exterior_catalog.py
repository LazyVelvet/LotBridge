# -*- coding: utf-8 -*-

import struct
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from .pkg_reader import PackageStore, T_CUTOUT, T_FTPT, T_MLOD, T_MODL
from .rcol_mesh import decode_modl_meshes, parse_ftpt_chunk

RKey = Tuple[int, int, int]  # (type, group, inst)

GATE_STRAIGHT_K = 1.0
GATE_DIAG_K = 0.70710677
GATE_WIDTH_PAD = 0.5


@dataclass
class FenceCatalog:
    inst: int
    ver: int
    is_spandrel: bool
    straight: List[RKey]
    diag: List[RKey]
    post: RKey
    arcs: List[List[Tuple[int, int, RKey]]] = field(default_factory=list)
    spacing_a: float = 0.0
    spacing_b: float = 0.0
    extra_flags: int = 0
    post_interval: int = 0
    mat_variant: int = 0

    def lookup_edge_modl(self, is_diag: bool, variant: int) -> Tuple[RKey, int]:
        if variant == 3:
            return (0, 0, 0), 3
        table = self.diag if is_diag else self.straight
        v = max(0, min(2, int(variant)))
        rk = table[v]
        if rk[2] != 0:
            return rk, v
        return table[0], 0

    def lookup_arc_modl(self, dx: int, dz: int, variant: int) -> RKey:
        v = max(0, min(3, int(variant)))
        if len(self.arcs) == 4:
            for ax, az, rk in self.arcs[v]:
                if ax == dx and az == dz and rk[2] != 0:
                    return rk
            if v != 3:
                for ax, az, rk in self.arcs[3]:
                    if ax == dx and az == dz and rk[2] != 0:
                        return rk
        return (0, 0, 0)


GATE_TUNING_ID = 0x6257


def fnv1_32(s: str) -> int:
    h = 0x811C9DC5
    for b in s.lower().encode("ascii", "replace"):
        h = ((h * 0x01000193) & 0xFFFFFFFF) ^ b
    return h


@dataclass
class ObjectDef:
    guid: int
    name: str
    tuning: str
    tuning_id: int
    models: List[RKey]
    footprints: List[RKey]
    is_gate: bool = False
    material_variant: str = ""
    variant_hash: int = 0

    def get_model_key(self, is_diag: bool, model_idx: int) -> RKey:
        if not self.models:
            return (0, 0, 0)
        idx = int(model_idx) if (is_diag and len(self.models) > 1) else 0
        if idx < 0 or idx >= len(self.models):
            idx = 0
        return self.models[idx]

    def get_column_model_key(self, model_idx: int) -> RKey:
        if not self.models:
            return (0, 0, 0)
        idx = int(model_idx)
        if idx < 0 or idx >= len(self.models):
            idx = 0
        return self.models[idx]

    def get_footprint_key(self, model_idx: int) -> RKey:
        if not self.footprints:
            return (0, 0, 0)
        if len(self.footprints) == 1:
            return self.footprints[0]
        idx = int(model_idx)
        if idx < 0 or idx >= len(self.footprints):
            idx = 0
        return self.footprints[idx]


def parse_cfen_cspn(inst: int, buf: bytes, is_spandrel: bool) -> Optional[FenceCatalog]:
    if not buf or len(buf) < 104:
        return None
    ver = struct.unpack_from("<I", buf, 0)[0]
    if is_spandrel:
        if not (3 <= ver <= 8):
            return None
        has_9 = ver >= 8
        has_post = ver >= 5
        default_spacing_a, default_spacing_b = 0.0, 0.15
    else:
        if not (4 <= ver <= 12):
            return None
        has_9 = ver >= 12
        has_post = True
        default_spacing_a, default_spacing_b = 1.0, 0.04

    n = len(buf)
    min_tail = 96 + (16 if has_post else 0)
    for p in range(0, n - min_tail + 1):
        ok = True
        nz = 0
        for k in range(6):
            _mi, mt, _mg = struct.unpack_from("<QII", buf, p + 16 * k)
            if mt not in (T_MODL, 0):
                ok = False
                break
            if mt == T_MODL:
                nz += 1
        if not ok or nz < 1:
            continue
        if has_post:
            _pi, pt, _pg = struct.unpack_from("<QII", buf, p + 96)
            if pt not in (T_MODL, 0):
                continue

        end_arcs = p - (9 if has_9 else 0)
        if end_arcs < 4:
            continue

        parsed_arcs: Optional[List[List[Tuple[int, int, RKey]]]] = None
        for a_start in range(max(4, end_arcs - 420), end_arcs - 3):
            q = a_start
            good = True
            lists: List[List[Tuple[int, int, RKey]]] = []
            for _ in range(4):
                if q >= end_arcs:
                    good = False
                    break
                cnt = buf[q]
                q += 1
                if cnt > 32 or q + cnt * 18 > end_arcs:
                    good = False
                    break
                lst: List[Tuple[int, int, RKey]] = []
                for _j in range(cnt):
                    ax, az, m_inst, m_t, m_g = struct.unpack_from("<bbQII", buf, q)
                    if m_t not in (T_MODL, 0):
                        good = False
                        break
                    lst.append((int(ax), int(az), (T_MODL, int(m_g), int(m_inst))))
                    q += 18
                if not good:
                    break
                lists.append(lst)
            if good and q == end_arcs:
                parsed_arcs = lists
                break

        if parsed_arcs is None:
            continue

        straight: List[RKey] = []
        diag: List[RKey] = []
        for i in range(3):
            si, st, sg = struct.unpack_from("<QII", buf, p + 32 * i)
            di, dt, dg = struct.unpack_from("<QII", buf, p + 16 + 32 * i)
            straight.append((int(st), int(sg), int(si)) if st == T_MODL and si else (0, 0, 0))
            diag.append((int(dt), int(dg), int(di)) if dt == T_MODL and di else (0, 0, 0))

        post: RKey = (0, 0, 0)
        if has_post:
            pi, pt, pg = struct.unpack_from("<QII", buf, p + 96)
            if pt == T_MODL and pi:
                post = (int(pt), int(pg), int(pi))

        if has_9:
            spacing_a, spacing_b, extra_flags = struct.unpack_from("<ffB", buf, p - 9)
        else:
            spacing_a, spacing_b, extra_flags = default_spacing_a, default_spacing_b, 0

        post_end = p + 96 + (16 if has_post else 0)
        post_interval = 0
        mat_variant = 0
        if is_spandrel:
            if ver >= 4 and post_end + 4 <= n:
                mat_variant = struct.unpack_from("<I", buf, post_end)[0]
        else:
            if post_end + 4 <= n:
                post_interval = struct.unpack_from("<I", buf, post_end)[0] & 0xFF
            if ver >= 5 and post_end + 9 <= n:
                mat_variant = struct.unpack_from("<I", buf, post_end + 5)[0]

        return FenceCatalog(
            inst=inst,
            ver=ver,
            is_spandrel=is_spandrel,
            straight=straight,
            diag=diag,
            post=post,
            arcs=parsed_arcs,
            spacing_a=float(spacing_a),
            spacing_b=float(spacing_b),
            extra_flags=int(extra_flags),
            post_interval=int(post_interval),
            mat_variant=int(mat_variant),
        )
    return None


def parse_ccol_keys(buf: bytes) -> Tuple[List[RKey], List[RKey]]:
    if not buf or len(buf) < 20:
        return [], []

    def _scan_key_block(target_type: int) -> List[RKey]:
        needle = struct.pack("<I", target_type)
        n = len(buf)
        p = 0
        while True:
            idx = buf.find(needle, p)
            if idx < 0 or idx < 8 or idx + 8 > n:
                return []
            start = idx - 8
            keys: List[RKey] = []
            q = start
            while q + 16 <= n:
                m_inst, m_type, m_grp = struct.unpack_from("<QII", buf, q)
                if m_type != target_type:
                    break
                keys.append((int(m_type), int(m_grp), int(m_inst)))
                q += 16
            if keys:
                return keys
            p = idx + 1

    return _scan_key_block(T_MODL), _scan_key_block(T_FTPT)


def parse_objd(guid: int, buf: bytes) -> Optional[ObjectDef]:
    if not buf or len(buf) < 34:
        return None
    p = 6
    n_len = struct.unpack_from("<I", buf, p)[0]
    p += 4
    if p + n_len + 4 > len(buf) or n_len >= 512:
        return None
    name = buf[p:p + n_len].decode("ascii", "replace")
    p += n_len

    first_u32 = struct.unpack_from("<I", buf, p)[0]
    no_tuning = (
        1 <= first_u32 <= 8
        and p + 24 <= len(buf)
        and buf[p + 4:p + 20] == b"\x00" * 16
        and struct.unpack_from("<I", buf, p + 20)[0] % 4 == 0
    )
    if no_tuning:
        tuning = ""
        tuning_id = 0
        n_arrays = first_u32
        p += 20  # u32 n_arrays + 16 reserved bytes
    else:
        t_len = first_u32
        p += 4
        if p + t_len + 28 > len(buf) or t_len >= 512:
            return None
        tuning = buf[p:p + t_len].decode("ascii", "replace")
        p += t_len

        tuning_id = struct.unpack_from("<Q", buf, p)[0]
        n_arrays = struct.unpack_from("<I", buf, p + 8)[0]
        p += 28  # u64 tuning_id + u32 n_arrays + 16 reserved bytes

    arrays: List[List[RKey]] = []
    for _ in range(min(n_arrays, 8)):
        if p + 4 > len(buf):
            break
        n_u32 = struct.unpack_from("<I", buf, p)[0]
        p += 4
        if n_u32 % 4 != 0 or p + n_u32 * 4 > len(buf):
            break
        n_keys = n_u32 // 4
        arr: List[RKey] = []
        for _k in range(n_keys):
            hi, lo, t, grp = struct.unpack_from("<IIII", buf, p)
            p += 16
            inst = (hi << 32) | lo
            arr.append((int(t), int(grp), int(inst)))
        arrays.append(arr)

    models = arrays[2] if len(arrays) > 2 else []
    footprints = arrays[3] if len(arrays) > 3 else []
    material_variant = ""
    variant_hash = 0
    if p + 4 <= len(buf):
        cnt = struct.unpack_from("<I", buf, p)[0]
        p_var = p + 4 + cnt * 4
        if p_var + 4 <= len(buf):
            v_len = struct.unpack_from("<I", buf, p_var)[0]
            p_var += 4
            if 0 < v_len < 256 and p_var + v_len <= len(buf):
                material_variant = buf[p_var:p_var + v_len].decode("ascii", "replace")
                variant_hash = fnv1_32(material_variant)
    is_gate = (tuning_id == GATE_TUNING_ID)
    return ObjectDef(
        guid=int(guid),
        name=name,
        tuning=tuning,
        tuning_id=int(tuning_id),
        models=models,
        footprints=footprints,
        is_gate=is_gate,
        material_variant=material_variant,
        variant_hash=variant_hash,
    )


def _read_ftpt_areas_recursive(store: PackageStore, ftpt_inst: int, grp: Optional[int] = None,
                               depth: int = 0) -> list:
    if depth > 4 or not ftpt_inst:
        return []
    raw = store.read(T_FTPT, ftpt_inst, group_id=grp) if grp else store.read(T_FTPT, ftpt_inst)
    if not raw and grp:
        raw = store.read(T_FTPT, ftpt_inst)
    if not raw:
        return []
    tmpl_key, areas = parse_ftpt_chunk(raw)
    out = list(areas)
    tmpl_inst, tmpl_type, tmpl_grp = tmpl_key
    if not out and tmpl_inst and tmpl_type == T_FTPT:
        out.extend(_read_ftpt_areas_recursive(store, tmpl_inst, tmpl_grp, depth + 1))
    return out


def compute_ftpt_width(store: PackageStore, ftpt_key: RKey, is_diag: bool, include_placement_flag: int = 1) -> float:
    _t, grp, inst = ftpt_key
    if not inst:
        return 0.0
    areas = _read_ftpt_areas_recursive(store, inst, grp)
    xs: List[float] = []
    for _nh, _prio, aflags, pts in areas:
        if (aflags & 4) == 0:
            continue
        if (aflags & 1) == 0 and not ((aflags & 0x40) != 0 and include_placement_flag != 0):
            continue
        for x, _z in pts:
            xs.append(x)
    if not xs:
        return 0.0
    span_x = max(xs) - min(xs)
    k = GATE_DIAG_K if is_diag else GATE_STRAIGHT_K
    return float(span_x * k + GATE_WIDTH_PAD)


def _chain_cutout_segments(
    segs: List[Tuple[float, float, float, float, float, float]],
    eps: float = 1e-4,
) -> List[List[Tuple[float, float]]]:
    remaining = [((float(s[0]), float(s[1])), (float(s[3]), float(s[4]))) for s in segs]
    loops: List[List[Tuple[float, float]]] = []
    while remaining:
        a, b = remaining.pop(0)
        loop = [a, b]
        while remaining:
            cur = loop[-1]
            found_i = -1
            rev = False
            for i, (sa, sb) in enumerate(remaining):
                if abs(sa[0] - cur[0]) < eps and abs(sa[1] - cur[1]) < eps:
                    found_i = i
                    rev = False
                    break
                if abs(sb[0] - cur[0]) < eps and abs(sb[1] - cur[1]) < eps:
                    found_i = i
                    rev = True
                    break
            if found_i < 0:
                break
            sa, sb = remaining.pop(found_i)
            nxt = sa if rev else sb
            if abs(nxt[0] - loop[0][0]) < eps and abs(nxt[1] - loop[0][1]) < eps:
                break
            loop.append(nxt)
        if len(loop) >= 3:
            loops.append(loop)
    return loops


def parse_cutout_poly(buf: bytes) -> Optional[List[List[Tuple[float, float]]]]:
    if not buf or len(buf) < 12:
        return None
    magic, ver, cnt = struct.unpack_from("<Iii", buf, 0)
    if magic != T_CUTOUT or ver <= 0 or cnt <= 3:
        return None
    if len(buf) < 12 + cnt * 24:
        return None
    segs = [struct.unpack_from("<6f", buf, 12 + i * 24) for i in range(cnt)]
    # When cnt == 4, segments [0..3] are themselves the rectangular cutout loop.
    loops = _chain_cutout_segments(segs[4:] if cnt > 4 else segs)
    return loops if loops else None


def select_best_meshes(
    store: PackageStore,
    modl_key: RKey,
    skip_dropshadow: bool = True,
    variant_hash: int = 0,
    include_colors: bool = False,
):
    _t, _grp, inst = modl_key
    if not inst:
        return []
    mlod_raw = store.read(T_MLOD, inst, group_id=0)
    if mlod_raw:
        try:
            meshes = decode_modl_meshes(
                mlod_raw,
                skip_dropshadow=skip_dropshadow,
                variant_hash=variant_hash,
                include_colors=include_colors,
            )
            if meshes:
                return meshes
        except Exception as e:
            print(f"[sims4] MLOD decode failed inst=0x{int(inst) & 0xFFFFFFFFFFFFFFFF:016x}: {e}")
    modl_raw = store.read(T_MODL, inst, group_id=0) or store.read(T_MODL, inst)
    if modl_raw:
        try:
            return decode_modl_meshes(
                modl_raw,
                skip_dropshadow=skip_dropshadow,
                variant_hash=variant_hash,
                include_colors=include_colors,
            )
        except Exception as e:
            print(f"[sims4] MODL decode failed inst=0x{int(inst) & 0xFFFFFFFFFFFFFFFF:016x}: {e}")
    return []
