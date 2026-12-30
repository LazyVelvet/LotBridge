# -*- coding: utf-8 -*-

import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .exterior_catalog import (
    FenceCatalog,
    ObjectDef,
    compute_ftpt_width,
    parse_ccol_keys,
    parse_cfen_cspn,
    parse_cutout_poly,
    parse_objd,
    select_best_meshes,
)
from .pkg_reader import (
    PackageStore, T_CCOL, T_CEXT, T_CFEN, T_CFLR, T_CFRI, T_CFTR, T_CHWT, T_CPLT, T_CPTR,
    T_CSPN, T_CTPT, T_CUTOUT, T_CWAL, T_FOUND, T_LADDER, T_MATD, T_MODL, T_MTBL, T_OBJD, T_RAIL,
    T_ROOF_MAT, T_ROOF_STYLE, T_ROOF_TRIM, T_STAIR, T_TRIM_PROF, T_WALLTYPE,
)
from .rcol_mesh import (
    MaterialInfo,
    WaterMaterialInfo,
    decode_modl_meshes,
    parse_ftpt_chunk,
    parse_matd_resource,
    parse_modl_material,
    parse_water_matd_resource,
)

CFLR_CUTOUT_SHADER = 0x292D042A
CFLR_CUTOUT_INST = 0xE7FC

RKey = Tuple[int, int, int]  # (type, group, inst)


@dataclass
class StairCatalog:
    inst: int
    ver: int
    step_modl: RKey
    bot_modl: RKey
    land_modl: RKey
    wall_key: RKey
    mat_variant: int
    is_tiled: bool
    extra_flag_a: int
    extra_flag_b: int
    side_pairs: List[Tuple[RKey, RKey]] = field(default_factory=list)


@dataclass
class RailingCatalog:
    inst: int
    ver: int
    modls: List[RKey]
    mat_variant: int
    height_idx: int


@dataclass
class LadderCatalog:
    inst: int
    ver: int
    modls: List[RKey]


@dataclass
class RoofStyleCatalog:
    inst: int
    type_id: int
    is_diag: bool
    sides: int


@dataclass
class RoofTrimCatalog:
    inst: int
    flags: int
    prof_key: RKey
    mat_variant: int
    pts: List[Tuple[float, float, float]]
    modes: List[float] = field(default_factory=list)
    modl_key: RKey = (0, 0, 0)


@dataclass
class WallCatalog:
    inst: int
    ver: int
    matd_by_tag: Dict[int, RKey] = field(default_factory=dict)
    flags_u32: int = 0
    wall_flags: int = 0
    corner_diffuse: Dict[int, RKey] = field(default_factory=dict)  # ((mem_hi) << 4) | tag -> _IMG RKey
    corner_mask: int = 0
    corner_min_run: int = 0
    corner_type: int = 0

    @property
    def has_plat_push_flag(self) -> bool:
        return bool(self.wall_flags & 2)

    @property
    def has_corners(self) -> bool:
        return bool(self.corner_diffuse and self.corner_mask and self.corner_type)


@dataclass
class FloorCatalog:
    inst: int
    ver: int
    matd_key: RKey = (0, 0, 0)


@dataclass
class BoxTrimCatalog:
    inst: int
    prof_key: RKey
    pts: List[Tuple[float, float, float]]  # [(x_out, y_up, v_uv), ...]
    y_min: float = 0.0
    y_max: float = 0.0
    height: float = 0.0
    kind_u8: int = 0
    vent_modl: RKey = (0, 0, 0)
    vent_step: float = 0.0
    vent_margin: float = 0.0
    stilt_modl: RKey = (0, 0, 0)
    modes: List[float] = field(default_factory=list)
    modl_key: RKey = (0, 0, 0)
    mat_variant: int = 0

    @property
    def is_stilt(self) -> bool:
        return self.kind_u8 in (2, 3)


def _find_first_modl_block(buf: bytes, min_count: int, total_slots: int) -> Optional[int]:
    needle = struct.pack("<I", T_MODL)
    p = 0
    n = len(buf)
    while True:
        idx = buf.find(needle, p)
        if idx < 0:
            return None
        if idx >= 8 and idx - 8 + 16 * total_slots <= n:
            ts = [struct.unpack_from("<I", buf, idx + 16 * k)[0] for k in range(total_slots)]
            if sum(1 for t in ts if t == T_MODL) >= min_count and all(t in (T_MODL, 0) for t in ts):
                return idx - 8
        p = idx + 1


def parse_stair_catalog(inst: int, buf: bytes) -> Optional[StairCatalog]:
    if len(buf) < 80:
        return None
    ver = struct.unpack_from("<I", buf, 0)[0]
    start = _find_first_modl_block(buf, min_count=1, total_slots=3)
    if start is None:
        return None
    pos = start
    n = len(buf)

    def rk() -> RKey:
        nonlocal pos
        if pos + 16 > n:
            return (0, 0, 0)
        i_val, t_val, g_val = struct.unpack_from("<QII", buf, pos)
        pos += 16
        return (t_val, g_val, i_val)

    k_step = rk()
    k_bot = rk()
    k_land = rk()
    _ = rk()
    k_wall = rk()
    if ver >= 6:
        _ = rk()
    if pos + 3 > n:
        return None
    pos += 3
    mat = 0
    if ver >= 7 and pos + 4 <= n:
        mat = struct.unpack_from("<I", buf, pos)[0]
        pos += 4
    if ver >= 8 and pos + 8 <= n:
        pos += 8
    if ver >= 9 and pos < n:
        scnt = buf[pos]
        pos += 1 + scnt * 4
    is_tiled = False
    if ver >= 10 and pos < n:
        is_tiled = bool(buf[pos])
        pos += 1
    extra_flag_a = 0
    if ver >= 11:
        _ = rk()
        if pos < n:
            extra_flag_a = buf[pos]
            pos += 1
    extra_flag_b = 0
    if ver >= 12 and pos < n:
        extra_flag_b = buf[pos]
        pos += 1
    side_pairs: List[Tuple[RKey, RKey]] = []
    if ver >= 13 and pos < n:
        cnt = buf[pos]
        pos += 1
        for _ in range(cnt // 2):
            lk = rk()
            rk_r = rk()
            side_pairs.append((lk, rk_r))
    return StairCatalog(
        inst=inst, ver=ver,
        step_modl=k_step, bot_modl=k_bot, land_modl=k_land,
        wall_key=k_wall, mat_variant=mat, is_tiled=is_tiled,
        extra_flag_a=extra_flag_a, extra_flag_b=extra_flag_b, side_pairs=side_pairs,
    )


def parse_railing_catalog(inst: int, buf: bytes) -> Optional[RailingCatalog]:
    if len(buf) < 112:
        return None
    ver = struct.unpack_from("<I", buf, 0)[0]
    n_keys = 8 if ver >= 6 else 6
    start = _find_first_modl_block(buf, min_count=3, total_slots=6)
    if start is None:
        return None
    pos = start
    n = len(buf)
    keys: List[RKey] = []
    for _ in range(n_keys):
        if pos + 16 > n:
            keys.append((0, 0, 0))
            continue
        i_val, t_val, g_val = struct.unpack_from("<QII", buf, pos)
        pos += 16
        keys.append((t_val, g_val, i_val))
    while len(keys) < 8:
        keys.append((0, 0, 0))
    mat = struct.unpack_from("<I", buf, pos)[0] if pos + 4 <= n else 0
    pos += 4
    if ver >= 4:
        pos += 8
    h_idx = struct.unpack_from("<I", buf, pos)[0] if (ver >= 7 and pos + 4 <= n) else 1
    return RailingCatalog(inst=inst, ver=ver, modls=keys, mat_variant=mat, height_idx=h_idx)


def parse_ladder_catalog(inst: int, buf: bytes) -> Optional[LadderCatalog]:
    if len(buf) < 80:
        return None
    ver = struct.unpack_from("<I", buf, 0)[0]
    start = _find_first_modl_block(buf, min_count=2, total_slots=4)
    if start is None:
        return None
    keys: List[RKey] = []
    pos = start
    for _ in range(4):
        i_val, t_val, g_val = struct.unpack_from("<QII", buf, pos)
        pos += 16
        keys.append((t_val, g_val, i_val))
    return LadderCatalog(inst=inst, ver=ver, modls=keys)


def parse_foundation_is_stilt(buf: bytes) -> Optional[bool]:
    if not buf or len(buf) < 64:
        return None
    idx = buf.find(struct.pack("<I", T_TRIM_PROF))
    if idx >= 8:
        trim_off = idx - 8
        if trim_off >= 0x26:
            return buf[trim_off - 0x26] in (2, 3)
    return None


def parse_foundation_header(inst: int, buf: bytes) -> Optional[Tuple[int, RKey, RKey, float, float, RKey]]:
    if not buf or len(buf) < 64:
        return None
    idx = buf.find(struct.pack("<I", T_TRIM_PROF))
    if idx < 8 or idx + 8 > len(buf):
        return None
    trim_off = idx - 8
    kind_u8 = int(buf[trim_off - 0x26]) if trim_off >= 0x26 else 0
    prof_inst, prof_type, prof_grp = struct.unpack_from("<QII", buf, trim_off)
    prof_key: RKey = (prof_type, prof_grp, prof_inst)

    vent_modl: RKey = (0, 0, 0)
    if trim_off >= 0x24:
        vi, vt, vg = struct.unpack_from("<QII", buf, trim_off - 0x24)
        if vt == T_MODL and vi != 0:
            vent_modl = (vt, vg, vi)

    vent_step = 0.0
    vent_margin = 0.0
    if trim_off >= 8:
        vs, vm = struct.unpack_from("<ff", buf, trim_off - 8)
        if 0.0 <= vs <= 20.0:
            vent_step = float(vs)
        if 0.0 <= vm <= 20.0:
            vent_margin = float(vm)

    stilt_modl: RKey = (0, 0, 0)
    if kind_u8 in (2, 3):
        modls: List[RKey] = []
        needle_modl = struct.pack("<I", T_MODL)
        p = trim_off + 16
        n = len(buf)
        while p < n:
            mi = buf.find(needle_modl, p)
            if mi < 0 or mi < 8 or mi + 8 > n:
                break
            m_inst, m_type, m_grp = struct.unpack_from("<QII", buf, mi - 8)
            modls.append((m_type, m_grp, m_inst))
            p = mi + 8
        if len(modls) >= 2:
            stilt_modl = modls[1]
        elif len(modls) == 1:
            stilt_modl = modls[0]
    return (kind_u8, prof_key, vent_modl, vent_step, vent_margin, stilt_modl)


def _find_first_modl_after(buf: bytes, start_off: int) -> RKey:
    if not buf or start_off < 0:
        return (0, 0, 0)
    needle = struct.pack("<I", T_MODL)
    n = len(buf)
    p = max(0, start_off)
    while p < n:
        mi = buf.find(needle, p)
        if mi < 0:
            break
        if mi >= 8 and mi + 8 <= n:
            m_inst, m_type, m_grp = struct.unpack_from("<QII", buf, mi - 8)
            if m_type == T_MODL and m_inst != 0:
                return (int(m_type), int(m_grp), int(m_inst))
        p = mi + 1
    return (0, 0, 0)


def parse_box_trim_header(inst: int, buf: bytes) -> Optional[RKey]:
    if not buf or len(buf) < 24:
        return None
    idx = buf.find(struct.pack("<I", T_TRIM_PROF))
    if idx < 8 or idx + 8 > len(buf):
        return None
    prof_inst, prof_type, prof_grp = struct.unpack_from("<QII", buf, idx - 8)
    return (prof_type, prof_grp, prof_inst)


def parse_box_trim_material_refs(type_id: int, buf: bytes) -> Tuple[RKey, int]:
    if not buf or len(buf) < 24:
        return (0, 0, 0), 0
    idx = buf.find(struct.pack("<I", T_TRIM_PROF))
    if idx < 8 or idx + 8 > len(buf):
        return (0, 0, 0), 0
    trim_off = idx - 8
    n = len(buf)
    mat_var = 0
    modl_start = trim_off + 16
    if type_id in (T_CPLT, T_CEXT, T_CHWT):
        if trim_off + 20 <= n:
            mat_var = int(struct.unpack_from("<I", buf, trim_off + 16)[0])
        modl_start = trim_off + 20
    elif type_id == T_CFRI:
        if trim_off + 36 <= n:
            mat_var = int(struct.unpack_from("<I", buf, trim_off + 32)[0])
    elif type_id == T_FOUND:
        ver = int(struct.unpack_from("<I", buf, 0)[0])
        if ver >= 5 and trim_off >= 0x14:
            mat_var = int(struct.unpack_from("<I", buf, trim_off - 0x14)[0])
        elif ver >= 3 and trim_off >= 0x0c:
            mat_var = int(struct.unpack_from("<I", buf, trim_off - 0x0c)[0])
    modl_key = _find_first_modl_after(buf, modl_start)
    return modl_key, mat_var


def parse_walltype_height(buf: bytes) -> Optional[float]:
    if len(buf) < 52:
        return None
    cwal_pos = buf.rfind(struct.pack("<I", 0xD5F0F921))
    if cwal_pos >= 12:
        h = struct.unpack_from("<f", buf, cwal_pos - 12)[0]
        if 0.05 <= h <= 10.0:
            return float(round(h, 4))
    marker = b"\xff\xff" + b"\x00" * 8
    idx = buf.find(marker, 24)
    if idx >= 0 and idx + len(marker) + 8 <= len(buf):
        h = struct.unpack_from("<f", buf, idx + len(marker) + 4)[0]
        if 0.05 <= h <= 10.0:
            return float(round(h, 4))
    return None


def parse_roof_style(inst: int, buf: bytes) -> Optional[RoofStyleCatalog]:
    if not buf or len(buf) < 0x98:
        return None
    return RoofStyleCatalog(
        inst=inst,
        type_id=int(buf[0x4F]),
        is_diag=bool(buf[0x93]),
        sides=int(buf[0x97]),
    )


def parse_trim_profile_full(buf: bytes) -> Tuple[List[Tuple[float, float, float]], List[float]]:
    if not buf or len(buf) < 12 or buf[:4] != b"TRIM":
        return [], []
    ver, count = struct.unpack_from("<II", buf, 4)
    stride = 16 if ver >= 4 else 12
    pos = 12
    pts: List[Tuple[float, float, float]] = []
    modes: List[float] = []
    for _ in range(count):
        if pos + stride > len(buf):
            break
        x, y, v = struct.unpack_from("<fff", buf, pos)
        m = struct.unpack_from("<f", buf, pos + 12)[0] if stride >= 16 else 0.0
        pts.append((float(x), float(y), float(v)))
        modes.append(float(m))
        pos += stride
    return pts, modes


def parse_trim_profile_pts(buf: bytes) -> List[Tuple[float, float, float]]:
    pts, _modes = parse_trim_profile_full(buf)
    return pts


def parse_roof_mat_catalog(inst: int, buf: bytes) -> Optional[RKey]:
    if not buf or len(buf) < 20:
        return None
    needle = struct.pack("<I", T_MATD)
    idx = buf.find(needle)
    if idx < 8 or idx + 8 > len(buf):
        return None
    m_inst, m_type, m_grp = struct.unpack_from("<QII", buf, idx - 8)
    if m_type != T_MATD or m_inst == 0:
        return None
    return (int(m_type), int(m_grp), int(m_inst))


def parse_roof_trim_header(inst: int, buf: bytes) -> Optional[Tuple[int, RKey, int]]:
    if not buf or len(buf) < 32:
        return None
    needle = struct.pack("<I", T_TRIM_PROF)
    idx = buf.find(needle)
    if idx < 9 or idx + 12 > len(buf):
        return None
    flags = int(buf[idx - 9])
    prof_inst, prof_type, prof_grp = struct.unpack_from("<QII", buf, idx - 8)
    mat_var = struct.unpack_from("<I", buf, idx + 8)[0]
    return (flags, (prof_type, prof_grp, prof_inst), int(mat_var))


def parse_cwal_catalog(inst: int, buf: bytes) -> Optional[WallCatalog]:
    if not buf or len(buf) < 16:
        return None
    ver = struct.unpack_from("<I", buf, 0)[0]
    needle = struct.pack("<I", T_MATD)
    matd_by_tag: Dict[int, RKey] = {}
    last_matd_end = 0
    pos = 0
    n = len(buf)
    while True:
        idx = buf.find(needle, pos)
        if idx < 0:
            break
        if idx >= 9 and idx + 8 <= n:
            tag = int(buf[idx - 9])
            m_inst, m_type, m_grp = struct.unpack_from("<QII", buf, idx - 8)
            if tag in (3, 4, 5) and m_type == T_MATD and m_inst != 0:
                matd_by_tag[tag] = (int(m_type), int(m_grp), int(m_inst))
                last_matd_end = idx + 8
        pos = idx + 1
    if not matd_by_tag:
        return None
    flags_u32 = 0
    wall_flags = 0
    corner_diffuse: Dict[int, RKey] = {}
    corner_mask = 0
    corner_min_run = 0
    corner_type = 0
    if 4 <= ver <= 8 and last_matd_end + 8 <= n:
        vec_cnt = struct.unpack_from("<I", buf, last_matd_end)[0]
        off = last_matd_end + 4
        ok_vec = vec_cnt <= 32
        if ok_vec:
            for _ in range(vec_cnt):
                if off + 17 > n:
                    ok_vec = False
                    break
                b_raw = int(buf[off])
                b_code = b_raw & 0x7F
                d_inst, d_type, d_grp = struct.unpack_from("<QII", buf, off + 1)
                off += 17
                if b_raw & 0x80:
                    if off + 32 > n:
                        ok_vec = False
                        break
                    off += 32
                if d_inst != 0 and d_type != 0:
                    corner_diffuse[b_code] = (int(d_type), int(d_grp), int(d_inst))
                corner_mask |= (b_code >> 4)
        if ok_vec and off + 4 <= n:
            flags_u32 = int(struct.unpack_from("<I", buf, off)[0])
            corner_min_run = flags_u32 & 0xFF
            corner_type = (flags_u32 >> 8) & 0x7F
            if (flags_u32 >> 31) & 1:
                wall_flags |= 1
            if ver >= 8 and ((flags_u32 >> 30) & 1):
                wall_flags |= 2
    return WallCatalog(
        inst=inst,
        ver=ver,
        matd_by_tag=matd_by_tag,
        flags_u32=flags_u32,
        wall_flags=wall_flags,
        corner_diffuse=corner_diffuse,
        corner_mask=corner_mask,
        corner_min_run=corner_min_run,
        corner_type=corner_type,
    )


def parse_cflr_catalog(inst: int, buf: bytes) -> Optional[FloorCatalog]:
    if not buf or len(buf) < 20:
        return None
    ver = struct.unpack_from("<I", buf, 0)[0]
    needle = struct.pack("<I", T_MATD)
    idx = buf.find(needle)
    if idx < 8 or idx + 8 > len(buf):
        return None
    m_inst, m_type, m_grp = struct.unpack_from("<QII", buf, idx - 8)
    if m_type != T_MATD or m_inst == 0:
        return None
    return FloorCatalog(inst=inst, ver=ver, matd_key=(int(m_type), int(m_grp), int(m_inst)))


def parse_ctpt_catalog(inst: int, buf: bytes) -> Optional[RKey]:
    if not buf or len(buf) < 0x73:
        return None
    ver = struct.unpack_from("<I", buf, 0)[0]
    if ver != 3:
        return None
    m_inst, m_type, m_grp = struct.unpack_from("<QII", buf, 0x63)
    if m_type != T_MATD or m_inst == 0:
        return None
    return (int(m_type), int(m_grp), int(m_inst))


class CatalogCache:

    def __init__(self, store: PackageStore):
        self.store = store
        self._stairs: Dict[int, Optional[StairCatalog]] = {}
        self._railings: Dict[int, Optional[RailingCatalog]] = {}
        self._ladders: Dict[int, Optional[LadderCatalog]] = {}
        self._stilt: Dict[int, Optional[bool]] = {}
        self._walltype_h: Dict[int, Optional[float]] = {}
        self._modls: Dict[Tuple[int, int, int], list] = {}
        self._modl_mats: Dict[Tuple[int, int], Optional[MaterialInfo]] = {}
        self._roof_styles: Dict[int, Optional[RoofStyleCatalog]] = {}
        self._roof_trims: Dict[int, Optional[RoofTrimCatalog]] = {}
        self._roof_mats: Dict[int, Optional[MaterialInfo]] = {}
        self._roof_trans: Dict[int, bool] = {}
        self._foundations: Dict[int, Optional[BoxTrimCatalog]] = {}
        self._box_trims: Dict[Tuple[int, int], Optional[BoxTrimCatalog]] = {}
        self._trim_pts: Dict[int, List[Tuple[float, float, float]]] = {}
        self._trim_modes: Dict[int, List[float]] = {}
        self._fences: Dict[int, Optional[FenceCatalog]] = {}
        self._spandrels: Dict[int, Optional[FenceCatalog]] = {}
        self._obj_defs: Dict[int, Optional[ObjectDef]] = {}
        self._ccol: Dict[int, Optional[Tuple[List[RKey], List[RKey]]]] = {}
        self._opening_data: Dict[Tuple[int, bool], Optional[tuple]] = {}
        self._ftpt_widths: Dict[Tuple[int, int, bool], float] = {}
        self._ftpt_terrain_cutouts: Dict[Tuple[int, int], List[List[Tuple[float, float]]]] = {}
        self._best_meshes: Dict[Tuple[int, int, int, int], list] = {}
        self._cutouts: Dict[int, Optional[List[List[Tuple[float, float]]]]] = {}
        self._mtbl_cutouts: Optional[Dict[int, Tuple[int, float, float]]] = None
        self._cwals: Dict[int, Optional[WallCatalog]] = {}
        self._cflrs: Dict[int, Optional[FloorCatalog]] = {}
        self._water_cflrs: Dict[int, Optional[WaterMaterialInfo]] = {}
        self._ctpts: Dict[Tuple[int, int], Optional[RKey]] = {}
        self._matds: Dict[Tuple[int, int], Optional[MaterialInfo]] = {}

    def get_stair(self, inst: int) -> Optional[StairCatalog]:
        if inst not in self._stairs:
            buf = self.store.read(T_STAIR, inst)
            self._stairs[inst] = parse_stair_catalog(inst, buf) if buf else None
        return self._stairs[inst]

    def get_railing(self, inst: int) -> Optional[RailingCatalog]:
        if inst not in self._railings:
            buf = self.store.read(T_RAIL, inst)
            self._railings[inst] = parse_railing_catalog(inst, buf) if buf else None
        return self._railings[inst]

    def get_ladder(self, inst: int) -> Optional[LadderCatalog]:
        if inst not in self._ladders:
            buf = self.store.read(T_LADDER, inst)
            self._ladders[inst] = parse_ladder_catalog(inst, buf) if buf else None
        return self._ladders[inst]

    def _get_trim_pts_and_modes(self, prof_inst: int) -> Tuple[List[Tuple[float, float, float]], List[float]]:
        if not prof_inst:
            return [], []
        if prof_inst not in self._trim_pts:
            pbuf = self.store.read(T_TRIM_PROF, prof_inst)
            pts, modes = parse_trim_profile_full(pbuf) if pbuf else ([], [])
            self._trim_pts[prof_inst] = pts
            self._trim_modes[prof_inst] = modes
        return self._trim_pts[prof_inst], self._trim_modes.get(prof_inst, [])

    def _get_trim_pts(self, prof_inst: int) -> List[Tuple[float, float, float]]:
        pts, _modes = self._get_trim_pts_and_modes(prof_inst)
        return pts

    @staticmethod
    def _make_box_trim(
        inst: int,
        prof_key: RKey,
        pts: List[Tuple[float, float, float]],
        kind_u8: int = 0,
        vent_modl: RKey = (0, 0, 0),
        vent_step: float = 0.0,
        vent_margin: float = 0.0,
        stilt_modl: RKey = (0, 0, 0),
        modes: Optional[List[float]] = None,
        modl_key: RKey = (0, 0, 0),
        mat_variant: int = 0,
    ) -> BoxTrimCatalog:
        if pts:
            ys = [p[1] for p in pts]
            y_min, y_max = min(ys), max(ys)
            h = y_max - y_min
        else:
            y_min = y_max = h = 0.0
        return BoxTrimCatalog(
            inst=inst, prof_key=prof_key, pts=pts,
            y_min=y_min, y_max=y_max, height=h,
            kind_u8=kind_u8, vent_modl=vent_modl,
            vent_step=vent_step, vent_margin=vent_margin,
            stilt_modl=stilt_modl,
            modes=list(modes) if modes else [],
            modl_key=modl_key,
            mat_variant=int(mat_variant),
        )

    def get_foundation(self, inst: int) -> Optional[BoxTrimCatalog]:
        if not inst:
            return None
        if inst not in self._foundations:
            buf = self.store.read(T_FOUND, inst)
            hdr = parse_foundation_header(inst, buf) if buf else None
            if hdr is None:
                self._foundations[inst] = None
            else:
                kind_u8, prof_key, vent_modl, vent_step, vent_margin, stilt_modl = hdr
                pts, modes = self._get_trim_pts_and_modes(prof_key[2])
                modl_key, mat_var = parse_box_trim_material_refs(T_FOUND, buf)
                self._foundations[inst] = self._make_box_trim(
                    inst, prof_key, pts,
                    kind_u8=kind_u8, vent_modl=vent_modl,
                    vent_step=vent_step, vent_margin=vent_margin,
                    stilt_modl=stilt_modl,
                    modes=modes, modl_key=modl_key, mat_variant=mat_var,
                )
        return self._foundations[inst]

    def _get_simple_box_trim(self, type_id: int, inst: int) -> Optional[BoxTrimCatalog]:
        if not inst:
            return None
        key = (type_id, inst)
        if key not in self._box_trims:
            buf = self.store.read(type_id, inst)
            prof_key = parse_box_trim_header(inst, buf) if buf else None
            if prof_key is None:
                self._box_trims[key] = None
            else:
                pts, modes = self._get_trim_pts_and_modes(prof_key[2])
                modl_key, mat_var = parse_box_trim_material_refs(type_id, buf)
                self._box_trims[key] = self._make_box_trim(
                    inst, prof_key, pts,
                    modes=modes, modl_key=modl_key, mat_variant=mat_var,
                )
        return self._box_trims[key]

    def get_platform_trim(self, inst: int) -> Optional[BoxTrimCatalog]:
        return self._get_simple_box_trim(T_CPLT, inst)

    def get_frieze(self, inst: int) -> Optional[BoxTrimCatalog]:
        return self._get_simple_box_trim(T_CFRI, inst)

    def get_ext_trim(self, inst: int) -> Optional[BoxTrimCatalog]:
        return self._get_simple_box_trim(T_CEXT, inst)

    def get_halfwall_trim(self, inst: int) -> Optional[BoxTrimCatalog]:
        return self._get_simple_box_trim(T_CHWT, inst)

    def get_pool_trim(self, inst: int) -> Optional[BoxTrimCatalog]:
        return self._get_simple_box_trim(T_CPTR, inst)

    def get_fountain_trim(self, inst: int) -> Optional[BoxTrimCatalog]:
        return self._get_simple_box_trim(T_CFTR, inst)

    def is_stilt_foundation(self, inst: int) -> Optional[bool]:
        if not inst:
            return False
        if inst not in self._stilt:
            cat = self.get_foundation(inst)
            self._stilt[inst] = cat.is_stilt if cat is not None else None
        return self._stilt[inst]

    def get_partition_height(self, inst: int) -> Optional[float]:
        if not inst:
            return None
        if inst not in self._walltype_h:
            buf = self.store.read(T_WALLTYPE, inst)
            self._walltype_h[inst] = parse_walltype_height(buf) if buf else None
        return self._walltype_h[inst]

    def get_modl_meshes(self, inst: int, variant_hash: int = 0, include_colors: bool = False):
        if not inst:
            return []
        vh = int(variant_hash) & 0xFFFFFFFF
        ic = 1 if include_colors else 0
        ck = (int(inst), vh, ic)
        if ck not in self._modls:
            buf = self.store.read(T_MODL, inst)
            if buf:
                try:
                    self._modls[ck] = decode_modl_meshes(buf, variant_hash=vh, include_colors=include_colors)
                except Exception as e:
                    print(f"[sims4] MODL decode failed inst=0x{int(inst) & 0xFFFFFFFFFFFFFFFF:016x}: {e}")
                    self._modls[ck] = []
            else:
                self._modls[ck] = []
        return self._modls[ck]

    def get_modl_material(self, modl_inst: int, variant_hash: int = 0) -> Optional[MaterialInfo]:
        if not modl_inst:
            return None
        vh = int(variant_hash) & 0xFFFFFFFF
        ck = (int(modl_inst), vh)
        if ck not in self._modl_mats:
            buf = self.store.read(T_MODL, int(modl_inst))
            if buf:
                try:
                    self._modl_mats[ck] = parse_modl_material(buf, variant_hash=vh)
                except Exception as e:
                    print(f"[sims4] MODL material parse failed inst=0x{int(modl_inst) & 0xFFFFFFFFFFFFFFFF:016x}: {e}")
                    self._modl_mats[ck] = None
            else:
                self._modl_mats[ck] = None
        return self._modl_mats[ck]

    def get_trim_material(self, cat) -> Optional[MaterialInfo]:
        if cat is None:
            return None
        mk = getattr(cat, "modl_key", (0, 0, 0))
        if not mk or not mk[2]:
            return None
        mv = int(getattr(cat, "mat_variant", 0)) & 0xFFFFFFFF
        return self.get_modl_material(mk[2], variant_hash=mv)

    def get_best_modl_meshes(self, modl_key: RKey, variant_hash: int = 0, include_colors: bool = False):
        if not modl_key or not modl_key[2]:
            return []
        vh = int(variant_hash) & 0xFFFFFFFF
        ic = 1 if include_colors else 0
        key = (int(modl_key[1]), int(modl_key[2]), vh, ic)
        if key not in self._best_meshes:
            self._best_meshes[key] = select_best_meshes(
                self.store,
                modl_key,
                skip_dropshadow=True,
                variant_hash=vh,
                include_colors=include_colors,
            )
        return self._best_meshes[key]

    def get_fence(self, inst: int) -> Optional[FenceCatalog]:
        if not inst:
            return None
        if inst not in self._fences:
            buf = self.store.read(T_CFEN, inst)
            self._fences[inst] = parse_cfen_cspn(inst, buf, is_spandrel=False) if buf else None
        return self._fences[inst]

    def get_spandrel(self, inst: int) -> Optional[FenceCatalog]:
        if not inst:
            return None
        if inst not in self._spandrels:
            buf = self.store.read(T_CSPN, inst)
            self._spandrels[inst] = parse_cfen_cspn(inst, buf, is_spandrel=True) if buf else None
        return self._spandrels[inst]

    def get_obj_def(self, guid: int) -> Optional[ObjectDef]:
        if not guid:
            return None
        g = int(guid)
        if g not in self._obj_defs:
            buf = self.store.read(T_OBJD, g)
            self._obj_defs[g] = parse_objd(g, buf) if buf else None
        return self._obj_defs[g]

    def get_ccol_keys(self, guid: int) -> Optional[Tuple[List[RKey], List[RKey]]]:
        if not guid:
            return None
        g = int(guid)
        if g not in self._ccol:
            buf = self.store.read(T_CCOL, g)
            self._ccol[g] = parse_ccol_keys(buf) if buf else None
        return self._ccol[g]

    def has_ccol(self, guid: int) -> bool:
        return self.get_ccol_keys(guid) is not None

    def get_column_model_key(self, guid: int, model_idx: int) -> RKey:
        obj_def = self.get_obj_def(guid)
        if obj_def is not None and obj_def.models:
            return obj_def.get_column_model_key(model_idx)
        ccol = self.get_ccol_keys(guid)
        if ccol is not None and ccol[0]:
            models = ccol[0]
            idx = int(model_idx)
            if idx < 0 or idx >= len(models):
                idx = 0
            return models[idx]
        return (0, 0, 0)

    def get_cutout_polys(self, modl_key: RKey) -> Optional[List[List[Tuple[float, float]]]]:
        if not modl_key or not modl_key[2]:
            return None
        inst = int(modl_key[2])
        if inst not in self._cutouts:
            buf = self.store.read(T_CUTOUT, inst, group_id=0)
            self._cutouts[inst] = parse_cutout_poly(buf) if buf else None
        return self._cutouts[inst]

    def get_mtbl_cutout(self, model_inst: int) -> Optional[Tuple[int, float, float]]:
        if not model_inst:
            return None
        table = self._mtbl_cutouts
        if table is None:
            table = {}
            for _inst, _grp, raw in self.store.read_all_by_type(T_MTBL):
                if len(raw) < 12:
                    continue
                magic, ver, cnt = struct.unpack_from("<4sII", raw, 0)
                if magic != b"MTBL" or ver != 3 or 12 + cnt * 56 != len(raw):
                    continue
                for i in range(cnt):
                    o = 12 + i * 56
                    m_inst, c_inst = struct.unpack_from("<QQ", raw, o)
                    flags = struct.unpack_from("<I", raw, o + 0x2C)[0]
                    if (flags & 0x40) and c_inst:
                        aabb_min_y = struct.unpack_from("<f", raw, o + 0x18)[0]
                        aabb_max_y = struct.unpack_from("<f", raw, o + 0x24)[0]
                        table[int(m_inst)] = (int(c_inst), float(aabb_min_y), float(aabb_max_y))
            self._mtbl_cutouts = table
        return table.get(int(model_inst))

    def get_opening_data(self, guid: int, is_diag: bool, model_idx: int = 0):
        if not guid:
            return None
        key = (int(guid), bool(is_diag))
        if key not in self._opening_data:
            obj_def = self.get_obj_def(guid)
            if obj_def is None or not obj_def.models:
                self._opening_data[key] = None
            else:
                idx = 1 if (len(obj_def.models) > 1 and is_diag) else 0
                mk = obj_def.models[idx]
                loops = self.get_cutout_polys(mk)
                self._opening_data[key] = (mk, loops, obj_def.name) if loops else None
        return self._opening_data[key]

    def get_ftpt_width(self, ftpt_key: RKey, is_diag: bool) -> float:
        if not ftpt_key or not ftpt_key[2]:
            return 0.0
        key = (int(ftpt_key[1]), int(ftpt_key[2]), bool(is_diag))
        if key not in self._ftpt_widths:
            self._ftpt_widths[key] = compute_ftpt_width(self.store, ftpt_key, is_diag)
        return self._ftpt_widths[key]

    def get_roof_style(self, inst: int) -> Optional[RoofStyleCatalog]:
        if not inst:
            return None
        if inst not in self._roof_styles:
            buf = self.store.read(T_ROOF_STYLE, inst)
            self._roof_styles[inst] = parse_roof_style(inst, buf) if buf else None
        return self._roof_styles[inst]

    def get_roof_trim(self, inst: int) -> Optional[RoofTrimCatalog]:
        if not inst:
            return None
        if inst not in self._roof_trims:
            buf = self.store.read(T_ROOF_TRIM, inst)
            hdr = parse_roof_trim_header(inst, buf) if buf else None
            if hdr is None:
                self._roof_trims[inst] = None
            else:
                flags, prof_key, mat_var = hdr
                pts, modes = self._get_trim_pts_and_modes(prof_key[2])
                idx_trim = buf.find(struct.pack("<I", T_TRIM_PROF))
                modl_key = _find_first_modl_after(buf, idx_trim + 12) if idx_trim >= 0 else (0, 0, 0)
                self._roof_trims[inst] = RoofTrimCatalog(
                    inst=inst, flags=flags, prof_key=prof_key, mat_variant=mat_var,
                    pts=pts, modes=modes, modl_key=modl_key,
                )
        return self._roof_trims[inst]

    def get_roof_material(self, inst: int) -> Optional[MaterialInfo]:
        if not inst:
            return None
        i = int(inst)
        if i not in self._roof_mats:
            buf = self.store.read(T_ROOF_MAT, i)
            mk = parse_roof_mat_catalog(i, buf) if buf else None
            self._roof_mats[i] = self.get_matd_info(mk) if mk is not None else None
        return self._roof_mats[i]

    def is_roof_transparent(self, inst: int) -> bool:
        if not inst:
            return False
        if inst not in self._roof_trans:
            buf = self.store.read(T_ROOF_MAT, inst)
            is_flag_trans = bool(buf and (buf[-1] & 1))
            if is_flag_trans:
                self._roof_trans[inst] = True
            else:
                info = self.get_roof_material(inst)
                self._roof_trans[inst] = bool(info is not None and info.transparency < 0.99)
        return self._roof_trans[inst]

    def get_matd_info(self, matd_key: RKey) -> Optional[MaterialInfo]:
        if not matd_key or not matd_key[2]:
            return None
        _t, grp, inst = int(matd_key[0]), int(matd_key[1]), int(matd_key[2])
        ck = (grp, inst)
        if ck not in self._matds:
            buf = self.store.read(T_MATD, inst, group_id=grp) if grp else None
            if buf is None:
                buf = self.store.read(T_MATD, inst)
            self._matds[ck] = parse_matd_resource(buf) if buf else None
        return self._matds[ck]

    def get_cwal(self, inst: int) -> Optional[WallCatalog]:
        if not inst:
            return None
        i = int(inst)
        if i not in self._cwals:
            buf = self.store.read(T_CWAL, i)
            self._cwals[i] = parse_cwal_catalog(i, buf) if buf else None
        return self._cwals[i]

    def get_cwal_flags(self, inst: int) -> int:
        cat = self.get_cwal(inst)
        return int(cat.wall_flags) if cat is not None else 0

    def get_cflr(self, inst: int) -> Optional[FloorCatalog]:
        if not inst:
            return None
        i = int(inst)
        if i not in self._cflrs:
            buf = self.store.read(T_CFLR, i)
            self._cflrs[i] = parse_cflr_catalog(i, buf) if buf else None
        return self._cflrs[i]

    def get_cwal_material(self, inst: int, tag: int = 3) -> Optional[MaterialInfo]:
        cat = self.get_cwal(inst)
        if cat is None or not cat.matd_by_tag:
            return None
        mk = cat.matd_by_tag.get(tag)
        if mk is None:
            for t in (3, 4, 5):
                if t in cat.matd_by_tag:
                    mk = cat.matd_by_tag[t]
                    break
        return self.get_matd_info(mk) if mk is not None else None

    def get_cwal_corner_material(
        self, inst: int, tag: int = 3, corner_mode: int = 1
    ) -> Tuple[Optional[MaterialInfo], bool]:
        if corner_mode not in (1, 2):
            return self.get_cwal_material(inst, tag), False
        cat = self.get_cwal(inst)
        if cat is None or not cat.has_corners:
            return self.get_cwal_material(inst, tag), False
        base = self.get_cwal_material(inst, tag)
        if base is None:
            return None, False
        hi = corner_mode if (corner_mode & cat.corner_mask) else 4
        hi &= cat.corner_mask
        ck = None
        for t in (tag, 3, 4, 5):
            cand = (hi << 4) | t
            if cand in cat.corner_diffuse:
                ck = cat.corner_diffuse[cand]
                break
        if ck is None:
            return base, False
        from dataclasses import replace
        flip_u = (corner_mode == 2) and (cat.corner_mask == 4)
        return replace(base, diffuse_inst=ck[2], diffuse_grp=ck[1]), flip_u

    def get_cflr_material(self, inst: int) -> Optional[MaterialInfo]:
        if not inst or int(inst) == CFLR_CUTOUT_INST:
            return None
        cat = self.get_cflr(inst)
        if cat is None:
            return None
        info = self.get_matd_info(cat.matd_key)
        if info is None or info.shader_hash == CFLR_CUTOUT_SHADER:
            return None
        return info

    def get_water_cflr_material(self, inst: int) -> Optional[WaterMaterialInfo]:
        if not inst:
            return None
        key = int(inst)
        if key not in self._water_cflrs:
            info: Optional[WaterMaterialInfo] = None
            cat = self.get_cflr(key)
            if cat is not None and cat.matd_key[2]:
                m_type, m_grp, m_inst = cat.matd_key
                buf = self.store.read(m_type, m_inst, group_id=m_grp) if m_grp else None
                if buf is None:
                    buf = self.store.read(m_type, m_inst)
                if buf:
                    parsed = parse_water_matd_resource(buf, style_inst=key)
                    if parsed is not None and parsed.shader_hash == CFLR_CUTOUT_SHADER:
                        info = parsed
            self._water_cflrs[key] = info
        return self._water_cflrs[key]

    def get_ctpt_matd_key(self, inst: int, group_id: int = 0) -> Optional[RKey]:
        if not inst:
            return None
        g = int(group_id)
        i = int(inst)
        ck = (g, i)
        if ck not in self._ctpts:
            buf = self.store.read(T_CTPT, i, group_id=g) if g else None
            if buf is None:
                buf = self.store.read(T_CTPT, i)
            self._ctpts[ck] = parse_ctpt_catalog(i, buf) if buf else None
        return self._ctpts[ck]

    def get_ftpt_terrain_cutouts(self, ftpt_key: RKey) -> List[List[Tuple[float, float]]]:
        if not ftpt_key or not ftpt_key[2]:
            return []
        key = (int(ftpt_key[1]), int(ftpt_key[2]))
        if key not in self._ftpt_terrain_cutouts:
            buf = self.store.read(ftpt_key[0], ftpt_key[2], group_id=ftpt_key[1]) if ftpt_key[1] else None
            if buf is None:
                buf = self.store.read(ftpt_key[0], ftpt_key[2])
            polys: List[List[Tuple[float, float]]] = []
            if buf:
                _tmpl, areas = parse_ftpt_chunk(buf)
                for _nh, _prio, area_flags, pts in areas:
                    if (area_flags & 0x100) != 0 and len(pts) >= 3:
                        polys.append(pts)
            self._ftpt_terrain_cutouts[key] = polys
        return self._ftpt_terrain_cutouts[key]

    def prefetch_lot(self, lot):
        if self.store is None or not self.store.ready or lot is None:
            return
        reqs: List[Tuple[int, int]] = []
        seen_objd = set()
        seen_ccol = set()
        for o in getattr(lot, "objects", ()):
            g = int(getattr(o, "guid", 0))
            if not g:
                continue
            if g not in self._obj_defs and g not in seen_objd:
                seen_objd.add(g)
                reqs.append((T_OBJD, g))
            if g not in self._ccol and g not in seen_ccol:
                seen_ccol.add(g)
                reqs.append((T_CCOL, g))

        seen_cwal = set()
        for seg_list in (
            getattr(lot, "walls", ()),
            getattr(lot, "partitions", ()),
            getattr(lot, "pool_walls", ()),
            getattr(lot, "roof_walls", ()),
            getattr(lot, "replace_walls", ()),
        ):
            for seg in seg_list:
                for inst in (getattr(seg, "side_a", 0), getattr(seg, "side_b", 0)):
                    i = int(inst)
                    if i and i not in self._cwals and i not in seen_cwal:
                        seen_cwal.add(i)
                        reqs.append((T_CWAL, i))

        seen_cflr = set()
        for inst in (getattr(lot, "floor_palette", None) or {}).values():
            if isinstance(inst, (tuple, list)) and len(inst) >= 3:
                t_val, _g_val, i_val = inst[0], inst[1], inst[2]
                if t_val == T_CFLR and i_val and int(i_val) not in self._cflrs and int(i_val) not in seen_cflr:
                    seen_cflr.add(int(i_val))
                    reqs.append((T_CFLR, int(i_val)))

        if not reqs:
            return
        raw_map = self.store.batch_read(reqs)
        for g in seen_objd:
            buf = raw_map.get((T_OBJD, g))
            self._obj_defs[g] = parse_objd(g, buf) if buf else None
        for g in seen_ccol:
            buf = raw_map.get((T_CCOL, g))
            self._ccol[g] = parse_ccol_keys(buf) if buf else None
        for i in seen_cwal:
            buf = raw_map.get((T_CWAL, i))
            self._cwals[i] = parse_cwal_catalog(i, buf) if buf else None
        for i in seen_cflr:
            buf = raw_map.get((T_CFLR, i))
            self._cflrs[i] = parse_cflr_catalog(i, buf) if buf else None

    def get_ctpt_material(self, inst: int, group_id: int = 0) -> Optional[MaterialInfo]:
        mk = self.get_ctpt_matd_key(inst, group_id=group_id)
        return self.get_matd_info(mk) if mk is not None else None


_GLOBAL_CATALOGS: Optional[CatalogCache] = None
_GLOBAL_CATALOGS_STORE_ID: int = 0


def get_catalog_cache(store: Optional[PackageStore]) -> Optional[CatalogCache]:
    global _GLOBAL_CATALOGS, _GLOBAL_CATALOGS_STORE_ID
    if store is None or not store.ready:
        return None
    sid = id(store)
    if _GLOBAL_CATALOGS is None or _GLOBAL_CATALOGS_STORE_ID != sid:
        _GLOBAL_CATALOGS = CatalogCache(store)
        _GLOBAL_CATALOGS_STORE_ID = sid
    return _GLOBAL_CATALOGS


def clear_catalog_cache():
    global _GLOBAL_CATALOGS, _GLOBAL_CATALOGS_STORE_ID
    _GLOBAL_CATALOGS = None
    _GLOBAL_CATALOGS_STORE_ID = 0
