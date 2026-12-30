# -*- coding: utf-8 -*-

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import ROOF_SLAB_THICK, ROOF_STYLE_FALLBACK, WALL_HALF_THICK, WALL_TOP_DROP
from ..coords import ts4_to_bl
from .boxes import _quarter_centroid, _quarter_tri
from .mesh_data import MeshData, cwal_edge_u_range, cwal_tag_for_height, s4_mat_key, s4_roof_mat_key, wall_uv


_ROOF_ARC_STEP = 1.0
_ROOF_ARC_LUT_PAD = 12.0
_ROOF_UV_V_FLIP = 10.0
_ROOF_UV_HALF = 0.5
_ROOF_DIAG_SCALE = 1.4142135
_ROOF_ATLAS_TRANSPARENT_UV = (0.5, 0.875)
_ROOF_ATLAS_V_PAD = 1.0 / 512.0
_ROOF_ATLAS_V_SPAN = 127.0 / 512.0
_ROOF_ATLAS_U_PAD = 1.0 / 256.0
_ROOF_ATLAS_U_SPAN = 127.0 / 256.0


_TRIM_FLT_NEG_MAX = -3.40282347e+38
_TRIM_ROOM_Y_OFFS = (-0.25, 0.25)
_TRIM_HEIGHT_EPS = -0.01
_TRIM_LEVEL_HEIGHT_BIAS = 0.075
_TRIM_CELL_INT_EPS = 1.5258789e-05
_TRIM_QUARTER_EPS = 0.001
_TRIM_BASE_BAND_HI = 0.15
_TRIM_BASE_BAND_LO = 0.01
_TRIM_PUSHED_X_CLAMP = 0.05
_TRIM_HEIGHT_SAMPLE_EPS = -0.15
_TRIM_SLOPE_AXIS_MAX_X = 0.05
_TRIM_SAMPLE_TS = (0.0, 0.25, 0.5, 0.75, 1.0)
_TRIM_NEIGHBORS_8 = (
    (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1),
)



@dataclass
class ClosedRoom2D:
    block_id: int
    level: int
    floor_y: float
    ceil_y: float
    poly: List[Tuple[float, float]]
    xmin: float
    xmax: float
    zmin: float
    zmax: float


def _curve_arc(t: float, k: float) -> float:
    u = (1.0 - t) if k < 0.0 else t
    val = 1.0 - (u - 1.0) * (u - 1.0)
    arc = math.sqrt(val) if val > 0.0 else 0.0
    if k < 0.0:
        arc = 1.0 - arc
    return abs(k) * (arc - t) + t


def _profile_g(curve: float, handles: Tuple[float, float, float, float], shift_c: bool, x: float, W: float) -> float:
    if W <= 1e-6:
        return 0.0
    if not shift_c and abs(curve) < 0.001:
        return x
    h_top, h_mid, h_low, h_beyond = handles
    if 0.0 <= x < W:
        t = x / W
        if not shift_c:
            return _curve_arc(t, curve) * W
        omt = 1.0 - t
        return (3.0 * omt * omt * t * h_mid + 3.0 * omt * t * t * h_top + t * t * t) * W
    if x < 0.0:
        d = -x
        if not shift_c:
            return -_profile_g(curve, handles, False, 1.0, W) * d
        s = d / 12.0
        return 12.0 * (s * s * h_low - 3.0 * (1.0 - s) * s * h_mid)
    # x >= W
    d = x - W
    if not shift_c:
        return (W - _profile_g(curve, handles, False, W - 1.0, W)) * d + W
    s = d / 12.0
    return W + 12.0 * (3.0 * (1.0 - h_top) * (1.0 - s) * s + s * s * h_beyond)


def _normalize_trim_profile(pts: List[Tuple[float, float, float]], y_lo: float = 0.0, y_hi: float = ROOF_SLAB_THICK) -> List[Tuple[float, float]]:
    if not pts:
        return [(0.0, y_hi), (0.0, y_lo)]
    y0 = pts[0][1]
    y1 = pts[-1][1]
    span = abs(y1 - y0)
    if span < 0.01:
        ys = [p[1] for p in pts]
        span = max(ys) - min(ys)
        if span < 0.01:
            return [(p[0], y_lo) for p in pts]
    y_base = min(y0, y1)
    scale = (y_hi - y_lo) / span
    return [(p[0], (p[1] - y_base) * scale + y_lo) for p in pts]



class PreparedRoof:

    def __init__(self, lot, raw: dict):
        self.raw = raw
        self.id = int(raw["id"])
        g = raw["geom"]
        self.g = g
        self.p0 = g["pt_min"]  # (gx, gz, lvl)
        self.p1 = g["pt_max"]
        self.level = int(self.p0[2])
        self.rot = int(g["rot"]) & 7
        self.height = float(g["pitch"])
        curves = g.get("curves") or [0.0]
        self.curve = float(curves[0]) if curves else 0.0
        if len(curves) >= 5:
            self.handles = (float(curves[1]), float(curves[2]), float(curves[3]), float(curves[4]))
        else:
            self.handles = (0.66, 0.33, -1.0, 1.0)
        self.base_z = lot.roof_base_z(raw)
        ef = g.get("eave_flags") or [0, 0, 0, 0]
        self.ovh = (int(ef[0]), int(ef[1]), int(ef[2]), int(ef[3]))
        self.flags = int(g.get("extra_u32", 0))
        self.is_diag = bool(self.flags & 1)
        self.shift_c = bool((self.flags >> 1) & 1)

        style_inst = raw["style_key"][2]
        cats = getattr(lot, "catalogs", None)
        st_cat = cats.get_roof_style(style_inst) if cats is not None else None
        if st_cat is not None:
            self.type_id = st_cat.type_id
            self.sides_res = st_cat.sides
        else:
            fb = ROOF_STYLE_FALLBACK.get(style_inst, (1, 1 if self.is_diag else 0, 0))
            self.type_id = fb[0]
            self.sides_res = fb[2]

        pat_inst = raw.get("pattern_key", (0, 0, 0))[2]
        self.mat_info = cats.get_roof_material(pat_inst) if (cats is not None and pat_inst) else None
        self.is_transparent = bool(cats.is_roof_transparent(pat_inst)) if cats is not None else False
        self.is_opaque = not self.is_transparent
        self.roof_mat_key = s4_roof_mat_key(
            self.mat_info,
            ("roof_glass",) if self.is_transparent else ("roofs",),
        )

        trim2_inst = raw.get("trim2_key", raw.get("trim_key", (0, 0, 0)))[2]
        self.trim_cat = cats.get_roof_trim(trim2_inst) if (cats is not None and trim2_inst) else None
        self.trim_mat_info = cats.get_trim_material(self.trim_cat) if (cats is not None and self.trim_cat is not None) else None
        self.trim_mat_key = s4_mat_key(self.trim_mat_info, ("roof_trims",))
        self.trim_prof_vs: Optional[List[float]] = None
        self.trim_prof_modes: Optional[List[float]] = None
        if self.trim_cat is not None and self.trim_cat.pts and (self.trim_cat.flags & 2):
            self.trim_profile = _normalize_trim_profile(self.trim_cat.pts, 0.0, ROOF_SLAB_THICK)
            self.trim_prof_vs = [float(p[2]) for p in self.trim_cat.pts]
            if self.trim_cat.modes and len(self.trim_cat.modes) == len(self.trim_cat.pts):
                self.trim_prof_modes = [float(m) for m in self.trim_cat.modes]
            else:
                self.trim_prof_modes = [0.0] * len(self.trim_cat.pts)
            if self._has_zero_overhang_for_clamp() and self.trim_profile[-1][0] < 0.0:
                self.trim_profile[-1] = (0.0, self.trim_profile[-1][1])
        else:
            self.trim_profile = None
        self.slope_axis_mask = 0

        dpts = g.get("diag_pts")
        if self.is_diag and dpts and len(dpts) >= 6:
            self.p2 = dpts[2]
            self.p3 = dpts[3]
            self.p4 = dpts[4]
            self.p5 = dpts[5]
            self.dx = int(self.p3[0] - self.p2[0])
            self.dy = int(self.p4[1] - self.p2[1])
        else:
            self.p2 = (self.p0[0], self.p0[1])
            self.p3 = (self.p1[0], self.p0[1])
            self.p4 = (self.p0[0], self.p1[1])
            self.p5 = (self.p1[0], self.p1[1])
            self.dx = int(self.p1[0] - self.p0[0])
            self.dy = int(self.p1[1] - self.p0[1])

        self.valid = (self.level >= 0 and self.id != 0xFFFFFFFF and self.dx > 0 and self.dy > 0 and self.type_id in (1, 2, 5, 6, 7))
        self.grid: Optional[np.ndarray] = None
        self.grid_w = 0
        self.grid_h = 0
        self.peak_y = self.base_z
        self.bbox = (0.0, 0.0, 0.0, 0.0)

        if not self.valid:
            return

        if self.type_id == 7:
            self._init_poly()
        else:
            self._init_grid()
            self.slope_axis_mask = self._compute_slope_axis_mask()


    def _init_grid(self):
        ov = self.ovh
        self.grid_w = ov[0] + 1 + ov[2] + 2 * self.dx
        self.grid_h = ov[3] + 1 + ov[1] + 2 * self.dy
        if self.is_diag:
            self.ux_step = (0.5, 0.5)
            self.vy_step = (-0.5, 0.5)
            self.orig_x = float(self.p2[0]) - ov[0] * 0.5 + ov[3] * 0.5
            self.orig_z = float(self.p2[1]) - ov[0] * 0.5 - ov[3] * 0.5
        else:
            self.ux_step = (0.5, 0.0)
            self.vy_step = (0.0, 0.5)
            self.orig_x = float(self.p0[0]) - ov[0] * 0.5
            self.orig_z = float(self.p0[1]) - ov[3] * 0.5

        gw, gh = self.grid_w, self.grid_h
        arr = np.zeros((gw, gh), dtype=np.float64)
        rot = self.rot
        t = self.type_id

        if t == 1:
            if rot in (0, 4):
                W = float(self.dy)
                mid = ov[3] + W
                for iy in range(gh):
                    u = float(iy) if iy <= mid else (2.0 * mid - float(iy))
                    val = _profile_g(self.curve, self.handles, self.shift_c, u - ov[3], W)
                    arr[:, iy] = val
            else:
                W = float(self.dx)
                mid = ov[0] + W
                for ix in range(gw):
                    u = float(ix) if ix <= mid else (2.0 * mid - float(ix))
                    val = _profile_g(self.curve, self.handles, self.shift_c, u - ov[0], W)
                    arr[ix, :] = val

        elif t == 2:
            W = float(min(self.dx, self.dy))
            for ix in range(gw):
                ux = min(float(ix - ov[0]), float((gw - 1 - ov[2]) - ix))
                for iy in range(gh):
                    uy = min(float(iy - ov[3]), float((gh - 1 - ov[1]) - iy))
                    arr[ix, iy] = _profile_g(self.curve, self.handles, self.shift_c, min(ux, uy), W)

        elif t == 5:
            if rot in (0, 4):
                W = float(2 * self.dy)
                inv = (rot == 0)
                for iy in range(gh):
                    s = float((gh - 1 - ov[1]) - iy) if inv else float(iy - ov[3])
                    arr[:, iy] = _profile_g(self.curve, self.handles, self.shift_c, s, W)
            else:
                W = float(2 * self.dx)
                inv = (rot == 2)
                for ix in range(gw):
                    s = float((gw - 1 - ov[2]) - ix) if inv else float(ix - ov[0])
                    arr[ix, :] = _profile_g(self.curve, self.handles, self.shift_c, s, W)

        elif t == 6:
            if rot in (0, 4):
                W = float(min(self.dy, 2 * self.dx))
                for ix in range(gw):
                    u_hip = float(ix - ov[0]) if rot == 0 else float((gw - 1 - ov[2]) - ix)
                    for iy in range(gh):
                        u_cross = min(float(iy - ov[3]), float((gh - 1 - ov[1]) - iy))
                        arr[ix, iy] = _profile_g(self.curve, self.handles, self.shift_c, min(u_cross, u_hip), W)
            else:
                W = float(min(self.dx, 2 * self.dy))
                for ix in range(gw):
                    u_cross = min(float(ix - ov[0]), float((gw - 1 - ov[2]) - ix))
                    for iy in range(gh):
                        u_hip = float(iy - ov[3]) if rot == 6 else float((gh - 1 - ov[1]) - iy)
                        arr[ix, iy] = _profile_g(self.curve, self.handles, self.shift_c, min(u_cross, u_hip), W)

        self.grid = arr
        self.peak_y = float(np.max(arr)) * self.height + self.base_z
        self.mid_x = 0.5 * float(gw - 1)
        self.mid_y = 0.5 * float(gh - 1)
        if t == 1:
            self.w_prof = float(self.dy if rot in (0, 4) else self.dx)
        elif t == 2:
            self.w_prof = float(min(self.dx, self.dy))
        elif t == 5:
            self.w_prof = float(2 * (self.dy if rot in (0, 4) else self.dx))
        else:
            self.w_prof = float(min(self.dy, 2 * self.dx) if rot in (0, 4) else min(self.dx, 2 * self.dy))
        self._build_arc_lut(self.w_prof)

        corners = [
            self.grid_to_world(0, 0),
            self.grid_to_world(gw - 1, 0),
            self.grid_to_world(gw - 1, gh - 1),
            self.grid_to_world(0, gh - 1),
        ]
        xs = [c[0] for c in corners]
        zs = [c[1] for c in corners]
        self.bbox = (min(xs), max(xs), min(zs), max(zs))

    def _build_arc_lut(self, w_prof: float):
        n_w = max(0, int(round(w_prof)))
        n_len = n_w + 25
        lut = [0.0] * n_len
        pitch2 = self.height * 2.0
        prev_y = _profile_g(self.curve, self.handles, self.shift_c, -_ROOF_ARC_LUT_PAD, w_prof) * pitch2
        for k in range(1, n_len):
            u = float(k) - _ROOF_ARC_LUT_PAD
            cur_y = _profile_g(self.curve, self.handles, self.shift_c, u, w_prof) * pitch2
            dy = cur_y - prev_y
            lut[k] = lut[k - 1] + math.sqrt(_ROOF_ARC_STEP * _ROOF_ARC_STEP + dy * dy)
            prev_y = cur_y
        self._arc_lut: List[float] = lut

    def sample_arc_lut(self, s_idx: float) -> float:
        lut = self._arc_lut
        max_i = len(lut) - 1
        if max_i <= 0:
            return 0.0
        if s_idx <= 0.0:
            return lut[0]
        if s_idx >= float(max_i):
            return lut[max_i]
        i0 = int(math.floor(s_idx))
        i1 = min(max_i, i0 + 1)
        frac = s_idx - float(i0)
        return lut[i0] + (lut[i1] - lut[i0]) * frac

    def uv_slope_params(self, cx_g: float, cy_g: float) -> Tuple[float, float, float, float, float, float, int]:
        diag_scale = _ROOF_DIAG_SCALE if self.is_diag else 1.0
        diag_flag = 1 if self.is_diag else 0
        gw_m = float(self.grid_w - 1)
        gh_m = float(self.grid_h - 1)
        mx = self.mid_x
        my = self.mid_y
        t = self.type_id
        rot = self.rot

        if t == 1:
            if rot in (0, 4):
                x1, y1 = mx, (0.0 if cy_g <= my else gh_m)
            else:
                x1, y1 = (0.0 if cx_g <= mx else gw_m), my
            return (mx, my, x1, y1, self.w_prof, diag_scale, diag_flag)

        if t == 5:
            if rot == 0:
                return (mx, 0.0, mx, gh_m, self.w_prof, diag_scale, diag_flag)
            if rot == 4:
                return (mx, gh_m, mx, 0.0, self.w_prof, diag_scale, diag_flag)
            if rot == 2:
                return (0.0, my, gw_m, my, self.w_prof, diag_scale, diag_flag)
            return (gw_m, my, 0.0, my, self.w_prof, diag_scale, diag_flag)

        flt_max = 3.40282347e+38
        d_left = cx_g
        d_right = gw_m - cx_g
        d_top = cy_g
        d_bot = gh_m - cy_g
        if t == 6:
            if rot == 0:
                d_right = flt_max
            elif rot == 4:
                d_left = flt_max
            elif rot == 6:
                d_bot = flt_max
            elif rot == 2:
                d_top = flt_max
        min_x = min(d_left, d_right)
        min_y = min(d_top, d_bot)
        if min_x <= min_y:
            if t == 6 and rot == 0:
                x1 = 0.0
            elif t == 6 and rot == 4:
                x1 = gw_m
            else:
                x1 = 0.0 if d_left <= d_right else gw_m
            return (mx, my, x1, my, self.w_prof, diag_scale, diag_flag)
        if t == 6 and rot == 6:
            y1 = 0.0
        elif t == 6 and rot == 2:
            y1 = gh_m
        else:
            y1 = 0.0 if d_top <= d_bot else gh_m
        return (mx, my, mx, y1, self.w_prof, diag_scale, diag_flag)

    def _is_ridge_node(self, ix: int, iy: int) -> bool:
        t = self.type_id
        if t not in (1, 2, 6):
            return False
        gw, gh = self.grid_w, self.grid_h
        ov = self.ovh
        ix0, ix1 = ov[0], gw - 1 - ov[2]
        iy0, iy1 = ov[3], gh - 1 - ov[1]
        if ix1 <= ix0 or iy1 <= iy0:
            return False
        rot = self.rot
        if t == 1:
            if rot in (0, 4):
                return (iy * 2 == iy0 + iy1)
            return (ix * 2 == ix0 + ix1)
        if t == 2:
            sx, sy = ix1 - ix0, iy1 - iy0
            if sx >= sy:
                half = sy
                return (iy * 2 == iy0 + iy1) and ((ix - ix0) * 2 >= half) and ((ix1 - ix) * 2 >= half)
            half = sx
            return (ix * 2 == ix0 + ix1) and ((iy - iy0) * 2 >= half) and ((iy1 - iy) * 2 >= half)
        if rot in (0, 4):
            half_c = iy1 - iy0
            if iy * 2 != iy0 + iy1:
                return False
            if rot == 0:
                return (ix - ix0) * 2 >= half_c
            return (ix1 - ix) * 2 >= half_c
        half_c = ix1 - ix0
        if ix * 2 != ix0 + ix1:
            return False
        if rot == 6:
            return (iy - iy0) * 2 >= half_c
        return (iy1 - iy) * 2 >= half_c

    def _is_hip_node(self, ix: int, iy: int) -> bool:
        t = self.type_id
        if t not in (2, 6):
            return False
        ov = self.ovh
        ix0, ix1 = ov[0], self.grid_w - 1 - ov[2]
        iy0, iy1 = ov[3], self.grid_h - 1 - ov[1]
        if ix1 <= ix0 or iy1 <= iy0:
            return False
        dx_l, dx_r = ix - ix0, ix1 - ix
        dy_t, dy_b = iy - iy0, iy1 - iy
        if t == 2:
            u_x = min(dx_l, dx_r)
            u_y = min(dy_t, dy_b)
            return u_x == u_y and u_x <= min(ix1 - ix0, iy1 - iy0) // 2 + 1
        rot = self.rot
        if rot in (0, 4):
            u_hip = dx_l if rot == 0 else dx_r
            u_cross = min(dy_t, dy_b)
            return u_hip == u_cross and u_hip >= 0
        u_hip = dy_t if rot == 6 else dy_b
        u_cross = min(dx_l, dx_r)
        return u_hip == u_cross and u_hip >= 0

    def grid_to_world(self, ix: float, iy: float) -> Tuple[float, float]:
        gx = self.orig_x + ix * self.ux_step[0] + iy * self.vy_step[0]
        gz = self.orig_z + ix * self.ux_step[1] + iy * self.vy_step[1]
        return (gx, gz)

    def world_to_grid(self, gx: float, gz: float) -> Tuple[float, float]:
        rx = gx - self.orig_x
        rz = gz - self.orig_z
        if self.is_diag:
            return (rx + rz, rz - rx)
        return (rx * 2.0, rz * 2.0)

    def contains_world(self, gx: float, gz: float, include_overhangs: bool = True, margin: float = 0.0) -> bool:
        if self.type_id == 7:
            d = self._poly_apothem(gx, gz)
            lim = (self.N + (self.ovh[0] if include_overhangs else 0)) * 0.5 + margin
            return d <= lim + 1e-4
        iu, iv = self.world_to_grid(gx, gz)
        m = margin * 2.0 + 1e-4
        if include_overhangs:
            return (-m <= iu <= (self.grid_w - 1) + m) and (-m <= iv <= (self.grid_h - 1) + m)
        ov = self.ovh
        return (ov[0] - m <= iu <= (self.grid_w - 1 - ov[2]) + m) and (ov[3] - m <= iv <= (self.grid_h - 1 - ov[1]) + m)

    def is_on_overhang(self, gx: float, gz: float) -> bool:
        if not any(self.ovh):
            return False
        return self.contains_world(gx, gz, True, 0.0) and (not self.contains_world(gx, gz, False, 0.0))

    def on_outer_border(self, gx: float, gz: float, eps: float = 0.1) -> bool:
        if self.type_id == 7:
            d = self._poly_apothem(gx, gz)
            lim = (self.N + self.ovh[0]) * 0.5
            return abs(d - lim) <= eps
        iu, iv = self.world_to_grid(gx, gz)
        eg = eps * 2.0
        return (abs(iu) <= eg or abs(iu - (self.grid_w - 1)) <= eg or abs(iv) <= eg or abs(iv - (self.grid_h - 1)) <= eg)

    def height_at(self, gx: float, gz: float, eps: float = -0.001) -> Optional[float]:
        if self.type_id == 7:
            d = self._poly_apothem(gx, gz)
            lim = (self.N + self.ovh[0]) * 0.5
            if d + eps > lim:
                return None
            u = float(self.N) - 2.0 * d
            u0 = math.floor(u)
            frac = u - u0
            g0 = _profile_g(self.curve, self.handles, self.shift_c, u0, float(self.N))
            g1 = _profile_g(self.curve, self.handles, self.shift_c, u0 + 1.0, float(self.N))
            return (g0 + (g1 - g0) * frac) * self.height + self.base_z

        iu, iv = self.world_to_grid(gx, gz)
        eg = -eps * 2.0
        if iu < -eg or iu > (self.grid_w - 1) + eg or iv < -eg or iv > (self.grid_h - 1) + eg:
            return None
        iu = max(0.0, min(float(self.grid_w - 1), iu))
        iv = max(0.0, min(float(self.grid_h - 1), iv))
        x0 = min(int(math.floor(iu)), self.grid_w - 2)
        y0 = min(int(math.floor(iv)), self.grid_h - 2)
        fx = iu - x0
        fy = iv - y0
        g00 = self.grid[x0, y0]
        g10 = self.grid[x0 + 1, y0]
        g01 = self.grid[x0, y0 + 1]
        g11 = self.grid[x0 + 1, y0 + 1]
        parity = ((x0 - self.ovh[0]) + (y0 - self.ovh[3])) & 1
        if parity == 0:
            if fx <= fy:
                val = g00 + fy * (g01 - g00) + fx * (g11 - g01)
            else:
                val = g00 + fx * (g10 - g00) + fy * (g11 - g10)
        else:
            if fx + fy <= 1.0:
                val = g00 + fx * (g10 - g00) + fy * (g01 - g00)
            else:
                val = g11 + (1.0 - fx) * (g01 - g11) + (1.0 - fy) * (g10 - g11)
        return float(val) * self.height + self.base_z

    def _has_zero_overhang_for_clamp(self) -> bool:
        t = self.type_id
        ov = self.ovh
        if t in (1, 5):
            if self.rot in (0, 4):
                return ov[0] == 0 or ov[2] == 0
            return ov[3] == 0 or ov[1] == 0
        if t == 2:
            return ov[0] == 0
        if t == 6:
            return any(v == 0 for v in ov)
        if t == 7:
            return ov[0] == 0
        return False

    def _compute_slope_axis_mask(self) -> int:
        if self.type_id not in (1, 5) or not self.trim_profile:
            return 0
        if self.rot in (0, 4):
            bit = 2
            zero_ovh = (self.ovh[3] == 0 or self.ovh[1] == 0)
        else:
            bit = 1
            zero_ovh = (self.ovh[0] == 0 or self.ovh[2] == 0)
        if not zero_ovh:
            return 0
        xs = [p[0] for p in self.trim_profile]
        if min(xs) < 0.0 and max(xs) <= _TRIM_SLOPE_AXIS_MAX_X:
            return bit
        return 0

    def is_continuous_trim_point(self, gx: float, gz: float) -> bool:
        if self.type_id in (2, 7):
            return True
        if self.type_id in (1, 5, 6):
            iu, iv = self.world_to_grid(gx, gz)
            return not self._is_gable_edge_cell(int(round(iu)), int(round(iv)))
        return True

    def _is_gable_edge_cell(self, ix: int, iy: int) -> bool:
        t = self.type_id
        if t == 2:
            return False
        if t in (1, 5):
            if self.rot in (0, 4):
                return ix == 0 or ix == self.grid_w - 1
            return iy == 0 or iy == self.grid_h - 1
        if t == 6:
            if self.rot == 0:
                return ix == self.grid_w - 1
            if self.rot == 2:
                return iy == 0
            if self.rot == 4:
                return ix == 0
            if self.rot == 6:
                return iy == self.grid_h - 1
        return False

    def _sample_axis_slope(self, gx: float, gz: float, h0: float, ax: float, az: float) -> Tuple[int, float]:
        step = 0.25
        mask = 0
        dh = 0.0
        denom = 0.0
        px, pz = gx + ax * step, gz + az * step
        if self.contains_world(px, pz, True, 0.15):
            hp = self.height_at(px, pz, -0.15)
            if hp is not None:
                mask |= 1
                dh += (hp - h0)
                denom += step
        mx_p, mz_p = gx - ax * step, gz - az * step
        if self.contains_world(mx_p, mz_p, True, 0.15):
            hm = self.height_at(mx_p, mz_p, -0.15)
            if hm is not None:
                mask |= 2
                dh += (h0 - hm)
                denom += step
        if mask == 0 or denom <= 1e-6:
            return 0, 0.0
        return mask, dh / denom

    def _sample_inset_slope(
        self, gx: float, gz: float, perp_mask: int, px_ax: float, pz_ax: float,
        cur_mask: int, cur_ty: float, ax: float, az: float,
    ) -> Tuple[int, float]:
        if perp_mask == 1:
            shift = 1.0
        elif perp_mask == 2:
            shift = -1.0
        else:
            return cur_mask, cur_ty
        sx = gx + px_ax * shift
        sz = gz + pz_ax * shift
        iu, iv = self.world_to_grid(sx, sz)
        ix = int(round(iu))
        iy = int(round(iv))
        if self._is_gable_edge_cell(ix, iy):
            return cur_mask, cur_ty
        hs = self.height_at(sx, sz, -0.15)
        if hs is None:
            return cur_mask, cur_ty
        return self._sample_axis_slope(sx, sz, hs, ax, az)

    def slope_miter_y(self, gx: float, gz: float, mx: float, mz: float) -> float:
        if self.type_id == 7:
            return 0.0
        lu = math.hypot(self.ux_step[0], self.ux_step[1])
        lv = math.hypot(self.vy_step[0], self.vy_step[1])
        if lu < 1e-6 or lv < 1e-6:
            return 0.0
        ux, uz = self.ux_step[0] / lu, self.ux_step[1] / lu
        vx, vz = self.vy_step[0] / lv, self.vy_step[1] / lv

        h0 = self.height_at(gx, gz, -0.15)
        if h0 is None:
            return 0.0

        if (self.slope_axis_mask & 1) == 0:
            m_u, ty_u = self._sample_axis_slope(gx, gz, h0, ux, uz)
        else:
            m_u, ty_u = 3, 0.0
        if (self.slope_axis_mask & 2) == 0:
            m_v, ty_v = self._sample_axis_slope(gx, gz, h0, vx, vz)
        else:
            m_v, ty_v = 3, 0.0

        if m_u == 0 or m_v == 0:
            return 0.0

        if m_u != 3 and m_v != 3:
            m_u_new, ty_u = self._sample_inset_slope(gx, gz, m_v, vx, vz, m_u, ty_u, ux, uz)
            _, ty_v = self._sample_inset_slope(gx, gz, m_u_new, ux, uz, m_v, ty_v, vx, vz)
            au, av = abs(ty_u), abs(ty_v)
            if 0.0 < av <= au:
                ty_v = 0.0
            elif 0.0 < au <= av:
                ty_u = 0.0

        proj_u = mx * ux + mz * uz
        proj_v = mx * vx + mz * vz
        dy_u = proj_u * ty_u
        dy_v = proj_v * ty_v
        return dy_u if abs(dy_u) > abs(dy_v) else dy_v


    def _init_poly(self):
        self.cx = (self.p0[0] + self.p1[0]) * 0.5
        self.cz = (self.p0[1] + self.p1[1]) * 0.5
        self.N = int(self.p1[0] - self.p0[0])
        self.ang0 = self.rot * (math.pi * 0.25)
        if self.sides_res != 0:
            self.n_sides = int(self.sides_res)
        else:
            if self.N < 7:
                self.n_sides = 14
            else:
                self.n_sides = min(24, int(round((self.N - 6) * (5.0 / 6.0) + 14.0)))
        self.r_apoth = (self.N + self.ovh[0]) * 0.5
        self.r_vert = self.r_apoth / math.cos(math.pi / self.n_sides)
        self.peak_y = _profile_g(self.curve, self.handles, self.shift_c, float(self.N), float(self.N)) * self.height + self.base_z
        self.bbox = (self.cx - self.r_vert, self.cx + self.r_vert, self.cz - self.r_vert, self.cz + self.r_vert)

    def _poly_apothem(self, gx: float, gz: float) -> float:
        dx = gx - self.cx
        dz = gz - self.cz
        if dx * dx + dz * dz < 1e-12:
            return 0.0
        ang = math.atan2(dz, dx)
        rel = (ang - self.ang0) % (2.0 * math.pi)
        step = (2.0 * math.pi) / self.n_sides
        k = int(round(rel / step)) % self.n_sides
        theta = k * step + self.ang0
        return dx * math.cos(theta) + dz * math.sin(theta)



def _poly_area_2d(pts: List[Tuple[float, float]]) -> float:
    s = 0.0
    n = len(pts)
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        s += x0 * y1 - x1 * y0
    return 0.5 * s


def _collect_closed_rooms(lot) -> List[ClosedRoom2D]:
    rooms: List[ClosedRoom2D] = []
    for b in lot.blocks:
        if b.kind != 0 or not b.contours:
            continue
        c0 = b.contours[0]
        if len(c0.pts) < 3:
            continue
        if any(et in (1, 2) for et in c0.edge_tags):
            continue
        poly = [(float(p[1]), float(p[0])) for p in c0.pts]
        if _poly_area_2d(poly) < 0.0:
            poly.reverse()
        xs = [p[0] for p in poly]
        zs = [p[1] for p in poly]
        floor_y = float(b.floor_z)
        ceil_y = float(b.base_z) + float(lot.wall_height(b.level))
        rooms.append(ClosedRoom2D(
            block_id=b.id, level=b.level, floor_y=floor_y, ceil_y=ceil_y,
            poly=poly, xmin=min(xs), xmax=max(xs), zmin=min(zs), zmax=max(zs),
        ))
    return rooms


def _point_in_poly_2d(x: float, z: float, poly: List[Tuple[float, float]]) -> bool:
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, zi = poly[i]
        xj, zj = poly[j]
        if ((zi > z) != (zj > z)) and (x < (xj - xi) * (z - zi) / (zj - zi + 1e-18) + xi):
            inside = not inside
        j = i
    return inside


def _clip_poly_halfplane_3d(poly: List[Tuple[float, float, float]], a: float, b: float, c: float) -> Tuple[List[Tuple[float, float, float]], List[Tuple[float, float, float]]]:
    if len(poly) < 3:
        return [], []
    side_in: List[Tuple[float, float, float]] = []
    side_out: List[Tuple[float, float, float]] = []
    n = len(poly)
    for i in range(n):
        p0 = poly[i]
        p1 = poly[(i + 1) % n]
        d0 = a * p0[0] + b * p0[2] + c
        d1 = a * p1[0] + b * p1[2] + c
        in0 = d0 >= -1e-6
        in1 = d1 >= -1e-6
        if in0:
            side_in.append(p0)
        if not in0:
            side_out.append(p0)
        if in0 != in1:
            denom = d0 - d1
            t = d0 / denom if abs(denom) > 1e-12 else 0.5
            ip = (p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1]), p0[2] + t * (p1[2] - p0[2]))
            side_in.append(ip)
            side_out.append(ip)
    return (side_in if len(side_in) >= 3 else []), (side_out if len(side_out) >= 3 else [])


def _split_poly_by_room_2d(poly: List[Tuple[float, float, float]], room: ClosedRoom2D) -> Tuple[List[List[Tuple[float, float, float]]], List[List[Tuple[float, float, float]]]]:
    outside_acc: List[List[Tuple[float, float, float]]] = []
    curr = poly
    n = len(room.poly)
    is_convex = True
    for i in range(n):
        x0, z0 = room.poly[i]
        x1, z1 = room.poly[(i + 1) % n]
        x2, z2 = room.poly[(i + 2) % n]
        if (x1 - x0) * (z2 - z1) - (z1 - z0) * (x2 - x1) < -1e-5:
            is_convex = False
            break

    if is_convex:
        for i in range(n):
            x0, z0 = room.poly[i]
            x1, z1 = room.poly[(i + 1) % n]
            a = -(z1 - z0)
            b = (x1 - x0)
            c = -(a * x0 + b * z0)
            p_in, p_out = _clip_poly_halfplane_3d(curr, a, b, c)
            if p_out:
                outside_acc.append(p_out)
            if not p_in:
                curr = []
                break
            curr = p_in
        return ([curr] if curr else []), outside_acc

    pieces = [poly]
    for i in range(n):
        x0, z0 = room.poly[i]
        x1, z1 = room.poly[(i + 1) % n]
        a = -(z1 - z0)
        b = (x1 - x0)
        c = -(a * x0 + b * z0)
        next_pieces = []
        for pc in pieces:
            p_in, p_out = _clip_poly_halfplane_3d(pc, a, b, c)
            if p_in:
                next_pieces.append(p_in)
            if p_out:
                next_pieces.append(p_out)
        pieces = next_pieces
    ins, outs = [], []
    for pc in pieces:
        cx = sum(p[0] for p in pc) / len(pc)
        cz = sum(p[2] for p in pc) / len(pc)
        if _point_in_poly_2d(cx, cz, room.poly):
            ins.append(pc)
        else:
            outs.append(pc)
    return ins, outs


def _clip_poly_y(poly: List[Tuple[float, float, float]], y_plane: float, keep_above: bool) -> List[Tuple[float, float, float]]:
    if len(poly) < 3:
        return []
    out: List[Tuple[float, float, float]] = []
    n = len(poly)
    for i in range(n):
        p0 = poly[i]
        p1 = poly[(i + 1) % n]
        d0 = (p0[1] - y_plane) if keep_above else (y_plane - p0[1])
        d1 = (p1[1] - y_plane) if keep_above else (y_plane - p1[1])
        in0 = d0 >= -0.001
        in1 = d1 >= -0.001
        if in0:
            out.append(p0)
        if in0 != in1:
            denom = d0 - d1
            t = d0 / denom if abs(denom) > 1e-12 else 0.5
            out.append((p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1]), p0[2] + t * (p1[2] - p0[2])))
    return out if len(out) >= 3 else []


def _cut_poly_by_rooms(poly: List[Tuple[float, float, float]], rooms: List[ClosedRoom2D], roof_max_y: float) -> List[List[Tuple[float, float, float]]]:
    if not rooms:
        return [poly]
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    zs = [p[2] for p in poly]
    px0, px1 = min(xs), max(xs)
    py0, py1 = min(ys), max(ys)
    pz0, pz1 = min(zs), max(zs)

    active = [poly]
    for rm in rooms:
        if px1 <= rm.xmin + 1e-4 or px0 >= rm.xmax - 1e-4 or pz1 <= rm.zmin + 1e-4 or pz0 >= rm.zmax - 1e-4:
            continue
        if py1 <= rm.floor_y + 0.001 or py0 >= rm.ceil_y - 0.001:
            continue
        next_active: List[List[Tuple[float, float, float]]] = []
        for pc in active:
            ins, outs = _split_poly_by_room_2d(pc, rm)
            next_active.extend(outs)
            for ip in ins:
                below = _clip_poly_y(ip, rm.floor_y, keep_above=False)
                if below:
                    next_active.append(below)
                if roof_max_y - 0.15 >= rm.ceil_y:
                    above = _clip_poly_y(ip, rm.ceil_y, keep_above=True)
                    if above:
                        next_active.append(above)
        active = next_active
        if not active:
            break
    return active



def _tri_hidden_by_others(roof: PreparedRoof, others: List[PreparedRoof], pts_xz: List[Tuple[float, float]], center_xz: Tuple[float, float]) -> bool:
    if not others:
        return False
    cx, cz = center_xz
    for oth in others:
        if oth.id == roof.id:
            continue
        bx0, bx1, bz0, bz1 = oth.bbox
        if cx < bx0 - 0.1 or cx > bx1 + 0.1 or cz < bz0 - 0.1 or cz > bz1 + 0.1:
            continue
        if not oth.contains_world(cx, cz, True, 0.0):
            continue
        can_hide = oth.is_opaque or (not roof.is_opaque)
        if not can_hide:
            continue
        on_ovh = oth.is_on_overhang(cx, cz)
        c_below = 0
        c_copl = 0
        c_above = 0
        for gx, gz in pts_xz:
            hs = roof.height_at(gx, gz, -0.001)
            ho = oth.height_at(gx, gz, -0.001)
            if hs is None or ho is None:
                continue
            if hs > ho + 0.045:
                c_above += 1
            if hs <= ho + 0.15 and abs(hs - ho) <= 0.05:
                c_copl += 1
            elif (not on_ovh) and (hs + 0.001 <= ho):
                same_lvl = (roof.level == oth.level)
                if same_lvl or (oth.base_z <= hs and hs + roof.height < ho):
                    c_below += 1

        if c_below == 3:
            return True
        if c_below > 0 and (c_below + c_copl) == 3 and c_above == 0:
            return True
        if c_copl == 3:
            diff = oth.peak_y - roof.peak_y
            if abs(diff) <= 0.001:
                if (not roof.is_opaque and oth.is_opaque) or (roof.id < oth.id):
                    return True
            elif roof.peak_y < oth.peak_y:
                return True
    return False


def _edge_hidden_by_others_or_rooms(
    roof: PreparedRoof,
    others: List[PreparedRoof],
    rooms: List[ClosedRoom2D],
    pA: Tuple[float, float],
    pB: Tuple[float, float],
    y_mid: float,
) -> bool:
    mx = 0.5 * (pA[0] + pB[0])
    mz = 0.5 * (pA[1] + pB[1])

    for rm in rooms:
        if rm.xmin <= mx <= rm.xmax and rm.zmin <= mz <= rm.zmax:
            if rm.floor_y + 0.01 < y_mid < rm.ceil_y - 0.01:
                if _point_in_poly_2d(mx, mz, rm.poly):
                    return True

    ex = pB[0] - pA[0]
    ez = pB[1] - pA[1]
    ln = math.hypot(ex, ez)
    nx = (-ez / ln * 0.25) if ln > 1e-6 else 0.0
    nz = (ex / ln * 0.25) if ln > 1e-6 else 0.0

    for oth in others:
        if oth.id == roof.id:
            continue
        bx0, bx1, bz0, bz1 = oth.bbox
        if mx < bx0 - 0.15 or mx > bx1 + 0.15 or mz < bz0 - 0.15 or mz > bz1 + 0.15:
            continue
        if not oth.contains_world(mx, mz, True, 0.05):
            continue
        hA_s, hA_o = roof.height_at(pA[0], pA[1], -0.05), oth.height_at(pA[0], pA[1], -0.05)
        hB_s, hB_o = roof.height_at(pB[0], pB[1], -0.05), oth.height_at(pB[0], pB[1], -0.05)
        if hA_s is None or hA_o is None or hB_s is None or hB_o is None:
            continue
        same_lvl = (roof.level == oth.level)
        c_copl = 0
        c_below = 0
        for hs, ho in ((hA_s, hA_o), (hB_s, hB_o)):
            if abs(hs - ho) <= 0.05:
                c_copl += 1
            elif hs + 0.001 <= ho and (same_lvl or (oth.base_z <= hs and hs + roof.height < ho)):
                c_below += 1
        if c_below == 2 and oth.is_opaque and (not oth.is_on_overhang(mx, mz)):
            return True
        if c_copl == 2:
            if not oth.on_outer_border(mx, mz, 0.1):
                return True
            qx, qz = mx + nx, mz + nz
            if roof.contains_world(qx, qz, True, 0.001) != oth.contains_world(qx, qz, True, 0.001):
                return True
    return False



def _roof_atlas_uv(code: int, flags: int, u_loc: float, v_loc: float) -> Tuple[float, float]:
    if code == 100:
        return _ROOF_ATLAS_TRANSPARENT_UV
    col = code & 1
    row = code >> 1
    if flags & 2:
        u_loc, v_loc = v_loc, u_loc
    flip_v = (flags >> 2) & 1
    flip_u = ((flags >> 2) ^ flags) & 1
    if flip_v:
        v_loc = 1.0 - v_loc
    if flip_u:
        u_loc = 1.0 - u_loc
    u_a = max(0.0, min(1.0, u_loc))
    u_b = 1.0 - u_a
    v_a = max(0.0, min(1.0, v_loc))
    v_b = 1.0 - v_a
    out_u = col * 0.5 + u_b * _ROOF_ATLAS_U_PAD + u_a * _ROOF_ATLAS_U_SPAN
    out_v = row * 0.25 + v_b * _ROOF_ATLAS_V_PAD + v_a * _ROOF_ATLAS_V_SPAN
    return (out_u, out_v)


def _emit_poly_to_mesh(
    md: MeshData,
    poly: List[Tuple[float, float, float]],
    mat_key: tuple,
    flip: bool = False,
    uv_pts: Optional[List[Tuple[float, float]]] = None,
    atlas_uv_pts: Optional[List[Tuple[float, float]]] = None,
):
    if len(poly) < 3:
        return
    ordered = list(reversed(poly)) if flip else poly
    ordered_uv = (list(reversed(uv_pts)) if flip else uv_pts) if uv_pts is not None else None
    ordered_auv = (list(reversed(atlas_uv_pts)) if flip else atlas_uv_pts) if atlas_uv_pts is not None else None
    pts = [ts4_to_bl(p[0], p[1], p[2]) for p in ordered]
    p0 = pts[0]
    nx_s = ny_s = nz_s = 0.0
    for k_f in range(1, len(pts) - 1):
        ux1, uy1, uz1 = pts[k_f][0] - p0[0], pts[k_f][1] - p0[1], pts[k_f][2] - p0[2]
        ux2, uy2, uz2 = pts[k_f + 1][0] - p0[0], pts[k_f + 1][1] - p0[1], pts[k_f + 1][2] - p0[2]
        nx_s += uy1 * uz2 - uz1 * uy2
        ny_s += uz1 * ux2 - ux1 * uz2
        nz_s += ux1 * uy2 - uy1 * ux2
    if nx_s * nx_s + ny_s * ny_s + nz_s * nz_s <= 1e-16:
        return
    prev_faces = len(md.faces)
    md.add_face(pts, uv_pts=ordered_uv, mat_key=mat_key)
    if ordered_auv is not None:
        if len(md.atlas_uvs) < prev_faces:
            for f in md.faces[:prev_faces]:
                md.atlas_uvs.append([_ROOF_ATLAS_TRANSPARENT_UV] * len(f))
        md.atlas_uvs.append(list(ordered_auv))
    elif md.atlas_uvs:
        md.atlas_uvs.append([_ROOF_ATLAS_TRANSPARENT_UV] * len(pts))


def _compute_roof_poly_uvs(
    roof: PreparedRoof,
    poly: List[Tuple[float, float, float]],
    u_hat: Optional[Tuple[float, float]] = None,
    v_hat: Optional[Tuple[float, float]] = None,
    v_slope_scale: Optional[float] = None,
    base_y_ref: Optional[float] = None,
    v_override: Optional[List[float]] = None,
) -> List[Tuple[float, float]]:
    n_pts = len(poly)
    if n_pts < 3:
        return [(0.0, 0.0)] * n_pts

    if u_hat is not None and v_hat is not None:
        ux, uz = u_hat
        vx, vz = v_hat
        vs = v_slope_scale if v_slope_scale is not None else 1.0
        cx, cz = roof.cx, roof.cz
        if v_override is not None and len(v_override) == n_pts:
            return [
                (
                    (p[0] - cx) * ux + (p[2] - cz) * uz,
                    _ROOF_UV_V_FLIP - float(v_override[i]),
                )
                for i, p in enumerate(poly)
            ]
        return [
            (
                (p[0] - cx) * ux + (p[2] - cz) * uz,
                _ROOF_UV_V_FLIP - ((p[0] - cx) * vx + (p[2] - cz) * vz) * vs,
            )
            for p in poly
        ]

    cx_g = sum(roof.world_to_grid(p[0], p[2])[0] for p in poly) / float(n_pts)
    cy_g = sum(roof.world_to_grid(p[0], p[2])[1] for p in poly) / float(n_pts)
    x0, y0, x1, y1, w_prof, diag_scale, _diag_flag = roof.uv_slope_params(cx_g, cy_g)
    dx = x1 - x0
    dy = y1 - y0
    d_len = math.hypot(dx, dy)
    if d_len < 1e-6:
        return [(0.0, 0.0)] * n_pts
    vx, vy = dx / d_len, dy / d_len
    ux, uy = -vy, vx
    out: List[Tuple[float, float]] = []
    for p in poly:
        gx_p, gy_p = roof.world_to_grid(p[0], p[2])
        rx = gx_p - x0
        ry = gy_p - y0
        u_raw = (rx * ux + ry * uy) * diag_scale
        s_along = rx * vx + ry * vy
        arc_s = roof.sample_arc_lut(w_prof - s_along + _ROOF_ARC_LUT_PAD)
        v_raw = _ROOF_UV_V_FLIP - arc_s
        out.append((u_raw * _ROOF_UV_HALF, v_raw * _ROOF_UV_HALF))
    return out


def _build_grid_roof_surfaces(
    roof: PreparedRoof,
    others: List[PreparedRoof],
    rooms: List[ClosedRoom2D],
    md: MeshData,
):
    mat_key = roof.roof_mat_key
    bot_mat_key = roof.roof_mat_key if roof.is_transparent else ("roof_underside",)
    gw, gh = roof.grid_w, roof.grid_h
    roof_max_y = roof.peak_y + ROOF_SLAB_THICK

    w_xz = [[roof.grid_to_world(ix, iy) for iy in range(gh)] for ix in range(gw)]
    w_y = [[float(roof.grid[ix, iy]) * roof.height + roof.base_z for iy in range(gh)] for ix in range(gw)]

    for ix in range(gw - 1):
        for iy in range(gh - 1):
            p00 = (w_xz[ix][iy][0], w_y[ix][iy], w_xz[ix][iy][1])
            p10 = (w_xz[ix + 1][iy][0], w_y[ix + 1][iy], w_xz[ix + 1][iy][1])
            p11 = (w_xz[ix + 1][iy + 1][0], w_y[ix + 1][iy + 1], w_xz[ix + 1][iy + 1][1])
            p01 = (w_xz[ix][iy + 1][0], w_y[ix][iy + 1], w_xz[ix][iy + 1][1])

            parity = ((ix - roof.ovh[0]) + (iy - roof.ovh[3])) & 1
            if parity == 0:
                tris = (
                    ((p00, p01, p11), ((ix, iy), (ix, iy + 1), (ix + 1, iy + 1))),
                    ((p00, p11, p10), ((ix, iy), (ix + 1, iy + 1), (ix + 1, iy))),
                )
            else:
                tris = (
                    ((p00, p01, p10), ((ix, iy), (ix, iy + 1), (ix + 1, iy))),
                    ((p10, p01, p11), ((ix + 1, iy), (ix, iy + 1), (ix + 1, iy + 1))),
                )
            for tri, gcoords in tris:
                pts_xz = [(tri[0][0], tri[0][2]), (tri[1][0], tri[1][2]), (tri[2][0], tri[2][2])]
                c_xz = ((pts_xz[0][0] + pts_xz[1][0] + pts_xz[2][0]) / 3.0, (pts_xz[0][1] + pts_xz[1][1] + pts_xz[2][1]) / 3.0)
                if _tri_hidden_by_others(roof, others, pts_xz, c_xz):
                    continue
                c_r = sum(1 for gx_v, gy_v in gcoords if roof._is_ridge_node(gx_v, gy_v))
                c_h = sum(1 for gx_v, gy_v in gcoords if roof._is_hip_node(gx_v, gy_v))
                cg_x = (gcoords[0][0] + gcoords[1][0] + gcoords[2][0]) / 3.0
                cg_y = (gcoords[0][1] + gcoords[1][1] + gcoords[2][1]) / 3.0
                px0, py0, px1, py1 = roof.uv_slope_params(cg_x, cg_y)[:4]
                pdx = px0 - px1
                pdy = py0 - py1
                bit1 = 2 if abs(pdy) < abs(pdx) else 0
                bit2 = 4 if ((pdx if bit1 else pdy) > 0.0) else 0
                t_flags = (parity & 1) | bit1 | bit2
                if c_r < c_h:
                    tri_code = 1 if c_h > 1 else 0
                elif c_r == 0:
                    tri_code = 100
                else:
                    tri_code = 3 if c_h != 0 else 2
                if tri_code in (0, 3):
                    t_flags ^= 1

                tri_top = [(p[0], p[1] + ROOF_SLAB_THICK, p[2]) for p in tri]
                tri_bot = list(tri)
                for pc in _cut_poly_by_rooms(tri_top, rooms, roof_max_y):
                    uv_pc = _compute_roof_poly_uvs(roof, pc, base_y_ref=roof.base_z + ROOF_SLAB_THICK)
                    if tri_code == 100:
                        auv_pc = [_ROOF_ATLAS_TRANSPARENT_UV] * len(pc)
                    else:
                        auv_pc = [
                            _roof_atlas_uv(
                                tri_code,
                                t_flags,
                                roof.world_to_grid(pt[0], pt[2])[0] - float(ix),
                                roof.world_to_grid(pt[0], pt[2])[1] - float(iy),
                            )
                            for pt in pc
                        ]
                    _emit_poly_to_mesh(md, pc, mat_key, flip=False, uv_pts=uv_pc, atlas_uv_pts=auv_pc)
                for pc in _cut_poly_by_rooms(tri_bot, rooms, roof_max_y):
                    uv_pc = _compute_roof_poly_uvs(roof, pc, base_y_ref=roof.base_z)
                    _emit_poly_to_mesh(md, pc, bot_mat_key, flip=True, uv_pts=uv_pc, atlas_uv_pts=[_ROOF_ATLAS_TRANSPARENT_UV] * len(pc))


def _build_poly_roof_surfaces(
    roof: PreparedRoof,
    others: List[PreparedRoof],
    rooms: List[ClosedRoom2D],
    md: MeshData,
):
    mat_key = roof.roof_mat_key
    bot_mat_key = roof.roof_mat_key if roof.is_transparent else ("roof_underside",)
    n = roof.n_sides
    step_ang = (2.0 * math.pi) / n
    n_rings = max(2, int(round(roof.r_apoth * 2.0)))
    roof_max_y = roof.peak_y + ROOF_SLAB_THICK

    ring_pts: List[List[Tuple[float, float, float]]] = []
    ring_d: List[float] = []
    ring_y: List[float] = []
    for r_i in range(n_rings + 1):
        d_ap = roof.r_apoth * (float(r_i) / float(n_rings))
        r_v = d_ap / math.cos(math.pi / n)
        u = float(roof.N) - 2.0 * d_ap
        y = _profile_g(roof.curve, roof.handles, roof.shift_c, u, float(roof.N)) * roof.height + roof.base_z
        ring_d.append(d_ap)
        ring_y.append(y)
        pts = []
        for k in range(n):
            a = roof.ang0 + (k + 0.5) * step_ang
            pts.append((roof.cx + r_v * math.cos(a), y, roof.cz + r_v * math.sin(a)))
        ring_pts.append(pts)

    ring_s: List[float] = [0.0] * (n_rings + 1)
    for r_i in range(n_rings - 1, -1, -1):
        ds = math.hypot(ring_d[r_i + 1] - ring_d[r_i], ring_y[r_i] - ring_y[r_i + 1])
        ring_s[r_i] = ring_s[r_i + 1] + ds

    def _poly_arc_s_override(pc_pts: List[Tuple[float, float, float]], v_hat_s: Tuple[float, float]) -> List[float]:
        vx, vz = v_hat_s
        out_s: List[float] = []
        for p in pc_pts:
            d_p = (p[0] - roof.cx) * (-vx) + (p[2] - roof.cz) * (-vz)
            if d_p <= ring_d[0]:
                out_s.append(ring_s[0])
            elif d_p >= ring_d[-1]:
                out_s.append(ring_s[-1])
            else:
                f_idx = (d_p / max(1e-6, roof.r_apoth)) * float(n_rings)
                i0 = max(0, min(n_rings - 1, int(math.floor(f_idx))))
                frac = f_idx - i0
                out_s.append(ring_s[i0] + (ring_s[i0 + 1] - ring_s[i0]) * frac)
        return out_s

    avg_slope = roof.height / max(0.5, roof.r_apoth)
    v_slope_scale = math.hypot(1.0, avg_slope)
    apex = (roof.cx, roof.peak_y, roof.cz)
    for k in range(n):
        kn = (k + 1) % n
        a_mid = roof.ang0 + (k + 1.0) * step_ang
        v_hat = (-math.cos(a_mid), -math.sin(a_mid))
        u_hat = (-math.sin(a_mid), math.cos(a_mid))
        tri_a = [apex, ring_pts[1][kn], ring_pts[1][k]]
        pts_xz = [(tri_a[0][0], tri_a[0][2]), (tri_a[1][0], tri_a[1][2]), (tri_a[2][0], tri_a[2][2])]
        c_xz = ((pts_xz[0][0] + pts_xz[1][0] + pts_xz[2][0]) / 3.0, (pts_xz[0][1] + pts_xz[1][1] + pts_xz[2][1]) / 3.0)
        if not _tri_hidden_by_others(roof, others, pts_xz, c_xz):
            for pc in _cut_poly_by_rooms([(p[0], p[1] + ROOF_SLAB_THICK, p[2]) for p in tri_a], rooms, roof_max_y):
                uv_pc = _compute_roof_poly_uvs(roof, pc, u_hat=u_hat, v_hat=v_hat, v_slope_scale=v_slope_scale, v_override=_poly_arc_s_override(pc, v_hat))
                _emit_poly_to_mesh(md, pc, mat_key, flip=False, uv_pts=uv_pc)
            for pc in _cut_poly_by_rooms(tri_a, rooms, roof_max_y):
                uv_pc = _compute_roof_poly_uvs(roof, pc, u_hat=u_hat, v_hat=v_hat, v_slope_scale=v_slope_scale, v_override=_poly_arc_s_override(pc, v_hat))
                _emit_poly_to_mesh(md, pc, bot_mat_key, flip=True, uv_pts=uv_pc)
        for r_i in range(1, n_rings):
            p0 = ring_pts[r_i][k]
            p1 = ring_pts[r_i][kn]
            p2 = ring_pts[r_i + 1][kn]
            p3 = ring_pts[r_i + 1][k]
            for tri in ([p0, p1, p2], [p0, p2, p3]):
                pts_xz = [(tri[0][0], tri[0][2]), (tri[1][0], tri[1][2]), (tri[2][0], tri[2][2])]
                c_xz = ((pts_xz[0][0] + pts_xz[1][0] + pts_xz[2][0]) / 3.0, (pts_xz[0][1] + pts_xz[1][1] + pts_xz[2][1]) / 3.0)
                if _tri_hidden_by_others(roof, others, pts_xz, c_xz):
                    continue
                for pc in _cut_poly_by_rooms([(p[0], p[1] + ROOF_SLAB_THICK, p[2]) for p in tri], rooms, roof_max_y):
                    uv_pc = _compute_roof_poly_uvs(roof, pc, u_hat=u_hat, v_hat=v_hat, v_slope_scale=v_slope_scale, v_override=_poly_arc_s_override(pc, v_hat))
                    _emit_poly_to_mesh(md, pc, mat_key, flip=False, uv_pts=uv_pc)
                for pc in _cut_poly_by_rooms(tri, rooms, roof_max_y):
                    uv_pc = _compute_roof_poly_uvs(roof, pc, u_hat=u_hat, v_hat=v_hat, v_slope_scale=v_slope_scale, v_override=_poly_arc_s_override(pc, v_hat))
                    _emit_poly_to_mesh(md, pc, bot_mat_key, flip=True, uv_pts=uv_pc)


def _outer_contour_ring_3d(roof: PreparedRoof) -> List[Tuple[float, float, float]]:
    pts_xz: List[Tuple[float, float]] = []
    if roof.type_id == 7:
        n = roof.n_sides
        step_ang = (2.0 * math.pi) / n
        for k in range(n):
            a = roof.ang0 + (k + 0.5) * step_ang
            pts_xz.append((roof.cx + roof.r_vert * math.cos(a), roof.cz + roof.r_vert * math.sin(a)))
    else:
        gw, gh = roof.grid_w, roof.grid_h
        for ix in range(gw - 1):
            pts_xz.append(roof.grid_to_world(ix, 0))
        for iy in range(gh - 1):
            pts_xz.append(roof.grid_to_world(gw - 1, iy))
        for ix in range(gw - 1, 0, -1):
            pts_xz.append(roof.grid_to_world(ix, gh - 1))
        for iy in range(gh - 1, 0, -1):
            pts_xz.append(roof.grid_to_world(0, iy))

    ring: List[Tuple[float, float, float]] = []
    for gx, gz in pts_xz:
        y = roof.height_at(gx, gz, _TRIM_HEIGHT_SAMPLE_EPS)
        if y is None:
            y = roof.base_z
        ring.append((gx, y, gz))
    return ring


def _clip_segment_by_rooms_3d(
    pA: Tuple[float, float, float],
    pB: Tuple[float, float, float],
    rooms: List[ClosedRoom2D],
) -> List[Tuple[Tuple[float, float, float], Tuple[float, float, float]]]:
    if not rooms:
        return [(pA, pB)]

    x0, y0, z0 = pA
    x1, y1, z1 = pB
    dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
    sxmin, sxmax = (x0, x1) if x0 <= x1 else (x1, x0)
    szmin, szmax = (z0, z1) if z0 <= z1 else (z1, z0)
    symin = min(y0, y1) + ROOF_SLAB_THICK * 0.5
    symax = max(y0, y1) + ROOF_SLAB_THICK * 0.5

    ts = [0.0, 1.0]
    cand_rooms: List[ClosedRoom2D] = []
    for rm in rooms:
        if sxmax < rm.xmin - 1e-4 or sxmin > rm.xmax + 1e-4 or szmax < rm.zmin - 1e-4 or szmin > rm.zmax + 1e-4:
            continue
        if symax <= rm.floor_y + 0.005 or symin >= rm.ceil_y - 0.005:
            continue
        cand_rooms.append(rm)
        poly = rm.poly
        n = len(poly)
        for i in range(n):
            ax, az = poly[i]
            bx, bz = poly[(i + 1) % n]
            ex, ez = bx - ax, bz - az
            denom = dx * ez - dz * ex
            if abs(denom) > 1e-9:
                t = ((ax - x0) * ez - (az - z0) * ex) / denom
                u = ((ax - x0) * dz - (az - z0) * dx) / denom
                if 1e-5 < t < 1.0 - 1e-5 and -1e-4 <= u <= 1.0 + 1e-4:
                    ts.append(t)
        if abs(dy) > 1e-6:
            for yp in (rm.floor_y - ROOF_SLAB_THICK * 0.5, rm.ceil_y - ROOF_SLAB_THICK * 0.5):
                t = (yp - y0) / dy
                if 1e-5 < t < 1.0 - 1e-5:
                    ts.append(t)

    if not cand_rooms:
        return [(pA, pB)]

    ts.sort()
    uniq_ts = [ts[0]]
    for t in ts[1:]:
        if t - uniq_ts[-1] > 1e-4:
            uniq_ts.append(t)

    visible: List[Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = []
    for i in range(len(uniq_ts) - 1):
        t0, t1 = uniq_ts[i], uniq_ts[i + 1]
        tm = 0.5 * (t0 + t1)
        mx = x0 + tm * dx
        my = y0 + tm * dy + ROOF_SLAB_THICK * 0.5
        mz = z0 + tm * dz
        inside_any = False
        for rm in cand_rooms:
            if rm.floor_y + 0.005 < my < rm.ceil_y - 0.005:
                if _point_in_poly_2d(mx, mz, rm.poly):
                    inside_any = True
                    break
        if not inside_any:
            q0 = (x0 + t0 * dx, y0 + t0 * dy, z0 + t0 * dz)
            q1 = (x0 + t1 * dx, y0 + t1 * dy, z0 + t1 * dz)
            if visible and abs(visible[-1][1][0] - q0[0]) < 1e-4 and abs(visible[-1][1][1] - q0[1]) < 1e-4 and abs(visible[-1][1][2] - q0[2]) < 1e-4:
                visible[-1] = (visible[-1][0], q1)
            else:
                visible.append((q0, q1))
    return visible


def _pts_close_3d(a: Tuple[float, float, float], b: Tuple[float, float, float], eps: float = 1e-3) -> bool:
    return abs(a[0] - b[0]) < eps and abs(a[1] - b[1]) < eps and abs(a[2] - b[2]) < eps


def _clip_segment_by_others_3d(
    roof: PreparedRoof,
    pA: Tuple[float, float, float],
    pB: Tuple[float, float, float],
    others: List[PreparedRoof],
) -> List[Tuple[Tuple[float, float, float], Tuple[float, float, float]]]:
    if not others:
        return [(pA, pB)]

    x0, y0, z0 = pA
    x1, y1, z1 = pB
    dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
    sxmin, sxmax = (x0, x1) if x0 <= x1 else (x1, x0)
    szmin, szmax = (z0, z1) if z0 <= z1 else (z1, z0)

    cands = [
        o for o in others
        if o.id != roof.id and o.is_opaque
        and sxmax >= o.bbox[0] - 0.05 and sxmin <= o.bbox[1] + 0.05
        and szmax >= o.bbox[2] - 0.05 and szmin <= o.bbox[3] + 0.05
    ]
    if not cands:
        return [(pA, pB)]

    def _hidden_at(t: float) -> bool:
        gx = x0 + t * dx
        gy = y0 + t * dy
        gz = z0 + t * dz
        for oth in cands:
            if not oth.contains_world(gx, gz, True, 0.0):
                continue
            if oth.is_on_overhang(gx, gz):
                continue
            ho = oth.height_at(gx, gz, -0.01)
            if ho is not None and gy + 0.002 <= ho:
                if roof.level == oth.level or (oth.base_z <= gy and gy + roof.height < ho):
                    return True
        return False

    n_steps = 8
    ts = [i / float(n_steps) for i in range(n_steps + 1)]
    vis_flags = [not _hidden_at(t) for t in ts]
    if all(vis_flags):
        return [(pA, pB)]
    if not any(vis_flags):
        return []

    cuts = [0.0, 1.0]
    for i in range(n_steps):
        if vis_flags[i] != vis_flags[i + 1]:
            lo, hi = ts[i], ts[i + 1]
            v_lo = vis_flags[i]
            for _ in range(7):
                mid = 0.5 * (lo + hi)
                if (not _hidden_at(mid)) == v_lo:
                    lo = mid
                else:
                    hi = mid
            cuts.append(0.5 * (lo + hi))

    cuts.sort()
    out: List[Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = []
    for i in range(len(cuts) - 1):
        t0, t1 = cuts[i], cuts[i + 1]
        if t1 - t0 < 1e-4:
            continue
        if not _hidden_at(0.5 * (t0 + t1)):
            q0 = (x0 + t0 * dx, y0 + t0 * dy, z0 + t0 * dz)
            q1 = (x0 + t1 * dx, y0 + t1 * dy, z0 + t1 * dz)
            if out and _pts_close_3d(out[-1][1], q0, 1e-4):
                out[-1] = (out[-1][0], q1)
            else:
                out.append((q0, q1))
    return out


def _point_in_tri_closed_2d(
    px: float,
    pz: float,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    eps: float = 1e-5,
) -> bool:
    d1 = (px - p1[0]) * (p0[1] - p1[1]) - (p0[0] - p1[0]) * (pz - p1[1])
    d2 = (px - p2[0]) * (p1[1] - p2[1]) - (p1[0] - p2[0]) * (pz - p2[1])
    d3 = (px - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (pz - p0[1])
    has_neg = (d1 < -eps) or (d2 < -eps) or (d3 < -eps)
    has_pos = (d1 > eps) or (d2 > eps) or (d3 > eps)
    return not (has_neg and has_pos)


def _index_closed_rooms_by_level(rooms: List[ClosedRoom2D]) -> Dict[int, List[ClosedRoom2D]]:
    by_lvl: Dict[int, List[ClosedRoom2D]] = {}
    for rm in rooms:
        by_lvl.setdefault(rm.level, []).append(rm)
    return by_lvl


def _collect_all_blocks_by_level(lot) -> Dict[int, List[ClosedRoom2D]]:
    by_lvl: Dict[int, List[ClosedRoom2D]] = {}
    if lot is None:
        return by_lvl
    for b in lot.blocks:
        if b.kind != 0 or not b.contours:
            continue
        c0 = b.contours[0]
        if len(c0.pts) < 3:
            continue
        poly = [(float(p[1]), float(p[0])) for p in c0.pts]
        if _poly_area_2d(poly) < 0.0:
            poly.reverse()
        xs = [p[0] for p in poly]
        zs = [p[1] for p in poly]
        floor_y = float(b.floor_z)
        ceil_y = float(b.base_z) + float(lot.wall_height(b.level))
        by_lvl.setdefault(b.level, []).append(ClosedRoom2D(
            block_id=b.id, level=b.level, floor_y=floor_y, ceil_y=ceil_y,
            poly=poly, xmin=min(xs), xmax=max(xs), zmin=min(zs), zmax=max(zs),
        ))
    return by_lvl


def _has_closed_room_quarters(
    gx: float,
    gz: float,
    lvl: int,
    rooms_by_lvl: Dict[int, List[ClosedRoom2D]],
) -> bool:
    lvl_rooms = rooms_by_lvl.get(lvl)
    if not lvl_rooms:
        return False
    ix_r = int(round(gx))
    iz_r = int(round(gz))
    xs = (ix_r - 1, ix_r) if abs(gx - ix_r) < _TRIM_QUARTER_EPS else (int(math.floor(gx)),)
    zs = (iz_r - 1, iz_r) if abs(gz - iz_r) < _TRIM_QUARTER_EPS else (int(math.floor(gz)),)
    for cx in xs:
        for cz in zs:
            fx, fz = float(cx), float(cz)
            for q in range(4):
                p0, p1, p2 = _quarter_tri(fx, fz, q)
                if not _point_in_tri_closed_2d(gx, gz, p0, p1, p2, eps=_TRIM_QUARTER_EPS):
                    continue
                qcx, qcz = _quarter_centroid(fx, fz, q)
                for rm in lvl_rooms:
                    if rm.xmin <= qcx <= rm.xmax and rm.zmin <= qcz <= rm.zmax:
                        if _point_in_poly_2d(qcx, qcz, rm.poly):
                            return True
    return False


def _level_bounds(lot) -> List[Tuple[float, int]]:
    lvls = set(range(-2, 5))
    if lot is not None:
        lvls.update(lot.wall_heights.keys())
        for b in lot.blocks:
            lvls.add(b.level)
        for r in lot.roofs:
            pt_min = r.get("geom", {}).get("pt_min")
            if pt_min:
                lvls.add(int(pt_min[2]))
    min_l = min(lvls) - 1
    max_l = max(lvls) + 1
    bounds = [(float(lot.level_z(k)), k) for k in range(min_l, max_l + 1)]
    bounds.sort(key=lambda t: t[0])
    return bounds


def _level_at_height(
    y: float,
    lvl_bounds: List[Tuple[float, int]],
    gx: Optional[float] = None,
    gz: Optional[float] = None,
    lot=None,
    blocks_by_lvl: Optional[Dict[int, List[ClosedRoom2D]]] = None,
) -> int:
    y_q = y + _TRIM_LEVEL_HEIGHT_BIAS
    if lot is not None and blocks_by_lvl is not None and gx is not None and gz is not None:
        cx, cz = int(round(gx)), int(round(gz))
        f0 = _block_max_floor_at_cell(cx, cz, 0, blocks_by_lvl)
        if f0 is None:
            f0 = float(lot.terrain_z_at_bl(float(gz), float(gx)))
        if y_q + 0.001 <= f0:
            init_lvl = -1 if int(lot.min_level) < 0 else 0
            entries: List[Tuple[float, int]] = [(f0, init_lvl)]
            for lv in range(-1, int(lot.min_level) - 1, -1):
                fv = _block_max_floor_at_cell(cx, cz, lv, blocks_by_lvl)
                if fv is None:
                    fv = _block_max_ceil_at_cell(cx, cz, lv - 1, blocks_by_lvl)
                if fv is not None:
                    entries.append((fv, lv))
        else:
            entries = [(f0, 0)]
            for lv in range(1, int(lot.max_level) + 1):
                fv = _block_max_floor_at_cell(cx, cz, lv, blocks_by_lvl)
                if fv is None:
                    fv = _block_max_ceil_at_cell(cx, cz, lv - 1, blocks_by_lvl)
                if fv is not None:
                    entries.append((fv, lv))
        entries.sort(key=lambda t: t[0])
        chosen = entries[0][1]
        for fy, k in entries:
            if fy <= y_q:
                chosen = k
            else:
                break
        return chosen
    chosen = lvl_bounds[0][1]
    for lz, k in lvl_bounds:
        if lz <= y_q:
            chosen = k
        else:
            break
    return chosen


def _block_max_floor_at_cell(
    cx: int,
    cz: int,
    lvl: int,
    blocks_by_lvl: Dict[int, List[ClosedRoom2D]],
    use_ceil: bool = False,
) -> Optional[float]:
    lvl_blocks = blocks_by_lvl.get(lvl)
    if not lvl_blocks:
        return None
    best: Optional[float] = None
    fx, fz = float(cx), float(cz)
    for tx in (cx - 1, cx):
        for tz in (cz - 1, cz):
            ftx, ftz = float(tx), float(tz)
            for q in range(4):
                p0, p1, p2 = _quarter_tri(ftx, ftz, q)
                if not _point_in_tri_closed_2d(fx, fz, p0, p1, p2, eps=_TRIM_QUARTER_EPS):
                    continue
                qcx, qcz = _quarter_centroid(ftx, ftz, q)
                for blk in lvl_blocks:
                    if blk.xmin <= qcx <= blk.xmax and blk.zmin <= qcz <= blk.zmax:
                        if _point_in_poly_2d(qcx, qcz, blk.poly):
                            val = blk.ceil_y if use_ceil else blk.floor_y
                            if best is None or val > best:
                                best = val
    return best


def _block_max_ceil_at_cell(
    cx: int,
    cz: int,
    lvl: int,
    blocks_by_lvl: Dict[int, List[ClosedRoom2D]],
) -> Optional[float]:
    return _block_max_floor_at_cell(cx, cz, lvl, blocks_by_lvl, use_ceil=True)


def _floor_height_at_level(
    lot,
    gx: float,
    gz: float,
    lvl: int,
    blocks_by_lvl: Dict[int, List[ClosedRoom2D]],
) -> float:
    max_x = int(lot.H) if lot is not None else 0
    max_z = int(lot.W) if lot is not None else 0
    if lot is not None:
        if gx < 0.0 or gx > float(max_x) or gz < 0.0 or gz > float(max_z):
            return _TRIM_FLT_NEG_MAX
        if lvl < int(lot.min_level) or lvl > int(lot.max_level):
            return _TRIM_FLT_NEG_MAX

    rx = int(round(gx))
    rz = int(round(gz))
    if abs(float(rx) - gx) <= _TRIM_CELL_INT_EPS:
        x0 = x1 = rx
    else:
        x0 = int(math.floor(gx))
        x1 = x0 + 1
    if abs(float(rz) - gz) <= _TRIM_CELL_INT_EPS:
        z0 = z1 = rz
    else:
        z0 = int(math.floor(gz))
        z1 = z0 + 1

    lvl_h = float(lot.wall_height(lvl - 1)) if (lot is not None and lvl >= 1) else 0.0

    best = _TRIM_FLT_NEG_MAX
    for cx in range(x0, x1 + 1):
        for cz in range(z0, z1 + 1):
            if lot is not None and (cx < 0 or cx > max_x or cz < 0 or cz > max_z):
                h = 0.0
            else:
                hv = _block_max_floor_at_cell(cx, cz, lvl, blocks_by_lvl)
                if hv is not None:
                    h = hv
                elif lvl < 1:
                    h = float(lot.terrain_z_at_bl(float(cx), float(cz))) if lot is not None else 0.0
                else:
                    hv_below = _block_max_floor_at_cell(cx, cz, lvl - 1, blocks_by_lvl)
                    if hv_below is not None:
                        h = lvl_h + hv_below
                    else:
                        nb_best = _TRIM_FLT_NEG_MAX
                        for dx, dz in _TRIM_NEIGHBORS_8:
                            nx, nz = cx + dx, cz + dz
                            nv = _block_max_floor_at_cell(nx, nz, lvl, blocks_by_lvl)
                            if nv is not None:
                                if nv >= nb_best:
                                    nb_best = nv
                            else:
                                nv_below = _block_max_floor_at_cell(nx, nz, lvl - 1, blocks_by_lvl)
                                if nv_below is not None:
                                    cand = lvl_h + nv_below
                                    if cand > nb_best:
                                        nb_best = cand
                        h = 0.0 if nb_best == _TRIM_FLT_NEG_MAX else nb_best
            if h >= best:
                best = h
    return best if best != _TRIM_FLT_NEG_MAX else 0.0


def _roof_trim_edge_flag(
    roof: PreparedRoof,
    others: List[PreparedRoof],
    pA: Tuple[float, float, float],
    pB: Tuple[float, float, float],
    lot=None,
    rooms_by_lvl: Optional[Dict[int, List[ClosedRoom2D]]] = None,
    blocks_by_lvl: Optional[Dict[int, List[ClosedRoom2D]]] = None,
    lvl_bounds: Optional[List[Tuple[float, int]]] = None,
) -> Tuple[int, float]:
    y_mid = 0.5 * (pA[1] + pB[1]) + ROOF_SLAB_THICK * 0.5
    if _edge_hidden_by_others_or_rooms(roof, others, [], (pA[0], pA[2]), (pB[0], pB[2]), y_mid):
        return 1, _TRIM_FLT_NEG_MAX
    flag = 0
    if roof.trim_cat is not None and (roof.trim_cat.flags & 4) != 0:
        if (not roof.is_continuous_trim_point(pA[0], pA[2])) and (not roof.is_continuous_trim_point(pB[0], pB[2])):
            flag = 2

    if not rooms_by_lvl or lot is None or not lvl_bounds:
        return flag, _TRIM_FLT_NEG_MAX

    pts = (pA, pB)
    y_end = []
    lvls = [[0, 0], [0, 0]]  # lvls[j][i]: j=0 (-0.25), j=1 (+0.25); i=0 (pA), i=1 (pB)
    for i in range(2):
        px, py, pz = pts[i]
        hv = roof.height_at(px, pz, _TRIM_HEIGHT_EPS)
        yi = hv if hv is not None else py
        y_end.append(yi)
        for j, off in enumerate(_TRIM_ROOM_Y_OFFS):
            lvls[j][i] = _level_at_height(yi + off, lvl_bounds, gx=px, gz=pz, lot=lot, blocks_by_lvl=blocks_by_lvl)

    same0 = lvls[0][0] == lvls[1][0]
    same1 = lvls[0][1] == lvls[1][1]
    all_same = same0 and same1 and (lvls[0][0] == lvls[0][1])

    def _sample_lvls_at(tx: float, tz: float) -> Tuple[int, int]:
        hv = roof.height_at(tx, tz, _TRIM_HEIGHT_EPS)
        if hv is None:
            hv = 0.5 * (y_end[0] + y_end[1])
        return (
            _level_at_height(hv + _TRIM_ROOM_Y_OFFS[0], lvl_bounds, gx=tx, gz=tz, lot=lot, blocks_by_lvl=blocks_by_lvl),
            _level_at_height(hv + _TRIM_ROOM_Y_OFFS[1], lvl_bounds, gx=tx, gz=tz, lot=lot, blocks_by_lvl=blocks_by_lvl),
        )

    if all_same:
        lvl_e = lvls[0][0]
        h0 = _has_closed_room_quarters(pA[0], pA[2], lvl_e, rooms_by_lvl)
        h1 = _has_closed_room_quarters(pB[0], pB[2], lvl_e, rooms_by_lvl)
        mx = 0.5 * (pA[0] + pB[0])
        mz = 0.5 * (pA[2] + pB[2])
        ml0, ml1 = _sample_lvls_at(mx, mz)
        if ml0 == ml1:
            hm = _has_closed_room_quarters(mx, mz, ml0, rooms_by_lvl)
            if (not h0 or not h1) and not hm:
                if h0 == h1:
                    return flag, _TRIM_FLT_NEG_MAX
                p25x = pA[0] * 0.75 + pB[0] * 0.25
                p25z = pA[2] * 0.75 + pB[2] * 0.25
                l25_0, l25_1 = _sample_lvls_at(p25x, p25z)
                if l25_0 == l25_1:
                    h25 = _has_closed_room_quarters(p25x, p25z, l25_0, rooms_by_lvl)
                    p75x = pA[0] * 0.25 + pB[0] * 0.75
                    p75z = pA[2] * 0.25 + pB[2] * 0.75
                    l75_0, l75_1 = _sample_lvls_at(p75x, p75z)
                    if l75_0 == l75_1:
                        h75 = _has_closed_room_quarters(p75x, p75z, l75_0, rooms_by_lvl)
                        if (not h25) and (not h75):
                            return flag, _TRIM_FLT_NEG_MAX
        return 1, _TRIM_FLT_NEG_MAX

    hits = [[False, False], [False, False]]
    hit_cnt = 0
    for i in range(2):
        px, _, pz = pts[i]
        for j in range(2):
            hit = _has_closed_room_quarters(px, pz, lvls[j][i], rooms_by_lvl)
            hits[j][i] = hit
            if hit:
                hit_cnt += 1

    if hit_cnt == 4:
        return 1, _TRIM_FLT_NEG_MAX
    if hit_cnt == 0:
        return flag, _TRIM_FLT_NEG_MAX

    peak_band = roof.peak_y + ROOF_SLAB_THICK
    for i in range(2):
        if hits[0][i] and not hits[1][i]:
            yt = y_end[i] + 0.25
            if peak_band - _TRIM_BASE_BAND_LO < yt < peak_band + _TRIM_BASE_BAND_HI:
                return 1, _TRIM_FLT_NEG_MAX

    lower_only = (hits[0][0] and not hits[1][0]) or (hits[0][1] and not hits[1][1])
    upper_only = (hits[1][0] and not hits[0][0]) or (hits[1][1] and not hits[0][1])
    cut_from_top = upper_only and not lower_only
    flag |= 0x18 if cut_from_top else 0x08

    side_idx = 1 if cut_from_top else 0
    cut_found = False
    cut_y = 0.0
    for t in _TRIM_SAMPLE_TS:
        sx = pA[0] * (1.0 - t) + pB[0] * t
        sz = pA[2] * (1.0 - t) + pB[2] * t
        s_lvls = _sample_lvls_at(sx, sz)
        s_lvl = s_lvls[side_idx]
        if _has_closed_room_quarters(sx, sz, s_lvl, rooms_by_lvl):
            hy = _floor_height_at_level(
                lot, sx, sz, s_lvl,
                blocks_by_lvl if blocks_by_lvl is not None else rooms_by_lvl,
            )
            if not cut_found:
                cut_found = True
                cut_y = hy
            elif cut_from_top:
                if hy < cut_y:
                    cut_y = hy
            else:
                if hy > cut_y:
                    cut_y = hy

    if cut_found:
        return flag, cut_y
    return 1, _TRIM_FLT_NEG_MAX


def _build_roof_trim_and_rim(
    roof: PreparedRoof,
    others: List[PreparedRoof],
    rooms: List[ClosedRoom2D],
    trim_md: MeshData,
    lot=None,
    rooms_by_lvl: Optional[Dict[int, List[ClosedRoom2D]]] = None,
    blocks_by_lvl: Optional[Dict[int, List[ClosedRoom2D]]] = None,
    lvl_bounds: Optional[List[Tuple[float, int]]] = None,
):
    ring = _outer_contour_ring_3d(roof)
    n_ring = len(ring)
    if n_ring < 3:
        return

    prof = roof.trim_profile if roof.trim_profile is not None else [(0.0, ROOF_SLAB_THICK), (0.0, 0.0)]
    prof_vs = roof.trim_prof_vs if (roof.trim_profile is not None and roof.trim_prof_vs is not None) else [0.0, 1.0]
    prof_modes = roof.trim_prof_modes if (roof.trim_profile is not None and roof.trim_prof_modes is not None) else [0.0] * len(prof)
    mat_key = roof.trim_mat_key if roof.trim_profile is not None else roof.roof_mat_key
    t_mat_info = roof.trim_mat_info if roof.trim_profile is not None else roof.mat_info
    t_su, t_sv = (1.0, 1.0)
    t_uv_mode = 0
    if t_mat_info is not None:
        du, dv = t_mat_info.diffuse_uv_scale
        if abs(du) > 1e-6:
            t_su = float(du)
        if abs(dv) > 1e-6:
            t_sv = float(dv)
        t_uv_mode = int(getattr(t_mat_info, "uv_mode", 0))
    has_ext_width = any(abs(px) > 1e-5 for px, _ in prof)
    prof_min_y = min(fy for _, fy in prof)
    prof_max_y = max(fy for _, fy in prof)

    vis_segs: List[Tuple[Tuple[float, float, float], Tuple[float, float, float], int, float]] = []
    for i in range(n_ring):
        pA = ring[i]
        pB = ring[(i + 1) % n_ring]
        if math.hypot(pB[0] - pA[0], pB[2] - pA[2]) < 1e-5:
            continue
        flag, cut_y = _roof_trim_edge_flag(
            roof, others, pA, pB,
            lot=lot, rooms_by_lvl=rooms_by_lvl, blocks_by_lvl=blocks_by_lvl, lvl_bounds=lvl_bounds,
        )
        if flag & 1:
            continue
        if (flag & 0x18) == 0x18 and min(pA[1], pB[1]) >= cut_y - 0.01:
            continue
        if (flag & 0x18) == 0x08 and max(pA[1], pB[1]) + ROOF_SLAB_THICK <= cut_y + 0.01:
            continue
        for s0, s1 in _clip_segment_by_others_3d(roof, pA, pB, others):
            for c0, c1 in _clip_segment_by_rooms_3d(s0, s1, rooms):
                seg_flag, seg_cut_y = flag, cut_y
                cut_m = seg_flag & 0x18
                if cut_m == 0x08 and seg_cut_y <= min(c0[1], c1[1]) + prof_min_y + 1e-4:
                    seg_flag &= ~0x18
                    seg_cut_y = _TRIM_FLT_NEG_MAX
                elif cut_m == 0x18 and seg_cut_y >= max(c0[1], c1[1]) + prof_max_y - 1e-4:
                    seg_flag &= ~0x18
                    seg_cut_y = _TRIM_FLT_NEG_MAX
                vis_segs.append((c0, c1, seg_flag, seg_cut_y))

    if not vis_segs:
        return

    cut_y_eps = 0.001
    chains: List[Tuple[List[Tuple[float, float, float]], int, float]] = []
    for s0, s1, flag, cut_y in vis_segs:
        if (
            chains
            and _pts_close_3d(chains[-1][0][-1], s0)
            and chains[-1][1] == flag
            and abs(chains[-1][2] - cut_y) <= cut_y_eps
        ):
            chains[-1][0].append(s1)
        else:
            chains.append(([s0, s1], flag, cut_y))

    if (
        len(chains) >= 2
        and _pts_close_3d(chains[-1][0][-1], chains[0][0][0])
        and chains[-1][1] == chains[0][1]
        and abs(chains[-1][2] - chains[0][2]) <= cut_y_eps
    ):
        chains[0] = (chains[-1][0][:-1] + chains[0][0], chains[0][1], chains[0][2])
        chains.pop()

    for pts, chain_flag, chain_cut_y in chains:
        if len(pts) < 2:
            continue
        is_closed = len(pts) >= 4 and _pts_close_3d(pts[0], pts[-1])
        if is_closed:
            pts = pts[:-1]
        k_pts = len(pts)
        if k_pts < 2:
            continue

        if chain_flag & 2:
            chain_prof = [(min(fx, _TRIM_PUSHED_X_CLAMP), fy) for fx, fy in prof]
            chain_has_ext_width = any(abs(px) > 1e-5 for px, _ in chain_prof)
        else:
            chain_prof = prof
            chain_has_ext_width = has_ext_width

        cut_mode = chain_flag & 0x18

        miters: List[Tuple[float, float, float]] = []
        for idx in range(k_pts):
            p_cur = pts[idx]
            if idx == 0 and not is_closed:
                p_nxt = pts[1]
                tx1, tz1 = p_nxt[0] - p_cur[0], p_nxt[2] - p_cur[2]
                l1 = math.hypot(tx1, tz1)
                if l1 > 1e-6:
                    tx1 /= l1
                    tz1 /= l1
                tx0, tz0 = tx1, tz1
            elif idx == k_pts - 1 and not is_closed:
                p_prv = pts[idx - 1]
                tx0, tz0 = p_cur[0] - p_prv[0], p_cur[2] - p_prv[2]
                l0 = math.hypot(tx0, tz0)
                if l0 > 1e-6:
                    tx0 /= l0
                    tz0 /= l0
                tx1, tz1 = tx0, tz0
            else:
                p_prv = pts[(idx - 1) % k_pts]
                p_nxt = pts[(idx + 1) % k_pts]
                tx0, tz0 = p_cur[0] - p_prv[0], p_cur[2] - p_prv[2]
                l0 = math.hypot(tx0, tz0)
                if l0 > 1e-6:
                    tx0 /= l0
                    tz0 /= l0
                tx1, tz1 = p_nxt[0] - p_cur[0], p_nxt[2] - p_cur[2]
                l1 = math.hypot(tx1, tz1)
                if l1 > 1e-6:
                    tx1 /= l1
                    tz1 /= l1
            denom = max(1.0 + tx0 * tx1 + tz0 * tz1, 0.1)
            ax = (tx0 + tx1) / denom
            az = (tz0 + tz1) / denom
            mx, mz = az, -ax
            my = roof.slope_miter_y(p_cur[0], p_cur[2], mx, mz)
            miters.append((mx, my, mz))

        def _apply_cut_y(py_val: float) -> float:
            if cut_mode == 0x08:
                return max(py_val, chain_cut_y)
            if cut_mode == 0x18:
                return min(py_val, chain_cut_y)
            return py_val

        rings: List[List[Tuple[float, float, float]]] = []
        for idx in range(k_pts):
            px, py, pz = pts[idx]
            mx, my, mz = miters[idx]
            rings.append([
                (px + mx * fx, _apply_cut_y(py + my * fx + fy), pz + mz * fx)
                for fx, fy in chain_prof
            ])

        def _emit_strip(
            rA: List[Tuple[float, float, float]],
            rB: List[Tuple[float, float, float]],
            u0: float,
            u1: float,
        ):
            for j in range(len(chain_prof) - 1):
                a_same = _pts_close_3d(rA[j], rA[j + 1], 1e-6)
                b_same = _pts_close_3d(rB[j], rB[j + 1], 1e-6)
                if a_same and b_same:
                    continue
                if _pts_close_3d(rA[j], rB[j], 1e-6) and _pts_close_3d(rA[j + 1], rB[j + 1], 1e-6):
                    continue
                m0 = prof_modes[j] if j < len(prof_modes) else 0.0
                m1 = prof_modes[j + 1] if (j + 1) < len(prof_modes) else 0.0
                v0 = prof_vs[j] if j < len(prof_vs) else 0.0
                v1 = prof_vs[j + 1] if (j + 1) < len(prof_vs) else 1.0
                if a_same:
                    poly = [rA[j], rB[j], rB[j + 1]]
                elif b_same:
                    poly = [rA[j], rB[j], rA[j + 1]]
                else:
                    poly = [rA[j], rB[j], rB[j + 1], rA[j + 1]]
                if t_uv_mode in (1, 2) and (m0 > 0.5 or m1 > 0.5):
                    off = 64.0 if t_uv_mode == 2 else 0.0
                    uv_q = [((qp[0] + off) * t_su, (qp[2] + off) * t_sv) for qp in poly]
                else:
                    bv0 = (1.0 - v0) * t_sv
                    bv1 = (1.0 - v1) * t_sv
                    if a_same:
                        uv_q = [(u0 * t_su, bv0), (u1 * t_su, bv0), (u1 * t_su, bv1)]
                    elif b_same:
                        uv_q = [(u0 * t_su, bv0), (u1 * t_su, bv0), (u0 * t_su, bv1)]
                    else:
                        uv_q = [(u0 * t_su, bv0), (u1 * t_su, bv0), (u1 * t_su, bv1), (u0 * t_su, bv1)]
                _emit_poly_to_mesh(trim_md, poly, mat_key, flip=False, uv_pts=uv_q)

        us = [0.0]
        for idx in range(1, k_pts):
            ds = math.hypot(pts[idx][0] - pts[idx - 1][0], pts[idx][2] - pts[idx - 1][2])
            us.append(us[-1] + ds)

        if not is_closed and chain_has_ext_width:
            p0x, p0y, p0z = pts[0]
            cap0 = [(p0x, _apply_cut_y(p0y + fy), p0z) for _, fy in chain_prof]
            _emit_strip(cap0, rings[0], 0.0, 0.0)

        n_segs = k_pts if is_closed else (k_pts - 1)
        for idx in range(n_segs):
            nxt = (idx + 1) % k_pts
            u0 = us[idx]
            u1 = (us[-1] + math.hypot(pts[0][0] - pts[-1][0], pts[0][2] - pts[-1][2])) if (is_closed and idx == k_pts - 1) else us[nxt]
            _emit_strip(rings[idx], rings[nxt], u0, u1)

        if not is_closed and chain_has_ext_width:
            p1x, p1y, p1z = pts[-1]
            cap1 = [(p1x, _apply_cut_y(p1y + fy), p1z) for _, fy in chain_prof]
            _emit_strip(rings[-1], cap1, us[-1], us[-1])


def _collect_gable_wall_runs(roof: PreparedRoof) -> List[List[Tuple[int, int]]]:
    if roof.type_id not in (1, 5, 6):
        return []
    ov = roof.ovh
    gw, gh = roof.grid_w, roof.grid_h
    ix0, ix1 = ov[0], gw - 1 - ov[2]
    iy0, iy1 = ov[3], gh - 1 - ov[1]
    rot = roof.rot

    runs: List[List[Tuple[int, int]]] = []
    if roof.type_id == 1:
        if rot in (0, 4):
            runs.append([(ix0, iy) for iy in range(iy0, iy1 + 1)])
            runs.append([(ix1, iy) for iy in range(iy0, iy1 + 1)])
        else:
            runs.append([(ix, iy0) for ix in range(ix0, ix1 + 1)])
            runs.append([(ix, iy1) for ix in range(ix0, ix1 + 1)])
    elif roof.type_id == 5:
        if rot in (0, 4):
            runs.append([(ix0, iy) for iy in range(iy0, iy1 + 1)])
            runs.append([(ix1, iy) for iy in range(iy0, iy1 + 1)])
            ridge_iy = iy0 if rot == 0 else iy1
            runs.append([(ix, ridge_iy) for ix in range(ix0, ix1 + 1)])
        else:
            runs.append([(ix, iy0) for ix in range(ix0, ix1 + 1)])
            runs.append([(ix, iy1) for ix in range(ix0, ix1 + 1)])
            ridge_ix = ix0 if rot == 2 else ix1
            runs.append([(ridge_ix, iy) for iy in range(iy0, iy1 + 1)])
    elif roof.type_id == 6:
        if rot == 0:
            runs.append([(ix1, iy) for iy in range(iy0, iy1 + 1)])
        elif rot == 4:
            runs.append([(ix0, iy) for iy in range(iy0, iy1 + 1)])
        elif rot == 6:
            runs.append([(ix, iy1) for ix in range(ix0, ix1 + 1)])
        elif rot == 2:
            runs.append([(ix, iy0) for ix in range(ix0, ix1 + 1)])
    return runs


def _build_gable_walls_for_level(
    lot,
    level: int,
    level_roofs: List[PreparedRoof],
    all_roofs: List[PreparedRoof],
    rooms: List[ClosedRoom2D],
    wall_md: MeshData,
    cut_openings: bool = True,
):
    from collections import defaultdict
    from .boxes import _miter_offset
    from .openings import (
        build_wall_panel_with_cutouts,
        collect_openings_for_level,
        project_cutouts_to_wall_panel,
    )

    openings_lvl = collect_openings_for_level(lot, level) if cut_openings else []

    seg_map: Dict[Tuple[Tuple[int, int], Tuple[int, int]], dict] = {}

    def _qpt(pt: Tuple[float, float]) -> Tuple[int, int]:
        return (int(round(pt[0] * 4.0)), int(round(pt[1] * 4.0)))

    for r in level_roofs:
        if r.type_id not in (1, 5, 6):
            continue
        half_t = WALL_HALF_THICK - (1 + (r.rot // 2)) * (1.0 / 256.0)

        for run in _collect_gable_wall_runs(r):
            i = 0
            n_run = len(run)
            while i < n_run - 1:
                j = min(i + 2, n_run - 1)
                sub = run[i : j + 1]
                i = j

                pts_xz = [r.grid_to_world(*g) for g in sub]
                ys_top = [max(r.base_z, float(r.grid[g[0], g[1]]) * r.height + r.base_z) for g in sub]
                if max(ys_top) <= r.base_z + 0.01:
                    continue
                pA, pB = pts_xz[0], pts_xz[-1]

                kA, kB = _qpt(pA), _qpt(pB)
                if kA == kB:
                    continue
                if kA > kB:
                    kA, kB = kB, kA
                    pts_xz = list(reversed(pts_xz))
                    ys_top = list(reversed(ys_top))
                ek = (kA, kB)
                if ek not in seg_map:
                    gkey = r.raw.get("gable_key", (0, 0, 0))
                    seg_map[ek] = {
                        "pts_xz": pts_xz,
                        "ys_top": list(ys_top),
                        "base_z": r.base_z,
                        "half_t": half_t,
                        "roof_max_y": r.peak_y + ROOF_SLAB_THICK,
                        "gable_inst": int(gkey[2]) if gkey and len(gkey) >= 3 else 0,
                    }
                else:
                    rec = seg_map[ek]
                    if len(rec["ys_top"]) == len(ys_top):
                        rec["ys_top"] = [max(a, b) for a, b in zip(rec["ys_top"], ys_top)]
                    rec["base_z"] = min(rec["base_z"], r.base_z)
                    rec["half_t"] = min(rec["half_t"], half_t)
                    rec["roof_max_y"] = max(rec["roof_max_y"], r.peak_y + ROOF_SLAB_THICK)
                    if not rec["gable_inst"]:
                        gkey = r.raw.get("gable_key", (0, 0, 0))
                        rec["gable_inst"] = int(gkey[2]) if gkey and len(gkey) >= 3 else 0

    if not seg_map:
        return

    segs = list(seg_map.values())
    node_dirs: Dict[Tuple[int, int], List[Tuple[int, Tuple[float, float], float]]] = defaultdict(list)

    def _bl_node_key(x_bl: float, y_bl: float) -> Tuple[int, int]:
        return (int(round(x_bl * 4.0)), int(round(y_bl * 4.0)))

    for w in getattr(lot, "walls", ()):
        if w.level != level:
            continue
        ax, ay = float(w.a[0]), float(w.a[1])
        bx, by = float(w.b[0]), float(w.b[1])
        dx, dy = bx - ax, by - ay
        ln = math.hypot(dx, dy)
        if ln < 1e-6:
            continue
        ux, uy = dx / ln, dy / ln
        node_dirs[_bl_node_key(ax, ay)].append((-1, (ux, uy), float("inf")))
        node_dirs[_bl_node_key(bx, by)].append((-1, (-ux, -uy), float("inf")))

    for idx, rec in enumerate(segs):
        pA, pB = rec["pts_xz"][0], rec["pts_xz"][-1]
        bz_r = rec["base_z"]
        ys_r = [max(bz_r, y - WALL_TOP_DROP) for y in rec["ys_top"]]
        ax, ay = pA[1], pA[0]
        bx, by = pB[1], pB[0]
        dx, dy = bx - ax, by - ay
        ln = math.hypot(dx, dy)
        if ln < 1e-6:
            continue
        ux, uy = dx / ln, dy / ln
        node_dirs[_bl_node_key(ax, ay)].append((idx, (ux, uy), float(ys_r[0])))
        node_dirs[_bl_node_key(bx, by)].append((idx, (-ux, -uy), float(ys_r[-1])))

    mat_key = ("roof_walls",)
    catalogs = getattr(lot, "catalogs", None)
    gable_cache: Dict[Tuple[int, int], Tuple[tuple, float, float]] = {}

    def _gable_mat(inst: int, h_m: float) -> Tuple[tuple, float, float, float]:
        tag = cwal_tag_for_height(h_m)
        ck = (int(inst), int(tag))
        if ck not in gable_cache:
            info = catalogs.get_cwal_material(int(inst), tag) if (catalogs is not None and inst) else None
            if info is not None:
                gable_cache[ck] = (s4_mat_key(info, mat_key), float(info.diffuse_uv_scale[0]), float(info.diffuse_uv_scale[1]))
            else:
                gable_cache[ck] = (mat_key, 1.0, 1.0)
        mk_g, su_g, sv_g = gable_cache[ck]
        return mk_g, su_g, sv_g, float(tag)

    for idx, rec in enumerate(segs):
        pts_xz = rec["pts_xz"]
        base_z = rec["base_z"]
        ys_top = [max(base_z, y - WALL_TOP_DROP) for y in rec["ys_top"]]
        half_t = rec["half_t"]
        roof_max_y = rec["roof_max_y"]

        pA, pB = pts_xz[0], pts_xz[-1]
        ax, ay = pA[1], pA[0]
        bx, by = pB[1], pB[0]
        dx, dy = bx - ax, by - ay
        ln = math.hypot(dx, dy)
        if ln < 1e-6:
            continue
        ux, uy = dx / ln, dy / ln
        nx_l, ny_l = -uy, ux

        kA_bl = _bl_node_key(ax, ay)
        kB_bl = _bl_node_key(bx, by)
        raw_a = [(i_s, d, h_o) for i_s, d, h_o in node_dirs[kA_bl] if i_s != idx]
        raw_b = [(i_s, d, h_o) for i_s, d, h_o in node_dirs[kB_bl] if i_s != idx]
        has_col_a = any((d[0] * ux + d[1] * uy) < -0.999 and h_o + 0.01 >= ys_top[0] for _, d, h_o in raw_a)
        has_col_b = any((d[0] * ux + d[1] * uy) > 0.999 and h_o + 0.01 >= ys_top[-1] for _, d, h_o in raw_b)
        others_a = [d for _, d, h_o in raw_a if (not has_col_a or h_o + 0.01 >= ys_top[0])]
        others_b = [d for _, d, h_o in raw_b if (not has_col_b or h_o + 0.01 >= ys_top[-1])]

        p_al = _miter_offset(ax, ay, ux, uy, nx_l, ny_l, others_a, half_t, +1)
        p_ar = _miter_offset(ax, ay, ux, uy, nx_l, ny_l, others_a, half_t, -1)
        p_br = _miter_offset(bx, by, -ux, -uy, -nx_l, -ny_l, others_b, half_t, +1)
        p_bl = _miter_offset(bx, by, -ux, -uy, -nx_l, -ny_l, others_b, half_t, -1)

        center_poly = [(pA[0], base_z, pA[1]), (pB[0], base_z, pB[1])] + [
            (pt[0], hv, pt[1]) for pt, hv in zip(reversed(pts_xz), reversed(ys_top))
        ]
        mx_c = 0.5 * (pA[0] + pB[0])
        mz_c = 0.5 * (pA[1] + pB[1])
        my_c = 0.5 * (base_z + max(ys_top))
        in_room = False
        for rm in rooms:
            if rm.xmin + 0.02 < mx_c < rm.xmax - 0.02 and rm.zmin + 0.02 < mz_c < rm.zmax - 0.02:
                if rm.floor_y + 0.01 < my_c < rm.ceil_y - 0.01:
                    if _point_in_poly_2d(mx_c, mz_c, rm.poly):
                        in_room = True
                        break
        def _emit_gable_face(
            pts3: Sequence[Tuple[float, float, float]],
            f_mat: tuple = mat_key,
            f_uv_fn=None,
        ):
            clean: List[Tuple[float, float, float]] = []
            for pt in pts3:
                if not clean or (
                    abs(pt[0] - clean[-1][0]) > 1e-5
                    or abs(pt[1] - clean[-1][1]) > 1e-5
                    or abs(pt[2] - clean[-1][2]) > 1e-5
                ):
                    clean.append(pt)
            if len(clean) >= 2 and (
                abs(clean[0][0] - clean[-1][0]) <= 1e-5
                and abs(clean[0][1] - clean[-1][1]) <= 1e-5
                and abs(clean[0][2] - clean[-1][2]) <= 1e-5
            ):
                clean.pop()
            if len(clean) < 3:
                return
            ax0, ay0, az0 = clean[0]
            nx_s = ny_s = nz_s = 0.0
            for k_f in range(1, len(clean) - 1):
                ux1, uy1, uz1 = clean[k_f][0] - ax0, clean[k_f][1] - ay0, clean[k_f][2] - az0
                ux2, uy2, uz2 = clean[k_f + 1][0] - ax0, clean[k_f + 1][1] - ay0, clean[k_f + 1][2] - az0
                nx_s += uy1 * uz2 - uz1 * uy2
                ny_s += uz1 * ux2 - ux1 * uz2
                nz_s += ux1 * uy2 - uy1 * ux2
            if nx_s * nx_s + ny_s * ny_s + nz_s * nz_s <= 1e-12:
                return
            uvs_g = [f_uv_fn(pt) for pt in clean] if f_uv_fn is not None else None
            wall_md.add_face(clean, uv_pts=uvs_g, mat_key=f_mat)

        mk_g, su_g, sv_g, tag_h_g = _gable_mat(rec.get("gable_inst", 0), max(ys_top) - base_z)
        u_a_g = ax * ux + ay * uy
        u_b_g = bx * ux + by * uy
        u_span_g = (u_b_g - u_a_g) if abs(u_b_g - u_a_g) > 1e-6 else 1.0
        u_l_at_b_g, u_l_at_a_g = cwal_edge_u_range(bx, by, ax, ay)
        u_r_at_a_g, u_r_at_b_g = cwal_edge_u_range(ax, ay, bx, by)

        def _gable_pt_uv_l(pt: Tuple[float, float, float]) -> Tuple[float, float]:
            t = ((pt[0] * ux + pt[1] * uy) - u_a_g) / u_span_g
            return wall_uv(u_l_at_a_g + t * (u_l_at_b_g - u_l_at_a_g), pt[2], base_z, tag_h_g, su_g, sv_g)

        def _gable_pt_uv_r(pt: Tuple[float, float, float]) -> Tuple[float, float]:
            t = ((pt[0] * ux + pt[1] * uy) - u_a_g) / u_span_g
            return wall_uv(u_r_at_a_g + t * (u_r_at_b_g - u_r_at_a_g), pt[2], base_z, tag_h_g, su_g, sv_g)

        if in_room:
            clipped_center = _cut_poly_by_rooms(center_poly, rooms, roof_max_y)
            if not clipped_center:
                continue
            for pc in clipped_center:
                pc_l = [ts4_to_bl(p[0] + ny_l * half_t, p[1], p[2] + nx_l * half_t) for p in pc]
                pc_r = [ts4_to_bl(p[0] - ny_l * half_t, p[1], p[2] - nx_l * half_t) for p in reversed(pc)]
                _emit_gable_face(pc_l, mk_g, _gable_pt_uv_l)
                _emit_gable_face(pc_r, mk_g, _gable_pt_uv_r)
            continue

        cap_a_flag = (not others_a) and (ys_top[0] > base_z + 0.01)
        cap_b_flag = (not others_b) and (ys_top[-1] > base_z + 0.01)
        if openings_lvl:
            holes_uv = project_cutouts_to_wall_panel(
                openings_lvl,
                ax, ay, bx, by,
                base_z, base_z, ys_top[0], ys_top[-1],
                is_curved_chord=False,
            )
            if holes_uv:
                if len(pts_xz) == 3 and abs(ys_top[1] - 0.5 * (ys_top[0] + ys_top[2])) > 1e-4:
                    p_ml = (0.5 * (p_al[0] + p_bl[0]), 0.5 * (p_al[1] + p_bl[1]))
                    p_mr = (0.5 * (p_ar[0] + p_br[0]), 0.5 * (p_ar[1] + p_br[1]))
                    amx, amy = 0.5 * (ax + bx), 0.5 * (ay + by)
                    sub_defs = (
                        (p_al, p_ar, p_ml, p_mr, ax, ay, amx, amy, ys_top[0], ys_top[1], cap_a_flag, False, u_a_g, u_l_at_a_g, 0.5 * (u_l_at_a_g + u_l_at_b_g), u_r_at_a_g, 0.5 * (u_r_at_a_g + u_r_at_b_g)),
                        (p_ml, p_mr, p_bl, p_br, amx, amy, bx, by, ys_top[1], ys_top[2], False, cap_b_flag, 0.5 * (u_a_g + u_b_g), 0.5 * (u_l_at_a_g + u_l_at_b_g), u_l_at_b_g, 0.5 * (u_r_at_a_g + u_r_at_b_g), u_r_at_b_g),
                    )
                    total_applied = 0
                    for qal, qar, qbl, qbr, qax, qay, qbx, qby, h0, h1, ca_f, cb_f, ua_s, ul0, ul1, ur0, ur1 in sub_defs:
                        qholes = project_cutouts_to_wall_panel(
                            openings_lvl, qax, qay, qbx, qby,
                            base_z, base_z, h0, h1, is_curved_chord=False,
                        )
                        sp_s = 0.5 * u_span_g
                        total_applied += build_wall_panel_with_cutouts(
                            wall_md,
                            qal, qar, qbl, qbr,
                            base_z, base_z, h0, h1,
                            holes_uv=qholes or [],
                            mat_key=mat_key,
                            cap_a=ca_f,
                            cap_b=cb_f,
                            draw_top=False,
                            draw_bot=False,
                            mat_left=mk_g,
                            mat_right=mk_g,
                            uv_left_fn=lambda u, z, bz=base_z, th=tag_h_g, su=su_g, sv=sv_g, ua=ua_s, sp=sp_s, u0=ul0, u1=ul1: wall_uv(
                                u0 + ((u - ua) / sp) * (u1 - u0), z, bz, th, su, sv
                            ),
                            uv_right_fn=lambda u, z, bz=base_z, th=tag_h_g, su=su_g, sv=sv_g, ua=ua_s, sp=sp_s, u0=ur0, u1=ur1: wall_uv(
                                u0 + ((u - ua) / sp) * (u1 - u0), z, bz, th, su, sv
                            ),
                            u_world_offset=ua_s,
                            axis_a=(qax, qay),
                            axis_b=(qbx, qby),
                        )
                    if total_applied > 0:
                        continue
                applied = build_wall_panel_with_cutouts(
                    wall_md,
                    p_al, p_ar, p_bl, p_br,
                    base_z, base_z, ys_top[0], ys_top[-1],
                    holes_uv=holes_uv,
                    mat_key=mat_key,
                    cap_a=cap_a_flag,
                    cap_b=cap_b_flag,
                    draw_top=False,
                    draw_bot=False,
                    mat_left=mk_g,
                    mat_right=mk_g,
                    uv_left_fn=lambda u, z, bz=base_z, th=tag_h_g, su=su_g, sv=sv_g, ua=u_a_g, sp=u_span_g, u0=u_l_at_a_g, u1=u_l_at_b_g: wall_uv(
                        u0 + ((u - ua) / sp) * (u1 - u0), z, bz, th, su, sv
                    ),
                    uv_right_fn=lambda u, z, bz=base_z, th=tag_h_g, su=su_g, sv=sv_g, ua=u_a_g, sp=u_span_g, u0=u_r_at_a_g, u1=u_r_at_b_g: wall_uv(
                        u0 + ((u - ua) / sp) * (u1 - u0), z, bz, th, su, sv
                    ),
                    u_world_offset=u_a_g,
                    axis_a=(ax, ay),
                    axis_b=(bx, by),
                )
                if applied > 0:
                    continue

        n_top = len(pts_xz)
        l_tops: List[Tuple[float, float, float]] = []
        r_tops: List[Tuple[float, float, float]] = []
        for k_i in range(n_top):
            t_f = float(k_i) / float(n_top - 1) if n_top > 1 else 0.0
            lx = p_al[0] + t_f * (p_bl[0] - p_al[0])
            ly = p_al[1] + t_f * (p_bl[1] - p_al[1])
            rx = p_ar[0] + t_f * (p_br[0] - p_ar[0])
            ry = p_ar[1] + t_f * (p_br[1] - p_ar[1])
            hz = ys_top[k_i]
            l_tops.append((lx, ly, hz))
            r_tops.append((rx, ry, hz))

        _emit_gable_face(
            [(p_bl[0], p_bl[1], base_z), (p_al[0], p_al[1], base_z)] + l_tops,
            mk_g, _gable_pt_uv_l,
        )
        _emit_gable_face(
            [(p_ar[0], p_ar[1], base_z), (p_br[0], p_br[1], base_z)] + list(reversed(r_tops)),
            mk_g, _gable_pt_uv_r,
        )
        if cap_a_flag:
            _emit_gable_face(
                [(p_al[0], p_al[1], base_z), (p_ar[0], p_ar[1], base_z), r_tops[0], l_tops[0]]
            )
        if cap_b_flag:
            _emit_gable_face(
                [(p_br[0], p_br[1], base_z), (p_bl[0], p_bl[1], base_z), l_tops[-1], r_tops[-1]]
            )



def build_roofs(lot, cut_openings: bool = True) -> Dict[int, Tuple[MeshData, MeshData, MeshData]]:
    if not lot.roofs:
        return {}

    prepared = [PreparedRoof(lot, r) for r in lot.roofs]
    prepared = [r for r in prepared if r.valid]
    if not prepared:
        return {}

    rooms = _collect_closed_rooms(lot)
    rooms_by_lvl = _index_closed_rooms_by_level(rooms)
    blocks_by_lvl = _collect_all_blocks_by_level(lot)
    lvl_bounds = _level_bounds(lot)
    by_level: Dict[int, Tuple[MeshData, MeshData, MeshData]] = {}
    roofs_by_lvl: Dict[int, List[PreparedRoof]] = {}

    for r in prepared:
        lvl = r.level
        if lvl not in by_level:
            by_level[lvl] = (
                MeshData(name=f"L{lvl}_roofs", level=lvl, category="roofs"),
                MeshData(name=f"L{lvl}_roof_trims", level=lvl, category="roof_trims"),
                MeshData(name=f"L{lvl}_roof_walls", level=lvl, category="roof_walls"),
            )
            roofs_by_lvl[lvl] = []
        roofs_by_lvl[lvl].append(r)
        roofs_md, trims_md, _walls_md = by_level[lvl]

        bx0, bx1, bz0, bz1 = r.bbox
        others = [
            o for o in prepared
            if o.id != r.id
            and o.bbox[1] >= bx0 - 0.15 and o.bbox[0] <= bx1 + 0.15
            and o.bbox[3] >= bz0 - 0.15 and o.bbox[2] <= bz1 + 0.15
        ]

        if r.type_id == 7:
            _build_poly_roof_surfaces(r, others, rooms, roofs_md)
        else:
            _build_grid_roof_surfaces(r, others, rooms, roofs_md)

        _build_roof_trim_and_rim(
            r, others, rooms, trims_md,
            lot=lot, rooms_by_lvl=rooms_by_lvl, blocks_by_lvl=blocks_by_lvl, lvl_bounds=lvl_bounds,
        )

    for lvl, lvl_roofs in roofs_by_lvl.items():
        _build_gable_walls_for_level(
            lot, lvl, lvl_roofs, prepared, rooms, by_level[lvl][2], cut_openings=cut_openings
        )

    return by_level
