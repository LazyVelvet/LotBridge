# -*- coding: utf-8 -*-

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..config import FOUNTAIN_KIND, POOL_KIND, STAIR_STEP_H, STAIR_TERRAIN_GAP_M, STILT_FOUNDATION_STUB
from ..coords import grid_to_bl
from ..core.lot_model import LotModel
from .curved import (
    collect_arc_lunes_for_level,
    collect_arc_sectors_for_level,
    fan_triangulate_convex,
    poly_centroid,
    point_in_arc_lunes,
    split_triangle_by_arc_sectors,
)
from .mesh_data import MeshData, expand_contour_with_arcs, point_in_poly


TERRAIN_PAINT_UV_SCALE = 0.5
TERRAIN_PAINT_MAX_LAYERS = 8
_INV_255_F32 = np.float32(1.0 / 255.0)


def compute_terrain_paint_weights(
    lot: LotModel,
) -> Optional[Tuple[int, int, List[Tuple[int, int, np.ndarray]], np.ndarray]]:
    tp = getattr(lot, "terrain_paint", None)
    if not tp or not tp.get("layers"):
        return None
    wn = int(tp["wn"])
    hn = int(tp["hn"])
    layers = tp["layers"]

    grp0 = [l for l in layers if int(l.get("group", 1)) == 0]
    grp1 = [l for l in layers if int(l.get("group", 1)) != 0]

    b0 = grp0[0]["grid"].astype(np.uint8) if grp0 else np.zeros((wn, hn), dtype=np.uint8)
    inv_b0 = (255 - b0.astype(np.int32)).astype(np.float32) * _INV_255_F32

    merged: Dict[Tuple[int, int], np.ndarray] = {}
    order: List[Tuple[int, int]] = []

    def _accum(grp_id: int, inst: int, w_f32: np.ndarray) -> None:
        if not np.any(w_f32 > 0.0):
            return
        key = (int(grp_id), int(inst))
        if key not in merged:
            merged[key] = w_f32.copy()
            order.append(key)
        else:
            np.add(merged[key], w_f32, out=merged[key])

    if grp0:
        l0 = grp0[0]
        _accum(int(l0.get("group_id", 0)), int(l0["id"]), b0.astype(np.float32) * _INV_255_F32)

    for lyr in grp1:
        wk = lyr["grid"].astype(np.uint8)
        eff_u8 = np.where(wk > b0, (inv_b0 * wk.astype(np.float32)).astype(np.int32), 0)
        _accum(int(lyr.get("group_id", 0)), int(lyr["id"]), eff_u8.astype(np.float32) * _INV_255_F32)

    if not order:
        return None

    resolved: List[Tuple[int, int, np.ndarray]] = []
    total = np.zeros((wn, hn), dtype=np.float32)
    for key in order:
        w_arr = np.clip(merged[key], 0.0, 1.0)
        resolved.append((key[0], key[1], w_arr))
        total += w_arr

    base_rem = np.maximum(0.0, 1.0 - total).astype(np.float32)
    return wn, hn, resolved, base_rem


def _intersect_interval(cur_lo: float, cur_hi: float, new_lo: float, new_hi: float) -> Tuple[float, float]:
    lo = max(cur_lo, new_lo)
    hi = min(cur_hi, new_hi)
    if hi < lo:
        if new_hi < cur_hi:
            hi = max(new_hi, cur_lo)
        else:
            hi = cur_hi
        if new_lo <= cur_lo:
            lo = cur_lo
        else:
            lo = min(new_lo, cur_hi)
    return lo, hi


def _clamp_val(h: float, lo: float, hi: float) -> float:
    if math.isnan(h) or h < lo:
        return lo
    if h > hi:
        return hi
    return h


def _apply_layer1_lot_edge(hm_raw: np.ndarray, lo_grid: np.ndarray, hi_grid: np.ndarray, W: int, H: int) -> None:
    for gx in range(W + 1):
        for gz in range(H + 1):
            if gx not in (0, W) and gz not in (0, H):
                continue
            h = float(hm_raw[gx, gz])
            snapped = math.floor(h * 4.0 + 0.5) * 0.25
            if abs(snapped - h) <= 0.0625:
                n_lo, n_hi = min(h, snapped), max(h, snapped)
            elif snapped <= h:
                n_lo, n_hi = snapped, snapped + 0.25
            else:
                n_lo, n_hi = snapped - 0.25, snapped
            lo_grid[gx, gz], hi_grid[gx, gz] = _intersect_interval(
                float(lo_grid[gx, gz]), float(hi_grid[gx, gz]), n_lo, n_hi
            )


def _apply_layer2_blocks(lot: LotModel, lo_grid: np.ndarray, hi_grid: np.ndarray, W: int, H: int) -> None:
    FLT_MAX = 3.4028235e+38
    for blk in lot.blocks:
        if blk.kind == 1 or not blk.contours:
            continue
        poly = [(float(p[0]), float(p[1])) for p in blk.contours[0].pts]
        if not poly:
            continue
        holes = [[(float(p[0]), float(p[1])) for p in c.pts] for c in blk.contours[1:]]
        holes = [h for h in holes if len(h) >= 3]
        z = float(blk.base_z)
        lvl = int(blk.level)
        if lvl >= 0:
            if lvl > 0:
                continue
            n_lo, n_hi = -FLT_MAX, z
        else:
            off = 0.375 if blk.kind == FOUNTAIN_KIND else lot.wall_height(lvl)
            f2 = z + off
            if lvl == -1:
                if blk.kind == FOUNTAIN_KIND:
                    n_lo, n_hi = f2, f2
                elif blk.kind == POOL_KIND:
                    n_lo, n_hi = -FLT_MAX, f2
                elif blk.b81 != 0:
                    n_lo, n_hi = f2, FLT_MAX
                else:
                    n_lo, n_hi = f2, f2
            else:
                n_lo, n_hi = f2 + 1.0, FLT_MAX

        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        gz_lo = max(0, int(math.floor(min(xs))) - 1)
        gz_hi = min(H, int(math.ceil(max(xs))) + 1)
        gx_lo = max(0, int(math.floor(min(ys))) - 1)
        gx_hi = min(W, int(math.ceil(max(ys))) + 1)

        is_line = len(poly) == 2
        for gx in range(gx_lo, gx_hi + 1):
            for gz in range(gz_lo, gz_hi + 1):
                x_bl, y_bl = float(gz), float(gx)
                hit = False
                if is_line:
                    ax, ay = poly[0]
                    bx, by = poly[1]
                    dx, dy = bx - ax, by - ay
                    l2 = dx * dx + dy * dy
                    if l2 > 1e-8:
                        t = max(0.0, min(1.0, ((x_bl - ax) * dx + (y_bl - ay) * dy) / l2))
                        px, py = ax + t * dx, ay + t * dy
                        hit = (x_bl - px) ** 2 + (y_bl - py) ** 2 <= 0.25
                else:
                    hit = point_in_poly(x_bl, y_bl, poly)
                    if hit and holes:
                        for hpoly in holes:
                            if point_in_poly(x_bl, y_bl, hpoly):
                                on_h_edge = False
                                for hi in range(len(hpoly)):
                                    hax, hay = hpoly[hi]
                                    hbx, hby = hpoly[(hi + 1) % len(hpoly)]
                                    if min(hax, hbx) - 0.05 <= x_bl <= max(hax, hbx) + 0.05 and min(hay, hby) - 0.05 <= y_bl <= max(hay, hby) + 0.05:
                                        if abs((hbx - hax) * (y_bl - hay) - (hby - hay) * (x_bl - hax)) <= 0.05 * math.hypot(hbx - hax, hby - hay) + 1e-6:
                                            on_h_edge = True
                                            break
                                if not on_h_edge:
                                    hit = False
                                    break
                    if not hit:
                        for i in range(len(poly)):
                            ax, ay = poly[i]
                            bx, by = poly[(i + 1) % len(poly)]
                            if min(ax, bx) - 0.05 <= x_bl <= max(ax, bx) + 0.05 and min(ay, by) - 0.05 <= y_bl <= max(ay, by) + 0.05:
                                cross = abs((bx - ax) * (y_bl - ay) - (by - ay) * (x_bl - ax))
                                if cross <= 0.05 * math.hypot(bx - ax, by - ay) + 1e-6:
                                    hit = True
                                    break
                if hit:
                    lo_grid[gx, gz], hi_grid[gx, gz] = _intersect_interval(
                        float(lo_grid[gx, gz]), float(hi_grid[gx, gz]), n_lo, n_hi
                    )


_STAIR_DIR_GRID = {
    0: (1, 0), 1: (1, -1), 2: (0, -1), 3: (-1, -1),
    4: (-1, 0), 5: (-1, 1), 6: (0, 1), 7: (1, 1),
}


def _dir_bl(seg_dir: int) -> Tuple[float, float]:
    dgx, dgz = _STAIR_DIR_GRID.get(seg_dir & 7, (0, 1))
    l = math.hypot(dgz, dgx)
    return (dgz / l, dgx / l) if l > 1e-5 else (1.0, 0.0)


def _resolve_stair_vis_lvl(st: dict, lot: LotModel, obj_lvl_by_id: Dict[int, int], bot_z: float) -> int:
    obj_id = int(st.get("obj_id", 0))
    if obj_id and obj_id in obj_lvl_by_id:
        return obj_lvl_by_id[obj_id]
    if "level_delta" in st:
        return int(st["level_delta"])
    top_lvl = int(st["top_lvl"])
    if top_lvl > lot.min_level and bot_z <= lot.level_z(top_lvl) - 0.5:
        return top_lvl - 1
    return top_lvl


def _apply_layer4_stairs(lot: LotModel, lo_grid: np.ndarray, hi_grid: np.ndarray, W: int, H: int) -> None:
    FLT_MAX = 3.4028235e+38
    TOL_BOT = 0.025
    eps = 1e-6
    obj_lvls = {int(o.obj_id): int(o.level) for o in (getattr(lot, "objects", None) or []) if o.obj_id}

    for st in getattr(lot, "stairs", None) or []:
        try:
            cx, cy = grid_to_bl(st["top_x"], st["top_z"])
            cur_z = float(st["top_z_m"])
        except (KeyError, TypeError, ValueError):
            continue
        width = max(1, int(st.get("width", 1)))
        half_w = width * 0.5
        segs = st.get("segs") or [[4, 0]]
        total_steps = sum(max(1, int(sg[0])) for sg in segs)
        bot_z_all = cur_z - total_steps * STAIR_STEP_H
        if _resolve_stair_vis_lvl(st, lot, obj_lvls, bot_z_all) != 0:
            continue

        cur_dir = 0
        n_segs = len(segs)
        for si, seg in enumerate(segs):
            n_steps = max(1, int(seg[0]))
            code = int(seg[1])
            cur_dir = (code & 7) if si == 0 else ((cur_dir + code) & 7)
            ux, uy = _dir_bl(cur_dir)
            nx, ny = -uy, ux

            if si > 0:
                pux, puy = _dir_bl((cur_dir - code) & 7)
                lcx, lcy = cx + pux * half_w, cy + puy * half_w
                ox_l, oy_l = lcx - ux * half_w, lcy - uy * half_w
                len_l = 2.0 * half_w
                xs = [ox_l, ox_l + ux * len_l]
                ys = [oy_l, oy_l + uy * len_l]
                x_lo, x_hi = max(0, int(math.floor(min(xs) - half_w - 1))), min(H, int(math.ceil(max(xs) + half_w + 1)))
                y_lo, y_hi = max(0, int(math.floor(min(ys) - half_w - 1))), min(W, int(math.ceil(max(ys) + half_w + 1)))
                for gz in range(x_lo, x_hi + 1):
                    for gx in range(y_lo, y_hi + 1):
                        dx, dy = gz - ox_l, gx - oy_l
                        s = dx * ux + dy * uy
                        t = dx * nx + dy * ny
                        if -eps <= s <= len_l + eps and abs(t) <= half_w + eps:
                            lo_grid[gx, gz], hi_grid[gx, gz] = _intersect_interval(
                                float(lo_grid[gx, gz]), float(hi_grid[gx, gz]), -FLT_MAX, cur_z - STAIR_TERRAIN_GAP_M
                            )
                cx, cy = lcx + ux * half_w, lcy + uy * half_w

            length = n_steps * 0.25
            slope = STAIR_STEP_H / 0.25
            drop = n_steps * STAIR_STEP_H
            seg_bot_z = cur_z - drop
            is_last = (si == n_segs - 1)
            u13 = int(math.ceil(drop - 1e-5))
            frac_drop = abs(drop - round(drop)) > 1e-4
            bot_start_s = float(max(0, u13 - 1)) if frac_drop else float(u13)
            extra_len = 1.0 if is_last else 0.0

            xs = [cx, cx + ux * (max(length, float(u13)) + extra_len)]
            ys = [cy, cy + uy * (max(length, float(u13)) + extra_len)]
            x_lo, x_hi = max(0, int(math.floor(min(xs) - half_w - 1))), min(H, int(math.ceil(max(xs) + half_w + 1)))
            y_lo, y_hi = max(0, int(math.floor(min(ys) - half_w - 1))), min(W, int(math.ceil(max(ys) + half_w + 1)))

            for gz in range(x_lo, x_hi + 1):
                for gx in range(y_lo, y_hi + 1):
                    dx, dy = gz - cx, gx - cy
                    s = dx * ux + dy * uy
                    t = dx * nx + dy * ny
                    if abs(t) > half_w + eps:
                        continue
                    if is_last and (bot_start_s - eps) <= s <= (float(u13) + extra_len + eps):
                        n_lo, n_hi = seg_bot_z - TOL_BOT, seg_bot_z + TOL_BOT
                        lo_grid[gx, gz], hi_grid[gx, gz] = _intersect_interval(
                            float(lo_grid[gx, gz]), float(hi_grid[gx, gz]), n_lo, n_hi
                        )
                    elif -eps <= s <= length + eps:
                        n_lo, n_hi = -FLT_MAX, cur_z - slope * max(0.0, min(length, s)) - STAIR_TERRAIN_GAP_M
                        lo_grid[gx, gz], hi_grid[gx, gz] = _intersect_interval(
                            float(lo_grid[gx, gz]), float(hi_grid[gx, gz]), n_lo, n_hi
                        )

            cx, cy = cx + ux * length, cy + uy * length
            cur_z = seg_bot_z


def resolve_terrain_heights(lot: LotModel, hm_raw: np.ndarray) -> np.ndarray:
    W, H = lot.W, lot.H
    FLT_MAX = 3.4028235e+38
    lo_grid = np.full((W + 1, H + 1), -FLT_MAX, dtype=np.float64)
    hi_grid = np.full((W + 1, H + 1), FLT_MAX, dtype=np.float64)

    _apply_layer1_lot_edge(hm_raw, lo_grid, hi_grid, W, H)
    _apply_layer2_blocks(lot, lo_grid, hi_grid, W, H)
    _apply_layer4_stairs(lot, lo_grid, hi_grid, W, H)

    hm_out = np.empty_like(hm_raw, dtype=np.float64)
    for gx in range(W + 1):
        for gz in range(H + 1):
            hm_out[gx, gz] = _clamp_val(float(hm_raw[gx, gz]), float(lo_grid[gx, gz]), float(hi_grid[gx, gz]))
    return hm_out


def _is_stilt_block_l0(blk, catalogs=None) -> bool:
    from .boxes import is_stilt_foundation
    return is_stilt_foundation(blk, catalogs=catalogs)


def build_terrain_mesh(lot: LotModel, cut_floors: bool = True) -> MeshData:
    md = MeshData(name="terrain_L0", level=0, category="terrain", smooth=True)
    hm = lot.heightmap
    if hm is None:
        return md

    W, H = lot.W, lot.H
    hm_work = hm.astype(np.float64) if getattr(lot, "terrain_resolved", False) else resolve_terrain_heights(lot, hm.astype(np.float64))

    e7fc_set = lot.e7fc_palette_indices()
    l3_arr = lot.u16_grids.get("layer3")
    l3_sub = None
    if l3_arr is not None and e7fc_set:
        li = (0 - lot.min_level) if l3_arr.shape[0] > 1 else 0
        if 0 <= li < l3_arr.shape[0]:
            l3_sub = l3_arr[li]  # (W, H, 4)
    l1_arr = lot.u16_grids.get("layer1")
    l1_sub = l1_arr[0] if (l1_arr is not None and l1_arr.shape[0] > 0) else None
    l0_arr = lot.u16_grids.get("layer0")
    l0_li = 0 - lot.min_level
    l0_sub = l0_arr[l0_li] if (l0_arr is not None and 0 <= l0_li < l0_arr.shape[0]) else None

    n_corners = (W + 1) * (H + 1)
    verts = []
    for gx in range(W + 1):
        for gz in range(H + 1):
            verts.append((float(gz), float(gx), float(hm_work[gx, gz])))
    for gx in range(W):
        for gz in range(H):
            zc = 0.25 * (hm_work[gx, gz] + hm_work[gx + 1, gz] + hm_work[gx, gz + 1] + hm_work[gx + 1, gz + 1])
            verts.append((gz + 0.5, gx + 0.5, float(zc)))

    md.verts = verts
    tp = getattr(lot, "terrain_paint", None)
    wn = int(tp.get("wn", 4 * W + 1)) if isinstance(tp, dict) and tp.get("wn") else (4 * W + 1)
    hn = int(tp.get("hn", 4 * H + 1)) if isinstance(tp, dict) and tp.get("hn") else (4 * H + 1)
    inv_hn = 1.0 / max(1, hn)
    inv_wn = 1.0 / max(1, wn)
    mat_t = ("terrain",)

    def vid(gx: int, gz: int) -> int:
        return gx * (H + 1) + gz

    def cid(gx: int, gz: int) -> int:
        return n_corners + gx * H + gz

    pool_fnt_polys_m1 = []
    for blk in lot.blocks:
        if blk.level == -1 and blk.kind in (FOUNTAIN_KIND, POOL_KIND) and blk.contours:
            poly = expand_contour_with_arcs(blk.contours[0])
            if len(poly) >= 3:
                holes = [expand_contour_with_arcs(c) for c in blk.contours[1:]]
                holes = [h for h in holes if len(h) >= 3]
                xs = [p[0] for p in poly]
                ys = [p[1] for p in poly]
                pool_fnt_polys_m1.append((poly, holes, min(xs), min(ys), max(xs), max(ys)))

    def _in_pool_or_fountain_m1(gx: int, gz: int, q: int) -> bool:
        if not pool_fnt_polys_m1:
            return False
        x0, y0 = float(gz), float(gx)
        cx = x0 + (1.0 / 6.0 if q == 0 else (5.0 / 6.0 if q == 2 else 0.5))
        cy = y0 + (5.0 / 6.0 if q == 1 else (1.0 / 6.0 if q == 3 else 0.5))
        for poly, holes, bx0, by0, bx1, by1 in pool_fnt_polys_m1:
            if bx0 - 1e-6 <= cx <= bx1 + 1e-6 and by0 - 1e-6 <= cy <= by1 + 1e-6:
                if point_in_poly(cx, cy, poly):
                    if not any(point_in_poly(cx, cy, h) for h in holes):
                        return True
        return False

    stilt_polys_l0 = []
    if cut_floors and l0_sub is not None:
        catalogs = getattr(lot, "catalogs", None)
        for blk in lot.blocks:
            if _is_stilt_block_l0(blk, catalogs):
                poly = expand_contour_with_arcs(blk.contours[0])
                if len(poly) >= 3:
                    xs = [p[0] for p in poly]
                    ys = [p[1] for p in poly]
                    stilt_polys_l0.append((poly, min(xs), min(ys), max(xs), max(ys)))

    def _under_stilt_l0(gx: int, gz: int, q: int) -> bool:
        if not stilt_polys_l0:
            return False
        x0, y0 = float(gz), float(gx)
        cx = x0 + (1.0 / 6.0 if q == 0 else (5.0 / 6.0 if q == 2 else 0.5))
        cy = y0 + (5.0 / 6.0 if q == 1 else (1.0 / 6.0 if q == 3 else 0.5))
        for poly, bx0, by0, bx1, by1 in stilt_polys_l0:
            if bx0 - 1e-6 <= cx <= bx1 + 1e-6 and by0 - 1e-6 <= cy <= by1 + 1e-6:
                if point_in_poly(cx, cy, poly):
                    return True
        return False

    arc_sectors_l0 = collect_arc_sectors_for_level(lot, (-1, 0))
    arc_lunes_l0 = collect_arc_lunes_for_level(lot, (-1, 0)) if arc_sectors_l0 else ()
    solid_polys_l0 = []
    basement_polys_m1 = []
    if arc_sectors_l0:
        from .boxes import _block_polys_2d
        catalogs = getattr(lot, "catalogs", None)
        lvl0_arcs = [a for a in getattr(lot, "arcs", ()) if a.level == 0 and a.edge_tag == 2]
        for blk in lot.blocks:
            if blk.level == 0 and blk.kind == 0 and blk.contours and not _is_stilt_block_l0(blk, catalogs):
                bpolys = _block_polys_2d(blk, lvl0_arcs)
                if bpolys and len(bpolys[0]) >= 3:
                    poly = bpolys[0]
                    holes = [h for h in bpolys[1:] if len(h) >= 3]
                    xs = [p[0] for p in poly]
                    ys = [p[1] for p in poly]
                    solid_polys_l0.append((poly, holes, min(xs), min(ys), max(xs), max(ys)))
            elif blk.level == -1 and blk.kind == 0 and blk.contours:
                poly = expand_contour_with_arcs(blk.contours[0])
                if len(poly) >= 3:
                    holes = [h for h in (expand_contour_with_arcs(c) for c in blk.contours[1:]) if len(h) >= 3]
                    xs = [p[0] for p in poly]
                    ys = [p[1] for p in poly]
                    basement_polys_m1.append((poly, holes, min(xs), min(ys), max(xs), max(ys)))

    def _pt_in_poly_list(cx: float, cy: float, plist) -> bool:
        for poly, holes, bx0, by0, bx1, by1 in plist:
            if bx0 - 1e-6 <= cx <= bx1 + 1e-6 and by0 - 1e-6 <= cy <= by1 + 1e-6:
                if point_in_poly(cx, cy, poly):
                    if not any(point_in_poly(cx, cy, h) for h in holes):
                        return True
        return False

    def _interp_z_on_tri(px: float, py: float, v0, v1, v2) -> float:
        x0, y0, z0 = v0
        x1, y1, z1 = v1
        x2, y2, z2 = v2
        det = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(det) < 1e-12:
            return (z0 + z1 + z2) / 3.0
        l0 = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) / det
        l1 = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) / det
        l2 = 1.0 - l0 - l1
        return l0 * z0 + l1 * z1 + l2 * z2

    cdiag = getattr(lot, "curved_diag", None)

    for gx in range(W):
        for gz in range(H):
            sw = vid(gx, gz)
            se = vid(gx, gz + 1)
            ne = vid(gx + 1, gz + 1)
            nw = vid(gx + 1, gz)
            cc = cid(gx, gz)
            tris_q = ((nw, sw, cc), (ne, nw, cc), (se, ne, cc), (sw, se, cc))
            x0_c, y0_c = float(gz), float(gx)
            cell_arcs = [
                (sec, bb) for sec, bb in arc_sectors_l0
                if (x0_c + 1.0) > bb[0] + 1e-6 and x0_c < bb[2] - 1e-6 and (y0_c + 1.0) > bb[1] + 1e-6 and y0_c < bb[3] - 1e-6
            ] if arc_sectors_l0 else ()

            for q in range(4):
                i0, i1, i2 = tris_q[q]
                if cell_arcs:
                    v0, v1, v2 = verts[i0], verts[i1], verts[i2]
                    tri2 = ((v0[0], v0[1]), (v1[0], v1[1]), (v2[0], v2[1]))
                    pieces = split_triangle_by_arc_sectors(tri2, cell_arcs)
                    if len(pieces) > 1 and cdiag is not None:
                        cdiag["terrain_tris_clipped"] = cdiag.get("terrain_tris_clipped", 0) + 1
                    cell_lunes = [
                        lune for lune in arc_lunes_l0
                        if (x0_c + 1.0) > lune[2][0] + 1e-6 and x0_c < lune[2][2] - 1e-6 and (y0_c + 1.0) > lune[2][1] + 1e-6 and y0_c < lune[2][3] - 1e-6
                    ] if arc_lunes_l0 else ()
                    is_l3_cut = (l3_sub is not None and int(l3_sub[gx, gz, q]) in e7fc_set)
                    p0_l0 = int(l0_sub[gx, gz, q]) if (cut_floors and l0_sub is not None) else 0
                    is_l0_cut = (p0_l0 > 0 and p0_l0 not in e7fc_set)
                    is_l1_cut = (cut_floors and l1_sub is not None
                                 and int(l1_sub[gx, gz, q]) > 0 and int(l1_sub[gx, gz, q]) not in e7fc_set)
                    for poly in pieces:
                        pcx, pcy = poly_centroid(poly)
                        if _pt_in_poly_list(pcx, pcy, pool_fnt_polys_m1):
                            continue
                        in_lune = point_in_arc_lunes(pcx, pcy, cell_lunes) if cell_lunes else False
                        if is_l3_cut and (not in_lune or _pt_in_poly_list(pcx, pcy, basement_polys_m1)):
                            continue
                        under_stilt = False
                        if stilt_polys_l0:
                            for spoly, sx0, sy0, sx1, sy1 in stilt_polys_l0:
                                if sx0 - 1e-6 <= pcx <= sx1 + 1e-6 and sy0 - 1e-6 <= pcy <= sy1 + 1e-6:
                                    if point_in_poly(pcx, pcy, spoly):
                                        under_stilt = True
                                        break
                        if is_l0_cut and not under_stilt:
                            if _pt_in_poly_list(pcx, pcy, solid_polys_l0) or not in_lune:
                                continue
                        if is_l1_cut and not under_stilt and not in_lune:
                            continue
                        if len(pieces) == 1:
                            md.faces.append((i0, i1, i2))
                            md.uvs.append([
                                ((v0[0] * 4.0 + 0.5) * inv_hn, (v0[1] * 4.0 + 0.5) * inv_wn),
                                ((v1[0] * 4.0 + 0.5) * inv_hn, (v1[1] * 4.0 + 0.5) * inv_wn),
                                ((v2[0] * 4.0 + 0.5) * inv_hn, (v2[1] * 4.0 + 0.5) * inv_wn),
                            ])
                            md.mat_keys.append(mat_t)
                        else:
                            for t0, t1, t2 in fan_triangulate_convex(poly, ccw=True):
                                pt0 = (t0[0], t0[1], _interp_z_on_tri(t0[0], t0[1], v0, v1, v2))
                                pt1 = (t1[0], t1[1], _interp_z_on_tri(t1[0], t1[1], v0, v1, v2))
                                pt2 = (t2[0], t2[1], _interp_z_on_tri(t2[0], t2[1], v0, v1, v2))
                                uvs = [
                                    ((pt0[0] * 4.0 + 0.5) * inv_hn, (pt0[1] * 4.0 + 0.5) * inv_wn),
                                    ((pt1[0] * 4.0 + 0.5) * inv_hn, (pt1[1] * 4.0 + 0.5) * inv_wn),
                                    ((pt2[0] * 4.0 + 0.5) * inv_hn, (pt2[1] * 4.0 + 0.5) * inv_wn),
                                ]
                                md.add_face((pt0, pt1, pt2), uvs, mat_t)
                    continue

                if l3_sub is not None and int(l3_sub[gx, gz, q]) in e7fc_set:
                    continue
                if _in_pool_or_fountain_m1(gx, gz, q):
                    continue
                if cut_floors:
                    p0 = int(l0_sub[gx, gz, q]) if l0_sub is not None else 0
                    if p0 > 0 and p0 not in e7fc_set:
                        if not _under_stilt_l0(gx, gz, q):
                            continue
                    elif l1_sub is not None:
                        p1 = int(l1_sub[gx, gz, q])
                        if p1 > 0 and p1 not in e7fc_set:
                            continue
                md.faces.append((i0, i1, i2))
                md.uvs.append([
                    ((verts[i0][0] * 4.0 + 0.5) * inv_hn, (verts[i0][1] * 4.0 + 0.5) * inv_wn),
                    ((verts[i1][0] * 4.0 + 0.5) * inv_hn, (verts[i1][1] * 4.0 + 0.5) * inv_wn),
                    ((verts[i2][0] * 4.0 + 0.5) * inv_hn, (verts[i2][1] * 4.0 + 0.5) * inv_wn),
                ])
                md.mat_keys.append(mat_t)
    return md


def build_ponds_mesh(lot: LotModel) -> MeshData:
    md = MeshData(name="ponds_L0", level=0, category="ponds")
    pq = lot.pond_cutout_q
    if pq is None:
        return md

    W, H = lot.W, lot.H
    nz_gx, nz_gz, nz_q = np.nonzero(pq != -400)
    if len(nz_gx) == 0:
        return md

    mat_water = ("pond_water",)
    for gx, gz, q in zip(nz_gx.tolist(), nz_gz.tolist(), nz_q.tolist()):
        wq = int(pq[gx, gz, q])
        if wq == -400:
            continue
        water_z = wq * 0.25
        x_bl, y_bl = float(gz), float(gx)
        c = (x_bl + 0.5, y_bl + 0.5)
        sw, se, ne, nw = (x_bl, y_bl), (x_bl + 1.0, y_bl), (x_bl + 1.0, y_bl + 1.0), (x_bl, y_bl + 1.0)
        tri2 = (nw, sw, c) if q == 0 else ((ne, nw, c) if q == 1 else ((se, ne, c) if q == 2 else (sw, se, c)))
        pts3 = [(p[0], p[1], water_z) for p in tri2]
        uvs = [(p[0] * 0.25, p[1] * 0.25) for p in tri2]
        md.add_face(pts3, uvs, mat_water)
    return md


def build_terrain_grid_mesh(lot: LotModel, z_offset: float = 0.003) -> MeshData:
    md = MeshData(name="terrain_grid_L0", level=0, category="terrain_grid")
    hm = lot.heightmap
    if hm is None:
        return md

    W, H = lot.W, lot.H
    hm_work = hm.astype(np.float64) if getattr(lot, "terrain_resolved", False) else resolve_terrain_heights(lot, hm.astype(np.float64))
    verts: List[Tuple[float, float, float]] = []
    edges: List[Tuple[int, int]] = []

    def vid(gx: int, gz: int) -> int:
        return gx * (H + 1) + gz

    for gx in range(W + 1):
        for gz in range(H + 1):
            verts.append((float(gz), float(gx), float(hm_work[gx, gz]) + z_offset))

    for gx in range(W + 1):
        for gz in range(H):
            edges.append((vid(gx, gz), vid(gx, gz + 1)))
    for gz in range(H + 1):
        for gx in range(W):
            edges.append((vid(gx, gz), vid(gx + 1, gz)))

    def _z_at(gx_f: float, gz_f: float) -> float:
        ix = min(max(int(math.floor(gx_f)), 0), W - 1)
        iz = min(max(int(math.floor(gz_f)), 0), H - 1)
        fx = gx_f - ix
        fz = gz_f - iz
        h00 = hm_work[ix, iz]
        h10 = hm_work[ix + 1, iz]
        h01 = hm_work[ix, iz + 1]
        h11 = hm_work[ix + 1, iz + 1]
        return (h00 * (1.0 - fx) * (1.0 - fz)
                + h10 * fx * (1.0 - fz)
                + h01 * (1.0 - fx) * fz
                + h11 * fx * fz) + z_offset

    dashes = tuple((k * 0.125 + 0.03125, k * 0.125 + 0.09375) for k in range(8))
    for gx in range(W):
        gx_mid = gx + 0.5
        for gz in range(H):
            for t0, t1 in dashes:
                i0 = len(verts)
                verts.append((gz + t0, gx_mid, float(_z_at(gx_mid, gz + t0))))
                verts.append((gz + t1, gx_mid, float(_z_at(gx_mid, gz + t1))))
                edges.append((i0, i0 + 1))

    for gz in range(H):
        gz_mid = gz + 0.5
        for gx in range(W):
            for t0, t1 in dashes:
                i0 = len(verts)
                verts.append((gz_mid, gx + t0, float(_z_at(gx + t0, gz_mid))))
                verts.append((gz_mid, gx + t1, float(_z_at(gx + t1, gz_mid))))
                edges.append((i0, i0 + 1))

    md.verts = verts
    md.edges = edges
    return md
