# -*- coding: utf-8 -*-

import math
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from ..config import WALL_HALF_THICK
from .mesh_data import MeshData, cwal_edge_u_range, cwal_tag_for_height, s4_mat_key, wall_uv

DIR_DX = (1.0, 1.0, 0.0, -1.0, -1.0, -1.0, 0.0, 1.0)
DIR_DZ = (0.0, -1.0, -1.0, -1.0, 0.0, 1.0, 1.0, 1.0)

STEP_H = 0.25
STEP_D = 0.25
CAT_CRAL = 0x1C1CF1F7
RAIL_WALL_EPS = 1.1920929e-7
RAIL_WALL_TOL = 0.025
FLARE_EXP = 1.5
FLARE_SIDE_OFFSET = 0.5
FLARE_SIDE_MIN = 0.25
SIDE_PAIR_RIGHT_OFFSET = 0.8
RAIL_EDGE_MICRO_OFFSET = 0.002
RAIL_SHEAR_Y_CUTOFF = {4: 0.6, 2: 0.3, 1: 0.95}


def _railing_height(height_idx: int) -> float:
    h = int(height_idx)
    if h == 1:
        return 1.0
    if h == 2:
        return 1.5
    if h == 3:
        return 2.0
    if h == 4:
        return 0.1
    return 0.5


def _wall_blocks_railing(wall_span: Tuple[float, float], rail_top_y: float) -> bool:
    w_bot, w_top = wall_span
    return (w_bot <= rail_top_y + RAIL_WALL_EPS) and (rail_top_y - RAIL_WALL_TOL <= w_top)


def _stair_flare_params(st: dict, n_segs: int, seg_i: int) -> Tuple[float, float, float, float, int, int, int]:
    f_extra = st.get("f_extra") or (0.0, 0.0, 0.0, 0.0)
    bot_right = float(f_extra[0]) if len(f_extra) > 0 else 0.0
    bot_left = float(f_extra[1]) if len(f_extra) > 1 else 0.0
    top_right = float(f_extra[2]) if len(f_extra) > 2 else 0.0
    top_left = float(f_extra[3]) if len(f_extra) > 3 else 0.0
    flare_side_steps = int(st.get("flare_side_steps", 0)) & 0xFF

    if n_segs > 1:
        if seg_i < n_segs - 1:
            bot_right = 0.0
            bot_left = 0.0
        if seg_i != 0:
            top_right = 0.0
            top_left = 0.0

    segs = st.get("segs") or ()
    seg = segs[seg_i] if 0 <= seg_i < len(segs) else ()
    top_flare_steps = (int(seg[2]) & 0x3FF) if len(seg) >= 3 else 0
    bot_flare_steps = (int(seg[3]) & 0x3FF) if len(seg) >= 4 else 0
    return (top_right, top_left, bot_right, bot_left, flare_side_steps, top_flare_steps, bot_flare_steps)


def _flare_curve(
    step_idx_from_top: int,
    n_steps: int,
    top_w: float,
    bot_w: float,
    top_flare_steps: int,
    bot_flare_steps: int,
) -> float:
    if step_idx_from_top < 0 or step_idx_from_top >= n_steps:
        return 0.0
    if step_idx_from_top < top_flare_steps:
        if top_w > RAIL_WALL_EPS and top_flare_steps != 0:
            if top_flare_steps == 1:
                return top_w
            t = float(top_flare_steps - step_idx_from_top - 1) / float(top_flare_steps - 1)
            return math.pow(t, FLARE_EXP) * top_w
        return 0.0
    bot_start = n_steps - bot_flare_steps
    if step_idx_from_top >= bot_start and bot_w > RAIL_WALL_EPS and bot_flare_steps != 0:
        if bot_flare_steps == 1:
            return bot_w
        t = float(step_idx_from_top - n_steps + bot_flare_steps) / float(bot_flare_steps - 1)
        return math.pow(t, FLARE_EXP) * bot_w
    return 0.0


def _flare_side_bonus(
    step_idx_from_top: int,
    n_steps: int,
    flare_side_steps: int,
    bot_flare_steps: int,
    flare_val: float,
) -> float:
    if step_idx_from_top < n_steps - bot_flare_steps:
        return 0.0
    if flare_side_steps <= (n_steps - step_idx_from_top - 1):
        return 0.0
    if flare_val < FLARE_SIDE_MIN:
        return 0.0
    return FLARE_SIDE_OFFSET


def _flare_offset(
    st: dict,
    n_segs: int,
    seg_i: int,
    step_idx_from_top: int,
    n_steps: int,
    is_left: bool,
    with_side_bonus: bool = False,
) -> float:
    top_r, top_l, bot_r, bot_l, flare_side_steps, top_fs, bot_fs = _stair_flare_params(st, n_segs, seg_i)
    top_w, bot_w = (top_l, bot_l) if is_left else (top_r, bot_r)
    val = _flare_curve(step_idx_from_top, n_steps, top_w, bot_w, top_fs, bot_fs)
    if with_side_bonus:
        val += _flare_side_bonus(step_idx_from_top, n_steps, flare_side_steps, bot_fs, val)
    return val


def _step_in_flare_zone(
    st: dict,
    n_segs: int,
    seg_i: int,
    step_idx_from_top: int,
    n_steps: int,
    is_left: bool,
) -> bool:
    if step_idx_from_top < 0 or step_idx_from_top >= n_steps:
        return False
    top_r, top_l, bot_r, bot_l, _, top_fs, bot_fs = _stair_flare_params(st, n_segs, seg_i)
    top_w, bot_w = (top_l, bot_l) if is_left else (top_r, bot_r)
    if step_idx_from_top < top_fs:
        return top_w > RAIL_WALL_EPS
    if step_idx_from_top >= n_steps - bot_fs:
        return bot_w > RAIL_WALL_EPS
    return False


def _dir_basis(d_idx: int) -> Tuple[float, float, float, float]:
    d = int(d_idx) & 7
    fx, fz = DIR_DX[d], DIR_DZ[d]
    ln = math.hypot(fx, fz)
    if ln > 1e-6:
        fx /= ln
        fz /= ln
    rx, rz = fz, -fx
    return fx, fz, rx, rz


def _stair_collection_level(lot, st: dict) -> int:
    bot_lvl = int(st.get("level_delta", 0))
    lvl = bot_lvl
    if lvl < lot.min_level:
        lvl = lot.min_level
    elif lvl > lot.max_level:
        lvl = lot.max_level
    return lvl



def compute_stair_layout(st: dict) -> Optional[dict]:
    segs = st.get("segs") or []
    if not segs:
        return None
    width = max(1, int(st.get("width", 1)))
    w_f = float(width)
    top_x = float(st["top_x"])
    top_z = float(st["top_z"])
    top_y = float(st["top_z_m"])
    step_counts = [int(s[0]) & 0x3FF for s in segs]
    tot_steps = sum(step_counts)
    if tot_steps <= 0:
        return None
    bot_y = top_y - tot_steps * STEP_H
    flags16 = int(st.get("flags16", 0))
    has_top_landing = bool(flags16 & 0x0008)

    bot_offsets = [0] * len(segs)
    acc = 0
    for i in range(len(segs) - 1, -1, -1):
        bot_offsets[i] = acc
        acc += step_counts[i]

    cur_dir = int(segs[0][1]) & 7
    cur_x = top_x
    cur_z = top_z
    cur_y = top_y

    segments = []
    landings = []

    if has_top_landing:
        fx0, fz0, rx0, rz0 = _dir_basis(cur_dir)
        landings.append({
            "is_top": True,
            "is_u": False,
            "turn": 0,
            "dir_idx": cur_dir,
            "fx": fx0, "fz": fz0, "rx": rx0, "rz": rz0,
            "cx": top_x - fx0 * 1.0,
            "cz": top_z - fz0 * 1.0,
            "y": top_y,
            "width": width,
            "depth": 1.0,
            "u0": 0.0, "u1": 1.0,
            "v0": -w_f * 0.5, "v1": w_f * 0.5,
            "squares": [(top_x - fx0 * 1.0, top_z - fz0 * 1.0, 1.0)],
            "seg_before": None,
            "seg_after": 0,
        })

    for seg_i, seg in enumerate(segs):
        steps = step_counts[seg_i]
        turn = int(seg[1]) if seg_i > 0 else 0
        if seg_i > 0:
            fx_old, fz_old, rx_old, rz_old = _dir_basis(cur_dir)
            is_u = turn in (4, 12)
            squares = [(cur_x, cur_z, w_f)]
            v0, v1 = -w_f * 0.5, w_f * 0.5
            if turn == 4:
                squares.append((cur_x + rx_old * w_f, cur_z + rz_old * w_f, w_f))
                v1 = 1.5 * w_f
            elif turn == 12:
                squares.append((cur_x - rx_old * w_f, cur_z - rz_old * w_f, w_f))
                v0 = -1.5 * w_f

            landings.append({
                "is_top": False,
                "is_u": is_u,
                "turn": turn,
                "dir_idx": cur_dir,
                "fx": fx_old, "fz": fz_old, "rx": rx_old, "rz": rz_old,
                "cx": cur_x, "cz": cur_z,
                "y": cur_y,
                "width": width,
                "depth": w_f,
                "u0": 0.0, "u1": w_f,
                "v0": v0, "v1": v1,
                "squares": squares,
                "seg_before": seg_i - 1,
                "seg_after": seg_i,
            })

            if turn == 2:
                cur_x += (fx_old + fz_old) * w_f * 0.5
                cur_z += (fz_old - fx_old) * w_f * 0.5
            elif turn == 6:
                cur_x += (fx_old - fz_old) * w_f * 0.5
                cur_z += (fz_old + fx_old) * w_f * 0.5
            elif turn == 4:
                cur_x += fz_old * w_f
                cur_z -= fx_old * w_f
            elif turn == 12:
                cur_x -= fz_old * w_f
                cur_z += fx_old * w_f
            cur_dir = (cur_dir + turn) & 7

        fx, fz, rx, rz = _dir_basis(cur_dir)
        seg_bot_y = cur_y - steps * STEP_H
        segments.append({
            "seg_i": seg_i,
            "steps": steps,
            "turn": turn,
            "dir_idx": cur_dir,
            "fx": fx, "fz": fz, "rx": rx, "rz": rz,
            "cx": cur_x, "cz": cur_z,
            "top_y": cur_y,
            "bot_y": seg_bot_y,
            "length": steps * STEP_D,
            "step_start_from_bot": bot_offsets[seg_i],
        })

        cur_x += fx * (steps * STEP_D)
        cur_z += fz * (steps * STEP_D)
        cur_y = seg_bot_y

    return {
        "st": st,
        "width": width,
        "w_f": w_f,
        "top_x": top_x,
        "top_z": top_z,
        "top_y": top_y,
        "bot_y": bot_y,
        "tot_steps": tot_steps,
        "flags16": flags16,
        "top_lvl": int(st.get("top_lvl", 0)),
        "bottom_lvl": int(st.get("level_delta", 0)),
        "has_top_landing": has_top_landing,
        "segments": segments,
        "landings": landings,
    }



STAIR_CUTOUT_HEADROOM = 2.0
STAIR_CUTOUT_TOL = 0.1


def _rect_cells_ts4(
    cx: float, cz: float,
    fx: float, fz: float, rx: float, rz: float,
    u0: float, u1: float, v0: float, v1: float,
    out_cells: Set[Tuple[int, int]],
    W: int, H: int,
):
    corners = (
        (cx + fx * u0 + rx * v0, cz + fz * u0 + rz * v0),
        (cx + fx * u1 + rx * v0, cz + fz * u1 + rz * v0),
        (cx + fx * u1 + rx * v1, cz + fz * u1 + rz * v1),
        (cx + fx * u0 + rx * v1, cz + fz * u0 + rz * v1),
    )
    eps = 1e-3
    x0 = int(math.floor(min(p[0] for p in corners) + eps))
    x1 = int(math.ceil(max(p[0] for p in corners) - eps))
    z0 = int(math.floor(min(p[1] for p in corners) + eps))
    z1 = int(math.ceil(max(p[1] for p in corners) - eps))
    for gx in range(max(0, x0), min(W, x1)):
        for gz in range(max(0, z0), min(H, z1)):
            out_cells.add((gx, gz))


def _stair_height_range_on_cell(
    layout: dict,
    gx: int,
    gz: int,
) -> Optional[Tuple[float, float]]:
    pts = ((float(gx), float(gz)), (float(gx + 1), float(gz + 1)))
    s_min = float("inf")
    s_max = float("-inf")
    found = False

    eps = 1e-3
    cx0, cz0, cx1, cz1 = float(gx), float(gz), float(gx + 1), float(gz + 1)
    w_half = layout["w_f"] * 0.5

    for seg in layout["segments"]:
        scx, scz = seg["cx"], seg["cz"]
        fx, fz, rx, rz = seg["fx"], seg["fz"], seg["rx"], seg["rz"]
        seg_len = seg["length"]
        corners = (
            (scx - rx * w_half, scz - rz * w_half),
            (scx + rx * w_half, scz + rz * w_half),
            (scx + fx * seg_len - rx * w_half, scz + fz * seg_len - rz * w_half),
            (scx + fx * seg_len + rx * w_half, scz + fz * seg_len + rz * w_half),
        )
        if (
            max(p[0] for p in corners) <= cx0 + eps
            or min(p[0] for p in corners) >= cx1 - eps
            or max(p[1] for p in corners) <= cz0 + eps
            or min(p[1] for p in corners) >= cz1 - eps
        ):
            continue
        found = True
        for px, pz in pts:
            proj = (px - scx) * fx + (pz - scz) * fz
            uc = max(0.0, min(seg_len, proj))
            h = seg["top_y"] - uc
            if h < s_min:
                s_min = h
            if h > s_max:
                s_max = h

    for ld in layout["landings"]:
        if ld["is_top"]:
            continue
        lcx, lcz = ld["cx"], ld["cz"]
        fx, fz, rx, rz = ld["fx"], ld["fz"], ld["rx"], ld["rz"]
        u0, u1, v0, v1 = ld["u0"], ld["u1"], ld["v0"], ld["v1"]
        corners = (
            (lcx + fx * u0 + rx * v0, lcz + fz * u0 + rz * v0),
            (lcx + fx * u1 + rx * v0, lcz + fz * u1 + rz * v0),
            (lcx + fx * u1 + rx * v1, lcz + fz * u1 + rz * v1),
            (lcx + fx * u0 + rx * v1, lcz + fz * u0 + rz * v1),
        )
        if (
            max(p[0] for p in corners) <= cx0 + eps
            or min(p[0] for p in corners) >= cx1 - eps
            or max(p[1] for p in corners) <= cz0 + eps
            or min(p[1] for p in corners) >= cz1 - eps
        ):
            continue
        found = True
        h = ld["y"]
        if h < s_min:
            s_min = h
        if h > s_max:
            s_max = h

    if not found:
        return None
    return (s_min, s_max)


def _cell_floor_range(lot, level: int, gx: int, gz: int, fallback_y: float) -> Tuple[float, float]:
    cx = float(gz) + 0.5
    cy = float(gx) + 0.5
    f_min = float("inf")
    f_max = float("-inf")
    for b in getattr(lot, "blocks", ()):
        if b.level != level or b.kind != 0 or not b.contours:
            continue
        c0 = b.contours[0]
        if len(c0.pts) < 3:
            continue
        xs = [p[0] for p in c0.pts]
        ys = [p[1] for p in c0.pts]
        if cx < min(xs) or cx > max(xs) or cy < min(ys) or cy > max(ys):
            continue
        # Even-odd point-in-polygon
        inside = False
        n = len(c0.pts)
        j = n - 1
        for i in range(n):
            xi, yi = c0.pts[i]
            xj, yj = c0.pts[j]
            if ((yi > cy) != (yj > cy)) and (cx < (xj - xi) * (cy - yi) / (yj - yi + 1e-18) + xi):
                inside = not inside
            j = i
        if inside:
            fz = float(b.floor_z)
            if fz < f_min:
                f_min = fz
            if fz > f_max:
                f_max = fz
    if f_min == float("inf"):
        return (fallback_y, fallback_y)
    return (f_min, f_max)


def get_stair_cutout_cells(lot, level: int) -> Set[Tuple[int, int]]:
    cells: Set[Tuple[int, int]] = set()
    W, H = lot.W, lot.H
    tol = STAIR_CUTOUT_TOL
    headroom = STAIR_CUTOUT_HEADROOM

    for st in getattr(lot, "stairs", ()):
        top_lvl = int(st.get("top_lvl", 0))
        bot_lvl = int(st.get("level_delta", 0))
        if top_lvl != level or top_lvl <= bot_lvl:
            continue
        layout = compute_stair_layout(st)
        if layout is None:
            continue
        w_f = layout["w_f"]
        stair_top_y = layout["top_y"]
        cand_cells: Set[Tuple[int, int]] = set()
        for seg in layout["segments"]:
            _rect_cells_ts4(
                seg["cx"], seg["cz"], seg["fx"], seg["fz"], seg["rx"], seg["rz"],
                0.0, seg["length"], -w_f * 0.5, w_f * 0.5,
                cand_cells, W, H,
            )
        for ld in layout["landings"]:
            if ld["is_top"]:
                continue
            _rect_cells_ts4(
                ld["cx"], ld["cz"], ld["fx"], ld["fz"], ld["rx"], ld["rz"],
                ld["u0"], ld["u1"], ld["v0"], ld["v1"],
                cand_cells, W, H,
            )
        if bot_lvl < 0:
            for gx, gz in cand_cells:
                hr = _stair_height_range_on_cell(layout, gx, gz)
                if hr is None:
                    continue
                _stair_min, stair_max = hr
                if (stair_top_y - stair_max) - tol < headroom:
                    cells.add((gx, gz))
            continue
        for gx, gz in cand_cells:
            hr = _stair_height_range_on_cell(layout, gx, gz)
            if hr is None:
                continue
            stair_min, stair_max = hr
            floor_min, floor_max = _cell_floor_range(lot, level, gx, gz, stair_top_y)
            if (
                abs(floor_min - stair_top_y) <= tol
                and floor_min < headroom + stair_max + tol
                and stair_min - tol < floor_max
            ):
                cells.add((gx, gz))

    for ld in getattr(lot, "ladders", ()):
        top_lvl = int(ld.get("top_lvl", 0))
        bot_lvl = int(ld.get("level_delta", 0))
        if top_lvl != level or top_lvl <= bot_lvl:
            continue
        segs = ld.get("segs") or []
        if not segs:
            continue
        fx, fz, rx, rz = _dir_basis(int(segs[0][1]) & 7)
        _rect_cells_ts4(
            float(ld["top_x"]), float(ld["top_z"]), fx, fz, rx, rz,
            0.0, 1.0, -0.5, 0.5,
            cells, W, H,
        )

    return cells



def _append_modl_instance(
    md: MeshData,
    meshes: list,
    px: float, py: float, pz: float,
    fx: float, fz: float, rx: float, rz: float,
    sx: float = 1.0, sy: float = 1.0, sz: float = 1.0,
    mat_key: tuple = ("stairs",),
    extra_w: float = 0.0,
    shear_dx: float = 0.0,
    shear_y_cutoff: float = 0.0,
):
    if not meshes:
        return
    base_v = len(md.verts)
    verts_append = md.verts.append
    faces_append = md.faces.append
    mk_append = md.mat_keys.append

    use_shear = abs(shear_dx) > 0.0
    min_x = max_x = min_z = max_z = span_x = span_z = 0.0
    if use_shear:
        non_empty = [it[0] for it in meshes if it[0] is not None and len(it[0]) > 0]
        if non_empty:
            min_x = min(float(v[:, 0].min()) * sx for v in non_empty)
            max_x = max(float(v[:, 0].max()) * sx for v in non_empty)
            min_z = min(float(v[:, 2].min()) * sz for v in non_empty)
            max_z = max(float(v[:, 2].max()) * sz for v in non_empty)
            span_x = max_x - min_x
            span_z = max_z - min_z
        if span_x <= 1e-6 or span_z <= 1e-6:
            use_shear = False

    for item in meshes:
        if len(item) >= 5:
            v_arr, t_arr, uvs, mat_info, cols = item[0], item[1], item[2], item[3], item[4]
        else:
            v_arr, t_arr, uvs, mat_info = item[0], item[1], item[2], item[3]
            cols = None
        lx = v_arr[:, 0] * sx
        ly = v_arr[:, 1] * sy
        lz = v_arr[:, 2] * sz
        has_uv = uvs is not None and len(uvs) == len(v_arr)
        uv_work = uvs
        if extra_w != 0.0 and cols is not None and len(cols) == len(v_arr):
            cr = cols[:, 0]
            cg = cols[:, 1]
            lx = lx + cr * extra_w
            if has_uv:
                uv_work = uvs.copy()
                uv_work[:, 0] = uv_work[:, 0] - (cr * cg) * extra_w
        if use_shear:
            tx = np.clip((lx - min_x) / span_x, 0.0, 1.0)
            tz = np.clip((lz - min_z) / span_z, 0.0, 1.0)
            tx_pow = tx * np.sqrt(tx)
            denom = max(1.0 - shear_y_cutoff, 1e-6)
            ramp = np.maximum(tz - shear_y_cutoff, 0.0) / denom
            lx = min_x + tx_pow * span_x + shear_dx * (1.0 - ramp)
        wx = px + rx * lx + fx * lz
        wy = py + ly
        wz = pz + rz * lx + fz * lz
        mk = s4_mat_key(mat_info, mat_key)
        uv_append = md.uvs.append
        for i in range(len(wx)):
            verts_append((float(wz[i]), float(wx[i]), float(wy[i])))
        for t in t_arr:
            i0 = int(t[0])
            i1 = int(t[1])
            i2 = int(t[2])
            if i0 != i1 and i1 != i2 and i0 != i2:
                faces_append((base_v + i0, base_v + i1, base_v + i2))
                mk_append(mk)
                if has_uv:
                    uv_append([
                        (float(uv_work[i0, 0]), float(uv_work[i0, 1])),
                        (float(uv_work[i1, 0]), float(uv_work[i1, 1])),
                        (float(uv_work[i2, 0]), float(uv_work[i2, 1])),
                    ])
                else:
                    uv_append([(0.0, 0.0), (0.0, 0.0), (0.0, 0.0)])
        base_v = len(md.verts)


def _has_vertex_colors(meshes: list) -> bool:
    if not meshes:
        return False
    return all(len(item) >= 5 and item[4] is not None and len(item[4]) == len(item[0]) for item in meshes)


def _append_box_ts4(
    md: MeshData,
    px: float, py: float, pz: float,
    fx: float, fz: float, rx: float, rz: float,
    x0: float, x1: float, y0: float, y1: float, z0: float, z1: float,
    mat_key: tuple,
):
    def pt(lx, ly, lz):
        wx = px + rx * lx + fx * lz
        wy = py + ly
        wz = pz + rz * lx + fz * lz
        return (wz, wx, wy)

    v000 = pt(x0, y0, z0); v100 = pt(x1, y0, z0)
    v110 = pt(x1, y1, z0); v010 = pt(x0, y1, z0)
    v001 = pt(x0, y0, z1); v101 = pt(x1, y0, z1)
    v111 = pt(x1, y1, z1); v011 = pt(x0, y1, z1)

    md.add_face((v010, v110, v111, v011), mat_key=mat_key)
    md.add_face((v001, v101, v100, v000), mat_key=mat_key)
    md.add_face((v001, v011, v111, v101), mat_key=mat_key)
    md.add_face((v100, v110, v010, v000), mat_key=mat_key)
    md.add_face((v000, v010, v011, v001), mat_key=mat_key)
    md.add_face((v101, v111, v110, v100), mat_key=mat_key)


def _place_landing_rect(
    md: MeshData,
    land_meshes: list,
    is_tiled: bool,
    ex: float, ey: float, ez: float,
    fx: float, fz: float, rx: float, rz: float,
    width: int,
    depth_cells: int,
    mat_key: tuple = ("stairs",),
):
    w_f = float(width)
    d_f = float(depth_cells)
    if land_meshes:
        if is_tiled:
            for ti in range(width):
                for tj in range(depth_cells):
                    off_r = -w_f * 0.5 + float(ti)
                    off_f = float(tj + 1)
                    px = ex + rx * off_r + fx * off_f
                    pz = ez + rz * off_r + fz * off_f
                    _append_modl_instance(md, land_meshes, px, ey, pz, fx, fz, rx, rz, 1.0, 1.0, 1.0, mat_key=mat_key)
        else:
            use_shader_stretch = _has_vertex_colors(land_meshes)
            for tj in range(depth_cells):
                off_f = float(tj + 1)
                px = ex - rx * (w_f * 0.5) + fx * off_f
                pz = ez - rz * (w_f * 0.5) + fz * off_f
                if use_shader_stretch:
                    _append_modl_instance(
                        md, land_meshes, px, ey, pz, fx, fz, rx, rz,
                        1.0, 1.0, 1.0, mat_key=mat_key, extra_w=w_f - 1.0,
                    )
                else:
                    _append_modl_instance(
                        md, land_meshes, px, ey, pz, fx, fz, rx, rz,
                        w_f, 1.0, 1.0, mat_key=mat_key,
                    )
    else:
        px = ex - rx * (w_f * 0.5) + fx * d_f
        pz = ez - rz * (w_f * 0.5) + fz * d_f
        _append_box_ts4(md, px, ey, pz, fx, fz, rx, rz, 0.0, w_f, -STEP_H, 0.0, -d_f, 0.0, mat_key=mat_key)



def _railing_seg_range(layout: dict, seg_i: int) -> Optional[Tuple[int, int]]:
    st = layout["st"]
    tot = layout["tot_steps"]
    rail_start_step = int(st.get("rail_start_step", 0))
    rail_end_step = int(st.get("rail_end_step", 0))
    if rail_start_step == 0 and rail_end_step == 0 and tot > 1:
        rail_end_step = tot - 1
    seg = layout["segments"][seg_i]
    base = seg["step_start_from_bot"]
    steps = seg["steps"]
    if steps <= 0:
        return None
    lo_g = max(base, rail_start_step)
    hi_g = min(base + steps - 1, rail_end_step)
    if lo_g > hi_g:
        return None
    return (lo_g - base, hi_g - base)


def _build_railing_slot(
    layout: dict,
    rail_cat,
    catalogs,
    rails_md: MeshData,
    has_rail_r: bool,
    has_rail_l: bool,
    top_rail_edges: Optional[Dict[int, Set[Tuple[Tuple[int, int], Tuple[int, int], int]]]] = None,
    top_rail_nodes: Optional[Dict[int, Set[Tuple[int, int]]]] = None,
    layer0_wall_edges: Optional[Dict[int, Dict[Tuple[Tuple[int, int], Tuple[int, int]], List[Tuple[float, float]]]]] = None,
    layer0_wall_nodes: Optional[Dict[int, Dict[Tuple[int, int], List[Tuple[float, float]]]]] = None,
    is_slot3: bool = False,
):
    if rail_cat is None or (not has_rail_r and not has_rail_l):
        return

    w_f = layout["w_f"]
    st = layout["st"]
    tot = layout["tot_steps"]
    rail_start_step = int(st.get("rail_start_step", 0))
    rail_end_step = int(st.get("rail_end_step", 0))
    if rail_start_step == 0 and rail_end_step == 0 and tot > 1:
        rail_end_step = tot - 1

    rv = int(rail_cat.mat_variant) & 0xFFFFFFFF
    m_step1 = catalogs.get_best_modl_meshes(rail_cat.modls[0], variant_hash=rv) if rail_cat.modls[0][2] else []
    m_step2 = catalogs.get_best_modl_meshes(rail_cat.modls[1], variant_hash=rv) if rail_cat.modls[1][2] else []
    m_step4 = catalogs.get_best_modl_meshes(rail_cat.modls[2], variant_hash=rv) if rail_cat.modls[2][2] else []
    m_post = catalogs.get_best_modl_meshes(rail_cat.modls[3], variant_hash=rv) if rail_cat.modls[3][2] else []
    m_land = catalogs.get_best_modl_meshes(rail_cat.modls[4], variant_hash=rv) if rail_cat.modls[4][2] else []
    m_newel = catalogs.get_best_modl_meshes(rail_cat.modls[5], variant_hash=rv) if rail_cat.modls[5][2] else m_post
    m_mid2 = catalogs.get_best_modl_meshes(rail_cat.modls[6], variant_hash=rv) if rail_cat.modls[6][2] else []
    m_mid4 = catalogs.get_best_modl_meshes(rail_cat.modls[7], variant_hash=rv) if rail_cat.modls[7][2] else []

    posts_to_place: Dict[Tuple[int, int, int], Tuple[float, float, float, float, float, float, float, bool]] = {}

    def _add_post(px: float, py: float, pz: float, fx: float, fz: float, rx: float, rz: float, is_newel: bool = False):
        key = (int(round(px * 100.0)), int(round(py * 100.0)), int(round(pz * 100.0)))
        prev = posts_to_place.get(key)
        if prev is None:
            posts_to_place[key] = (px, py, pz, fx, fz, rx, rz, bool(is_newel))
        elif is_newel and not prev[7]:
            posts_to_place[key] = (px, py, pz, fx, fz, rx, rz, True)

    sides_info: List[Tuple[bool, float]] = []
    if has_rail_r:
        sides_info.append((False, 1.0))
    if has_rail_l:
        sides_info.append((True, -1.0))

    segs = layout["segments"]
    n_segs = len(segs)

    for seg in reversed(segs):
        seg_i = seg["seg_i"]
        steps = seg["steps"]
        rng = _railing_seg_range(layout, seg_i)
        if rng is None:
            continue
        lo, hi = rng
        if hi < lo:
            continue

        cx, cz = seg["cx"], seg["cz"]
        fx, fz, rx, rz = seg["fx"], seg["fz"], seg["rx"], seg["rz"]
        seg_bot_y = seg["bot_y"]

        for is_left, sign_r in sides_info:
            step_idx = lo
            while step_idx <= hi:
                rem = hi - step_idx + 1
                s_from_top_cur = (steps - step_idx - 1) if step_idx < steps else 0
                if rem >= 4 and (m_step4 or m_mid4):
                    s_from_top_end = (steps - (step_idx + 4) - 1) if (step_idx + 4) < steps else 0
                    if (
                        _step_in_flare_zone(st, n_segs, seg_i, s_from_top_cur, steps, is_left)
                        or _step_in_flare_zone(st, n_segs, seg_i, s_from_top_end, steps, is_left)
                    ):
                        chunk = 2
                        m_end, m_mid = m_step2, m_mid2
                    else:
                        chunk = 4
                        m_end, m_mid = m_step4, m_mid4
                elif rem >= 2 and (m_step2 or m_mid2):
                    chunk = 2
                    m_end, m_mid = m_step2, m_mid2
                else:
                    chunk = 1
                    m_end, m_mid = m_step1, m_mid2

                is_top_end = (step_idx + chunk == hi + 1)
                if is_top_end or not m_mid:
                    use_m = m_end if m_end else m_mid
                else:
                    use_m = m_mid

                sec_flare = _flare_offset(st, n_segs, seg_i, s_from_top_cur, steps, is_left)
                off_r = sign_r * (w_f * 0.5 - RAIL_EDGE_MICRO_OFFSET + sec_flare)

                is_top_seg_end = bool(is_top_end and seg_i == 0)
                end_step = hi if is_top_seg_end else (step_idx + chunk)
                s_from_top_shear_end = (steps - end_step - 1) if end_step < steps else 0
                end_flare = _flare_offset(st, n_segs, seg_i, s_from_top_shear_end, steps, is_left)
                shear_dx = sign_r * (end_flare - sec_flare)
                shear_y_cutoff = RAIL_SHEAR_Y_CUTOFF.get(chunk, 0.0) if is_top_seg_end else 0.0

                ry = seg_bot_y + step_idx * STEP_H
                rf = (steps - step_idx) * STEP_D
                rpx = cx + rx * off_r + fx * rf
                rpz = cz + rz * off_r + fz * rf
                if use_m:
                    _append_modl_instance(
                        rails_md, use_m, rpx, ry, rpz, fx, fz, rx, rz, 1.0, 1.0, 1.0,
                        mat_key=("railings",),
                        shear_dx=shear_dx,
                        shear_y_cutoff=shear_y_cutoff,
                    )
                step_idx += chunk

            bot_s_from_top = (steps - lo - 1) if lo < steps else 0
            bot_flare = _flare_offset(st, n_segs, seg_i, bot_s_from_top, steps, is_left)
            bot_off_r = sign_r * (w_f * 0.5 - RAIL_EDGE_MICRO_OFFSET + bot_flare)
            bot_rf = (steps - lo) * STEP_D
            bot_y_post = seg_bot_y + lo * STEP_H
            _add_post(
                cx + rx * bot_off_r + fx * bot_rf, bot_y_post, cz + rz * bot_off_r + fz * bot_rf,
                fx, fz, rx, rz,
                is_newel=True,
            )
            top_idx = hi + 1
            top_s_from_top = (steps - top_idx - 1) if top_idx < steps else 0
            top_flare = _flare_offset(st, n_segs, seg_i, top_s_from_top, steps, is_left)
            top_off_r = sign_r * (w_f * 0.5 - RAIL_EDGE_MICRO_OFFSET + top_flare)
            top_rf = (steps - top_idx) * STEP_D
            top_y_post = seg_bot_y + top_idx * STEP_H
            _add_post(
                cx + rx * top_off_r + fx * top_rf, top_y_post, cz + rz * top_off_r + fz * top_rf,
                fx, fz, rx, rz,
                is_newel=False,
            )

    n_landings = len(layout["landings"])
    skip_landing = [False] * n_landings
    clip_landing = [False] * n_landings
    has_top = bool(layout["has_top_landing"])
    if has_top and n_landings > 0 and rail_end_step < tot - 1:
        skip_landing[0] = True
    for seg_i in range(n_segs - 1):
        ld_idx = (seg_i + 1) if has_top else seg_i
        if ld_idx >= n_landings:
            continue
        rng_cur = _railing_seg_range(layout, seg_i)
        rng_next = _railing_seg_range(layout, seg_i + 1)
        if rng_cur is None:
            clip_landing[ld_idx] = True
            if rng_next is not None and rng_next[1] != segs[seg_i + 1]["steps"] - 1:
                skip_landing[ld_idx] = True
                clip_landing[ld_idx] = False
        if rng_next is None:
            skip_landing[ld_idx] = True

    rail_h = _railing_height(getattr(rail_cat, "height_idx", 1))
    bot_lvl = layout["bottom_lvl"]
    bot_wall_edges = layer0_wall_edges.get(bot_lvl, {}) if layer0_wall_edges is not None else {}
    bot_wall_nodes = layer0_wall_nodes.get(bot_lvl, {}) if layer0_wall_nodes is not None else {}
    top_lvl = layout["top_lvl"]
    top_nodes_set = top_rail_nodes.get(top_lvl, set()) if top_rail_nodes is not None else None
    is_single_sided = (has_rail_r != has_rail_l)

    if m_land:
        for ld_idx, ld in enumerate(layout["landings"]):
            if skip_landing[ld_idx]:
                continue

            cx, cz, ly = ld["cx"], ld["cz"], ld["y"]
            fx, fz, rx, rz = ld["fx"], ld["fz"], ld["rx"], ld["rz"]
            u0, u1 = ld["u0"], ld["u1"]
            v0, v1 = ld["v0"], ld["v1"]
            turn = ld["turn"]

            def _uv(u: float, v: float) -> Tuple[float, float]:
                return (cx + fx * u + rx * v, cz + fz * u + rz * v)

            rail_top_y = ly + rail_h

            def _turn_post_blocked(px_ts4: float, pz_ts4: float) -> bool:
                if ld["is_top"] or not bot_wall_nodes:
                    return False
                node = (int(round(pz_ts4)), int(round(px_ts4)))
                for w_span in bot_wall_nodes.get(node, ()):
                    if _wall_blocks_railing(w_span, rail_top_y):
                        return True
                return False

            if ld["is_top"]:
                corners = [1, 1, 0, 0]
                newels = [False, False, False, False]
            else:
                corners = [1, 1, 1, 1]
                if turn in (2, 6):
                    newels = [True, True, False, False]
                elif turn == 4:
                    newels = [False, True, False, False]
                elif turn == 12:
                    newels = [True, False, False, False]
                else:
                    newels = [False, False, False, False]

            if is_single_sided:
                if ld["is_top"]:
                    corners[0] = corners[1] = 0
                elif has_rail_r and not has_rail_l:
                    if turn == 4:
                        corners = [0, 0, 0, 0]
                    elif turn == 6:
                        corners[2] = corners[3] = 0
                    elif turn == 2:
                        corners[1] = corners[2] = corners[3] = 0
                else:
                    if turn == 12:
                        corners = [0, 0, 0, 0]
                    elif turn == 2:
                        corners[0] = 0
                    elif turn == 6:
                        corners[0] = corners[2] = corners[3] = 0

            if clip_landing[ld_idx] and not ld["is_top"]:
                if turn == 2:
                    corners[1] = corners[3] = 0
                elif turn == 4:
                    corners[1] = corners[2] = corners[3] = 0
                elif turn in (6, 12):
                    corners[0] = corners[2] = corners[3] = 0

            corner_pts = (
                _uv(u0, v1),  # 0: right-back
                _uv(u0, v0),  # 1: left-back
                _uv(u1, v1),  # 2: right-front
                _uv(u1, v0),  # 3: left-front
            )
            for ci, active_c in enumerate(corners):
                if not active_c:
                    continue
                bx_ts4, bz_ts4 = corner_pts[ci]
                if ld["is_top"]:
                    if layout["width"] > 1 and not is_slot3 and top_nodes_set is not None:
                        bnode = (int(round(bz_ts4)), int(round(bx_ts4)))
                        if bnode not in top_nodes_set:
                            continue
                else:
                    if _turn_post_blocked(bx_ts4, bz_ts4):
                        continue
                _add_post(bx_ts4, ly, bz_ts4, fx, fz, rx, rz, is_newel=newels[ci])

            if ld["is_top"]:
                sides = [1, 0, 1, 1]
            elif ld["is_u"]:
                sides = [0, 1, 1, 1]
            elif turn == 2:
                sides = [0, 1, 1, 0]
            else:
                sides = [0, 1, 0, 1]

            if is_single_sided:
                if ld["is_top"]:
                    sides = [0, 0, 0, 0]
                elif (has_rail_r and turn in (2, 4)) or (has_rail_l and turn in (6, 12)):
                    sides = [0, 0, 0, 0]

            if not any(sides):
                continue

            edge_defs = (
                (_uv(u0, v0), _uv(u0, v1)),  # side 0: back (u = u0)
                (_uv(u1, v0), _uv(u1, v1)),  # side 1: front (u = u1)
                (_uv(u0, v0), _uv(u1, v0)),  # side 2: left (v = v0)
                (_uv(u0, v1), _uv(u1, v1)),  # side 3: right (v = v1)
            )

            lvl_rail_edges = None
            rail_inst = int(getattr(rail_cat, "inst", 0))
            if ld["is_top"] and not is_slot3 and top_rail_edges is not None:
                lvl_rail_edges = top_rail_edges.get(top_lvl, set())
                if not rail_inst:
                    slot_key = layout["st"].get("key_rail", (0, 0, 0))
                    rail_inst = int(slot_key[2])

            for si, active in enumerate(sides):
                if not active:
                    continue
                p0, p1 = edge_defs[si]
                ex = p1[0] - p0[0]
                ez = p1[1] - p0[1]
                elen = math.hypot(ex, ez)
                n_units = max(1, int(round(elen)))
                efx, efz = ex / elen, ez / elen
                erx, erz = efz, -efx
                for k in range(n_units):
                    t0 = float(k) / float(n_units)
                    t1 = float(k + 1) / float(n_units)
                    up0x, up0z = p0[0] + ex * t0, p0[1] + ez * t0
                    up1x, up1z = p0[0] + ex * t1, p0[1] + ez * t1
                    ga = (int(round(up0z)), int(round(up0x)))
                    gb = (int(round(up1z)), int(round(up1x)))
                    ua, ub = (ga, gb) if ga <= gb else (gb, ga)
                    if lvl_rail_edges is not None:
                        if (ua, ub, rail_inst) not in lvl_rail_edges:
                            continue
                    elif not ld["is_top"] and not is_slot3 and bot_wall_edges:
                        blocked = any(
                            _wall_blocks_railing(w_span, rail_top_y)
                            for w_span in bot_wall_edges.get((ua, ub), ())
                        )
                        if blocked:
                            continue
                    _append_modl_instance(rails_md, m_land, up1x, ly, up1z, efx, efz, erx, erz, 1.0, 1.0, 1.0, mat_key=("railings",))
                    if not _turn_post_blocked(up0x, up0z):
                        _add_post(up0x, ly, up0z, efx, efz, erx, erz, is_newel=False)
                    if not _turn_post_blocked(up1x, up1z):
                        _add_post(up1x, ly, up1z, efx, efz, erx, erz, is_newel=False)

    for px, py, pz, fx, fz, rx, rz, is_newel in posts_to_place.values():
        mesh_p = m_newel if (is_newel and m_newel) else m_post
        if mesh_p:
            _append_modl_instance(rails_md, mesh_p, px, py, pz, fx, fz, rx, rz, 1.0, 1.0, 1.0, mat_key=("railings",))



def _stair_profile_y_at(layout: dict, x_ts4: float, z_ts4: float, tol: float = 0.18) -> Optional[float]:
    best_y: Optional[float] = None
    w_half = layout["w_f"] * 0.5 + tol

    for seg in layout["segments"]:
        dx = x_ts4 - seg["cx"]
        dz = z_ts4 - seg["cz"]
        u = dx * seg["fx"] + dz * seg["fz"]
        v = dx * seg["rx"] + dz * seg["rz"]
        seg_len = seg["length"]
        if -tol <= u <= seg_len + tol and abs(v) <= w_half:
            uc = max(0.0, min(seg_len, u))
            h = seg["top_y"] - uc
            if best_y is None or h > best_y:
                best_y = h

    for ld in layout["landings"]:
        dx = x_ts4 - ld["cx"]
        dz = z_ts4 - ld["cz"]
        u = dx * ld["fx"] + dz * ld["fz"]
        v = dx * ld["rx"] + dz * ld["rz"]
        if (ld["u0"] - tol <= u <= ld["u1"] + tol) and (ld["v0"] - tol <= v <= ld["v1"] + tol):
            h = ld["y"]
            if best_y is None or h > best_y:
                best_y = h

    return best_y


def _build_stair_replace_walls(lot, level: int, layouts: List[dict], stairs_md: MeshData, catalogs=None):
    rws = [w for w in getattr(lot, "replace_walls", ()) if w.level == level]
    if not rws:
        return

    wall_layouts = [
        ly for ly in layouts
        if ly["st"].get("key_wall", (0, 0, 0))[2] != 0 and (ly["flags16"] & 6) == 6
    ]
    if not wall_layouts:
        return

    lvl_h = float(lot.wall_height(level))
    wall_tag = cwal_tag_for_height(lvl_h)
    tag_h = float(wall_tag)
    cwal_cache: Dict[int, Tuple[tuple, float, float]] = {}

    def _get_underwall_mat(kw_inst: int) -> Tuple[tuple, float, float]:
        if kw_inst not in cwal_cache:
            info = catalogs.get_cwal_material(kw_inst, wall_tag) if (catalogs is not None and kw_inst) else None
            if info is not None:
                cwal_cache[kw_inst] = (
                    s4_mat_key(info, ("walls",)),
                    float(info.diffuse_uv_scale[0]),
                    float(info.diffuse_uv_scale[1]),
                )
            else:
                cwal_cache[kw_inst] = (("walls",), 1.0, 1.0)
        return cwal_cache[kw_inst]

    std_wall_dirs: Dict[Tuple[int, int], List[Tuple[float, float]]] = defaultdict(list)

    def _add_dir_segment(pa: Tuple[int, int], pb: Tuple[int, int]):
        sdx = pb[0] - pa[0]
        sdy = pb[1] - pa[1]
        sln = math.hypot(float(sdx), float(sdy))
        if sln < 1e-6:
            return
        sux, suy = float(sdx) / sln, float(sdy) / sln
        steps_s = max(abs(sdx), abs(sdy))
        if steps_s >= 1 and (sdx == 0 or sdy == 0 or abs(sdx) == abs(sdy)):
            ssx, ssy = sdx // steps_s, sdy // steps_s
            for kk in range(steps_s + 1):
                std_wall_dirs[(pa[0] + ssx * kk, pa[1] + ssy * kk)].append((sux, suy))
        else:
            std_wall_dirs[pa].append((sux, suy))
            std_wall_dirs[pb].append((sux, suy))

    for sw in list(getattr(lot, "walls", ())) + list(getattr(lot, "partitions", ())):
        if sw.level != level:
            continue
        _add_dir_segment(sw.a, sw.b)

    def _meets_noncollinear_std_wall(node: Tuple[int, int], ux: float, uy: float) -> bool:
        for sux, suy in std_wall_dirs.get(node, ()):
            if abs(ux * suy - uy * sux) > 0.15:
                return True
        return False

    for w in rws:
        ax, ay = float(w.a[0]), float(w.a[1])
        bx, by = float(w.b[0]), float(w.b[1])
        dx, dy = bx - ax, by - ay
        ln = math.hypot(dx, dy)
        if ln < 1e-6:
            continue
        ux, uy = dx / ln, dy / ln

        mx_ts4 = (ay + by) * 0.5
        mz_ts4 = (ax + bx) * 0.5

        owner = None
        for ly in wall_layouts:
            if _stair_profile_y_at(ly, mx_ts4, mz_ts4, tol=0.18) is not None:
                owner = ly
                break
        if owner is None:
            continue

        trim_a = WALL_HALF_THICK if _meets_noncollinear_std_wall(w.a, ux, uy) else 0.0
        trim_b = WALL_HALF_THICK if _meets_noncollinear_std_wall(w.b, ux, uy) else 0.0
        if trim_a + trim_b >= ln - 1e-4:
            continue

        p_ax, p_ay = ax + ux * trim_a, ay + uy * trim_a
        p_bx, p_by = bx - ux * trim_b, by - uy * trim_b
        eff_dx, eff_dy = p_bx - p_ax, p_by - p_ay
        eff_ln = math.hypot(eff_dx, eff_dy)

        bot_z = owner["bot_y"]
        slope_eps = 0.25

        n_probe = max(1, int(round(eff_ln / STEP_D)))
        hs_probe = []
        for k in range(n_probe + 1):
            tk = float(k) / float(n_probe)
            hs_probe.append(_stair_profile_y_at(owner, p_ay + eff_dy * tk, p_ax + eff_dx * tk, tol=0.20))

        cuts = {0.0, 1.0}
        step_m = 1.0
        cur_d = step_m
        while cur_d < eff_ln - 1e-3:
            cuts.add(cur_d / eff_ln)
            cur_d += step_m
        for k in range(1, n_probe):
            h_prev, h_cur, h_next = hs_probe[k - 1], hs_probe[k], hs_probe[k + 1]
            if (h_cur is None) != (h_prev is None) or (h_cur is None) != (h_next is None):
                cuts.add(float(k) / float(n_probe))
            elif h_prev is not None and h_cur is not None and h_next is not None:
                if abs((h_next - h_cur) - (h_cur - h_prev)) > 0.02:
                    cuts.add(float(k) / float(n_probe))

        sorted_cuts = sorted(cuts)
        clean_cuts = [sorted_cuts[0]]
        for t in sorted_cuts[1:]:
            if (t - clean_cuts[-1]) * eff_ln >= 0.02 or t == 1.0:
                clean_cuts.append(t)

        kw_inst = int(owner["st"].get("key_wall", (0, 0, 0))[2])
        mk_w, su_w, sv_w = _get_underwall_mat(kw_inst)

        for k in range(len(clean_cuts) - 1):
            t0, t1 = clean_cuts[k], clean_cuts[k + 1]
            x0_bl, y0_bl = p_ax + eff_dx * t0, p_ay + eff_dy * t0
            x1_bl, y1_bl = p_ax + eff_dx * t1, p_ay + eff_dy * t1

            h0 = _stair_profile_y_at(owner, y0_bl, x0_bl, tol=0.20)
            h1 = _stair_profile_y_at(owner, y1_bl, x1_bl, tol=0.20)
            if h0 is None and h1 is None:
                continue
            if h0 is None:
                h0 = h1
            if h1 is None:
                h1 = h0

            zb0 = min(bot_z, lot.terrain_z_at_bl(x0_bl, y0_bl)) if level == 0 else bot_z
            zb1 = min(bot_z, lot.terrain_z_at_bl(x1_bl, y1_bl)) if level == 0 else bot_z
            raw0 = h0 - slope_eps
            raw1 = h1 - slope_eps
            d0 = raw0 - zb0
            d1 = raw1 - zb1

            sub_spans = []
            if (d0 > 1e-4 and d1 < -1e-4) or (d0 < -1e-4 and d1 > 1e-4):
                tc_local = d0 / (d0 - d1)
                tc = t0 + (t1 - t0) * tc_local
                xc_bl = p_ax + eff_dx * tc
                yc_bl = p_ay + eff_dy * tc
                zbc = min(bot_z, lot.terrain_z_at_bl(xc_bl, yc_bl)) if level == 0 else bot_z
                if d0 > 0.0:
                    sub_spans.append((t0, tc, x0_bl, y0_bl, zb0, raw0, xc_bl, yc_bl, zbc, zbc))
                else:
                    sub_spans.append((tc, t1, xc_bl, yc_bl, zbc, zbc, x1_bl, y1_bl, zb1, raw1))
            else:
                zt0 = max(zb0, raw0)
                zt1 = max(zb1, raw1)
                sub_spans.append((t0, t1, x0_bl, y0_bl, zb0, zt0, x1_bl, y1_bl, zb1, zt1))

            for st0, st1, sx0, sy0, szb0, szt0, sx1, sy1, szb1, szt1 in sub_spans:
                if max(szt0 - szb0, szt1 - szb1) <= 1e-3:
                    continue

                u0_f, u1_f = cwal_edge_u_range(sx0, sy0, sx1, sy1)
                u0_b, u1_b = cwal_edge_u_range(sx1, sy1, sx0, sy0)
                p0 = (sx0, sy0, szb0)
                p1 = (sx1, sy1, szb1)
                p2 = (sx1, sy1, szt1)
                p3 = (sx0, sy0, szt0)
                uv0_f = wall_uv(u0_f, szb0, bot_z, tag_h, su_w, sv_w)
                uv1_f = wall_uv(u1_f, szb1, bot_z, tag_h, su_w, sv_w)
                uv2_f = wall_uv(u1_f, szt1, bot_z, tag_h, su_w, sv_w)
                uv3_f = wall_uv(u0_f, szt0, bot_z, tag_h, su_w, sv_w)
                uv0_b = wall_uv(u0_b, szb1, bot_z, tag_h, su_w, sv_w)
                uv1_b = wall_uv(u1_b, szb0, bot_z, tag_h, su_w, sv_w)
                uv2_b = wall_uv(u1_b, szt0, bot_z, tag_h, su_w, sv_w)
                uv3_b = wall_uv(u0_b, szt1, bot_z, tag_h, su_w, sv_w)

                h0_zero = (szt0 - szb0) <= 1e-4
                h1_zero = (szt1 - szb1) <= 1e-4
                if h0_zero and h1_zero:
                    continue
                if h0_zero:
                    stairs_md.add_face((p0, p1, p2), uv_pts=(uv0_f, uv1_f, uv2_f), mat_key=mk_w)
                    stairs_md.add_face((p1, p0, p2), uv_pts=(uv0_b, uv1_b, uv3_b), mat_key=mk_w)
                elif h1_zero:
                    stairs_md.add_face((p0, p1, p3), uv_pts=(uv0_f, uv1_f, uv3_f), mat_key=mk_w)
                    stairs_md.add_face((p1, p0, p3), uv_pts=(uv0_b, uv1_b, uv2_b), mat_key=mk_w)
                else:
                    stairs_md.add_face((p0, p1, p2, p3), uv_pts=(uv0_f, uv1_f, uv2_f, uv3_f), mat_key=mk_w)
                    stairs_md.add_face((p1, p0, p3, p2), uv_pts=(uv0_b, uv1_b, uv2_b, uv3_b), mat_key=mk_w)



def _point_in_contour(px: float, py: float, pts: list) -> bool:
    if len(pts) < 3:
        return False
    inside = False
    n = len(pts)
    j = n - 1
    for i in range(n):
        xi, yi = pts[i]
        xj, yj = pts[j]
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / (yj - yi + 1e-18) + xi):
            inside = not inside
        j = i
    return inside


def _has_support_block_at_ts4(lot, level: int, x_ts4: float, z_ts4: float) -> bool:
    px = float(z_ts4)
    py = float(x_ts4)
    for b in getattr(lot, "blocks", ()):
        if b.level != level or b.kind != 0 or not b.contours:
            continue
        c0 = b.contours[0]
        if len(c0.pts) < 3:
            continue
        xs = [p[0] for p in c0.pts]
        ys = [p[1] for p in c0.pts]
        if px < min(xs) or px > max(xs) or py < min(ys) or py > max(ys):
            continue
        if not _point_in_contour(px, py, c0.pts):
            continue
        if any(_point_in_contour(px, py, hole.pts) for hole in b.contours[1:]):
            continue
        if level == -1:
            top_z = float(b.floor_z) + float(lot.wall_height(-1))
            terr_z = float(lot.terrain_z_at_bl(px, py))
            if terr_z >= top_z - 1e-3:
                continue
        return True
    return False


def _should_use_bot_modl(lot, layout: dict) -> bool:
    if layout["bottom_lvl"] != 0:
        return True
    if lot is None or not layout["segments"]:
        return False
    last_seg = layout["segments"][-1]
    bx = last_seg["cx"] + last_seg["fx"] * last_seg["length"]
    bz = last_seg["cz"] + last_seg["fz"] * last_seg["length"]
    return _has_support_block_at_ts4(lot, 0, bx, bz) or _has_support_block_at_ts4(lot, -1, bx, bz)


def _build_single_stair(
    layout: dict,
    catalogs,
    stairs_md: MeshData,
    rails_md: MeshData,
    top_rail_edges: Optional[Dict[int, Set[Tuple[Tuple[int, int], Tuple[int, int], int]]]] = None,
    top_rail_nodes: Optional[Dict[int, Set[Tuple[int, int]]]] = None,
    layer0_wall_edges: Optional[Dict[int, Dict[Tuple[Tuple[int, int], Tuple[int, int]], List[Tuple[float, float]]]]] = None,
    layer0_wall_nodes: Optional[Dict[int, Dict[Tuple[int, int], List[Tuple[float, float]]]]] = None,
    lot=None,
):
    st = layout["st"]
    width = layout["width"]
    w_f = layout["w_f"]
    flags16 = layout["flags16"]
    segs = layout["segments"]

    key_stair = st.get("key_stair", (0, 0, 0))
    key_rail = st.get("key_rail", (0, 0, 0))
    key_rail2 = st.get("key_trim", (0, 0, 0))

    cat = catalogs.get_stair(key_stair[2]) if (catalogs is not None and key_stair[2]) else None
    sv = int(cat.mat_variant) & 0xFFFFFFFF if cat else 0
    step_meshes = catalogs.get_best_modl_meshes(cat.step_modl, variant_hash=sv, include_colors=True) if (cat and cat.step_modl[2]) else []
    bot_meshes = catalogs.get_best_modl_meshes(cat.bot_modl, variant_hash=sv, include_colors=True) if (cat and cat.bot_modl[2]) else step_meshes
    land_meshes = catalogs.get_best_modl_meshes(cat.land_modl, variant_hash=sv, include_colors=True) if (cat and cat.land_modl[2]) else []
    is_tiled = bool(cat.is_tiled) if cat else False

    side_pairs_cache: Dict[int, Tuple[list, list]] = {}

    def _get_side_pair_meshes(sp_idx: int) -> Tuple[list, list]:
        if sp_idx not in side_pairs_cache:
            sl_m: list = []
            sr_m: list = []
            if cat and cat.side_pairs and 0 <= sp_idx < len(cat.side_pairs):
                lk, rk = cat.side_pairs[sp_idx]
                if lk[2]:
                    sl_m = catalogs.get_best_modl_meshes(lk, variant_hash=sv)
                if rk[2]:
                    sr_m = catalogs.get_best_modl_meshes(rk, variant_hash=sv)
            side_pairs_cache[sp_idx] = (sl_m, sr_m)
        return side_pairs_cache[sp_idx]

    turn_idx = 0
    for ld in layout["landings"]:
        if ld["is_top"]:
            _place_landing_rect(
                stairs_md, land_meshes, is_tiled,
                ld["cx"], ld["y"] + 0.01, ld["cz"],
                ld["fx"], ld["fz"], ld["rx"], ld["rz"],
                width, 1, mat_key=("stairs",),
            )
        else:
            y_off = 0.002 if (turn_idx % 2 == 0) else 0.004
            turn_idx += 1
            total_w = (2 * width) if ld["is_u"] else width
            v_mid = 0.5 * (ld["v0"] + ld["v1"])
            ex_out = ld["cx"] + ld["fx"] * w_f + ld["rx"] * v_mid
            ez_out = ld["cz"] + ld["fz"] * w_f + ld["rz"] * v_mid
            _place_landing_rect(
                stairs_md, land_meshes, is_tiled,
                ex_out, ld["y"] + y_off, ez_out,
                -ld["fx"], -ld["fz"], -ld["rx"], -ld["rz"],
                total_w, width, mat_key=("stairs",),
            )

    use_bot_modl = _should_use_bot_modl(lot, layout)
    n_segs = len(segs)
    for seg in segs:
        seg_i = seg["seg_i"]
        steps = seg["steps"]
        cx, cz = seg["cx"], seg["cz"]
        cur_y = seg["top_y"]
        fx, fz, rx, rz = seg["fx"], seg["fz"], seg["rx"], seg["rz"]
        top_r, top_l, bot_r, bot_l, flare_side_steps, top_fs, bot_fs = _stair_flare_params(st, n_segs, seg_i)

        for s_idx in range(steps):
            is_last_overall = use_bot_modl and (seg_i == n_segs - 1) and (s_idx == steps - 1)
            use_meshes = bot_meshes if is_last_overall else step_meshes
            step_y_off = 0.01 if (seg_i == 0 and s_idx == 0) else 0.002
            sy_pos = cur_y - (s_idx + 1) * STEP_H + step_y_off
            dist_f = (s_idx + 1) * STEP_D
            scx = cx + fx * dist_f
            scz = cz + fz * dist_f

            flare_l = _flare_curve(s_idx, steps, top_l, bot_l, top_fs, bot_fs)
            flare_r = _flare_curve(s_idx, steps, top_r, bot_r, top_fs, bot_fs)

            if use_meshes:
                has_vc = _has_vertex_colors(use_meshes)
                if is_tiled:
                    for ti in range(width):
                        tile_l = flare_l if ti == 0 else 0.0
                        tile_r = flare_r if ti == width - 1 else 0.0
                        off_r = -w_f * 0.5 + float(ti) - tile_l
                        tile_extra = tile_l + tile_r
                        if tile_extra > RAIL_WALL_EPS:
                            if has_vc:
                                _append_modl_instance(
                                    stairs_md, use_meshes,
                                    scx + rx * off_r, sy_pos, scz + rz * off_r,
                                    fx, fz, rx, rz, 1.0, 1.0, 1.0, mat_key=("stairs",), extra_w=tile_extra,
                                )
                            else:
                                _append_modl_instance(
                                    stairs_md, use_meshes,
                                    scx + rx * off_r, sy_pos, scz + rz * off_r,
                                    fx, fz, rx, rz, 1.0 + tile_extra, 1.0, 1.0, mat_key=("stairs",),
                                )
                        else:
                            _append_modl_instance(
                                stairs_md, use_meshes,
                                scx + rx * off_r, sy_pos, scz + rz * off_r,
                                fx, fz, rx, rz, 1.0, 1.0, 1.0, mat_key=("stairs",),
                            )
                elif has_vc:
                    off_r = -w_f * 0.5 - flare_l
                    _append_modl_instance(
                        stairs_md, use_meshes,
                        scx + rx * off_r, sy_pos, scz + rz * off_r,
                        fx, fz, rx, rz, 1.0, 1.0, 1.0, mat_key=("stairs",), extra_w=(w_f + flare_l + flare_r) - 1.0,
                    )
                else:
                    off_r = -w_f * 0.5 - flare_l
                    _append_modl_instance(
                        stairs_md, use_meshes,
                        scx + rx * off_r, sy_pos, scz + rz * off_r,
                        fx, fz, rx, rz, w_f + flare_l + flare_r, 1.0, 1.0, mat_key=("stairs",),
                    )
                sp_idx = flare_side_steps - steps + s_idx
                if cat and cat.side_pairs and 0 <= sp_idx < len(cat.side_pairs):
                    bonus_l = _flare_side_bonus(s_idx, steps, flare_side_steps, bot_fs, flare_l)
                    bonus_r = _flare_side_bonus(s_idx, steps, flare_side_steps, bot_fs, flare_r)
                    if bonus_l > 0.0 or bonus_r > 0.0:
                        sl_m, sr_m = _get_side_pair_meshes(sp_idx)
                        if sl_m and bonus_l > 0.0:
                            _append_modl_instance(
                                stairs_md, sl_m,
                                scx - rx * (w_f * 0.5 + flare_l), sy_pos, scz - rz * (w_f * 0.5 + flare_l),
                                fx, fz, rx, rz, 1.0, 1.0, 1.0, mat_key=("stairs",),
                            )
                        if sr_m and bonus_r > 0.0:
                            off_sr = w_f * 0.5 + flare_r - SIDE_PAIR_RIGHT_OFFSET
                            _append_modl_instance(
                                stairs_md, sr_m,
                                scx + rx * off_sr, sy_pos, scz + rz * off_sr,
                                fx, fz, rx, rz, 1.0, 1.0, 1.0, mat_key=("stairs",),
                            )
            else:
                _append_box_ts4(
                    stairs_md, scx - rx * (w_f * 0.5 + flare_l), sy_pos, scz - rz * (w_f * 0.5 + flare_l),
                    fx, fz, rx, rz, 0.0, w_f + flare_l + flare_r, 0.0, STEP_H, -STEP_D, 0.0, mat_key=("stairs",),
                )

    if catalogs is not None and key_rail[2] and ((flags16 & 0x0001) or flags16 == 0):
        rail_cat = catalogs.get_railing(key_rail[2])
        has_r = bool(flags16 & 0x0800)
        has_l = bool(flags16 & 0x1000)
        if rail_cat is not None and not has_r and not has_l:
            has_r = has_l = True
        _build_railing_slot(
            layout, rail_cat, catalogs, rails_md, has_r, has_l,
            top_rail_edges=top_rail_edges,
            top_rail_nodes=top_rail_nodes,
            layer0_wall_edges=layer0_wall_edges,
            layer0_wall_nodes=layer0_wall_nodes,
            is_slot3=False,
        )

    if catalogs is not None and key_rail2[2]:
        rail_cat2 = catalogs.get_railing(key_rail2[2])
        has_r2 = bool(flags16 & 0x0080)
        has_l2 = bool(flags16 & 0x0100)
        _build_railing_slot(
            layout, rail_cat2, catalogs, rails_md, has_r2, has_l2,
            top_rail_edges=top_rail_edges,
            top_rail_nodes=top_rail_nodes,
            layer0_wall_edges=layer0_wall_edges,
            layer0_wall_nodes=layer0_wall_nodes,
            is_slot3=True,
        )


def _build_single_ladder(ld: dict, catalogs, ladders_md: MeshData):
    segs = ld.get("segs") or []
    if not segs:
        return
    steps = int(segs[0][0]) & 0x3FF
    if steps <= 0:
        return
    d_idx = int(segs[0][1]) & 7
    fx, fz, rx, rz = _dir_basis(d_idx)
    cx = float(ld["top_x"])
    cz = float(ld["top_z"])
    top_y = float(ld["top_z_m"])
    bot_y = top_y - steps * STEP_H

    key_ld = ld.get("key_stair", (0, 0, 0))
    lcat = catalogs.get_ladder(key_ld[2]) if (catalogs is not None and key_ld[2]) else None
    if lcat is None:
        _append_box_ts4(ladders_md, cx, bot_y, cz, fx, fz, rx, rz, -0.32, -0.26, 0.0, top_y - bot_y + 1.0, 0.0, 0.12, ("ladders",))
        _append_box_ts4(ladders_md, cx, bot_y, cz, fx, fz, rx, rz, 0.26, 0.32, 0.0, top_y - bot_y + 1.0, 0.0, 0.12, ("ladders",))
        return

    m_seg_a = catalogs.get_best_modl_meshes(lcat.modls[0], variant_hash=0) if lcat.modls[0][2] else []
    m_seg_b = catalogs.get_best_modl_meshes(lcat.modls[1], variant_hash=0) if lcat.modls[1][2] else m_seg_a
    m_top = catalogs.get_best_modl_meshes(lcat.modls[2], variant_hash=0) if lcat.modls[2][2] else []
    m_frame = catalogs.get_best_modl_meshes(lcat.modls[3], variant_hash=0) if lcat.modls[3][2] else []

    if m_top:
        _append_modl_instance(ladders_md, m_top, cx, top_y, cz, fx, fz, rx, rz, 1.0, 1.0, 1.0, mat_key=("ladders",))
    if m_frame:
        _append_modl_instance(ladders_md, m_frame, cx, top_y, cz, fx, fz, rx, rz, 1.0, 1.0, 1.0, mat_key=("ladders",))

    y_cur = top_y - 1.0
    n_low = max(0, int(round((y_cur - bot_y) / STEP_H)))
    for k in range(n_low):
        use_m = m_seg_b if (k == n_low - 1 and m_seg_b) else m_seg_a
        _append_modl_instance(ladders_md, use_m, cx, y_cur + 1.0, cz, fx, fz, rx, rz, 1.0, 1.0, 1.0, mat_key=("ladders",))
        y_cur -= STEP_H


def _collect_top_rail_edges(
    lot,
) -> Tuple[
    Dict[int, Set[Tuple[Tuple[int, int], Tuple[int, int], int]]],
    Dict[int, Set[Tuple[int, int]]],
]:
    by_lvl: Dict[int, Set[Tuple[Tuple[int, int], Tuple[int, int], int]]] = defaultdict(set)
    nodes_by_lvl: Dict[int, Set[Tuple[int, int]]] = defaultdict(set)
    for w in getattr(lot, "fences", ()):
        if w.layer != 2 or int(w.style_type) != CAT_CRAL:
            continue
        dx, dy = w.b[0] - w.a[0], w.b[1] - w.a[1]
        steps = max(abs(dx), abs(dy))
        if steps < 1 or not (dx == 0 or dy == 0 or abs(dx) == abs(dy)):
            continue
        sx, sy = dx // steps, dy // steps
        s_inst = int(w.style_inst)
        lvl_set = by_lvl[w.level]
        lvl_nodes = nodes_by_lvl[w.level]
        for k in range(steps):
            pa = (w.a[0] + sx * k, w.a[1] + sy * k)
            pb = (w.a[0] + sx * (k + 1), w.a[1] + sy * (k + 1))
            ua, ub = (pa, pb) if pa <= pb else (pb, pa)
            lvl_set.add((ua, ub, s_inst))
            lvl_nodes.add(pa)
            lvl_nodes.add(pb)
    return by_lvl, nodes_by_lvl


def _collect_layer0_walls(
    lot,
) -> Tuple[
    Dict[int, Dict[Tuple[Tuple[int, int], Tuple[int, int]], List[Tuple[float, float]]]],
    Dict[int, Dict[Tuple[int, int], List[Tuple[float, float]]]],
]:
    edges_by_lvl: Dict[int, Dict[Tuple[Tuple[int, int], Tuple[int, int]], List[Tuple[float, float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    nodes_by_lvl: Dict[int, Dict[Tuple[int, int], List[Tuple[float, float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    blocks_by_lvl: Dict[int, List[Tuple[float, float, float, float, float, list]]] = defaultdict(list)
    for b in getattr(lot, "blocks", ()):
        if b.kind != 0 or not b.contours:
            continue
        pts = b.contours[0].pts
        if len(pts) < 3:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        blocks_by_lvl[b.level].append((min(xs), max(xs), min(ys), max(ys), float(b.floor_z), pts))

    def _edge_wall_bot(level: int, pa: Tuple[int, int], pb: Tuple[int, int]) -> float:
        lblks = blocks_by_lvl.get(level)
        if not lblks:
            return float(lot.level_z(level))
        dx = float(pb[0] - pa[0])
        dy = float(pb[1] - pa[1])
        ln = math.hypot(dx, dy)
        if ln < 1e-6:
            return float(lot.level_z(level))
        mx = (float(pa[0]) + float(pb[0])) * 0.5
        my = (float(pa[1]) + float(pb[1])) * 0.5
        nx, ny = -dy / ln * 0.25, dx / ln * 0.25
        found_z: List[float] = []
        for px, py in ((mx + nx, my + ny), (mx - nx, my - ny)):
            best_fz = None
            for x0, x1, y0, y1, fz, pts in lblks:
                if px < x0 or px > x1 or py < y0 or py > y1:
                    continue
                inside = False
                n = len(pts)
                j = n - 1
                for i in range(n):
                    xi, yi = pts[i]
                    xj, yj = pts[j]
                    if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / (yj - yi + 1e-18) + xi):
                        inside = not inside
                    j = i
                if inside and (best_fz is None or fz > best_fz):
                    best_fz = fz
            if best_fz is not None:
                found_z.append(best_fz)
        if found_z:
            return min(found_z)
        return float(lot.level_z(level))

    for w in list(getattr(lot, "walls", ())) + list(getattr(lot, "partitions", ())):
        if w.layer != 0:
            continue
        dx, dy = w.b[0] - w.a[0], w.b[1] - w.a[1]
        steps = max(abs(dx), abs(dy))
        if steps < 1 or not (dx == 0 or dy == 0 or abs(dx) == abs(dy)):
            continue
        sx, sy = dx // steps, dy // steps
        w_h = float(w.height_m) if (w.height_m is not None and w.height_m > 0.0) else float(lot.wall_height(w.level))
        lvl_edges = edges_by_lvl[w.level]
        lvl_nodes = nodes_by_lvl[w.level]
        for k in range(steps):
            pa = (w.a[0] + sx * k, w.a[1] + sy * k)
            pb = (w.a[0] + sx * (k + 1), w.a[1] + sy * (k + 1))
            ua, ub = (pa, pb) if pa <= pb else (pb, pa)
            w_bot = _edge_wall_bot(w.level, ua, ub)
            span = (w_bot, w_bot + w_h)
            lvl_edges[(ua, ub)].append(span)
            lvl_nodes[pa].append(span)
            lvl_nodes[pb].append(span)
    return edges_by_lvl, nodes_by_lvl


def build_stairs_and_ladders(lot, level: int) -> Tuple[MeshData, MeshData, MeshData]:
    stairs_md = MeshData(name=f"Sims4_Stairs_L{level}", level=level, category="stairs")
    rails_md = MeshData(name=f"Sims4_Railings_L{level}", level=level, category="railings")
    ladders_md = MeshData(name=f"Sims4_Ladders_L{level}", level=level, category="ladders")

    catalogs = getattr(lot, "catalogs", None)
    level_layouts: List[dict] = []
    top_rail_edges, top_rail_nodes = _collect_top_rail_edges(lot)
    layer0_wall_edges, layer0_wall_nodes = _collect_layer0_walls(lot)

    for st in getattr(lot, "stairs", ()):
        if _stair_collection_level(lot, st) != level:
            continue
        layout = compute_stair_layout(st)
        if layout is None:
            continue
        level_layouts.append(layout)
        _build_single_stair(
            layout, catalogs, stairs_md, rails_md,
            top_rail_edges=top_rail_edges,
            top_rail_nodes=top_rail_nodes,
            layer0_wall_edges=layer0_wall_edges,
            layer0_wall_nodes=layer0_wall_nodes,
            lot=lot,
        )

    if level_layouts:
        _build_stair_replace_walls(lot, level, level_layouts, stairs_md, catalogs=catalogs)

    for ld in getattr(lot, "ladders", ()):
        if _stair_collection_level(lot, ld) != level:
            continue
        _build_single_ladder(ld, catalogs, ladders_md)

    return stairs_md, rails_md, ladders_md
