# -*- coding: utf-8 -*-

import dataclasses
import math
import struct
from collections import defaultdict
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

from ..config import (
    CURVED_JUNCTION_GUARD_M,
    CURVED_VENT_ARC_FACTOR,
    DEFAULT_EXT_TRIM_INST,
    EMPTY_FRIEZE_INST,
    FOUNTAIN_KIND,
    POOL_FND_TERRAIN_EPS,
    POOL_KIND,
    TRIM_X_OFFSET_EXT,
    TRIM_X_OFFSET_FOUND,
    TRIM_X_OFFSET_FRIEZE,
    TRIM_X_OFFSET_HALFWALL,
    TRIM_X_OFFSET_PLAT,
)
from .boxes import (
    _arc_chord_unit_pts,
    _block_polys_2d,
    _build_level_block_cache,
    _find_block_at,
    _point_in_block,
    _quarter_centroid,
    _quarter_tri,
    is_stilt_foundation,
)
from .curved import arc_sample_points
from .mesh_data import MeshData, s4_mat_key, expand_contour_with_arcs, point_in_poly, poly_signed_area
from .stairs import compute_stair_layout



def _prepare_profile(
    pts: Sequence[Tuple[float, float, float]],
    z_anchor: float,
    z_min_stretch: Optional[float] = None,
    pushed_in: bool = False,
    x_clamp: float = 0.01,
) -> List[Tuple[float, float]]:
    if len(pts) < 2:
        return []

    raw: List[Tuple[float, float]] = []
    for x, y, _v in pts:
        xf = min(float(x), x_clamp) if pushed_in else float(x)
        raw.append((xf, float(y)))

    if z_min_stretch is None:
        return raw

    y_cut = float(z_min_stretch) - float(z_anchor)
    if y_cut >= raw[0][1] - 1e-4:
        return []

    out: List[Tuple[float, float]] = []
    clipped = False
    for i, (x, y) in enumerate(raw):
        if y < y_cut:
            if i > 0:
                px, py = raw[i - 1]
                dy = y - py
                if abs(dy) > 1e-6:
                    t = max(0.0, min(1.0, (y_cut - py) / dy))
                    cx = px + (x - px) * t
                else:
                    cx = x
                out.append((cx, y_cut))
            else:
                out.append((x, y_cut))
            clipped = True
            break
        out.append((x, y))

    if not clipped and out and out[-1][1] > y_cut + 1e-4:
        out.append((out[-1][0], y_cut))

    return out if len(out) >= 2 else []


def _miter_2d(
    n_prev: Tuple[float, float],
    n_next: Tuple[float, float],
    max_miter: float = 2.5,
) -> Tuple[float, float]:
    mx = n_prev[0] + n_next[0]
    my = n_prev[1] + n_next[1]
    denom = mx * n_prev[0] + my * n_prev[1]
    if denom < 0.15:
        ln = math.hypot(mx, my)
        if ln < 1e-6:
            return n_next
        s = min(max_miter, 1.0 / max(0.15, ln))
        return (mx / ln * s, my / ln * s)
    vx, vy = mx / denom, my / denom
    mlen = math.hypot(vx, vy)
    if mlen > max_miter:
        s = max_miter / mlen
        vx *= s
        vy *= s
    return (vx, vy)


def _prepare_profile_uv(
    pts: Sequence[Tuple[float, float, float]],
    modes: Optional[Sequence[float]],
    z_anchor: float,
    z_min_stretch: Optional[float] = None,
    pushed_in: bool = False,
    x_clamp: float = 0.01,
    z_max_clip: Optional[float] = None,
    close_profile: bool = False,
) -> Tuple[List[Tuple[float, float]], List[float], List[float]]:
    if len(pts) < 2:
        return [], [], []

    in_modes = list(modes) if (modes and len(modes) == len(pts)) else [0.0] * len(pts)
    raw: List[Tuple[float, float, float, float]] = []
    for (x, y, v), m in zip(pts, in_modes):
        xf = min(float(x), x_clamp) if pushed_in else float(x)
        raw.append((xf, float(y), float(v), float(m)))

    if z_max_clip is not None:
        y_top = float(z_max_clip) - float(z_anchor)
        if y_top < raw[0][1] - 1e-4:
            if y_top <= raw[-1][1] + 1e-4:
                return [], [], []
            clipped_top: List[Tuple[float, float, float, float]] = []
            started = False
            for i, (x, y, v, m) in enumerate(raw):
                if not started:
                    if y <= y_top:
                        if i > 0:
                            px, py, pv, pm = raw[i - 1]
                            dy = y - py
                            if abs(dy) > 1e-6:
                                t = max(0.0, min(1.0, (y_top - py) / dy))
                                cx = px + (x - px) * t
                                cv = pv + (v - pv) * t
                                cm = pm + (m - pm) * t
                            else:
                                cx, cv, cm = x, v, m
                            clipped_top.append((cx, y_top, cv, cm))
                        started = True
                        if y < y_top - 1e-6:
                            clipped_top.append((x, y, v, m))
                        elif not clipped_top:
                            clipped_top.append((x, y_top, v, m))
                else:
                    clipped_top.append((x, y, v, m))
            if len(clipped_top) < 2:
                return [], [], []
            raw = clipped_top

    def _maybe_close(seq: List[Tuple[float, float, float, float]]) -> List[Tuple[float, float, float, float]]:
        if close_profile and not pushed_in and len(seq) >= 2:
            p0 = seq[0]
            pn = seq[-1]
            if (pn[0] - p0[0]) ** 2 + (pn[1] - p0[1]) ** 2 > 1e-8:
                seq = list(seq) + [p0]
        return seq

    if z_min_stretch is None:
        raw = _maybe_close(raw)
        return [(p[0], p[1]) for p in raw], [p[2] for p in raw], [p[3] for p in raw]

    y_cut = float(z_min_stretch) - float(z_anchor)
    if y_cut >= raw[0][1] - 1e-4:
        return [], [], []

    out: List[Tuple[float, float, float, float]] = []
    clipped = False
    for i, (x, y, v, m) in enumerate(raw):
        if y < y_cut:
            if i > 0:
                px, py, pv, pm = raw[i - 1]
                dy = y - py
                if abs(dy) > 1e-6:
                    t = max(0.0, min(1.0, (y_cut - py) / dy))
                    cx = px + (x - px) * t
                    cv = pv + (v - pv) * t
                    cm = pm + (m - pm) * t
                else:
                    cx, cv, cm = x, v, m
                out.append((cx, y_cut, cv, cm))
            else:
                out.append((x, y_cut, v, m))
            clipped = True
            break
        out.append((x, y, v, m))

    if not clipped and out and out[-1][1] > y_cut + 1e-4:
        lx, ly, lv, lm = out[-1]
        if ly <= -0.99 and y_cut < ly - 1e-3:
            cur_y = ly
            while cur_y - 1.0 > y_cut + 1e-4:
                cur_y -= 1.0
                out.append((lx, cur_y, 1.0, lm))
                out.append((lx, cur_y, 0.5, lm))
            rem = cur_y - y_cut
            out.append((lx, y_cut, 0.5 + 0.5 * rem, lm))
        else:
            out.append((lx, y_cut, lv, lm))

    if len(out) < 2:
        return [], [], []
    out = _maybe_close(out)
    return [(p[0], p[1]) for p in out], [p[2] for p in out], [p[3] for p in out]


def _compute_trim_run_us(
    pts: Sequence[Tuple[float, float]],
    is_closed: bool,
    fit_u: bool = False,
) -> Tuple[List[float], float]:
    n = len(pts)
    if n < 2:
        return [0.0] * n, 0.0
    n_segs = n if is_closed else (n - 1)
    raw_lens: List[float] = []
    lens: List[float] = []
    for i in range(n_segs):
        a = pts[i]
        b = pts[(i + 1) % n]
        rl = math.hypot(b[0] - a[0], b[1] - a[1])
        raw_lens.append(rl)
        lens.append(0.15 if rl < 0.001 else rl)

    if fit_u and n_segs >= 1:
        run_start = 0
        for i in range(n_segs):
            is_corner = (i == n_segs - 1) or (raw_lens[i] < 0.001)
            if not is_corner:
                l0, l1 = raw_lens[i], raw_lens[(i + 1) % n_segs]
                if l1 < 0.001:
                    is_corner = True
                elif l0 > 1e-5 and l1 > 1e-5:
                    a0, b0 = pts[i], pts[(i + 1) % n]
                    a1, b1 = pts[(i + 1) % n], pts[(i + 2) % n]
                    dot = ((b0[0] - a0[0]) * (b1[0] - a1[0]) + (b0[1] - a0[1]) * (b1[1] - a1[1])) / (l0 * l1)
                    if dot < 0.8:
                        is_corner = True
            if is_corner:
                total = sum(lens[run_start:i + 1])
                if total > 0.5:
                    scale = round(total) / total
                    for j in range(run_start, i + 1):
                        lens[j] *= scale
                run_start = i + 1

    us = [0.0]
    for i in range(n_segs - (1 if is_closed else 0)):
        us.append(us[-1] + lens[i])
    total_closed = (us[-1] + lens[-1]) if is_closed else us[-1]
    return us, total_closed


def _trim_mat_uv_params(catalogs, cat, fallback_key: tuple) -> Tuple[tuple, float, float, int]:
    info = catalogs.get_trim_material(cat) if (catalogs is not None and cat is not None) else None
    if info is None:
        return fallback_key, 1.0, 1.0, 0
    du, dv = info.diffuse_uv_scale
    su = float(du) if abs(du) > 1e-6 else 1.0
    sv = float(dv) if abs(dv) > 1e-6 else 1.0
    return s4_mat_key(info, fallback_key), su, sv, int(getattr(info, "uv_mode", 0))


def _halfwall_trim_masked_mat_key(catalogs, cat, fallback_key: tuple) -> Optional[tuple]:
    info = catalogs.get_trim_material(cat) if (catalogs is not None and cat is not None) else None
    if info is None:
        return None
    if int(getattr(info, "uv_mode", 0)) == 0:
        return None
    m_inst = int(getattr(info, "masked_diffuse_inst", 0))
    if not m_inst:
        return None
    m_grp = int(getattr(info, "masked_diffuse_grp", 0))
    m_info = dataclasses.replace(info, diffuse_inst=m_inst, diffuse_grp=m_grp)
    return s4_mat_key(m_info, fallback_key)


def _extrude_trim_run(
    md: MeshData,
    pts: Sequence[Tuple[float, float]],
    is_closed: bool,
    prof_xy: Sequence[Tuple[float, float]],
    z_anchor: float,
    mat_key: tuple,
    cap_ends: bool = True,
    z_bot_fn: Optional[Callable[[float, float], float]] = None,
    prof_vs: Optional[Sequence[float]] = None,
    prof_modes: Optional[Sequence[float]] = None,
    uv_mode: int = 0,
    fit_u: bool = False,
    uv_scale: Tuple[float, float] = (1.0, 1.0),
    start_tangent: Optional[Tuple[float, float]] = None,
    end_tangent: Optional[Tuple[float, float]] = None,
    masked_mat_key: Optional[tuple] = None,
):
    n_pts = len(pts)
    n_prof = len(prof_xy)
    if n_pts < 2 or n_prof < 2:
        return

    n_segs = n_pts if is_closed else (n_pts - 1)
    seg_n: List[Tuple[float, float]] = []
    for i in range(n_segs):
        a = pts[i]
        b = pts[(i + 1) % n_pts]
        dx = b[0] - a[0]
        dy = b[1] - a[1]
        ln = math.hypot(dx, dy)
        if ln < 1e-6:
            seg_n.append((0.0, 0.0))
        else:
            seg_n.append((dy / ln, -dx / ln))

    miters: List[Tuple[float, float]] = []
    for i in range(n_pts):
        if is_closed:
            np_ = seg_n[(i - 1) % n_segs]
            nn_ = seg_n[i % n_segs]
            miters.append(_miter_2d(np_, nn_))
        else:
            if i == 0:
                if start_tangent is not None:
                    st_ln = math.hypot(start_tangent[0], start_tangent[1])
                    if st_ln > 1e-6:
                        n_st = (start_tangent[1] / st_ln, -start_tangent[0] / st_ln)
                        miters.append(_miter_2d(n_st, seg_n[0]))
                    else:
                        miters.append(seg_n[0])
                else:
                    miters.append(seg_n[0])
            elif i == n_pts - 1:
                if end_tangent is not None:
                    et_ln = math.hypot(end_tangent[0], end_tangent[1])
                    if et_ln > 1e-6:
                        n_et = (end_tangent[1] / et_ln, -end_tangent[0] / et_ln)
                        miters.append(_miter_2d(seg_n[-1], n_et))
                    else:
                        miters.append(seg_n[-1])
                else:
                    miters.append(seg_n[-1])
            else:
                miters.append(_miter_2d(seg_n[i - 1], seg_n[i]))

    z_bots: Optional[List[float]] = None
    if z_bot_fn is not None:
        z_bots = [min(float(z_bot_fn(p[0], p[1])), z_anchor + prof_xy[0][1] - 1e-3) for p in pts]

    if not is_closed and cap_ends:
        run_pts: List[Tuple[float, float]] = [pts[0]] + list(pts) + [pts[-1]]
        run_miters: List[Tuple[float, float]] = [(0.0, 0.0)] + list(miters) + [(0.0, 0.0)]
        run_z_bots: Optional[List[float]] = ([z_bots[0]] + z_bots + [z_bots[-1]]) if z_bots is not None else None
    else:
        run_pts = list(pts)
        run_miters = list(miters)
        run_z_bots = z_bots

    n_run_pts = len(run_pts)
    n_run_segs = n_run_pts if is_closed else (n_run_pts - 1)

    rings: List[List[Tuple[float, float, float]]] = []
    for i, p in enumerate(run_pts):
        mx, my = run_miters[i]
        ring: List[Tuple[float, float, float]] = []
        zb = run_z_bots[i] if run_z_bots is not None else None
        for k, (x, y) in enumerate(prof_xy):
            z = z_anchor + y
            if zb is not None:
                if k == n_prof - 1:
                    z = min(z, zb)
                elif z < zb:
                    z = zb
            ring.append((p[0] + mx * x, p[1] + my * x, z))
        rings.append(ring)

    us, u_closed = _compute_trim_run_us(run_pts, is_closed, fit_u=fit_u)
    su, sv = uv_scale
    vs = list(prof_vs) if (prof_vs is not None and len(prof_vs) == n_prof) else [float(k) / max(1, n_prof - 1) for k in range(n_prof)]
    modes = list(prof_modes) if (prof_modes is not None and len(prof_modes) == n_prof) else [0.0] * n_prof

    for i in range(n_run_segs):
        nxt = (i + 1) % n_run_pts
        r0 = rings[i]
        r1 = rings[nxt]
        dx_seg = run_pts[nxt][0] - run_pts[i][0]
        dy_seg = run_pts[nxt][1] - run_pts[i][1]
        sln_seg = math.hypot(dx_seg, dy_seg)
        dnx_seg = run_miters[nxt][0] - run_miters[i][0]
        dny_seg = run_miters[nxt][1] - run_miters[i][1]
        dn_seg = math.hypot(dnx_seg, dny_seg)
        if sln_seg < 1e-6 and dn_seg < 1e-6:
            continue
        is_cap_seg = (sln_seg < 0.001)
        u0 = us[i]
        u1 = u_closed if (is_closed and i == n_run_pts - 1) else us[nxt]
        for k in range(n_prof - 1):
            v0t = r0[k]
            v0b = r0[k + 1]
            v1b = r1[k + 1]
            v1t = r1[k]
            if (
                abs(prof_xy[k][0] - prof_xy[k + 1][0]) < 1e-6
                and abs(v0t[2] - v0b[2]) < 1e-6
                and abs(v1t[2] - v1b[2]) < 1e-6
            ):
                continue
            if is_cap_seg and abs(prof_xy[k][0]) < 1e-6 and abs(prof_xy[k + 1][0]) < 1e-6:
                continue
            if run_z_bots is not None:
                zb0 = run_z_bots[i]
                zb1 = run_z_bots[nxt]
                zt_raw = z_anchor + prof_xy[k][1]
                if zt_raw <= zb0 + 1e-6 and zt_raw <= zb1 + 1e-6:
                    continue
            quad = (v0t, v0b, v1b, v1t)
            use_plan_k = uv_mode in (1, 2) and modes[k] > 0.5
            use_plan_k1 = uv_mode in (1, 2) and modes[k + 1] > 0.5
            _plan_uv = None
            if use_plan_k or use_plan_k1:
                if uv_mode == 2:
                    dx_ts4 = run_pts[nxt][1] - run_pts[i][1]
                    dz_ts4 = run_pts[nxt][0] - run_pts[i][0]
                    sln = math.hypot(dx_ts4, dz_ts4)
                    if sln < 0.001:
                        dnx_ts4 = run_miters[nxt][1] - run_miters[i][1]
                        dnz_ts4 = run_miters[nxt][0] - run_miters[i][0]
                        nln = math.hypot(dnx_ts4, dnz_ts4)
                        if nln > 1e-6:
                            tx, tz = dnx_ts4 / nln, dnz_ts4 / nln
                        else:
                            tx, tz = 1.0, 0.0
                    else:
                        tx, tz = dx_ts4 / sln, dz_ts4 / sln
                    s_sum = tx + tz
                    if abs(s_sum) <= 1.52588e-5:
                        if tz > 0.0:
                            tx, tz = -tx, -tz
                    elif s_sum < 0.0:
                        tx, tz = -tx, -tz
                    su_plan = 1.0 if masked_mat_key is not None else su
                    def _plan_uv(vpt: Tuple[float, float, float]) -> Tuple[float, float]:
                        u_dx = vpt[1] * tx + vpt[0] * tz + 64.0
                        v_dx = vpt[1] * tz - vpt[0] * tx + 64.0
                        return (u_dx * su_plan, 1.0 - v_dx * sv)
                else:
                    su_plan = 1.0 if masked_mat_key is not None else su
                    def _plan_uv(vpt: Tuple[float, float, float]) -> Tuple[float, float]:
                        return (vpt[1] * su_plan, 1.0 - vpt[0] * sv)

            if not (use_plan_k and use_plan_k1):
                vt_base = (1.0 - vs[k]) * sv
                vb_base = (1.0 - vs[k + 1]) * sv
                if run_z_bots is not None:
                    zt_raw = z_anchor + prof_xy[k][1]
                    zb_raw = z_anchor + prof_xy[k + 1][1]
                    dz_raw = zb_raw - zt_raw
                    is_vert = abs(prof_xy[k][0] - prof_xy[k + 1][0]) < 1e-4
                    if abs(dz_raw) > 1e-6:
                        dv_dz = (vb_base - vt_base) / dz_raw
                        def _interp_v(z_val: float) -> float:
                            if is_vert:
                                return vt_base + (z_val - zt_raw) * dv_dz
                            t = max(0.0, min(1.0, (z_val - zt_raw) / dz_raw))
                            return vt_base + (vb_base - vt_base) * t
                        vt0 = _interp_v(v0t[2])
                        vb0 = _interp_v(v0b[2])
                        vb1 = _interp_v(v1b[2])
                        vt1 = _interp_v(v1t[2])
                    else:
                        vt0, vb0, vb1, vt1 = vt_base, vb_base, vb_base, vt_base
                else:
                    vt0, vb0, vb1, vt1 = vt_base, vb_base, vb_base, vt_base
                uv_prof = [(u0 * su, vt0), (u0 * su, vb0), (u1 * su, vb1), (u1 * su, vt1)]
            else:
                uv_prof = None

            uv_q = [
                _plan_uv(v0t) if use_plan_k else uv_prof[0],
                _plan_uv(v0b) if use_plan_k1 else uv_prof[1],
                _plan_uv(v1b) if use_plan_k1 else uv_prof[2],
                _plan_uv(v1t) if use_plan_k else uv_prof[3],
            ]

            face_mat_key = (
                masked_mat_key
                if (masked_mat_key is not None and uv_mode != 0 and modes[k] > 0.5 and modes[k + 1] > 0.5)
                else mat_key
            )

            if is_cap_seg and abs(prof_xy[k][0]) < 1e-6:
                md.add_face((v0t, v0b, v1b), uv_pts=(uv_q[0], uv_q[1], uv_q[2]), mat_key=face_mat_key)
            elif is_cap_seg and abs(prof_xy[k + 1][0]) < 1e-6:
                md.add_face((v0t, v0b, v1t), uv_pts=(uv_q[0], uv_q[1], uv_q[3]), mat_key=face_mat_key)
            else:
                md.add_face(quad, uv_pts=uv_q, mat_key=face_mat_key)



def _expand_contour_with_edge_styles(
    contour,
    inward: bool = False,
    block_id: Optional[int] = None,
    level_arcs: Optional[Sequence[object]] = None,
) -> List[Tuple[Tuple[float, float], Tuple[float, float], Dict[str, int]]]:
    pts = contour.pts
    n = len(pts)
    if n < 3:
        return []

    raw_f = [(float(p[0]), float(p[1])) for p in pts]
    area = poly_signed_area(raw_f)
    need_rev = (area < 0.0) if not inward else (area > 0.0)

    arc_by_chord: Dict[Tuple[Tuple[int, int], Tuple[int, int]], object] = {}
    arc_skip: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()
    for arc in getattr(contour, "arcs", ()):
        if len(arc.chord_edges) == 3:
            c0, c1, c2 = arc.chord_edges
            arc_by_chord[c0] = arc
            arc_skip.add(c1)
            arc_skip.add(c2)

    raw_tags = getattr(contour, "edge_tags", ())

    ext_repl: Dict[int, Tuple[List[Tuple[float, float]], Dict[str, int]]] = {}
    ext_skip: Set[int] = set()
    unit_edges: List[Tuple[Tuple[int, int], Tuple[int, int], Dict[str, int], Optional[int], bool]] = []
    if level_arcs and block_id is not None:
        cx0 = min(p[0] for p in pts)
        cx1 = max(p[0] for p in pts)
        cy0 = min(p[1] for p in pts)
        cy1 = max(p[1] for p in pts)
        ext_cands = [
            a for a in level_arcs
            if a.block_id != block_id and a.edge_tag in (2, 3)
            and all(cx0 <= p[0] <= cx1 and cy0 <= p[1] <= cy1 for p in a.pts)
        ]
        if ext_cands:
            i = 0
            while i < n:
                p0 = pts[i]
                p1 = pts[(i + 1) % n]
                st = contour.styles[i] if i < len(contour.styles) else {}
                etag = raw_tags[i] if i < len(raw_tags) else None
                ch = (p0, p1)
                if ch in arc_by_chord or ch in arc_skip:
                    unit_edges.append((p0, p1, st, etag, True))
                else:
                    dx, dy = int(p1[0] - p0[0]), int(p1[1] - p0[1])
                    steps = max(abs(dx), abs(dy))
                    if steps >= 1 and (dx == 0 or dy == 0 or abs(dx) == abs(dy)):
                        sx, sy = dx // steps, dy // steps
                        for k in range(steps):
                            u0 = (int(p0[0] + sx * k), int(p0[1] + sy * k))
                            u1 = (int(p0[0] + sx * (k + 1)), int(p0[1] + sy * (k + 1)))
                            unit_edges.append((u0, u1, st, etag, False))
                    else:
                        unit_edges.append((p0, p1, st, etag, False))
                i += 1
            m_u = len(unit_edges)
            for ext_arc in ext_cands:
                fwd = _arc_chord_unit_pts(ext_arc)
                L = len(fwd) - 1
                if L < 3 or L > m_u:
                    continue
                for seq, is_rev in ((fwd, False), (list(reversed(fwd)), True)):
                    matched = False
                    for s in range(m_u):
                        if unit_edges[s][4] or unit_edges[s][0] != seq[0]:
                            continue
                        span = [(s + k) % m_u for k in range(L)]
                        if any(idx in ext_skip or unit_edges[idx][4] for idx in span):
                            continue
                        if all(unit_edges[(s + k) % m_u][0] == seq[k] and unit_edges[(s + k) % m_u][1] == seq[k + 1] for k in range(L)):
                            apts = arc_sample_points(ext_arc)
                            if is_rev:
                                apts = list(reversed(apts))
                            arc_styles = getattr(ext_arc, "styles", None) or {}
                            st_base = unit_edges[s][2]
                            st_arc = dict(st_base)
                            st_arc["_is_arc"] = 1
                            eff_rev = (is_rev != need_rev)
                            st_arc["_arc_out_wall"] = int(arc_styles.get("wall_a" if eff_rev else "wall_b", 0) or 0)
                            st_arc["_edge_tag"] = ext_arc.edge_tag
                            ext_repl[s] = (apts, st_arc)
                            ext_skip.update(span)
                            matched = True
                            break
                    if matched:
                        break

    edges: List[Tuple[Tuple[float, float], Tuple[float, float], Dict[str, int]]] = []
    if ext_repl:
        for s, (u0, u1, st, etag, is_own_arc) in enumerate(unit_edges):
            if s in ext_repl:
                apts, st_arc = ext_repl[s]
                for k in range(len(apts) - 1):
                    edges.append((apts[k], apts[k + 1], st_arc))
            elif s in ext_skip:
                continue
            elif is_own_arc:
                ch = (u0, u1)
                if ch in arc_by_chord:
                    arc = arc_by_chord[ch]
                    arc_pts = arc_sample_points(arc)
                    arc_styles = getattr(arc, "styles", None) or {}
                    st_arc = dict(st)
                    st_arc["_is_arc"] = 1
                    st_arc["_arc_out_wall"] = int(arc_styles.get("wall_a" if need_rev else "wall_b", 0) or 0)
                    if etag is not None:
                        st_arc["_edge_tag"] = etag
                    for k in range(len(arc_pts) - 1):
                        edges.append((arc_pts[k], arc_pts[k + 1], st_arc))
            else:
                st_lin = dict(st) if etag is not None else st
                if etag is not None:
                    st_lin["_edge_tag"] = etag
                edges.append(((float(u0[0]), float(u0[1])), (float(u1[0]), float(u1[1])), st_lin))
    else:
        i = 0
        while i < n:
            p0 = pts[i]
            p1 = pts[(i + 1) % n]
            st = contour.styles[i] if i < len(contour.styles) else {}
            etag = raw_tags[i] if i < len(raw_tags) else None
            ch = (p0, p1)
            if ch in arc_by_chord:
                arc = arc_by_chord[ch]
                arc_pts = arc_sample_points(arc)
                arc_styles = getattr(arc, "styles", None) or {}
                st_arc = dict(st)
                st_arc["_is_arc"] = 1
                st_arc["_arc_out_wall"] = int(arc_styles.get("wall_a" if need_rev else "wall_b", 0) or 0)
                if etag is not None:
                    st_arc["_edge_tag"] = etag
                for k in range(len(arc_pts) - 1):
                    edges.append((arc_pts[k], arc_pts[k + 1], st_arc))
                i += 1
            elif ch in arc_skip:
                i += 1
            else:
                st_lin = dict(st) if etag is not None else st
                if etag is not None:
                    st_lin["_edge_tag"] = etag
                edges.append(((float(p0[0]), float(p0[1])), (float(p1[0]), float(p1[1])), st_lin))
                i += 1

    if need_rev:
        edges = [(b, a, st) for (a, b, st) in reversed(edges)]

    n_e = len(edges)
    if n_e >= 2 and any(e[2].get("_is_arc") for e in edges):
        guarded: List[Tuple[Tuple[float, float], Tuple[float, float], Dict[str, int]]] = []
        g_m = CURVED_JUNCTION_GUARD_M
        for idx in range(n_e):
            a, b, st = edges[idx]
            if st.get("_is_arc"):
                guarded.append((a, b, st))
                continue
            prev_arc = bool(edges[(idx - 1) % n_e][2].get("_is_arc"))
            next_arc = bool(edges[(idx + 1) % n_e][2].get("_is_arc"))
            dx, dy = b[0] - a[0], b[1] - a[1]
            ln = math.hypot(dx, dy)
            if (prev_arc or next_arc) and ln > 1e-6:
                ux, uy = dx / ln, dy / ln
                cur = a
                if prev_arc and ln > g_m:
                    p_g1 = (a[0] + ux * g_m, a[1] + uy * g_m)
                    guarded.append((cur, p_g1, st))
                    cur = p_g1
                if next_arc and ln > g_m and (not prev_arc or ln > 2.0 * g_m):
                    p_g2 = (b[0] - ux * g_m, b[1] - uy * g_m)
                    guarded.append((cur, p_g2, st))
                    guarded.append((p_g2, b, st))
                else:
                    guarded.append((cur, b, st))
            else:
                guarded.append((a, b, st))
        edges = guarded

    return edges


def _subdivide_edge_1m(
    a: Tuple[float, float],
    b: Tuple[float, float],
) -> List[Tuple[Tuple[float, float], Tuple[float, float]]]:
    dist = math.hypot(b[0] - a[0], b[1] - a[1])
    if dist <= 1.05:
        return [(a, b)]
    n = max(1, int(round(dist)))
    pts = [(a[0] + (b[0] - a[0]) * (k / n), a[1] + (b[1] - a[1]) * (k / n)) for k in range(n + 1)]
    return [(pts[k], pts[k + 1]) for k in range(n)]


def _group_edge_runs(
    tagged_edges: List[Tuple[Tuple[float, float], Tuple[float, float], object]],
) -> List[Tuple[List[Tuple[float, float]], bool, object]]:
    if not tagged_edges:
        return []

    n = len(tagged_edges)
    first_tag = tagged_edges[0][2]
    if first_tag is not None and all(e[2] == first_tag for e in tagged_edges):
        closed = True
        for i in range(n):
            a_end = tagged_edges[i][1]
            b_start = tagged_edges[(i + 1) % n][0]
            if math.hypot(a_end[0] - b_start[0], a_end[1] - b_start[1]) > 1e-4:
                closed = False
                break
        if closed:
            return [([e[0] for e in tagged_edges], True, first_tag)]

    runs: List[Tuple[List[Tuple[float, float]], bool, object]] = []
    cur_pts: List[Tuple[float, float]] = []
    cur_tag = None

    for a, b, tag in tagged_edges:
        if tag is None:
            if cur_pts:
                runs.append((cur_pts, False, cur_tag))
                cur_pts = []
                cur_tag = None
            continue
        if cur_pts and tag == cur_tag and math.hypot(cur_pts[-1][0] - a[0], cur_pts[-1][1] - a[1]) <= 1e-4:
            cur_pts.append(b)
        else:
            if cur_pts:
                runs.append((cur_pts, False, cur_tag))
            cur_pts = [a, b]
            cur_tag = tag

    if cur_pts:
        runs.append((cur_pts, False, cur_tag))

    if len(runs) >= 2 and runs[0][2] == runs[-1][2]:
        p_last = runs[-1][0][-1]
        p_first = runs[0][0][0]
        if math.hypot(p_last[0] - p_first[0], p_last[1] - p_first[1]) <= 1e-4:
            merged_pts = runs[-1][0][:-1] + runs[0][0]
            runs[0] = (merged_pts, False, runs[0][2])
            runs.pop()

    return runs


def _chain_directed_edges(
    edges: Sequence[Tuple[Tuple[float, float], Tuple[float, float]]],
    tol: float = 1e-3,
) -> List[Tuple[List[Tuple[float, float]], bool]]:
    if not edges:
        return []

    def _qpt(p: Tuple[float, float]) -> Tuple[int, int]:
        inv = 1.0 / tol
        return (int(round(p[0] * inv)), int(round(p[1] * inv)))

    seen_dir: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()
    segs: List[Tuple[Tuple[float, float], Tuple[float, float], Tuple[int, int], Tuple[int, int]]] = []
    out_adj: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    in_deg: Dict[Tuple[int, int], int] = defaultdict(int)
    out_deg: Dict[Tuple[int, int], int] = defaultdict(int)

    for a, b in edges:
        qa = _qpt(a)
        qb = _qpt(b)
        if qa == qb:
            continue
        key = (qa, qb)
        if key in seen_dir:
            continue
        seen_dir.add(key)
        idx = len(segs)
        segs.append((a, b, qa, qb))
        out_adj[qa].append(idx)
        out_deg[qa] += 1
        in_deg[qb] += 1

    if not segs:
        return []

    used = [False] * len(segs)

    def _pick_next(cur_q: Tuple[int, int], prev_dx: float, prev_dy: float) -> Optional[int]:
        cands = [i for i in out_adj.get(cur_q, ()) if not used[i]]
        if not cands:
            return None
        if len(cands) == 1:
            return cands[0]
        prev_ang = math.atan2(prev_dy, prev_dx)
        best_i = cands[0]
        best_turn = 1e9
        for i in cands:
            sa, sb, _qa, _qb = segs[i]
            ang = math.atan2(sb[1] - sa[1], sb[0] - sa[0])
            turn = (ang - prev_ang + math.pi) % (2.0 * math.pi) - math.pi
            if turn < best_turn:
                best_turn = turn
                best_i = i
        return best_i

    def _trace(start_idx: int) -> Tuple[List[Tuple[float, float]], bool]:
        used[start_idx] = True
        a0, b0, qa0, qb0 = segs[start_idx]
        pts: List[Tuple[float, float]] = [a0, b0]
        cur_q = qb0
        prev_dx = b0[0] - a0[0]
        prev_dy = b0[1] - a0[1]
        while True:
            if cur_q == qa0:
                pts.pop()
                return (pts, True)
            nxt = _pick_next(cur_q, prev_dx, prev_dy)
            if nxt is None:
                return (pts, False)
            used[nxt] = True
            na, nb, _nqa, nqb = segs[nxt]
            pts.append(nb)
            prev_dx = nb[0] - na[0]
            prev_dy = nb[1] - na[1]
            cur_q = nqb

    runs: List[Tuple[List[Tuple[float, float]], bool]] = []
    for i, (_a, _b, qa, _qb) in enumerate(segs):
        if used[i]:
            continue
        if in_deg[qa] < out_deg[qa]:
            runs.append(_trace(i))
    for i, (_a, _b, qa, _qb) in enumerate(segs):
        if not used[i] and out_deg[qa] == 1:
            runs.append(_trace(i))
    for i in range(len(segs)):
        if not used[i]:
            runs.append(_trace(i))
    return runs



def _clip_tri_z_max(
    v0: Tuple[float, float, float],
    v1: Tuple[float, float, float],
    v2: Tuple[float, float, float],
    z_max: float,
) -> List[Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]]:
    poly = [v0, v1, v2]
    out: List[Tuple[float, float, float]] = []
    n = 3
    for i in range(n):
        a = poly[i]
        b = poly[(i + 1) % n]
        da = z_max - a[2]
        db = z_max - b[2]
        if da >= 0.0:
            out.append(a)
            if db < 0.0:
                t = da / (da - db)
                out.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, z_max))
        elif db >= 0.0:
            t = da / (da - db)
            out.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, z_max))
    if len(out) < 3:
        return []
    if len(out) == 3:
        return [(out[0], out[1], out[2])]
    return [(out[0], out[1], out[2]), (out[0], out[2], out[3])]


def _place_stilt_modl(
    md: MeshData,
    modl_meshes,
    px: float,
    py: float,
    z_base: float,
    z_top: float,
    rot_z: float,
    mat_key: tuple,
):
    if z_top <= z_base + 0.02 or not modl_meshes:
        return
    c = math.cos(rot_z)
    s = math.sin(rot_z)
    for verts, faces, uvs, mat_info in modl_meshes:
        mk = s4_mat_key(mat_info, mat_key)
        has_uv = uvs is not None and len(uvs) == len(verts)
        xformed = []
        for vx, vy, vz in verts:
            lx, ly, lz = float(vz), float(vx), float(vy)
            wx = px + lx * c - ly * s
            wy = py + lx * s + ly * c
            wz = z_base + lz
            xformed.append((wx, wy, wz))
        for f in faces:
            if len(f) < 3:
                continue
            i0, i1, i2 = int(f[0]), int(f[1]), int(f[2])
            v0 = xformed[i0]
            v1 = xformed[i1]
            v2 = xformed[i2]
            uv_tri = (
                [
                    (float(uvs[i0, 0]), float(uvs[i0, 1])),
                    (float(uvs[i1, 0]), float(uvs[i1, 1])),
                    (float(uvs[i2, 0]), float(uvs[i2, 1])),
                ]
                if has_uv
                else None
            )
            if v0[2] <= z_top and v1[2] <= z_top and v2[2] <= z_top:
                md.add_face((v0, v1, v2), uv_pts=uv_tri, mat_key=mk)
            elif v0[2] >= z_top and v1[2] >= z_top and v2[2] >= z_top:
                continue
            else:
                for t0, t1, t2 in _clip_tri_z_max(v0, v1, v2, z_top):
                    md.add_face((t0, t1, t2), uv_pts=uv_tri, mat_key=mk)


def _stilt_edge_positions(
    a_h: Tuple[int, int],
    b_h: Tuple[int, int],
) -> List[Tuple[int, int, float]]:
    dx = b_h[0] - a_h[0]
    dy = b_h[1] - a_h[1]
    is_diag = (dx != 0 and dy != 0)
    rot = (math.pi * 0.25) if is_diag else 0.0
    length = max(abs(dx), abs(dy))
    if length < 7:
        return []
    sx = 0 if dx == 0 else (1 if dx > 0 else -1)
    sy = 0 if dy == 0 else (1 if dy > 0 else -1)

    res: List[Tuple[int, int, float]] = []
    p0x, p0y = a_h
    p1x, p1y = b_h
    rem = length
    while rem >= 12:
        p0x += sx * 4
        p0y += sy * 4
        p1x -= sx * 4
        p1y -= sy * 4
        res.append((p0x, p0y, rot))
        res.append((p1x, p1y, rot))
        rem -= 8
    if rem >= 7:
        mid = rem >> 1
        res.append((p0x + sx * mid, p0y + sy * mid, rot))
    return res


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def _stilt_dir8(dx: float, dy: float) -> int:
    eps = 1.192092896e-07
    sx = 0 if abs(dx) <= eps else (1 if dx > 0.0 else -1)
    sy = 0 if abs(dy) <= eps else (1 if dy > 0.0 else -1)
    if sx == 0 and sy == 0:
        return -1
    if sx == 0:
        return 6 if sy >= 0 else 2
    if sx < 0:
        return 4 if sy == 0 else (5 if sy >= 0 else 3)
    return 0 if sy == 0 else (7 if sy >= 0 else 1)


def _simplify_stilt_polyline_dir8(pts: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    if len(pts) < 3:
        return [(float(p[0]), float(p[1])) for p in pts]
    stitch_eps = 1.525878906e-05
    ring: List[Tuple[float, float]] = []
    for p in pts:
        pf = (float(p[0]), float(p[1]))
        if not ring or math.hypot(pf[0] - ring[-1][0], pf[1] - ring[-1][1]) > stitch_eps:
            ring.append(pf)
    if len(ring) < 3:
        return ring
    if math.hypot(ring[0][0] - ring[-1][0], ring[0][1] - ring[-1][1]) > stitch_eps:
        ring.append(ring[0])
    i = 1
    while i + 1 < len(ring):
        d_prev = _stilt_dir8(ring[i][0] - ring[i - 1][0], ring[i][1] - ring[i - 1][1])
        d_next = _stilt_dir8(ring[i + 1][0] - ring[i][0], ring[i + 1][1] - ring[i][1])
        if d_prev == -1 or d_next == -1 or d_prev == d_next:
            ring.pop(i)
        else:
            i += 1
    if len(ring) > 3 and math.hypot(ring[0][0] - ring[-1][0], ring[0][1] - ring[-1][1]) <= stitch_eps:
        d_prev = _stilt_dir8(ring[0][0] - ring[-2][0], ring[0][1] - ring[-2][1])
        d_next = _stilt_dir8(ring[1][0] - ring[0][0], ring[1][1] - ring[0][1])
        if d_prev != -1 and d_prev == d_next:
            ring[0] = ring[-2]
            ring.pop()
    if len(ring) >= 2 and math.hypot(ring[0][0] - ring[-1][0], ring[0][1] - ring[-1][1]) <= stitch_eps:
        ring.pop()
    return ring


def _point_in_tri_closed(px: float, py: float, a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float]) -> bool:
    c0 = (b[0] - a[0]) * (py - a[1]) - (b[1] - a[1]) * (px - a[0])
    c1 = (c[0] - b[0]) * (py - b[1]) - (c[1] - b[1]) * (px - b[0])
    c2 = (a[0] - c[0]) * (py - c[1]) - (a[1] - c[1]) * (px - c[0])
    tol = -1e-6
    return c0 >= tol and c1 >= tol and c2 >= tol


def _stilt_block_at_quarters(
    px: float,
    py: float,
    chord_blocks: Sequence[Tuple[List[List[Tuple[float, float]]], float, int]],
) -> Optional[Tuple[float, int]]:
    ix_r = int(round(px))
    iy_r = int(round(py))
    xs = (ix_r - 1, ix_r) if abs(px - ix_r) <= 1e-6 else (int(math.floor(px)),)
    ys = (iy_r - 1, iy_r) if abs(py - iy_r) <= 1e-6 else (int(math.floor(py)),)
    for cx in xs:
        for cy in ys:
            fx, fy = float(cx), float(cy)
            for q in range(4):
                p0, p1, p2 = _quarter_tri(fx, fy, q)
                if not _point_in_tri_closed(px, py, p0, p1, p2):
                    continue
                qcx, qcy = _quarter_centroid(fx, fy, q)
                for raw_polys, z_top, modl_inst in chord_blocks:
                    if _point_in_block(qcx, qcy, raw_polys):
                        return (z_top, modl_inst)
    return None


def _merge_overlapping_bboxes(bboxes: Sequence[Tuple[int, int, int, int]]) -> List[Tuple[int, int, int, int]]:
    merged: List[Tuple[int, int, int, int]] = []
    for x0, y0, x1, y1 in bboxes:
        if x0 == x1 or y0 == y1:
            continue
        cur = (x0, y0, x1, y1)
        changed = True
        while changed:
            changed = False
            next_merged: List[Tuple[int, int, int, int]] = []
            for bx0, by0, bx1, by1 in merged:
                if cur[0] < bx1 and bx0 < cur[2] and cur[1] < by1 and by0 < cur[3]:
                    cur = (min(cur[0], bx0), min(cur[1], by0), max(cur[2], bx1), max(cur[3], by1))
                    changed = True
                else:
                    next_merged.append((bx0, by0, bx1, by1))
            merged = next_merged
        merged.append(cur)
    return merged


def _build_stilts_for_blocks(
    lot,
    stilt_blocks: List[Tuple[object, List[List[Tuple[float, float]]], Tuple[float, float, float, float], object]],
    sunken_blocks: List[Tuple[object, List[List[Tuple[float, float]]], Tuple[float, float, float, float]]],
    catalogs,
    stilt_md: MeshData,
):
    if not stilt_blocks or catalogs is None:
        return

    perim_map: Dict[Tuple[int, int], Tuple[float, float, int]] = {}

    for b, _polys, _bbox, cat in stilt_blocks:
        modl_inst = cat.stilt_modl[2]
        if not modl_inst:
            continue
        z_top = float(b.floor_z)
        for ci, contour in enumerate(b.contours):
            if len(contour.pts) < 3:
                continue
            exp_edges = _expand_contour_with_edge_styles(contour, inward=(ci > 0))
            if not exp_edges:
                continue
            raw_ring = [ea for ea, _eb, _st in exp_edges]
            poly = _simplify_stilt_polyline_dir8(raw_ring)
            n = len(poly)
            if n < 3:
                continue
            for i in range(n):
                p_prev = poly[(i - 1) % n]
                p_cur = poly[i]
                p_next = poly[(i + 1) % n]
                hx = int(math.floor(_f32(_f32(p_cur[0] + p_cur[0]) + 0.5)))
                hy = int(math.floor(_f32(_f32(p_cur[1] + p_cur[1]) + 0.5)))
                h_next = (
                    int(math.floor(_f32(_f32(p_next[0] + p_next[0]) + 0.5))),
                    int(math.floor(_f32(_f32(p_next[1] + p_next[1]) + 0.5))),
                )

                v1x, v1y = p_cur[0] - p_prev[0], p_cur[1] - p_prev[1]
                v2x, v2y = p_next[0] - p_cur[0], p_next[1] - p_cur[1]
                cross = abs(v1x * v2y - v1y * v2x)
                if cross > 1e-4:
                    is_diag = ((h_next[0] - hx) != 0 and (h_next[1] - hy) != 0)
                    rot_c = (math.pi * 0.25) if is_diag else 0.0
                    perim_map[(hx, hy)] = (rot_c, z_top, modl_inst)

                for ex, ey, erot in _stilt_edge_positions((hx, hy), h_next):
                    perim_map[(ex, ey)] = (erot, z_top, modl_inst)

    all_positions: Dict[Tuple[int, int], Tuple[float, float, int]] = dict(perim_map)
    perim_keys = list(perim_map.keys())

    chord_blocks: List[Tuple[List[List[Tuple[float, float]]], float, int]] = []
    raw_bboxes: List[Tuple[int, int, int, int]] = []
    for b, _polys, _bbox, cat in stilt_blocks:
        modl_inst = cat.stilt_modl[2]
        if not modl_inst:
            continue
        raw_polys = [[(float(p[0]), float(p[1])) for p in c.pts] for c in b.contours if len(c.pts) >= 3]
        if not raw_polys:
            continue
        xs_r = [p[0] for p in raw_polys[0]]
        ys_r = [p[1] for p in raw_polys[0]]
        raw_bboxes.append((int(math.floor(min(xs_r))), int(math.floor(min(ys_r))),
                           int(math.ceil(max(xs_r))), int(math.ceil(max(ys_r)))))
        chord_blocks.append((raw_polys, float(b.floor_z), modl_inst))

    for bx0, by0, bx1, by1 in _merge_overlapping_bboxes(raw_bboxes):
        x0_f = _f32(bx0)
        y0_f = _f32(by0)
        x1_f = _f32(bx1)
        y1_f = _f32(by1)
        w = _f32(x1_f - x0_f)
        h = _f32(y1_f - y0_f)
        nx = int(_f32(w * _f32(0.5)))
        ny = int(_f32(h * _f32(0.5)))
        if nx == 0 or ny == 0:
            continue
        step_x = _f32(w / _f32(nx))
        step_y = _f32(h / _f32(ny))
        gy = _f32(y0_f + step_y)
        while gy <= y1_f:
            gx = _f32(x0_f + step_x)
            while gx <= x1_f:
                hit = _stilt_block_at_quarters(gx, gy, chord_blocks)
                if hit is not None:
                    z_top, modl_inst = hit
                    hx = int(math.floor(_f32(_f32(gx + gx) + 0.5)))
                    hy = int(math.floor(_f32(_f32(gy + gy) + 0.5)))
                    if (hx, hy) not in all_positions:
                        px, py = hx * 0.5, hy * 0.5
                        in_sunken = False
                        for _sb, sp, (sx0, sy0, sx1, sy1) in sunken_blocks:
                            if sx0 <= px <= sx1 and sy0 <= py <= sy1 and _point_in_block(px, py, sp):
                                in_sunken = True
                                break
                        if not in_sunken:
                            too_close = False
                            for kx, ky in perim_keys:
                                if abs(kx - hx) <= 2 and abs(ky - hy) <= 2:
                                    too_close = True
                                    break
                            if not too_close:
                                all_positions[(hx, hy)] = (0.0, z_top, modl_inst)
                gx = _f32(gx + step_x)
            gy = _f32(gy + step_y)

    modl_cache = {}
    placed_stilts = 0
    for (hx, hy), (rot_z, z_top, modl_inst) in all_positions.items():
        px, py = hx * 0.5, hy * 0.5
        z_base = lot.terrain_min4_at_bl(px, py, r=0.25)
        if z_top <= z_base + 0.05:
            continue
        if modl_inst not in modl_cache:
            modl_cache[modl_inst] = catalogs.get_best_modl_meshes((0x01661233, 0, modl_inst))
        _place_stilt_modl(
            stilt_md, modl_cache[modl_inst],
            px, py, z_base, z_top - 0.01, rot_z, ("fnd_stilts",),
        )
        placed_stilts += 1
    diag = getattr(lot, "trim_diag", None)
    if diag is not None:
        diag["stilts_placed"] = diag.get("stilts_placed", 0) + placed_stilts


def _place_vent_modl(
    md: MeshData,
    modl_meshes,
    px: float,
    py: float,
    z_top: float,
    nx: float,
    ny: float,
    mat_key: tuple,
):
    if not modl_meshes:
        return
    tx, ty = -ny, nx
    for verts, faces, uvs, mat_info in modl_meshes:
        mk = s4_mat_key(mat_info, mat_key)
        has_uv = uvs is not None and len(uvs) == len(verts)
        xformed = []
        for vx, vy, vz in verts:
            lx, ly, lz = float(vx), float(vy), float(vz)
            wx = px + tx * lx + nx * lz
            wy = py + ty * lx + ny * lz
            wz = z_top + ly
            xformed.append((wx, wy, wz))
        for f in faces:
            if len(f) < 3:
                continue
            i0, i1, i2 = int(f[0]), int(f[1]), int(f[2])
            uv_tri = (
                [
                    (float(uvs[i0, 0]), float(uvs[i0, 1])),
                    (float(uvs[i1, 0]), float(uvs[i1, 1])),
                    (float(uvs[i2, 0]), float(uvs[i2, 1])),
                ]
                if has_uv
                else None
            )
            md.add_face((xformed[i0], xformed[i1], xformed[i2]), uv_pts=uv_tri, mat_key=mk)


def _q_seg_key(
    a: Tuple[float, float],
    b: Tuple[float, float],
) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    return (
        (int(round(a[0] * 10000.0)), int(round(a[1] * 10000.0))),
        (int(round(b[0] * 10000.0)), int(round(b[1] * 10000.0))),
    )


def _group_edge_runs_with_neighbors(
    tagged_edges: List[Tuple[Tuple[float, float], Tuple[float, float], object]],
) -> List[Tuple[List[Tuple[float, float]], bool, object, bool, bool]]:
    if not tagged_edges:
        return []

    n = len(tagged_edges)
    first_tag = tagged_edges[0][2]
    if first_tag is not None and all(e[2] == first_tag for e in tagged_edges):
        closed = True
        for i in range(n):
            a_end = tagged_edges[i][1]
            b_start = tagged_edges[(i + 1) % n][0]
            if math.hypot(a_end[0] - b_start[0], a_end[1] - b_start[1]) > 1e-4:
                closed = False
                break
        if closed:
            return [([e[0] for e in tagged_edges], True, first_tag, False, False)]

    # (pts, tag, start_idx, end_idx)
    raw_runs: List[Tuple[List[Tuple[float, float]], object, int, int]] = []
    cur_pts: List[Tuple[float, float]] = []
    cur_tag = None
    cur_start = 0
    cur_end = 0

    for idx, (a, b, tag) in enumerate(tagged_edges):
        if tag is None:
            if cur_pts:
                raw_runs.append((cur_pts, cur_tag, cur_start, cur_end))
                cur_pts = []
                cur_tag = None
            continue
        if cur_pts and tag == cur_tag and math.hypot(cur_pts[-1][0] - a[0], cur_pts[-1][1] - a[1]) <= 1e-4:
            cur_pts.append(b)
            cur_end = idx
        else:
            if cur_pts:
                raw_runs.append((cur_pts, cur_tag, cur_start, cur_end))
            cur_pts = [a, b]
            cur_tag = tag
            cur_start = idx
            cur_end = idx

    if cur_pts:
        raw_runs.append((cur_pts, cur_tag, cur_start, cur_end))

    if len(raw_runs) >= 2 and raw_runs[0][1] == raw_runs[-1][1]:
        p_last = raw_runs[-1][0][-1]
        p_first = raw_runs[0][0][0]
        if math.hypot(p_last[0] - p_first[0], p_last[1] - p_first[1]) <= 1e-4:
            merged_pts = raw_runs[-1][0][:-1] + raw_runs[0][0]
            raw_runs[0] = (merged_pts, raw_runs[0][1], raw_runs[-1][2], raw_runs[0][3])
            raw_runs.pop()

    def _is_pushed_tag(t: object) -> bool:
        return isinstance(t, tuple) and len(t) >= 2 and bool(t[1])

    out: List[Tuple[List[Tuple[float, float]], bool, object, bool, bool]] = []
    for pts, tag, s_idx, e_idx in raw_runs:
        prev_idx = (s_idx - 1) % n
        next_idx = (e_idx + 1) % n
        prev_e = tagged_edges[prev_idx]
        cur_s = tagged_edges[s_idx]
        next_e = tagged_edges[next_idx]
        cur_e = tagged_edges[e_idx]
        prev_pushed = (
            math.hypot(prev_e[1][0] - cur_s[0][0], prev_e[1][1] - cur_s[0][1]) <= 1e-4
            and _is_pushed_tag(prev_e[2])
        )
        next_pushed = (
            math.hypot(cur_e[1][0] - next_e[0][0], cur_e[1][1] - next_e[0][1]) <= 1e-4
            and _is_pushed_tag(next_e[2])
        )
        out.append((pts, False, tag, prev_pushed, next_pushed))
    return out


def _place_vents_on_run(
    lot,
    md: MeshData,
    run_pts: Sequence[Tuple[float, float]],
    is_closed: bool,
    base_z: float,
    cat,
    catalogs,
    vent_cache: dict,
    arc_seg_keys: Optional[Set[Tuple[Tuple[int, int], Tuple[int, int]]]] = None,
    prev_pushed: bool = False,
    next_pushed: bool = False,
):
    vent_inst = cat.vent_modl[2]
    step = float(cat.vent_step)
    margin = float(cat.vent_margin)
    if not vent_inst or step <= 0.1 or len(run_pts) < 2:
        return

    n_pts = len(run_pts)
    n_segs = n_pts if is_closed else (n_pts - 1)
    arc_keys = arc_seg_keys or set()

    groups: List[tuple] = []
    for i in range(n_segs):
        a = run_pts[i]
        b = run_pts[(i + 1) % n_pts]
        dx, dy = b[0] - a[0], b[1] - a[1]
        ln = math.hypot(dx, dy)
        if ln < 1e-5:
            continue
        nx, ny = dy / ln, -dx / ln
        is_arc = (_q_seg_key(a, b) in arc_keys)
        if is_arc:
            if (
                groups
                and groups[-1][0] == "arc"
                and math.hypot(groups[-1][1][-1][1][0] - a[0], groups[-1][1][-1][1][1] - a[1]) < 1e-4
            ):
                groups[-1][1].append((a, b, nx, ny, ln))
            else:
                groups.append(("arc", [(a, b, nx, ny, ln)]))
        else:
            if groups and groups[-1][0] == "line":
                _, pa, pb, pnx, pny = groups[-1]
                if math.hypot(pb[0] - a[0], pb[1] - a[1]) < 1e-4 and (pnx * nx + pny * ny) > 0.9999:
                    groups[-1] = ("line", pa, b, pnx, pny)
                    continue
            groups.append(("line", a, b, nx, ny))

    if is_closed and len(groups) >= 2:
        if groups[0][0] == "line" and groups[-1][0] == "line":
            _, pa, pb, pnx, pny = groups[-1]
            _, fa, fb, fnx, fny = groups[0]
            if math.hypot(pb[0] - fa[0], pb[1] - fa[1]) < 1e-4 and (pnx * fnx + pny * fny) > 0.999:
                groups[0] = ("line", pa, fb, fnx, fny)
                groups.pop()
        elif groups[0][0] == "arc" and groups[-1][0] == "arc":
            last_segs = groups[-1][1]
            first_segs = groups[0][1]
            if math.hypot(last_segs[-1][1][0] - first_segs[0][0][0], last_segs[-1][1][1] - first_segs[0][0][1]) < 1e-4:
                groups[0] = ("arc", last_segs + first_segs)
                groups.pop()

    if not groups:
        return

    if vent_inst not in vent_cache:
        vent_cache[vent_inst] = catalogs.get_best_modl_meshes((0x01661233, 0, vent_inst))
    meshes = vent_cache[vent_inst]
    if not meshes:
        return

    def _group_start_vec(g: tuple) -> Tuple[float, float]:
        if g[0] == "line":
            _, a, b, _, _ = g
        else:
            a, b, _, _, _ = g[1][0]
        return (b[0] - a[0], b[1] - a[1])

    def _group_end_vec(g: tuple) -> Tuple[float, float]:
        if g[0] == "line":
            _, a, b, _, _ = g
        else:
            a, b, _, _, _ = g[1][-1]
        return (b[0] - a[0], b[1] - a[1])

    n_groups = len(groups)
    placed = 0
    for gi, g in enumerate(groups):
        sdx, sdy = _group_start_vec(g)
        edx, edy = _group_end_vec(g)

        d_start = margin
        if not is_closed and gi == 0:
            if prev_pushed:
                d_start = margin + step
        elif is_closed or gi > 0:
            pdx, pdy = _group_end_vec(groups[(gi - 1) % n_groups])
            if pdx * sdy - pdy * sdx < -1e-5:
                d_start = margin + step

        end_eps = 1e-4
        end_margin = margin
        if not is_closed and gi == n_groups - 1:
            if next_pushed:
                end_margin = margin + step
        elif is_closed or gi < n_groups - 1:
            ndx, ndy = _group_start_vec(groups[(gi + 1) % n_groups])
            if edx * ndy - edy * ndx < -1e-5:
                end_eps = -1e-4

        if g[0] == "line":
            _, a, b, nx, ny = g
            dx, dy = b[0] - a[0], b[1] - a[1]
            L_cheb = max(abs(dx), abs(dy))
            if L_cheb < 1e-5:
                continue
            d_end = (L_cheb - end_margin) + end_eps
            if d_start >= d_end:
                continue
            vx, vy = dx / L_cheb, dy / L_cheb
            d = d_start
            while d < d_end:
                px = a[0] + vx * d
                py = a[1] + vy * d
                if math.isfinite(px) and math.isfinite(py) and math.isfinite(base_z):
                    _place_vent_modl(md, meshes, px, py, base_z, nx, ny, ("fnd_trims",))
                    placed += 1
                d += step
        else:
            segs_arc = g[1]
            total_len = sum(s[4] for s in segs_arc)
            L_eff = total_len * CURVED_VENT_ARC_FACTOR
            d_end = min(L_eff, total_len - end_margin) + end_eps
            if d_start >= d_end or total_len < 1e-4:
                continue
            d = d_start
            while d < d_end:
                s_target = (d / L_eff) * total_len
                acc = 0.0
                for a, b, nx, ny, ln in segs_arc:
                    if acc + ln >= s_target - 1e-6:
                        t = max(0.0, min(1.0, (s_target - acc) / max(ln, 1e-6)))
                        px = a[0] + (b[0] - a[0]) * t
                        py = a[1] + (b[1] - a[1]) * t
                        if math.isfinite(px) and math.isfinite(py) and math.isfinite(base_z):
                            _place_vent_modl(md, meshes, px, py, base_z, nx, ny, ("fnd_trims",))
                            placed += 1
                        break
                    acc += ln
                d += step

    if placed:
        diag = getattr(lot, "trim_diag", None)
        if diag is not None:
            diag["vents_placed"] = diag.get("vents_placed", 0) + placed



def _rect_to_aabb_bl(
    cx: float, cz: float,
    fx: float, fz: float, rx: float, rz: float,
    u0: float, u1: float, v0: float, v1: float,
    pad: float = 0.01,
) -> Tuple[float, float, float, float]:
    corners = (
        (cx + fx * u0 + rx * v0, cz + fz * u0 + rz * v0),
        (cx + fx * u1 + rx * v0, cz + fz * u1 + rz * v0),
        (cx + fx * u1 + rx * v1, cz + fz * u1 + rz * v1),
        (cx + fx * u0 + rx * v1, cz + fz * u0 + rz * v1),
    )
    # Blender: x_bl = z_ts4, y_bl = x_ts4
    xs = [c[1] for c in corners]
    ys = [c[0] for c in corners]
    return (min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad)


def _build_stair_aabbs_l0(lot) -> List[Tuple[float, float, float, float]]:
    aabbs: List[Tuple[float, float, float, float]] = []
    for st in getattr(lot, "stairs", ()) or ():
        flag_b = int(st.get("flag_b", 0))
        flags16 = int(st.get("flags16", 0))
        top_lvl = int(st.get("top_lvl", 0))
        if not flag_b:
            continue
        if not (flags16 & 0x40) and top_lvl != 0:
            continue
        layout = compute_stair_layout(st)
        if layout is None:
            continue
        w_f = layout["w_f"]
        for seg in layout["segments"]:
            aabbs.append(_rect_to_aabb_bl(
                seg["cx"], seg["cz"], seg["fx"], seg["fz"], seg["rx"], seg["rz"],
                0.0, seg["length"], -w_f * 0.5, w_f * 0.5, pad=0.01,
            ))
        for ld in layout["landings"]:
            aabbs.append(_rect_to_aabb_bl(
                ld["cx"], ld["cz"], ld["fx"], ld["fz"], ld["rx"], ld["rz"],
                ld["u0"], ld["u1"], ld["v0"], ld["v1"], pad=0.01,
            ))
    return aabbs


def _edge_hits_stair_aabbs(
    a: Tuple[float, float],
    b_pt: Tuple[float, float],
    nx: float,
    ny: float,
    stair_aabbs: Sequence[Tuple[float, float, float, float]],
) -> bool:
    if not stair_aabbs:
        return False
    ax = a[0] + nx * 0.02
    ay = a[1] + ny * 0.02
    bx = b_pt[0] + nx * 0.02
    by = b_pt[1] + ny * 0.02
    mx = 0.5 * (ax + bx)
    my = 0.5 * (ay + by)
    for x0, y0, x1, y1 in stair_aabbs:
        in_a = (x0 <= ax <= x1 and y0 <= ay <= y1)
        in_b = (x0 <= bx <= x1 and y0 <= by <= y1)
        if in_a and in_b:
            return True
        if in_a or in_b:
            if x0 <= mx <= x1 and y0 <= my <= y1:
                return True
    return False


def _build_level_m1_blocks(lot):
    cache = []
    for b in lot.blocks:
        if b.level != -1 or b.kind not in (0, POOL_KIND) or not b.contours or len(b.contours[0].pts) < 3:
            continue
        polys = _block_polys_2d(b)
        if not polys:
            continue
        xs = [p[0] for p in polys[0]]
        ys = [p[1] for p in polys[0]]
        cache.append((b, polys, (min(xs), min(ys), max(xs), max(ys))))
    return cache


def _point_in_any_cached(x: float, y: float, cache) -> Optional[object]:
    for b, polys, (x0, y0, x1, y1) in cache:
        if x0 - 1e-6 <= x <= x1 + 1e-6 and y0 - 1e-6 <= y <= y1 + 1e-6:
            if _point_in_block(x, y, polys):
                return b
    return None


def _build_fence_edge_set(lot, level: int) -> Set[Tuple[Tuple[int, int], Tuple[int, int]]]:
    s: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()
    for f in getattr(lot, "fences", ()):
        if f.level != level:
            continue
        a, b = f.a, f.b
        s.add((a, b) if a < b else (b, a))
    return s


def _build_wall_edge_set(lot, level: int, include_partitions: bool = False) -> Set[Tuple[Tuple[int, int], Tuple[int, int]]]:
    s: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()
    for w in getattr(lot, "walls", ()):
        if w.level != level:
            continue
        a, b = w.a, w.b
        s.add((a, b) if a < b else (b, a))
    if include_partitions:
        for p in getattr(lot, "partitions", ()):
            if p.level != level:
                continue
            a, b = p.a, p.b
            s.add((a, b) if a < b else (b, a))
    return s


def _edge_has_segment_on_line(
    a: Tuple[float, float],
    b: Tuple[float, float],
    edge_set: Set[Tuple[Tuple[int, int], Tuple[int, int]]],
) -> bool:
    mx, my = 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])
    ia = (int(round(a[0])), int(round(a[1])))
    ib = (int(round(b[0])), int(round(b[1])))
    if math.hypot(a[0] - ia[0], a[1] - ia[1]) < 1e-3 and math.hypot(b[0] - ib[0], b[1] - ib[1]) < 1e-3:
        ek = (ia, ib) if ia < ib else (ib, ia)
        if ek in edge_set:
            return True
    for ea, eb in edge_set:
        if (min(ea[0], eb[0]) - 0.05 <= mx <= max(ea[0], eb[0]) + 0.05 and
                min(ea[1], eb[1]) - 0.05 <= my <= max(ea[1], eb[1]) + 0.05):
            dx, dy = eb[0] - ea[0], eb[1] - ea[1]
            ln = math.hypot(dx, dy)
            if ln > 1e-6:
                dist = abs((mx - ea[0]) * dy - (my - ea[1]) * dx) / ln
                if dist < 0.05:
                    return True
    return False



def build_foundation_trims_and_stilts(lot, level: int) -> Tuple[MeshData, MeshData]:
    fnd_md = MeshData(name=f"Sims4_FoundationTrims_L{level}", level=level, category="fnd_trims")
    stilt_md = MeshData(name=f"Sims4_FoundationStilts_L{level}", level=level, category="fnd_stilts")
    catalogs = getattr(lot, "catalogs", None)
    if level != 0 or catalogs is None:
        return fnd_md, stilt_md

    cache_l0 = _build_level_block_cache(lot, 0)
    raised_pools = []
    for b in lot.blocks:
        if b.level == -1 and b.kind == POOL_KIND and b.contours and len(b.contours[0].pts) >= 3:
            top_z = float(b.base_z) + lot.wall_height(-1)
            outer = expand_contour_with_arcs(b.contours[0])
            if outer and any(lot.terrain_z_at_bl(px, py) < top_z - POOL_FND_TERRAIN_EPS for px, py in outer):
                raised_pools.append((b, top_z))
    if not cache_l0 and not raised_pools:
        return fnd_md, stilt_md

    cache_m1 = _build_level_m1_blocks(lot)
    stair_aabbs = _build_stair_aabbs_l0(lot)
    fence_edges = _build_fence_edge_set(lot, 0)
    vent_cache: dict = {}
    diag = getattr(lot, "trim_diag", None)

    stilt_blocks = []
    sunken_blocks = []
    stilt_by_id: Dict[int, bool] = {}

    for b, polys, bbox in cache_l0:
        if b.floor_offset < -1e-4:
            sunken_blocks.append((b, polys, bbox))
        stilt_by_id[b.id] = is_stilt_foundation(b, catalogs)

    for b, polys, bbox in cache_l0:
        if b.has_floor == 0:
            continue
        is_stilt = stilt_by_id[b.id]
        base_z = float(b.base_z)
        floor_z = float(b.floor_z)

        if is_stilt:
            c0 = b.contours[0]
            f_inst0 = c0.styles[0].get("found", 0) if c0.styles else 0
            cat0 = catalogs.get_foundation(f_inst0) if f_inst0 else None
            if cat0 is not None and cat0.stilt_modl[2]:
                stilt_blocks.append((b, polys, bbox, cat0))

        for ci, contour in enumerate(b.contours):
            if len(contour.pts) < 3:
                continue
            inward = (ci > 0)
            raw_edges = _expand_contour_with_edge_styles(contour, inward=inward)
            tagged: List[Tuple[Tuple[float, float], Tuple[float, float], object]] = []
            arc_seg_keys: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()

            for ea, eb, st in raw_edges:
                f_inst = st.get("found", 0)
                if not f_inst:
                    tagged.append((ea, eb, None))
                    continue
                cat = catalogs.get_foundation(f_inst)
                if cat is None or len(cat.pts) < 2:
                    tagged.append((ea, eb, None))
                    continue

                is_arc_edge = bool(st.get("_is_arc"))
                sub_edges = _subdivide_edge_1m(ea, eb) if (not is_stilt and not is_arc_edge) else [(ea, eb)]
                for a, b_pt in sub_edges:
                    dx, dy = b_pt[0] - a[0], b_pt[1] - a[1]
                    ln = math.hypot(dx, dy)
                    if ln < 1e-5:
                        continue
                    if is_arc_edge:
                        arc_seg_keys.add(_q_seg_key(a, b_pt))
                    nx, ny = dy / ln, -dx / ln
                    mx, my = 0.5 * (a[0] + b_pt[0]), 0.5 * (a[1] + b_pt[1])
                    out_x, out_y = mx + nx * 0.25, my + ny * 0.25
                    in_x, in_y = mx - nx * 0.25, my - ny * 0.25

                    nb = _find_block_at(out_x, out_y, cache_l0)
                    if nb is not None and nb.id != b.id and nb.has_floor != 0:
                        nb_stilt = stilt_by_id.get(nb.id, False)
                        if not is_stilt and not nb_stilt and float(nb.base_z) >= base_z - 1e-4:
                            tagged.append((a, b_pt, None))
                            continue
                        if is_stilt and nb_stilt and abs(float(nb.floor_z) - floor_z) < 1e-4:
                            tagged.append((a, b_pt, None))
                            continue

                    if is_stilt:
                        tz_min_e = min(
                            lot.terrain_z_at_bl(a[0], a[1]),
                            lot.terrain_z_at_bl(mx, my),
                            lot.terrain_z_at_bl(b_pt[0], b_pt[1]),
                        )
                        if floor_z <= tz_min_e + 0.015:
                            tagged.append((a, b_pt, None))
                        else:
                            tagged.append((a, b_pt, (f_inst, False)))
                        continue

                    tz_min_e = min(
                        lot.terrain_z_at_bl(a[0], a[1]),
                        lot.terrain_z_at_bl(b_pt[0], b_pt[1]),
                    )

                    pushed = False
                    reason = None
                    if base_z - tz_min_e < 0.015:
                        pushed = True
                        reason = "fnd_push_low"
                    if not pushed and nb is not None and nb.id != b.id and stilt_by_id.get(nb.id, False):
                        pushed = True
                        reason = "fnd_push_stilt"
                    if not pushed and cache_m1:
                        if _point_in_any_cached(out_x, out_y, cache_m1) is not None:
                            if _point_in_any_cached(in_x, in_y, cache_m1) is None:
                                pushed = True
                                reason = "fnd_push_m1"
                    if not pushed and _edge_hits_stair_aabbs(a, b_pt, nx, ny, stair_aabbs):
                        pushed = True
                        reason = "fnd_push_stair"
                    if not pushed and nb is not None and nb.id != b.id and fence_edges and _edge_has_segment_on_line(a, b_pt, fence_edges):
                        pushed = True
                        reason = "fnd_push_fence"

                    if pushed and diag is not None and reason:
                        diag[reason] = diag.get(reason, 0) + 1

                    tagged.append((a, b_pt, (f_inst, pushed)))

            for run_pts, is_closed, tag, prev_pushed, next_pushed in _group_edge_runs_with_neighbors(tagged):
                f_inst, pushed = tag
                cat = catalogs.get_foundation(f_inst)
                if cat is None:
                    continue
                mk_f, su_f, sv_f, um_f = _trim_mat_uv_params(catalogs, cat, ("fnd_trims",))
                if is_stilt:
                    prof, pvs, pms = _prepare_profile_uv(cat.pts, cat.modes, floor_z, z_min_stretch=None, pushed_in=False)
                    _extrude_trim_run(
                        fnd_md, run_pts, is_closed, prof, floor_z, mk_f, cap_ends=True,
                        prof_vs=pvs, prof_modes=pms, uv_mode=um_f, uv_scale=(su_f, sv_f),
                    )
                else:
                    if not any(base_z > lot.terrain_z_at_bl(p[0], p[1]) + 1e-4 for p in run_pts):
                        continue
                    min_tz = min(
                        lot.terrain_z_at_bl(p[0] + ox, p[1] + oy)
                        for p in run_pts
                        for ox, oy in ((0.0, 0.0), (0.35, 0.0), (-0.35, 0.0), (0.0, 0.35), (0.0, -0.35))
                    ) - 0.25
                    prof, pvs, pms = _prepare_profile_uv(
                        cat.pts, cat.modes, base_z,
                        z_min_stretch=min_tz,
                        pushed_in=pushed,
                        x_clamp=TRIM_X_OFFSET_FOUND,
                    )
                    _extrude_trim_run(
                        fnd_md, run_pts, is_closed, prof, base_z, mk_f,
                        cap_ends=True,
                        z_bot_fn=None,
                        prof_vs=pvs, prof_modes=pms, uv_mode=um_f, uv_scale=(su_f, sv_f),
                    )
                    if not pushed and cat.vent_modl[2]:
                        _place_vents_on_run(
                            lot, fnd_md, run_pts, is_closed, base_z, cat, catalogs, vent_cache,
                            arc_seg_keys, prev_pushed=prev_pushed, next_pushed=next_pushed,
                        )

    for b, top_z in raised_pools:
        for ci, contour in enumerate(b.contours):
            if len(contour.pts) < 3:
                continue
            inward = (ci > 0)
            raw_edges = _expand_contour_with_edge_styles(contour, inward=inward)
            tagged_p: List[Tuple[Tuple[float, float], Tuple[float, float], object]] = []
            for ea, eb, st in raw_edges:
                f_inst = st.get("found", 0)
                if not f_inst:
                    tagged_p.append((ea, eb, None))
                    continue
                cat = catalogs.get_foundation(f_inst)
                if cat is None or len(cat.pts) < 2:
                    tagged_p.append((ea, eb, None))
                    continue
                for a, b_pt in _subdivide_edge_1m(ea, eb):
                    tz_a = lot.terrain_z_at_bl(a[0], a[1])
                    tz_b = lot.terrain_z_at_bl(b_pt[0], b_pt[1])
                    if min(tz_a, tz_b) >= top_z - POOL_FND_TERRAIN_EPS:
                        tagged_p.append((a, b_pt, None))
                        continue
                    dx, dy = b_pt[0] - a[0], b_pt[1] - a[1]
                    ln = math.hypot(dx, dy)
                    if ln < 1e-5:
                        continue
                    pushed = False
                    if diag is not None:
                        diag["pool_fnd_edges"] = diag.get("pool_fnd_edges", 0) + 1
                    tagged_p.append((a, b_pt, (f_inst, pushed)))

            for run_pts, is_closed, tag in _group_edge_runs(tagged_p):
                f_inst, pushed = tag
                cat = catalogs.get_foundation(f_inst)
                if cat is None:
                    continue
                mk_fp, su_fp, sv_fp, um_fp = _trim_mat_uv_params(catalogs, cat, ("fnd_trims",))
                min_tz = min(
                    lot.terrain_z_at_bl(p[0] + ox, p[1] + oy)
                    for p in run_pts
                    for ox, oy in ((0.0, 0.0), (0.35, 0.0), (-0.35, 0.0), (0.0, 0.35), (0.0, -0.35))
                ) - 0.25
                prof, pvs, pms = _prepare_profile_uv(
                    cat.pts, cat.modes, top_z,
                    z_min_stretch=min_tz,
                    pushed_in=pushed,
                    x_clamp=TRIM_X_OFFSET_FOUND,
                )
                _extrude_trim_run(
                    fnd_md, run_pts, is_closed, prof, top_z, mk_fp,
                    cap_ends=True,
                    z_bot_fn=None,
                    prof_vs=pvs, prof_modes=pms, uv_mode=um_fp, uv_scale=(su_fp, sv_fp),
                )

    _build_stilts_for_blocks(lot, stilt_blocks, sunken_blocks, catalogs, stilt_md)
    return fnd_md, stilt_md


def _edge_find_segment(
    a: Tuple[float, float],
    b: Tuple[float, float],
    segs: Sequence[object],
) -> Optional[object]:
    if not segs:
        return None
    mx, my = 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])
    for w in segs:
        ea, eb = w.a, w.b
        if (min(ea[0], eb[0]) - 0.05 <= mx <= max(ea[0], eb[0]) + 0.05 and
                min(ea[1], eb[1]) - 0.05 <= my <= max(ea[1], eb[1]) + 0.05):
            dx, dy = eb[0] - ea[0], eb[1] - ea[1]
            ln = math.hypot(dx, dy)
            if ln > 1e-6:
                dist = abs((mx - ea[0]) * dy - (my - ea[1]) * dx) / ln
                if dist < 0.05:
                    return w
    return None


def _wall_has_cwal_plat_push(w, catalogs, out_nx: float, out_ny: float) -> bool:
    if w is None or catalogs is None:
        return False
    wdx = float(w.b[0] - w.a[0])
    wdy = float(w.b[1] - w.a[1])
    wln = math.hypot(wdx, wdy)
    if wln < 1e-6:
        return False
    dot = (-wdy / wln) * out_nx + (wdx / wln) * out_ny
    side = getattr(w, "side_a", 0) if dot >= 0.0 else getattr(w, "side_b", 0)
    return bool(side and (catalogs.get_cwal_flags(side) & 2))


def build_platform_trims(lot, level: int) -> MeshData:
    md = MeshData(name=f"Sims4_PlatformTrims_L{level}", level=level, category="plat_trims")
    catalogs = getattr(lot, "catalogs", None)
    if catalogs is None:
        return md

    cache = _build_level_block_cache(lot, level)
    walls_lvl = [w for w in getattr(lot, "walls", ()) if w.level == level]
    parts_lvl = [p for p in getattr(lot, "partitions", ()) if p.level == level]
    level_arcs = [a for a in getattr(lot, "arcs", ()) if a.level == level and a.edge_tag in (2, 3)]
    diag = getattr(lot, "trim_diag", None)

    for b, _polys, _bbox in cache:
        if b.has_floor == 0 or float(b.floor_offset) <= 1e-4:
            continue
        base_z = float(b.base_z)
        floor_z = float(b.floor_z)

        for ci, contour in enumerate(b.contours):
            if len(contour.pts) < 3:
                continue
            inward = (ci > 0)
            raw_edges = _expand_contour_with_edge_styles(
                contour, inward=inward, block_id=b.id, level_arcs=level_arcs,
            )
            tagged = []
            for ea, eb, st in raw_edges:
                p_inst = st.get("plat", 0)
                if not p_inst:
                    tagged.append((ea, eb, None))
                    continue
                cat = catalogs.get_platform_trim(p_inst)
                if cat is None or len(cat.pts) < 2:
                    tagged.append((ea, eb, None))
                    continue
                is_arc_edge = bool(st.get("_is_arc"))
                arc_edge_tag = st.get("_edge_tag")
                arc_out_wall = int(st.get("_arc_out_wall", 0) or 0)
                for a, b_pt in _subdivide_edge_1m(ea, eb):
                    dx, dy = b_pt[0] - a[0], b_pt[1] - a[1]
                    ln = math.hypot(dx, dy)
                    if ln < 1e-5:
                        continue
                    nx, ny = dy / ln, -dx / ln
                    mx, my = 0.5 * (a[0] + b_pt[0]), 0.5 * (a[1] + b_pt[1])
                    nb = _find_block_at(mx + nx * 0.25, my + ny * 0.25, cache)
                    if nb is not None and nb.id != b.id and nb.has_floor != 0 and float(nb.floor_z) >= floor_z - 1e-4:
                        tagged.append((a, b_pt, None))
                        continue
                    z_bot_nb = float(nb.floor_z) if (nb is not None and nb.id != b.id and nb.has_floor != 0) else base_z
                    if level == 0 and abs(z_bot_nb) < 1e-4:
                        z_bot_nb = min(z_bot_nb, lot.terrain_z_at_bl(mx, my))

                    pushed = False
                    z_top_clip = None
                    if is_arc_edge:
                        if arc_edge_tag == 3:
                            if arc_out_wall and (catalogs.get_cwal_flags(arc_out_wall) & 2):
                                pushed = True
                                if diag is not None:
                                    diag["plat_pushed"] = diag.get("plat_pushed", 0) + 1
                            else:
                                if diag is not None:
                                    diag["plat_skip_cwal"] = diag.get("plat_skip_cwal", 0) + 1
                                tagged.append((a, b_pt, None))
                                continue
                    else:
                        w_full = _edge_find_segment(a, b_pt, walls_lvl)
                        w_part = None if w_full is not None else _edge_find_segment(a, b_pt, parts_lvl)
                        if w_full is not None:
                            if _wall_has_cwal_plat_push(w_full, catalogs, nx, ny):
                                pushed = True
                                if diag is not None:
                                    diag["plat_pushed"] = diag.get("plat_pushed", 0) + 1
                            else:
                                if diag is not None:
                                    diag["plat_skip_cwal"] = diag.get("plat_skip_cwal", 0) + 1
                                tagged.append((a, b_pt, None))
                                continue
                        elif w_part is not None:
                            pushed = True
                            if not _wall_has_cwal_plat_push(w_part, catalogs, nx, ny) and nb is not None and nb.id != b.id and nb.has_floor != 0:
                                hw_h = float(w_part.height_m) if w_part.height_m is not None else 0.0
                                if hw_h > 1e-4:
                                    z_top_clip = round(float(nb.base_z) + hw_h, 3)
                                    if diag is not None:
                                        diag["plat_clip_hw"] = diag.get("plat_clip_hw", 0) + 1
                            if diag is not None:
                                diag["plat_pushed"] = diag.get("plat_pushed", 0) + 1
                    tagged.append((a, b_pt, (p_inst, round(z_bot_nb, 3), pushed, z_top_clip)))

            for run_pts, is_closed, tag in _group_edge_runs(tagged):
                p_inst, z_bot, pushed, z_top_clip = tag
                cat = catalogs.get_platform_trim(p_inst)
                if cat is None:
                    continue
                mk_p, su_p, sv_p, um_p = _trim_mat_uv_params(catalogs, cat, ("plat_trims",))
                prof, pvs, pms = _prepare_profile_uv(
                    cat.pts, cat.modes, floor_z,
                    z_min_stretch=z_bot,
                    pushed_in=pushed,
                    x_clamp=TRIM_X_OFFSET_PLAT,
                    z_max_clip=z_top_clip,
                    close_profile=True,
                )
                if len(prof) < 2:
                    continue
                _extrude_trim_run(
                    md, run_pts, is_closed, prof, floor_z, mk_p, cap_ends=True,
                    prof_vs=pvs, prof_modes=pms, uv_mode=um_p, uv_scale=(su_p, sv_p),
                )

    return md


def build_friezes(lot, level: int) -> MeshData:
    md = MeshData(name=f"Sims4_Friezes_L{level}", level=level, category="friezes")
    catalogs = getattr(lot, "catalogs", None)
    if catalogs is None:
        return md

    cache = _build_level_block_cache(lot, level)
    wh = float(lot.wall_height(level))
    grouped: Dict[Tuple[int, float], List[Tuple[Tuple[float, float], Tuple[float, float]]]] = defaultdict(list)

    for b, _polys, _bbox in cache:
        if b.has_floor == 0 or b.has_ceiling == 0:
            continue
        ceil_z = float(b.base_z) + wh
        z_key = round(ceil_z, 4)

        for ci, contour in enumerate(b.contours):
            if len(contour.pts) < 3:
                continue
            inward = (ci > 0)
            raw_edges = _expand_contour_with_edge_styles(contour, inward=inward)
            for ea, eb, st in raw_edges:
                fri_inst = st.get("frieze", 0)
                if not fri_inst or fri_inst == EMPTY_FRIEZE_INST:
                    continue
                cat = catalogs.get_frieze(fri_inst)
                if cat is None or len(cat.pts) < 2:
                    continue
                is_arc_edge = bool(st.get("_is_arc"))
                sub_edges = _subdivide_edge_1m(ea, eb) if not is_arc_edge else [(ea, eb)]
                for a, b_pt in sub_edges:
                    dx, dy = b_pt[0] - a[0], b_pt[1] - a[1]
                    ln = math.hypot(dx, dy)
                    if ln < 1e-5:
                        continue
                    nx, ny = dy / ln, -dx / ln
                    mx, my = 0.5 * (a[0] + b_pt[0]), 0.5 * (a[1] + b_pt[1])
                    nb = _find_block_at(mx + nx * 0.25, my + ny * 0.25, cache)
                    if nb is not None and nb.id != b.id and nb.has_floor != 0 and nb.has_ceiling != 0:
                        continue
                    grouped[(fri_inst, z_key)].append((a, b_pt))

    for (fri_inst, z_key), segs in grouped.items():
        cat = catalogs.get_frieze(fri_inst)
        if cat is None:
            continue
        mk_fr, su_fr, sv_fr, um_fr = _trim_mat_uv_params(catalogs, cat, ("friezes",))
        z_anchor = z_key - cat.y_max
        prof, pvs, pms = _prepare_profile_uv(
            cat.pts, cat.modes, z_anchor,
            z_min_stretch=None,
            pushed_in=False,
            x_clamp=TRIM_X_OFFSET_FRIEZE,
            close_profile=True,
        )
        for run_pts, is_closed in _chain_directed_edges(segs):
            _extrude_trim_run(
                md, run_pts, is_closed, prof, z_anchor, mk_fr, cap_ends=True,
                prof_vs=pvs, prof_modes=pms, uv_mode=um_fr, uv_scale=(su_fr, sv_fr),
            )

    return md


def _build_ext_trim_product_edge_set(lot, level: int) -> Set[Tuple[Tuple[int, int], Tuple[int, int]]]:
    s = _build_wall_edge_set(lot, level, include_partitions=True)
    for attr in ("fences", "spandrels", "pool_walls"):
        for item in getattr(lot, attr, ()):
            if item.level != level:
                continue
            a, b = item.a, item.b
            s.add((a, b) if a < b else (b, a))
    return s


def _subdivide_grid_edge(
    a: Tuple[float, float],
    b: Tuple[float, float],
) -> List[Tuple[Tuple[float, float], Tuple[float, float]]]:
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    adx, ady = abs(dx), abs(dy)
    if (
        abs(dx - round(dx)) < 1e-4
        and abs(dy - round(dy)) < 1e-4
        and (adx < 1e-4 or ady < 1e-4 or abs(adx - ady) < 1e-4)
    ):
        n = max(1, int(round(max(adx, ady))))
        if n <= 1:
            return [(a, b)]
        return [
            (
                (a[0] + dx * (i / n), a[1] + dy * (i / n)),
                (a[0] + dx * ((i + 1) / n), a[1] + dy * ((i + 1) / n)),
            )
            for i in range(n)
        ]
    return _subdivide_edge_1m(a, b)


def _has_outside_floor_on_level(
    lot,
    level: int,
    mx: float,
    my: float,
    nx: float,
    ny: float,
) -> bool:
    u16 = getattr(lot, "u16_grids", None)
    if not u16:
        return False
    li = level - lot.min_level
    if li < 0:
        return False
    ox = mx + nx * 0.25
    oy = my + ny * 0.25
    gz = int(math.floor(ox))
    gx = int(math.floor(oy))
    if not (0 <= gx < lot.W and 0 <= gz < lot.H):
        return False
    if abs(nx) > 0.1 and abs(ny) > 0.1:
        if nx > 0.0:
            qs = (1, 2) if ny > 0.0 else (2, 3)
        else:
            qs = (0, 1) if ny > 0.0 else (0, 3)
    else:
        u = (ox - gz) - 0.5
        v = (oy - gx) - 0.5
        if abs(u) >= abs(v):
            qs = (0,) if u < 0.0 else (2,)
        else:
            qs = (3,) if v < 0.0 else (1,)
    layers = ("layer1", "layer0", "layer2") if level == 0 else ("layer0", "layer2")
    for lk in layers:
        g = u16.get(lk)
        if g is None:
            continue
        slice_i = 0 if lk == "layer1" else li
        if 0 <= slice_i < g.shape[0]:
            vals = [int(g[slice_i, gx, gz, q]) for q in qs]
            if vals[0] != 0 and all(v == vals[0] for v in vals):
                return True
    return False


def build_ext_trims(lot, level: int) -> MeshData:
    md = MeshData(name=f"Sims4_ExtTrims_L{level}", level=level, category="ext_trims")
    catalogs = getattr(lot, "catalogs", None)
    if catalogs is None:
        return md

    cache = _build_level_block_cache(lot, level)
    product_edges = _build_ext_trim_product_edge_set(lot, level) if level > 0 else set()
    diag = getattr(lot, "trim_diag", None)
    grouped: Dict[Tuple[int, float], List[Tuple[Tuple[float, float], Tuple[float, float]]]] = defaultdict(list)

    for b, _polys, _bbox in cache:
        if b.has_floor == 0:
            continue
        base_z = float(b.base_z)
        z_key = round(base_z, 4)
        for ci, contour in enumerate(b.contours):
            if len(contour.pts) < 3:
                continue
            inward = (ci > 0)
            raw_edges = _expand_contour_with_edge_styles(contour, inward=inward)
            for ea, eb, st in raw_edges:
                ext_inst = st.get("ext", 0)
                if not ext_inst or ext_inst == DEFAULT_EXT_TRIM_INST:
                    continue
                cat = catalogs.get_ext_trim(ext_inst)
                if cat is None or len(cat.pts) < 2:
                    continue
                is_arc_edge = bool(st.get("_is_arc"))
                sub_edges = _subdivide_grid_edge(ea, eb) if not is_arc_edge else [(ea, eb)]
                for a, b_pt in sub_edges:
                    dx, dy = b_pt[0] - a[0], b_pt[1] - a[1]
                    ln = math.hypot(dx, dy)
                    if ln < 1e-5:
                        continue
                    nx, ny = dy / ln, -dx / ln
                    mx, my = 0.5 * (a[0] + b_pt[0]), 0.5 * (a[1] + b_pt[1])
                    if level >= 0:
                        if _has_outside_floor_on_level(lot, level, mx, my, -nx, -ny):
                            if diag is not None:
                                diag["ext_keep_inside_floor"] = diag.get("ext_keep_inside_floor", 0) + 1
                        else:
                            edge_tag = st.get("_edge_tag")
                            if is_arc_edge:
                                if edge_tag != 3:
                                    continue
                            elif level > 0:
                                has_edge_ok = edge_tag in (0, 3)
                                if not has_edge_ok and product_edges:
                                    has_edge_ok = _edge_has_segment_on_line(a, b_pt, product_edges)
                                if not has_edge_ok:
                                    continue
                    nb = _find_block_at(mx + nx * 0.25, my + ny * 0.25, cache)
                    if nb is not None and nb.id != b.id and nb.has_floor != 0:
                        continue
                    if not is_arc_edge and level >= 0 and _has_outside_floor_on_level(lot, level, mx, my, nx, ny):
                        if diag is not None:
                            diag["ext_skip_outside_floor"] = diag.get("ext_skip_outside_floor", 0) + 1
                        continue
                    grouped[(ext_inst, z_key)].append((a, b_pt))

    for (ext_inst, z_key), segs in grouped.items():
        cat = catalogs.get_ext_trim(ext_inst)
        if cat is None:
            continue
        mk_e, su_e, sv_e, um_e = _trim_mat_uv_params(catalogs, cat, ("ext_trims",))
        prof, pvs, pms = _prepare_profile_uv(
            cat.pts, cat.modes, z_key,
            z_min_stretch=None,
            pushed_in=False,
            x_clamp=TRIM_X_OFFSET_EXT,
            close_profile=True,
        )
        for run_pts, is_closed in _chain_directed_edges(segs):
            _extrude_trim_run(
                md, run_pts, is_closed, prof, z_key, mk_e, cap_ends=True,
                prof_vs=pvs, prof_modes=pms, uv_mode=um_e, uv_scale=(su_e, sv_e),
            )

    return md


def _collect_halfwall_top_trims(lot, level: int) -> Dict[Tuple[Tuple[int, int], Tuple[int, int]], Tuple[int, float]]:
    edge_map: Dict[Tuple[Tuple[int, int], Tuple[int, int]], Tuple[int, float]] = {}
    for b in lot.blocks:
        if b.level != level or b.kind != 0:
            continue
        bz = float(b.base_z)
        for c in b.contours:
            n = len(c.pts)
            if n < 2:
                continue
            n_e = n if n >= 3 else 1
            for i in range(n_e):
                st = c.styles[i] if i < len(c.styles) else {}
                hwt = st.get("top_trim", 0)
                if not hwt:
                    continue
                p0 = c.pts[i]
                p1 = c.pts[(i + 1) % n]
                ek = (p0, p1) if p0 < p1 else (p1, p0)
                prev = edge_map.get(ek)
                if prev is None or (prev[0] == 0x180FF and hwt != 0x180FF):
                    edge_map[ek] = (hwt, bz)
    return edge_map


def _chain_undirected_segments(
    segs: List[Tuple[Tuple[float, float], Tuple[float, float]]],
) -> List[Tuple[List[Tuple[float, float]], bool]]:
    adj: Dict[Tuple[int, int], List[int]] = defaultdict(list)

    def _qk(p: Tuple[float, float]) -> Tuple[int, int]:
        return (int(round(p[0] * 100.0)), int(round(p[1] * 100.0)))

    for idx, (a, b) in enumerate(segs):
        adj[_qk(a)].append(idx)
        adj[_qk(b)].append(idx)

    used = [False] * len(segs)
    chains: List[Tuple[List[Tuple[float, float]], bool]] = []

    def _walk(start_idx: int) -> Tuple[List[Tuple[float, float]], bool]:
        used[start_idx] = True
        a, b = segs[start_idx]
        pts = [a, b]

        while True:
            k = _qk(pts[-1])
            nxt = None
            for ei in adj[k]:
                if not used[ei]:
                    nxt = ei
                    break
            if nxt is None:
                break
            used[nxt] = True
            ea, eb = segs[nxt]
            pts.append(eb if _qk(ea) == k else ea)

        while True:
            k = _qk(pts[0])
            nxt = None
            for ei in adj[k]:
                if not used[ei]:
                    nxt = ei
                    break
            if nxt is None:
                break
            used[nxt] = True
            ea, eb = segs[nxt]
            pts.insert(0, eb if _qk(ea) == k else ea)

        is_closed = len(pts) >= 4 and _qk(pts[0]) == _qk(pts[-1])
        if is_closed:
            pts.pop()
        return pts, is_closed

    for idx, (a, b) in enumerate(segs):
        if used[idx]:
            continue
        if len(adj[_qk(a)]) == 1 or len(adj[_qk(b)]) == 1:
            chains.append(_walk(idx))
    for idx in range(len(segs)):
        if not used[idx]:
            chains.append(_walk(idx))

    return chains


def _halfwall_open_end_tangents(
    chain_pts: Sequence[Tuple[float, float]],
    all_part_adj: Dict[Tuple[int, int], List[Tuple[float, float]]],
    diag: Optional[Dict[str, int]] = None,
) -> Tuple[Optional[Tuple[float, float]], Optional[Tuple[float, float]]]:
    if len(chain_pts) < 2:
        return None, None

    def _qk(p: Tuple[float, float]) -> Tuple[int, int]:
        return (int(round(p[0] * 100.0)), int(round(p[1] * 100.0)))

    def _norm_ts4(pa: Tuple[float, float], pb: Tuple[float, float]) -> Optional[Tuple[float, float]]:
        dx = float(pb[1]) - float(pa[1])  # x_ts4 = y_bl
        dz = float(pb[0]) - float(pa[0])  # z_ts4 = x_bl
        ln = math.hypot(dx, dz)
        if ln < 1e-6:
            return None
        return (dx / ln, dz / ln)

    start_tan: Optional[Tuple[float, float]] = None
    end_tan: Optional[Tuple[float, float]] = None

    k_start = _qk(chain_pts[0])
    k_s1 = _qk(chain_pts[1])
    prev_cands = [pt for pt in all_part_adj.get(k_start, ()) if _qk(pt) != k_s1]
    if len(prev_cands) == 1:
        t_prev = _norm_ts4(prev_cands[0], chain_pts[0])
        t_start = _norm_ts4(chain_pts[0], chain_pts[1])
        if t_prev is not None and t_start is not None:
            cross_s = t_start[0] * t_prev[1] - t_start[1] * t_prev[0]
            if cross_s < 0.0 or cross_s > 0.9999:
                dot_s = t_start[0] * t_prev[0] + t_start[1] * t_prev[1]
                nt_x = t_start[0] - dot_s * t_prev[0]
                nt_z = t_start[1] - dot_s * t_prev[1]
                start_tan = (nt_z, nt_x)  # Blender (X_bl, Y_bl) = (z_ts4, x_ts4)
                if diag is not None:
                    diag["hw_notch_start"] = diag.get("hw_notch_start", 0) + 1
            else:
                start_tan = (t_prev[1], t_prev[0])

    k_end = _qk(chain_pts[-1])
    k_em1 = _qk(chain_pts[-2])
    next_cands = [pt for pt in all_part_adj.get(k_end, ()) if _qk(pt) != k_em1]
    if len(next_cands) == 1:
        t_end = _norm_ts4(chain_pts[-2], chain_pts[-1])
        t_next = _norm_ts4(chain_pts[-1], next_cands[0])
        if t_end is not None and t_next is not None:
            cross_e = t_end[0] * t_next[1] - t_end[1] * t_next[0]
            if cross_e > 0.0 or cross_e < -0.9999:
                dot_e = t_end[0] * t_next[0] + t_end[1] * t_next[1]
                nt_x = t_end[0] - dot_e * t_next[0]
                nt_z = t_end[1] - dot_e * t_next[1]
                end_tan = (nt_z, nt_x)  # Blender (X_bl, Y_bl) = (z_ts4, x_ts4)
                if diag is not None:
                    diag["hw_notch_end"] = diag.get("hw_notch_end", 0) + 1
            else:
                end_tan = (t_next[1], t_next[0])

    return start_tan, end_tan


def build_halfwall_trims(lot, level: int) -> MeshData:
    md = MeshData(name=f"Sims4_HalfWallTrims_L{level}", level=level, category="hw_trims")
    catalogs = getattr(lot, "catalogs", None)
    if catalogs is None:
        return md

    parts = [p for p in getattr(lot, "partitions", ()) if p.level == level]
    if not parts:
        return md

    edge_map = _collect_halfwall_top_trims(lot, level)
    cache = _build_level_block_cache(lot, level)
    nom_z = lot.level_z(level) + (lot.below_z_offset if level < 0 else lot.above_z_offset)

    groups: Dict[Tuple[int, float], List[Tuple[Tuple[float, float], Tuple[float, float]]]] = defaultdict(list)

    for p in parts:
        ek = (p.a, p.b) if p.a < p.b else (p.b, p.a)
        hwt_inst = p.halfwall_trim
        bz_hint = None
        if ek in edge_map:
            if not hwt_inst:
                hwt_inst = edge_map[ek][0]
            bz_hint = edge_map[ek][1]
        else:
            mx_p = 0.5 * (p.a[0] + p.b[0])
            my_p = 0.5 * (p.a[1] + p.b[1])
            for (ea, eb), (cand_hwt, cand_bz) in edge_map.items():
                if (min(ea[0], eb[0]) - 0.05 <= mx_p <= max(ea[0], eb[0]) + 0.05 and
                        min(ea[1], eb[1]) - 0.05 <= my_p <= max(ea[1], eb[1]) + 0.05):
                    edx, edy = eb[0] - ea[0], eb[1] - ea[1]
                    eln = math.hypot(edx, edy)
                    if eln > 1e-6:
                        dist = abs((mx_p - ea[0]) * edy - (my_p - ea[1]) * edx) / eln
                        if dist < 0.05:
                            if not hwt_inst:
                                hwt_inst = cand_hwt
                            bz_hint = cand_bz
                            break
        if not hwt_inst:
            continue
        cat = catalogs.get_halfwall_trim(hwt_inst)
        if cat is None or len(cat.pts) < 2:
            continue

        ax, ay = float(p.a[0]), float(p.a[1])
        bx, by = float(p.b[0]), float(p.b[1])
        mx, my = 0.5 * (ax + bx), 0.5 * (ay + by)
        dx, dy = bx - ax, by - ay
        ln = math.hypot(dx, dy)
        if ln < 1e-5:
            continue
        nx, ny = dy / ln, -dx / ln
        b1 = _find_block_at(mx + nx * 0.15, my + ny * 0.15, cache)
        b2 = _find_block_at(mx - nx * 0.15, my - ny * 0.15, cache)
        zs = [float(bb.base_z) for bb in (b1, b2) if bb is not None and bb.has_floor != 0]
        if zs:
            z_base = max(zs)
        elif bz_hint is not None:
            z_base = bz_hint
        else:
            z_base = nom_z

        part_h = float(p.height_m) if p.height_m is not None else 1.25
        z_top = z_base + part_h
        groups[(hwt_inst, round(z_top, 3))].append(((ax, ay), (bx, by)))

    all_part_adj: Dict[Tuple[int, int], List[Tuple[float, float]]] = defaultdict(list)
    for p in parts:
        ax_p, ay_p = float(p.a[0]), float(p.a[1])
        bx_p, by_p = float(p.b[0]), float(p.b[1])
        if math.hypot(bx_p - ax_p, by_p - ay_p) < 1e-5:
            continue
        ka = (int(round(ax_p * 100.0)), int(round(ay_p * 100.0)))
        kb = (int(round(bx_p * 100.0)), int(round(by_p * 100.0)))
        all_part_adj[ka].append((bx_p, by_p))
        all_part_adj[kb].append((ax_p, ay_p))
    diag = getattr(lot, "trim_diag", None)

    for (hwt_inst, z_top), segs in groups.items():
        cat = catalogs.get_halfwall_trim(hwt_inst)
        if cat is None:
            continue
        mk_hw, su_hw, sv_hw, um_hw = _trim_mat_uv_params(catalogs, cat, ("hw_trims",))
        mk_hw_masked = _halfwall_trim_masked_mat_key(catalogs, cat, ("hw_trims",))
        prof, pvs, pms = _prepare_profile_uv(
            cat.pts, cat.modes, z_top,
            z_min_stretch=None,
            pushed_in=False,
            x_clamp=TRIM_X_OFFSET_HALFWALL,
        )
        if len(prof) < 2:
            continue
        for chain_pts, is_closed in _chain_undirected_segments(segs):
            st1, et1 = (None, None) if is_closed else _halfwall_open_end_tangents(chain_pts, all_part_adj, diag)
            _extrude_trim_run(
                md, chain_pts, is_closed, prof, z_top, mk_hw, cap_ends=True,
                prof_vs=pvs, prof_modes=pms, uv_mode=um_hw, uv_scale=(su_hw, sv_hw),
                start_tangent=st1, end_tangent=et1, masked_mat_key=mk_hw_masked,
            )
            rev_pts = list(reversed(chain_pts))
            st2, et2 = (None, None) if is_closed else _halfwall_open_end_tangents(rev_pts, all_part_adj, diag)
            _extrude_trim_run(
                md, rev_pts, is_closed, prof, z_top, mk_hw, cap_ends=True,
                prof_vs=pvs, prof_modes=pms, uv_mode=um_hw, uv_scale=(su_hw, sv_hw),
                start_tangent=st2, end_tangent=et2, masked_mat_key=mk_hw_masked,
            )

    return md


def build_all_trims_for_level(lot, level: int) -> List[MeshData]:
    fnd_md, stilt_md = build_foundation_trims_and_stilts(lot, level)
    plat_md = build_platform_trims(lot, level)
    fri_md = build_friezes(lot, level)
    ext_md = build_ext_trims(lot, level)
    hw_md = build_halfwall_trims(lot, level)
    return [md for md in (fnd_md, stilt_md, plat_md, fri_md, ext_md, hw_md) if md and not md.is_empty()]
