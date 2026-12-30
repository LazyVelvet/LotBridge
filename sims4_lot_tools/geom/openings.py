# -*- coding: utf-8 -*-

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from ..config import WALL_HALF_THICK
from .exterior_3d import _add_ts4_mesh_quat, _is_diag_quat, _quat_y_angle
from .mesh_data import (
    MeshData,
    clip_poly_by_halfplane,
    poly_signed_area,
    triangulate_2d_with_holes,
)


@dataclass
class OpeningCutout:
    level: int
    guid: int
    name: str
    modl_key: Tuple[int, int, int]
    origin_ts4: Tuple[float, float, float]
    origin_bl: Tuple[float, float, float]
    quat: Tuple[float, float, float, float]
    dir_bl: Tuple[float, float]
    scale: float
    loops: List[List[Tuple[float, float]]]


def collect_openings_for_level(lot, level: int) -> List[OpeningCutout]:
    catalogs = getattr(lot, "catalogs", None)
    if catalogs is None:
        return []
    out: List[OpeningCutout] = []
    for obj in getattr(lot, "objects", ()):
        if int(obj.level) != level:
            continue
        is_diag = _is_diag_quat(obj.quat)
        data = catalogs.get_opening_data(obj.guid, is_diag, int(obj.model_idx))
        if data is None:
            continue
        mk, loops, name = data
        px, py_up, pz = float(obj.pos[0]), float(obj.pos[1]), float(obj.pos[2])
        ang = _quat_y_angle(obj.quat)
        ux_bl = -math.sin(ang)
        uy_bl = math.cos(ang)
        sc = float(obj.scale) if obj.scale else 1.0
        out.append(OpeningCutout(
            level=level,
            guid=int(obj.guid),
            name=name,
            modl_key=mk,
            origin_ts4=(px, py_up, pz),
            origin_bl=(pz, px, py_up),
            quat=obj.quat,
            dir_bl=(ux_bl, uy_bl),
            scale=sc,
            loops=loops,
        ))
    return out


def build_openings_mesh_for_level(lot, level: int) -> Optional[MeshData]:
    catalogs = getattr(lot, "catalogs", None)
    if catalogs is None:
        return None
    openings = collect_openings_for_level(lot, level)
    if not openings:
        return None
    md = MeshData(name=f"Sims4_Openings_L{level}", level=level, category="openings")
    for op in openings:
        obj_def = catalogs.get_obj_def(op.guid)
        op_vh = obj_def.variant_hash if obj_def is not None else 0
        meshes = catalogs.get_best_modl_meshes(op.modl_key, variant_hash=op_vh)
        if not meshes:
            continue
        _add_ts4_mesh_quat(
            md,
            meshes,
            ("openings", op.guid),
            op.origin_ts4,
            op.quat,
            op.scale,
        )
    return md if not md.is_empty() else None



def _dedup_ring(pts: List[Tuple[float, float]], eps: float = 1e-5) -> List[Tuple[float, float]]:
    if not pts:
        return []
    out = [pts[0]]
    for p in pts[1:]:
        if abs(p[0] - out[-1][0]) > eps or abs(p[1] - out[-1][1]) > eps:
            out.append(p)
    if len(out) > 1 and abs(out[0][0] - out[-1][0]) <= eps and abs(out[0][1] - out[-1][1]) <= eps:
        out.pop()
    return out


def _subtract_intervals(base_a: float, base_b: float, cuts: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    segs = [(base_a, base_b)]
    for ca, cb in cuts:
        nxt = []
        for sa, sb in segs:
            if cb <= sa + 1e-5 or ca >= sb - 1e-5:
                nxt.append((sa, sb))
                continue
            if ca > sa + 1e-5:
                nxt.append((sa, ca))
            if cb < sb - 1e-5:
                nxt.append((cb, sb))
        segs = nxt
    return segs


def project_cutouts_to_wall_panel(
    openings: Sequence[OpeningCutout],
    ax: float, ay: float,
    bx: float, by: float,
    zb_a: float, zb_b: float,
    zt_a: float, zt_b: float,
    is_curved_chord: bool = False,
) -> List[List[Tuple[float, float]]]:
    if not openings:
        return []
    dx, dy = bx - ax, by - ay
    L = math.hypot(dx, dy)
    if L < 1e-6:
        return []
    wx, wy = dx / L, dy / L
    min_cos = 0.7 if is_curved_chord else 0.99
    max_dist = 0.16 if is_curved_chord else 0.12

    out_loops: List[List[Tuple[float, float]]] = []
    for op in openings:
        dot = wx * op.dir_bl[0] + wy * op.dir_bl[1]
        if abs(dot) < min_cos:
            continue
        ox, oy, oz = op.origin_bl
        dist = abs((ox - ax) * (-wy) + (oy - ay) * wx)
        if dist > max_dist:
            continue
        u_c = (ox - ax) * wx + (oy - ay) * wy
        sgn = 1.0 if dot >= 0.0 else -1.0
        sc = op.scale if op.scale else 1.0

        for loop in op.loops:
            proj: List[Tuple[float, float]] = []
            u_min, u_max = 1e30, -1e30
            v_min, v_max = 1e30, -1e30
            for lx, ly in loop:
                u = u_c + sgn * lx * sc
                t = max(0.0, min(1.0, u / L))
                zb_u = zb_a + t * (zb_b - zb_a)
                v = (oz + ly * sc) - zb_u
                proj.append((u, v))
                if u < u_min:
                    u_min = u
                if u > u_max:
                    u_max = u
                if v < v_min:
                    v_min = v
                if v > v_max:
                    v_max = v
            h_max = max(zt_a - zb_a, zt_b - zb_b)
            if u_max <= 1e-4 or u_min >= L - 1e-4:
                continue
            if v_max <= 1e-4 or v_min >= h_max - 1e-4:
                continue
            out_loops.append(proj)
    return out_loops


def _point_key(p: Tuple[float, float], scale: float = 1e4) -> Tuple[int, int]:
    return (int(round(p[0] * scale)), int(round(p[1] * scale)))


def _clip_and_triangulate_panel(
    panel_len: float,
    h_a: float,
    h_b: float,
    holes_uv: List[List[Tuple[float, float]]],
    u_shift: float = 0.0,
):
    H = max(h_a, h_b)
    dh = h_b - h_a
    L_top = math.hypot(panel_len, dh)
    eps = 1e-4
    s_rb = panel_len
    s_rt = panel_len + h_b
    s_lt = panel_len + h_b + L_top
    P = s_lt + h_a

    def _on_top_edge(p: Tuple[float, float]) -> bool:
        return abs((p[1] - h_a) * panel_len - dh * p[0]) / L_top <= eps

    def _on_panel_edge(p: Tuple[float, float]) -> bool:
        u, v = p
        if v <= eps:
            return True
        if h_b > eps and u >= panel_len - eps:
            return True
        if h_a > eps and u <= eps:
            return True
        return _on_top_edge(p)

    def _seg_on_same_edge(p0: Tuple[float, float], p1: Tuple[float, float]) -> Optional[str]:
        if p0[1] <= eps and p1[1] <= eps:
            return "bot"
        if _on_top_edge(p0) and _on_top_edge(p1):
            return "top"
        if h_a > eps and p0[0] <= eps and p1[0] <= eps:
            return "left"
        if h_b > eps and p0[0] >= panel_len - eps and p1[0] >= panel_len - eps:
            return "right"
        return None

    def _pt_on_panel_at_s(s: float) -> Tuple[float, float]:
        s = s % P
        if s <= s_rb:
            return (s, 0.0)
        if s <= s_rt:
            return (panel_len, s - s_rb)
        if s <= s_lt:
            t = (s - s_rt) / L_top
            return (panel_len * (1.0 - t), h_b + (h_a - h_b) * t)
        return (0.0, h_a - (s - s_lt))

    def _top_s(u: float) -> float:
        t = max(0.0, min(1.0, (panel_len - u) / panel_len))
        return s_rt + t * L_top

    interior_holes: List[List[Tuple[float, float]]] = []
    chains: List[List[Tuple[float, float]]] = []
    perim_cuts: List[Tuple[float, float]] = []
    bot_cuts: List[Tuple[float, float]] = []
    top_cuts: List[Tuple[float, float]] = []
    cap_a_cuts: List[Tuple[float, float]] = []
    cap_b_cuts: List[Tuple[float, float]] = []
    applied = 0

    def _add_perim_cut(s0: float, s1: float):
        a, b = s1 % P, s0 % P
        if abs(a - b) < 1e-6:
            return
        if a < b:
            perim_cuts.append((a, b))
        else:
            perim_cuts.append((a, P))
            perim_cuts.append((0.0, b))

    for raw_h in holes_uv:
        if len(raw_h) < 3:
            continue
        cp = [(u - u_shift, v) for u, v in raw_h] if abs(u_shift) > 1e-9 else list(raw_h)
        if poly_signed_area(cp) > 0:
            cp.reverse()
        cp = clip_poly_by_halfplane(cp, 0.0, H, 0.0, 0.0)           # u >= 0
        cp = clip_poly_by_halfplane(cp, panel_len, 0.0, panel_len, H)  # u <= panel_len
        cp = clip_poly_by_halfplane(cp, 0.0, 0.0, panel_len, 0.0)   # v >= 0
        cp = clip_poly_by_halfplane(cp, panel_len, h_b, 0.0, h_a)   # v <= v_top(u)
        cp = _dedup_ring(cp, eps=1e-5)
        if len(cp) < 3 or abs(poly_signed_area(cp)) < 1e-5:
            continue
        if poly_signed_area(cp) > 0:
            cp.reverse()

        applied += 1
        nc = len(cp)
        on_b = [_on_panel_edge(p) for p in cp]
        has_bnd_edge = False
        for i in range(nc):
            p0 = cp[i]
            p1 = cp[(i + 1) % nc]
            ek = _seg_on_same_edge(p0, p1)
            if ek is not None:
                has_bnd_edge = True
                if ek == "bot":
                    bot_cuts.append((min(p0[0], p1[0]), max(p0[0], p1[0])))
                    _add_perim_cut(p0[0], p1[0])
                elif ek == "top":
                    top_cuts.append((min(p0[0], p1[0]), max(p0[0], p1[0])))
                    _add_perim_cut(_top_s(p0[0]), _top_s(p1[0]))
                elif ek == "left":
                    cap_a_cuts.append((min(p0[1], p1[1]), max(p0[1], p1[1])))
                    _add_perim_cut(s_lt + (h_a - p0[1]), s_lt + (h_a - p1[1]))
                elif ek == "right":
                    cap_b_cuts.append((min(p0[1], p1[1]), max(p0[1], p1[1])))
                    _add_perim_cut(s_rb + p0[1], s_rb + p1[1])
                continue

        if not any(on_b) or not has_bnd_edge:
            interior_holes.append(cp)
            continue

        for i in range(nc):
            p0 = cp[i]
            p1 = cp[(i + 1) % nc]
            if on_b[i] and _seg_on_same_edge(p0, p1) is None:
                chain = [p0]
                k = (i + 1) % nc
                steps = 0
                while steps < nc:
                    chain.append(cp[k])
                    steps += 1
                    if on_b[k]:
                        break
                    k = (k + 1) % nc
                if len(chain) >= 2:
                    chains.append(chain)

    outer_cycles: List[List[Tuple[float, float]]] = []
    if not chains and not perim_cuts:
        base_ring = _dedup_ring([(0.0, 0.0), (panel_len, 0.0), (panel_len, h_b), (0.0, h_a)], eps=1e-5)
        if len(base_ring) >= 3 and poly_signed_area(base_ring) > 1e-5:
            outer_cycles.append(base_ring)
    elif chains:
        rem_perim = _subtract_intervals(0.0, P, perim_cuts)
        corners_s = [0.0, s_rb, s_rt, s_lt, P]
        all_chains: List[List[Tuple[float, float]]] = list(chains)
        for a, b in rem_perim:
            if b - a < 1e-5:
                continue
            cpts = [_pt_on_panel_at_s(a)]
            for cs in corners_s:
                if a + 1e-5 < cs < b - 1e-5:
                    cpts.append(_pt_on_panel_at_s(cs))
            cpts.append(_pt_on_panel_at_s(b))
            all_chains.append(cpts)

        from collections import defaultdict
        by_start: dict = defaultdict(list)
        used = [False] * len(all_chains)
        for ci, ch in enumerate(all_chains):
            by_start[_point_key(ch[0])].append(ci)

        for ci in range(len(all_chains)):
            if used[ci]:
                continue
            ring: List[Tuple[float, float]] = []
            cur = ci
            guard = len(all_chains) + 2
            closed = False
            while not used[cur] and guard > 0:
                guard -= 1
                used[cur] = True
                ch = all_chains[cur]
                ring.extend(ch[:-1])
                ek = _point_key(ch[-1])
                if ek == _point_key(all_chains[ci][0]):
                    closed = True
                    break
                nxt = -1
                for cand in by_start.get(ek, ()):
                    if not used[cand]:
                        nxt = cand
                        break
                if nxt < 0:
                    ex, ey = ch[-1]
                    best_d = 2e-3
                    for j, och in enumerate(all_chains):
                        if not used[j]:
                            d = math.hypot(och[0][0] - ex, och[0][1] - ey)
                            if d < best_d:
                                best_d = d
                                nxt = j
                if nxt < 0:
                    break
                cur = nxt
            ring = _dedup_ring(ring, eps=1e-5)
            if closed and len(ring) >= 3 and poly_signed_area(ring) > 1e-5:
                outer_cycles.append(ring)

    from .mesh_data import point_in_poly
    outer_results = []
    for outer in outer_cycles:
        my_holes = [h for h in interior_holes if point_in_poly(h[0][0], h[0][1], outer)]
        verts_2d, tris = triangulate_2d_with_holes(outer, my_holes)
        valid_tris = []
        for i0, i1, i2 in tris:
            x0, y0 = verts_2d[i0]
            x1, y1 = verts_2d[i1]
            x2, y2 = verts_2d[i2]
            if abs((x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)) > 1e-8:
                valid_tris.append((i0, i1, i2))
        if valid_tris:
            outer_results.append((verts_2d, valid_tris))

    return applied, outer_results, bot_cuts, top_cuts, cap_a_cuts, cap_b_cuts


def build_wall_panel_with_cutouts(
    md: MeshData,
    p_al: Tuple[float, float], p_ar: Tuple[float, float],
    p_bl: Tuple[float, float], p_br: Tuple[float, float],
    zb_a: float, zb_b: float, zt_a: float, zt_b: float,
    holes_uv: List[List[Tuple[float, float]]],
    mat_key: tuple,
    cap_a: bool = True,
    cap_b: bool = True,
    draw_top: bool = True,
    draw_bot: bool = True,
    mat_left: Optional[tuple] = None,
    mat_right: Optional[tuple] = None,
    uv_left_fn=None,
    uv_right_fn=None,
    uv_left_cap_fn=None,
    uv_right_cap_fn=None,
    uv_cap_a_full_fn=None,
    uv_cap_b_full_fn=None,
    mat_cap_a_full: Optional[tuple] = None,
    mat_cap_b_full: Optional[tuple] = None,
    u_world_offset: float = 0.0,
    axis_a: Optional[Tuple[float, float]] = None,
    axis_b: Optional[Tuple[float, float]] = None,
    top_md: Optional[MeshData] = None,
    top_md_left: Optional[MeshData] = None,
    top_md_right: Optional[MeshData] = None,
) -> int:
    L = math.hypot((p_bl[0] + p_br[0] - p_al[0] - p_ar[0]) * 0.5, (p_bl[1] + p_br[1] - p_al[1] - p_ar[1]) * 0.5)
    h_a = max(0.0, zt_a - zb_a)
    h_b = max(0.0, zt_b - zb_b)
    H = max(h_a, h_b)
    if L < 1e-6 or H < 1e-6:
        return 0

    dh = h_b - h_a

    def _v_top(u: float) -> float:
        return h_a + dh * max(0.0, min(1.0, u / L))

    def _to_front(u: float, v: float) -> Tuple[float, float, float]:
        t = max(0.0, min(1.0, u / L))
        x = p_al[0] + t * (p_bl[0] - p_al[0])
        y = p_al[1] + t * (p_bl[1] - p_al[1])
        zb = zb_a + t * (zb_b - zb_a)
        return (x, y, zb + v)

    def _to_back(u: float, v: float) -> Tuple[float, float, float]:
        t = max(0.0, min(1.0, u / L))
        x = p_ar[0] + t * (p_br[0] - p_ar[0])
        y = p_ar[1] + t * (p_br[1] - p_ar[1])
        zb = zb_a + t * (zb_b - zb_a)
        return (x, y, zb + v)

    mk_l = mat_left if mat_left is not None else mat_key
    mk_r = mat_right if mat_right is not None else mat_key

    use_axis = False
    if axis_a is not None and axis_b is not None:
        adx = axis_b[0] - axis_a[0]
        ady = axis_b[1] - axis_a[1]
        L_axis = math.hypot(adx, ady)
        if L_axis > 1e-6:
            wx, wy = adx / L_axis, ady / L_axis
            u_al = (p_al[0] - axis_a[0]) * wx + (p_al[1] - axis_a[1]) * wy
            u_bl = (p_bl[0] - axis_a[0]) * wx + (p_bl[1] - axis_a[1]) * wy
            u_ar = (p_ar[0] - axis_a[0]) * wx + (p_ar[1] - axis_a[1]) * wy
            u_br = (p_br[0] - axis_a[0]) * wx + (p_br[1] - axis_a[1]) * wy
            span_l = u_bl - u_al
            span_r = u_br - u_ar
            if span_l > 1e-5 and span_r > 1e-5:
                use_axis = True

    if use_axis:
        def _to_front_exact(u_loc: float, v: float) -> Tuple[float, float, float]:
            t = max(0.0, min(1.0, u_loc / span_l))
            x = p_al[0] + t * (p_bl[0] - p_al[0])
            y = p_al[1] + t * (p_bl[1] - p_al[1])
            zb = zb_a + t * (zb_b - zb_a)
            return (x, y, zb + v)

        def _to_back_exact(u_loc: float, v: float) -> Tuple[float, float, float]:
            t = max(0.0, min(1.0, u_loc / span_r))
            x = p_ar[0] + t * (p_br[0] - p_ar[0])
            y = p_ar[1] + t * (p_br[1] - p_ar[1])
            zb = zb_a + t * (zb_b - zb_a)
            return (x, y, zb + v)

        def _h_at_u(u_axis: float) -> float:
            return h_a + dh * max(0.0, min(1.0, u_axis / L_axis))

        h_al, h_bl = _h_at_u(u_al), _h_at_u(u_bl)
        h_ar, h_br = _h_at_u(u_ar), _h_at_u(u_br)
        app_l, out_l, bot_l, top_l, cap_a_cuts, _ = _clip_and_triangulate_panel(span_l, h_al, h_bl, holes_uv, u_shift=u_al)
        app_r, out_r, bot_r, top_r, _, cap_b_cuts = _clip_and_triangulate_panel(span_r, h_ar, h_br, holes_uv, u_shift=u_ar)
        applied = max(app_l, app_r)

        for verts_2d, valid_tris in out_r:
            back_pts = [_to_back_exact(u, v) for u, v in verts_2d]
            base_b = len(md.verts)
            md.verts.extend(back_pts)
            for i0, i1, i2 in valid_tris:
                md.faces.append((base_b + i0, base_b + i1, base_b + i2))
                md.mat_keys.append(mk_r)
                if uv_right_fn is not None:
                    md.uvs.append([
                        uv_right_fn(u_world_offset + u_ar + verts_2d[i0][0], back_pts[i0][2]),
                        uv_right_fn(u_world_offset + u_ar + verts_2d[i1][0], back_pts[i1][2]),
                        uv_right_fn(u_world_offset + u_ar + verts_2d[i2][0], back_pts[i2][2]),
                    ])
                else:
                    md.uvs.append([(0.0, 0.0), (0.0, 0.0), (0.0, 0.0)])

        for verts_2d, valid_tris in out_l:
            front_pts = [_to_front_exact(u, v) for u, v in verts_2d]
            base_f = len(md.verts)
            md.verts.extend(front_pts)
            for i0, i1, i2 in valid_tris:
                md.faces.append((base_f + i0, base_f + i2, base_f + i1))
                md.mat_keys.append(mk_l)
                if uv_left_fn is not None:
                    md.uvs.append([
                        uv_left_fn(u_world_offset + u_al + verts_2d[i0][0], front_pts[i0][2]),
                        uv_left_fn(u_world_offset + u_al + verts_2d[i2][0], front_pts[i2][2]),
                        uv_left_fn(u_world_offset + u_al + verts_2d[i1][0], front_pts[i1][2]),
                    ])
                else:
                    md.uvs.append([(0.0, 0.0), (0.0, 0.0), (0.0, 0.0)])

        u_mid_start = 0.5 * (u_al + u_ar)
        bot_cuts = [(a + u_al - u_mid_start, b + u_al - u_mid_start) for a, b in bot_l] + [
            (a + u_ar - u_mid_start, b + u_ar - u_mid_start) for a, b in bot_r
        ]
        top_cuts = [(a + u_al - u_mid_start, b + u_al - u_mid_start) for a, b in top_l] + [
            (a + u_ar - u_mid_start, b + u_ar - u_mid_start) for a, b in top_r
        ]
    else:
        applied, outer_results, bot_cuts, top_cuts, cap_a_cuts, cap_b_cuts = _clip_and_triangulate_panel(
            L, h_a, h_b, holes_uv, u_shift=0.0
        )
        for verts_2d, valid_tris in outer_results:
            front_pts = [_to_front(u, v) for u, v in verts_2d]
            back_pts = [_to_back(u, v) for u, v in verts_2d]

            base_b = len(md.verts)
            md.verts.extend(back_pts)
            for i0, i1, i2 in valid_tris:
                md.faces.append((base_b + i0, base_b + i1, base_b + i2))
                md.mat_keys.append(mk_r)
                if uv_right_fn is not None:
                    md.uvs.append([
                        uv_right_fn(u_world_offset + verts_2d[i0][0], back_pts[i0][2]),
                        uv_right_fn(u_world_offset + verts_2d[i1][0], back_pts[i1][2]),
                        uv_right_fn(u_world_offset + verts_2d[i2][0], back_pts[i2][2]),
                    ])
                else:
                    md.uvs.append([(0.0, 0.0), (0.0, 0.0), (0.0, 0.0)])

            base_f = len(md.verts)
            md.verts.extend(front_pts)
            for i0, i1, i2 in valid_tris:
                md.faces.append((base_f + i0, base_f + i2, base_f + i1))
                md.mat_keys.append(mk_l)
                if uv_left_fn is not None:
                    md.uvs.append([
                        uv_left_fn(u_world_offset + verts_2d[i0][0], front_pts[i0][2]),
                        uv_left_fn(u_world_offset + verts_2d[i2][0], front_pts[i2][2]),
                        uv_left_fn(u_world_offset + verts_2d[i1][0], front_pts[i1][2]),
                    ])
                else:
                    md.uvs.append([(0.0, 0.0), (0.0, 0.0), (0.0, 0.0)])

    if draw_top:
        default_top = top_md if top_md is not None else md
        t_left = top_md_left if top_md_left is not None else default_top
        t_right = top_md_right if top_md_right is not None else default_top
        split_top = t_left is not t_right
        for ua, ub in _subtract_intervals(0.0, L, top_cuts):
            va, vb = _v_top(ua), _v_top(ub)
            pa_b, pb_b = _to_back(ua, va), _to_back(ub, vb)
            pa_f, pb_f = _to_front(ua, va), _to_front(ub, vb)
            if split_top:
                ma = (0.5 * (pa_b[0] + pa_f[0]), 0.5 * (pa_b[1] + pa_f[1]), 0.5 * (pa_b[2] + pa_f[2]))
                mb = (0.5 * (pb_b[0] + pb_f[0]), 0.5 * (pb_b[1] + pb_f[1]), 0.5 * (pb_b[2] + pb_f[2]))
                t_right.add_face((pa_b, pb_b, mb, ma), mat_key=mat_key)
                t_left.add_face((ma, mb, pb_f, pa_f), mat_key=mat_key)
            else:
                default_top.add_face((pa_b, pb_b, pb_f, pa_f), mat_key=mat_key)
    if draw_bot:
        for ua, ub in _subtract_intervals(0.0, L, bot_cuts):
            md.add_face((_to_front(ua, 0.0), _to_front(ub, 0.0), _to_back(ub, 0.0), _to_back(ua, 0.0)), mat_key=mat_key)
    if cap_a and h_a > 1e-5:
        u_cap_mid = 1.0 - WALL_HALF_THICK
        u_cap_in_full = 1.0 - 2.0 * WALL_HALF_THICK
        u_cap_out = 1.0
        for va, vb in _subtract_intervals(0.0, h_a, cap_a_cuts):
            fl = _to_front(0.0, va)
            fr = _to_back(0.0, va)
            tr = _to_back(0.0, vb)
            tl = _to_front(0.0, vb)
            za0, za1 = zb_a + va, zb_a + vb
            if uv_cap_a_full_fn is not None:
                md.add_face(
                    (fl, fr, tr, tl),
                    uv_pts=(
                        uv_cap_a_full_fn(u_cap_in_full, za0),
                        uv_cap_a_full_fn(u_cap_out, za0),
                        uv_cap_a_full_fn(u_cap_out, za1),
                        uv_cap_a_full_fn(u_cap_in_full, za1),
                    ),
                    mat_key=mat_cap_a_full if mat_cap_a_full is not None else mk_r,
                )
            elif uv_left_cap_fn is not None and uv_right_cap_fn is not None:
                fm = (0.5 * (fl[0] + fr[0]), 0.5 * (fl[1] + fr[1]), fl[2])
                tm = (0.5 * (tl[0] + tr[0]), 0.5 * (tl[1] + tr[1]), tl[2])
                md.add_face(
                    (fl, fm, tm, tl),
                    uv_pts=(
                        uv_left_cap_fn(u_cap_out, za0),
                        uv_left_cap_fn(u_cap_mid, za0),
                        uv_left_cap_fn(u_cap_mid, za1),
                        uv_left_cap_fn(u_cap_out, za1),
                    ),
                    mat_key=mk_l,
                )
                md.add_face(
                    (fm, fr, tr, tm),
                    uv_pts=(
                        uv_right_cap_fn(u_cap_mid, za0),
                        uv_right_cap_fn(u_cap_out, za0),
                        uv_right_cap_fn(u_cap_out, za1),
                        uv_right_cap_fn(u_cap_mid, za1),
                    ),
                    mat_key=mk_r,
                )
            else:
                md.add_face((fl, fr, tr, tl), mat_key=mat_key)
    if cap_b and h_b > 1e-5:
        u_cap_mid = 1.0 - WALL_HALF_THICK
        u_cap_in_full = 1.0 - 2.0 * WALL_HALF_THICK
        u_cap_out = 1.0
        for va, vb in _subtract_intervals(0.0, h_b, cap_b_cuts):
            fr = _to_back(L, va)
            fl = _to_front(L, va)
            tl = _to_front(L, vb)
            tr = _to_back(L, vb)
            zb0, zb1 = zb_b + va, zb_b + vb
            if uv_cap_b_full_fn is not None:
                md.add_face(
                    (fr, fl, tl, tr),
                    uv_pts=(
                        uv_cap_b_full_fn(u_cap_in_full, zb0),
                        uv_cap_b_full_fn(u_cap_out, zb0),
                        uv_cap_b_full_fn(u_cap_out, zb1),
                        uv_cap_b_full_fn(u_cap_in_full, zb1),
                    ),
                    mat_key=mat_cap_b_full if mat_cap_b_full is not None else mk_l,
                )
            elif uv_left_cap_fn is not None and uv_right_cap_fn is not None:
                fm = (0.5 * (fl[0] + fr[0]), 0.5 * (fl[1] + fr[1]), fl[2])
                tm = (0.5 * (tl[0] + tr[0]), 0.5 * (tl[1] + tr[1]), tl[2])
                md.add_face(
                    (fr, fm, tm, tr),
                    uv_pts=(
                        uv_right_cap_fn(u_cap_out, zb0),
                        uv_right_cap_fn(u_cap_mid, zb0),
                        uv_right_cap_fn(u_cap_mid, zb1),
                        uv_right_cap_fn(u_cap_out, zb1),
                    ),
                    mat_key=mk_r,
                )
                md.add_face(
                    (fm, fl, tl, tm),
                    uv_pts=(
                        uv_left_cap_fn(u_cap_mid, zb0),
                        uv_left_cap_fn(u_cap_out, zb0),
                        uv_left_cap_fn(u_cap_out, zb1),
                        uv_left_cap_fn(u_cap_mid, zb1),
                    ),
                    mat_key=mk_l,
                )
            else:
                md.add_face((fr, fl, tl, tr), mat_key=mat_key)

    return applied
