# -*- coding: utf-8 -*-

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def s4_mat_key(mat_info, fallback: tuple) -> tuple:
    if mat_info is None:
        return fallback
    if not mat_info.diffuse_inst and not mat_info.shader_hash:
        return fallback
    return (
        "s4_mat",
        int(mat_info.diffuse_inst),
        int(mat_info.shader_hash),
        round(float(mat_info.alpha_threshold), 3),
        tuple(mat_info.tint),
        1 if mat_info.double_sided else 0,
        round(float(mat_info.transparency), 3),
        int(mat_info.diffuse_grp),
    )


def s4_roof_mat_key(mat_info, fallback: tuple) -> tuple:
    if mat_info is None:
        return fallback
    if not mat_info.diffuse_inst and not mat_info.shader_hash:
        return fallback
    du, dv = mat_info.diffuse_uv_scale
    return (
        "s4_roof_mat",
        int(mat_info.diffuse_inst),
        int(mat_info.shader_hash),
        round(float(mat_info.alpha_threshold), 3),
        tuple(mat_info.tint),
        1 if mat_info.double_sided else 0,
        round(float(mat_info.transparency), 3),
        int(mat_info.diffuse_grp),
        int(getattr(mat_info, "ridge_inst", 0)),
        int(getattr(mat_info, "ridge_grp", 0)),
        (round(float(du), 4), round(float(dv), 4)),
    )


def s4_water_mat_key(water_info, fallback: tuple) -> tuple:
    if water_info is None or not water_info.diffuse_inst:
        return fallback
    return (
        "s4_water",
        int(water_info.style_inst),
        int(water_info.diffuse_inst),
        int(water_info.diffuse_grp),
        int(water_info.normal_inst),
        int(water_info.normal_grp),
        int(water_info.overlay_inst),
        int(water_info.overlay_grp),
        tuple(round(c, 4) for c in water_info.diffuse_color[:3]),
        round(float(water_info.window_tint_color[3]), 4),
        (round(float(water_info.diffuse_uv_scale[0]), 4), round(float(water_info.diffuse_uv_scale[1]), 4)),
        (round(float(water_info.normal_uv_scale[0]), 4), round(float(water_info.normal_uv_scale[1]), 4)),
        (round(float(water_info.overlay_uv_scale[0]), 4), round(float(water_info.overlay_uv_scale[1]), 4)),
        round(float(water_info.normal_map_scale), 4),
        round(float(water_info.specular_power), 4),
        round(float(water_info.specular_strength), 4),
    )


def cwal_tag_for_height(h_m: float) -> int:
    if h_m >= 4.5:
        return 5
    if h_m >= 3.5:
        return 4
    return 3


def rotate_cell_uv(
    x: float,
    y: float,
    x0: float,
    y0: float,
    rot_q: int,
    su: float,
    sv: float,
) -> Tuple[float, float]:
    r = int(rot_q) & 3
    if r == 1:
        u_dx, v_dx = x, -1.0 - y
    elif r == 2:
        u_dx, v_dx = -1.0 - y, -1.0 - x
    elif r == 3:
        u_dx, v_dx = -1.0 - x, y
    else:
        u_dx, v_dx = y, x
    return (u_dx * su, 1.0 - v_dx * sv)


def cwal_edge_u_range(
    x0_bl: float,
    y0_bl: float,
    x1_bl: float,
    y1_bl: float,
) -> Tuple[float, float]:
    eps = 1e-5
    if y1_bl > y0_bl + eps:
        u_start = y0_bl
    elif y1_bl < y0_bl - eps:
        u_start = 64.0 - y0_bl
    else:
        u_start = x0_bl if x1_bl > x0_bl + eps else (64.0 - x0_bl)
    length_cells = max(abs(x1_bl - x0_bl), abs(y1_bl - y0_bl))
    return (u_start, u_start + length_cells)


def wall_uv(
    u_local: float,
    z: float,
    base_z: float,
    tag_h: float,
    su: float,
    sv: float = 1.0,
) -> Tuple[float, float]:
    h = tag_h if tag_h > 1e-4 else 3.0
    v_dx = 1.0 - (z - base_z) / h
    return (u_local * su, 1.0 - v_dx * sv)


@dataclass
class MeshData:
    name: str
    level: int
    category: str
    verts: List[Tuple[float, float, float]] = field(default_factory=list)
    faces: List[Tuple[int, ...]] = field(default_factory=list)
    edges: List[Tuple[int, int]] = field(default_factory=list)
    uvs: List[List[Tuple[float, float]]] = field(default_factory=list)   # per-face list of (u, v)
    mat_keys: List[tuple] = field(default_factory=list)                  # per-face material key
    colors: List[List[Tuple[float, float, float, float]]] = field(default_factory=list)  # per-face Color0 (optional)
    cutout_uvs: List[List[Tuple[float, float]]] = field(default_factory=list)            # per-face CutoutUV (optional)
    atlas_uvs: List[List[Tuple[float, float]]] = field(default_factory=list)             # per-face UVAtlas (TEXCOORD0, optional)
    smooth: bool = False
    np_verts: Optional[np.ndarray] = None        # (V, 3) float32
    np_tris: Optional[np.ndarray] = None         # (T, 3) int32
    np_uvs: Optional[np.ndarray] = None          # (T, 3, 2) float32
    np_cutout_uvs: Optional[np.ndarray] = None   # (T, 3, 2) float32
    np_colors: Optional[np.ndarray] = None       # (T, 3, 4) float32
    np_mat_indices: Optional[np.ndarray] = None
    np_palette: List[tuple] = field(default_factory=list)

    def is_empty(self) -> bool:
        return not self.faces and not self.edges and (self.np_tris is None or len(self.np_tris) == 0)

    def add_face(self, pts3d: Sequence[Tuple[float, float, float]], uv_pts: Optional[Sequence[Tuple[float, float]]] = None,
                 mat_key: tuple = ("default",)):
        base = len(self.verts)
        self.verts.extend(pts3d)
        idx = tuple(range(base, base + len(pts3d)))
        self.faces.append(idx)
        if uv_pts is not None:
            self.uvs.append(list(uv_pts))
        else:
            self.uvs.append([(0.0, 0.0)] * len(pts3d))
        self.mat_keys.append(mat_key)
        if self.colors:
            self.colors.append([(1.0, 1.0, 1.0, 1.0)] * len(pts3d))

    def extend(self, other: "MeshData"):
        if not other or not other.faces:
            return
        off = len(self.verts)
        prev_faces = len(self.faces)
        self.verts.extend(other.verts)
        for f in other.faces:
            self.faces.append(tuple(i + off for i in f))
        self.uvs.extend(other.uvs)
        self.mat_keys.extend(other.mat_keys)
        if self.colors or other.colors:
            if len(self.colors) < prev_faces:
                for f in self.faces[:prev_faces]:
                    self.colors.append([(1.0, 1.0, 1.0, 1.0)] * len(f))
            if other.colors and len(other.colors) == len(other.faces):
                self.colors.extend(other.colors)
            else:
                for f in other.faces:
                    self.colors.append([(1.0, 1.0, 1.0, 1.0)] * len(f))
        if self.cutout_uvs or other.cutout_uvs:
            if len(self.cutout_uvs) < prev_faces:
                for f in self.faces[:prev_faces]:
                    self.cutout_uvs.append([(0.0, 0.0)] * len(f))
            if other.cutout_uvs and len(other.cutout_uvs) == len(other.faces):
                self.cutout_uvs.extend(other.cutout_uvs)
            else:
                for f in other.faces:
                    self.cutout_uvs.append([(0.0, 0.0)] * len(f))
        if self.atlas_uvs or other.atlas_uvs:
            if len(self.atlas_uvs) < prev_faces:
                for f in self.faces[:prev_faces]:
                    self.atlas_uvs.append([(0.5, 0.875)] * len(f))
            if other.atlas_uvs and len(other.atlas_uvs) == len(other.faces):
                self.atlas_uvs.extend(other.atlas_uvs)
            else:
                for f in other.faces:
                    self.atlas_uvs.append([(0.5, 0.875)] * len(f))



def poly_signed_area(pts: Sequence[Tuple[float, float]]) -> float:
    n = len(pts)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        s += x0 * y1 - x1 * y0
    return 0.5 * s


def point_in_poly(x: float, y: float, poly: Sequence[Tuple[float, float]]) -> bool:
    n = len(poly)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-18) + xi):
            inside = not inside
        j = i
    return inside


def expand_contour_with_arcs(contour, segs_per_radius: Dict[int, int] = None) -> List[Tuple[float, float]]:
    if segs_per_radius is None:
        from ..config import CURVED_ARC_SEGS_BY_RADIUS
        segs_per_radius = CURVED_ARC_SEGS_BY_RADIUS
    pts = contour.pts
    if not contour.arcs:
        return [(float(x), float(y)) for x, y in pts]

    arc_start = {}
    skip_edges = set()
    n = len(pts)
    for arc in contour.arcs:
        p0, p1, p2, p3 = arc.pts
        for i in range(n):
            if pts[i] == p0 and pts[(i + 1) % n] == p1 and pts[(i + 2) % n] == p2 and pts[(i + 3) % n] == p3:
                arc_start[i] = arc
                skip_edges.add((i + 1) % n)
                skip_edges.add((i + 2) % n)
                break

    out: List[Tuple[float, float]] = []
    for i in range(n):
        if i in skip_edges:
            continue
        if i in arc_start:
            arc = arc_start[i]
            rad_key = int(round(arc.radius))
            if rad_key not in segs_per_radius:
                raise ValueError(f"Unknown curved arc radius: {arc.radius} (allowed {sorted(segs_per_radius)})")
            nseg = segs_per_radius[rad_key]
            cx, cy = arc.center
            r = arc.radius
            for k in range(nseg):
                t = k / float(nseg)
                ang = arc.ang0 + (arc.ang1 - arc.ang0) * t
                out.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
        else:
            out.append((float(pts[i][0]), float(pts[i][1])))
    return out


def clip_poly_by_halfplane(
    poly: List[Tuple[float, float]],
    ax: float, ay: float, bx: float, by: float,
) -> List[Tuple[float, float]]:
    if not poly:
        return []
    dx, dy = bx - ax, by - ay

    def inside(p):
        return dx * (p[1] - ay) - dy * (p[0] - ax) >= -1e-9

    def intersect(p0, p1):
        d0 = dx * (p0[1] - ay) - dy * (p0[0] - ax)
        d1 = dx * (p1[1] - ay) - dy * (p1[0] - ax)
        denom = d0 - d1
        t = 0.0 if abs(denom) < 1e-12 else d0 / denom
        return (p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1]))

    out = []
    prev = poly[-1]
    prev_in = inside(prev)
    for curr in poly:
        curr_in = inside(curr)
        if curr_in:
            if not prev_in:
                out.append(intersect(prev, curr))
            out.append(curr)
        elif prev_in:
            out.append(intersect(prev, curr))
        prev, prev_in = curr, curr_in
    return out


def clip_triangle_by_poly(tri: List[Tuple[float, float]], clip_poly: List[Tuple[float, float]]) -> List[List[Tuple[float, float]]]:
    if len(clip_poly) < 3:
        return []
    cp = list(clip_poly)
    if poly_signed_area(cp) < 0:
        cp.reverse()
    is_convex = True
    nc = len(cp)
    for i in range(nc):
        x0, y0 = cp[i]
        x1, y1 = cp[(i + 1) % nc]
        x2, y2 = cp[(i + 2) % nc]
        if (x1 - x0) * (y2 - y1) - (y1 - y0) * (x2 - x1) < -1e-6:
            is_convex = False
            break
    if is_convex:
        res = list(tri)
        for i in range(nc):
            ax, ay = cp[i]
            bx, by = cp[(i + 1) % nc]
            res = clip_poly_by_halfplane(res, ax, ay, bx, by)
            if len(res) < 3:
                return []
        return [res] if abs(poly_signed_area(res)) > 1e-6 else []
    cx = (tri[0][0] + tri[1][0] + tri[2][0]) / 3.0
    cy = (tri[0][1] + tri[1][1] + tri[2][1]) / 3.0
    ins = [point_in_poly(p[0], p[1], cp) for p in tri]
    if all(ins):
        return [tri]
    if not any(ins) and not point_in_poly(cx, cy, cp):
        return []
    m01 = ((tri[0][0] + tri[1][0]) * 0.5, (tri[0][1] + tri[1][1]) * 0.5)
    m12 = ((tri[1][0] + tri[2][0]) * 0.5, (tri[1][1] + tri[2][1]) * 0.5)
    m20 = ((tri[2][0] + tri[0][0]) * 0.5, (tri[2][1] + tri[0][1]) * 0.5)
    subs = [[tri[0], m01, m20], [m01, tri[1], m12], [m20, m12, tri[2]], [m01, m12, m20]]
    out = []
    for st in subs:
        scx = (st[0][0] + st[1][0] + st[2][0]) / 3.0
        scy = (st[0][1] + st[1][1] + st[2][1]) / 3.0
        if point_in_poly(scx, scy, cp):
            out.append(st)
    return out



def _pt_in_tri(px, py, ax, ay, bx, by, cx, cy) -> bool:
    d1 = (px - bx) * (ay - by) - (ax - bx) * (py - by)
    d2 = (px - cx) * (by - cy) - (bx - cx) * (py - cy)
    d3 = (px - ax) * (cy - ay) - (cx - ax) * (py - ay)
    has_neg = (d1 < -1e-9) or (d2 < -1e-9) or (d3 < -1e-9)
    has_pos = (d1 > 1e-9) or (d2 > 1e-9) or (d3 > 1e-9)
    return not (has_neg and has_pos)


def _merge_hole_into_outer(outer: List[Tuple[float, float]], hole: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    hm_idx = max(range(len(hole)), key=lambda i: (hole[i][0], hole[i][1]))
    mx, my = hole[hm_idx]
    n = len(outer)

    best_x = 1e30
    best_edge = -1
    hit_vert = -1
    for i in range(n):
        ax, ay = outer[i]
        bx, by = outer[(i + 1) % n]
        if (ay > my + 1e-9 and by > my + 1e-9) or (ay < my - 1e-9 and by < my - 1e-9):
            continue
        if abs(by - ay) < 1e-9:
            if max(ax, bx) >= mx - 1e-7:
                vx, vi = (ax, i) if ax <= bx else (bx, (i + 1) % n)
                if vx >= mx - 1e-7 and vx < best_x:
                    best_x = vx
                    hit_vert = vi
                    best_edge = i
            continue
        if by < ay:
            continue
        t = (my - ay) / (by - ay)
        if t < -1e-9 or t > 1.0 + 1e-9:
            continue
        ix = ax + t * (bx - ax)
        if ix >= mx - 1e-7 and ix < best_x:
            best_x = ix
            best_edge = i
            if abs(t) < 1e-7:
                hit_vert = i
            elif abs(t - 1.0) < 1e-7:
                hit_vert = (i + 1) % n
            else:
                hit_vert = -1

    if hit_vert >= 0:
        best_oi = hit_vert
    elif best_edge >= 0:
        i0 = best_edge
        i1 = (best_edge + 1) % n
        p_idx = i0 if outer[i0][0] >= outer[i1][0] else i1
        px, py = outer[p_idx]
        ix, iy = best_x, my
        cand_idx = p_idx
        best_ang = math.atan2(abs(py - my), max(1e-9, px - mx))
        best_d2 = (px - mx) ** 2 + (py - my) ** 2
        for k in range(n):
            if k == p_idx:
                continue
            kx, ky = outer[k]
            if kx < mx - 1e-7:
                continue
            prev_x, prev_y = outer[(k - 1) % n]
            next_x, next_y = outer[(k + 1) % n]
            if (kx - prev_x) * (next_y - ky) - (ky - prev_y) * (next_x - kx) >= -1e-9:
                continue
            if _pt_in_tri(kx, ky, mx, my, ix, iy, px, py):
                ang = math.atan2(abs(ky - my), max(1e-9, kx - mx))
                d2 = (kx - mx) ** 2 + (ky - my) ** 2
                if ang < best_ang - 1e-7 or (abs(ang - best_ang) <= 1e-7 and d2 < best_d2):
                    best_ang = ang
                    best_d2 = d2
                    cand_idx = k
        best_oi = cand_idx
    else:
        best_oi = min(range(n), key=lambda i: (outer[i][0] - mx) ** 2 + (outer[i][1] - my) ** 2)

    hole_rot = hole[hm_idx:] + hole[:hm_idx]
    return outer[:best_oi + 1] + hole_rot + [hole_rot[0], outer[best_oi]] + outer[best_oi + 1:]


def _segs_strict_intersect(ax, ay, bx, by, cx, cy, dx, dy) -> bool:
    def ccw(p1x, p1y, p2x, p2y, p3x, p3y):
        return (p2x - p1x) * (p3y - p1y) - (p2y - p1y) * (p3x - p1x)
    d1 = ccw(ax, ay, bx, by, cx, cy)
    d2 = ccw(ax, ay, bx, by, dx, dy)
    d3 = ccw(cx, cy, dx, dy, ax, ay)
    d4 = ccw(cx, cy, dx, dy, bx, by)
    return ((d1 > 1e-9 and d2 < -1e-9) or (d1 < -1e-9 and d2 > 1e-9)) and\
           ((d3 > 1e-9 and d4 < -1e-9) or (d3 < -1e-9 and d4 > 1e-9))


def triangulate_2d_with_holes(
    outer: List[Tuple[float, float]],
    holes: List[List[Tuple[float, float]]],
) -> Tuple[List[Tuple[float, float]], List[Tuple[int, int, int]]]:
    poly = list(outer)
    if poly_signed_area(poly) < 0:
        poly.reverse()

    clean_holes = []
    for h in holes:
        if len(h) < 3 or abs(poly_signed_area(h)) < 1e-5:
            continue
        hh = list(h)
        if poly_signed_area(hh) > 0:
            hh.reverse()
        clean_holes.append(hh)
    clean_holes.sort(key=lambda h: max(p[0] for p in h), reverse=True)

    for h in clean_holes:
        poly = _merge_hole_into_outer(poly, h)

    # Ear-clipping
    verts = list(poly)
    idx = list(range(len(verts)))
    tris: List[Tuple[int, int, int]] = []
    guard = len(idx) * len(idx) + 50
    while len(idx) > 3 and guard > 0:
        guard -= 1
        ear_found = False
        m = len(idx)
        for i in range(m):
            ia, ib, ic = idx[(i - 1) % m], idx[i], idx[(i + 1) % m]
            ax, ay = verts[ia]
            bx, by = verts[ib]
            cx, cy = verts[ic]
            cross = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
            if cross <= 1e-9:
                continue
            blocked = False
            for j in idx:
                if j == ia or j == ib or j == ic:
                    continue
                px, py = verts[j]
                if (abs(px - ax) < 1e-8 and abs(py - ay) < 1e-8) or\
                   (abs(px - bx) < 1e-8 and abs(py - by) < 1e-8) or\
                   (abs(px - cx) < 1e-8 and abs(py - cy) < 1e-8):
                    continue
                if _pt_in_tri(px, py, ax, ay, bx, by, cx, cy):
                    blocked = True
                    break
            if not blocked:
                tris.append((ia, ib, ic))
                idx.pop(i)
                ear_found = True
                break
        if not ear_found:
            for i in range(len(idx)):
                ia, ib, ic = idx[(i - 1) % len(idx)], idx[i], idx[(i + 1) % len(idx)]
                ax, ay = verts[ia]; bx, by = verts[ib]; cx, cy = verts[ic]
                if (bx - ax) * (cy - ay) - (by - ay) * (cx - ax) >= -1e-7:
                    tris.append((ia, ib, ic))
                    idx.pop(i)
                    ear_found = True
                    break
            if not ear_found:
                break
    if len(idx) == 3:
        tris.append((idx[0], idx[1], idx[2]))
    return verts, tris
