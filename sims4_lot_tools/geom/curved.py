# -*- coding: utf-8 -*-

import math
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from ..config import CURVED_ARC_SEGS_BY_RADIUS
from .mesh_data import clip_poly_by_halfplane, point_in_poly, poly_signed_area


def curved_arc_n_segs(radius: float) -> int:
    key = int(round(radius))
    if key not in CURVED_ARC_SEGS_BY_RADIUS:
        raise ValueError(f"Unknown curved arc radius: {radius} (allowed {sorted(CURVED_ARC_SEGS_BY_RADIUS)})")
    return CURVED_ARC_SEGS_BY_RADIUS[key]


def arc_sample_points(arc) -> List[Tuple[float, float]]:
    nseg = curved_arc_n_segs(arc.radius)
    cx, cy = float(arc.center[0]), float(arc.center[1])
    r = float(arc.radius)
    a0, a1 = float(arc.ang0), float(arc.ang1)
    p0 = (float(arc.pts[0][0]), float(arc.pts[0][1]))
    p3 = (float(arc.pts[3][0]), float(arc.pts[3][1]))
    pts: List[Tuple[float, float]] = [p0]
    for k in range(1, nseg):
        t = k / float(nseg)
        ang = a0 + (a1 - a0) * t
        pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    pts.append(p3)
    return pts


def arc_mid_key(arc) -> Tuple[int, int, int]:
    p1 = arc.pts[1]
    p2 = arc.pts[2]
    mx = (p1[0] + p2[0]) * 0.5
    my = (p1[1] + p2[1]) * 0.5
    return (int(round(mx * 2.0)), int(round(my * 2.0)), int(arc.level))


def arc_unique_key(arc) -> Tuple[int, Tuple[int, int], Tuple[int, int], int, int]:
    p0 = (int(arc.pts[0][0]), int(arc.pts[0][1]))
    p3 = (int(arc.pts[3][0]), int(arc.pts[3][1]))
    end_a, end_b = (p0, p3) if p0 <= p3 else (p3, p0)
    cx = int(round(arc.center[0] * 2.0))
    cy = int(round(arc.center[1] * 2.0))
    return (int(arc.level), end_a, end_b, cx, cy)


def arc_chord_unit_edges(arc) -> List[Tuple[Tuple[int, int], Tuple[int, int]]]:
    out: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
    for a, b in arc.chord_edges:
        dx = b[0] - a[0]
        dy = b[1] - a[1]
        steps = max(abs(dx), abs(dy))
        if steps < 1:
            continue
        sx = dx // steps
        sy = dy // steps
        for k in range(steps):
            u = (a[0] + sx * k, a[1] + sy * k)
            v = (a[0] + sx * (k + 1), a[1] + sy * (k + 1))
            out.append((u, v) if u < v else (v, u))
    return out


def build_arc_chord_edge_set(
    lot,
    level: int,
    tags: Sequence[int] = (3,),
) -> Set[Tuple[Tuple[int, int], Tuple[int, int]]]:
    tag_set = set(tags)
    edges: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()
    for arc in getattr(lot, "arcs", ()):
        if arc.level == level and arc.edge_tag in tag_set:
            edges.update(arc_chord_unit_edges(arc))
    return edges


def is_segment_in_edge_set(
    a: Tuple[int, int],
    b: Tuple[int, int],
    edge_set: Set[Tuple[Tuple[int, int], Tuple[int, int]]],
) -> bool:
    if not edge_set:
        return False
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    steps = max(abs(dx), abs(dy))
    if steps < 1 or not (dx == 0 or dy == 0 or abs(dx) == abs(dy)):
        return False
    sx = dx // steps
    sy = dy // steps
    for k in range(steps):
        u = (a[0] + sx * k, a[1] + sy * k)
        v = (a[0] + sx * (k + 1), a[1] + sy * (k + 1))
        ek = (u, v) if u < v else (v, u)
        if ek not in edge_set:
            return False
    return True


def arc_tangent_dirs(arc) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    p0, p1, p2, p3 = arc.pts
    d0x, d0y = float(p1[0] - p0[0]), float(p1[1] - p0[1])
    l0 = math.hypot(d0x, d0y)
    u0 = (d0x / l0, d0y / l0) if l0 > 1e-6 else (1.0, 0.0)
    d3x, d3y = float(p2[0] - p3[0]), float(p2[1] - p3[1])
    l3 = math.hypot(d3x, d3y)
    u3 = (d3x / l3, d3y / l3) if l3 > 1e-6 else (0.0, 1.0)
    return u0, u3


def arc_sector_poly_ccw(arc) -> Tuple[List[Tuple[float, float]], Tuple[float, float, float, float]]:
    cx, cy = float(arc.center[0]), float(arc.center[1])
    pts = [(cx, cy)] + arc_sample_points(arc)
    if poly_signed_area(pts) < 0.0:
        pts.reverse()
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    for px, py in arc.pts:
        xs.append(float(px))
        ys.append(float(py))
    return pts, (min(xs), min(ys), max(xs), max(ys))


def split_poly_by_convex(
    poly: List[Tuple[float, float]],
    convex_ccw: Sequence[Tuple[float, float]],
) -> Tuple[Optional[List[Tuple[float, float]]], List[List[Tuple[float, float]]]]:
    rem = list(poly)
    outside: List[List[Tuple[float, float]]] = []
    nc = len(convex_ccw)
    for i in range(nc):
        ax, ay = convex_ccw[i]
        bx, by = convex_ccw[(i + 1) % nc]
        out_part = clip_poly_by_halfplane(rem, bx, by, ax, ay)
        if len(out_part) >= 3 and abs(poly_signed_area(out_part)) > 1e-7:
            outside.append(out_part)
        rem = clip_poly_by_halfplane(rem, ax, ay, bx, by)
        if len(rem) < 3 or abs(poly_signed_area(rem)) <= 1e-7:
            rem = []
            break
    inside = rem if (len(rem) >= 3 and abs(poly_signed_area(rem)) > 1e-7) else None
    return inside, outside


def poly_centroid(poly: Sequence[Tuple[float, float]]) -> Tuple[float, float]:
    n = len(poly)
    sx = sum(p[0] for p in poly)
    sy = sum(p[1] for p in poly)
    return (sx / n, sy / n)


def collect_arc_sectors_for_level(
    lot,
    levels: Iterable[int],
    kinds: Optional[Sequence[int]] = None,
) -> List[Tuple[List[Tuple[float, float]], Tuple[float, float, float, float]]]:
    lvl_set = set(levels)
    kind_set = set(kinds) if kinds is not None else None
    seen = set()
    sectors: List[Tuple[List[Tuple[float, float]], Tuple[float, float, float, float]]] = []
    for arc in getattr(lot, "arcs", ()):
        if arc.level not in lvl_set:
            continue
        if kind_set is not None and arc.kind not in kind_set:
            continue
        uk = arc_unique_key(arc)
        if uk in seen:
            continue
        seen.add(uk)
        sectors.append(arc_sector_poly_ccw(arc))
    return sectors


def split_triangle_by_arc_sectors(
    tri: Sequence[Tuple[float, float]],
    arc_sectors: Sequence[Tuple[List[Tuple[float, float]], Tuple[float, float, float, float]]],
) -> List[List[Tuple[float, float]]]:
    if not arc_sectors:
        return [list(tri)]
    tx0 = min(p[0] for p in tri)
    tx1 = max(p[0] for p in tri)
    ty0 = min(p[1] for p in tri)
    ty1 = max(p[1] for p in tri)

    active = [
        sec for sec, (bx0, by0, bx1, by1) in arc_sectors
        if tx1 > bx0 + 1e-6 and tx0 < bx1 - 1e-6 and ty1 > by0 + 1e-6 and ty0 < by1 - 1e-6
    ]
    if not active:
        return [list(tri)]

    pieces: List[List[Tuple[float, float]]] = [list(tri)]
    for sec in active:
        next_pieces: List[List[Tuple[float, float]]] = []
        for poly in pieces:
            inside, outside = split_poly_by_convex(poly, sec)
            if inside is not None:
                next_pieces.append(inside)
            next_pieces.extend(outside)
        pieces = next_pieces
        if not pieces:
            break
    return pieces


def collect_arc_lunes_for_level(
    lot,
    levels: Iterable[int],
) -> List[Tuple[List[Tuple[float, float]], List[Tuple[float, float]], Tuple[float, float, float, float]]]:
    lvl_set = set(levels)
    seen = set()
    lunes: List[Tuple[List[Tuple[float, float]], List[Tuple[float, float]], Tuple[float, float, float, float]]] = []
    for arc in getattr(lot, "arcs", ()):
        if arc.level not in lvl_set:
            continue
        uk = arc_unique_key(arc)
        if uk in seen:
            continue
        seen.add(uk)
        chord_poly = [(float(p[0]), float(p[1])) for p in arc.pts]
        sec, bb = arc_sector_poly_ccw(arc)
        lunes.append((chord_poly, sec, bb))
    return lunes


def point_in_arc_lunes(
    px: float,
    py: float,
    lunes: Sequence[Tuple[List[Tuple[float, float]], List[Tuple[float, float]], Tuple[float, float, float, float]]],
) -> bool:
    for chord_poly, sec, (bx0, by0, bx1, by1) in lunes:
        if bx0 - 1e-6 <= px <= bx1 + 1e-6 and by0 - 1e-6 <= py <= by1 + 1e-6:
            if point_in_poly(px, py, chord_poly) and not point_in_poly(px, py, sec):
                return True
    return False


def fan_triangulate_convex(
    poly: Sequence[Tuple[float, float]],
    ccw: bool = True,
) -> List[Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]]:
    pts: List[Tuple[float, float]] = []
    for p in poly:
        if not pts or math.hypot(p[0] - pts[-1][0], p[1] - pts[-1][1]) > 1e-6:
            pts.append(p)
    if len(pts) >= 2 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) <= 1e-6:
        pts.pop()
    if len(pts) < 3:
        return []
    area = poly_signed_area(pts)
    if abs(area) <= 1e-9:
        return []
    if (ccw and area < 0.0) or ((not ccw) and area > 0.0):
        pts.reverse()
    p0 = pts[0]
    tris: List[Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]] = []
    for k in range(1, len(pts) - 1):
        p1, p2 = pts[k], pts[k + 1]
        cross = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])
        if abs(cross) > 1e-9:
            tris.append((p0, p1, p2))
    return tris
