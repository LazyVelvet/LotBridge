# -*- coding: utf-8 -*-

import math
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

from ..config import (
    CEIL_DROP,
    SKIRT_INSET,
    FOUNTAIN_BODY_H,
    FOUNTAIN_KIND,
    POOL_KIND,
    SLAB_THICK,
    STILT_FOUNDATION_STUB,
    WALL_HALF_THICK,
    WALL_TOP_DROP,
)
from .curved import (
    arc_sample_points,
    arc_tangent_dirs,
    arc_unique_key,
    build_arc_chord_edge_set,
    collect_arc_lunes_for_level,
    collect_arc_sectors_for_level,
    fan_triangulate_convex,
    is_segment_in_edge_set,
    poly_centroid,
    point_in_arc_lunes,
    split_triangle_by_arc_sectors,
)
from .mesh_data import (
    MeshData,
    clip_poly_by_halfplane,
    cwal_edge_u_range,
    cwal_tag_for_height,
    expand_contour_with_arcs,
    point_in_poly,
    poly_signed_area,
    rotate_cell_uv,
    s4_mat_key,
    triangulate_2d_with_holes,
    wall_uv,
)



def is_stilt_foundation(block, catalogs=None) -> bool:
    if block.level != 0 or block.kind != 0 or not block.contours:
        return False
    c0 = block.contours[0]
    if not c0.styles:
        return False
    found_inst = c0.styles[0].get("found", 0)
    if not found_inst:
        return False
    if catalogs is not None:
        res = catalogs.is_stilt_foundation(found_inst)
        if res is not None:
            return bool(res)
    return found_inst in STILT_FOUNDATION_STUB


def _contour_unit_ring(contour) -> List[Tuple[int, int]]:
    pts = contour.pts
    n = len(pts)
    if n < 3:
        return []
    out: List[Tuple[int, int]] = []
    for i in range(n):
        a = pts[i]
        b = pts[(i + 1) % n]
        dx, dy = int(b[0] - a[0]), int(b[1] - a[1])
        steps = max(abs(dx), abs(dy))
        if steps < 1 or not (dx == 0 or dy == 0 or abs(dx) == abs(dy)):
            out.append((int(a[0]), int(a[1])))
            continue
        sx, sy = dx // steps, dy // steps
        for k in range(steps):
            out.append((int(a[0] + sx * k), int(a[1] + sy * k)))
    return out


def _arc_chord_unit_pts(arc) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    for ci, (a, b) in enumerate(arc.chord_edges):
        dx, dy = int(b[0] - a[0]), int(b[1] - a[1])
        steps = max(abs(dx), abs(dy))
        if steps < 1:
            continue
        sx, sy = dx // steps, dy // steps
        start_k = 0 if ci == 0 else 1
        for k in range(start_k, steps + 1):
            out.append((int(a[0] + sx * k), int(a[1] + sy * k)))
    return out


def _expand_contour_with_footprint_arcs(contour, block_id: int, level_arcs: Sequence[object]) -> List[Tuple[float, float]]:
    pts = contour.pts
    if len(pts) < 3:
        return [(float(p[0]), float(p[1])) for p in pts]
    if not level_arcs:
        return expand_contour_with_arcs(contour)

    cx0 = min(p[0] for p in pts)
    cx1 = max(p[0] for p in pts)
    cy0 = min(p[1] for p in pts)
    cy1 = max(p[1] for p in pts)
    cands = [
        a for a in level_arcs
        if a.block_id != block_id and a.edge_tag in (2, 3)
        and all(cx0 <= p[0] <= cx1 and cy0 <= p[1] <= cy1 for p in a.pts)
    ]
    if not cands:
        return expand_contour_with_arcs(contour)

    ring = _contour_unit_ring(contour)
    m = len(ring)
    if m < 3:
        return expand_contour_with_arcs(contour)

    replacements: Dict[int, List[Tuple[float, float]]] = {}
    used_idx = set()

    def _match_and_replace(arc) -> None:
        fwd = _arc_chord_unit_pts(arc)
        L = len(fwd) - 1
        if L < 3 or L > m:
            return
        rev = list(reversed(fwd))
        for seq, is_rev in ((fwd, False), (rev, True)):
            p_start = seq[0]
            for s in range(m):
                if ring[s] != p_start:
                    continue
                if all(ring[(s + k) % m] == seq[k] for k in range(1, L + 1)):
                    span = [(s + k) % m for k in range(L)]
                    if any(u in used_idx for u in span):
                        continue
                    spts = arc_sample_points(arc)
                    if is_rev:
                        spts = list(reversed(spts))
                    replacements[s] = spts[:-1]
                    used_idx.update(span)
                    return

    for own_arc in contour.arcs:
        _match_and_replace(own_arc)
    for ext_arc in cands:
        _match_and_replace(ext_arc)

    if not replacements:
        return expand_contour_with_arcs(contour)

    out: List[Tuple[float, float]] = []
    for s in range(m):
        if s in replacements:
            out.extend(replacements[s])
        elif s not in used_idx:
            out.append((float(ring[s][0]), float(ring[s][1])))
    return out


def _block_polys_2d(block, level_arcs: Optional[Sequence[object]] = None) -> List[List[Tuple[float, float]]]:
    polys = []
    for c in block.contours:
        if len(c.pts) >= 3:
            if level_arcs:
                polys.append(_expand_contour_with_footprint_arcs(c, block.id, level_arcs))
            else:
                polys.append(expand_contour_with_arcs(c))
    return polys


def _point_in_block(x: float, y: float, polys: List[List[Tuple[float, float]]]) -> bool:
    if not polys or not point_in_poly(x, y, polys[0]):
        return False
    for hole in polys[1:]:
        if point_in_poly(x, y, hole):
            return False
    return True


def _build_level_block_cache(lot, level: int, kinds=(0,)):
    level_arcs = [a for a in getattr(lot, "arcs", ()) if a.level == level and a.edge_tag in (2, 3)] if 0 in kinds else ()
    cache = []
    for b in lot.blocks:
        if b.kind not in kinds or b.level != level or not b.contours or len(b.contours[0].pts) < 3:
            continue
        polys = _block_polys_2d(b, level_arcs if b.kind == 0 else None)
        if not polys:
            continue
        xs = [p[0] for p in polys[0]]
        ys = [p[1] for p in polys[0]]
        cache.append((b, polys, (min(xs), min(ys), max(xs), max(ys))))
    return cache


def _find_block_at(x: float, y: float, cache) -> Optional[object]:
    hits = []
    for b, polys, (x0, y0, x1, y1) in cache:
        if x0 - 1e-6 <= x <= x1 + 1e-6 and y0 - 1e-6 <= y <= y1 + 1e-6:
            if _point_in_block(x, y, polys):
                area = abs(poly_signed_area(polys[0]))
                hits.append((area, b))
    if not hits:
        return None
    hits.sort(key=lambda t: t[0])
    return hits[0][1]


def _quarter_tri(x0: float, y0: float, q: int) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]:
    x1 = x0 + 1.0
    y1 = y0 + 1.0
    cx = x0 + 0.5
    cy = y0 + 0.5
    if q == 0:
        return ((x0, y1), (x0, y0), (cx, cy))
    if q == 1:
        return ((x1, y1), (x0, y1), (cx, cy))
    if q == 2:
        return ((x1, y0), (x1, y1), (cx, cy))
    return ((x0, y0), (x1, y0), (cx, cy))


def _quarter_centroid(x0: float, y0: float, q: int) -> Tuple[float, float]:
    p0, p1, p2 = _quarter_tri(x0, y0, q)
    return ((p0[0] + p1[0] + p2[0]) / 3.0, (p0[1] + p1[1] + p2[1]) / 3.0)


def _subdivide_edge_2d(p0: Tuple[float, float], p1: Tuple[float, float], step: float = 1.0) -> List[Tuple[float, float]]:
    dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    n = max(1, int(math.ceil(dist / step - 1e-6)))
    return [
        (p0[0] + (p1[0] - p0[0]) * (k / n), p0[1] + (p1[1] - p0[1]) * (k / n))
        for k in range(n + 1)
    ]


def _add_vertical_strip(
    md: MeshData,
    poly: Sequence[Tuple[float, float]],
    z_top_fn,
    z_bot_fn,
    mat_key: tuple,
    inward: bool = False,
    subdivide: bool = False,
):
    pts = list(poly)
    if len(pts) < 3:
        return
    if poly_signed_area(pts) < 0:
        pts.reverse()
    n = len(pts)
    for i in range(n):
        a = pts[i]
        b = pts[(i + 1) % n]
        seg_pts = _subdivide_edge_2d(a, b, 1.0) if subdivide else [a, b]
        for k in range(len(seg_pts) - 1):
            p0 = seg_pts[k]
            p1 = seg_pts[k + 1]
            zt0 = float(z_top_fn(p0[0], p0[1]))
            zt1 = float(z_top_fn(p1[0], p1[1]))
            zb0 = float(z_bot_fn(p0[0], p0[1]))
            zb1 = float(z_bot_fn(p1[0], p1[1]))
            if max(zt0 - zb0, zt1 - zb1) <= 1e-4:
                continue
            zb0 = min(zb0, zt0)
            zb1 = min(zb1, zt1)
            v0b = (p0[0], p0[1], zb0)
            v1b = (p1[0], p1[1], zb1)
            v1t = (p1[0], p1[1], zt1)
            v0t = (p0[0], p0[1], zt0)
            if inward:
                md.add_face((v1b, v0b, v0t, v1t), mat_key=mat_key)
            else:
                md.add_face((v0b, v1b, v1t, v0t), mat_key=mat_key)



def _block_has_trim_style(block, style_key: str, catalogs, getter_name: str) -> bool:
    if catalogs is None:
        return False
    getter = getattr(catalogs, getter_name, None)
    if getter is None:
        return False
    for c in block.contours:
        for st in getattr(c, "styles", ()):
            inst = st.get(style_key, 0)
            if inst:
                cat = getter(inst)
                if cat is not None and len(cat.pts) >= 2:
                    return True
    return False


def build_foundations_and_platforms(lot, level: int, use_trims: bool = False) -> Tuple[MeshData, MeshData]:
    found_md = MeshData(name=f"Sims4_Foundation_L{level}", level=level, category="foundation")
    plat_md = MeshData(name=f"Sims4_Platforms_L{level}", level=level, category="platforms")

    catalogs = getattr(lot, "catalogs", None)
    trims_active = bool(use_trims and catalogs is not None)
    cache = _build_level_block_cache(lot, level)
    for b, polys, _bbox in cache:
        if b.has_floor == 0:
            continue
        outer = polys[0]
        holes = polys[1:]
        base_z = float(b.base_z)
        plat_z = float(b.floor_offset)
        floor_z = base_z + plat_z

        if level == 0:
            has_fnd_trim = trims_active and _block_has_trim_style(b, "found", catalogs, "get_foundation")
            if is_stilt_foundation(b, catalogs):
                z_bot = floor_z - SLAB_THICK
                verts2d, tris = triangulate_2d_with_holes(outer, holes)
                for i0, i1, i2 in tris:
                    p0, p1, p2 = verts2d[i0], verts2d[i1], verts2d[i2]
                    found_md.add_face(
                        ((p0[0], p0[1], z_bot), (p2[0], p2[1], z_bot), (p1[0], p1[1], z_bot)),
                        mat_key=("foundation",),
                    )
                if not has_fnd_trim:
                    _add_vertical_strip(
                        found_md, outer,
                        z_top_fn=lambda x, y, zt=floor_z: zt,
                        z_bot_fn=lambda x, y, zb=z_bot: zb,
                        mat_key=("foundation",), inward=False, subdivide=False,
                    )
                    for h in holes:
                        _add_vertical_strip(
                            found_md, h,
                            z_top_fn=lambda x, y, zt=floor_z: zt,
                            z_bot_fn=lambda x, y, zb=z_bot: zb,
                            mat_key=("foundation",), inward=True, subdivide=False,
                        )
            elif not has_fnd_trim:
                min_tz = min(lot.terrain_z_at_bl(x, y) for x, y in outer)
                if base_z > 1e-4 or (plat_z <= 1e-4 and floor_z > min_tz + 0.02):
                    _add_vertical_strip(
                        found_md, outer,
                        z_top_fn=lambda x, y, zt=base_z: zt,
                        z_bot_fn=lambda x, y, zb=base_z: min(lot.terrain_z_at_bl(x, y) - 0.02, zb),
                        mat_key=("foundation",), inward=False, subdivide=True,
                    )
                    for h in holes:
                        _add_vertical_strip(
                            found_md, h,
                            z_top_fn=lambda x, y, zt=base_z: zt,
                            z_bot_fn=lambda x, y, zb=base_z: min(lot.terrain_z_at_bl(x, y) - 0.02, zb),
                            mat_key=("foundation",), inward=True, subdivide=True,
                        )

        if plat_z > 1e-4:
            has_plat_trim = trims_active and _block_has_trim_style(b, "plat", catalogs, "get_platform_trim")
            if not has_plat_trim:
                def _plat_bot(x, y, bz=base_z):
                    if level == 0 and abs(bz) < 1e-4:
                        return min(bz, lot.terrain_z_at_bl(x, y))
                    return bz

                _add_vertical_strip(
                    plat_md, outer,
                    z_top_fn=lambda x, y, zt=floor_z: zt,
                    z_bot_fn=_plat_bot,
                    mat_key=("platforms",), inward=False, subdivide=(level == 0),
                )
                for h in holes:
                    _add_vertical_strip(
                        plat_md, h,
                        z_top_fn=lambda x, y, zt=floor_z: zt,
                        z_bot_fn=_plat_bot,
                        mat_key=("platforms",), inward=True, subdivide=(level == 0),
                    )
        elif plat_z < -1e-4:
            _add_vertical_strip(
                plat_md, outer,
                z_top_fn=lambda x, y, zt=base_z: zt,
                z_bot_fn=lambda x, y, zb=floor_z: zb,
                mat_key=("platforms",), inward=True, subdivide=False,
            )

    return found_md, plat_md



def _rot_q(r_arr, gx: int, gz: int, q: int) -> int:
    if r_arr is None:
        return 0
    return (int(r_arr[gx, gz]) >> (q * 2)) & 3


def _transparent_roof_polys_for_level(lot, target_lvl: int) -> List[List[Tuple[float, float]]]:
    catalogs = getattr(lot, "catalogs", None)
    roofs = getattr(lot, "roofs", None)
    if catalogs is None or not roofs:
        return []
    polys: List[List[Tuple[float, float]]] = []
    for r in roofs:
        g = r.get("geom")
        if not g:
            continue
        p0 = g["pt_min"]
        if int(p0[2]) != target_lvl:
            continue
        pat_inst = r.get("pattern_key", (0, 0, 0))[2]
        if not pat_inst or not catalogs.is_roof_transparent(pat_inst):
            continue
        if g.get("extra_u32", 0) & 1:
            dpts = g.get("diag_pts") or []
            if len(dpts) >= 6:
                polys.append([(float(p[1]), float(p[0])) for p in dpts[2:6]])
                continue
        p1 = g["pt_max"]
        x0, x1 = float(min(p0[1], p1[1])), float(max(p0[1], p1[1]))
        y0, y1 = float(min(p0[0], p1[0])), float(max(p0[0], p1[0]))
        if x1 > x0 and y1 > y0:
            polys.append([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
    return polys


def _in_any_poly(cx: float, cy: float, polys: Sequence[List[Tuple[float, float]]]) -> bool:
    return any(point_in_poly(cx, cy, poly) for poly in polys)


def _resolve_floor_point(
    lot, level: int, gx: int, gz: int, q: int,
    cx: float, cy: float,
    l0_arr, l1_arr, l2_arr,
    r0_arr, r1_arr, r2_arr,
    cache_cur, cache_below,
    pool_cur=None, pool_below=None,
    clipped_by_arc: bool = False,
    in_arc_lune: bool = False,
    trans_roof_polys: Sequence[List[Tuple[float, float]]] = (),
) -> Optional[Tuple[str, float, int, int]]:
    if pool_below and _find_block_at(cx, cy, pool_below) is not None:
        return None
    if pool_cur and _find_block_at(cx, cy, pool_cur) is not None:
        return None

    if l0_arr is not None and l0_arr[gx, gz, q] != 0:
        pal0 = int(l0_arr[gx, gz, q])
        rot0 = _rot_q(r0_arr, gx, gz, q)
        b = _find_block_at(cx, cy, cache_cur)
        if b is not None:
            return ("block", float(b.floor_z), pal0, rot0)
        if clipped_by_arc:
            if level > 0:
                bb = _find_block_at(cx, cy, cache_below)
                if bb is not None and bb.has_ceiling != 0:
                    return ("slab", float(bb.base_z) + lot.wall_height(level - 1), pal0, rot0)
                if in_arc_lune:
                    return None
            elif in_arc_lune:
                if l1_arr is not None and l1_arr[gx, gz, q] != 0:
                    return ("ground_tile", 0.0, int(l1_arr[gx, gz, q]), _rot_q(r1_arr, gx, gz, q))
                return None
        if level > 0:
            bb = _find_block_at(cx, cy, cache_below)
            if bb is not None:
                return ("slab", float(bb.base_z) + lot.wall_height(level - 1), pal0, rot0)
        return ("slab", lot.level_z(level) + (lot.below_z_offset if level < 0 else lot.above_z_offset), pal0, rot0)

    if level != 0 and l2_arr is not None and l2_arr[gx, gz, q] != 0:
        if trans_roof_polys and _in_any_poly(cx, cy, trans_roof_polys):
            return None
        pal2 = int(l2_arr[gx, gz, q])
        rot2 = _rot_q(r2_arr, gx, gz, q)
        bb = _find_block_at(cx, cy, cache_below)
        if bb is not None:
            if bb.has_ceiling == 0:
                return None
            return ("slab", float(bb.base_z) + lot.wall_height(level - 1), pal2, rot2)
        if clipped_by_arc and in_arc_lune:
            return None
        return ("slab", lot.level_z(level) + (lot.below_z_offset if level < 0 else lot.above_z_offset), pal2, rot2)

    if level == 0 and l1_arr is not None and l1_arr[gx, gz, q] != 0:
        return ("ground_tile", 0.0, int(l1_arr[gx, gz, q]), _rot_q(r1_arr, gx, gz, q))

    return None


def _resolve_floor_quarter(
    lot, level: int, gx: int, gz: int, q: int,
    l0_arr, l1_arr, l2_arr,
    r0_arr, r1_arr, r2_arr,
    cache_cur, cache_below,
    pool_cur=None, pool_below=None,
    trans_roof_polys: Sequence[List[Tuple[float, float]]] = (),
) -> Optional[Tuple[str, float, int, int]]:
    cx, cy = _quarter_centroid(float(gz), float(gx), q)
    return _resolve_floor_point(
        lot, level, gx, gz, q, cx, cy,
        l0_arr, l1_arr, l2_arr, r0_arr, r1_arr, r2_arr, cache_cur, cache_below, pool_cur, pool_below,
        clipped_by_arc=False,
        trans_roof_polys=trans_roof_polys,
    )


def _add_floor_slab_skirts(floors_md: MeshData) -> int:
    edge_counts: Dict[Tuple[tuple, tuple], int] = {}
    edge_info: Dict[Tuple[tuple, tuple], Tuple[tuple, tuple]] = {}
    verts = floors_md.verts
    faces = floors_md.faces
    for f in faces:
        n = len(f)
        if n < 3:
            continue
        for i in range(n):
            p0 = verts[f[i]]
            p1 = verts[f[(i + 1) % n]]
            if abs(p0[2] - p1[2]) > 1e-4:
                continue
            k0 = (round(p0[0], 4), round(p0[1], 4), round(p0[2], 4))
            k1 = (round(p1[0], 4), round(p1[1], 4), round(p1[2], 4))
            if k0 == k1:
                continue
            rev = (k1, k0)
            if edge_counts.get(rev, 0) > 0:
                edge_counts[rev] -= 1
                if edge_counts[rev] == 0:
                    del edge_counts[rev]
                    edge_info.pop(rev, None)
            else:
                key = (k0, k1)
                edge_counts[key] = edge_counts.get(key, 0) + 1
                edge_info[key] = (p0, p1)

    added = 0
    for (k0, k1), cnt in edge_counts.items():
        if cnt <= 0:
            continue
        p0, p1 = edge_info[(k0, k1)]
        dx = p1[0] - p0[0]
        dy = p1[1] - p0[1]
        ln = math.hypot(dx, dy)
        if ln < 1e-5:
            continue
        nx = -dy / ln
        ny = dx / ln
        q0 = (p0[0], p0[1], p0[2])
        q1 = (p1[0], p1[1], p1[2])
        q2 = (p0[0] + nx * SKIRT_INSET, p0[1] + ny * SKIRT_INSET, p0[2] - CEIL_DROP)
        q3 = (p1[0] + nx * SKIRT_INSET, p1[1] + ny * SKIRT_INSET, p1[2] - CEIL_DROP)
        edge_mk = ("slab_edges",)
        floors_md.add_face((q1, q0, q2), uv_pts=((ln, 0.0), (0.0, 0.0), (0.0, CEIL_DROP)), mat_key=edge_mk)
        floors_md.add_face((q1, q2, q3), uv_pts=((ln, 0.0), (0.0, CEIL_DROP), (ln, CEIL_DROP)), mat_key=edge_mk)
        added += 1
    return added


def build_floors_and_ceilings(lot, level: int) -> Tuple[MeshData, MeshData]:
    floors_md = MeshData(name=f"Sims4_Floors_L{level}", level=level, category="floors")
    ceil_md = MeshData(name=f"Sims4_Ceilings_L{level}", level=level, category="ceilings")

    u16 = lot.u16_grids
    r_grids = getattr(lot, "rot_grids", {}) or {}
    catalogs = getattr(lot, "catalogs", None)
    palette = getattr(lot, "floor_palette", {}) or {}
    cflr_cache: Dict[Tuple[int, tuple], Tuple[tuple, float, float]] = {}

    def _cflr_mat(pal_idx: int, fallback: tuple) -> Tuple[tuple, float, float]:
        ck = (pal_idx, fallback)
        if ck not in cflr_cache:
            fkey = palette.get(pal_idx)
            info = catalogs.get_cflr_material(fkey[2]) if (catalogs is not None and fkey and fkey[0] == 0xB4F762C9) else None
            if info is not None:
                cflr_cache[ck] = (s4_mat_key(info, fallback), float(info.diffuse_uv_scale[0]), float(info.diffuse_uv_scale[1]))
            else:
                cflr_cache[ck] = (fallback, 1.0, 1.0)
        return cflr_cache[ck]

    W, H = lot.W, lot.H
    li = level - lot.min_level
    li_above = (level + 1) - lot.min_level

    l0_grid = u16.get("layer0")
    l1_grid = u16.get("layer1")
    l2_grid = u16.get("layer2")
    l5_grid = u16.get("layer5")

    r0_grid = r_grids.get("layer0")
    r1_grid = r_grids.get("layer1")
    r2_grid = r_grids.get("layer2")
    r5_grid = r_grids.get("layer5")

    l0_arr = l0_grid[li] if (l0_grid is not None and 0 <= li < l0_grid.shape[0]) else None
    l1_arr = l1_grid[0] if (level == 0 and l1_grid is not None and l1_grid.shape[0] > 0) else None
    l2_arr = l2_grid[li] if (l2_grid is not None and 0 <= li < l2_grid.shape[0]) else None

    r0_arr = r0_grid[li] if (r0_grid is not None and 0 <= li < r0_grid.shape[0]) else None
    r1_arr = r1_grid[0] if (level == 0 and r1_grid is not None and r1_grid.shape[0] > 0) else None
    r2_arr = r2_grid[li] if (r2_grid is not None and 0 <= li < r2_grid.shape[0]) else None

    cache_cur = _build_level_block_cache(lot, level)
    cache_below = _build_level_block_cache(lot, level - 1) if level > lot.min_level else []
    pool_cur = _build_level_block_cache(lot, level, kinds=(FOUNTAIN_KIND, POOL_KIND))
    pool_below = _build_level_block_cache(lot, level - 1, kinds=(FOUNTAIN_KIND, POOL_KIND)) if level > lot.min_level else []

    from .stairs import get_stair_cutout_cells
    cutout_floor = get_stair_cutout_cells(lot, level)
    cutout_ceil = get_stair_cutout_cells(lot, level + 1)

    arc_sectors_floor = collect_arc_sectors_for_level(lot, (level, level - 1))
    arc_lunes_floor = collect_arc_lunes_for_level(lot, (level, level - 1)) if arc_sectors_floor else ()
    trans_roof_cur = _transparent_roof_polys_for_level(lot, level) if level > 0 else ()
    trans_roof_above = _transparent_roof_polys_for_level(lot, level + 1)
    l0_above = l0_grid[li_above] if (l0_grid is not None and 0 <= li_above < l0_grid.shape[0]) else None
    cdiag = getattr(lot, "curved_diag", None)

    for gx in range(W):
        for gz in range(H):
            if (gx, gz) in cutout_floor:
                continue
            x0, y0 = float(gz), float(gx)
            cell_arcs = [
                (sec, bb) for sec, bb in arc_sectors_floor
                if (x0 + 1.0) > bb[0] + 1e-6 and x0 < bb[2] - 1e-6 and (y0 + 1.0) > bb[1] + 1e-6 and y0 < bb[3] - 1e-6
            ] if arc_sectors_floor else ()

            if cell_arcs:
                cell_lunes = [
                    lune for lune in arc_lunes_floor
                    if (x0 + 1.0) > lune[2][0] + 1e-6 and x0 < lune[2][2] - 1e-6 and (y0 + 1.0) > lune[2][1] + 1e-6 and y0 < lune[2][3] - 1e-6
                ]
                for q in range(4):
                    tri = _quarter_tri(x0, y0, q)
                    pieces = split_triangle_by_arc_sectors(tri, cell_arcs)
                    if len(pieces) > 1 and cdiag is not None:
                        cdiag["floor_tris_clipped"] = cdiag.get("floor_tris_clipped", 0) + 1
                    for poly in pieces:
                        pcx, pcy = poly_centroid(poly)
                        in_lune = point_in_arc_lunes(pcx, pcy, cell_lunes) if cell_lunes else False
                        r = _resolve_floor_point(
                            lot, level, gx, gz, q, pcx, pcy,
                            l0_arr, l1_arr, l2_arr, r0_arr, r1_arr, r2_arr, cache_cur, cache_below, pool_cur, pool_below,
                            clipped_by_arc=True,
                            in_arc_lune=in_lune,
                            trans_roof_polys=trans_roof_cur,
                        )
                        if r is None:
                            continue
                        src, z, pal_idx, rot_q = r
                        fmk, su, sv = _cflr_mat(pal_idx, ("floors",))
                        for t0, t1, t2 in fan_triangulate_convex(poly, ccw=True):
                            uvs = (
                                rotate_cell_uv(t0[0], t0[1], x0, y0, rot_q, su, sv),
                                rotate_cell_uv(t1[0], t1[1], x0, y0, rot_q, su, sv),
                                rotate_cell_uv(t2[0], t2[1], x0, y0, rot_q, su, sv),
                            )
                            if src == "ground_tile":
                                z0 = lot.terrain_z_at_bl(t0[0], t0[1]) + 0.005
                                z1 = lot.terrain_z_at_bl(t1[0], t1[1]) + 0.005
                                z2 = lot.terrain_z_at_bl(t2[0], t2[1]) + 0.005
                                floors_md.add_face(
                                    ((t0[0], t0[1], z0), (t1[0], t1[1], z1), (t2[0], t2[1], z2)),
                                    uv_pts=uvs,
                                    mat_key=fmk,
                                )
                            else:
                                floors_md.add_face(
                                    ((t0[0], t0[1], z), (t1[0], t1[1], z), (t2[0], t2[1], z)),
                                    uv_pts=uvs,
                                    mat_key=fmk,
                                )
                continue

            res = [
                _resolve_floor_quarter(
                    lot, level, gx, gz, q, l0_arr, l1_arr, l2_arr, r0_arr, r1_arr, r2_arr,
                    cache_cur, cache_below, pool_cur, pool_below,
                    trans_roof_polys=trans_roof_cur,
                )
                for q in range(4)
            ]
            if not any(res):
                continue

            if (
                all(r is not None for r in res)
                and res[0][0] != "ground_tile"
                and all(
                    r[0] != "ground_tile"
                    and abs(r[1] - res[0][1]) < 1e-4
                    and r[2] == res[0][2]
                    and r[3] == res[0][3]
                    for r in res
                )
            ):
                _src, z, pal_idx, rot_q = res[0]
                fmk, su, sv = _cflr_mat(pal_idx, ("floors",))
                quad_pts = ((x0, y0), (x0 + 1.0, y0), (x0 + 1.0, y0 + 1.0), (x0, y0 + 1.0))
                uvs = tuple(rotate_cell_uv(px, py, x0, y0, rot_q, su, sv) for px, py in quad_pts)
                floors_md.add_face(
                    ((x0, y0, z), (x0 + 1.0, y0, z), (x0 + 1.0, y0 + 1.0, z), (x0, y0 + 1.0, z)),
                    uv_pts=uvs,
                    mat_key=fmk,
                )
            else:
                for q, r in enumerate(res):
                    if r is None:
                        continue
                    src, z, pal_idx, rot_q = r
                    fmk, su, sv = _cflr_mat(pal_idx, ("floors",))
                    p0, p1, p2 = _quarter_tri(x0, y0, q)
                    uvs = (
                        rotate_cell_uv(p0[0], p0[1], x0, y0, rot_q, su, sv),
                        rotate_cell_uv(p1[0], p1[1], x0, y0, rot_q, su, sv),
                        rotate_cell_uv(p2[0], p2[1], x0, y0, rot_q, su, sv),
                    )
                    if src == "ground_tile":
                        z0 = lot.terrain_z_at_bl(p0[0], p0[1]) + 0.005
                        z1 = lot.terrain_z_at_bl(p1[0], p1[1]) + 0.005
                        z2 = lot.terrain_z_at_bl(p2[0], p2[1]) + 0.005
                        floors_md.add_face(
                            ((p0[0], p0[1], z0), (p1[0], p1[1], z1), (p2[0], p2[1], z2)),
                            uv_pts=uvs,
                            mat_key=fmk,
                        )
                    else:
                        floors_md.add_face(
                            ((p0[0], p0[1], z), (p1[0], p1[1], z), (p2[0], p2[1], z)),
                            uv_pts=uvs,
                            mat_key=fmk,
                        )

    if level > 0 and floors_md.faces:
        _add_floor_slab_skirts(floors_md)

    # layer2 -> layer5, layer0 -> layer6.
    l5_above = l5_grid[li_above] if (l5_grid is not None and 0 <= li_above < l5_grid.shape[0]) else None
    l2_above = l2_grid[li_above] if (l2_grid is not None and 0 <= li_above < l2_grid.shape[0]) else None
    l6_grid = u16.get("layer6")
    r6_grid = r_grids.get("layer6")
    l6_above = l6_grid[li_above] if (l6_grid is not None and 0 <= li_above < l6_grid.shape[0]) else None
    r5_above = r5_grid[li_above] if (r5_grid is not None and 0 <= li_above < r5_grid.shape[0]) else None
    r2_above = r2_grid[li_above] if (r2_grid is not None and 0 <= li_above < r2_grid.shape[0]) else None
    r6_above = r6_grid[li_above] if (r6_grid is not None and 0 <= li_above < r6_grid.shape[0]) else None
    r0_above = r0_grid[li_above] if (r0_grid is not None and 0 <= li_above < r0_grid.shape[0]) else None

    l5_src = l5_above if l5_above is not None else l2_above
    r5_src = r5_above if l5_above is not None else r2_above
    l6_src = l6_above if l6_above is not None else l0_above
    r6_src = r6_above if l6_above is not None else r0_above

    if l5_src is not None or l6_src is not None:
        h_lvl = lot.wall_height(level)
        cache_above = _build_level_block_cache(lot, level + 1) if (l6_src is not None and level >= 0) else []
        arc_sectors_ceil = collect_arc_sectors_for_level(lot, (level,))

        def _pick_ceil_layer(gx_: int, gz_: int, q_: int) -> Tuple[int, int, bool]:
            if l5_src is not None:
                p5 = int(l5_src[gx_, gz_, q_])
                if p5 != 0:
                    return p5, _rot_q(r5_src, gx_, gz_, q_), False
            if l6_src is not None:
                p6 = int(l6_src[gx_, gz_, q_])
                if p6 != 0:
                    return p6, _rot_q(r6_src, gx_, gz_, q_), True
            return 0, 0, False

        def _resolve_ceil_z(cx_: float, cy_: float, from_l6_: bool) -> Optional[float]:
            b = _find_block_at(cx_, cy_, cache_cur)
            ceil_drop = CEIL_DROP
            if not from_l6_:
                if b is not None:
                    if b.has_ceiling == 0:
                        return None
                    return float(b.base_z) + h_lvl - ceil_drop
                return lot.level_z(level) + h_lvl - ceil_drop
            if level < 0:
                if b is None or b.has_ceiling == 0:
                    return None
                return float(b.base_z) + h_lvl - ceil_drop
            b_above = _find_block_at(cx_, cy_, cache_above)
            if b_above is not None:
                return float(b_above.floor_z) - ceil_drop
            if b is not None:
                return float(b.base_z) + h_lvl - ceil_drop
            return lot.level_z(level + 1) + lot.above_z_offset - ceil_drop

        for gx in range(W):
            for gz in range(H):
                if (gx, gz) in cutout_ceil:
                    continue
                x0, y0 = float(gz), float(gx)
                cell_arcs = [
                    (sec, bb) for sec, bb in arc_sectors_ceil
                    if (x0 + 1.0) > bb[0] + 1e-6 and x0 < bb[2] - 1e-6 and (y0 + 1.0) > bb[1] + 1e-6 and y0 < bb[3] - 1e-6
                ] if arc_sectors_ceil else ()

                if cell_arcs:
                    for q in range(4):
                        pal_c, rot_c, from_l6 = _pick_ceil_layer(gx, gz, q)
                        if pal_c == 0:
                            continue
                        cmk, su, sv = _cflr_mat(pal_c, ("ceilings",))
                        tri = _quarter_tri(x0, y0, q)
                        pieces = split_triangle_by_arc_sectors(tri, cell_arcs)
                        if len(pieces) > 1 and cdiag is not None:
                            cdiag["ceil_tris_clipped"] = cdiag.get("ceil_tris_clipped", 0) + 1
                        for poly in pieces:
                            pcx, pcy = poly_centroid(poly)
                            if (
                                trans_roof_above
                                and (l0_above is None or l0_above[gx, gz, q] == 0)
                                and _in_any_poly(pcx, pcy, trans_roof_above)
                            ):
                                continue
                            z = _resolve_ceil_z(pcx, pcy, from_l6)
                            if z is None:
                                continue
                            for t0, t1, t2 in fan_triangulate_convex(poly, ccw=False):
                                uvs = (
                                    rotate_cell_uv(t0[0], t0[1], x0, y0, rot_c, su, sv),
                                    rotate_cell_uv(t1[0], t1[1], x0, y0, rot_c, su, sv),
                                    rotate_cell_uv(t2[0], t2[1], x0, y0, rot_c, su, sv),
                                )
                                ceil_md.add_face(
                                    ((t0[0], t0[1], z), (t1[0], t1[1], z), (t2[0], t2[1], z)),
                                    uv_pts=uvs,
                                    mat_key=cmk,
                                )
                    continue

                zs = [None, None, None, None]
                pals = [0, 0, 0, 0]
                rots = [0, 0, 0, 0]
                for q in range(4):
                    pal_c, rot_c, from_l6 = _pick_ceil_layer(gx, gz, q)
                    if pal_c == 0:
                        continue
                    cx, cy = _quarter_centroid(x0, y0, q)
                    if (
                        trans_roof_above
                        and (l0_above is None or l0_above[gx, gz, q] == 0)
                        and _in_any_poly(cx, cy, trans_roof_above)
                    ):
                        continue
                    z = _resolve_ceil_z(cx, cy, from_l6)
                    if z is None:
                        continue
                    zs[q] = z
                    pals[q] = pal_c
                    rots[q] = rot_c
                if not any(z is not None for z in zs):
                    continue
                if (
                    all(z is not None for z in zs)
                    and all(abs(z - zs[0]) < 1e-4 for z in zs)
                    and all(p == pals[0] for p in pals)
                    and all(rt == rots[0] for rt in rots)
                ):
                    z = zs[0]
                    cmk, su, sv = _cflr_mat(pals[0], ("ceilings",))
                    qpts = ((x0, y0), (x0, y0 + 1.0), (x0 + 1.0, y0 + 1.0), (x0 + 1.0, y0))
                    uvs = tuple(rotate_cell_uv(px, py, x0, y0, rots[0], su, sv) for px, py in qpts)
                    ceil_md.add_face(
                        ((x0, y0, z), (x0, y0 + 1.0, z), (x0 + 1.0, y0 + 1.0, z), (x0 + 1.0, y0, z)),
                        uv_pts=uvs,
                        mat_key=cmk,
                    )
                else:
                    for q, z in enumerate(zs):
                        if z is None:
                            continue
                        cmk, su, sv = _cflr_mat(pals[q], ("ceilings",))
                        p0, p1, p2 = _quarter_tri(x0, y0, q)
                        uvs = (
                            rotate_cell_uv(p0[0], p0[1], x0, y0, rots[q], su, sv),
                            rotate_cell_uv(p2[0], p2[1], x0, y0, rots[q], su, sv),
                            rotate_cell_uv(p1[0], p1[1], x0, y0, rots[q], su, sv),
                        )
                        ceil_md.add_face(
                            ((p0[0], p0[1], z), (p2[0], p2[1], z), (p1[0], p1[1], z)),
                            uv_pts=uvs,
                            mat_key=cmk,
                        )

    return floors_md, ceil_md



BASEMENT_TOP_DROP = 0.01


def _miter_offset(vx: float, vy: float, ux: float, uy: float, nx: float, ny: float,
                  other_dirs: Sequence[Tuple[float, float]], half_t: float, side: int) -> Tuple[float, float]:
    sx, sy = nx * side, ny * side
    if not other_dirs:
        return (vx + sx * half_t, vy + sy * half_t)

    a0 = math.atan2(uy, ux)
    best_ang = 2.0 * math.pi
    best_dir = None
    for ox, oy in other_dirs:
        oa = math.atan2(oy, ox)
        if side > 0:
            da = (oa - a0) % (2.0 * math.pi)
        else:
            da = (a0 - oa) % (2.0 * math.pi)
        if 1e-4 < da < best_ang:
            best_ang = da
            best_dir = (ox, oy)

    if best_dir is None or abs(best_ang - math.pi) < 1e-3:
        return (vx + sx * half_t, vy + sy * half_t)

    # bisector = normalize(n_self + n_nb); miter = (bisector / dot(n_self, bisector)) * half_t
    ox, oy = best_dir
    onx, ony = -oy * (-side), ox * (-side)
    bx, by = sx + onx, sy + ony
    blen = math.hypot(bx, by)
    if blen < 1e-6:
        return (vx + sx * half_t, vy + sy * half_t)
    bx /= blen
    by /= blen
    denom = sx * bx + sy * by
    if denom < 0.15:
        return (vx + sx * half_t, vy + sy * half_t)
    scale = half_t / denom
    return (vx + bx * scale, vy + by * scale)


def _add_wall_prism_miter(
    md: MeshData,
    p_al: Tuple[float, float], p_ar: Tuple[float, float],
    p_bl: Tuple[float, float], p_br: Tuple[float, float],
    zb_a: float, zb_b: float, zt_a: float, zt_b: float,
    mat_key: tuple,
    cap_a: bool = True,
    cap_b: bool = True,
    draw_top: bool = True,
    draw_bot: bool = True,
    mat_left: Optional[tuple] = None,
    mat_right: Optional[tuple] = None,
    uv_left: Optional[Sequence[Tuple[float, float]]] = None,
    uv_right: Optional[Sequence[Tuple[float, float]]] = None,
    uv_cap_a_left: Optional[Sequence[Tuple[float, float]]] = None,
    uv_cap_a_right: Optional[Sequence[Tuple[float, float]]] = None,
    uv_cap_b_left: Optional[Sequence[Tuple[float, float]]] = None,
    uv_cap_b_right: Optional[Sequence[Tuple[float, float]]] = None,
    uv_cap_a_full: Optional[Sequence[Tuple[float, float]]] = None,
    uv_cap_b_full: Optional[Sequence[Tuple[float, float]]] = None,
    mat_cap_a_full: Optional[tuple] = None,
    mat_cap_b_full: Optional[tuple] = None,
    top_md: Optional[MeshData] = None,
    top_md_left: Optional[MeshData] = None,
    top_md_right: Optional[MeshData] = None,
):
    alb = (p_al[0], p_al[1], zb_a)
    blb = (p_bl[0], p_bl[1], zb_b)
    blt = (p_bl[0], p_bl[1], zt_b)
    alt = (p_al[0], p_al[1], zt_a)

    arb = (p_ar[0], p_ar[1], zb_a)
    brb = (p_br[0], p_br[1], zb_b)
    brt = (p_br[0], p_br[1], zt_b)
    art = (p_ar[0], p_ar[1], zt_a)

    mk_l = mat_left if mat_left is not None else mat_key
    mk_r = mat_right if mat_right is not None else mat_key
    md.add_face((blb, alb, alt, blt), uv_pts=uv_left, mat_key=mk_l)
    md.add_face((arb, brb, brt, art), uv_pts=uv_right, mat_key=mk_r)
    if draw_top:
        default_top = top_md if top_md is not None else md
        t_left = top_md_left if top_md_left is not None else default_top
        t_right = top_md_right if top_md_right is not None else default_top
        if t_left is not t_right:
            amt = (0.5 * (art[0] + alt[0]), 0.5 * (art[1] + alt[1]), 0.5 * (art[2] + alt[2]))
            bmt = (0.5 * (brt[0] + blt[0]), 0.5 * (brt[1] + blt[1]), 0.5 * (brt[2] + blt[2]))
            t_right.add_face((art, brt, bmt, amt), mat_key=mat_key)
            t_left.add_face((amt, bmt, blt, alt), mat_key=mat_key)
        else:
            default_top.add_face((art, brt, blt, alt), mat_key=mat_key)
    if draw_bot:
        md.add_face((alb, blb, brb, arb), mat_key=mat_key)
    if cap_a:
        if uv_cap_a_full is not None:
            md.add_face(
                (alb, arb, art, alt),
                uv_pts=uv_cap_a_full,
                mat_key=mat_cap_a_full if mat_cap_a_full is not None else mk_r,
            )
        elif uv_cap_a_left is not None and uv_cap_a_right is not None:
            amx = 0.5 * (p_al[0] + p_ar[0])
            amy = 0.5 * (p_al[1] + p_ar[1])
            amb = (amx, amy, zb_a)
            amt = (amx, amy, zt_a)
            md.add_face((alb, amb, amt, alt), uv_pts=uv_cap_a_left, mat_key=mk_l)
            md.add_face((amb, arb, art, amt), uv_pts=uv_cap_a_right, mat_key=mk_r)
        else:
            md.add_face((alb, arb, art, alt), mat_key=mat_key)
    if cap_b:
        if uv_cap_b_full is not None:
            md.add_face(
                (brb, blb, blt, brt),
                uv_pts=uv_cap_b_full,
                mat_key=mat_cap_b_full if mat_cap_b_full is not None else mk_l,
            )
        elif uv_cap_b_left is not None and uv_cap_b_right is not None:
            bmx = 0.5 * (p_bl[0] + p_br[0])
            bmy = 0.5 * (p_bl[1] + p_br[1])
            bmb = (bmx, bmy, zb_b)
            bmt = (bmx, bmy, zt_b)
            md.add_face((brb, bmb, bmt, brt), uv_pts=uv_cap_b_right, mat_key=mk_r)
            md.add_face((bmb, blb, blt, bmt), uv_pts=uv_cap_b_left, mat_key=mk_l)
        else:
            md.add_face((brb, blb, blt, brt), mat_key=mat_key)


def _split_top_caps_open_under_floors(
    top_caps_md: MeshData,
    top_caps_open_md: MeshData,
    floors_above_md: MeshData,
    cap_mat_key: tuple,
    z_tol: float = 0.02,
    area_eps: float = 1e-7,
) -> None:
    if not top_caps_open_md.faces or not floors_above_md.faces:
        return

    f_tris = []
    for fi, f in enumerate(floors_above_md.faces):
        mk = floors_above_md.mat_keys[fi] if fi < len(floors_above_md.mat_keys) else ()
        if mk == ("slab_edges",):
            continue
        if len(f) < 3:
            continue
        ps = [floors_above_md.verts[vi] for vi in f]
        zs = [p[2] for p in ps]
        if max(zs) - min(zs) > 1e-3:
            continue
        fz = zs[0]
        p0 = (ps[0][0], ps[0][1])
        for k in range(1, len(ps) - 1):
            tri = [p0, (ps[k][0], ps[k][1]), (ps[k + 1][0], ps[k + 1][1])]
            area = poly_signed_area(tri)
            if abs(area) <= area_eps:
                continue
            if area < 0.0:
                tri.reverse()
            tx0 = min(p[0] for p in tri)
            tx1 = max(p[0] for p in tri)
            ty0 = min(p[1] for p in tri)
            ty1 = max(p[1] for p in tri)
            f_tris.append((tri, fz, tx0, tx1, ty0, ty1))

    if not f_tris:
        return

    old_verts = top_caps_open_md.verts
    old_faces = top_caps_open_md.faces
    new_open = MeshData(name=top_caps_open_md.name, level=top_caps_open_md.level, category=top_caps_open_md.category)
    changed = False

    for f in old_faces:
        if len(f) < 3:
            continue
        ps3 = [old_verts[vi] for vi in f]
        zs = [p[2] for p in ps3]
        if max(zs) - min(zs) > 1e-3:
            new_open.add_face(ps3, mat_key=cap_mat_key)
            continue
        pz = zs[0]
        poly2 = [(p[0], p[1]) for p in ps3]
        p_area = poly_signed_area(poly2)
        if abs(p_area) <= area_eps:
            continue
        if p_area < 0.0:
            poly2.reverse()
        px0 = min(p[0] for p in poly2)
        px1 = max(p[0] for p in poly2)
        py0 = min(p[1] for p in poly2)
        py1 = max(p[1] for p in poly2)

        rem: List[List[Tuple[float, float]]] = [poly2]
        covered: List[List[Tuple[float, float]]] = []
        hit_any = False

        for tri, fz, tx0, tx1, ty0, ty1 in f_tris:
            if abs(pz - fz) > z_tol:
                continue
            if tx1 <= px0 + 1e-6 or tx0 >= px1 - 1e-6 or ty1 <= py0 + 1e-6 or ty0 >= py1 - 1e-6:
                continue
            next_rem: List[List[Tuple[float, float]]] = []
            for p in rem:
                qx0 = min(v[0] for v in p)
                qx1 = max(v[0] for v in p)
                qy0 = min(v[1] for v in p)
                qy1 = max(v[1] for v in p)
                if tx1 <= qx0 + 1e-6 or tx0 >= qx1 - 1e-6 or ty1 <= qy0 + 1e-6 or ty0 >= qy1 - 1e-6:
                    next_rem.append(p)
                    continue
                cur = p
                outs: List[List[Tuple[float, float]]] = []
                for ei in range(3):
                    a = tri[ei]
                    b = tri[(ei + 1) % 3]
                    in_part = clip_poly_by_halfplane(cur, a[0], a[1], b[0], b[1])
                    if len(in_part) >= 3 and abs(poly_signed_area(in_part)) > area_eps:
                        out_part = clip_poly_by_halfplane(cur, b[0], b[1], a[0], a[1])
                        if len(out_part) >= 3 and abs(poly_signed_area(out_part)) > area_eps:
                            outs.append(out_part)
                        cur = in_part
                    else:
                        cur = []
                        break
                if len(cur) >= 3 and abs(poly_signed_area(cur)) > area_eps:
                    hit_any = True
                    covered.append(cur)
                    next_rem.extend(outs)
                else:
                    next_rem.append(p)
            rem = next_rem
            if not rem:
                break

        if not hit_any:
            new_open.add_face(ps3, mat_key=cap_mat_key)
        else:
            changed = True
            for cp in covered:
                if len(cp) >= 3 and abs(poly_signed_area(cp)) > area_eps:
                    top_caps_md.add_face([(x, y, pz) for x, y in cp], mat_key=cap_mat_key)
            for op in rem:
                if len(op) >= 3 and abs(poly_signed_area(op)) > area_eps:
                    new_open.add_face([(x, y, pz) for x, y in op], mat_key=cap_mat_key)

    if changed:
        top_caps_open_md.verts = new_open.verts
        top_caps_open_md.faces = new_open.faces
        top_caps_open_md.uvs = new_open.uvs
        top_caps_open_md.mat_keys = new_open.mat_keys


def build_walls_and_partitions(
    lot,
    level: int,
    cut_openings: bool = True,
    floors_above_md: Optional[MeshData] = None,
) -> Tuple[MeshData, MeshData, MeshData, MeshData]:
    from .openings import (
        build_wall_panel_with_cutouts,
        collect_openings_for_level,
        project_cutouts_to_wall_panel,
    )

    walls_md = MeshData(name=f"Sims4_Walls_L{level}", level=level, category="walls")
    parts_md = MeshData(name=f"Sims4_Partitions_L{level}", level=level, category="partitions")
    top_caps_md = MeshData(name=f"Sims4_WallTopCaps_L{level}", level=level, category="wall_top_caps")
    top_caps_open_md = MeshData(name=f"Sims4_WallTopCapsOpen_L{level}", level=level, category="wall_top_caps_open")
    openings_lvl = collect_openings_for_level(lot, level) if cut_openings else []

    cache = _build_level_block_cache(lot, level, kinds=(0, FOUNTAIN_KIND, POOL_KIND))
    lvl_h = lot.wall_height(level)
    catalogs = getattr(lot, "catalogs", None)
    wall_tag = cwal_tag_for_height(lvl_h)
    wall_tag_h = float(wall_tag)
    cwal_cache: Dict[Tuple[int, int, tuple], Tuple[tuple, float, float]] = {}

    def _cwal_mat(inst: int, fallback: tuple, tag: int = wall_tag) -> Tuple[tuple, float, float]:
        ck = (int(inst), int(tag), fallback)
        if ck not in cwal_cache:
            info = catalogs.get_cwal_material(int(inst), tag) if (catalogs is not None and inst) else None
            if info is not None:
                cwal_cache[ck] = (s4_mat_key(info, fallback), float(info.diffuse_uv_scale[0]), float(info.diffuse_uv_scale[1]))
            else:
                cwal_cache[ck] = (fallback, 1.0, 1.0)
        return cwal_cache[ck]

    def _cwal_corner_mat(inst: int, fallback: tuple, corner_mode: int, tag: int = wall_tag) -> Tuple[tuple, float, float, bool]:
        ck = ("corner", int(inst), int(tag), int(corner_mode), fallback)
        if ck not in cwal_cache:
            info, flip_u = (
                catalogs.get_cwal_corner_material(int(inst), tag, corner_mode)
                if (catalogs is not None and inst)
                else (None, False)
            )
            if info is not None:
                cwal_cache[ck] = (s4_mat_key(info, fallback), float(info.diffuse_uv_scale[0]), float(info.diffuse_uv_scale[1]), bool(flip_u))
            else:
                cwal_cache[ck] = (fallback, 1.0, 1.0, False)
        return cwal_cache[ck]

    segs_wall_raw = [w for w in lot.walls if w.level == level]
    segs_pool_wall_raw = [w for w in getattr(lot, "pool_walls", []) if w.level == level]
    segs_part = [w for w in lot.partitions if w.level == level]

    chord_edges_cur = build_arc_chord_edge_set(lot, level, tags=(3,))
    cdiag = getattr(lot, "curved_diag", None)
    segs_wall = []
    for w in segs_wall_raw:
        if chord_edges_cur and is_segment_in_edge_set(w.a, w.b, chord_edges_cur):
            if cdiag is not None:
                cdiag["chord_walls_skipped"] = cdiag.get("chord_walls_skipped", 0) + 1
            continue
        segs_wall.append(w)
    segs_pool_wall = []
    for w in segs_pool_wall_raw:
        if chord_edges_cur and is_segment_in_edge_set(w.a, w.b, chord_edges_cur):
            if cdiag is not None:
                cdiag["chord_walls_skipped"] = cdiag.get("chord_walls_skipped", 0) + 1
            continue
        segs_pool_wall.append(w)

    def _unique_wall_arcs(lvl_target: int) -> Dict[tuple, object]:
        out_arcs = {}
        for arc in getattr(lot, "arcs", ()):
            if arc.level == lvl_target and arc.edge_tag == 3:
                uk = arc_unique_key(arc)
                uk_xy = uk[1:]
                if uk_xy not in out_arcs:
                    out_arcs[uk_xy] = arc
        return out_arcs

    arcs_cur_map = _unique_wall_arcs(level)
    arcs_below_keys = set(_unique_wall_arcs(level - 1).keys())
    arcs_above_keys = set(_unique_wall_arcs(level + 1).keys())

    curved_std = []
    curved_pool = []
    for uk_xy, arc in arcs_cur_map.items():
        if arc.kind in (FOUNTAIN_KIND, POOL_KIND):
            curved_pool.append((uk_xy, arc))
        else:
            curved_std.append((uk_xy, arc))

    def _unit_wall_edges(lvl_target: int, include_pool: bool = False) -> set:
        edges = set()
        src = list(lot.walls)
        if include_pool:
            src.extend(getattr(lot, "pool_walls", ()))
        for ww in src:
            if ww.level != lvl_target:
                continue
            ddx = ww.b[0] - ww.a[0]
            ddy = ww.b[1] - ww.a[1]
            st = max(abs(ddx), abs(ddy))
            if st >= 1 and (ddx == 0 or ddy == 0 or abs(ddx) == abs(ddy)):
                ssx, ssy = ddx // st, ddy // st
                for kk in range(st):
                    p0 = (ww.a[0] + ssx * kk, ww.a[1] + ssy * kk)
                    p1 = (ww.a[0] + ssx * (kk + 1), ww.a[1] + ssy * (kk + 1))
                    edges.add((p0, p1) if p0 < p1 else (p1, p0))
        return edges

    edges_below = _unit_wall_edges(level - 1)
    edges_above = _unit_wall_edges(level + 1, include_pool=True)
    if getattr(lot, "roofs", None):
        from .roofs import PreparedRoof, _collect_gable_wall_runs
        for rr_raw in lot.roofs:
            rr = PreparedRoof(lot, rr_raw)
            if not rr.valid or rr.level != level + 1 or rr.type_id not in (1, 5, 6) or rr.is_diag:
                continue
            for run in _collect_gable_wall_runs(rr):
                i_r = 0
                n_r = len(run)
                while i_r < n_r - 1:
                    j_r = min(i_r + 2, n_r - 1)
                    if j_r - i_r == 2:
                        pts_r = [rr.grid_to_world(*run[k_r]) for k_r in range(i_r, j_r + 1)]
                        g0, g1 = pts_r[0], pts_r[-1]
                        if (
                            abs(g0[0] - round(g0[0])) < 1e-4
                            and abs(g0[1] - round(g0[1])) < 1e-4
                            and abs(g1[0] - round(g1[0])) < 1e-4
                            and abs(g1[1] - round(g1[1])) < 1e-4
                        ):
                            hs_r = [rr.height_at(wx, wz, -1e-4) for wx, wz in pts_r]
                            hs_r = [h - rr.base_z for h in hs_r if h is not None]
                            max_h = max(hs_r) if hs_r else 0.0
                            if max_h > 0.01:
                                p0 = (int(round(g0[1])), int(round(g0[0])))
                                p1 = (int(round(g1[1])), int(round(g1[0])))
                                if p0 != p1:
                                    edges_above.add((p0, p1) if p0 < p1 else (p1, p0))
                    i_r = j_r

    def _make_slab_above_checker():
        al = level + 1
        u16_g = lot.u16_grids or {}
        r_g = lot.rot_grids or {}
        li_a = al - lot.min_level

        def _arr_lvl(d, k):
            g = d.get(k)
            return g[li_a] if (g is not None and 0 <= li_a < g.shape[0]) else None

        l0_a = _arr_lvl(u16_g, "layer0")
        l2_a = _arr_lvl(u16_g, "layer2")
        r0_a = _arr_lvl(r_g, "layer0")
        r2_a = _arr_lvl(r_g, "layer2")
        if l0_a is None and l2_a is None:
            return None

        cache_al = _build_level_block_cache(lot, al)
        pool_al = _build_level_block_cache(lot, al, kinds=(FOUNTAIN_KIND, POOL_KIND))
        pool_cur_c = _build_level_block_cache(lot, level, kinds=(FOUNTAIN_KIND, POOL_KIND))
        from .stairs import get_stair_cutout_cells
        cut_al = get_stair_cutout_cells(lot, al)
        trans_al = _transparent_roof_polys_for_level(lot, al)
        arc_sectors_al = collect_arc_sectors_for_level(lot, (al, level))
        arc_lunes_al = collect_arc_lunes_for_level(lot, (al, level)) if arc_sectors_al else ()

        def _has_slab_at(px: float, py: float) -> bool:
            gx, gz = int(math.floor(py)), int(math.floor(px))
            if not (0 <= gx < lot.W and 0 <= gz < lot.H):
                return False
            if (gx, gz) in cut_al:
                return False
            x0, y0 = float(gz), float(gx)
            best_q = min(
                range(4),
                key=lambda q: (_quarter_centroid(x0, y0, q)[0] - px) ** 2 + (_quarter_centroid(x0, y0, q)[1] - py) ** 2,
            )
            clipped_by_arc = False
            in_arc_lune = False
            if arc_sectors_al:
                cell_arcs = [
                    (sec, bb) for sec, bb in arc_sectors_al
                    if (x0 + 1.0) > bb[0] + 1e-6 and x0 < bb[2] - 1e-6 and (y0 + 1.0) > bb[1] + 1e-6 and y0 < bb[3] - 1e-6
                ]
                if cell_arcs:
                    clipped_by_arc = True
                    cell_lunes = [
                        lune for lune in arc_lunes_al
                        if (x0 + 1.0) > lune[2][0] + 1e-6 and x0 < lune[2][2] - 1e-6 and (y0 + 1.0) > lune[2][1] + 1e-6 and y0 < lune[2][3] - 1e-6
                    ]
                    in_arc_lune = point_in_arc_lunes(px, py, cell_lunes) if cell_lunes else False
            res = _resolve_floor_point(
                lot, al, gx, gz, best_q, px, py,
                l0_a, None, l2_a, r0_a, None, r2_a,
                cache_al, cache, pool_al, pool_cur_c,
                clipped_by_arc=clipped_by_arc,
                in_arc_lune=in_arc_lune,
                trans_roof_polys=trans_al,
            )
            return res is not None and res[0] != "ground_tile"

        return _has_slab_at

    has_slab_above = _make_slab_above_checker() if level >= 0 else None

    def _edge_covered(a, b, edge_set: set) -> bool:
        if not edge_set:
            return False
        ddx = b[0] - a[0]
        ddy = b[1] - a[1]
        st = max(abs(ddx), abs(ddy))
        if st < 1 or not (ddx == 0 or ddy == 0 or abs(ddx) == abs(ddy)):
            return False
        ssx, ssy = ddx // st, ddy // st
        for kk in range(st):
            p0 = (a[0] + ssx * kk, a[1] + ssy * kk)
            p1 = (a[0] + ssx * (kk + 1), a[1] + ssy * (kk + 1))
            ek = (p0, p1) if p0 < p1 else (p1, p0)
            if ek not in edge_set:
                return False
        return True

    def _seg_top_coverage(a, b, mx: float, my: float, nx: float, ny: float) -> Tuple[bool, bool]:
        ddx = b[0] - a[0]
        ddy = b[1] - a[1]
        st = max(abs(ddx), abs(ddy))
        if st >= 1 and (ddx == 0 or ddy == 0 or abs(ddx) == abs(ddy)):
            ssx, ssy = ddx // st, ddy // st
            left_cov = True
            right_cov = True
            for kk in range(st):
                p0 = (a[0] + ssx * kk, a[1] + ssy * kk)
                p1 = (a[0] + ssx * (kk + 1), a[1] + ssy * (kk + 1))
                ek = (p0, p1) if p0 < p1 else (p1, p0)
                if ek in edges_above:
                    continue
                if has_slab_above is None:
                    return (False, False)
                umx = 0.5 * (p0[0] + p1[0])
                umy = 0.5 * (p0[1] + p1[1])
                if not has_slab_above(umx + nx * 0.25, umy + ny * 0.25):
                    left_cov = False
                if not has_slab_above(umx - nx * 0.25, umy - ny * 0.25):
                    right_cov = False
            return (left_cov, right_cov)
        if _edge_covered(a, b, edges_above):
            return (True, True)
        if has_slab_above is None:
            return (False, False)
        return (
            has_slab_above(mx + nx * 0.25, my + ny * 0.25),
            has_slab_above(mx - nx * 0.25, my - ny * 0.25),
        )

    def _build_group(segs, md: MeshData, is_partition: bool, mat_key: tuple, curved_arcs=()):
        top_md = top_caps_md if (not is_partition and level >= 0) else md
        node_dirs: Dict[Tuple[int, int], List[Tuple[int, Tuple[float, float]]]] = defaultdict(list)
        joint_entries: Dict[Tuple[int, int], List[Tuple[float, Tuple[float, float], float, float]]] = defaultdict(list)

        for idx, w in enumerate(segs):
            dx = float(w.b[0] - w.a[0])
            dy = float(w.b[1] - w.a[1])
            ln = math.hypot(dx, dy)
            if ln < 1e-6:
                continue
            ux, uy = dx / ln, dy / ln
            node_dirs[w.a].append((idx, (ux, uy)))
            node_dirs[w.b].append((idx, (-ux, -uy)))

        for ai, (_uk_xy, arc) in enumerate(curved_arcs):
            arc_idx = -(ai + 1)
            u0, u3 = arc_tangent_dirs(arc)
            p0_i = (int(arc.pts[0][0]), int(arc.pts[0][1]))
            p3_i = (int(arc.pts[3][0]), int(arc.pts[3][1]))
            node_dirs[p0_i].append((arc_idx, u0))
            node_dirs[p3_i].append((arc_idx, u3))

        part_node_types: Dict[Tuple[int, int], List[Tuple[int, int, float]]] = defaultdict(list)
        if is_partition:
            for idx_p, wp in enumerate(segs):
                st_p = int(getattr(wp, "style_inst", 0) or 0)
                hp_p = float(wp.height_m) if wp.height_m is not None else 1.25
                part_node_types[wp.a].append((idx_p, st_p, hp_p))
                part_node_types[wp.b].append((idx_p, st_p, hp_p))

        CORNER_HEIGHT_TOL = 0.01

        def _seg_base_z(w) -> float:
            ax_s, ay_s = float(w.a[0]), float(w.a[1])
            bx_s, by_s = float(w.b[0]), float(w.b[1])
            dx_s, dy_s = bx_s - ax_s, by_s - ay_s
            ln_s = math.hypot(dx_s, dy_s)
            if ln_s < 1e-6:
                return 0.0
            nx_s, ny_s = -dy_s / ln_s, dx_s / ln_s
            mx_s, my_s = (ax_s + bx_s) * 0.5, (ay_s + by_s) * 0.5
            bl_s = _find_block_at(mx_s + nx_s * 0.25, my_s + ny_s * 0.25, cache)
            br_s = _find_block_at(mx_s - nx_s * 0.25, my_s - ny_s * 0.25, cache)
            adj_s = [b for b in (bl_s, br_s) if b is not None]
            if adj_s:
                return max(float(b.base_z) for b in adj_s)
            if level == 0:
                return min(lot.terrain_z_at_bl(ax_s, ay_s), lot.terrain_z_at_bl(bx_s, by_s))
            return lot.level_z(level) + (lot.below_z_offset if level < 0 else lot.above_z_offset)

        seg_base_z: List[float] = []
        node_segs: Dict[Tuple[int, int], List[Tuple[int, Tuple[int, int], float]]] = defaultdict(list)
        if not is_partition and catalogs is not None:
            for idx, w in enumerate(segs):
                bz_s = _seg_base_z(w)
                seg_base_z.append(bz_s)
                dx_i = int(w.b[0] - w.a[0])
                dy_i = int(w.b[1] - w.a[1])
                if dx_i == 0 and dy_i == 0:
                    continue
                node_segs[w.a].append((idx, (dx_i, dy_i), math.atan2(dy_i, dx_i)))
                node_segs[w.b].append((idx, (-dx_i, -dy_i), math.atan2(-dy_i, -dx_i)))
            for lst in node_segs.values():
                lst.sort(key=lambda item: item[2])

        def _has_collinear_run(start_idx: int, start_node: Tuple[int, int], dir_vec: Tuple[int, int], extra_steps: int) -> bool:
            if extra_steps <= 0:
                return True
            cur_idx = start_idx
            cur_node = start_node
            dx_c, dy_c = dir_vec
            z_cur = seg_base_z[cur_idx]
            for _ in range(extra_steps):
                found = None
                for n_idx, (n_dx, n_dy), _ang in node_segs.get(cur_node, ()):
                    if n_idx == cur_idx:
                        continue
                    if (dx_c * n_dy - dy_c * n_dx == 0) and (dx_c * n_dx + dy_c * n_dy > 0):
                        if abs(seg_base_z[n_idx] - z_cur) > CORNER_HEIGHT_TOL:
                            continue
                        nw = segs[n_idx]
                        next_node = nw.b if nw.a == cur_node else nw.a
                        found = (n_idx, next_node, (n_dx, n_dy))
                        break
                if found is None:
                    return False
                cur_idx, cur_node, (dx_c, dy_c) = found
                z_cur = seg_base_z[cur_idx]
            return True

        def _corner_mode_for_face(seg_idx: int, w, cwal_inst: int, is_left_face: bool) -> int:
            if is_partition or catalogs is None or not cwal_inst:
                return 0
            cat = catalogs.get_cwal(cwal_inst)
            if cat is None or not cat.has_corners:
                return 0
            if int(w.b[0] - w.a[0]) == 0 and int(w.b[1] - w.a[1]) == 0:
                return 0
            right_node = w.a if is_left_face else w.b
            left_node = w.b if is_left_face else w.a
            ctype = cat.corner_type
            extra = max(0, int(cat.corner_min_run) - 1)
            z_e = seg_base_z[seg_idx]
            for mode, corner_node, other_node in ((1, right_node, left_node), (2, left_node, right_node)):
                lst = node_segs.get(corner_node)
                if not lst or len(lst) < 2:
                    continue
                pos = -1
                for i_l, item in enumerate(lst):
                    if item[0] == seg_idx:
                        pos = i_l
                        break
                if pos < 0:
                    continue
                _, (ex, ey), _ = lst[pos]
                face_left_from_corner = is_left_face if (corner_node == w.a) else (not is_left_face)
                nx_e, ny_e = (-ey, ex) if face_left_from_corner else (ey, -ex)
                step = 1 if mode == 1 else -1
                m_cnt = len(lst)
                for k in range(1, min(m_cnt, 9)):
                    nb_idx, (dnx, dny), _ = lst[(pos + step * k) % m_cnt]
                    if nb_idx == seg_idx:
                        break
                    if abs(seg_base_z[nb_idx] - z_e) > CORNER_HEIGHT_TOL:
                        break
                    turn = nx_e * dnx + ny_e * dny
                    if turn == 0:
                        break
                    if turn > 0:
                        if ctype not in (2, 3):
                            continue
                    else:
                        if ctype not in (1, 3):
                            continue
                    if extra > 0:
                        if not _has_collinear_run(seg_idx, other_node, (ex, ey), extra):
                            continue
                        nbw = segs[nb_idx]
                        nb_other = nbw.b if nbw.a == corner_node else nbw.a
                        if not _has_collinear_run(nb_idx, nb_other, (dnx, dny), extra):
                            continue
                    return mode
            return 0

        for idx, w in enumerate(segs):
            ax, ay = float(w.a[0]), float(w.a[1])
            bx, by = float(w.b[0]), float(w.b[1])
            dx, dy = bx - ax, by - ay
            ln = math.hypot(dx, dy)
            if ln < 1e-6:
                continue
            ux, uy = dx / ln, dy / ln
            mx, my = (ax + bx) * 0.5, (ay + by) * 0.5
            nx, ny = -uy, ux

            b_left = _find_block_at(mx + nx * 0.25, my + ny * 0.25, cache)
            b_right = _find_block_at(mx - nx * 0.25, my - ny * 0.25, cache)
            adj = [b for b in (b_left, b_right) if b is not None]

            if adj:
                zb_a = zb_b = min(float(b.floor_z) for b in adj)
                base_z_edge = max(float(b.base_z) for b in adj)
                if not is_partition and len(adj) == 1 and float(adj[0].floor_offset) > 1e-4:
                    out_side = getattr(w, "side_a", 0) if b_left is None else getattr(w, "side_b", 0)
                    has_cwal_push = bool(catalogs is not None and out_side and (catalogs.get_cwal_flags(out_side) & 2))
                    if not has_cwal_push:
                        zb_a = zb_b = min(zb_a, float(adj[0].base_z))
                only_fountain = all(b.kind == FOUNTAIN_KIND for b in adj)
                if is_partition:
                    h_part = float(w.height_m) if w.height_m is not None else 1.25
                    zt_a = zt_b = base_z_edge + h_part
                elif only_fountain:
                    zt_a = zt_b = base_z_edge + FOUNTAIN_BODY_H
                else:
                    zt_a = zt_b = base_z_edge + lvl_h
            else:
                only_fountain = False
                if level == 0:
                    tz_a = lot.terrain_z_at_bl(ax, ay)
                    tz_b = lot.terrain_z_at_bl(bx, by)
                    zb_a, zb_b = tz_a, tz_b
                    base_z_edge = min(tz_a, tz_b)
                    h_val = (float(w.height_m) if w.height_m is not None else 1.25) if is_partition else lvl_h
                    zt_a = tz_a + h_val
                    zt_b = tz_b + h_val
                else:
                    bz = lot.level_z(level) + (lot.below_z_offset if level < 0 else lot.above_z_offset)
                    zb_a = zb_b = bz
                    base_z_edge = bz
                    h_val = (float(w.height_m) if w.height_m is not None else 1.25) if is_partition else lvl_h
                    zt_a = zt_b = bz + h_val

            draw_top = True
            draw_bot = True
            if not is_partition:
                has_wall_below = _edge_covered(w.a, w.b, edges_below)
                zt_a -= WALL_TOP_DROP
                zt_b -= WALL_TOP_DROP
                if level == -1:
                    zt_a -= BASEMENT_TOP_DROP
                    zt_b -= BASEMENT_TOP_DROP
                if has_wall_below or level == 0:
                    draw_bot = False

            if is_partition:
                cur_st = int(getattr(w, "style_inst", 0) or 0)
                cur_h = float(w.height_m) if w.height_m is not None else 1.25
                diff_a = any(
                    i_p != idx and (st_p != cur_st or abs(hp_p - cur_h) > 1.52588e-5)
                    for i_p, st_p, hp_p in part_node_types[w.a]
                )
                diff_b = any(
                    i_p != idx and (st_p != cur_st or abs(hp_p - cur_h) > 1.52588e-5)
                    for i_p, st_p, hp_p in part_node_types[w.b]
                )
                others_a = [] if diff_a else [d for i, d in node_dirs[w.a] if i != idx]
                others_b = [] if diff_b else [d for i, d in node_dirs[w.b] if i != idx]
            else:
                others_a = [d for i, d in node_dirs[w.a] if i != idx]
                others_b = [d for i, d in node_dirs[w.b] if i != idx]

            p_al = _miter_offset(ax, ay, ux, uy, nx, ny, others_a, WALL_HALF_THICK, +1)
            p_ar = _miter_offset(ax, ay, ux, uy, nx, ny, others_a, WALL_HALF_THICK, -1)
            p_br = _miter_offset(bx, by, -ux, -uy, -nx, -ny, others_b, WALL_HALF_THICK, +1)
            p_bl = _miter_offset(bx, by, -ux, -uy, -nx, -ny, others_b, WALL_HALF_THICK, -1)

            sa_inst = int(getattr(w, "side_a", 0) or 0)
            sb_inst = int(getattr(w, "side_b", 0) or 0)
            cm_l = _corner_mode_for_face(idx, w, sa_inst, is_left_face=True)
            cm_r = _corner_mode_for_face(idx, w, sb_inst, is_left_face=False)
            if cm_l:
                mk_l, su_l, sv_l, flip_l = _cwal_corner_mat(sa_inst, mat_key, cm_l, wall_tag)
            else:
                mk_l, su_l, sv_l = _cwal_mat(sa_inst, mat_key, wall_tag)
                flip_l = False
            if cm_r:
                mk_r, su_r, sv_r, flip_r = _cwal_corner_mat(sb_inst, mat_key, cm_r, wall_tag)
            else:
                mk_r, su_r, sv_r = _cwal_mat(sb_inst, mat_key, wall_tag)
                flip_r = False
            base_z_uv = base_z_edge

            holes_uv = (
                project_cutouts_to_wall_panel(
                    openings_lvl, ax, ay, bx, by, zb_a, zb_b, zt_a, zt_b, is_curved_chord=False
                )
                if (openings_lvl and not is_partition)
                else []
            )
            u_a = ax * ux + ay * uy
            u_b = bx * ux + by * uy
            if cm_l:
                u_l_at_a, u_l_at_b = (0.0, 1.0) if flip_l else (1.0, 0.0)
            else:
                u_l_at_b, u_l_at_a = cwal_edge_u_range(bx, by, ax, ay)
            if cm_r:
                u_r_at_a, u_r_at_b = (1.0, 0.0) if flip_r else (0.0, 1.0)
            else:
                u_r_at_a, u_r_at_b = cwal_edge_u_range(ax, ay, bx, by)
            u_span = (u_b - u_a) if abs(u_b - u_a) > 1e-6 else 1.0
            if not is_partition and level >= 0:
                cov_l, cov_r = _seg_top_coverage(w.a, w.b, mx, my, nx, ny)
                edge_top_l = top_caps_md if cov_l else top_caps_open_md
                edge_top_r = top_caps_md if cov_r else top_caps_open_md
                edge_top_md = edge_top_l if edge_top_l is edge_top_r else top_caps_open_md
            else:
                edge_top_l = edge_top_r = edge_top_md = top_md
            if holes_uv:
                build_wall_panel_with_cutouts(
                    md, p_al, p_ar, p_bl, p_br,
                    zb_a, zb_b, zt_a, zt_b,
                    holes_uv=holes_uv,
                    mat_key=mat_key,
                    cap_a=(len(others_a) == 0),
                    cap_b=(len(others_b) == 0),
                    draw_top=draw_top,
                    draw_bot=draw_bot,
                    mat_left=mk_l,
                    mat_right=mk_r,
                    uv_left_fn=(
                        lambda u, z, bz=base_z_uv, th=wall_tag_h, su=su_l, sv=sv_l, ua=u_a, sp=u_span, u0=u_l_at_a, u1=u_l_at_b:
                            wall_uv(u0 + ((u - ua) / sp) * (u1 - u0), z, bz, th, su, sv)
                    ),
                    uv_right_fn=(
                        lambda u, z, bz=base_z_uv, th=wall_tag_h, su=su_r, sv=sv_r, ua=u_a, sp=u_span, u0=u_r_at_a, u1=u_r_at_b:
                            wall_uv(u0 + ((u - ua) / sp) * (u1 - u0), z, bz, th, su, sv)
                    ),
                    uv_left_cap_fn=(
                        lambda u_raw, z, bz=base_z_uv, th=wall_tag_h, su=su_l, sv=sv_l:
                            wall_uv(u_raw, z, bz, th, su, sv)
                    ),
                    uv_right_cap_fn=(
                        lambda u_raw, z, bz=base_z_uv, th=wall_tag_h, su=su_r, sv=sv_r:
                            wall_uv(u_raw, z, bz, th, su, sv)
                    ),
                    u_world_offset=u_a,
                    axis_a=(ax, ay),
                    axis_b=(bx, by),
                    top_md=edge_top_md,
                    top_md_left=edge_top_l,
                    top_md_right=edge_top_r,
                )
            else:
                uv_l = (
                    wall_uv(u_l_at_b, zb_b, base_z_uv, wall_tag_h, su_l, sv_l),
                    wall_uv(u_l_at_a, zb_a, base_z_uv, wall_tag_h, su_l, sv_l),
                    wall_uv(u_l_at_a, zt_a, base_z_uv, wall_tag_h, su_l, sv_l),
                    wall_uv(u_l_at_b, zt_b, base_z_uv, wall_tag_h, su_l, sv_l),
                )
                uv_r = (
                    wall_uv(u_r_at_a, zb_a, base_z_uv, wall_tag_h, su_r, sv_r),
                    wall_uv(u_r_at_b, zb_b, base_z_uv, wall_tag_h, su_r, sv_r),
                    wall_uv(u_r_at_b, zt_b, base_z_uv, wall_tag_h, su_r, sv_r),
                    wall_uv(u_r_at_a, zt_a, base_z_uv, wall_tag_h, su_r, sv_r),
                )
                u_cap_mid = 1.0 - WALL_HALF_THICK
                u_cap_out = 1.0
                uv_ca_l = (
                    wall_uv(u_cap_out, zb_a, base_z_uv, wall_tag_h, su_l, sv_l),
                    wall_uv(u_cap_mid, zb_a, base_z_uv, wall_tag_h, su_l, sv_l),
                    wall_uv(u_cap_mid, zt_a, base_z_uv, wall_tag_h, su_l, sv_l),
                    wall_uv(u_cap_out, zt_a, base_z_uv, wall_tag_h, su_l, sv_l),
                )
                uv_ca_r = (
                    wall_uv(u_cap_mid, zb_a, base_z_uv, wall_tag_h, su_r, sv_r),
                    wall_uv(u_cap_out, zb_a, base_z_uv, wall_tag_h, su_r, sv_r),
                    wall_uv(u_cap_out, zt_a, base_z_uv, wall_tag_h, su_r, sv_r),
                    wall_uv(u_cap_mid, zt_a, base_z_uv, wall_tag_h, su_r, sv_r),
                )
                uv_cb_r = (
                    wall_uv(u_cap_out, zb_b, base_z_uv, wall_tag_h, su_r, sv_r),
                    wall_uv(u_cap_mid, zb_b, base_z_uv, wall_tag_h, su_r, sv_r),
                    wall_uv(u_cap_mid, zt_b, base_z_uv, wall_tag_h, su_r, sv_r),
                    wall_uv(u_cap_out, zt_b, base_z_uv, wall_tag_h, su_r, sv_r),
                )
                uv_cb_l = (
                    wall_uv(u_cap_mid, zb_b, base_z_uv, wall_tag_h, su_l, sv_l),
                    wall_uv(u_cap_out, zb_b, base_z_uv, wall_tag_h, su_l, sv_l),
                    wall_uv(u_cap_out, zt_b, base_z_uv, wall_tag_h, su_l, sv_l),
                    wall_uv(u_cap_mid, zt_b, base_z_uv, wall_tag_h, su_l, sv_l),
                )
                _add_wall_prism_miter(
                    md, p_al, p_ar, p_bl, p_br,
                    zb_a, zb_b, zt_a, zt_b,
                    mat_key=mat_key,
                    cap_a=(len(others_a) == 0),
                    cap_b=(len(others_b) == 0),
                    draw_top=draw_top,
                    draw_bot=draw_bot,
                    mat_left=mk_l,
                    mat_right=mk_r,
                    uv_left=uv_l,
                    uv_right=uv_r,
                    uv_cap_a_left=uv_ca_l,
                    uv_cap_a_right=uv_ca_r,
                    uv_cap_b_left=uv_cb_l,
                    uv_cap_b_right=uv_cb_r,
                    top_md=edge_top_md,
                    top_md_left=edge_top_l,
                    top_md_right=edge_top_r,
                )

            if len(others_a) >= 2:
                joint_entries[w.a].append((math.atan2(uy, ux), p_al, zb_a, zt_a))
            if len(others_b) >= 2:
                joint_entries[w.b].append((math.atan2(-uy, -ux), p_br, zb_b, zt_b))

        for ai, (uk_xy, arc) in enumerate(curved_arcs):
            arc_idx = -(ai + 1)
            arc_pts = arc_sample_points(arc)
            n_ap = len(arc_pts)
            if n_ap < 2:
                continue

            mid_pt = arc_pts[n_ap // 2]
            cx_a, cy_a = float(arc.center[0]), float(arc.center[1])
            rx, ry = mid_pt[0] - cx_a, mid_pt[1] - cy_a
            rlen = math.hypot(rx, ry)
            rnx, rny = (rx / rlen, ry / rlen) if rlen > 1e-6 else (1.0, 0.0)

            b_in = _find_block_at(mid_pt[0] - rnx * 0.25, mid_pt[1] - rny * 0.25, cache)
            b_out = _find_block_at(mid_pt[0] + rnx * 0.25, mid_pt[1] + rny * 0.25, cache)
            adj = [b for b in (b_in, b_out) if b is not None]
            if adj:
                zb = min(float(b.floor_z) for b in adj)
                base_z_edge = max(float(b.base_z) for b in adj)
                if not is_partition and len(adj) == 1 and float(adj[0].floor_offset) > 1e-4:
                    arc_styles_zb = getattr(arc, "styles", None) or {}
                    mid_i = n_ap // 2
                    sdx = arc_pts[mid_i][0] - arc_pts[mid_i - 1][0]
                    sdy = arc_pts[mid_i][1] - arc_pts[mid_i - 1][1]
                    out_is_left = ((-sdy) * rnx + sdx * rny) >= 0.0
                    if b_out is None:
                        out_side = arc_styles_zb.get("wall_a" if out_is_left else "wall_b", 0)
                    else:
                        out_side = arc_styles_zb.get("wall_b" if out_is_left else "wall_a", 0)
                    has_cwal_push = bool(catalogs is not None and out_side and (catalogs.get_cwal_flags(out_side) & 2))
                    if not has_cwal_push:
                        zb = min(zb, float(adj[0].base_z))
                only_fountain = all(b.kind == FOUNTAIN_KIND for b in adj)
                zt = base_z_edge + (FOUNTAIN_BODY_H if only_fountain else lvl_h)
            else:
                if level == 0:
                    zb = lot.terrain_z_at_bl(mid_pt[0], mid_pt[1])
                    base_z_edge = zb
                    zt = zb + lvl_h
                else:
                    zb = lot.level_z(level) + (lot.below_z_offset if level < 0 else lot.above_z_offset)
                    base_z_edge = zb
                    zt = zb + (FOUNTAIN_BODY_H if arc.kind == FOUNTAIN_KIND else lvl_h)

            draw_top = True
            draw_bot = True
            has_arc_below = uk_xy in arcs_below_keys
            if not is_partition:
                zt -= WALL_TOP_DROP
                if level == -1:
                    zt -= BASEMENT_TOP_DROP
            if has_arc_below:
                draw_bot = False

            p0_i = (int(arc.pts[0][0]), int(arc.pts[0][1]))
            p3_i = (int(arc.pts[3][0]), int(arc.pts[3][1]))
            others_a = [d for i, d in node_dirs[p0_i] if i != arc_idx]
            others_b = [d for i, d in node_dirs[p3_i] if i != arc_idx]
            u0, u3 = arc_tangent_dirs(arc)

            seg_n = []
            for k in range(n_ap - 1):
                dx = arc_pts[k + 1][0] - arc_pts[k][0]
                dy = arc_pts[k + 1][1] - arc_pts[k][1]
                ln = math.hypot(dx, dy)
                seg_n.append((-dy / ln, dx / ln) if ln > 1e-6 else (0.0, 1.0))

            p_left: List[Tuple[float, float]] = [None] * n_ap  # type: ignore
            p_right: List[Tuple[float, float]] = [None] * n_ap  # type: ignore

            n0x, n0y = -u0[1], u0[0]
            p_left[0] = _miter_offset(arc_pts[0][0], arc_pts[0][1], u0[0], u0[1], n0x, n0y, others_a, WALL_HALF_THICK, +1)
            p_right[0] = _miter_offset(arc_pts[0][0], arc_pts[0][1], u0[0], u0[1], n0x, n0y, others_a, WALL_HALF_THICK, -1)

            for k in range(1, n_ap - 1):
                nx_p, ny_p = seg_n[k - 1]
                nx_n, ny_n = seg_n[k]
                bx, by = nx_p + nx_n, ny_p + ny_n
                denom = bx * nx_p + by * ny_p
                if denom < 0.15:
                    mx_v, my_v = nx_n * WALL_HALF_THICK, ny_n * WALL_HALF_THICK
                else:
                    sc = WALL_HALF_THICK / denom
                    mx_v, my_v = bx * sc, by * sc
                px, py = arc_pts[k]
                p_left[k] = (px + mx_v, py + my_v)
                p_right[k] = (px - mx_v, py - my_v)

            n3x, n3y = -u3[1], u3[0]
            p_right[n_ap - 1] = _miter_offset(arc_pts[-1][0], arc_pts[-1][1], u3[0], u3[1], n3x, n3y, others_b, WALL_HALF_THICK, +1)
            p_left[n_ap - 1] = _miter_offset(arc_pts[-1][0], arc_pts[-1][1], u3[0], u3[1], n3x, n3y, others_b, WALL_HALF_THICK, -1)

            arc_styles = getattr(arc, "styles", None) or {}
            mk_l, su_l, sv_l = _cwal_mat(arc_styles.get("wall_a", 0), mat_key, wall_tag)
            mk_r, su_r, sv_r = _cwal_mat(arc_styles.get("wall_b", 0), mat_key, wall_tag)
            u_arc_r0, u_arc_r1 = cwal_edge_u_range(arc_pts[0][0], arc_pts[0][1], arc_pts[-1][0], arc_pts[-1][1])
            u_arc_l0, u_arc_l1 = cwal_edge_u_range(arc_pts[-1][0], arc_pts[-1][1], arc_pts[0][0], arc_pts[0][1])
            u_curved_cap_in = 1.0 - 2.0 * WALL_HALF_THICK
            u_curved_cap_out = 1.0
            has_arc_above = uk_xy in arcs_above_keys
            n_seg_arc = float(max(1, n_ap - 1))
            for k in range(n_ap - 1):
                t0 = float(k) / n_seg_arc
                t1 = float(k + 1) / n_seg_arc
                u_r0 = u_arc_r0 + t0 * (u_arc_r1 - u_arc_r0)
                u_r1 = u_arc_r0 + t1 * (u_arc_r1 - u_arc_r0)
                u_l_at_k1 = u_arc_l0 + (1.0 - t1) * (u_arc_l1 - u_arc_l0)
                u_l_at_k0 = u_arc_l0 + (1.0 - t0) * (u_arc_l1 - u_arc_l0)
                cap_a_cur = (k == 0 and len(others_a) == 0)
                cap_b_cur = (k == n_ap - 2 and len(others_b) == 0)
                if not is_partition and level >= 0:
                    smx = 0.5 * (arc_pts[k][0] + arc_pts[k + 1][0])
                    smy = 0.5 * (arc_pts[k][1] + arc_pts[k + 1][1])
                    snx, sny = seg_n[k]
                    if has_arc_above:
                        arc_cov_l = arc_cov_r = True
                    elif has_slab_above is not None:
                        arc_cov_l = has_slab_above(smx + snx * 0.25, smy + sny * 0.25)
                        arc_cov_r = has_slab_above(smx - snx * 0.25, smy - sny * 0.25)
                    else:
                        arc_cov_l = arc_cov_r = False
                    seg_top_l = top_caps_md if arc_cov_l else top_caps_open_md
                    seg_top_r = top_caps_md if arc_cov_r else top_caps_open_md
                    seg_top_md = seg_top_l if seg_top_l is seg_top_r else top_caps_open_md
                else:
                    seg_top_l = seg_top_r = seg_top_md = top_md
                c_holes = (
                    project_cutouts_to_wall_panel(
                        openings_lvl,
                        arc_pts[k][0], arc_pts[k][1],
                        arc_pts[k + 1][0], arc_pts[k + 1][1],
                        zb, zb, zt, zt,
                        is_curved_chord=True,
                    )
                    if (openings_lvl and not is_partition)
                    else []
                )
                if c_holes:
                    seg_l = math.hypot(
                        arc_pts[k + 1][0] - arc_pts[k][0],
                        arc_pts[k + 1][1] - arc_pts[k][1],
                    )
                    if seg_l <= 1e-6:
                        seg_l = 1.0
                    build_wall_panel_with_cutouts(
                        md, p_left[k], p_right[k], p_left[k + 1], p_right[k + 1],
                        zb, zb, zt, zt,
                        holes_uv=c_holes,
                        mat_key=mat_key,
                        cap_a=cap_a_cur,
                        cap_b=cap_b_cur,
                        draw_top=draw_top,
                        draw_bot=draw_bot,
                        mat_left=mk_l,
                        mat_right=mk_r,
                        uv_left_fn=lambda u, z, sl=seg_l, u0=u_l_at_k0, u1=u_l_at_k1, bz=base_z_edge, th=wall_tag_h, su=su_l, sv=sv_l: wall_uv(
                            u0 + (u / sl) * (u1 - u0), z, bz, th, su, sv
                        ),
                        uv_right_fn=lambda u, z, sl=seg_l, u0=u_r0, u1=u_r1, bz=base_z_edge, th=wall_tag_h, su=su_r, sv=sv_r: wall_uv(
                            u0 + (u / sl) * (u1 - u0), z, bz, th, su, sv
                        ),
                        uv_cap_a_full_fn=(
                            lambda u_raw, z, bz=base_z_edge, th=wall_tag_h, su=su_r, sv=sv_r:
                                wall_uv(u_raw, z, bz, th, su, sv)
                        ) if cap_a_cur else None,
                        mat_cap_a_full=mk_r if cap_a_cur else None,
                        uv_cap_b_full_fn=(
                            lambda u_raw, z, bz=base_z_edge, th=wall_tag_h, su=su_l, sv=sv_l:
                                wall_uv(u_raw, z, bz, th, su, sv)
                        ) if cap_b_cur else None,
                        mat_cap_b_full=mk_l if cap_b_cur else None,
                        axis_a=arc_pts[k],
                        axis_b=arc_pts[k + 1],
                        top_md=seg_top_md,
                        top_md_left=seg_top_l,
                        top_md_right=seg_top_r,
                    )
                else:
                    uv_l = (
                        wall_uv(u_l_at_k1, zb, base_z_edge, wall_tag_h, su_l, sv_l),
                        wall_uv(u_l_at_k0, zb, base_z_edge, wall_tag_h, su_l, sv_l),
                        wall_uv(u_l_at_k0, zt, base_z_edge, wall_tag_h, su_l, sv_l),
                        wall_uv(u_l_at_k1, zt, base_z_edge, wall_tag_h, su_l, sv_l),
                    )
                    uv_r = (
                        wall_uv(u_r0, zb, base_z_edge, wall_tag_h, su_r, sv_r),
                        wall_uv(u_r1, zb, base_z_edge, wall_tag_h, su_r, sv_r),
                        wall_uv(u_r1, zt, base_z_edge, wall_tag_h, su_r, sv_r),
                        wall_uv(u_r0, zt, base_z_edge, wall_tag_h, su_r, sv_r),
                    )
                    uv_ca_full = (
                        wall_uv(u_curved_cap_in, zb, base_z_edge, wall_tag_h, su_r, sv_r),
                        wall_uv(u_curved_cap_out, zb, base_z_edge, wall_tag_h, su_r, sv_r),
                        wall_uv(u_curved_cap_out, zt, base_z_edge, wall_tag_h, su_r, sv_r),
                        wall_uv(u_curved_cap_in, zt, base_z_edge, wall_tag_h, su_r, sv_r),
                    ) if cap_a_cur else None
                    uv_cb_full = (
                        wall_uv(u_curved_cap_in, zb, base_z_edge, wall_tag_h, su_l, sv_l),
                        wall_uv(u_curved_cap_out, zb, base_z_edge, wall_tag_h, su_l, sv_l),
                        wall_uv(u_curved_cap_out, zt, base_z_edge, wall_tag_h, su_l, sv_l),
                        wall_uv(u_curved_cap_in, zt, base_z_edge, wall_tag_h, su_l, sv_l),
                    ) if cap_b_cur else None
                    _add_wall_prism_miter(
                        md, p_left[k], p_right[k], p_left[k + 1], p_right[k + 1],
                        zb, zb, zt, zt,
                        mat_key=mat_key,
                        cap_a=cap_a_cur,
                        cap_b=cap_b_cur,
                        draw_top=draw_top,
                        draw_bot=draw_bot,
                        mat_left=mk_l,
                        mat_right=mk_r,
                        uv_left=uv_l,
                        uv_right=uv_r,
                        uv_cap_a_full=uv_ca_full,
                        uv_cap_b_full=uv_cb_full,
                        mat_cap_a_full=mk_r if cap_a_cur else None,
                        mat_cap_b_full=mk_l if cap_b_cur else None,
                        top_md=seg_top_md,
                        top_md_left=seg_top_l,
                        top_md_right=seg_top_r,
                    )

            if len(others_a) >= 2:
                joint_entries[p0_i].append((math.atan2(u0[1], u0[0]), p_left[0], zb, zt))
            if len(others_b) >= 2:
                joint_entries[p3_i].append((math.atan2(u3[1], u3[0]), p_right[n_ap - 1], zb, zt))

            if cdiag is not None:
                cdiag["curved_walls"] = cdiag.get("curved_walls", 0) + 1

        for _node, entries in joint_entries.items():
            if len(entries) < 3:
                continue
            entries.sort(key=lambda e: e[0])
            pts = [e[1] for e in entries]
            if poly_signed_area(pts) < 0.0:
                pts.reverse()
            zt_cap = min(e[3] for e in entries)
            zb_cap = min(e[2] for e in entries)
            p0 = pts[0]
            for k in range(1, len(pts) - 1):
                p1 = pts[k]
                p2 = pts[k + 1]
                if not is_partition and level >= 0:
                    cx = (p0[0] + p1[0] + p2[0]) / 3.0
                    cy = (p0[1] + p1[1] + p2[1]) / 3.0
                    tri_covered = has_slab_above is not None and has_slab_above(cx, cy)
                    joint_top_md = top_caps_md if tri_covered else top_caps_open_md
                else:
                    joint_top_md = top_md
                joint_top_md.add_face(
                    ((p0[0], p0[1], zt_cap), (p1[0], p1[1], zt_cap), (p2[0], p2[1], zt_cap)),
                    mat_key=mat_key,
                )
                md.add_face(
                    ((p0[0], p0[1], zb_cap), (p2[0], p2[1], zb_cap), (p1[0], p1[1], zb_cap)),
                    mat_key=mat_key,
                )

    _build_group(segs_wall, walls_md, is_partition=False, mat_key=("walls",), curved_arcs=curved_std)
    if segs_pool_wall or curved_pool:
        _build_group(segs_pool_wall, walls_md, is_partition=False, mat_key=("pool_walls",), curved_arcs=curved_pool)
    _build_group(segs_part, parts_md, is_partition=True, mat_key=("partitions",))
    cap_mat_key = ("wall_top_caps",)
    if top_caps_md.faces:
        top_caps_md.mat_keys = [cap_mat_key] * len(top_caps_md.faces)
    if top_caps_open_md.faces:
        top_caps_open_md.mat_keys = [cap_mat_key] * len(top_caps_open_md.faces)
    if level >= 0 and top_caps_open_md.faces:
        f_above = floors_above_md
        if f_above is None and (level + 1) <= lot.max_level:
            f_above, _ = build_floors_and_ceilings(lot, level + 1)
        if f_above is not None and f_above.faces:
            _split_top_caps_open_under_floors(top_caps_md, top_caps_open_md, f_above, cap_mat_key)
    return walls_md, parts_md, top_caps_md, top_caps_open_md
