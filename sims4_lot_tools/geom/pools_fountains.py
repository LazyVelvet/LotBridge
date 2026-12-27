# -*- coding: utf-8 -*-

import math
from typing import List, Optional, Sequence, Set, Tuple

from ..config import (
    FOUNTAIN_BODY_H,
    FOUNTAIN_KIND,
    POOL_KIND,
    POOL_WATER_DROP,
    TRIM_X_OFFSET_POOL,
)
from .boxes import _block_polys_2d
from .curved import arc_sample_points
from .mesh_data import MeshData, rotate_cell_uv, s4_mat_key, s4_water_mat_key, triangulate_2d_with_holes
from .stairs import compute_stair_layout
from .trims import (
    _build_wall_edge_set,
    _edge_has_segment_on_line,
    _edge_hits_stair_aabbs,
    _expand_contour_with_edge_styles,
    _extrude_trim_run,
    _group_edge_runs,
    _rect_to_aabb_bl,
    _subdivide_edge_1m,
)


def _block_top_z(lot, b) -> float:
    body_h = FOUNTAIN_BODY_H if b.kind == FOUNTAIN_KIND else lot.wall_height(b.level)
    return float(b.base_z) + body_h


def _prepare_flipped_profile(
    pts: Sequence[Tuple[float, float, float]],
    pushed_in: bool = False,
    x_clamp: float = TRIM_X_OFFSET_POOL,
) -> List[Tuple[float, float]]:
    if len(pts) < 2:
        return []
    out: List[Tuple[float, float]] = []
    for x, y, _v in reversed(pts):
        xf = -float(x)
        if pushed_in:
            xf = min(xf, x_clamp)
        out.append((xf, float(y)))
    if len(out) >= 3:
        dx0 = out[-1][0] - out[0][0]
        dy0 = out[-1][1] - out[0][1]
        if dx0 * dx0 + dy0 * dy0 > 1e-8:
            out.append(out[0])
    return out


def _collect_stair_push_data(
    lot, target_level: int
) -> Tuple[Set[Tuple[Tuple[int, int], Tuple[int, int]]], List[Tuple[float, float, float, float]]]:
    directed: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()
    aabbs: List[Tuple[float, float, float, float]] = []

    def _add_cell(x: int, y: int):
        p0 = (x, y)
        p1 = (x, y + 1)
        p2 = (x + 1, y + 1)
        p3 = (x + 1, y)
        for u, v in ((p0, p1), (p1, p2), (p2, p3), (p3, p0)):
            if (v, u) in directed:
                directed.remove((v, u))
            else:
                directed.add((u, v))

    for st in (lot.stairs or []):
        top_lvl = int(st.get("top_lvl", 0))
        bot_lvl = int(st.get("level_delta", 0))
        if top_lvl != target_level and bot_lvl != target_level:
            continue
        layout = compute_stair_layout(st)
        if layout is None:
            continue
        w_f = layout["w_f"]
        for seg in layout.get("segments", ()):
            ab = _rect_to_aabb_bl(
                seg["cx"], seg["cz"], seg["fx"], seg["fz"], seg["rx"], seg["rz"],
                0.0, seg["length"], -w_f * 0.5, w_f * 0.5, pad=0.01,
            )
            aabbs.append(ab)
            x0 = int(math.floor(ab[0] + 0.05))
            x1 = int(math.ceil(ab[2] - 0.05))
            y0 = int(math.floor(ab[1] + 0.05))
            y1 = int(math.ceil(ab[3] - 0.05))
            for cx in range(x0, x1):
                for cy in range(y0, y1):
                    _add_cell(cx, cy)
        for ld in layout.get("landings", ()):
            ab = _rect_to_aabb_bl(
                ld["cx"], ld["cz"], ld["fx"], ld["fz"], ld["rx"], ld["rz"],
                ld["u0"], ld["u1"], ld["v0"], ld["v1"], pad=0.01,
            )
            aabbs.append(ab)
            x0 = int(math.floor(ab[0] + 0.05))
            x1 = int(math.ceil(ab[2] - 0.05))
            y0 = int(math.floor(ab[1] + 0.05))
            y1 = int(math.ceil(ab[3] - 0.05))
            for cx in range(x0, x1):
                for cy in range(y0, y1):
                    _add_cell(cx, cy)

    for lad in (getattr(lot, "ladders", None) or []):
        top_lvl = int(lad.get("top_lvl", 0))
        bot_lvl = int(lad.get("level_delta", 0))
        if top_lvl != target_level and bot_lvl != target_level:
            continue
        gx = int(math.floor(float(lad.get("top_x", 0.0))))
        gz = int(math.floor(float(lad.get("top_z", 0.0))))
        _add_cell(gz, gx)
        aabbs.append((float(gz) - 0.01, float(gx) - 0.01, float(gz + 1) + 0.01, float(gx + 1) + 0.01))

    undirected: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()
    for u, v in directed:
        undirected.add((u, v) if u < v else (v, u))
    return undirected, aabbs


def build_pool_fountain_basins(lot, level: int) -> Tuple[MeshData, MeshData]:
    floors_md = MeshData(name=f"Sims4_PoolFloors_L{level}", level=level, category="pool_floors")
    water_md = MeshData(name=f"Sims4_PoolWater_L{level}", level=level, category="pool_water")
    diag = getattr(lot, "pool_diag", None)
    catalogs = getattr(lot, "catalogs", None)
    palette = getattr(lot, "floor_palette", {}) or {}
    u16 = getattr(lot, "u16_grids", {}) or {}
    r_grids = getattr(lot, "rot_grids", {}) or {}
    li = level - lot.min_level
    l0_grid = u16.get("layer0")
    l3_grid = u16.get("layer3")
    r0_grid = r_grids.get("layer0")
    l0_arr = l0_grid[li] if (l0_grid is not None and 0 <= li < l0_grid.shape[0]) else None
    r0_arr = r0_grid[li] if (r0_grid is not None and 0 <= li < r0_grid.shape[0]) else None
    li_water = (level + 1) - lot.min_level
    if l3_grid is not None and 0 <= li_water < l3_grid.shape[0]:
        l3_arr = l3_grid[li_water]
    elif l3_grid is not None and l3_grid.shape[0] == 1:
        l3_arr = l3_grid[0]
    else:
        l3_arr = None
    cflr_cache = {}
    water_cache = {}

    def _cell_quarter(px: float, py: float):
        gz = int(math.floor(px))
        gx = int(math.floor(py))
        if not (0 <= gx < lot.W and 0 <= gz < lot.H):
            return None
        fx = px - gz
        fy = py - gx
        dx, dy = fx - 0.5, fy - 0.5
        if abs(dx) >= abs(dy):
            q = 0 if dx < 0 else 2
        else:
            q = 3 if dy < 0 else 1
        return gx, gz, q

    def _water_cflr(px: float, py: float):
        if l3_arr is None or catalogs is None:
            return ("pool_water",)
        cq = _cell_quarter(px, py)
        if cq is None:
            return ("pool_water",)
        gx, gz, q = cq
        pal_idx = int(l3_arr[gx, gz, q])
        if not pal_idx:
            for qq in range(4):
                if l3_arr[gx, gz, qq]:
                    pal_idx = int(l3_arr[gx, gz, qq])
                    break
        if not pal_idx:
            return ("pool_water",)
        if pal_idx not in water_cache:
            fkey = palette.get(pal_idx)
            winfo = (
                catalogs.get_water_cflr_material(fkey[2])
                if (fkey and fkey[0] == 0xB4F762C9)
                else None
            )
            water_cache[pal_idx] = s4_water_mat_key(winfo, ("pool_water",))
        return water_cache[pal_idx]

    def _pool_cflr(px: float, py: float):
        if l0_arr is None or catalogs is None:
            return (("pool_floors",), 1.0, 1.0, 0)
        cq = _cell_quarter(px, py)
        if cq is None:
            return (("pool_floors",), 1.0, 1.0, 0)
        gx, gz, q = cq
        pal_idx = int(l0_arr[gx, gz, q])
        if not pal_idx:
            for qq in range(4):
                if l0_arr[gx, gz, qq]:
                    pal_idx = int(l0_arr[gx, gz, qq])
                    q = qq
                    break
        rot_q = ((int(r0_arr[gx, gz]) >> (q * 2)) & 3) if r0_arr is not None else 0
        if pal_idx not in cflr_cache:
            fkey = palette.get(pal_idx)
            info = catalogs.get_cflr_material(fkey[2]) if (fkey and fkey[0] == 0xB4F762C9) else None
            if info is not None:
                cflr_cache[pal_idx] = (s4_mat_key(info, ("pool_floors",)), float(info.diffuse_uv_scale[0]), float(info.diffuse_uv_scale[1]))
            else:
                cflr_cache[pal_idx] = (("pool_floors",), 1.0, 1.0)
        mk, su, sv = cflr_cache[pal_idx]
        return (mk, su, sv, rot_q)

    for b in lot.blocks:
        if b.level != level or b.kind not in (FOUNTAIN_KIND, POOL_KIND) or not b.contours:
            continue
        polys = _block_polys_2d(b)
        if not polys or len(polys[0]) < 3:
            continue
        outer = polys[0]
        holes = polys[1:]
        verts2d, tris = triangulate_2d_with_holes(outer, holes)
        if not tris:
            continue

        base_z = float(b.base_z)
        top_z = _block_top_z(lot, b)
        water_z = top_z - POOL_WATER_DROP

        for i0, i1, i2 in tris:
            p0, p1, p2 = verts2d[i0], verts2d[i1], verts2d[i2]
            cx = (p0[0] + p1[0] + p2[0]) / 3.0
            cy = (p0[1] + p1[1] + p2[1]) / 3.0
            mk, su, sv, rot_q = _pool_cflr(cx, cy)
            x0, y0 = math.floor(cx), math.floor(cy)
            uvs = (
                rotate_cell_uv(p0[0], p0[1], x0, y0, rot_q, su, sv),
                rotate_cell_uv(p1[0], p1[1], x0, y0, rot_q, su, sv),
                rotate_cell_uv(p2[0], p2[1], x0, y0, rot_q, su, sv),
            )
            floors_md.add_face(
                ((p0[0], p0[1], base_z), (p1[0], p1[1], base_z), (p2[0], p2[1], base_z)),
                uv_pts=uvs,
                mat_key=mk,
            )
            w_mk = _water_cflr(cx, cy)
            w_uvs = ((p0[0], p0[1]), (p1[0], p1[1]), (p2[0], p2[1]))
            water_md.add_face(
                ((p0[0], p0[1], water_z), (p1[0], p1[1], water_z), (p2[0], p2[1], water_z)),
                uv_pts=w_uvs,
                mat_key=w_mk,
            )
            if diag is not None and isinstance(w_mk, tuple) and w_mk and w_mk[0] == "s4_water":
                diag["water_styled"] = diag.get("water_styled", 0) + 1

        if diag is not None:
            key = "fountain_basins" if b.kind == FOUNTAIN_KIND else "pool_basins"
            diag[key] = diag.get(key, 0) + 1
            if holes:
                diag["island_holes"] = diag.get("island_holes", 0) + len(holes)
        cdiag = getattr(lot, "curved_diag", None)
        if cdiag is not None and any(getattr(c, "arcs", None) for c in b.contours):
            cdiag["curved_basins"] = cdiag.get("curved_basins", 0) + 1

    return floors_md, water_md


def build_pool_and_fountain_trims(lot, level: int) -> Tuple[MeshData, MeshData]:
    pool_trim_md = MeshData(name=f"Sims4_PoolTrims_L{level}", level=level, category="pool_trims")
    fnt_trim_md = MeshData(name=f"Sims4_FountainTrims_L{level}", level=level, category="fountain_trims")

    catalogs = getattr(lot, "catalogs", None)
    if catalogs is None:
        return pool_trim_md, fnt_trim_md

    blocks = [
        b for b in lot.blocks
        if b.level == level and b.kind in (FOUNTAIN_KIND, POOL_KIND) and b.contours
    ]
    if not blocks:
        return pool_trim_md, fnt_trim_md

    blockers_above = _build_wall_edge_set(lot, level + 1, include_partitions=True)
    def _q_pt(pt: Tuple[float, float]) -> Tuple[int, int]:
        return (int(round(pt[0] * 10000.0)), int(round(pt[1] * 10000.0)))

    arc_blocker_segs: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()
    for arc in getattr(lot, "arcs", ()):
        if arc.level == level + 1 and arc.edge_tag == 3:
            apts = arc_sample_points(arc)
            for k in range(len(apts) - 1):
                qa, qb = _q_pt(apts[k]), _q_pt(apts[k + 1])
                arc_blocker_segs.add((qa, qb))
                arc_blocker_segs.add((qb, qa))
    stair_edges, stair_aabbs = _collect_stair_push_data(lot, level + 1)
    diag = getattr(lot, "pool_diag", None)
    cdiag = getattr(lot, "curved_diag", None)

    for b in blocks:
        top_z = _block_top_z(lot, b)
        is_fnt = (b.kind == FOUNTAIN_KIND)

        for ci, contour in enumerate(b.contours):
            if len(contour.pts) < 3:
                continue
            inward = (ci > 0)
            raw_edges = _expand_contour_with_edge_styles(contour, inward=inward)
            tagged: List[Tuple[Tuple[float, float], Tuple[float, float], object]] = []

            for ea, eb, st in raw_edges:
                t_inst = st.get("top_trim", 0)
                if not t_inst:
                    tagged.append((ea, eb, None))
                    continue

                cat = None
                trim_kind = "pool"
                if is_fnt and level == -1:
                    cat = catalogs.get_fountain_trim(t_inst)
                    if cat is not None:
                        trim_kind = "fountain"
                if cat is None:
                    cat = catalogs.get_pool_trim(t_inst)
                    trim_kind = "pool"
                if cat is None or len(cat.pts) < 2:
                    tagged.append((ea, eb, None))
                    continue

                for a, b_pt in _subdivide_edge_1m(ea, eb):
                    is_arc_seg = bool(st.get("_is_arc"))
                    blocked = False
                    if is_arc_seg and arc_blocker_segs:
                        blocked = (_q_pt(a), _q_pt(b_pt)) in arc_blocker_segs
                    elif blockers_above and _edge_has_segment_on_line(a, b_pt, blockers_above):
                        blocked = True
                    if blocked:
                        if diag is not None:
                            diag["trim_skipped_wall_above"] = diag.get("trim_skipped_wall_above", 0) + 1
                        tagged.append((a, b_pt, None))
                        continue
                    if is_arc_seg and cdiag is not None:
                        cdiag["curved_pool_trim_segs"] = cdiag.get("curved_pool_trim_segs", 0) + 1

                    dx, dy = b_pt[0] - a[0], b_pt[1] - a[1]
                    ln = math.hypot(dx, dy)
                    if ln < 1e-5:
                        continue
                    nx, ny = dy / ln, -dx / ln

                    pushed = False
                    if stair_edges and _edge_has_segment_on_line(a, b_pt, stair_edges):
                        pushed = True
                    elif stair_aabbs and _edge_hits_stair_aabbs(a, b_pt, nx, ny, stair_aabbs):
                        pushed = True

                    if diag is not None:
                        if pushed:
                            diag["trim_push_stair"] = diag.get("trim_push_stair", 0) + 1
                        k_cnt = "fountain_trim_edges" if trim_kind == "fountain" else "pool_trim_edges"
                        diag[k_cnt] = diag.get(k_cnt, 0) + 1

                    tagged.append((a, b_pt, (trim_kind, t_inst, pushed)))

            for run_pts, is_closed, tag in _group_edge_runs(tagged):
                trim_kind, t_inst, pushed = tag
                cat = (
                    catalogs.get_fountain_trim(t_inst)
                    if trim_kind == "fountain"
                    else catalogs.get_pool_trim(t_inst)
                )
                if cat is None or len(cat.pts) < 2:
                    continue
                prof = _prepare_flipped_profile(cat.pts, pushed_in=pushed, x_clamp=TRIM_X_OFFSET_POOL)
                if len(prof) < 2:
                    continue
                md = fnt_trim_md if trim_kind == "fountain" else pool_trim_md
                mat_key = ("fountain_trims",) if trim_kind == "fountain" else ("pool_trims",)
                _extrude_trim_run(md, run_pts, is_closed, prof, top_z, mat_key, cap_ends=True)

    return pool_trim_md, fnt_trim_md
