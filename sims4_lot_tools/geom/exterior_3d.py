# -*- coding: utf-8 -*-

import math
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from .curved import build_arc_chord_edge_set, is_segment_in_edge_set
from .mesh_data import MeshData, point_in_poly, s4_mat_key


def _sample_terrain_z(lot, x_bl: float, y_bl: float) -> float:
    hm = getattr(lot, "heightmap", None)
    if hm is None:
        return 0.0
    max_gx = hm.shape[0] - 1
    max_gz = hm.shape[1] - 1
    gx = max(0, min(max_gx, int(round(y_bl))))
    gz = max(0, min(max_gz, int(round(x_bl))))
    return float(hm[gx, gz])

DIR_X = (1, 1, 0, -1, -1, -1, 0, 1)
DIR_Z = (0, -1, -1, -1, 0, 1, 1, 1)
SNAP_MODE_X = (1, 1, 0, -1, -1, -1, 0, 1)
SNAP_EPS = 0.05
MIN_GATE_LEN = 0.25
HALF_LEN_TRIM = 0.0078125
COLUMN_POST_EPS = 0.1
COLUMN_GRID_EPS = 0.05

EdgeKey = Tuple[Tuple[int, int], Tuple[int, int]]


def _edge_key(a: Tuple[int, int], b: Tuple[int, int]) -> EdgeKey:
    return (a, b) if a <= b else (b, a)


def _quat_y_angle(quat: Tuple[float, float, float, float]) -> float:
    qx, qy, qz, qw = quat
    siny = 2.0 * (qw * qy - qz * qx)
    cosy = 1.0 - 2.0 * (qx * qx + qy * qy)
    return math.atan2(siny, cosy)


def _snap_end(val: float, mode: int) -> float:
    f = math.floor(val)
    frac = val - f
    if mode > 0:
        if frac > 1.0 - SNAP_EPS:
            return f + 1.0
        return f if frac < SNAP_EPS else val
    if mode < 0:
        if frac < SNAP_EPS:
            return f
        return f + 1.0 if frac > 1.0 - SNAP_EPS else val
    return val


def _is_diag_quat(quat: Tuple[float, float, float, float]) -> bool:
    ang = _quat_y_angle(quat)
    deg = (math.degrees(ang) % 90.0 + 90.0) % 90.0
    return 22.5 < deg < 67.5


def _rasterize_unit_edges_ts4(x0: int, z0: int, x1: int, z1: int) -> List[EdgeKey]:
    dx = x1 - x0
    dz = z1 - z0
    steps = max(abs(dx), abs(dz))
    if steps < 1:
        return []
    if not (dx == 0 or dz == 0 or abs(dx) == abs(dz)):
        return []
    sx = dx // steps
    sz = dz // steps
    out: List[EdgeKey] = []
    for k in range(steps):
        ax, az = x0 + sx * k, z0 + sz * k
        bx, bz = x0 + sx * (k + 1), z0 + sz * (k + 1)
        out.append(_edge_key((az, ax), (bz, bx)))
    return out


def build_gate_blocked_edges(lot) -> Dict[int, Set[EdgeKey]]:
    catalogs = getattr(lot, "catalogs", None)
    blocked: Dict[int, Set[EdgeKey]] = {}
    if catalogs is None:
        return blocked

    for obj in getattr(lot, "objects", ()):
        obj_def = catalogs.get_obj_def(obj.guid)
        if obj_def is None or not obj_def.is_gate:
            continue
        is_diag = _is_diag_quat(obj.quat)
        model_idx = int(obj.model_idx) if (is_diag and len(obj_def.models) > 1) else 0
        ftpt_key = obj_def.get_footprint_key(model_idx)
        length = catalogs.get_ftpt_width(ftpt_key, is_diag)
        if length <= 0.0:
            continue
        if length < MIN_GATE_LEN:
            length = MIN_GATE_LEN
        h = length * 0.5 - HALF_LEN_TRIM

        ang = _quat_y_angle(obj.quat)
        d_idx = int(round(ang / (math.pi * 0.25))) & 7
        dx = float(DIR_X[d_idx])
        dz = float(DIR_Z[d_idx])
        inv_l = 1.0 / math.hypot(dx, dz)
        ux, uz = dx * inv_l, dz * inv_l

        px, _py, pz = float(obj.pos[0]), float(obj.pos[1]), float(obj.pos[2])
        x0 = _snap_end(px - ux * h, SNAP_MODE_X[d_idx])
        z0 = _snap_end(pz - uz * h, 0)
        x1 = _snap_end(px + ux * h, -SNAP_MODE_X[d_idx])
        z1 = _snap_end(pz + uz * h, 0)

        ix0, iz0 = int(round(x0)), int(round(z0))
        ix1, iz1 = int(round(x1)), int(round(z1))
        edges = _rasterize_unit_edges_ts4(ix0, iz0, ix1, iz1)
        if not edges:
            cx, cz = int(round(px)), int(round(pz))
            if dx != 0 and dz != 0:
                edges = _rasterize_unit_edges_ts4(cx, cz, cx + DIR_X[d_idx], cz + DIR_Z[d_idx])
        if edges:
            blocked.setdefault(int(obj.level), set()).update(edges)
    return blocked


def _add_ts4_mesh_transformed(
    md: MeshData,
    raw_meshes: list,
    mat_key: tuple,
    origin_ts4: Tuple[float, float, float],
    dir_x: float,
    dir_z: float,
    scale: float = 1.0,
    end_y: Optional[float] = None,
):
    ln = math.hypot(dir_x, dir_z)
    if ln < 1e-8:
        return
    inv_xz = 1.0 / ln
    ux = dir_x * inv_xz
    uz = dir_z * inv_xz
    ox, oy, oz = origin_ts4
    slope = ((end_y - oy) * inv_xz) if (end_y is not None and abs(end_y - oy) > 1e-9) else 0.0
    for verts_ts4, tris, uvs, mat_info in raw_meshes:
        if len(verts_ts4) == 0 or len(tris) == 0:
            continue
        lx = verts_ts4[:, 0].astype(np.float64) * scale
        ly = verts_ts4[:, 1].astype(np.float64) * scale
        lz = verts_ts4[:, 2].astype(np.float64) * scale

        wx = ox + lx * ux - lz * uz
        wy = oy + lx * slope + ly
        wz = oz + lx * uz + lz * ux

        base_idx = len(md.verts)
        # X_bl = z_ts4, Y_bl = x_ts4, Z_bl = y_ts4_up (det = +1)
        new_verts = np.stack((wz, wx, wy), axis=1).tolist()
        md.verts.extend(new_verts)
        md.faces.extend(map(tuple, (tris + base_idx).tolist()))
        mk = s4_mat_key(mat_info, mat_key)
        md.mat_keys.extend([mk] * len(tris))
        if uvs is not None and len(uvs) == len(verts_ts4):
            md.uvs.extend(uvs[tris].tolist())
        else:
            md.uvs.extend([[(0.0, 0.0), (0.0, 0.0), (0.0, 0.0)]] * len(tris))


def _add_ts4_mesh_quat(
    md: MeshData,
    raw_meshes: list,
    mat_key: tuple,
    origin_ts4: Tuple[float, float, float],
    quat: Tuple[float, float, float, float],
    scale: float = 1.0,
):
    qx, qy, qz, qw = quat
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx_q, wy_q, wz_q = qw * qx, qw * qy, qw * qz
    r00 = 1.0 - 2.0 * (yy + zz)
    r01 = 2.0 * (xy - wz_q)
    r02 = 2.0 * (xz + wy_q)
    r10 = 2.0 * (xy + wz_q)
    r11 = 1.0 - 2.0 * (xx + zz)
    r12 = 2.0 * (yz - wx_q)
    r20 = 2.0 * (xz - wy_q)
    r21 = 2.0 * (yz + wx_q)
    r22 = 1.0 - 2.0 * (xx + yy)

    ox, oy, oz = origin_ts4
    for verts_ts4, tris, uvs, mat_info in raw_meshes:
        if len(verts_ts4) == 0 or len(tris) == 0:
            continue
        lx = verts_ts4[:, 0].astype(np.float64) * scale
        ly = verts_ts4[:, 1].astype(np.float64) * scale
        lz = verts_ts4[:, 2].astype(np.float64) * scale

        vx = ox + r00 * lx + r01 * ly + r02 * lz
        vy = oy + r10 * lx + r11 * ly + r12 * lz
        vz = oz + r20 * lx + r21 * ly + r22 * lz

        base_idx = len(md.verts)
        md.verts.extend(np.stack((vz, vx, vy), axis=1).tolist())
        md.faces.extend(map(tuple, (tris + base_idx).tolist()))
        mk = s4_mat_key(mat_info, mat_key)
        md.mat_keys.extend([mk] * len(tris))
        if uvs is not None and len(uvs) == len(verts_ts4):
            md.uvs.extend(uvs[tris].tolist())
        else:
            md.uvs.extend([[(0.0, 0.0), (0.0, 0.0), (0.0, 0.0)]] * len(tris))


def _fence_edge_heights(lot, level: int, a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[float, float]:
    mx = (a[0] + b[0]) * 0.5
    my = (a[1] + b[1]) * 0.5
    nx = -(b[1] - a[1])
    ny = b[0] - a[0]
    nl = math.hypot(nx, ny) or 1.0
    nx *= 0.25 / nl
    ny *= 0.25 / nl

    side_blocks = []
    for px, py in ((mx + nx, my + ny), (mx - nx, my - ny)):
        hit = None
        for blk in lot.blocks:
            if blk.level != level or blk.kind != 0 or blk.b80 != 1:
                continue
            if not blk.contours or len(blk.contours[0].pts) < 3:
                continue
            if point_in_poly(px, py, blk.contours[0].pts):
                hit = blk
                break
        side_blocks.append(hit)

    both_sides = side_blocks[0] is not None and side_blocks[1] is not None
    hs: List[float] = []
    for blk in side_blocks:
        if blk is None:
            continue
        if both_sides:
            hs.append(blk.base_z + blk.floor_offset)  # flags = 4
        else:
            hs.append(blk.base_z + max(blk.floor_offset, 0.0))  # flags = 0xc
    if hs:
        h = max(hs)
        return h, h
    if level == 0:
        ha = _sample_terrain_z(lot, a[0], a[1])
        hb = _sample_terrain_z(lot, b[0], b[1])
        return ha, hb
    lz = lot.level_z(level)
    return lz, lz


def _block_height_at_edge(lot, level: int, a: Tuple[int, int], b: Tuple[int, int], is_spandrel: bool) -> float:
    if is_spandrel:
        mx = (a[0] + b[0]) * 0.5
        my = (a[1] + b[1]) * 0.5
        nx = -(b[1] - a[1])
        ny = b[0] - a[0]
        nl = math.hypot(nx, ny) or 1.0
        nx *= 0.25 / nl
        ny *= 0.25 / nl
        wh = lot.wall_height(level)
        best: Optional[float] = None
        for blk in lot.blocks:
            if blk.level != level or blk.kind != 0 or blk.b80 != 1:
                continue
            if not blk.contours or len(blk.contours[0].pts) < 3:
                continue
            pts = blk.contours[0].pts
            if point_in_poly(mx + nx, my + ny, pts) or point_in_poly(mx - nx, my - ny, pts):
                h = blk.base_z + wh
                best = h if best is None else max(best, h)
        if best is not None:
            return best
        above: Optional[float] = None
        for blk in lot.blocks:
            if blk.level != level + 1 or blk.kind != 0 or blk.b80 != 1:
                continue
            if not blk.contours or len(blk.contours[0].pts) < 3:
                continue
            pts = blk.contours[0].pts
            if point_in_poly(mx + nx, my + ny, pts) or point_in_poly(mx - nx, my - ny, pts):
                h = blk.base_z
                above = h if above is None else max(above, h)
        if above is not None:
            return above
        return lot.level_z(level) + wh

    ha, hb = _fence_edge_heights(lot, level, a, b)
    return max(ha, hb)


def _collinear_opposite(p: Tuple[int, int], v: Tuple[int, int], q: Tuple[int, int]) -> bool:
    d1x, d1y = p[0] - v[0], p[1] - v[1]
    d2x, d2y = q[0] - v[0], q[1] - v[1]
    return (d1x * d2y - d1y * d2x) == 0 and (d1x * d2x + d1y * d2y) < 0


def _find_block_edge_endpoints(
    lot, level: int, ua: Tuple[int, int], ub: Tuple[int, int]
) -> Optional[Tuple[Tuple[int, int], Tuple[int, int]]]:
    mx = (ua[0] + ub[0]) * 0.5
    my = (ua[1] + ub[1]) * 0.5
    ex, ey = ub[0] - ua[0], ub[1] - ua[1]
    best = None
    for blk in getattr(lot, "blocks", ()):
        if blk.level != level or blk.kind not in (0, 1):
            continue
        for c in blk.contours:
            pts = c.pts
            n = len(pts)
            if n < 2:
                continue
            limit = n if n > 2 else 1
            for i in range(limit):
                p0, p1 = pts[i], pts[(i + 1) % n]
                dx, dy = p1[0] - p0[0], p1[1] - p0[1]
                if dx == 0 and dy == 0:
                    continue
                if (ex * dy - ey * dx) != 0:
                    continue
                if ((ua[0] - p0[0]) * dy - (ua[1] - p0[1]) * dx) != 0:
                    continue
                if (min(p0[0], p1[0]) - 1e-6 <= mx <= max(p0[0], p1[0]) + 1e-6 and
                        min(p0[1], p1[1]) - 1e-6 <= my <= max(p0[1], p1[1]) + 1e-6):
                    seg_len = max(abs(dx), abs(dy))
                    if best is None or seg_len < best[0]:
                        best = (seg_len, p0, p1)
    return (best[1], best[2]) if best is not None else None


def _plan_vertex_flags(
    unit_edges: List[Tuple[Tuple[int, int], Tuple[int, int], int]],
    wall_verts: Set[Tuple[int, int]],
    obj_verts: Set[Tuple[int, int]],
    force_post_verts: Optional[Set[Tuple[int, int]]] = None,
) -> Tuple[Set[Tuple[int, int]], Set[Tuple[int, int]]]:
    by_vtx: Dict[Tuple[int, int], List[Tuple[Tuple[int, int], int]]] = {}
    for ua, ub, style_inst in unit_edges:
        by_vtx.setdefault(ua, []).append((ub, style_inst))
        by_vtx.setdefault(ub, []).append((ua, style_inst))

    flag_verts: Set[Tuple[int, int]] = set()
    stub_verts: Set[Tuple[int, int]] = set()
    forced = force_post_verts or set()
    for vtx, nb in by_vtx.items():
        need = True
        if len(nb) == 2 and nb[0][1] == nb[1][1] and _collinear_opposite(nb[0][0], vtx, nb[1][0]):
            need = False
        if vtx in forced:
            need = True
        blocked_by_wall = vtx in wall_verts
        blocked_by_obj = vtx in obj_verts
        has_key = need and not blocked_by_wall
        if has_key and not blocked_by_obj:
            stub_verts.add(vtx)
        if has_key or blocked_by_wall or blocked_by_obj:
            flag_verts.add(vtx)
    return flag_verts, stub_verts


def _occupied_wall_vertices(lot, level: int) -> Set[Tuple[int, int]]:
    occ: Set[Tuple[int, int]] = set()
    for w in getattr(lot, "walls", ()):
        if w.level == level:
            occ.add(w.a)
            occ.add(w.b)
    for w in getattr(lot, "partitions", ()):
        if w.level == level:
            occ.add(w.a)
            occ.add(w.b)
    return occ


def _build_column_height_map(lot) -> Dict[Tuple[int, int, int], float]:
    catalogs = getattr(lot, "catalogs", None)
    if catalogs is None:
        return {}
    col_map: Dict[Tuple[int, int, int], float] = {}
    for obj in getattr(lot, "objects", ()):
        if not catalogs.has_ccol(obj.guid):
            continue
        gx = int(round(float(obj.pos[2])))
        gy = int(round(float(obj.pos[0])))
        if abs(float(obj.pos[2]) - gx) > COLUMN_GRID_EPS or abs(float(obj.pos[0]) - gy) > COLUMN_GRID_EPS:
            continue
        col_h = float(obj.scale) if obj.scale else 0.0
        top_y = float(obj.pos[1]) + col_h
        key = (gx, gy, int(obj.level))
        prev = col_map.get(key)
        if prev is None or top_y > prev:
            col_map[key] = top_y
    return col_map


def _column_blocks_vertex(
    col_map: Dict[Tuple[int, int, int], float],
    vtx: Tuple[int, int],
    level: int,
    min_level: int,
    threshold_y: float,
) -> bool:
    if not col_map:
        return False
    vx, vy = vtx
    for lv in range(level, min_level - 1, -1):
        top_y = col_map.get((vx, vy, lv))
        if top_y is not None and top_y > threshold_y:
            return True
    return False


def _split_segment_unit_steps(a: Tuple[int, int], b: Tuple[int, int]) -> List[Tuple[Tuple[int, int], Tuple[int, int]]]:
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    steps = max(abs(dx), abs(dy))
    if steps <= 1:
        return [(a, b)]
    if not (dx == 0 or dy == 0 or abs(dx) == abs(dy)):
        return [(a, b)]
    sx = dx // steps
    sy = dy // steps
    return [((a[0] + sx * k, a[1] + sy * k), (a[0] + sx * (k + 1), a[1] + sy * (k + 1))) for k in range(steps)]


def _arc_local_transform(arc) -> Tuple[Tuple[float, float], int]:
    p0_x, p0_z = float(arc.pts[0][1]), float(arc.pts[0][0])
    p3_x, p3_z = float(arc.pts[3][1]), float(arc.pts[3][0])
    mid_x = (p0_x + p3_x) * 0.5
    mid_z = (p0_z + p3_z) * 0.5
    c_x, c_z = float(arc.center[1]), float(arc.center[0])
    vx = mid_x - c_x
    vz = mid_z - c_z
    # rot=0: (-1, +1); rot=1 (-90°?): (-1,-1); rot=2: (+1,-1); rot=3: (+1,+1)
    best_rot = 0
    best_dot = -1e9
    for r in range(4):
        ang = r * (math.pi * 0.5)
        tx = -math.cos(ang) - math.sin(ang)
        tz = -math.sin(ang) + math.cos(ang)
        dot = vx * tx + vz * tz
        if dot > best_dot:
            best_dot = dot
            best_rot = r
    return (mid_x, mid_z), best_rot


def stretch_trunk(raw_meshes: list, target_h: float) -> Tuple[list, float]:
    if not raw_meshes:
        return [], 0.0
    non_empty = [v for v, t, _u, _m in raw_meshes if len(v) > 0 and len(t) > 0]
    if not non_empty:
        return [], 0.0
    allp = np.vstack(non_empty)
    lo, hi = float(allp[:, 1].min()), float(allp[:, 1].max())
    h0 = hi - lo
    delta = float(target_h) - h0
    mid = (lo + hi) * 0.5
    out = []
    for verts, tris, uvs, mat_info in raw_meshes:
        v2 = verts.copy()
        if len(v2):
            v2[v2[:, 1] > mid, 1] += delta
        out.append((v2, tris, uvs, mat_info))
    return out, h0


def build_exterior_3d_for_level(
    lot,
    level: int,
    blocked_edges: Optional[Dict[int, Set[EdgeKey]]] = None,
) -> Tuple[Optional[MeshData], Optional[MeshData], Optional[MeshData], Optional[MeshData]]:
    catalogs = getattr(lot, "catalogs", None)
    if catalogs is None:
        return None, None, None, None

    fence_md = MeshData(name=f"Fence_L{level}", level=level, category="fence")
    spandrel_md = MeshData(name=f"Spandrel_L{level}", level=level, category="spandrel")
    gates_md = MeshData(name=f"Gates_L{level}", level=level, category="gates")
    columns_md = MeshData(name=f"Columns_L{level}", level=level, category="columns")

    if blocked_edges is None:
        blocked_edges = build_gate_blocked_edges(lot)
    level_blocked = blocked_edges.get(level, set())
    chord_edges = build_arc_chord_edge_set(lot, level, tags=(2, 3))
    occ_verts = _occupied_wall_vertices(lot, level)
    col_map = _build_column_height_map(lot)
    col_min_lv = min((lv for _x, _y, lv in col_map), default=level)

    gate_verts: Set[Tuple[int, int]] = set()
    for ea, eb in level_blocked:
        gate_verts.add(ea)
        gate_verts.add(eb)

    fence_unit_edges: List[Tuple[Tuple[int, int], Tuple[int, int], int]] = []
    fence_segs = [w for w in getattr(lot, "fences", ()) if w.level == level]
    for seg in fence_segs:
        if catalogs.get_fence(seg.style_inst) is None:
            continue
        for ua, ub in _split_segment_unit_steps(seg.a, seg.b):
            if chord_edges and is_segment_in_edge_set(ua, ub, chord_edges):
                continue
            if _edge_key(ua, ub) in level_blocked:
                continue
            fence_unit_edges.append((ua, ub, seg.style_inst))

    fence_edge_h: Dict[Tuple[Tuple[int, int], Tuple[int, int]], Tuple[float, float]] = {}
    fence_vtx_h: Dict[Tuple[int, int], float] = {}
    for ua, ub, _style_inst in fence_unit_edges:
        ha, hb = _fence_edge_heights(lot, level, ua, ub)
        fence_edge_h[(ua, ub)] = (ha, hb)
        if ua not in fence_vtx_h or ha > fence_vtx_h[ua]:
            fence_vtx_h[ua] = ha
        if ub not in fence_vtx_h or hb > fence_vtx_h[ub]:
            fence_vtx_h[ub] = hb

    fence_col_verts: Set[Tuple[int, int]] = set()
    if col_map:
        for vtx, vh in fence_vtx_h.items():
            if _column_blocks_vertex(col_map, vtx, level, col_min_lv, vh + COLUMN_POST_EPS):
                fence_col_verts.add(vtx)
        for arc in getattr(lot, "arcs", ()):
            if arc.level != level or not arc.styles.get("fence", 0):
                continue
            ah = _block_height_at_edge(lot, level, arc.pts[0], arc.pts[3], is_spandrel=False)
            for ev in (arc.pts[0], arc.pts[3]):
                if _column_blocks_vertex(col_map, ev, level, col_min_lv, ah + COLUMN_POST_EPS):
                    fence_col_verts.add(ev)
    fence_obj_verts = gate_verts | fence_col_verts

    force_post_verts: Set[Tuple[int, int]] = set()
    for ua, ub, style_inst in fence_unit_edges:
        cat = catalogs.get_fence(style_inst)
        if cat is None or cat.post_interval <= 0:
            continue
        pi = cat.post_interval
        ep = _find_block_edge_endpoints(lot, level, ua, ub)
        if ep is None:
            continue
        p0, p1 = ep
        for vtx in (ua, ub):
            d0 = max(abs(vtx[0] - p0[0]), abs(vtx[1] - p0[1]))
            d1 = max(abs(vtx[0] - p1[0]), abs(vtx[1] - p1[1]))
            dist = min(d0, d1)
            if dist != 0 and (pi == 1 or dist % pi == 0):
                force_post_verts.add(vtx)

    f_flag_verts, f_stub_verts = _plan_vertex_flags(
        fence_unit_edges, occ_verts, fence_obj_verts, force_post_verts=force_post_verts
    )
    post_candidates: Dict[Tuple[int, int], Tuple[int, float]] = {}  # pos -> (style_inst, max_h)
    for ua, ub, style_inst in fence_unit_edges:
        cat = catalogs.get_fence(style_inst)
        if cat is None:
            continue
        is_diag = (ua[0] != ub[0] and ua[1] != ub[1])
        flag_a = ua in f_flag_verts
        flag_b = ub in f_flag_verts
        variant = int(flag_a) + int(flag_b)
        pa, pb = (ub, ua) if (variant == 1 and flag_b and not flag_a) else (ua, ub)
        mk, eff_v = cat.lookup_edge_modl(is_diag, variant)
        if eff_v != 0 and mk == cat.lookup_edge_modl(is_diag, 0)[0]:
            pa, pb = ua, ub
        meshes = catalogs.get_best_modl_meshes(mk, variant_hash=cat.mat_variant)
        ha, hb = fence_edge_h[(ua, ub)]
        h_start, h_end = (hb, ha) if pa == ub else (ha, hb)
        if meshes:
            # Blender (X=z_ts4, Y=x_ts4) -> TS4 (x=Y_bl, z=X_bl)
            ox, oz = float(pa[1]), float(pa[0])
            dx, dz = float(pb[1] - pa[1]), float(pb[0] - pa[0])
            _add_ts4_mesh_transformed(
                fence_md, meshes, ("fence", style_inst), (ox, h_start, oz), dx, dz, end_y=h_end
            )

        for vtx, vh in ((ua, ha), (ub, hb)):
            if vtx not in f_stub_verts:
                continue
            prev = post_candidates.get(vtx)
            if prev is None or vh > prev[1]:
                post_candidates[vtx] = (style_inst, vh)

    for vtx, (s_inst, h_m) in post_candidates.items():
        cat = catalogs.get_fence(s_inst)
        if cat is None or cat.post[2] == 0:
            continue
        p_meshes = catalogs.get_best_modl_meshes(cat.post, variant_hash=cat.mat_variant)
        if p_meshes:
            _add_ts4_mesh_transformed(fence_md, p_meshes, ("fence", s_inst), (float(vtx[1]), h_m, float(vtx[0])), 1.0, 0.0)

    sp_unit_edges: List[Tuple[Tuple[int, int], Tuple[int, int], int]] = []
    sp_segs = [w for w in getattr(lot, "spandrels", ()) if w.level == level]
    for seg in sp_segs:
        if catalogs.get_spandrel(seg.style_inst) is None:
            continue
        for ua, ub in _split_segment_unit_steps(seg.a, seg.b):
            if chord_edges and is_segment_in_edge_set(ua, ub, chord_edges):
                continue
            sp_unit_edges.append((ua, ub, seg.style_inst))

    sp_edge_h: Dict[Tuple[Tuple[int, int], Tuple[int, int]], float] = {}
    sp_vtx_h: Dict[Tuple[int, int], float] = {}
    for ua, ub, _style_inst in sp_unit_edges:
        h_m = _block_height_at_edge(lot, level, ua, ub, is_spandrel=True)
        sp_edge_h[(ua, ub)] = h_m
        if ua not in sp_vtx_h or h_m > sp_vtx_h[ua]:
            sp_vtx_h[ua] = h_m
        if ub not in sp_vtx_h or h_m > sp_vtx_h[ub]:
            sp_vtx_h[ub] = h_m
    sp_col_verts: Set[Tuple[int, int]] = set()
    if col_map:
        for vtx, ch_y in sp_vtx_h.items():
            if _column_blocks_vertex(col_map, vtx, level, col_min_lv, ch_y - COLUMN_POST_EPS):
                sp_col_verts.add(vtx)
        for arc in getattr(lot, "arcs", ()):
            if arc.level != level or not arc.styles.get("spandrel", 0):
                continue
            ah = _block_height_at_edge(lot, level, arc.pts[0], arc.pts[3], is_spandrel=True)
            for ev in (arc.pts[0], arc.pts[3]):
                if _column_blocks_vertex(col_map, ev, level, col_min_lv, ah - COLUMN_POST_EPS):
                    sp_col_verts.add(ev)

    s_flag_verts, s_stub_verts = _plan_vertex_flags(sp_unit_edges, occ_verts, sp_col_verts)
    sp_posts: Dict[Tuple[int, int], Tuple[int, float]] = {}
    for ua, ub, style_inst in sp_unit_edges:
        cat = catalogs.get_spandrel(style_inst)
        if cat is None:
            continue
        is_diag = (ua[0] != ub[0] and ua[1] != ub[1])
        flag_a = ua in s_flag_verts
        flag_b = ub in s_flag_verts
        variant = int(flag_a) + int(flag_b)
        pa, pb = (ub, ua) if (variant == 1 and flag_b and not flag_a) else (ua, ub)
        mk, eff_v = cat.lookup_edge_modl(is_diag, variant)
        if eff_v != 0 and mk == cat.lookup_edge_modl(is_diag, 0)[0]:
            pa, pb = ua, ub
        meshes = catalogs.get_best_modl_meshes(mk, variant_hash=cat.mat_variant)
        h_m = sp_edge_h[(ua, ub)]
        if meshes:
            ox, oz = float(pa[1]), float(pa[0])
            dx, dz = float(pb[1] - pa[1]), float(pb[0] - pa[0])
            _add_ts4_mesh_transformed(spandrel_md, meshes, ("spandrel", style_inst), (ox, h_m, oz), dx, dz)
        for vtx in (ua, ub):
            if vtx not in s_stub_verts:
                continue
            prev = sp_posts.get(vtx)
            if prev is None or h_m > prev[1]:
                sp_posts[vtx] = (style_inst, h_m)

    for vtx, (s_inst, h_m) in sp_posts.items():
        cat = catalogs.get_spandrel(s_inst)
        if cat is None or cat.post[2] == 0:
            continue
        p_meshes = catalogs.get_best_modl_meshes(cat.post, variant_hash=cat.mat_variant)
        if p_meshes:
            _add_ts4_mesh_transformed(
                spandrel_md, p_meshes, ("spandrel", s_inst), (float(vtx[1]), h_m, float(vtx[0])), 1.0, 0.0
            )

    seen_arc_f: Set[tuple] = set()
    seen_arc_s: Set[tuple] = set()
    for arc in getattr(lot, "arcs", ()):
        if arc.level != level:
            continue
        r_int = int(round(arc.radius))
        if r_int not in (2, 4, 6):
            continue
        (mid_x, mid_z), rot_idx = _arc_local_transform(arc)
        ang = rot_idx * (math.pi * 0.5)
        dx_a, dz_a = math.cos(ang), math.sin(ang)

        f_inst = arc.styles.get("fence", 0)
        if f_inst:
            akey = (int(round(mid_x * 2)), int(round(mid_z * 2)), f_inst)
            if akey not in seen_arc_f:
                seen_arc_f.add(akey)
                fcat = catalogs.get_fence(f_inst)
                if fcat is not None:
                    has_post_key = fcat.post[2] != 0
                    end1 = (arc.pts[0] in occ_verts) or (arc.pts[0] in f_flag_verts) or (arc.pts[0] in fence_col_verts) or (has_post_key and arc.pts[0] not in fence_obj_verts)
                    end2 = (arc.pts[3] in occ_verts) or (arc.pts[3] in f_flag_verts) or (arc.pts[3] in fence_col_verts) or (has_post_key and arc.pts[3] not in fence_obj_verts)
                    var = 0 if (end1 and end2) else (1 if (not end1 and end2) else (2 if (end1 and not end2) else 3))
                    mk = fcat.lookup_arc_modl(r_int, r_int, var)
                    mk_fb = fcat.lookup_arc_modl(r_int, r_int, 3) if var != 3 else mk
                    a_meshes = catalogs.get_best_modl_meshes(mk, variant_hash=fcat.mat_variant)
                    if a_meshes:
                        h_m = _block_height_at_edge(lot, level, arc.pts[0], arc.pts[3], is_spandrel=False)
                        _add_ts4_mesh_transformed(
                            fence_md, a_meshes, ("fence", f_inst), (mid_x, h_m, mid_z), dx_a, dz_a
                        )
                        if has_post_key and (var != 3 and (mk != mk_fb or var == 0)):
                            p_meshes = catalogs.get_best_modl_meshes(fcat.post, variant_hash=fcat.mat_variant)
                            if p_meshes:
                                for ev in (arc.pts[0], arc.pts[3]):
                                    if ev in occ_verts or ev in fence_obj_verts or ev in post_candidates:
                                        continue
                                    post_candidates[ev] = (f_inst, h_m)
                                    _add_ts4_mesh_transformed(
                                        fence_md, p_meshes, ("fence", f_inst),
                                        (float(ev[1]), h_m, float(ev[0])), 1.0, 0.0
                                    )

        s_inst = arc.styles.get("spandrel", 0)
        if s_inst:
            akey = (int(round(mid_x * 2)), int(round(mid_z * 2)), s_inst)
            if akey not in seen_arc_s:
                seen_arc_s.add(akey)
                scat = catalogs.get_spandrel(s_inst)
                if scat is not None:
                    end1 = (arc.pts[0] in occ_verts) or (arc.pts[0] in sp_col_verts)
                    end2 = (arc.pts[3] in occ_verts) or (arc.pts[3] in sp_col_verts)
                    var = 0 if (end1 and end2) else (1 if (not end1 and end2) else (2 if (end1 and not end2) else 3))
                    mk = scat.lookup_arc_modl(r_int, r_int, var)
                    a_meshes = catalogs.get_best_modl_meshes(mk, variant_hash=scat.mat_variant)
                    if a_meshes:
                        h_m = _block_height_at_edge(lot, level, arc.pts[0], arc.pts[3], is_spandrel=True)
                        _add_ts4_mesh_transformed(
                            spandrel_md, a_meshes, ("spandrel", s_inst), (mid_x, h_m, mid_z), dx_a, dz_a
                        )

    for obj in getattr(lot, "objects", ()):
        if int(obj.level) != level:
            continue
        obj_def = catalogs.get_obj_def(obj.guid)
        if obj_def is None or not obj_def.is_gate:
            continue
        is_diag = _is_diag_quat(obj.quat)
        model_idx = int(obj.model_idx) if (is_diag and len(obj_def.models) > 1) else 0
        mk = obj_def.get_model_key(is_diag, model_idx)
        g_meshes = catalogs.get_best_modl_meshes(mk, variant_hash=obj_def.variant_hash)
        if g_meshes:
            _add_ts4_mesh_quat(
                gates_md,
                g_meshes,
                ("gates", obj.guid),
                (float(obj.pos[0]), float(obj.pos[1]), float(obj.pos[2])),
                obj.quat,
                float(obj.scale) if obj.scale else 1.0,
            )

    for obj in getattr(lot, "objects", ()):
        if int(obj.level) != level:
            continue
        if not catalogs.has_ccol(obj.guid):
            continue
        mk = catalogs.get_column_model_key(obj.guid, int(obj.model_idx))
        obj_def_col = catalogs.get_obj_def(obj.guid)
        col_vh = obj_def_col.variant_hash if obj_def_col is not None else 0
        c_meshes = catalogs.get_best_modl_meshes(mk, variant_hash=col_vh)
        if not c_meshes:
            continue
        target_h = float(obj.scale) if obj.scale else 0.0
        if target_h > 0.0:
            c_meshes, _h0 = stretch_trunk(c_meshes, target_h)
        _add_ts4_mesh_quat(
            columns_md,
            c_meshes,
            ("columns", obj.guid),
            (float(obj.pos[0]), float(obj.pos[1]), float(obj.pos[2])),
            obj.quat,
            1.0,
        )

    return (
        fence_md if not fence_md.is_empty() else None,
        spandrel_md if not spandrel_md.is_empty() else None,
        gates_md if not gates_md.is_empty() else None,
        columns_md if not columns_md.is_empty() else None,
    )
