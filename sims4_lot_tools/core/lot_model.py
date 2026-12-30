# -*- coding: utf-8 -*-

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from ..config import (
    DEFAULT_LEVEL_HEIGHT,
    DEFAULT_WALL_TYPE,
    FOUNTAIN_BODY_H,
    FOUNTAIN_KIND,
    PARTITION_HEIGHT_FALLBACK,
    POOL_KIND,
    POOL_WALL_TYPE,
    REPLACE_WALL_TYPE,
    CURVED_ARC_SEGS_BY_RADIUS,
    ROOF_WALL_TYPE,
)
from ..coords import grid_to_bl_int
from .blueprint import (
    RawLotObject,
    parse_blocks,
    parse_grids,
    parse_lot_header,
    parse_lot_objects_proto,
    parse_outer_blueprint,
    parse_ponds,
    parse_roofs,
    parse_stairs,
    parse_terrain_paint,
    parse_wall_graph,
    parse_wall_materials,
)

CAT_CWAL = 0xD5F0F921
CAT_CTWALL = 0x9151E6BC
CAT_CFLR = 0xB4F762C9
CAT_CFEN = 0x0418FE2A
CAT_CSPN = 0x3F0C529A
CAT_CFND = 0x2FAE983E
CAT_CFRI = 0xA057811C
CAT_CEXT = 0x84C23219
CAT_CHWT = 0xFE33068E
CAT_CPLT = 0x99C07284
CAT_CPTR = 0xA5DFFCF3
CAT_CFTR = 0xE7ADA79D

CUTOUT_FLOOR_INST = 0xE7FC


@dataclass
class WallSegment:
    edge_id: int
    level: int
    layer: int
    a: Tuple[int, int]                 # (X_bl, Y_bl) = (gz, gx)
    b: Tuple[int, int]
    kind: str                          # "wall" | "partition" | "fence" | "spandrel" | "poolwall" | "roofwall" | "replace"
    style_type: int = 0
    style_inst: int = 0
    side_a: int = 0                    # CWAL instance
    side_b: int = 0                    # CWAL instance
    halfwall_trim: int = 0
    height_m: Optional[float] = None


@dataclass
class ArcRun:
    block_id: int
    level: int
    kind: int
    edge_tag: int
    pts: List[Tuple[int, int]]
    center: Tuple[float, float]
    radius: float
    ang0: float
    ang1: float
    styles: Dict[str, int]             # {"wall_a", "wall_b", "fence", "spandrel", "found", "frieze", "ext", "top_trim", "plat"}
    chord_edges: List[Tuple[Tuple[int, int], Tuple[int, int]]] = field(default_factory=list)


@dataclass
class BlockContour:
    pts: List[Tuple[int, int]]
    edge_tags: List[int]
    styles: List[Dict[str, int]]
    arcs: List[ArcRun] = field(default_factory=list)


@dataclass
class BlockModel:
    id: int
    level: int
    kind: int                          # 0=room, 1=fence_chain, 2=fountain, 3=pool
    flags: int
    has_floor: int
    has_ceiling: int
    base_z: float
    floor_offset: float
    contours: List[BlockContour] = field(default_factory=list)

    @property
    def floor_z(self) -> float:
        return self.base_z + self.floor_offset

    @property
    def is_line(self) -> bool:
        return self.kind == 0 and self.has_floor == 0 and self.has_ceiling == 0 and bool(self.contours) and len(self.contours[0].pts) == 2

    @property
    def is_enclosed_room(self) -> bool:
        return self.kind == 0 and self.has_floor == 1 and self.has_ceiling == 1 and bool(self.contours) and len(self.contours[0].pts) >= 3

    def top_z_for_water(self, wall_height: float) -> float:
        if self.kind == FOUNTAIN_KIND:
            return self.base_z + FOUNTAIN_BODY_H
        if self.kind == POOL_KIND:
            return self.base_z + wall_height
        return self.floor_z


@dataclass
class LotModel:
    bp_ver: int
    W: int
    H: int
    min_level: int
    max_level: int
    wall_heights: Dict[int, float]     # {level: height_m}
    above_z_offset: float
    below_z_offset: float

    walls: List[WallSegment] = field(default_factory=list)
    partitions: List[WallSegment] = field(default_factory=list)
    spandrels: List[WallSegment] = field(default_factory=list)
    fences: List[WallSegment] = field(default_factory=list)
    pool_walls: List[WallSegment] = field(default_factory=list)
    roof_walls: List[WallSegment] = field(default_factory=list)
    replace_walls: List[WallSegment] = field(default_factory=list)

    blocks: List[BlockModel] = field(default_factory=list)
    arcs: List[ArcRun] = field(default_factory=list)

    grid_ver: int = 0
    floor_palette: Dict[int, Tuple[int, int, int]] = field(default_factory=dict)
    u16_grids: Dict[str, np.ndarray] = field(default_factory=dict)
    rot_grids: Dict[str, np.ndarray] = field(default_factory=dict)

    heightmap: Optional[np.ndarray] = None      # (W+1, H+1) float32; [gx, gz] -> Blender (X=gz, Y=gx)
    heightmap_raw: Optional[np.ndarray] = None
    terrain_resolved: bool = False
    pond_cutout_q: Optional[np.ndarray] = None
    terrain_paint: Optional[dict] = None        # {"wn", "hn", "layers": [...]}
    ponds: List[dict] = field(default_factory=list)

    roofs: List[dict] = field(default_factory=list)
    stairs: List[dict] = field(default_factory=list)
    ladders: List[dict] = field(default_factory=list)
    objects: List[RawLotObject] = field(default_factory=list)

    raw_chunks_present: Set[int] = field(default_factory=set)
    catalogs: Optional[object] = None

    def wall_height(self, level: int) -> float:
        return self.wall_heights.get(level, DEFAULT_LEVEL_HEIGHT)

    def level_z(self, level: int) -> float:
        if level == 0:
            return 0.0
        if level > 0:
            return sum(self.wall_height(k) for k in range(0, level))
        return -sum(self.wall_height(k) for k in range(level, 0))

    def roof_base_z(self, roof_dict: dict) -> float:
        g = roof_dict["geom"]
        bz = float(g.get("base_z", 1e9))
        if abs(bz) < 1000.0 and math.isfinite(bz):
            return bz
        lvl = int(g["pt_min"][2]) if g.get("pt_min") else 0
        return self.level_z(lvl) + (self.below_z_offset if lvl < 0 else self.above_z_offset)

    def terrain_z_at_bl(self, x_bl: float, y_bl: float) -> float:
        if self.heightmap is None:
            return 0.0
        gx = max(0.0, min(float(self.W), float(y_bl)))
        gz = max(0.0, min(float(self.H), float(x_bl)))
        ix = min(int(math.floor(gx)), self.W - 1)
        iz = min(int(math.floor(gz)), self.H - 1)
        fx = gx - ix
        fz = gz - iz
        hm = self.heightmap
        h00 = float(hm[ix, iz])
        h10 = float(hm[ix + 1, iz])
        h01 = float(hm[ix, iz + 1])
        h11 = float(hm[ix + 1, iz + 1])
        return (h00 * (1.0 - fx) + h10 * fx) * (1.0 - fz) + (h01 * (1.0 - fx) + h11 * fx) * fz

    def terrain_min4_at_bl(self, x_bl: float, y_bl: float, r: float = 0.15) -> float:
        return min(
            self.terrain_z_at_bl(x_bl - r, y_bl - r),
            self.terrain_z_at_bl(x_bl + r, y_bl - r),
            self.terrain_z_at_bl(x_bl - r, y_bl + r),
            self.terrain_z_at_bl(x_bl + r, y_bl + r),
        )

    def room_blocks(self) -> List[BlockModel]:
        return [b for b in self.blocks if b.kind == 0]

    def pool_fountain_blocks(self) -> List[BlockModel]:
        return [b for b in self.blocks if b.kind in (FOUNTAIN_KIND, POOL_KIND)]

    def fence_chain_blocks(self) -> List[BlockModel]:
        return [b for b in self.blocks if b.kind == 1]

    def e7fc_palette_indices(self) -> Set[int]:
        return {idx for idx, k in self.floor_palette.items() if k[0] == CAT_CFLR and k[2] == CUTOUT_FLOOR_INST}

    def all_levels(self) -> List[int]:
        lvls = set()
        for w in (self.walls + self.partitions + self.spandrels + self.fences + self.pool_walls):
            lvls.add(w.level)
        for b in self.blocks:
            lvls.add(b.level)
        for r in self.roofs:
            pm = r["geom"].get("pt_min")
            if pm:
                lvls.add(int(pm[2]))
        for s in (self.stairs + self.ladders):
            lvls.add(int(s["top_lvl"]))
        for o in self.objects:
            lvls.add(int(o.level))
        if not lvls:
            lvls.add(0)
        return sorted(lvls)


def _decode_edge_styles(styles9: List[int], pal_entries: Dict[int, Tuple[int, int, int]]) -> Dict[str, int]:
    def get_inst(slot_i: int) -> int:
        idx = styles9[slot_i] if slot_i < len(styles9) else 0
        if idx and idx in pal_entries:
            return pal_entries[idx][2]
        return 0

    return {
        "wall_a": get_inst(0),
        "wall_b": get_inst(1),
        "fence": get_inst(2),
        "spandrel": get_inst(3),
        "found": get_inst(4),
        "frieze": get_inst(5),
        "ext": get_inst(6),
        "top_trim": get_inst(7),   # CHWT (kind=0) | CFTR (kind=2) | CPTR (kind=3)
        "plat": get_inst(8),
    }


def _extract_arcs_from_contour(blk_id: int, level: int, kind: int, pts: List[Tuple[int, int]],
                               tags: List[int], styles_list: List[Dict[str, int]]) -> List[ArcRun]:
    n = len(pts)
    if n < 3:
        return []
    arcs: List[ArcRun] = []
    used = [False] * n
    for mid in range(n):
        if used[mid] or tags[mid] not in (2, 3):
            continue
        e0 = (mid - 1) % n
        e2 = (mid + 1) % n
        if used[e0] or used[e2]:
            continue
        if tags[e0] != tags[mid] or tags[e2] != tags[mid]:
            continue
        p0 = pts[e0]
        p1 = pts[mid]
        p2 = pts[e2]
        p3 = pts[(e2 + 1) % n]
        d0 = (p1[0] - p0[0], p1[1] - p0[1])
        d1 = (p2[0] - p1[0], p2[1] - p1[1])
        d2 = (p3[0] - p2[0], p3[1] - p2[1])
        k = abs(d1[0])
        if k == 0 or abs(d1[1]) != k:
            continue
        if d0[0] * d2[0] + d0[1] * d2[1] != 0:
            continue
        if max(abs(d0[0]), abs(d0[1])) != k or max(abs(d2[0]), abs(d2[1])) != k:
            continue
        if (d0[0] != 0 and d0[1] != 0) or (d2[0] != 0 and d2[1] != 0):
            continue
        c01 = d0[0] * d1[1] - d0[1] * d1[0]
        c12 = d1[0] * d2[1] - d1[1] * d2[0]
        if c01 == 0 or c12 == 0 or (c01 > 0) != (c12 > 0):
            continue
        cx = float(p0[0] + 2 * d2[0])
        cy = float(p0[1] + 2 * d2[1])
        rad = math.hypot(p0[0] - cx, p0[1] - cy)
        rad_key = int(round(rad))
        if rad_key in CURVED_ARC_SEGS_BY_RADIUS and abs(rad - rad_key) <= 1e-4:
            a0 = math.atan2(p0[1] - cy, p0[0] - cx)
            a1 = math.atan2(p3[1] - cy, p3[0] - cx)
            da = (a1 - a0 + math.pi) % (2.0 * math.pi) - math.pi
            a1 = a0 + da
            chords = [(p0, p1), (p1, p2), (p2, p3)]
            arcs.append(ArcRun(
                block_id=blk_id, level=level, kind=kind, edge_tag=tags[mid],
                pts=[p0, p1, p2, p3], center=(cx, cy), radius=rad_key,
                ang0=a0, ang1=a1, styles=styles_list[e0], chord_edges=chords,
            ))
            used[e0] = used[mid] = used[e2] = True
    return arcs


def parse_lot_model(
    dec_bytes: bytes,
    wall_height_lookup: Optional[Dict[int, float]] = None,
    catalogs: Optional[object] = None,
) -> LotModel:
    bp_ver, proto_bytes, chunks = parse_outer_blueprint(dec_bytes)
    objects = parse_lot_objects_proto(proto_bytes)

    lot_hdr = parse_lot_header(chunks[0x2081B4E6]) if 0x2081B4E6 in chunks else {
        "lot_ver": 9, "min_level": 0, "max_level": 0, "num_levels": 1,
        "wall_heights": [DEFAULT_LEVEL_HEIGHT], "above_z_offset": 0.0, "below_z_offset": 0.0,
    }
    min_level = lot_hdr["min_level"]
    max_level = lot_hdr["max_level"]
    wall_heights = {min_level + i: float(h) for i, h in enumerate(lot_hdr["wall_heights"])}

    grids = parse_grids(chunks, min_level)
    W = int(grids.get("W", 20))
    H = int(grids.get("H", 15))

    raw_blocks = parse_blocks(chunks[0x908C01C8]) if 0x908C01C8 in chunks else []
    blocks: List[BlockModel] = []
    all_arcs: List[ArcRun] = []
    pool_contour_edge_keys: Set[Tuple[int, Tuple[int, int], Tuple[int, int]]] = set()

    for rb in raw_blocks:
        pal_entries = rb["palette"]["entries"]
        contours: List[BlockContour] = []
        for rc in rb["contours"]:
            pts_bl = [grid_to_bl_int(gx, gz) for (gx, gz) in rc["pts"]]
            tags = [e[0] for e in rc["edges"]]
            styles_list = [_decode_edge_styles(e[1], pal_entries) for e in rc["edges"]]
            arcs = _extract_arcs_from_contour(rb["id"], rb["level"], rb["kind"], pts_bl, tags, styles_list)
            all_arcs.extend(arcs)
            contours.append(BlockContour(pts=pts_bl, edge_tags=tags, styles=styles_list, arcs=arcs))
            if rb["kind"] in (FOUNTAIN_KIND, POOL_KIND):
                n = len(pts_bl)
                for i in range(n):
                    p0, p1 = pts_bl[i], pts_bl[(i + 1) % n]
                    ek = (rb["level"], p0, p1) if p0 < p1 else (rb["level"], p1, p0)
                    pool_contour_edge_keys.add(ek)
        blocks.append(BlockModel(
            id=rb["id"], level=rb["level"], kind=rb["kind"], flags=rb["flags"],
            has_floor=rb["has_floor"], has_ceiling=rb["has_ceiling"],
            base_z=float(rb["base_z"]), floor_offset=float(rb["floor_offset"]),
            contours=contours,
        ))

    wg = parse_wall_graph(chunks[0x7B36E0D3], lot_hdr["lot_ver"]) if 0x7B36E0D3 in chunks else {"wall_ver": 9, "layers": []}
    wm = parse_wall_materials(chunks[0x69C99784], wg["wall_ver"]) if 0x69C99784 in chunks else {
        "wall_sides": {}, "side_palette": {"entries": {}}, "style_map1": None, "style_map2": None,
    }
    side_pal = wm["side_palette"]["entries"]
    sm1 = wm["style_map1"]
    sm1_pal = sm1["palette"]["entries"] if sm1 else {}
    sm1_edges = sm1["edges"] if sm1 else {}
    sm2 = wm["style_map2"]
    sm2_pal = sm2["palette"]["entries"] if sm2 else {}
    sm2_edges = sm2["edges"] if sm2 else {}

    hw_map = dict(PARTITION_HEIGHT_FALLBACK)
    if wall_height_lookup:
        hw_map.update(wall_height_lookup)

    walls: List[WallSegment] = []
    partitions: List[WallSegment] = []
    spandrels: List[WallSegment] = []
    fences: List[WallSegment] = []
    pool_walls: List[WallSegment] = []
    roof_walls: List[WallSegment] = []
    replace_walls: List[WallSegment] = []

    seen_fence_keys: Set[Tuple[int, Tuple[int, int], Tuple[int, int]]] = set()
    seen_spandrel_keys: Set[Tuple[int, Tuple[int, int], Tuple[int, int]]] = set()

    for layer_idx, lyr in enumerate(wg["layers"]):
        verts = lyr["verts"]
        for eid, (v0_id, v1_id) in lyr["edges"].items():
            if v0_id not in verts or v1_id not in verts:
                continue
            x0, z0, lvl0 = verts[v0_id]
            x1, z1, _lvl1 = verts[v1_id]
            a_bl = grid_to_bl_int(x0, z0)
            b_bl = grid_to_bl_int(x1, z1)
            if a_bl == b_bl:
                continue

            sa_inst = sb_inst = 0
            if eid in wm["wall_sides"]:
                ia, ib = wm["wall_sides"][eid]
                if ia and ia in side_pal:
                    sa_inst = side_pal[ia][2]
                if ib and ib in side_pal:
                    sb_inst = side_pal[ib][2]

            st_type = st_inst = 0
            if eid in sm1_edges:
                pidx = sm1_edges[eid]
                if pidx in sm1_pal:
                    st_type, _g, st_inst = sm1_pal[pidx]

            hwt_inst = 0
            if eid in sm2_edges:
                pidx2 = sm2_edges[eid]
                if pidx2 in sm2_pal and sm2_pal[pidx2][0] == CAT_CHWT:
                    hwt_inst = sm2_pal[pidx2][2]

            undir_key = (lvl0, a_bl, b_bl) if a_bl < b_bl else (lvl0, b_bl, a_bl)

            if layer_idx == 1 or st_type == CAT_CSPN:
                if undir_key not in seen_spandrel_keys:
                    seen_spandrel_keys.add(undir_key)
                    spandrels.append(WallSegment(eid, lvl0, layer_idx, a_bl, b_bl, "spandrel", st_type, st_inst))
            elif layer_idx == 2 or st_type == CAT_CFEN:
                if undir_key not in seen_fence_keys:
                    seen_fence_keys.add(undir_key)
                    fences.append(WallSegment(eid, lvl0, layer_idx, a_bl, b_bl, "fence", st_type, st_inst))
            elif layer_idx == 0:
                if st_inst == ROOF_WALL_TYPE:
                    roof_walls.append(WallSegment(eid, lvl0, 0, a_bl, b_bl, "roofwall", st_type, st_inst, sa_inst, sb_inst))
                elif st_inst == REPLACE_WALL_TYPE:
                    replace_walls.append(WallSegment(eid, lvl0, 0, a_bl, b_bl, "replace", st_type, st_inst))
                elif st_inst == POOL_WALL_TYPE or undir_key in pool_contour_edge_keys:
                    pool_walls.append(WallSegment(eid, lvl0, 0, a_bl, b_bl, "poolwall", st_type, st_inst, sa_inst, sb_inst))
                elif st_type == CAT_CTWALL and st_inst and st_inst != DEFAULT_WALL_TYPE:
                    part_h = catalogs.get_partition_height(st_inst) if catalogs is not None else None
                    if part_h is None:
                        part_h = hw_map.get(st_inst)
                    if part_h is not None:
                        partitions.append(WallSegment(
                            eid, lvl0, 0, a_bl, b_bl, "partition", st_type, st_inst,
                            sa_inst, sb_inst, hwt_inst, height_m=part_h,
                        ))
                    else:
                        walls.append(WallSegment(eid, lvl0, 0, a_bl, b_bl, "wall", st_type, st_inst, sa_inst, sb_inst))
                else:
                    walls.append(WallSegment(eid, lvl0, 0, a_bl, b_bl, "wall", st_type, st_inst, sa_inst, sb_inst))

    roofs = parse_roofs(chunks[0xC3D98B48]) if 0xC3D98B48 in chunks else []
    stairs_data = parse_stairs(chunks[0x0B188259]) if 0x0B188259 in chunks else {"stairs": [], "ladders": []}
    tpaint = parse_terrain_paint(chunks[0x2D173F89]) if 0x2D173F89 in chunks else None
    ponds = parse_ponds(chunks[0x826C8B59]) if 0x826C8B59 in chunks else []

    terr = grids.get("terrain", {})
    lot = LotModel(
        bp_ver=bp_ver, W=W, H=H,
        min_level=min_level, max_level=max_level,
        wall_heights=wall_heights,
        above_z_offset=float(lot_hdr["above_z_offset"]), below_z_offset=float(lot_hdr["below_z_offset"]),
        walls=walls, partitions=partitions, spandrels=spandrels, fences=fences,
        pool_walls=pool_walls, roof_walls=roof_walls, replace_walls=replace_walls,
        blocks=blocks, arcs=all_arcs,
        grid_ver=int(grids.get("grid_ver", 0)),
        floor_palette=grids.get("palette", {}).get("entries", {}),
        u16_grids=grids.get("u16_grids", {}),
        rot_grids=grids.get("rot_grids", {}),
        heightmap=terr.get("heightmap"),
        pond_cutout_q=terr.get("pond_cutout_q"),
        terrain_paint=tpaint,
        ponds=ponds,
        roofs=roofs,
        stairs=stairs_data["stairs"],
        ladders=stairs_data["ladders"],
        objects=objects,
        raw_chunks_present=set(chunks.keys()),
        catalogs=catalogs,
    )
    if lot.heightmap is not None:
        from ..geom.terrain import resolve_terrain_heights
        lot.heightmap_raw = lot.heightmap.copy()
        lot.heightmap = resolve_terrain_heights(lot, lot.heightmap.astype(np.float64)).astype(np.float32)
        lot.terrain_resolved = True
    return lot
