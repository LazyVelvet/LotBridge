# -*- coding: utf-8 -*-

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Set

from .geom.mesh_data import MeshData
from .inventory import lot_inventory
from . import rules


@dataclass
class Ctx:
    lot: object
    include: Optional[Set[str]]
    levels: List[int]
    inv: Dict[str, int]
    flags: Dict[str, bool] = field(default_factory=dict)
    meshes: List[MeshData] = field(default_factory=list)
    stats: Dict[str, int] = field(default_factory=lambda: defaultdict(int))

    def on(self, key: str) -> bool:
        return self.include is None or key in self.include

    def add(self, cat: str, md: Optional[MeshData]):
        if md is not None and not md.is_empty():
            self.meshes.append(md)
            self.stats[cat] += len(md.faces)


@dataclass
class Module:
    key: str
    label: str
    needs: Callable[[Dict[str, int]], bool]
    build: Callable[[Ctx], None]
    cats: tuple = ()
    locked: bool = False


REGISTRY: List[Module] = []


def module(key, label, needs, cats=(), locked=False):
    def deco(fn):
        REGISTRY.append(Module(key, label, needs, fn, tuple(cats), bool(locked)))
        return fn
    return deco


@module("terrain", "Terrain", lambda i: i["terrain"] or True, cats=("ponds",), locked=True)
def _m_terrain(c: Ctx):
    from .geom.terrain import build_ponds_mesh, build_terrain_grid_mesh, build_terrain_mesh
    cut_floors = c.on("boxes") or c.on("floors")
    c.add("terrain", build_terrain_mesh(c.lot, cut_floors=cut_floors))
    c.add("terrain_grid", build_terrain_grid_mesh(c.lot))
    if c.on("ponds") and c.inv["ponds"]:
        c.add("ponds", build_ponds_mesh(c.lot))


@module(
    "boxes",
    "Boxes (foundations, walls, floors)",
    lambda i: bool(i["walls"] or i["partitions"] or i["floors"] or i["foundation"]),
    cats=("foundation", "platforms", "floors", "ceilings", "walls", "wall_top_caps", "wall_top_caps_open", "partitions"),
)
def _m_boxes(c: Ctx):
    from .geom.boxes import (
        build_floors_and_ceilings,
        build_foundations_and_platforms,
        build_walls_and_partitions,
    )
    use_trims = c.on("trims") or c.on("fnd_trims") or c.on("plat_trims")
    floors_by_lvl = {}
    for lvl in c.levels:
        found_md, plat_md = build_foundations_and_platforms(c.lot, lvl, use_trims=use_trims)
        c.add("foundation", found_md)
        c.add("platforms", plat_md)

        floors_md, ceil_md = build_floors_and_ceilings(c.lot, lvl)
        floors_by_lvl[lvl] = floors_md
        c.add("floors", floors_md)
        c.add("ceilings", ceil_md)

    for lvl in c.levels:
        walls_md, parts_md, top_caps_md, top_caps_open_md = build_walls_and_partitions(
            c.lot,
            lvl,
            cut_openings=c.on("openings"),
            floors_above_md=floors_by_lvl.get(lvl + 1),
        )
        c.add("walls", walls_md)
        c.add("wall_top_caps", top_caps_md)
        c.add("wall_top_caps_open", top_caps_open_md)
        c.add("partitions", parts_md)


@module(
    "trims",
    "Box trims (foundations, platforms, friezes, half walls)",
    lambda i: bool(i["foundation"] or i["floors"] or i["walls"] or i["partitions"] or i["pools"]),
    cats=("fnd_trims", "fnd_stilts", "plat_trims", "friezes", "ext_trims", "hw_trims"),
)
def _m_trims(c: Ctx):
    from .geom.trims import build_all_trims_for_level
    for lvl in c.levels:
        for md in build_all_trims_for_level(c.lot, lvl):
            c.add(md.category, md)


@module(
    "stairs",
    "Stairs, railings & ladders",
    lambda i: bool(i["stairs"]),
    cats=("railings", "ladders"),
)
def _m_stairs(c: Ctx):
    from .geom.stairs import build_stairs_and_ladders
    for lvl in c.levels:
        stairs_md, rails_md, ladders_md = build_stairs_and_ladders(c.lot, lvl)
        c.add("stairs", stairs_md)
        c.add("railings", rails_md)
        c.add("ladders", ladders_md)


@module(
    "pools",
    "Pools & fountains (basins, water, trims)",
    lambda i: bool(i["pools"]),
    cats=("pool_floors", "pool_water", "pool_trims", "fountain_trims"),
)
def _m_pools(c: Ctx):
    from .geom.pools_fountains import (
        build_pool_and_fountain_trims,
        build_pool_fountain_basins,
    )
    for lvl in c.levels:
        p_fl, p_wat = build_pool_fountain_basins(c.lot, lvl)
        c.add("pool_floors", p_fl)
        c.add("pool_water", p_wat)
        p_tr, f_tr = build_pool_and_fountain_trims(c.lot, lvl)
        c.add("pool_trims", p_tr)
        c.add("fountain_trims", f_tr)


@module(
    "roofs",
    "Roofs, gables & eaves",
    lambda i: bool(i["roofs"]),
    cats=("roof_trims", "roof_walls"),
)
def _m_roofs(c: Ctx):
    from .geom.roofs import build_roofs
    by_lvl = build_roofs(c.lot, cut_openings=c.on("openings"))
    for lvl in sorted(by_lvl.keys()):
        roofs_md, trims_md, walls_md = by_lvl[lvl]
        c.add("roofs", roofs_md)
        c.add("roof_trims", trims_md)
        c.add("roof_walls", walls_md)


@module(
    "exterior_3d",
    "Fences, spandrels, gates & columns",
    lambda i: bool(i["fence"] or i["spandrel"] or i["objects"] or i["arcs"]),
    cats=("fence", "spandrel", "gates", "columns"),
)
def _m_exterior_3d(c: Ctx):
    from .geom.exterior_3d import build_exterior_3d_for_level, build_gate_blocked_edges
    blocked = build_gate_blocked_edges(c.lot)
    for lvl in c.levels:
        fence_md, spandrel_md, gates_md, columns_md = build_exterior_3d_for_level(
            c.lot, lvl, blocked_edges=blocked
        )
        c.add("fence", fence_md)
        c.add("spandrel", spandrel_md)
        c.add("gates", gates_md)
        c.add("columns", columns_md)


@module(
    "openings",
    "Windows, doors & arches",
    lambda i: bool(i["objects"]),
    cats=("openings",),
)
def _m_openings(c: Ctx):
    from .geom.openings import build_openings_mesh_for_level
    for lvl in c.levels:
        c.add("openings", build_openings_mesh_for_level(c.lot, lvl))


@module(
    "objects",
    "Objects (furniture, counters, islands, cabinets, bars, decor)",
    lambda i: bool(i["objects"]),
    cats=("objects",),
)
def _m_objects(c: Ctx):
    from .geom.objects import build_objects_meshes_for_level
    for lvl in c.levels:
        for md in build_objects_meshes_for_level(c.lot, lvl):
            c.add("objects", md)


def build_all(
    lot,
    include: Optional[Set[str]] = None,
    progress: Optional[Callable] = None,
    cancel: Optional[Callable[[], bool]] = None,
) -> Ctx:
    levels = sorted(set(range(lot.min_level, lot.max_level + 1)) | {0})
    ctx = Ctx(lot=lot, include=include, levels=levels, inv=lot_inventory(lot))
    rules.prepare(ctx)
    active_mods = [
        m for m in REGISTRY
        if (m.locked or any(ctx.on(k) for k in ((m.key,) + m.cats))) and m.needs(ctx.inv)
    ]
    n = max(1, len(active_mods))
    for i, m in enumerate(active_mods):
        if cancel and cancel():
            raise InterruptedError("Import cancelled by user")
        if progress:
            progress(i / n, f"Geometry: {m.label}")
        m.build(ctx)
    if cancel and cancel():
        raise InterruptedError("Import cancelled by user")
    rules.finalize(ctx)
    if progress:
        progress(1.0, "Geometry ready")
    return ctx
