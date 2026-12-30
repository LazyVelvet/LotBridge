# -*- coding: utf-8 -*-

import os
import time
import traceback
from typing import Dict, List, Optional, Set

import bpy
import numpy as np

from . import rules
from .config import DEFAULT_MAX_CC_TEXTURE_SIZE, PROP_LABELS, PROP_LEVELS, WELD_LEVEL0
from .core.blueprint import load_blueprint_file
from .core.catalogs import get_catalog_cache
from .core.lot_model import parse_lot_model
from .core.pkg_reader import (
    LayeredPackageStore,
    get_mods_package_store,
    get_package_store,
)
from .geom.mesh_data import MeshData
from .inventory import inventory_text, lot_inventory
from .materials import MaterialManager
from .pipeline import Ctx, REGISTRY
from .prefs import (
    cache_path,
    dds_cache_dir,
    dds_mods_cache_dir,
    game_root,
    max_cc_texture_size as prefs_max_cc_texture_size,
    mods_cache_path,
    mods_root as prefs_mods_root,
    use_mods as prefs_use_mods,
)
from .scene import (
    clear_parser_data,
    create_lot_grid,
    ensure_lot_title,
    get_lot_collection,
    mark_ours,
    new_storey_collection,
    redraw_all,
    set_active_lot,
    sync_grid_panel,
    sync_wall_top_caps,
)

TAG_CAT = "sims4_cat"
_RUN = {"active": False, "kind": "", "frac": 0.0, "text": "", "t0": 0.0}


def _popup(kind: str, message: str):
    if bpy.app.background:
        return
    icon = {'ERROR': 'ERROR', 'WARNING': 'ERROR', 'INFO': 'INFO'}.get(kind, 'INFO')
    title = {'ERROR': 'Sims 4 Error', 'WARNING': 'Sims 4 Warning', 'INFO': 'Sims 4'}.get(kind, 'Sims 4')

    def _draw(self, _ctx):
        self.layout.label(text=message)

    try:
        bpy.context.window_manager.popup_menu(_draw, title=title, icon=icon)
    except Exception:
        pass


def _create_blender_mesh_object(md: MeshData, base: str, col, mat_mgr: MaterialManager, lot=None) -> Optional[bpy.types.Object]:
    if md.is_empty():
        return None
    obj_name = f"{base}_{md.name}"
    me = bpy.data.meshes.new(name=f"{obj_name}_mesh")
    mark_ours(me)

    if md.edges and not md.faces:
        me.from_pydata(md.verts, md.edges, [])
        me.update()
        obj = bpy.data.objects.new(name=obj_name, object_data=me)
        obj[TAG_CAT] = md.category
        obj["sims4_terrain_grid"] = 1
        obj.color = (1.0, 1.0, 1.0, 0.85)
        col.objects.link(obj)
        show = bool(getattr(bpy.context.scene, "sims4_show_terrain_grid", True))
        obj.hide_set(not show)
        obj.hide_viewport = not show
        return obj

    if md.np_verts is not None and md.np_tris is not None:
        n_verts = len(md.np_verts)
        n_tris = len(md.np_tris)
        n_loops = n_tris * 3

        me.vertices.add(n_verts)
        me.vertices.foreach_set("co", md.np_verts.ravel())

        me.loops.add(n_loops)
        me.loops.foreach_set("vertex_index", md.np_tris.ravel())

        me.polygons.add(n_tris)
        me.polygons.foreach_set("loop_start", np.arange(0, n_loops, 3, dtype=np.int32))
        me.polygons.foreach_set("loop_total", np.full(n_tris, 3, dtype=np.int32))

        has_vcol = md.np_colors is not None and md.np_colors.size == n_loops * 4
        for mk in md.np_palette:
            if md.category == "terrain" and lot is not None and mk == ("terrain",):
                me.materials.append(mat_mgr.get_terrain_material(lot))
            else:
                me.materials.append(mat_mgr.get_material(mk, has_vcol=has_vcol))
        if md.np_mat_indices is not None and len(md.np_mat_indices) == n_tris:
            me.polygons.foreach_set("material_index", md.np_mat_indices)

        if md.smooth:
            me.polygons.foreach_set("use_smooth", np.ones(n_tris, dtype=bool))

        if md.np_uvs is not None and md.np_uvs.size == n_loops * 2:
            uv_layer = me.uv_layers.new(name="UVMap")
            uv_layer.data.foreach_set("uv", md.np_uvs.ravel())

        if md.np_cutout_uvs is not None and md.np_cutout_uvs.size == n_loops * 2:
            cuv_layer = me.uv_layers.new(name="CutoutUV")
            cuv_layer.data.foreach_set("uv", md.np_cutout_uvs.ravel())

        if has_vcol:
            col_attr = me.color_attributes.new(name="Color0", type='FLOAT_COLOR', domain='CORNER')
            col_attr.data.foreach_set("color", md.np_colors.ravel())

        me.update(calc_edges=True)
    else:
        me.from_pydata(md.verts, [], md.faces)

        flat_col = None
        if md.colors and len(md.colors) == len(md.faces):
            n_loops = len(me.loops)
            try:
                cand = np.asarray(md.colors, dtype=np.float32).reshape(-1)
            except ValueError:
                cand = np.fromiter(
                    (c for face_col in md.colors for rgba in face_col for c in rgba),
                    dtype=np.float32,
                    count=n_loops * 4,
                )
            if len(cand) == n_loops * 4:
                flat_col = cand
        has_vcol = flat_col is not None

        slot_map: Dict[tuple, int] = {}
        mat_indices = np.empty(len(md.faces), dtype=np.int32)
        for fi, mk in enumerate(md.mat_keys):
            idx = slot_map.get(mk)
            if idx is None:
                idx = len(slot_map)
                slot_map[mk] = idx
                if md.category == "terrain" and lot is not None and mk == ("terrain",):
                    me.materials.append(mat_mgr.get_terrain_material(lot))
                else:
                    me.materials.append(mat_mgr.get_material(mk, has_vcol=has_vcol))
            mat_indices[fi] = idx
        me.polygons.foreach_set("material_index", mat_indices)

        if md.smooth:
            me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), dtype=bool))

        if md.uvs and len(md.uvs) == len(md.faces):
            n_loops = len(me.loops)
            try:
                flat_uv = np.asarray(md.uvs, dtype=np.float32).reshape(-1)
            except ValueError:
                flat_uv = np.fromiter(
                    (c for face_uv in md.uvs for uv in face_uv for c in uv),
                    dtype=np.float32,
                    count=n_loops * 2,
                )
            if len(flat_uv) == n_loops * 2:
                uv_layer = me.uv_layers.new(name="UVMap")
                uv_layer.data.foreach_set("uv", flat_uv)

        if md.cutout_uvs and len(md.cutout_uvs) == len(md.faces):
            n_loops = len(me.loops)
            try:
                flat_cuv = np.asarray(md.cutout_uvs, dtype=np.float32).reshape(-1)
            except ValueError:
                flat_cuv = np.fromiter(
                    (c for face_uv in md.cutout_uvs for uv in face_uv for c in uv),
                    dtype=np.float32,
                    count=n_loops * 2,
                )
            if len(flat_cuv) == n_loops * 2:
                cuv_layer = me.uv_layers.new(name="CutoutUV")
                cuv_layer.data.foreach_set("uv", flat_cuv)

        if md.atlas_uvs and len(md.atlas_uvs) == len(md.faces):
            n_loops = len(me.loops)
            try:
                flat_auv = np.asarray(md.atlas_uvs, dtype=np.float32).reshape(-1)
            except ValueError:
                flat_auv = np.fromiter(
                    (c for face_uv in md.atlas_uvs for uv in face_uv for c in uv),
                    dtype=np.float32,
                    count=n_loops * 2,
                )
            if len(flat_auv) == n_loops * 2:
                auv_layer = me.uv_layers.new(name="UVAtlas")
                auv_layer.data.foreach_set("uv", flat_auv)

        if flat_col is not None:
            col_attr = me.color_attributes.new(name="Color0", type='FLOAT_COLOR', domain='CORNER')
            col_attr.data.foreach_set("color", flat_col)

        me.update()
    obj = bpy.data.objects.new(name=obj_name, object_data=me)
    obj[TAG_CAT] = md.category
    if md.category in ("wall_top_caps", "wall_top_caps_open"):
        obj["sims4_level"] = int(md.level)
    col.objects.link(obj)
    if md.category == "ceilings":
        show = bool(getattr(bpy.context.scene, "sims4_show_ceilings", True))
        try:
            obj.hide_set(not show)
        except RuntimeError:
            pass
        obj.hide_viewport = not show
    return obj


def _merge_l0_if_needed(meshes: List[MeshData], include: Optional[Set[str]]) -> List[MeshData]:
    if not (WELD_LEVEL0 and include is None):
        return meshes
    l0_parts = [md for md in meshes if md.level == 0 and md.category in ("walls", "floors", "foundation")]
    if len(l0_parts) <= 1:
        return meshes
    union_cat = ",".join(sorted({md.category for md in l0_parts}))
    merged_l0 = MeshData(name="L0_body", level=0, category=union_cat)
    for md in l0_parts:
        merged_l0.extend(md)
    l0_set = set(id(m) for m in l0_parts)
    out = [md for md in meshes if id(md) not in l0_set]
    out.append(merged_l0)
    return out


def _cc_summary_suffix(info: dict) -> str:
    tex = info.get("tex") or {}
    parts = []
    if info.get("mods_active"):
        cc_loaded = int(tex.get("cc_tex_loaded", 0) or 0)
        cc_down = int(tex.get("cc_tex_downscaled", 0) or 0)
        cc_npot = int(tex.get("cc_npot_tex", 0) or 0)
        cc_txt = f"CC: {cc_loaded} tex"
        extra = []
        if cc_down:
            extra.append(f"{cc_down} downscaled")
        if cc_npot:
            extra.append(f"{cc_npot} NPOT")
        if extra:
            cc_txt += f" ({', '.join(extra)})"
        parts.append(cc_txt)
    elif info.get("mods_warning"):
        parts.append(info["mods_warning"])
    bad_dst = int(tex.get("unsupported_dst", 0) or 0)
    if bad_dst:
        parts.append(f"{bad_dst} unsupported DDS")
    obj_missing = int(info.get("objects_missing", 0) or 0)
    obj_failed = int(info.get("objects_failed", 0) or 0)
    obj_skipped = obj_missing + obj_failed
    if obj_skipped:
        details = []
        if obj_missing:
            details.append(f"{obj_missing} missing")
        if obj_failed:
            details.append(f"{obj_failed} error")
        parts.append(f"{obj_skipped} obj skipped ({', '.join(details)})")
    return (" | " + ", ".join(parts)) if parts else ""


def iter_import_blueprint(
    filepath: str,
    include: Optional[Set[str]],
    db_path: str,
    g_root: str,
    use_mods: bool = False,
    mods_db_path: str = "",
    m_root: str = "",
    max_cc_texture_size: int = DEFAULT_MAX_CC_TEXTURE_SIZE,
):
    t_all0 = time.perf_counter()
    base = os.path.splitext(os.path.basename(filepath))[0]

    yield (0.04, "Reading .blueprint...")
    base_store = get_package_store(db_path=db_path, game_root=g_root)
    mods_active = False
    mods_warning = ""
    if use_mods:
        if m_root and not os.path.isdir(m_root):
            store = base_store
            mods_warning = "Mods folder not found"
        elif mods_db_path and os.path.isfile(mods_db_path):
            mods_store = get_mods_package_store(db_path=mods_db_path, mods_root=m_root)
            if mods_store.ready:
                store = LayeredPackageStore(base_store, mods_store)
                mods_active = True
            else:
                store = base_store
                mods_warning = "Mods index unavailable"
        else:
            store = base_store
            mods_warning = "Mods index missing"
    else:
        store = base_store

    catalogs = get_catalog_cache(store)
    no_cache = not base_store.ready

    lot_col = None
    storeys: Dict[int, bpy.types.Collection] = {}
    created_count = 0
    meta_finalized = False
    mat_mgr: Optional[MaterialManager] = None

    def level_col(lv: int):
        if lv not in storeys:
            storeys[lv] = new_storey_collection(lot_col, str(lv))
        return storeys[lv]

    def finalize_lot_meta():
        nonlocal meta_finalized
        if meta_finalized or lot_col is None:
            return
        meta_finalized = True
        for lv, col in list(storeys.items()):
            if len(col.objects) == 0 and len(col.children) == 0:
                if len(storeys) == 1 and lv == 0:
                    continue
                try:
                    lot_col.children.unlink(col)
                    if col.users == 0:
                        bpy.data.collections.remove(col)
                except Exception:
                    pass
                del storeys[lv]
        if not storeys:
            level_col(0)
        by_label = {str(lv): col.name for lv, col in storeys.items()}
        order = sorted(by_label, key=int)
        lot_col[PROP_LEVELS] = [by_label[k] for k in order]
        lot_col[PROP_LABELS] = order
        ensure_lot_title(bpy.context, base)
        set_active_lot(bpy.context, base)
        sync_wall_top_caps(bpy.context, lot_col)

    try:
        t_p0 = time.perf_counter()
        raw_data, _inner_name, _tray_size = load_blueprint_file(filepath)
        clear_parser_data(base_name=base)

        yield (0.12, "Parsing lot model...")
        lot = parse_lot_model(raw_data, catalogs=catalogs)
        if catalogs is not None:
            catalogs.prefetch_lot(lot)
        t_parse = time.perf_counter() - t_p0

        lot_col = get_lot_collection(base)
        try:
            thick = float(bpy.context.scene.sims4_grid_props.frame_thickness)
        except Exception:
            thick = 0.25
        try:
            create_lot_grid(lot_col, base, (lot.W, lot.H), thick)
            sync_grid_panel((lot.W, lot.H), base)
        except Exception:
            pass

        levels = sorted(set(range(lot.min_level, lot.max_level + 1)) | {0})
        for lv in levels:
            level_col(lv)

        ctx = Ctx(lot=lot, include=include, levels=levels, inv=lot_inventory(lot))
        rules.prepare(ctx)
        print("[sims4] inventory:", inventory_text(ctx.inv))
        mat_mgr = MaterialManager(
            base,
            store=store,
            dds_dir=dds_cache_dir(),
            dds_mods_dir=dds_mods_cache_dir() if mods_active else "",
            max_cc_texture_size=max_cc_texture_size,
        )

        def emit_meshes(mds: List[MeshData]):
            nonlocal created_count
            warm_dds_keys = []
            for md in mds:
                if md is None or md.is_empty():
                    continue
                if md.np_palette:
                    warm_dds_keys.extend(md.np_palette)
                elif md.mat_keys:
                    warm_dds_keys.extend(set(md.mat_keys))
            if warm_dds_keys:
                mat_mgr.warm_dds_batch(warm_dds_keys)
            for md in mds:
                if md is None or md.is_empty():
                    continue
                target_col = lot_col if md.category in ("terrain", "terrain_grid", "ponds") else level_col(md.level)
                if _create_blender_mesh_object(md, base, target_col, mat_mgr, lot=lot) is not None:
                    created_count += 1

        sink_cutouts = None
        obj_level_counts: Dict[int, int] = {}
        for o in getattr(lot, "objects", ()):
            lv_o = int(o.level)
            obj_level_counts[lv_o] = obj_level_counts.get(lv_o, 0) + 1

        steps = []
        for m in REGISTRY:
            keys = (m.key,) + m.cats
            if not m.locked and not any(ctx.on(k) for k in keys):
                continue
            if not m.needs(ctx.inv):
                continue
            if m.key == "terrain":
                steps.append(("terrain", "Terrain & Water", None))
            elif m.key == "boxes":
                for lv in levels:
                    steps.append(("boxes_lvl", f"Boxes (level {lv})", lv))
            elif m.key == "trims":
                for lv in levels:
                    steps.append(("trims_lvl", f"Box trims (level {lv})", lv))
            elif m.key == "stairs":
                steps.append(("stairs", "Stairs, Railings & Ladders", None))
            elif m.key == "roofs":
                steps.append(("roofs", "Roofs, Gables & Eaves", None))
            elif m.key == "objects":
                for lv in levels:
                    if obj_level_counts.get(lv, 0) > 0:
                        steps.append(("objects_lvl", f"Objects L{lv}: 0 / {obj_level_counts[lv]}", lv))
            else:
                steps.append(("generic", m.label, m))

        obj_stats = {"missing": 0, "failed": 0}
        n_steps = max(1, len(steps))
        for si, (kind, label, arg) in enumerate(steps):
            frac = 0.18 + 0.76 * (si / n_steps)
            frac_next = 0.18 + 0.76 * ((si + 1) / n_steps)
            if kind != "objects_lvl":
                yield (frac, label)

            if kind == "terrain":
                from .geom.terrain import build_ponds_mesh, build_terrain_grid_mesh, build_terrain_mesh
                cut_floors = ctx.on("boxes") or ctx.on("floors")
                batch = [build_terrain_mesh(lot, cut_floors=cut_floors), build_terrain_grid_mesh(lot)]
                if ctx.on("ponds") and ctx.inv["ponds"]:
                    batch.append(build_ponds_mesh(lot))
                emit_meshes(batch)

            elif kind == "boxes_lvl":
                from .geom.boxes import (
                    build_floors_and_ceilings,
                    build_foundations_and_platforms,
                    build_walls_and_partitions,
                )
                lv = arg
                use_trims = ctx.on("trims") or ctx.on("fnd_trims") or ctx.on("plat_trims")
                found_md, plat_md = build_foundations_and_platforms(lot, lv, use_trims=use_trims)
                floors_md, ceil_md = build_floors_and_ceilings(lot, lv)
                walls_md, parts_md, top_caps_md, top_caps_open_md = build_walls_and_partitions(lot, lv, cut_openings=ctx.on("openings"))
                batch = [
                    md for md in (found_md, plat_md, floors_md, ceil_md, walls_md, top_caps_md, top_caps_open_md, parts_md)
                    if md and not md.is_empty()
                ]
                if lv == 0:
                    batch = _merge_l0_if_needed(batch, include)
                emit_meshes(batch)

            elif kind == "trims_lvl":
                from .geom.trims import build_all_trims_for_level
                emit_meshes(build_all_trims_for_level(lot, arg))

            elif kind == "stairs":
                from .geom.stairs import build_stairs_and_ladders
                batch = []
                for lv in levels:
                    s_md, r_md, l_md = build_stairs_and_ladders(lot, lv)
                    batch.extend([s_md, r_md, l_md])
                emit_meshes(batch)

            elif kind == "roofs":
                from .geom.roofs import build_roofs
                by_lvl = build_roofs(lot, cut_openings=ctx.on("openings"))
                batch = []
                for lv in sorted(by_lvl.keys()):
                    rf_md, tr_md, rw_md = by_lvl[lv]
                    batch.extend([rf_md, tr_md, rw_md])
                emit_meshes(batch)

            elif kind == "objects_lvl":
                from .geom.objects import collect_sink_cutouts, iter_objects_meshes_for_level
                lv = arg
                if sink_cutouts is None:
                    sink_cutouts = collect_sink_cutouts(lot, catalogs)
                mds_obj: List[MeshData] = []
                obj_total = obj_level_counts.get(lv, 0)
                for ev in iter_objects_meshes_for_level(
                    lot, lv, cutouts=sink_cutouts, chunk_time=0.14, chunk_max=64, stats=obj_stats
                ):
                    if ev[0] == "PROG":
                        done_n, tot_n = ev[1], ev[2]
                        sub_f = frac + (frac_next - frac) * 0.72 * (done_n / max(1, tot_n))
                        yield (sub_f, f"Objects L{lv}: {done_n} / {tot_n}")
                    elif ev[0] == "DONE":
                        mds_obj = ev[1]
                if mds_obj:
                    warm_keys = []
                    seen_warm = set()
                    for md in mds_obj:
                        if md.np_verts is not None and md.np_tris is not None:
                            n_loops = len(md.np_tris) * 3
                            has_vc = md.np_colors is not None and md.np_colors.size == n_loops * 4
                            keys_iter = md.np_palette
                        else:
                            has_vc = bool(md.colors and len(md.colors) == len(md.faces))
                            keys_iter = md.mat_keys
                        for mk in keys_iter:
                            wk = (mk, has_vc)
                            if wk not in seen_warm:
                                seen_warm.add(wk)
                                warm_keys.append(wk)
                    if warm_keys:
                        mat_mgr.warm_dds_batch([mk for mk, _vc in warm_keys])
                    n_wk = len(warm_keys)
                    t_mat = time.perf_counter()
                    for mi, (mk, has_vc) in enumerate(warm_keys, 1):
                        mat_mgr.get_material(mk, has_vcol=has_vc)
                        if mi < n_wk and (time.perf_counter() - t_mat) >= 0.14:
                            sub_f = frac + (frac_next - frac) * (0.72 + 0.28 * (mi / max(1, n_wk)))
                            yield (sub_f, f"Objects L{lv}: {obj_total} / {obj_total}")
                            t_mat = time.perf_counter()
                    emit_meshes(mds_obj)

            elif kind == "generic":
                prev_n = len(ctx.meshes)
                arg.build(ctx)
                emit_meshes(ctx.meshes[prev_n:])

        rules.finalize(ctx)
        yield (0.96, "Finalizing import...")
        finalize_lot_meta()

        dt = time.perf_counter() - t_all0
        print(
            f"[sims4] import complete: {created_count} meshes in {dt:.2f} s "
            f"(parse {t_parse:.2f} s, textures {mat_mgr.stats['tex_loaded']}/{mat_mgr.stats['tex_requested']}, "
            f"materials {mat_mgr.stats['mats_created']}, "
            f"cc_tex={mat_mgr.stats.get('cc_tex_loaded', 0)}, "
            f"cc_down={mat_mgr.stats.get('cc_tex_downscaled', 0)}, "
            f"cc_npot={mat_mgr.stats.get('cc_npot_tex', 0)}, "
            f"unsupported_dst={mat_mgr.stats.get('unsupported_dst', 0)}, "
            f"mods_active={mods_active}, "
            f"terrain CTPT: {mat_mgr.stats['terrain_layers']} layers/{mat_mgr.stats['terrain_masks']} masks, "
            f"CutoutMap: {mat_mgr.stats.get('cutout_loaded', 0)}, "
            f"missing_ctpt={mat_mgr.stats['ctpt_missing']}, "
            f"objects_missing={obj_stats['missing']}, "
            f"objects_failed={obj_stats['failed']})"
        )
        yield (
            "DONE",
            {
                "meshes": created_count,
                "seconds": dt,
                "no_cache": no_cache,
                "mods_active": mods_active,
                "mods_warning": mods_warning,
                "objects_missing": obj_stats["missing"],
                "objects_failed": obj_stats["failed"],
                "tex": mat_mgr.stats,
            },
        )
    finally:
        if mat_mgr is not None:
            mat_mgr.save_caches()
        if not meta_finalized:
            try:
                finalize_lot_meta()
            except Exception:
                pass
        store.release_handles()


def import_blueprint(report, filepath: str, include: Optional[Set[str]] = None):
    if not filepath or not os.path.isfile(filepath):
        report({'ERROR'}, "File not found")
        return {'CANCELLED'}

    _RUN.update(active=True, kind="import", frac=0.02, text="Importing .blueprint...", t0=time.perf_counter())
    try:
        info = None
        for step in iter_import_blueprint(
            filepath,
            include,
            cache_path(),
            game_root(),
            use_mods=prefs_use_mods(),
            mods_db_path=mods_cache_path(),
            m_root=prefs_mods_root(),
            max_cc_texture_size=prefs_max_cc_texture_size(),
        ):
            if step[0] == "DONE":
                info = step[1]
            else:
                _RUN["frac"], _RUN["text"] = step
        if info:
            msg = f"Import complete: {info['meshes']} meshes ({info['seconds']:.2f} s){_cc_summary_suffix(info)}"
            if info["no_cache"]:
                msg += " — game index not found (scan the game in add-on preferences)"
                report({'WARNING'}, msg)
            else:
                report({'INFO'}, msg)
            _popup('INFO', msg)
        redraw_all()
        return {'FINISHED'}
    except Exception as e:
        traceback.print_exc()
        report({'ERROR'}, f"Import error: {e}")
        _popup('ERROR', f"Import error: {e}")
        return {'CANCELLED'}
    finally:
        _RUN["active"] = False
        _RUN["kind"] = ""
        _RUN["text"] = ""
