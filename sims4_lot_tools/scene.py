# -*- coding: utf-8 -*-

import time

import bpy
import numpy as np

from .config import (
    COLLECTION_GRID,
    COLLECTION_ROOT,
    LOT_PRESETS,
    LOT_PRESETS_EXTRA,
    PROP_AUTO,
    PROP_LABELS,
    PROP_LEVELS,
    PROP_TITLE,
)

OWN_PREFIXES = ("Sims4_", "S4obj_", "S4mat_")
TAG_GEN = "sims4_gen"
TAG_GRID = "sims4_grid"


def mark_ours(idb):
    try:
        idb[TAG_GEN] = 1
    except Exception:
        pass
    return idb


def _is_ours(idb):
    return bool(idb.get(TAG_GEN) or idb.get("sims4_mid") or idb.get("sims4_tex")) or idb.name.startswith(OWN_PREFIXES)


def clear_generated_data():
    col = bpy.data.collections.get(COLLECTION_GRID)
    if col:
        for obj in list(col.objects):
            me = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            if me and me.users == 0:
                bpy.data.meshes.remove(me)
        bpy.data.collections.remove(col)


def get_target_collection(name):
    col = bpy.data.collections.get(name)
    if not col:
        col = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(col)
    return col


def get_or_link_child_collection(name, parent):
    existing = parent.children.get(name)
    if existing is not None:
        return existing
    col = bpy.data.collections.new(name)
    parent.children.link(col)
    return col


def get_lot_collection(base_name):
    root = get_target_collection(COLLECTION_ROOT)
    return get_or_link_child_collection(base_name, root)


def new_storey_collection(lot_col, label):
    for nm in (label, f"{lot_col.name}_{label}"):
        ch = lot_col.children.get(nm)
        if ch is not None:
            return ch
    name = label if bpy.data.collections.get(label) is None else f"{lot_col.name}_{label}"
    col = bpy.data.collections.new(name)
    lot_col.children.link(col)
    return col


def find_layer_collection(layer_col, col):
    if layer_col.collection == col:
        return layer_col
    for ch in layer_col.children:
        r = find_layer_collection(ch, col)
        if r:
            return r
    return None


def lot_storeys(lot_col):
    names = list(lot_col.get(PROP_LEVELS, []))
    labels = list(lot_col.get(PROP_LABELS, []))
    out = []
    for n, lb in zip(names, labels):
        c = bpy.data.collections.get(n)
        if c is not None:
            out.append((lb, c))
    return out


def storey_hidden(context, col):
    lc = find_layer_collection(context.view_layer.layer_collection, col)
    return lc.hide_viewport if lc else False


def sync_wall_top_caps(context, lot_col=None):
    lots = [lot_col] if lot_col is not None else lots_in_scene()
    for lot in lots:
        st = lot_storeys(lot)
        if not st:
            continue
        lvl_hidden = {}
        for lb, c in st:
            try:
                lvl_hidden[int(lb)] = storey_hidden(context, c)
            except (TypeError, ValueError):
                continue
        for lb, c in st:
            try:
                lv = int(lb)
            except (TypeError, ValueError):
                continue
            above_visible = (lv + 1) in lvl_hidden and not lvl_hidden[lv + 1]
            for obj in c.objects:
                if obj.get("sims4_cat") == "wall_top_caps":
                    try:
                        obj.hide_set(above_visible)
                    except RuntimeError:
                        pass
                    obj.hide_viewport = above_visible


def set_storey_hidden(context, col, hidden, _sync_caps=True):
    lc = find_layer_collection(context.view_layer.layer_collection, col)
    if lc:
        lc.hide_viewport = hidden
    if _sync_caps:
        sync_wall_top_caps(context)


def lots_in_scene():
    root = bpy.data.collections.get(COLLECTION_ROOT)
    return [c for c in root.children if PROP_LEVELS in c] if root else []


def lot_title(lot):
    return str(lot.get(PROP_TITLE) or lot.name)


def ensure_lot_title(context, name):
    root = bpy.data.collections.get(COLLECTION_ROOT)
    lot = root.children.get(name) if root else None
    if lot is None or PROP_TITLE in lot:
        return
    sc = context.scene
    sc.sims4_lot_counter += 1
    auto = f"Lot_{sc.sims4_lot_counter:02d}"
    lot[PROP_AUTO] = auto
    lot[PROP_TITLE] = auto


def redraw_ui():
    wm = bpy.context.window_manager
    for w in (wm.windows if wm else []):
        for a in w.screen.areas:
            if a.type == 'VIEW_3D':
                for r in a.regions:
                    if r.type in ('UI', 'HEADER', 'TOOL_HEADER'):
                        r.tag_redraw()
            elif a.type in ('STATUSBAR', 'TOPBAR', 'PROPERTIES'):
                a.tag_redraw()


def redraw_all():
    wm = bpy.context.window_manager
    for w in (wm.windows if wm else []):
        for a in w.screen.areas:
            a.tag_redraw()


DELETE_ASK_SEC = 2.0
_ASK = {"lot": None, "until": 0.0}


def delete_ask_start(lot_name):
    _ASK["lot"], _ASK["until"] = lot_name, time.monotonic() + DELETE_ASK_SEC


def delete_ask_active(lot_name):
    return _ASK["lot"] == lot_name and time.monotonic() < _ASK["until"]


def delete_ask_clear():
    _ASK["lot"], _ASK["until"] = None, 0.0


def lot_hidden(context, lot):
    lc = find_layer_collection(context.view_layer.layer_collection, lot)
    return lc.hide_viewport if lc else False


def set_lot_hidden(context, lot, hidden):
    lc = find_layer_collection(context.view_layer.layer_collection, lot)
    if lc:
        lc.hide_viewport = hidden


_LOT_ITEMS = []


def lot_enum_items(self, context):
    _LOT_ITEMS[:] = [(lot.name, lot_title(lot), lot.name) for lot in lots_in_scene()]
    return _LOT_ITEMS or [("NONE", "(no lots)", "")]


def active_lot(context):
    lots = lots_in_scene()
    name = getattr(context.scene, "sims4_active_lot", "NONE")
    for lot in lots:
        if lot.name == name:
            return lot
    return lots[0] if lots else None


def apply_active_lot(context):
    act = active_lot(context)
    for lot in lots_in_scene():
        set_lot_hidden(context, lot, lot is not act)


def on_active_lot_changed(self, context):
    apply_active_lot(context)


def set_active_lot(context, name):
    try:
        context.scene.sims4_active_lot = name
    except Exception:
        pass
    apply_active_lot(context)


def active_lots(context):
    lot = active_lot(context)
    return [lot] if lot is not None else []


def step_storeys(context, direction):
    for lot in active_lots(context):
        st = lot_storeys(lot)
        if not st:
            continue
        vis = [i for i, (_, c) in enumerate(st) if not storey_hidden(context, c)]
        top = max(vis) if vis else 0
        top = max(0, min(len(st) - 1, top + direction))
        for i, (_, c) in enumerate(st):
            set_storey_hidden(context, c, i > top, _sync_caps=False)
        sync_wall_top_caps(context, lot)


def create_outer_frame(width, depth, thickness, col):
    w, d, t = width, depth, thickness
    verts = [
        (0.0, 0.0, 0.0), (w, 0.0, 0.0), (w, d, 0.0), (0.0, d, 0.0),
        (-t, -t, 0.0), (w + t, -t, 0.0), (w + t, d + t, 0.0), (-t, d + t, 0.0),
    ]
    faces = [(4, 5, 1, 0), (5, 6, 2, 1), (6, 7, 3, 2), (7, 4, 0, 3)]
    mesh = bpy.data.meshes.new(name="Sims4_Frame_Mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name=f"Frame_{int(w)}x{int(d)}", object_data=mesh)
    col.objects.link(obj)
    return obj


def get_or_create_material(name, color, roughness=0.4):
    mat = bpy.data.materials.get(name)
    if not mat:
        mat = bpy.data.materials.new(name=name)
        mark_ours(mat)
        mat.diffuse_color = color
        mat.roughness = roughness
        mat.metallic = 0.0
        try:
            mat.use_nodes = False
        except Exception:
            pass
    return mat


def purge_import_data(meshes=()):
    for me in list(meshes):
        try:
            if me.users == 0:
                bpy.data.meshes.remove(me)
        except ReferenceError:
            pass
    for me in list(bpy.data.meshes):
        if me.get(TAG_GEN) and me.users == 0:
            bpy.data.meshes.remove(me)
    for mat in list(bpy.data.materials):
        if _is_ours(mat) and mat.users == 0:
            bpy.data.materials.remove(mat)
    for img in list(bpy.data.images):
        if _is_ours(img) and img.users == 0:
            bpy.data.images.remove(img)


def _remove_objects(objs, meshes):
    for obj in list(objs):
        if obj.data is not None and obj.type == 'MESH':
            meshes.add(obj.data)
        bpy.data.objects.remove(obj, do_unlink=True)


def _remove_tree(col, meshes):
    for sub in list(col.children):
        _remove_tree(sub, meshes)
    _remove_objects(col.objects, meshes)
    bpy.data.collections.remove(col)


def clear_parser_data(base_name=None):
    root = bpy.data.collections.get(COLLECTION_ROOT)
    if root is None:
        purge_import_data()
        return
    meshes = set()
    if base_name is not None:
        lot_col = root.children.get(base_name)
        if lot_col is not None:
            _remove_tree(lot_col, meshes)
        purge_import_data(meshes)
        return
    for child in list(root.children):
        _remove_tree(child, meshes)
    _remove_objects(root.objects, meshes)
    bpy.data.collections.remove(root)
    purge_import_data(meshes)


def create_lot_grid(lot_col, base, lot_size, thickness=0.25):
    w_bl, d_bl = float(lot_size[1]), float(lot_size[0])
    obj = create_outer_frame(w_bl, d_bl, thickness, lot_col)
    obj.name = f"Grid_{base}"
    obj.data.name = f"Grid_{base}_mesh"
    obj[TAG_GRID] = 1
    mark_ours(obj.data)
    return obj


def sync_grid_panel(lot_size, base):
    props = getattr(bpy.context.scene, "sims4_grid_props", None)
    if props is None:
        return False
    try:
        a, b = int(max(lot_size)), int(min(lot_size))
        key = f"{a}x{b}"
        known_keys = {p[0] for p in LOT_PRESETS} | {p[0] for p in LOT_PRESETS_EXTRA}
        if key not in known_keys:
            LOT_PRESETS_EXTRA.append((key, f"{a} x {b}", f"{a} by {b}"))
        props.preset = key
        props.swap_dimensions = True
        redraw_all()
        return True
    except Exception as e:
        print(f"[Sims4] grid panel not updated: {e}")
        return False


def iter_collection_objects(col):
    for o in list(col.objects):
        yield o
    for ch in list(col.children):
        yield from iter_collection_objects(ch)


def lot_stats(lot_col):
    objs = [o for o in iter_collection_objects(lot_col) if o.type == 'MESH' and not o.get(TAG_GRID)]
    polys = slots = 0
    used, per_obj = set(), []
    for o in objs:
        me = o.data
        n = len(me.polygons)
        polys += n
        if not n:
            continue
        idx = np.empty(n, dtype=np.int32)
        me.polygons.foreach_get("material_index", idx)
        mats = [me.materials[i] for i in np.unique(idx) if i < len(me.materials) and me.materials[i] is not None]
        slots += len(mats)
        used.update(mats)
        per_obj.append((len(mats), n, o.name))
    textured, images = 0, {}
    for m in used:
        nt = m.node_tree if m.use_nodes else None
        node = nt.nodes.get("Sims4_Diffuse") if nt else None
        if node is not None and node.image is not None:
            textured += 1
            images[node.image.name] = node.image
    mb = 0.0
    for im in images.values():
        w = h = 0
        fp = im.filepath or ""
        if fp.lower().endswith(".dds") and len(fp) > 4:
            try:
                import struct as _st
                with open(fp, "rb") as _f:
                    _hdr = _f.read(20)
                if len(_hdr) >= 20 and _hdr[:4] == b"DDS ":
                    h, w = _st.unpack_from("<II", _hdr, 12)
            except OSError:
                pass
        if w == 0 or h == 0:
            w, h = im.size[0], im.size[1]
        mb += w * h * 4 * 1.33 / 1048576
    text = (f"materials: {len(used)} (textured {textured}), slots ≈ {slots}, "
            f"objects: {len(objs)}, polygons: {polys}, GPU textures ≈ {mb:.0f} MB")
    lines = [f"[Sims4] {text}"]
    for k, n, name in sorted(per_obj, reverse=True)[:5]:
        lines.append(f"[Sims4]   most slots: {name}: {k} mat., {n} polys.")
    return text, lines


def weld_objects(objs, name):
    objs = [o for o in objs if o is not None and o.type == 'MESH']
    if len(objs) < 2:
        return objs[0] if objs else None
    act = objs[0]
    with bpy.context.temp_override(active_object=act, object=act, selected_objects=objs, selected_editable_objects=objs):
        bpy.ops.object.join()
    act.name = name
    act.data.name = f"{name}_mesh"
    return act
