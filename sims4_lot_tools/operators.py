# -*- coding: utf-8 -*-

import os
import threading
import time
import traceback

import bpy

from .config import (
    PROP_AUTO,
    PROP_TITLE,
)
from .core.catalogs import clear_catalog_cache
from .core.dst import clear_mods_dds_cache
from .core.pkg_reader import (
    ScanCancelled,
    build_index_cache,
    build_mods_index_cache,
    close_global_mods_store,
    close_global_store,
    detect_mods_root,
)
from .importer import (
    _RUN,
    _cc_summary_suffix,
    _popup,
    import_blueprint,
    iter_import_blueprint,
)
from .pipeline import REGISTRY
from .prefs import (
    cache_path,
    dds_mods_cache_dir,
    game_root,
    get_prefs,
    max_cc_texture_size as prefs_max_cc_texture_size,
    mods_cache_path,
    mods_root as prefs_mods_root,
    scan_workers,
    skip_dirs,
    use_mods as prefs_use_mods,
)
from .scene import (
    active_lot,
    clear_parser_data,
    delete_ask_active,
    delete_ask_clear,
    delete_ask_start,
    lot_hidden,
    lot_title,
    lots_in_scene,
    redraw_all,
    redraw_ui,
    set_active_lot,
    set_lot_hidden,
    set_storey_hidden,
    step_storeys,
    storey_hidden,
)


def _selected_categories(scene) -> set:
    include = set()
    disabled = {k for k in str(getattr(scene, "sims4_disabled_cats", "")).split(",") if k}
    for m in REGISTRY:
        if m.locked or m.key not in disabled:
            include.add(m.key)
            include.update(m.cats)
    return include


class SIMS4_OT_ScanGame(bpy.types.Operator):
    """Scan game .package files in the background into a local index database (Esc to cancel)."""
    bl_idname = "sims4.scan_game"
    bl_label = "Scan Game"

    _timer = None
    _thread = None
    _state = None

    def invoke(self, context, event):
        if _RUN.get("active"):
            self.report({'WARNING'}, "A Sims 4 operation is already running — please wait for it to finish")
            return {'CANCELLED'}
        root = game_root()
        if not root or not os.path.isdir(root):
            self.report({'ERROR'}, "Set the game folder in Edit > Preferences > Add-ons > LotBridge for The Sims 4")
            return {'CANCELLED'}

        db = cache_path()
        skip = skip_dirs()
        workers = scan_workers()
        m_root = prefs_mods_root()
        do_mods = bool(m_root and os.path.isdir(m_root))
        m_db = mods_cache_path() if do_mods else ""
        m_dds_dir = dds_mods_cache_dir() if do_mods else ""

        # Release cached catalog and open SQLite index before starting a rescan
        clear_catalog_cache()
        close_global_store()
        if do_mods:
            close_global_mods_store()

        st = self._state = {
            "text": "Scanning game...",
            "frac": 0.0,
            "done": False,
            "cancelled": False,
            "error": None,
            "stats": None,
            "mods_stats": None,
            "mods_removed_dds": 0,
            "cancel": False,
        }
        _RUN.update(active=True, kind="scan", frac=0.0, text=st["text"], t0=time.perf_counter())

        def work():
            try:
                st["stats"] = build_index_cache(
                    root,
                    db,
                    skip_dirs=skip,
                    use_extra_dlc=False,
                    extra_dlc_dir="",
                    max_workers=workers,
                    progress=lambda t, f: st.update(text=t, frac=f, kind="scan"),
                    cancel=lambda: st["cancel"],
                )
                if do_mods and not st["cancel"]:
                    st.update(text="Scanning Mods...", frac=0.0, kind="scan_mods")
                    st["mods_stats"] = build_mods_index_cache(
                        m_root,
                        m_db,
                        max_workers=workers,
                        progress=lambda t, f: st.update(text=t, frac=f, kind="scan_mods"),
                        cancel=lambda: st["cancel"],
                    )
                    st["mods_removed_dds"] = clear_mods_dds_cache(m_dds_dir)
            except ScanCancelled:
                st["cancelled"] = True
            except Exception as e:
                traceback.print_exc()
                st["error"] = f"{type(e).__name__}: {e}"
            st["done"] = True

        self._thread = threading.Thread(target=work, daemon=True)
        self._thread.start()
        wm = context.window_manager
        wm.progress_begin(0, 100)
        self._timer = wm.event_timer_add(0.15, window=context.window)
        wm.modal_handler_add(self)
        redraw_all()
        return {'RUNNING_MODAL'}

    def _cleanup(self, context):
        wm = context.window_manager
        if self._timer is not None:
            wm.event_timer_remove(self._timer)
            self._timer = None
        wm.progress_end()
        if context.workspace:
            context.workspace.status_text_set(None)
        _RUN["active"] = False
        _RUN["kind"] = ""
        _RUN["text"] = ""

    def modal(self, context, event):
        st = self._state
        if event.type == 'ESC':
            st["cancel"] = True
            st["text"] = "Cancelling..."
        if event.type != 'TIMER':
            return {'PASS_THROUGH'}

        frac = max(0.0, min(1.0, float(st["frac"])))
        _RUN.update(frac=frac, text=st["text"], kind=st.get("kind", "scan"))
        context.window_manager.progress_update(int(frac * 100))
        if context.workspace:
            context.workspace.status_text_set(f"Sims 4: {st['text']} ({int(frac * 100)}%)  [Esc to cancel]")
        redraw_all()

        if not st["done"]:
            return {'RUNNING_MODAL'}

        self._cleanup(context)
        if st["cancelled"]:
            self.report({'WARNING'}, "Scan cancelled by user")
            redraw_all()
            return {'CANCELLED'}
        if st["error"]:
            self.report({'ERROR'}, f"Scan error: {st['error']}")
            _popup('ERROR', f"Scan error: {st['error']}")
            redraw_all()
            return {'CANCELLED'}

        clear_catalog_cache()
        s = st["stats"]
        msg = (
            f"Game index ready in {s['seconds']} s: "
            f"{s['res_count']} resources from {s['pkg_used']}/{s['pkg_total']} packages ({s['db_mb']} MB)"
        )
        if st.get("mods_stats") is not None:
            msg += "\n" + _format_mods_scan_msg(st["mods_stats"], int(st.get("mods_removed_dds", 0)))
        print("[sims4] " + msg)
        self.report({'INFO'}, msg.replace("\n", " | "))
        _popup('INFO', msg)
        redraw_all()
        return {'FINISHED'}


def _format_mods_scan_msg(s: dict, removed_dds: int) -> str:
    msg = (
        f"Mods index ready in {s['seconds']} s: "
        f"{s['res_count']} resources from {s['pkg_used']}/{s['pkg_total']} packages ({s['db_mb']} MB)"
    )
    extra = []
    if s.get("skipped_invalid"):
        extra.append(f"{s['skipped_invalid']} invalid skipped")
    if s.get("duplicates"):
        extra.append(f"{s['duplicates']} duplicates")
    if s.get("tombstone_count"):
        extra.append(f"{s['tombstone_count']} deletions")
    if removed_dds:
        extra.append(f"{removed_dds} cached CC DDS cleared")
    if extra:
        msg += " [" + ", ".join(extra) + "]"
    return msg


class SIMS4_OT_ScanMods(bpy.types.Operator):
    """Scan Mods/CC .package files into a separate index database and clear dds_mods/ cache (Esc to cancel)."""
    bl_idname = "sims4.scan_mods"
    bl_label = "Scan Mods"

    _timer = None
    _thread = None
    _state = None

    def _resolve_mods_root(self):
        root = prefs_mods_root()
        if not root:
            root = detect_mods_root()
            if root:
                p = get_prefs()
                if p is not None:
                    p.mods_root = root
        return root

    def execute(self, context):
        if _RUN.get("active"):
            self.report({'WARNING'}, "A Sims 4 operation is already running — please wait for it to finish")
            return {'CANCELLED'}
        root = self._resolve_mods_root()
        if not root or not os.path.isdir(root):
            self.report({'ERROR'}, "Set the Mods folder in Edit > Preferences > Add-ons > LotBridge for The Sims 4")
            return {'CANCELLED'}
        mods_db = mods_cache_path()
        mods_dds = dds_mods_cache_dir()
        workers = scan_workers()

        clear_catalog_cache()
        close_global_mods_store()
        try:
            s = build_mods_index_cache(root, mods_db, max_workers=workers)
        except Exception as e:
            traceback.print_exc()
            self.report({'ERROR'}, f"Mods scan error: {type(e).__name__}: {e}")
            return {'CANCELLED'}
        removed_dds = clear_mods_dds_cache(mods_dds)
        clear_catalog_cache()
        msg = _format_mods_scan_msg(s, removed_dds)
        print("[sims4] " + msg)
        self.report({'INFO'}, msg)
        redraw_all()
        return {'FINISHED'}

    def invoke(self, context, event):
        if _RUN.get("active"):
            self.report({'WARNING'}, "A Sims 4 operation is already running — please wait for it to finish")
            return {'CANCELLED'}
        root = self._resolve_mods_root()
        if not root or not os.path.isdir(root):
            self.report({'ERROR'}, "Set the Mods folder in Edit > Preferences > Add-ons > LotBridge for The Sims 4")
            return {'CANCELLED'}

        if bpy.app.background:
            return self.execute(context)

        mods_db = mods_cache_path()
        mods_dds = dds_mods_cache_dir()
        workers = scan_workers()

        # Release cached catalog and open Mods SQLite index; leave game index and dds/ untouched
        clear_catalog_cache()
        close_global_mods_store()

        st = self._state = {
            "text": "Starting Mods scan...",
            "frac": 0.0,
            "done": False,
            "cancelled": False,
            "error": None,
            "stats": None,
            "cancel": False,
            "mods_dds": mods_dds,
        }
        _RUN.update(active=True, kind="scan_mods", frac=0.0, text=st["text"], t0=time.perf_counter())

        def work():
            try:
                st["stats"] = build_mods_index_cache(
                    root,
                    mods_db,
                    max_workers=workers,
                    progress=lambda t, f: st.update(text=t, frac=f),
                    cancel=lambda: st["cancel"],
                )
            except ScanCancelled:
                st["cancelled"] = True
            except Exception as e:
                traceback.print_exc()
                st["error"] = f"{type(e).__name__}: {e}"
            st["done"] = True

        self._thread = threading.Thread(target=work, daemon=True)
        self._thread.start()
        wm = context.window_manager
        wm.progress_begin(0, 100)
        self._timer = wm.event_timer_add(0.10, window=context.window)
        wm.modal_handler_add(self)
        redraw_all()
        return {'RUNNING_MODAL'}

    def _cleanup(self, context):
        wm = context.window_manager
        if self._timer is not None:
            wm.event_timer_remove(self._timer)
            self._timer = None
        wm.progress_end()
        if context.workspace:
            context.workspace.status_text_set(None)
        _RUN["active"] = False
        _RUN["kind"] = ""
        _RUN["text"] = ""

    def modal(self, context, event):
        st = self._state
        if event.type == 'ESC':
            st["cancel"] = True
            st["text"] = "Cancelling..."
        if event.type != 'TIMER':
            return {'PASS_THROUGH'}

        frac = max(0.0, min(1.0, float(st["frac"])))
        _RUN.update(frac=frac, text=st["text"], kind=st.get("kind", "scan"))
        context.window_manager.progress_update(int(frac * 100))
        if context.workspace:
            context.workspace.status_text_set(f"Sims 4 Mods: {st['text']} ({int(frac * 100)}%)  [Esc to cancel]")
        redraw_all()

        if not st["done"]:
            return {'RUNNING_MODAL'}

        self._cleanup(context)
        if st["cancelled"]:
            self.report({'WARNING'}, "Mods scan cancelled by user")
            redraw_all()
            return {'CANCELLED'}
        if st["error"]:
            self.report({'ERROR'}, f"Mods scan error: {st['error']}")
            _popup('ERROR', f"Mods scan error: {st['error']}")
            redraw_all()
            return {'CANCELLED'}

        removed_dds = clear_mods_dds_cache(st["mods_dds"])
        clear_catalog_cache()
        msg = _format_mods_scan_msg(st["stats"], removed_dds)
        print("[sims4] " + msg)
        self.report({'INFO'}, msg)
        _popup('INFO', msg)
        redraw_all()
        return {'FINISHED'}


class SIMS4_OT_ImportBlueprint(bpy.types.Operator):
    """Import a .blueprint lot step by step with a live progress bar (Esc to cancel)."""
    bl_idname = "sims4.import_blueprint"
    bl_label = "Import .blueprint"
    bl_options = {'REGISTER', 'UNDO'}

    filepath: bpy.props.StringProperty(subtype='FILE_PATH')
    filter_glob: bpy.props.StringProperty(default="*.blueprint;*.zip;*.bin", options={'HIDDEN'})

    _timer = None
    _gen = None
    _cancel = False
    _last_3d_redraw = 0.0
    _last_stage_prefix = ""

    def invoke(self, context, event):
        if _RUN.get("active"):
            self.report({'WARNING'}, "A Sims 4 operation is already running — please wait for it to finish")
            return {'CANCELLED'}
        root = game_root()
        if not root or not os.path.isdir(root):
            self.report({'ERROR'}, "Set the game folder in Edit > Preferences > Add-ons > LotBridge for The Sims 4")
            return {'CANCELLED'}
        self.filepath = ""
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        root = game_root()
        if not root or not os.path.isdir(root):
            self.report({'ERROR'}, "Set the game folder in Edit > Preferences > Add-ons > LotBridge for The Sims 4")
            return {'CANCELLED'}
        include = _selected_categories(context.scene)
        if bpy.app.background:
            return import_blueprint(self.report, self.filepath, include=include)

        if _RUN.get("active"):
            self.report({'WARNING'}, "A Sims 4 operation is already running — please wait for it to finish")
            return {'CANCELLED'}
        if not self.filepath or not os.path.isfile(self.filepath):
            self.report({'ERROR'}, "File not found")
            return {'CANCELLED'}

        self._cancel = False
        self._last_3d_redraw = time.perf_counter()
        self._last_stage_prefix = ""
        self._gen = iter_import_blueprint(
            self.filepath,
            include,
            cache_path(),
            game_root(),
            use_mods=prefs_use_mods(),
            mods_db_path=mods_cache_path(),
            m_root=prefs_mods_root(),
            max_cc_texture_size=prefs_max_cc_texture_size(),
        )
        _RUN.update(active=True, kind="import", frac=0.01, text="Starting import...", t0=time.perf_counter())

        wm = context.window_manager
        wm.progress_begin(0, 100)
        self._timer = wm.event_timer_add(0.01, window=context.window)
        wm.modal_handler_add(self)
        redraw_ui()
        return {'RUNNING_MODAL'}

    def _cleanup(self, context):
        if self._gen is not None:
            try:
                self._gen.close()
            except Exception:
                pass
            self._gen = None
        wm = context.window_manager
        if self._timer is not None:
            wm.event_timer_remove(self._timer)
            self._timer = None
        wm.progress_end()
        if context.workspace:
            context.workspace.status_text_set(None)
        _RUN["active"] = False
        _RUN["kind"] = ""
        _RUN["text"] = ""

    def modal(self, context, event):
        if event.type == 'ESC':
            self._cancel = True
        if event.type != 'TIMER':
            return {'PASS_THROUGH'}

        if self._cancel:
            self._cleanup(context)
            self.report({'WARNING'}, "Import cancelled by user")
            redraw_all()
            return {'CANCELLED'}

        try:
            step = next(self._gen)
        except StopIteration:
            self._cleanup(context)
            redraw_all()
            return {'FINISHED'}
        except Exception as e:
            traceback.print_exc()
            self._cleanup(context)
            self.report({'ERROR'}, f"Import error: {e}")
            _popup('ERROR', f"Import error: {e}")
            redraw_all()
            return {'CANCELLED'}

        if step[0] == "DONE":
            info = step[1]
            self._cleanup(context)
            msg = f"Import complete: {info['meshes']} meshes ({info['seconds']:.2f} s){_cc_summary_suffix(info)}"
            if info["no_cache"]:
                msg += " — game index not found (scan the game in add-on preferences)"
                self.report({'WARNING'}, msg)
            else:
                self.report({'INFO'}, msg)
            _popup('INFO', msg)
            redraw_all()
            return {'FINISHED'}

        frac, text = step
        frac = max(0.0, min(1.0, float(frac)))
        _RUN.update(frac=frac, text=text)
        context.window_manager.progress_update(int(frac * 100))
        if context.workspace:
            context.workspace.status_text_set(f"Sims 4: {text} ({int(frac * 100)}%)  [Esc to cancel]")

        now = time.perf_counter()
        stage_prefix = text.split(":", 1)[0]
        if stage_prefix != self._last_stage_prefix or (now - self._last_3d_redraw) >= 0.75:
            self._last_stage_prefix = stage_prefix
            self._last_3d_redraw = now
            redraw_all()
        else:
            redraw_ui()
        return {'RUNNING_MODAL'}


class SIMS4_OT_ToggleImportCat(bpy.types.Operator):
    bl_idname = "sims4.toggle_import_cat"
    bl_label = "Toggle Category"
    key: bpy.props.StringProperty()

    def execute(self, context):
        sc = context.scene
        disabled = {k for k in str(getattr(sc, "sims4_disabled_cats", "")).split(",") if k}
        if self.key in disabled:
            disabled.remove(self.key)
        else:
            disabled.add(self.key)
        sc.sims4_disabled_cats = ",".join(sorted(disabled))
        return {'FINISHED'}


class SIMS4_OT_ClearParsed(bpy.types.Operator):
    bl_idname = "sims4.clear_parsed"
    bl_label = "Clear Imported Lots"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        clear_parser_data()
        return {'FINISHED'}


class SIMS4_OT_LevelStep(bpy.types.Operator):
    """Page Up / Page Down: show the next level up or hide the top level."""
    bl_idname = "sims4.level_step"
    bl_label = "Level Up / Down"
    bl_options = {'REGISTER', 'UNDO'}

    direction: bpy.props.IntProperty(default=1)

    def execute(self, context):
        if not lots_in_scene():
            return {'PASS_THROUGH'}
        step_storeys(context, 1 if self.direction > 0 else -1)
        redraw_all()
        return {'FINISHED'}


class SIMS4_OT_ToggleLevel(bpy.types.Operator):
    bl_idname = "sims4.toggle_level"
    bl_label = "Show / Hide Level"
    bl_options = {'REGISTER', 'UNDO'}

    collection: bpy.props.StringProperty()

    def execute(self, context):
        col = bpy.data.collections.get(self.collection)
        if col is None:
            return {'CANCELLED'}
        if not col.objects and not any(ch.objects for ch in col.children):
            return {'CANCELLED'}
        set_storey_hidden(context, col, not storey_hidden(context, col))
        redraw_all()
        return {'FINISHED'}


class SIMS4_OT_SelectLot(bpy.types.Operator):
    bl_idname = "sims4.select_lot"
    bl_label = "Select Lot"
    bl_options = {'REGISTER', 'UNDO'}

    lot_name: bpy.props.StringProperty()

    def execute(self, context):
        if not any(lot.name == self.lot_name for lot in lots_in_scene()):
            return {'CANCELLED'}
        set_active_lot(context, self.lot_name)
        redraw_all()
        return {'FINISHED'}


class SIMS4_OT_LotStep(bpy.types.Operator):
    bl_idname = "sims4.lot_step"
    bl_label = "Switch Lot"
    bl_options = {'REGISTER', 'UNDO'}

    direction: bpy.props.IntProperty(default=1)

    def execute(self, context):
        lots = lots_in_scene()
        act = active_lot(context)
        if not lots or act is None:
            return {'CANCELLED'}
        i = max(0, min(len(lots) - 1, lots.index(act) + (1 if self.direction > 0 else -1)))
        set_active_lot(context, lots[i].name)
        redraw_all()
        return {'FINISHED'}


class SIMS4_OT_ToggleLot(bpy.types.Operator):
    bl_idname = "sims4.toggle_lot"
    bl_label = "Show / Hide Lot"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        lot = active_lot(context)
        if lot is None:
            return {'CANCELLED'}
        set_lot_hidden(context, lot, not lot_hidden(context, lot))
        redraw_all()
        return {'FINISHED'}


class SIMS4_OT_RenameLot(bpy.types.Operator):
    bl_idname = "sims4.rename_lot"
    bl_label = "Rename Lot"
    bl_options = {'REGISTER', 'UNDO'}

    title: bpy.props.StringProperty(name="Lot Name")

    def invoke(self, context, event):
        lot = active_lot(context)
        if lot is None:
            return {'CANCELLED'}
        self.title = lot_title(lot)
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        lot = active_lot(context)
        if lot is None:
            return {'CANCELLED'}
        lot[PROP_TITLE] = self.title.strip() or str(lot.get(PROP_AUTO) or lot.name)
        redraw_all()
        return {'FINISHED'}


def _redraw_after_ask():
    delete_ask_clear()
    redraw_all()
    return None


class SIMS4_OT_DeleteLotAsk(bpy.types.Operator):
    bl_idname = "sims4.delete_lot_ask"
    bl_label = "Delete Active Lot"
    bl_options = {'INTERNAL'}

    def execute(self, context):
        lot = active_lot(context)
        if lot is None:
            return {'CANCELLED'}
        delete_ask_start(lot.name)
        bpy.app.timers.register(_redraw_after_ask, first_interval=2.05)
        redraw_all()
        return {'FINISHED'}


class SIMS4_OT_DeleteLot(bpy.types.Operator):
    bl_idname = "sims4.delete_lot"
    bl_label = "Delete Active Lot"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        lot = active_lot(context)
        if lot is None or not delete_ask_active(lot.name):
            return {'CANCELLED'}
        delete_ask_clear()
        name, title = lot.name, lot_title(lot)
        clear_parser_data(base_name=name)
        rest = lots_in_scene()
        if rest:
            set_active_lot(context, rest[0].name)
        self.report({'INFO'}, f"Lot '{title}' deleted")
        redraw_all()
        return {'FINISHED'}
