# -*- coding: utf-8 -*-

import os
import time

import bpy

from . import bl_info
from .importer import _RUN
from .pipeline import REGISTRY

_UI_VERSION = ".".join(str(x) for x in bl_info["version"])
from .prefs import draw_progress_bar, get_prefs, mods_cache_path, mods_root as prefs_mods_root
from .core.pkg_reader import mods_cache_status_short
from .scene import (
    active_lot,
    delete_ask_active,
    lot_hidden,
    lot_storeys,
    lot_title,
    lots_in_scene,
    storey_hidden,
)

# Lightweight cached check so draw() does not hit the filesystem every redraw
_MODS_DIRTY_CACHE = {"ts": 0.0, "root": "", "db": "", "db_mtime": 0.0, "dirty": False}


def _mods_folder_changed(m_root: str, m_db: str) -> bool:
    if not m_root or not os.path.isdir(m_root) or not m_db or not os.path.isfile(m_db):
        return False
    now = time.monotonic()
    try:
        db_mtime = os.path.getmtime(m_db)
    except OSError:
        return False
    c = _MODS_DIRTY_CACHE
    if (
        c["root"] == m_root
        and c["db"] == m_db
        and c["db_mtime"] == db_mtime
        and (now - c["ts"]) < 5.0
    ):
        return bool(c["dirty"])
    dirty = False
    try:
        max_mtime = os.path.getmtime(m_root)
        # Walk up to 5 subfolder levels (matches Resource.cfg depth)
        base_depth = os.path.normpath(m_root).count(os.sep)
        for cur, dirs, _files in os.walk(m_root):
            depth = os.path.normpath(cur).count(os.sep) - base_depth
            try:
                mt = os.path.getmtime(cur)
                if mt > max_mtime:
                    max_mtime = mt
            except OSError:
                pass
            if depth >= 5:
                dirs[:] = []
        dirty = max_mtime > (db_mtime + 2.0)
    except OSError:
        dirty = False
    c.update(ts=now, root=m_root, db=m_db, db_mtime=db_mtime, dirty=dirty)
    return dirty


class SIMS4_OT_ModsChangedHint(bpy.types.Operator):
    """Changes were detected in the Mods folder since the last scan. Click to rescan CC."""
    bl_idname = "sims4.mods_changed_hint"
    bl_label = "Mods Folder Changed"

    def execute(self, context):
        self.report({'INFO'}, "Mods folder changed since last scan — click the refresh button to rescan CC")
        return {'FINISHED'}


class SIMS4_MT_lot_list(bpy.types.Menu):
    bl_label = "Lots in Scene"

    def draw(self, context):
        layout = self.layout
        cur = active_lot(context)
        for lot in lots_in_scene():
            icon = 'CHECKMARK' if lot == cur else 'OUTLINER_COLLECTION'
            layout.operator("sims4.select_lot", text=lot_title(lot), icon=icon).lot_name = lot.name


class SIMS4_PT_ParserPanel(bpy.types.Panel):
    bl_label = f"LotBridge for The Sims 4 v{_UI_VERSION}"
    bl_idname = "SIMS4_PT_parser_panel"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "LotBridge"

    def draw(self, context):
        layout = self.layout
        sc = context.scene
        busy = bool(_RUN.get("active"))
        run_kind = str(_RUN.get("kind", ""))

        # --- Sub-panel 1: Import ---
        box_imp = layout.box()
        box_imp.label(text="Import", icon='IMPORT')
        raw_txt = str(_RUN.get("text", "")).strip() if busy else ""

        # Row 1: Import button, replaced by current step text while importing
        row_imp = box_imp.row()
        if busy and run_kind != "scan_mods":
            row_imp.label(text=raw_txt or "Importing...", icon='TIME')
        else:
            row_imp.enabled = not busy
            row_imp.operator("sims4.import_blueprint", icon='FILE')

        # Row 2: CC status + refresh button, replaced completely by progress bar while busy
        m_root = prefs_mods_root()
        has_mods_dir = bool(m_root and os.path.isdir(m_root))
        mdb = mods_cache_path() if has_mods_dir else ""
        has_mdb = bool(has_mods_dir and os.path.isfile(mdb))
        is_dirty = bool(has_mdb and _mods_folder_changed(m_root, mdb))

        if busy:
            frac = max(0.0, min(1.0, float(_RUN.get("frac", 0.0))))
            pct = int(frac * 100)
            filled = int(round(frac * 14))
            bar = "█" * filled + "░" * (14 - filled)
            short_txt = ""
            if run_kind == "scan_mods":
                for tok in raw_txt.split():
                    if "/" in tok and tok.replace("/", "").isdigit():
                        short_txt = f" {tok}"
                        break
            row_m = box_imp.row(align=True)
            row_m.label(text=f"{bar} {pct}%{short_txt}")
        else:
            row_m = box_imp.row(align=False)
            btn_ref = row_m.row(align=True)
            btn_ref.enabled = has_mods_dir and ((not has_mdb) or is_dirty)
            btn_ref.alert = is_dirty
            btn_ref.operator("sims4.scan_mods", text="", icon='FILE_REFRESH')
            if has_mods_dir:
                row_m.label(
                    text=mods_cache_status_short(mdb),
                    icon='NONE' if has_mdb else 'ERROR',
                )
            else:
                row_m.label(text="CC off (no Mods folder)", icon='INFO')

        cats_open = bool(getattr(sc, "sims4_cats_expanded", False))
        box_cats = box_imp.box()
        row_cats = box_cats.row()
        row_cats.prop(
            sc,
            "sims4_cats_expanded",
            text="Categories",
            icon='TRIA_DOWN' if cats_open else 'TRIA_RIGHT',
            emboss=False,
        )
        if cats_open:
            disabled = {k for k in str(getattr(sc, "sims4_disabled_cats", "")).split(",") if k}
            col = box_cats.column(align=True)
            col.scale_y = 0.9
            for m in REGISTRY:
                row = col.row(align=True)
                if m.locked:
                    row.enabled = False
                    row.label(text=f"{m.label} (base layer)", icon='CHECKBOX_HLT')
                else:
                    enabled = m.key not in disabled
                    op = row.operator(
                        "sims4.toggle_import_cat",
                        text=m.label,
                        icon='CHECKBOX_HLT' if enabled else 'CHECKBOX_DEHLT',
                        depress=enabled,
                    )
                    op.key = m.key

        # --- Sub-panel 2: Lot Settings & Levels ---
        box_lot = layout.box()
        box_lot.label(text="Lot Settings", icon='PREFERENCES')

        sp = context.space_data
        if sp is not None and sp.type == 'VIEW_3D':
            col = box_lot.column(align=True)
            show_ceil = bool(getattr(sc, "sims4_show_ceilings", True))
            col.prop(
                sc,
                "sims4_show_ceilings",
                text="Show Ceilings",
                icon='HIDE_OFF' if show_ceil else 'HIDE_ON',
            )
            col.prop(sc, "sims4_show_terrain_grid", text="Sims 4 Grid Overlay")

        lots = lots_in_scene()
        if lots:
            lot = active_lot(context)
            idx = lots.index(lot)
            box_lot.separator(factor=0.3)
            box_lot.label(text="Lot & Levels")
            row = box_lot.row(align=True)
            left = row.row(align=True)
            left.enabled = idx > 0
            left.operator("sims4.lot_step", text="", icon='TRIA_LEFT').direction = -1
            row.menu("SIMS4_MT_lot_list", text=lot_title(lot), icon='OUTLINER_COLLECTION')
            right = row.row(align=True)
            right.enabled = idx < len(lots) - 1
            right.operator("sims4.lot_step", text="", icon='TRIA_RIGHT').direction = 1
            row.separator()
            row.operator("sims4.rename_lot", text="", icon='GREASEPENCIL')
            row.operator("sims4.toggle_lot", text="", icon='HIDE_ON' if lot_hidden(context, lot) else 'HIDE_OFF')
            if delete_ask_active(lot.name):
                sub = row.row(align=True)
                sub.alert = True
                sub.operator("sims4.delete_lot", text="", icon='QUESTION')
            else:
                row.operator("sims4.delete_lot_ask", text="", icon='TRASH')

            row = box_lot.row(align=True)
            row.operator("sims4.level_step", text="Page Down", icon='TRIA_DOWN').direction = -1
            row.operator("sims4.level_step", text="Page Up", icon='TRIA_UP').direction = 1

            col_list = box_lot.column(align=True)
            for label, col in reversed(lot_storeys(lot)):
                has_objs = bool(col.objects) or any(ch.objects for ch in col.children)
                row = col_list.row(align=True)
                row.enabled = has_objs
                hidden = storey_hidden(context, col) if has_objs else False
                op = row.operator(
                    "sims4.toggle_level",
                    text=label,
                    icon='HIDE_ON' if hidden else 'HIDE_OFF',
                    depress=has_objs and not hidden,
                )
                op.collection = col.name

        box_lot.separator(factor=0.3)
        box_lot.operator("sims4.clear_parsed", icon='TRASH')
