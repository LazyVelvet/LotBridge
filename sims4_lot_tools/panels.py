# -*- coding: utf-8 -*-

import bpy

from . import bl_info
from .importer import _RUN
from .pipeline import REGISTRY

_UI_VERSION = ".".join(str(x) for x in bl_info["version"])
from .prefs import draw_progress_bar
from .scene import (
    active_lot,
    delete_ask_active,
    lot_hidden,
    lot_storeys,
    lot_title,
    lots_in_scene,
    storey_hidden,
)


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

        if busy:
            draw_progress_bar(layout, _RUN.get("frac", 0.0), _RUN.get("text", "Processing..."))

        row_imp = layout.row()
        row_imp.enabled = not busy
        row_imp.operator("sims4.import_blueprint", icon='FILE')

        sp = context.space_data
        if sp is not None and sp.type == 'VIEW_3D':
            col = layout.column(align=True)
            show_ceil = bool(getattr(sc, "sims4_show_ceilings", True))
            col.prop(
                sc,
                "sims4_show_ceilings",
                text="Show Ceilings",
                icon='HIDE_OFF' if show_ceil else 'HIDE_ON',
            )
            col.prop(sc, "sims4_show_terrain_grid", text="Sims 4 Grid Overlay")

        cats_open = bool(getattr(sc, "sims4_cats_expanded", False))
        box_cats = layout.box()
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

        lots = lots_in_scene()
        if lots:
            lot = active_lot(context)
            idx = lots.index(lot)
            box = layout.box()
            box.label(text="Lot & Levels")
            row = box.row(align=True)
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

            row = box.row(align=True)
            row.operator("sims4.level_step", text="Page Down", icon='TRIA_DOWN').direction = -1
            row.operator("sims4.level_step", text="Page Up", icon='TRIA_UP').direction = 1

            col_list = box.column(align=True)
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

        layout.separator()
        layout.operator("sims4.clear_parsed", icon='TRASH')
