# -*- coding: utf-8 -*-
bl_info = {
    "name": "LotBridge for The Sims 4",
    "author": "LazyVelvet",
    "version": (0, 4, 0),
    "blender": (3, 4, 0),
    "location": "View3D > Sidebar > LotBridge",
    "description": "Import The Sims 4 lots from .blueprint with CC/Mods support: architecture, curved walls, exterior, objects, vegetation, and DST/MATD textures",
    "category": "Import-Export",
}

if "bpy" in locals():
    import sys
    for _name in [n for n in list(sys.modules) if n.startswith(__name__ + ".")]:
        sys.modules.pop(_name, None)
        if _name.count(".") == __name__.count(".") + 1:
            globals().pop(_name.rsplit(".", 1)[-1], None)

try:
    import bpy
except ImportError:
    bpy = None

if bpy is not None:
    from . import operators, panels, prefs, scene

    classes = (
        prefs.Sims4Prefs,
        operators.SIMS4_OT_ScanGame,
        operators.SIMS4_OT_ScanMods,
        operators.SIMS4_OT_ImportBlueprint,
        operators.SIMS4_OT_ToggleImportCat,
        operators.SIMS4_OT_ClearParsed,
        operators.SIMS4_OT_LevelStep,
        operators.SIMS4_OT_ToggleLevel,
        operators.SIMS4_OT_RenameLot,
        operators.SIMS4_OT_ToggleLot,
        operators.SIMS4_OT_SelectLot,
        operators.SIMS4_OT_LotStep,
        operators.SIMS4_OT_DeleteLotAsk,
        operators.SIMS4_OT_DeleteLot,
        panels.SIMS4_MT_lot_list,
        panels.SIMS4_OT_ModsChangedHint,
        panels.SIMS4_PT_ParserPanel,
    )
else:
    classes = ()

addon_keymaps = []


def _update_ceiling_backface(self, _context):
    bf = bool(self.sims4_ceiling_backface)
    for m in bpy.data.materials:
        if m.get("sims4_ceiling") or m.name.startswith("S4mat_Geom_ceilings"):
            m.use_backface_culling = bf
            try:
                m.use_backface_culling_shadow = bf
            except Exception:
                pass


def _update_show_ceilings(self, _context):
    show = bool(self.sims4_show_ceilings)
    for obj in bpy.data.objects:
        if obj.get("sims4_cat") == "ceilings":
            try:
                obj.hide_set(not show)
            except RuntimeError:
                pass
            obj.hide_viewport = not show


def _update_terrain_grid(self, _context):
    show = bool(self.sims4_show_terrain_grid)
    for obj in bpy.data.objects:
        if obj.get("sims4_terrain_grid"):
            obj.hide_set(not show)
            obj.hide_viewport = not show


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.Scene.sims4_active_lot = bpy.props.EnumProperty(
        name="Lot", items=scene.lot_enum_items, update=scene.on_active_lot_changed,
    )
    bpy.types.Scene.sims4_lot_counter = bpy.props.IntProperty(default=0)
    bpy.types.Scene.sims4_disabled_cats = bpy.props.StringProperty(default="")
    bpy.types.Scene.sims4_cats_expanded = bpy.props.BoolProperty(
        name="Categories",
        description="Expand or collapse the list of supported import categories",
        default=False,
    )
    bpy.types.Scene.sims4_show_ceilings = bpy.props.BoolProperty(
        name="Show Ceilings",
        description="Show or hide all ceiling objects (sims4_cat == 'ceilings') in the viewport, including Solid mode",
        default=True,
        update=_update_show_ceilings,
    )
    bpy.types.Scene.sims4_ceiling_backface = bpy.props.BoolProperty(
        name="Backface Culling for Ceilings",
        description="Hide the back (top) side of ceilings in Solid and Material Preview / EEVEE",
        default=True,
        update=_update_ceiling_backface,
    )
    bpy.types.Scene.sims4_show_terrain_grid = bpy.props.BoolProperty(
        name="Sims 4 Grid Overlay",
        description="Show the 1×1 m build grid and 0.5 m dashed lines over the terrain",
        default=True,
        update=_update_terrain_grid,
    )
    wm = bpy.context.window_manager
    kc = wm.keyconfigs.addon if wm else None
    if kc:
        km = kc.keymaps.new(name='3D View', space_type='VIEW_3D')
        for key, d in (('PAGE_UP', 1), ('PAGE_DOWN', -1)):
            kmi = km.keymap_items.new("sims4.level_step", key, 'PRESS')
            kmi.properties.direction = d
            addon_keymaps.append((km, kmi))


def unregister():
    try:
        from .core.pkg_reader import close_global_mods_store, close_global_store
        from .core.catalogs import clear_catalog_cache
        clear_catalog_cache()
        close_global_mods_store()
        close_global_store()
    except Exception:
        pass
    for km, kmi in addon_keymaps:
        km.keymap_items.remove(kmi)
    addon_keymaps.clear()
    for p in (
        "sims4_active_lot",
        "sims4_lot_counter",
        "sims4_disabled_cats",
        "sims4_cats_expanded",
        "sims4_show_ceilings",
        "sims4_ceiling_backface",
        "sims4_show_terrain_grid",
    ):
        if hasattr(bpy.types.Scene, p):
            delattr(bpy.types.Scene, p)
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
