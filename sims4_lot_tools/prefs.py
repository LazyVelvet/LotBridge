# -*- coding: utf-8 -*-

import os

import bpy

from .config import (
    DEFAULT_CACHE_DIR,
    DEFAULT_GAME_ROOT,
    DEFAULT_MAX_CC_TEXTURE_SIZE,
    DEFAULT_MODS_ROOT,
    DEFAULT_SCAN_WORKERS,
    DEFAULT_SKIP_DIRS,
    DEFAULT_USE_MODS,
)
from .core.pkg_reader import (
    GAME_INDEX_FILENAME,
    MODS_INDEX_FILENAME,
    cache_status_line,
    mods_cache_status_line,
)

ROOT = __package__


def get_prefs():
    try:
        return bpy.context.preferences.addons[ROOT].preferences
    except Exception:
        return None


def _default_cache_dir() -> str:
    return DEFAULT_CACHE_DIR or bpy.utils.user_resource('CONFIG', path="sims4_lot_tools_cache", create=False)


def cache_dir() -> str:
    p = get_prefs()
    d = bpy.path.abspath(p.cache_dir) if (p and getattr(p, "cache_dir", "")) else ""
    if not d:
        d = _default_cache_dir()
    os.makedirs(d, exist_ok=True)
    return d


def cache_path() -> str:
    return os.path.join(cache_dir(), GAME_INDEX_FILENAME)


def mods_cache_path() -> str:
    return os.path.join(cache_dir(), MODS_INDEX_FILENAME)


def dds_cache_dir() -> str:
    d = os.path.join(cache_dir(), "dds")
    os.makedirs(d, exist_ok=True)
    return d


def dds_mods_cache_dir() -> str:
    d = os.path.join(cache_dir(), "dds_mods")
    os.makedirs(d, exist_ok=True)
    return d


def game_root() -> str:
    p = get_prefs()
    raw = bpy.path.abspath(p.game_root) if (p and p.game_root) else ""
    return raw.strip()


def use_mods() -> bool:
    mr = mods_root()
    return bool(mr and os.path.isdir(mr))


def mods_root() -> str:
    p = get_prefs()
    raw = bpy.path.abspath(p.mods_root) if (p and getattr(p, "mods_root", "")) else ""
    return raw.strip()


def max_cc_texture_size() -> int:
    p = get_prefs()
    if not p:
        return DEFAULT_MAX_CC_TEXTURE_SIZE
    raw = getattr(p, "max_cc_texture_size", str(DEFAULT_MAX_CC_TEXTURE_SIZE))
    try:
        v = int(raw)
    except (TypeError, ValueError):
        v = DEFAULT_MAX_CC_TEXTURE_SIZE
    return max(0, v)


def skip_dirs():
    p = get_prefs()
    raw = p.skip_dirs if p else DEFAULT_SKIP_DIRS
    return [s.strip() for s in str(raw).split(",") if s.strip()]


def scan_workers() -> int:
    return DEFAULT_SCAN_WORKERS


def draw_progress_bar(layout, frac: float, text: str):
    frac = max(0.0, min(1.0, float(frac)))
    pct = int(frac * 100)
    box = layout.box()
    if hasattr(box, "progress"):
        box.progress(factor=frac, type='BAR', text=f"{text} ({pct}%)")
    else:
        filled = int(round(frac * 20))
        bar = "█" * filled + "░" * (20 - filled)
        box.label(text=f"{text} ({pct}%)", icon='TIME')
        box.label(text=bar)
    box.label(text="Esc to cancel", icon='CANCEL')


class Sims4Prefs(bpy.types.AddonPreferences):
    bl_idname = ROOT

    game_root: bpy.props.StringProperty(
        name="Game Folder",
        description="Root folder of The Sims 4 installation (containing Data, Delta, EP*, etc.)",
        subtype='DIR_PATH',
        default=DEFAULT_GAME_ROOT,
    )
    skip_dirs: bpy.props.StringProperty(
        name="Skip Game Subfolders",
        description="Optional subfolder names inside the game folder to skip when scanning (comma-separated). Does not affect Mods.",
        default=DEFAULT_SKIP_DIRS,
    )
    cache_dir: bpy.props.StringProperty(
        name="Cache Folder",
        description="Folder for both game and CC index databases and cached textures (dds/ and dds_mods/)",
        subtype='DIR_PATH',
        default=_default_cache_dir(),
    )
    show_advanced: bpy.props.BoolProperty(
        name="Advanced",
        description="Show optional cache folders and game subfolder exclusions",
        default=False,
    )
    use_mods: bpy.props.BoolProperty(
        name="Include Mods / CC",
        description="Legacy flag (Mods are now enabled automatically when Mods Folder is set)",
        default=DEFAULT_USE_MODS,
    )
    mods_root: bpy.props.StringProperty(
        name="Mods Folder",
        description="Optional path to The Sims 4 Mods folder (containing .package files and optional Resource.cfg). Leave empty to disable CC.",
        subtype='DIR_PATH',
        default=DEFAULT_MODS_ROOT,
    )
    max_cc_texture_size: bpy.props.EnumProperty(
        name="Max CC Texture Size",
        description="Lower it if Blender runs out of video memory",
        items=[
            ("512", "512 px (Low VRAM)", "Downscale CC textures larger than 512 px"),
            ("1024", "1024 px (Balanced)", "Downscale CC textures larger than 1024 px"),
            ("2048", "2048 px (High)", "Downscale CC textures larger than 2048 px"),
            ("4096", "4096 px (Ultra)", "Downscale CC textures larger than 4096 px"),
            ("0", "Original (No Limit)", "Keep original CC texture resolution without downscaling"),
        ],
        default=str(DEFAULT_MAX_CC_TEXTURE_SIZE) if str(DEFAULT_MAX_CC_TEXTURE_SIZE) in ("0", "512", "1024", "2048", "4096") else "1024",
    )

    def draw(self, context):
        from .importer import _RUN

        layout = self.layout
        busy = bool(_RUN.get("active"))
        run_kind = _RUN.get("kind", "")
        g_root = game_root()
        has_game_dir = bool(g_root and os.path.isdir(g_root))
        m_root = mods_root()
        has_mods_dir = bool(m_root and os.path.isdir(m_root))

        # Section 1: Game
        box_game = layout.box()
        box_game.label(text="Game", icon='FILE_FOLDER')
        col_g = box_game.column(align=False)
        col_g.use_property_split = True
        col_g.use_property_decorate = False
        col_g.prop(self, "game_root")

        db = cache_path()
        has_db = os.path.isfile(db)
        if busy and run_kind == "scan":
            draw_progress_bar(box_game, _RUN.get("frac", 0.0), _RUN.get("text", "Scanning game..."))
        else:
            box_game.label(
                text=cache_status_line(db),
                icon='CHECKMARK' if has_db else 'ERROR',
            )

        # Section 2: CC / Mods
        box_cc = layout.box()
        box_cc.label(text="CC", icon='MODIFIER')
        col_c = box_cc.column(align=False)
        col_c.use_property_split = True
        col_c.use_property_decorate = False
        col_c.prop(self, "mods_root")
        sub_cc = col_c.row()
        sub_cc.enabled = has_mods_dir
        sub_cc.prop(self, "max_cc_texture_size")

        if has_mods_dir:
            mods_db = mods_cache_path()
            has_mods_db = os.path.isfile(mods_db)
            if busy and run_kind == "scan_mods":
                draw_progress_bar(box_cc, _RUN.get("frac", 0.0), _RUN.get("text", "Scanning Mods..."))
            else:
                box_cc.label(
                    text=mods_cache_status_line(mods_db),
                    icon='CHECKMARK' if has_mods_db else 'ERROR',
                )
        else:
            box_cc.label(text="CC off (no Mods folder)", icon='INFO')

        # Collapsible Advanced section (above Scan button)
        adv = layout.box()
        adv.prop(
            self,
            "show_advanced",
            icon='TRIA_DOWN' if self.show_advanced else 'TRIA_RIGHT',
            emboss=False,
        )
        if self.show_advanced:
            col_a = adv.column(align=False)
            col_a.use_property_split = True
            col_a.use_property_decorate = False
            col_a.prop(self, "skip_dirs")
            col_a.prop(self, "cache_dir")

        # Bottom action button: Scan Game & CC / Scan Game (disabled if Game Folder is missing)
        row_btn = layout.row()
        row_btn.scale_y = 1.3
        row_btn.enabled = (not busy) and has_game_dir
        btn_label = "Scan Game & CC" if has_mods_dir else "Scan Game"
        row_btn.operator("sims4.scan_game", text=btn_label, icon='FILE_REFRESH')
        hint = layout.row()
        hint.alignment = 'CENTER'
        hint.label(text="Rescan after adding CC or game updates")
