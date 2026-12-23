# -*- coding: utf-8 -*-

import os

import bpy

from .config import (
    DEFAULT_CACHE_DIR,
    DEFAULT_GAME_ROOT,
    DEFAULT_SCAN_WORKERS,
    DEFAULT_SKIP_DIRS,
)
from .core.pkg_reader import cache_status_line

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
    return os.path.join(cache_dir(), "sims4_pkg_index_v2.sqlite")


def dds_cache_dir() -> str:
    d = os.path.join(cache_dir(), "dds")
    os.makedirs(d, exist_ok=True)
    return d


def game_root() -> str:
    p = get_prefs()
    raw = bpy.path.abspath(p.game_root) if (p and p.game_root) else ""
    return raw.strip()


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
        name="Skip Game Subfolders (optional, caution)",
        description="Subfolder names inside the game folder to skip when scanning. Skipped content will not be imported.",
        default=DEFAULT_SKIP_DIRS,
    )
    cache_dir: bpy.props.StringProperty(
        name="Cache Folder",
        description="Where to store the package index database and cached textures (auto-detected in Blender user folder)",
        subtype='DIR_PATH',
        default=_default_cache_dir(),
    )

    def draw(self, context):
        from .importer import _RUN

        layout = self.layout
        busy = bool(_RUN.get("active"))

        # Block 1: Game path and exclusions
        box_game = layout.box()
        box_game.label(text="The Sims 4 Game", icon='FILE_FOLDER')
        col = box_game.column()
        col.use_property_split = True
        col.use_property_decorate = False
        col.prop(self, "game_root")
        col.prop(self, "skip_dirs")

        # Block 2: Cache and one-time scan
        box_cache = layout.box()
        box_cache.label(text="Game Resource Cache", icon='PACKAGE')
        col2 = box_cache.column()
        col2.use_property_split = True
        col2.use_property_decorate = False
        col2.prop(self, "cache_dir")

        box_cache.separator(factor=0.5)
        db = cache_path()
        has_db = os.path.isfile(db)
        box_cache.label(
            text=cache_status_line(db),
            icon='CHECKMARK' if has_db else 'ERROR',
        )

        if busy and _RUN.get("kind") == "scan":
            draw_progress_bar(box_cache, _RUN.get("frac", 0.0), _RUN.get("text", "Scanning..."))

        row_btn = box_cache.row()
        row_btn.scale_y = 1.25
        row_btn.enabled = not busy
        btn_label = "Rescan Game" if has_db else "Scan Game"
        row_btn.operator("sims4.scan_game", text=btn_label, icon='FILE_REFRESH')
