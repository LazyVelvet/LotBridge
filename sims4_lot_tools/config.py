# -*- coding: utf-8 -*-

VERSION = "0.4.0"

DEFAULT_GAME_ROOT = ""
DEFAULT_USE_EXTRA_DLC = False
DEFAULT_EXTRA_DLC_DIR = ""
DEFAULT_USE_MODS = False
DEFAULT_MODS_ROOT = ""
DEFAULT_MAX_CC_TEXTURE_SIZE = 1024
DEFAULT_CACHE_DIR = ""
DEFAULT_SCAN_WORKERS = 2

LOT_PRESETS = [
    ("20x15", "20 x 15", "20 by 15"),
    ("20x20", "20 x 20", "20 by 20"),
    ("30x20", "30 x 20", "30 by 20"),
    ("30x30", "30 x 30", "30 by 30"),
    ("40x20", "40 x 20", "40 by 20"),
    ("40x30", "40 x 30", "40 by 30"),
    ("40x40", "40 x 40", "40 by 40"),
    ("50x40", "50 x 40", "50 by 40"),
    ("50x50", "50 x 50", "50 by 50"),
    ("64x64", "64 x 64", "64 by 64"),
]
LOT_PRESETS_EXTRA = []

COLLECTION_GRID = "Sims4_Lot_Grid"
COLLECTION_ROOT = "Blueprint Parser"

PROP_LEVELS = "sims4_levels"
PROP_LABELS = "sims4_labels"
PROP_AUTO = "sims4_autoname"
PROP_TITLE = "sims4_title"

SCALE = 1.0
DEFAULT_LEVEL_HEIGHT = 3.0
WELD_LEVEL0 = True

FOUNTAIN_KIND = 2
POOL_KIND = 3
FOUNTAIN_BODY_H = 0.375

DEFAULT_WALL_TYPE = 0xB76D4997A19D6098
ROOF_WALL_TYPE = 0xC8FBCFC530F5246A
REPLACE_WALL_TYPE = 0x587A4A50BB0B5C53
POOL_WALL_TYPE = 0xE2E6DC49C73ED2D5

WALL_HALF_THICK = 0.075
SLAB_THICK = 0.25
CEIL_DROP = 0.15
SKIRT_INSET = 0.005
WALL_TOP_DROP = 0.01
ROOF_SLAB_THICK = 0.25

TRIM_X_OFFSET_FOUND = 0.01
TRIM_X_OFFSET_PLAT = 0.05
TRIM_X_OFFSET_FRIEZE = 0.0825
TRIM_X_OFFSET_EXT = 0.05
TRIM_X_OFFSET_HALFWALL = 0.09
TRIM_X_OFFSET_POOL = 0.09
POOL_WATER_DROP = 0.125
POOL_FND_TERRAIN_EPS = 0.015
EMPTY_FRIEZE_INST = 0x1F1E
DEFAULT_EXT_TRIM_INST = 0x1DEC

CURVED_ARC_SEGS_BY_RADIUS = {2: 8, 4: 12, 6: 18}
CURVED_JUNCTION_GUARD_M = 0.1
CURVED_VENT_ARC_FACTOR = 3.0 / 3.141592653589793

ROOF_STYLE_FALLBACK = {
    0x0144D: (1, 0, 0),
    0x0144F: (2, 0, 0),
    0x01B03: (5, 0, 0),
    0x029DC: (6, 0, 0),
    0x07DD4: (1, 1, 0),
    0x07DD5: (5, 1, 0),
    0x07DD6: (6, 1, 0),
    0x07DD7: (2, 1, 0),
    0x282AC: (7, 0, 6),
    0x282AD: (7, 0, 8),
    0x282AE: (7, 0, 5),
    0x282B8: (7, 0, 0),
}

PARTITION_HEIGHT_FALLBACK = {
    0x16F18: 0.25, 0x16E78: 0.50, 0x16F19: 0.75, 0x16F1A: 1.00, 0x16F1B: 1.25,
    0x16E76: 1.50, 0x16F1C: 1.75, 0x16F1D: 2.00, 0x16F1E: 2.25, 0x16E77: 2.50,
    0x16F1F: 2.75, 0x3E04A: 2.90, 0x3F9E5: 3.00, 0x3F9E6: 3.25, 0x31A16: 3.50,
    0x3F9E7: 3.75, 0x3F9E8: 4.00, 0x3F9E9: 4.25, 0x31A02: 4.50, 0x3E04B: 4.75,
}
STILT_FOUNDATION_STUB = {
    0x391D2,
}

BASE_GRASS_COLOR = (0.16, 0.30, 0.10, 1.0)
TERRAIN_GRID_COLOR = (0.85, 0.85, 0.85, 0.7)
WATER_COLOR = (0.12, 0.48, 0.65, 0.62)
STAIR_STEP_H = 0.25
STAIR_TERRAIN_GAP_M = 0.01
CLOSED_BASEMENT_TERRAIN_LIFT_M = 0.01

CATEGORY_COLORS = {
    "terrain": BASE_GRASS_COLOR,
    "ponds": WATER_COLOR,
    "walls": (0.88, 0.88, 0.86, 1.0),
    "partitions": (0.80, 0.82, 0.86, 1.0),
    "floors": (0.76, 0.73, 0.68, 1.0),
    "wall_top_caps": (0.076, 0.130, 0.309, 1.0),  # approx sRGB (78, 101, 151) -> linear placeholder
    "slab_edges": (0.283, 0.287, 0.296, 1.0),     # approx sRGB (144, 145, 147) -> linear placeholder
    "ceilings": (0.90, 0.90, 0.90, 1.0),
    "foundation": (0.52, 0.50, 0.48, 1.0),
    "platforms": (0.64, 0.60, 0.55, 1.0),
    "stairs": (0.68, 0.54, 0.38, 1.0),
    "railings": (0.46, 0.36, 0.26, 1.0),
    "ladders": (0.58, 0.45, 0.32, 1.0),
    "fence": (0.48, 0.42, 0.34, 1.0),
    "spandrel": (0.82, 0.78, 0.70, 1.0),
    "gates": (0.52, 0.36, 0.24, 1.0),
    "columns": (0.86, 0.84, 0.78, 1.0),
    "openings": (0.76, 0.72, 0.66, 1.0),
    "objects": (0.74, 0.70, 0.64, 1.0),
    "roofs": (0.56, 0.30, 0.24, 1.0),
    "roof_underside": (0.132868, 0.132868, 0.132868, 1.0),
    "roof_trims": (0.86, 0.84, 0.80, 1.0),
    "roof_walls": (0.85, 0.84, 0.80, 1.0),
    "roof_glass": (0.62, 0.82, 0.90, 0.42),
    "fnd_trims": (0.48, 0.45, 0.42, 1.0),
    "fnd_stilts": (0.44, 0.34, 0.24, 1.0),
    "plat_trims": (0.62, 0.56, 0.48, 1.0),
    "friezes": (0.86, 0.82, 0.74, 1.0),
    "ext_trims": (0.82, 0.78, 0.72, 1.0),
    "hw_trims": (0.76, 0.78, 0.84, 1.0),
    "pool_water": (0.14, 0.62, 0.80, 0.58),
    "pool_floors": (0.36, 0.64, 0.78, 1.0),
    "pool_walls": (0.42, 0.68, 0.80, 1.0),
    "pool_trims": (0.84, 0.84, 0.80, 1.0),
    "fountain_trims": (0.76, 0.74, 0.68, 1.0),
}
