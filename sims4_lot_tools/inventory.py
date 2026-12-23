# -*- coding: utf-8 -*-

from collections import Counter
from typing import Dict, List


def lot_inventory(lot) -> Dict[str, int]:
    kinds = Counter(getattr(b, "kind", None) for b in lot.blocks)
    inv = {
        "walls": len(lot.walls),
        "partitions": len(lot.partitions),
        "arcs": len(lot.arcs),
        "floors": sum(1 for b in lot.blocks if getattr(b, "kind", None) == 0),
        "foundation": sum(1 for b in lot.blocks if getattr(b, "kind", None) == 0 and getattr(b, "contours", None)),
        "roofs": len(lot.roofs),
        "fence": len(lot.fences),
        "spandrel": len(lot.spandrels),
        "pools": len(lot.pool_walls) + sum(1 for b in lot.blocks if getattr(b, "kind", None) in (2, 3)),
        "stairs": len(lot.stairs or []) + len(lot.ladders or []),
        "objects": len(lot.objects),
        "terrain": 1 if lot.heightmap is not None else 0,
        "ponds": 1 if getattr(lot, "pond_cutout_q", None) is not None else 0,
    }
    inv["_block_kinds"] = dict(kinds)
    return inv


def inventory_text(inv: Dict[str, int]) -> str:
    return ", ".join(f"{k}={v}" for k, v in inv.items() if not k.startswith("_") and v)
