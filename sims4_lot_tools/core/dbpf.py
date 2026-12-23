# -*- coding: utf-8 -*-

import os
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np

COMP_NONE = 0x0000
COMP_DELETED = 0xFFE0
COMP_ZLIB = 0x5A42
COMP_REFPACK = 0xFFFF

_SAFE_SKIP_PREFIXES = (
    "strings_", "sound", "audio", "vo_", "music", "thumbnails", "magalog",
)
_SKIP_TECH_DIRS = frozenset(("__installer", "support", "game", "cache", "cachestr"))


def package_priority(rel_path: str, is_extra_dlc: bool = False) -> int:
    low = rel_path.replace("\\", "/").lower()
    if "/mods/" in low or low.startswith("mods/"):
        return 500
    base = low.rsplit("/", 1)[-1]
    if base in ("simulationpreload.package", "clipheader.package"):
        return -17 if is_extra_dlc else -15
    is_delta = ("/delta/" in low) or low.startswith("delta/") or ("deltabuild" in base)
    if is_extra_dlc:
        return -22 if is_delta else -32
    if is_delta:
        return -20
    return -30


def collect_packages(
    game_root: str,
    skip_dirs: Iterable[str] = (),
    use_extra_dlc: bool = False,
    extra_dlc_dir: str = "",
) -> List[Tuple[str, int, bool]]:
    skip_set = {s.strip().lower() for s in skip_dirs if s and s.strip()}
    seen_norm: Set[str] = set()
    found: List[Tuple[str, int, bool]] = []

    def walk_root(root_dir: str, is_extra: bool):
        if not root_dir or not os.path.isdir(root_dir):
            return
        norm_root = os.path.normpath(root_dir)
        for cur, dirs, files in os.walk(norm_root):
            cur_norm = os.path.normpath(cur)
            if not is_extra and cur_norm == norm_root:
                dirs[:] = [d for d in dirs if d.lower() not in skip_set]
            dirs[:] = [d for d in dirs if d.lower() not in _SKIP_TECH_DIRS]
            for fn in files:
                low = fn.lower()
                if not low.endswith(".package"):
                    continue
                if any(low.startswith(pref) for pref in _SAFE_SKIP_PREFIXES):
                    continue
                if "cas" in low and "build" not in low:
                    continue
                full = os.path.join(cur, fn)
                key = os.path.normcase(os.path.normpath(full))
                if key in seen_norm:
                    continue
                seen_norm.add(key)
                rel = os.path.relpath(full, norm_root)
                prio = package_priority(rel, is_extra_dlc=is_extra)
                found.append((full, prio, is_extra))

    walk_root(game_root, is_extra=False)
    if use_extra_dlc and extra_dlc_dir:
        walk_root(extra_dlc_dir, is_extra=True)

    found.sort(key=lambda item: (item[1], item[0].lower()))
    return found


def refpack_decompress(src: bytes) -> bytes:
    n = len(src)
    if n < 5:
        return b""
    flags = src[0]
    pos = 6 if (flags & 0x80) else 5
    out = bytearray()
    while pos < n:
        c = src[pos]
        pos += 1
        if c < 0x80:
            c2 = src[pos]
            pos += 1
            plain = c & 3
            copy = ((c & 0x1C) >> 2) + 3
            off = ((c & 0x60) << 3) + c2 + 1
        elif c < 0xC0:
            c2, c3 = src[pos], src[pos + 1]
            pos += 2
            plain = (c2 >> 6) & 3
            copy = (c & 0x3F) + 4
            off = ((c2 & 0x3F) << 8) + c3 + 1
        elif c < 0xE0:
            c2, c3, c4 = src[pos], src[pos + 1], src[pos + 2]
            pos += 3
            plain = c & 3
            copy = ((c & 0x0C) << 6) + c4 + 5
            off = ((c & 0x10) << 12) + (c2 << 8) + c3 + 1
        elif c < 0xFC:
            plain = ((c & 0x1F) << 2) + 4
            copy = 0
            off = 0
        else:
            plain = c & 3
            copy = 0
            off = 0
        if plain:
            out += src[pos:pos + plain]
            pos += plain
        if copy:
            s = len(out) - off
            if off >= copy:
                out += out[s:s + copy]
            else:
                for i in range(copy):
                    out.append(out[s + i])
        if c >= 0xFC:
            break
    return bytes(out)


def unpack_dbpf_entry(raw: bytes, comp: int) -> Optional[bytes]:
    if comp == COMP_NONE:
        return raw
    if comp == COMP_ZLIB:
        return zlib.decompress(raw)
    if comp == COMP_REFPACK:
        return refpack_decompress(raw)
    return None


def read_resource_bytes(file_handle, offset: int, comp_size: int, comp: int) -> Optional[bytes]:
    file_handle.seek(offset)
    raw = file_handle.read(comp_size)
    return unpack_dbpf_entry(raw, comp)


def read_dbpf_index_filtered(
    path: str,
    wanted_types_arr: Optional[np.ndarray] = None,
    wanted_types_set: Optional[Set[int]] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    try:
        with open(path, "rb") as f:
            head = f.read(96)
            if len(head) < 96 or head[:4] != b"DBPF":
                return None
            ver = struct.unpack_from("<I", head, 4)[0]
            if ver >= 3:
                return None
            count = struct.unpack_from("<I", head, 0x24)[0]
            if count == 0 or count >= 0x7FFFFFF:
                return None
            idx_size = struct.unpack_from("<I", head, 0x2C)[0]
            idx_pos = struct.unpack_from("<Q", head, 0x40)[0] or struct.unpack_from("<I", head, 0x28)[0]
            f.seek(idx_pos)
            buf = f.read(idx_size) if idx_size else f.read()
    except OSError:
        return None

    if len(buf) < 4:
        return None

    flags = struct.unpack_from("<I", buf, 0)[0]
    pos = 4
    const: Dict[str, int] = {}
    for bit, name in ((1, "type"), (2, "group"), (4, "hi")):
        if flags & bit:
            if pos + 4 > len(buf):
                return None
            const[name] = struct.unpack_from("<I", buf, pos)[0]
            pos += 4

    if "type" in const and wanted_types_set is not None and const["type"] not in wanted_types_set:
        return None

    fields = [(n, "<u4") for n in ("type", "group", "hi") if n not in const]
    fields += [("lo", "<u4"), ("off", "<u4"), ("size", "<u4"), ("mem", "<u4"), ("comp", "<u2"), ("cm", "<u2")]
    dt = np.dtype(fields)
    if pos + count * dt.itemsize > len(buf):
        return None

    arr = np.frombuffer(buf, dtype=dt, count=count, offset=pos)
    if "type" in arr.dtype.names:
        typ = arr["type"]
        if wanted_types_arr is not None:
            mask = np.isin(typ, wanted_types_arr)
            if not np.any(mask):
                return None
            arr = arr[mask]
            typ = arr["type"]
    else:
        typ = np.full(len(arr), const["type"], dtype=np.uint32)

    n_hits = len(arr)
    if n_hits == 0:
        return None

    grp = arr["group"] if "group" in arr.dtype.names else np.full(n_hits, const["group"], dtype=np.uint32)
    hi = arr["hi"] if "hi" in arr.dtype.names else np.full(n_hits, const["hi"], dtype=np.uint32)
    inst = (hi.astype(np.uint64) << np.uint64(32)) | arr["lo"].astype(np.uint64)
    off = arr["off"]
    size = arr["size"] & np.uint32(0x7FFFFFFF)
    comp = arr["comp"].copy()

    del_mask = (size == 1) & (arr["mem"] == np.uint32(0xFFFFFFFF))
    if np.any(del_mask):
        comp[del_mask] = np.uint16(COMP_DELETED)

    return (typ, grp, inst, off, size, comp)


def scan_packages(
    pkg_list: List[Tuple[str, int, bool]],
    wanted_types: Iterable[int],
    max_workers: int = 2,
    progress: Optional[Callable[[str, float], None]] = None,
    cancel: Optional[Callable[[], bool]] = None,
) -> Tuple[List[Tuple[int, str, int, bool]], Dict[Tuple[int, int, int], Tuple[int, int, int, int]]]:
    total = len(pkg_list)
    if total == 0:
        return [], {}

    wanted_set = {int(t) for t in wanted_types}
    wanted_arr = np.array(sorted(wanted_set), dtype=np.uint32)
    per_pkg: List[Optional[tuple]] = [None] * total

    def _worker(idx: int):
        if cancel and cancel():
            return idx, None
        return idx, read_dbpf_index_filtered(pkg_list[idx][0], wanted_arr, wanted_set)

    done = 0
    workers = max(1, min(int(max_workers), 4, total))
    if workers == 1:
        for i in range(total):
            if cancel and cancel():
                raise InterruptedError("Cancelled by user")
            _, res = _worker(i)
            per_pkg[i] = res
            done += 1
            if progress and (done % 10 == 0 or done == total):
                progress(f"Scanning packages: {done}/{total}", 0.70 * (done / total))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for idx, res in pool.map(_worker, range(total)):
                if cancel and cancel():
                    raise InterruptedError("Cancelled by user")
                per_pkg[idx] = res
                done += 1
                if progress and (done % 10 == 0 or done == total):
                    progress(f"Scanning packages: {done}/{total}", 0.70 * (done / total))

    if progress:
        progress("Merging index by priority...", 0.75)

    used_pkgs: List[Tuple[int, str, int, bool]] = []
    merged: Dict[Tuple[int, int, int], Tuple[int, int, int, int]] = {}
    for orig_idx, rec in enumerate(per_pkg):
        if cancel and cancel():
            raise InterruptedError("Cancelled by user")
        if rec is None:
            continue
        t_arr, g_arr, i_arr, o_arr, s_arr, c_arr = rec
        new_pid = len(used_pkgs)
        p_path, p_prio, p_extra = pkg_list[orig_idx]
        used_pkgs.append((new_pid, p_path, p_prio, p_extra))
        for t, g, inst, off, sz, comp in zip(
            t_arr.tolist(), g_arr.tolist(), i_arr.tolist(),
            o_arr.tolist(), s_arr.tolist(), c_arr.tolist(),
        ):
            key = (t, inst, g)
            if comp == COMP_DELETED:
                merged.pop(key, None)
            else:
                merged[key] = (new_pid, off, sz, comp)

    return used_pkgs, merged
