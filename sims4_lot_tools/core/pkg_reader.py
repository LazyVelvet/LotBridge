# -*- coding: utf-8 -*-

import gc
import os
import sqlite3
import threading
import time
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from .dbpf import (
    collect_packages,
    read_resource_bytes,
    scan_packages,
)

INDEX_SCHEMA_VERSION = 1

T_MODL = 0x01661233       # ModelRes
T_MLOD = 0x01D10F34
T_STAIR = 0x9A20CD1C      # CTProductStair
T_RAIL = 0x1C1CF1F7       # CTProductRailing
T_LADDER = 0xCC09004D     # CTProductLadder
T_FOUND = 0x2FAE983E      # CTProductFoundation
T_WALLTYPE = 0x9151E6BC
T_ROOF_STYLE = 0x91EDBD3E
T_ROOF_TRIM = 0xB0311D0F  # CTProductRoofTrim
T_TRIM_PROF = 0x76BCF80C
T_ROOF_MAT = 0xF1EDBD86

T_CWAL = 0xD5F0F921       # Wall paint / wallpaper
T_CFLR = 0xB4F762C9       # Floor pattern
T_CTPT = 0xEBCBB16C       # Terrain paint
T_CFEN = 0x0418FE2A       # Fence
T_CSPN = 0x3F0C529A       # Spandrel
T_CFRI = 0xA057811C
T_CEXT = 0x84C23219
T_CHWT = 0xFE33068E
T_CPLT = 0x99C07284
T_CPTR = 0xA5DFFCF3
T_CFTR = 0xE7ADA79D
T_CCOL = 0x1D6DF1CF       # Column
T_COBJ = 0x319E4F1D       # Catalog Object
T_OBJD = 0xC0DB5AE7       # Object Definition
T_FTPT = 0xD382BF57       # Footprint
T_CUTOUT = 0x07576A17
T_MTBL = 0x81CA1A10       # ModelTable (AABB)
T_MATD = 0x01D0E75D       # MaterialDefinition
T_DST = 0x00B2D882        # DST / DDS texture

ALL_INDEX_TYPES = (
    T_MODL, T_MLOD,
    T_STAIR, T_RAIL, T_LADDER, T_FOUND, T_WALLTYPE,
    T_ROOF_STYLE, T_ROOF_TRIM, T_TRIM_PROF, T_ROOF_MAT,
    T_CWAL, T_CFLR, T_CTPT,
    T_CFEN, T_CSPN, T_CFRI, T_CEXT, T_CHWT, T_CPLT, T_CPTR, T_CFTR, T_CCOL,
    T_COBJ, T_OBJD, T_FTPT, T_CUTOUT, T_MTBL, T_MATD, T_DST,
)

DEFAULT_GAME_CANDIDATES = (
    r"C:\Program Files\EA Games\The Sims 4",
    r"C:\Program Files (x86)\Origin Games\The Sims 4",
    r"D:\Games\The Sims 4",
)

_I64_SIGN = 1 << 63
_U64_MOD = 1 << 64


def _u64_to_i64(v: int) -> int:
    v = int(v) & 0xFFFFFFFFFFFFFFFF
    return v - _U64_MOD if v >= _I64_SIGN else v


def _i64_to_u64(v: int) -> int:
    return v + _U64_MOD if v < 0 else v


class ScanCancelled(Exception):
    pass


def detect_game_root(preferred: str = "") -> str:
    if preferred and os.path.isdir(preferred):
        return preferred
    for cand in DEFAULT_GAME_CANDIDATES:
        if os.path.isdir(cand):
            return cand
    return ""


def build_index_cache(
    game_root: str,
    db_path: str,
    skip_dirs: Iterable[str] = (),
    use_extra_dlc: bool = False,
    extra_dlc_dir: str = "",
    max_workers: int = 2,
    types: Iterable[int] = ALL_INDEX_TYPES,
    progress: Optional[Callable[[str, float], None]] = None,
    cancel: Optional[Callable[[], bool]] = None,
) -> dict:
    t0 = time.perf_counter()

    def _chk():
        if cancel and cancel():
            raise ScanCancelled()

    if progress:
        progress("Finding .package files...", 0.02)

    pkg_list = collect_packages(
        game_root,
        skip_dirs=skip_dirs,
        use_extra_dlc=use_extra_dlc,
        extra_dlc_dir=extra_dlc_dir,
    )
    n_main = sum(1 for _, _, ex in pkg_list if not ex)
    n_extra = sum(1 for _, _, ex in pkg_list if ex)
    _chk()

    try:
        used_pkgs, merged = scan_packages(
            pkg_list,
            wanted_types=types,
            max_workers=max_workers,
            progress=progress,
            cancel=cancel,
        )
    except InterruptedError:
        raise ScanCancelled()

    _chk()
    if progress:
        progress(f"Writing SQLite index ({len(merged)} resources)...", 0.82)

    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    tmp_db = db_path + ".tmp"
    if os.path.exists(tmp_db):
        try:
            os.remove(tmp_db)
        except OSError:
            pass

    con: Optional[sqlite3.Connection] = None
    cur: Optional[sqlite3.Cursor] = None
    try:
        con = sqlite3.connect(tmp_db)
        cur = con.cursor()
        cur.executescript("""
            PRAGMA journal_mode=OFF;
            PRAGMA synchronous=OFF;
            PRAGMA temp_store=MEMORY;
            CREATE TABLE meta (k TEXT PRIMARY KEY, v TEXT);
            CREATE TABLE pkg (
                id INTEGER PRIMARY KEY,
                path TEXT NOT NULL,
                prio INTEGER NOT NULL,
                extra INTEGER NOT NULL
            );
            CREATE TABLE res (
                type INTEGER NOT NULL,
                inst INTEGER NOT NULL,
                grp  INTEGER NOT NULL,
                pkg  INTEGER NOT NULL,
                off  INTEGER NOT NULL,
                csz  INTEGER NOT NULL,
                comp INTEGER NOT NULL,
                PRIMARY KEY (type, inst, grp)
            ) WITHOUT ROWID;
        """)

        cur.executemany(
            "INSERT INTO pkg VALUES (?,?,?,?)",
            [(pid, p, pr, 1 if ex else 0) for pid, p, pr, ex in used_pkgs],
        )

        rows = [
            (t, _u64_to_i64(inst), grp, pid, off, sz, comp)
            for (t, inst, grp), (pid, off, sz, comp) in merged.items()
        ]
        rows.sort(key=lambda r: (r[0], r[1], r[2]))
        _chk()

        if progress:
            progress("Saving index to disk...", 0.90)

        cur.executemany("INSERT INTO res VALUES (?,?,?,?,?,?,?)", rows)

        dt = round(time.perf_counter() - t0, 2)
        meta_items = {
            "schema_version": str(INDEX_SCHEMA_VERSION),
            "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "seconds": str(dt),
            "game_root": game_root,
            "skip_dirs": ",".join(s.strip() for s in skip_dirs if s and s.strip()),
            "use_extra_dlc": "1" if use_extra_dlc else "0",
            "extra_dlc_dir": extra_dlc_dir if use_extra_dlc else "",
            "pkg_total": str(len(pkg_list)),
            "pkg_used": str(len(used_pkgs)),
            "pkg_main": str(n_main),
            "pkg_extra": str(n_extra),
            "res_count": str(len(rows)),
        }
        cur.executemany("INSERT INTO meta VALUES (?,?)", list(meta_items.items()))
        con.commit()
    except Exception:
        if cur is not None:
            try:
                cur.close()
            except Exception:
                pass
            cur = None
        if con is not None:
            try:
                con.close()
            except Exception:
                pass
            con = None
        _remove_tmp_db(tmp_db)
        raise
    finally:
        if cur is not None:
            try:
                cur.close()
            except Exception:
                pass
            cur = None
        if con is not None:
            try:
                con.close()
            except Exception:
                pass
            con = None

    # Release open SQLite handles before atomic replace on Windows
    try:
        with _DB_IO_LOCK:
            close_global_store()
            _replace_db_file(tmp_db, db_path)
            _STATUS_CACHE.pop(db_path, None)
    except Exception:
        _remove_tmp_db(tmp_db)
        raise

    if progress:
        progress("Done!", 1.0)

    db_mb = round(os.path.getsize(db_path) / (1024 * 1024), 2) if os.path.isfile(db_path) else 0.0
    return {
        "seconds": dt,
        "pkg_total": len(pkg_list),
        "pkg_used": len(used_pkgs),
        "pkg_main": n_main,
        "pkg_extra": n_extra,
        "res_count": len(rows),
        "db_mb": db_mb,
    }


_STATUS_CACHE: Dict[str, Tuple[float, str]] = {}
_DB_IO_LOCK = threading.RLock()


def _remove_tmp_db(tmp_db: str):
    """Best-effort cleanup of a temporary SQLite file after an error or cancel."""
    if not tmp_db:
        return
    try:
        if os.path.exists(tmp_db):
            os.remove(tmp_db)
    except OSError:
        pass


def _replace_db_file(tmp_db: str, db_path: str):
    """Replace db_path atomically, releasing any stray handles on Windows PermissionError."""
    delays = (0.1, 0.2, 0.4)
    for attempt in range(len(delays) + 1):
        try:
            os.replace(tmp_db, db_path)
            return
        except PermissionError:
            if attempt >= len(delays):
                raise
            close_global_store()
            gc.collect()
            time.sleep(delays[attempt])


def cache_status_line(db_path: str) -> str:
    if not db_path or not os.path.isfile(db_path):
        return "Package index not created — click 'Scan Game'"
    try:
        mtime = os.path.getmtime(db_path)
    except OSError:
        return "Package index unavailable"
    cached = _STATUS_CACHE.get(db_path)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    con: Optional[sqlite3.Connection] = None
    try:
        with _DB_IO_LOCK:
            try:
                con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
                m = dict(con.execute("SELECT k, v FROM meta").fetchall())
            finally:
                if con is not None:
                    try:
                        con.close()
                    except Exception:
                        pass
                    con = None
        ver = int(m.get("schema_version", 0))
        if ver != INDEX_SCHEMA_VERSION:
            res = f"Index outdated (v{ver}, v{INDEX_SCHEMA_VERSION} required) — please rescan the game"
        else:
            extra_str = f" + {m.get('pkg_extra', '0')} DLC" if m.get("use_extra_dlc") == "1" else ""
            res = (
                f"Index v{ver}: {m.get('res_count', '?')} res., "
                f"{m.get('pkg_used', '?')}/{m.get('pkg_total', '?')} pkgs{extra_str} "
                f"({m.get('built_at', '')})"
            )
    except Exception as e:
        res = f"Index unreadable ({e}) — please rescan the game"
    _STATUS_CACHE[db_path] = (mtime, res)
    return res


class PackageStore:

    def __init__(self, db_path: str = "", game_root: str = ""):
        self.db_path = db_path
        self.game_root = detect_game_root(game_root)
        self.ready = False
        self._con: Optional[sqlite3.Connection] = None
        self._pkgs: Dict[int, str] = {}
        self._fhandles: Dict[int, object] = {}
        self._lock = threading.Lock()
        self._loc_cache: Dict[Tuple[int, int], List[Tuple[int, int, int, int, int]]] = {}
        self._meta: Dict[str, str] = {}
        self._open_db()

    def _open_db(self):
        if not self.db_path or not os.path.isfile(self.db_path):
            return
        con: Optional[sqlite3.Connection] = None
        try:
            with _DB_IO_LOCK:
                try:
                    con = sqlite3.connect(self.db_path, check_same_thread=False)
                    con.execute("PRAGMA query_only=ON")
                    m = dict(con.execute("SELECT k, v FROM meta").fetchall())
                    if int(m.get("schema_version", 0)) != INDEX_SCHEMA_VERSION:
                        return
                    pkgs = dict(con.execute("SELECT id, path FROM pkg").fetchall())
                    if not pkgs:
                        return
                    self._con = con
                    con = None
                    self._meta = m
                    self._pkgs = pkgs
                    if not self.game_root:
                        self.game_root = m.get("game_root", "")
                    self.ready = True
                finally:
                    if con is not None:
                        try:
                            con.close()
                        except Exception:
                            pass
                        con = None
        except Exception:
            self.close()

    def release_handles(self):
        with self._lock:
            for fh in self._fhandles.values():
                try:
                    fh.close()
                except Exception:
                    pass
            self._fhandles.clear()

    def close(self):
        self.release_handles()
        with self._lock:
            if self._con is not None:
                try:
                    self._con.close()
                except Exception:
                    pass
                self._con = None
            self.ready = False

    def prefetch(self, type_id: int, inst_ids: Iterable[int]):
        if not self.ready or self._con is None:
            return
        t = int(type_id)
        with self._lock:
            todo = [int(i) for i in set(inst_ids) if i is not None and (t, int(i)) not in self._loc_cache]
            if not todo:
                return
            for i in todo:
                self._loc_cache[(t, i)] = []
            i64_list = [_u64_to_i64(i) for i in todo]
            for s in range(0, len(i64_list), 800):
                chunk = i64_list[s:s + 800]
                q = (
                    f"SELECT inst, grp, pkg, off, csz, comp FROM res "
                    f"WHERE type=? AND inst IN ({','.join('?' * len(chunk))}) "
                    f"ORDER BY grp ASC"
                )
                for inst_i64, grp, pkg, off, csz, comp in self._con.execute(q, [t] + chunk).fetchall():
                    key = (t, _i64_to_u64(inst_i64))
                    self._loc_cache[key].append((grp, pkg, off, csz, comp))

    def _get_locs(self, type_id: int, inst_id: int) -> List[Tuple[int, int, int, int, int]]:
        key = (int(type_id), int(inst_id))
        if key not in self._loc_cache:
            self.prefetch(key[0], (key[1],))
        return self._loc_cache.get(key, [])

    def _read_entry(self, pkg_id: int, off: int, csz: int, comp: int) -> Optional[bytes]:
        pkg_path = self._pkgs.get(pkg_id)
        if not pkg_path or not os.path.isfile(pkg_path):
            return None
        with self._lock:
            fh = self._fhandles.get(pkg_id)
            if fh is None:
                try:
                    fh = open(pkg_path, "rb")
                    self._fhandles[pkg_id] = fh
                except OSError:
                    return None
            try:
                return read_resource_bytes(fh, off, csz, comp)
            except Exception:
                return None

    def read(self, type_id: int, inst_id: int, group_id: Optional[int] = None) -> Optional[bytes]:
        if inst_id is None or not self.ready:
            return None
        locs = self._get_locs(type_id, inst_id)
        if not locs:
            return None
        if group_id is not None:
            g_want = int(group_id)
            for grp, pkg_id, off, csz, comp in locs:
                if grp == g_want:
                    return self._read_entry(pkg_id, off, csz, comp)
            return None
        _grp, pkg_id, off, csz, comp = locs[0]
        return self._read_entry(pkg_id, off, csz, comp)

    def read_all_groups(self, type_id: int, inst_id: int, max_group: int = 0xFFFF) -> List[Tuple[int, bytes]]:
        if inst_id is None or not self.ready:
            return []
        locs = self._get_locs(type_id, inst_id)
        out: List[Tuple[int, bytes]] = []
        for grp, pkg_id, off, csz, comp in locs:
            if grp > max_group:
                continue
            raw = self._read_entry(pkg_id, off, csz, comp)
            if raw is not None:
                out.append((grp, raw))
        return out

    def batch_read(self, requests: Iterable[Tuple[int, int]]) -> Dict[Tuple[int, int], bytes]:
        if not self.ready:
            return {}
        by_type: Dict[int, List[int]] = {}
        for t, inst in requests:
            if inst is not None:
                by_type.setdefault(int(t), []).append(int(inst))
        for t, ids in by_type.items():
            self.prefetch(t, ids)

        plan: List[Tuple[int, int, int, int, int, int]] = []
        for t, ids in by_type.items():
            for inst in set(ids):
                locs = self._loc_cache.get((t, inst))
                if locs:
                    _grp, pkg_id, off, csz, comp = locs[0]
                    plan.append((pkg_id, off, csz, comp, t, inst))
        plan.sort(key=lambda x: (x[0], x[1]))

        out: Dict[Tuple[int, int], bytes] = {}
        for pkg_id, off, csz, comp, t, inst in plan:
            raw = self._read_entry(pkg_id, off, csz, comp)
            if raw is not None:
                out[(t, inst)] = raw
        return out

    def read_all_by_type(self, type_id: int) -> List[Tuple[int, int, bytes]]:
        if not self.ready or self._con is None:
            return []
        t = int(type_id)
        with self._lock:
            rows = self._con.execute(
                "SELECT inst, grp, pkg, off, csz, comp FROM res WHERE type=? ORDER BY pkg ASC, off ASC",
                (t,),
            ).fetchall()
        out: List[Tuple[int, int, bytes]] = []
        for inst_i64, grp, pkg_id, off, csz, comp in rows:
            raw = self._read_entry(pkg_id, off, csz, comp)
            if raw is not None:
                out.append((_i64_to_u64(inst_i64), grp, raw))
        return out

    def count(self) -> int:
        return int(self._meta.get("res_count", "0") or 0)


_GLOBAL_STORE: Optional[PackageStore] = None
_GLOBAL_STORE_KEY: Tuple[str, float] = ("", 0.0)


def close_global_store():
    global _GLOBAL_STORE, _GLOBAL_STORE_KEY
    with _DB_IO_LOCK:
        if _GLOBAL_STORE is not None:
            _GLOBAL_STORE.close()
            _GLOBAL_STORE = None
        _GLOBAL_STORE_KEY = ("", 0.0)


def get_package_store(db_path: str = "", game_root: str = "") -> PackageStore:
    global _GLOBAL_STORE, _GLOBAL_STORE_KEY
    with _DB_IO_LOCK:
        norm_db = os.path.normcase(os.path.normpath(db_path)) if db_path else ""
        mtime = os.path.getmtime(db_path) if (db_path and os.path.isfile(db_path)) else 0.0
        key = (norm_db, mtime)
        if _GLOBAL_STORE is None or _GLOBAL_STORE_KEY != key:
            if _GLOBAL_STORE is not None:
                _GLOBAL_STORE.close()
            _GLOBAL_STORE = PackageStore(db_path=db_path, game_root=game_root)
            _GLOBAL_STORE_KEY = key
        return _GLOBAL_STORE
