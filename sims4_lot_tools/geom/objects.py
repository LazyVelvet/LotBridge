# -*- coding: utf-8 -*-

import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..core.rcol_mesh import FNV_RUG, FOLIAGE_VCOL_SHADERS
from .exterior_3d import _is_diag_quat
from .mesh_data import MeshData, s4_mat_key

RUG_LIFT_M = 0.012


def _quat_norm(q: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
    n = math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    if n > 1e-8:
        inv = 1.0 / n
        return (q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv)
    return (0.0, 0.0, 0.0, 1.0)


def _quat_inv(q: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
    return (-q[0], -q[1], -q[2], q[3])


def _quat_mul(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def _quat_rot(q: Tuple[float, float, float, float], v: Tuple[float, float, float]) -> Tuple[float, float, float]:
    qx, qy, qz, qw = q
    vx, vy, vz = v
    ix = qw * vx + qy * vz - qz * vy
    iy = qw * vy + qz * vx - qx * vz
    iz = qw * vz + qx * vy - qy * vx
    iw = -qx * vx - qy * vy - qz * vz
    return (
        ix * qw - iw * qx - iy * qz + iz * qy,
        iy * qw - iw * qy - iz * qx + ix * qz,
        iz * qw - iw * qz - ix * qy + iy * qx,
    )


def _collect_sink_cutouts(lot, catalogs) -> Dict[int, Tuple[int, Tuple[float, float, float], Tuple[float, float, float, float], float, float]]:
    all_objs = getattr(lot, "objects", ())
    if not all_objs or not hasattr(catalogs, "get_mtbl_cutout"):
        return {}
    by_id = {int(o.obj_id): o for o in all_objs if getattr(o, "obj_id", 0)}
    result: Dict[int, Tuple[int, Tuple[float, float, float], Tuple[float, float, float, float], float, float]] = {}
    for child in all_objs:
        pid = int(getattr(child, "parent_id", 0))
        if not pid or pid in result:
            continue
        parent = by_id.get(pid)
        if parent is None:
            continue
        c_def = catalogs.get_obj_def(child.guid)
        if c_def is None or not c_def.models:
            continue
        midx = int(child.model_idx)
        if midx < 0 or midx >= len(c_def.models):
            midx = 0
        mk = c_def.models[midx]
        c_info = catalogs.get_mtbl_cutout(mk[2])
        if c_info is None:
            continue
        cutout_inst, _aabb_min_y, _aabb_max_y = c_info
        pq_inv = _quat_inv(_quat_norm(parent.quat))
        dp = (
            float(child.pos[0]) - float(parent.pos[0]),
            float(child.pos[1]) - float(parent.pos[1]),
            float(child.pos[2]) - float(parent.pos[2]),
        )
        rel_pos = _quat_rot(pq_inv, dp)
        ty = rel_pos[1]
        if abs(ty) <= 0.01:
            continue
        rel_quat = _quat_mul(pq_inv, _quat_norm(child.quat))
        r_inv = _quat_inv(_quat_norm(rel_quat))
        result[pid] = (int(cutout_inst), rel_pos, r_inv, ty - 0.001, ty + 0.001)
    return result


class _NpMeshAccumulator:

    def __init__(self):
        self.verts_chunks: List[np.ndarray] = []
        self.tris_chunks: List[np.ndarray] = []
        self.uv_chunks: List[np.ndarray] = []
        self.col_chunks: List[Optional[np.ndarray]] = []
        self.cut_uv_chunks: List[np.ndarray] = []
        self.mat_idx_chunks: List[np.ndarray] = []
        self.palette: List[tuple] = []
        self.palette_map: Dict[tuple, int] = {}
        self.vert_count = 0
        self.has_any_vcol = False
        self.has_any_cutout = False

    def snapshot(self) -> tuple:
        return (
            len(self.verts_chunks),
            len(self.tris_chunks),
            len(self.uv_chunks),
            len(self.col_chunks),
            len(self.cut_uv_chunks),
            len(self.mat_idx_chunks),
            len(self.palette),
            self.vert_count,
            self.has_any_vcol,
            self.has_any_cutout,
        )

    def restore(self, snap: tuple) -> None:
        n_v, n_t, n_u, n_c, n_cut, n_m, n_p, vc, any_vc, any_cut = snap
        del self.verts_chunks[n_v:]
        del self.tris_chunks[n_t:]
        del self.uv_chunks[n_u:]
        del self.col_chunks[n_c:]
        del self.cut_uv_chunks[n_cut:]
        del self.mat_idx_chunks[n_m:]
        while len(self.palette) > n_p:
            self.palette_map.pop(self.palette.pop(), None)
        self.vert_count = vc
        self.has_any_vcol = any_vc
        self.has_any_cutout = any_cut

    def _mat_index(self, mk: tuple) -> int:
        idx = self.palette_map.get(mk)
        if idx is None:
            idx = len(self.palette)
            self.palette_map[mk] = idx
            self.palette.append(mk)
        return idx

    def append(
        self,
        verts_bl: np.ndarray,
        tris: np.ndarray,
        mk: tuple,
        uvs_tri: np.ndarray,
        cols_tri: Optional[np.ndarray] = None,
        cutout_uvs_tri: Optional[np.ndarray] = None,
    ):
        n_t = len(tris)
        if n_t == 0:
            return
        base = self.vert_count
        self.verts_chunks.append(np.ascontiguousarray(verts_bl, dtype=np.float32))
        self.tris_chunks.append(np.ascontiguousarray(tris + base, dtype=np.int32))
        self.vert_count += len(verts_bl)

        mi = self._mat_index(mk)
        self.mat_idx_chunks.append(np.full(n_t, mi, dtype=np.int32))
        self.uv_chunks.append(np.ascontiguousarray(uvs_tri, dtype=np.float32))

        if cols_tri is not None:
            self.has_any_vcol = True
            self.col_chunks.append(np.ascontiguousarray(cols_tri, dtype=np.float32))
        else:
            self.col_chunks.append(None)

        if cutout_uvs_tri is not None:
            self.has_any_cutout = True
            self.cut_uv_chunks.append(np.ascontiguousarray(cutout_uvs_tri, dtype=np.float32))
        else:
            self.cut_uv_chunks.append(None)

    def finalize_into(self, md: MeshData):
        if not self.tris_chunks:
            return
        md.np_verts = np.ascontiguousarray(np.concatenate(self.verts_chunks, axis=0), dtype=np.float32)
        md.np_tris = np.ascontiguousarray(np.concatenate(self.tris_chunks, axis=0), dtype=np.int32)
        md.np_mat_indices = np.ascontiguousarray(np.concatenate(self.mat_idx_chunks, axis=0), dtype=np.int32)
        md.np_palette = list(self.palette)
        md.np_uvs = np.ascontiguousarray(np.concatenate(self.uv_chunks, axis=0), dtype=np.float32)
        if self.has_any_vcol:
            filled = [
                c if c is not None else np.ones((len(t), 3, 4), dtype=np.float32)
                for c, t in zip(self.col_chunks, self.tris_chunks)
            ]
            md.np_colors = np.ascontiguousarray(np.concatenate(filled, axis=0), dtype=np.float32)
        if self.has_any_cutout:
            filled_cut = [
                c if c is not None else np.zeros((len(t), 3, 2), dtype=np.float32)
                for c, t in zip(self.cut_uv_chunks, self.tris_chunks)
            ]
            md.np_cutout_uvs = np.ascontiguousarray(np.concatenate(filled_cut, axis=0), dtype=np.float32)


def _quat_rot_batch(q: Tuple[float, float, float, float], pts: np.ndarray) -> np.ndarray:
    qx, qy, qz, qw = q
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    rot = np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float32,
    )
    return pts @ rot.T


def _append_ts4_mesh_quat_fast(
    acc: _NpMeshAccumulator,
    raw_meshes: list,
    mat_key: tuple,
    origin_ts4: Tuple[float, float, float],
    quat: Tuple[float, float, float, float],
    scale: float = 1.0,
    cutout_spec: Optional[Tuple[int, Tuple[float, float, float], Tuple[float, float, float, float], float, float]] = None,
    acc_cutout: Optional[_NpMeshAccumulator] = None,
):
    qx, qy, qz, qw = quat
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx_q, wy_q, wz_q = qw * qx, qw * qy, qw * qz
    r00 = 1.0 - 2.0 * (yy + zz)
    r01 = 2.0 * (xy - wz_q)
    r02 = 2.0 * (xz + wy_q)
    r10 = 2.0 * (xy + wz_q)
    r11 = 1.0 - 2.0 * (xx + zz)
    r12 = 2.0 * (yz - wx_q)
    r20 = 2.0 * (xz - wy_q)
    r21 = 2.0 * (yz + wx_q)
    r22 = 1.0 - 2.0 * (xx + yy)

    ox, oy, oz = origin_ts4
    for item in raw_meshes:
        if len(item) >= 5:
            verts_ts4, tris, uvs, mat_info, cols = item[:5]
        else:
            verts_ts4, tris, uvs, mat_info = item[:4]
            cols = None
        if len(verts_ts4) == 0 or len(tris) == 0:
            continue
        tris_arr = np.asarray(tris, dtype=np.int32)
        lx = verts_ts4[:, 0].astype(np.float32) * scale
        ly = verts_ts4[:, 1].astype(np.float32) * scale
        lz = verts_ts4[:, 2].astype(np.float32) * scale

        vx = ox + r00 * lx + r01 * ly + r02 * lz
        vy = oy + r10 * lx + r11 * ly + r12 * lz
        vz = oz + r20 * lx + r21 * ly + r22 * lz

        if mat_info is not None and mat_info.shader_hash == FNV_RUG:
            vy = vy + RUG_LIFT_M

        # X_bl = z_ts4, Y_bl = x_ts4, Z_bl = y_ts4_up (det = +1)
        verts_bl = np.stack((vz, vx, vy), axis=1).astype(np.float32, copy=False)

        mk = s4_mat_key(mat_info, mat_key)
        use_vcol = (
            cols is not None
            and len(cols) == len(verts_ts4)
            and mat_info is not None
            and mat_info.shader_hash in FOLIAGE_VCOL_SHADERS
        )
        has_uvs = (uvs is not None and len(uvs) == len(verts_ts4))

        cut_mask = None
        if cutout_spec is not None and acc_cutout is not None and mk and mk[0] == "s4_mat":
            c_inst, rel_pos, r_inv, y_min, y_max = cutout_spec
            ly_tri = ly[tris_arr]
            m = ((ly_tri >= y_min) & (ly_tri <= y_max)).all(axis=1)
            if m.any():
                cut_mask = m
                c_tris = tris_arr[m]
                cmk = ("s4_mat_cut",) + mk[1:] + (int(c_inst),)
                c_uvs = (
                    uvs[c_tris]
                    if has_uvs
                    else np.zeros((len(c_tris), 3, 2), dtype=np.float32)
                )
                c_cols = cols[c_tris] if use_vcol else None
                rx, ry, rz = rel_pos
                local_pts = np.stack((lx - rx, ly - ry, lz - rz), axis=1)
                c_local = local_pts[c_tris]
                c_sink = _quat_rot_batch(r_inv, c_local)
                c_cut_uv = np.empty((len(c_tris), 3, 2), dtype=np.float32)
                c_cut_uv[:, :, 0] = c_sink[:, :, 0] + 0.5
                c_cut_uv[:, :, 1] = 0.5 - c_sink[:, :, 2]
                acc_cutout.append(verts_bl, c_tris, cmk, c_uvs, cols_tri=c_cols, cutout_uvs_tri=c_cut_uv)

        norm_tris = tris_arr if cut_mask is None else tris_arr[~cut_mask]
        if len(norm_tris) == 0:
            continue

        n_uvs = (
            uvs[norm_tris]
            if has_uvs
            else np.zeros((len(norm_tris), 3, 2), dtype=np.float32)
        )
        n_cols = cols[norm_tris] if use_vcol else None
        acc.append(verts_bl, norm_tris, mk, n_uvs, cols_tri=n_cols)


def resolve_object_for_spawn_status(catalogs, obj):
    obj_def = catalogs.get_obj_def(obj.guid)
    if obj_def is not None and obj_def.is_gate:
        return None, "elsewhere"
    if catalogs.has_ccol(obj.guid):
        return None, "elsewhere"
    if obj_def is None or not obj_def.models:
        return None, "missing"
    is_diag = _is_diag_quat(obj.quat)
    if catalogs.get_opening_data(obj.guid, is_diag, int(obj.model_idx)) is not None:
        return None, "elsewhere"
    return obj_def, "spawn"


def resolve_object_for_spawn(catalogs, obj):
    obj_def, _status = resolve_object_for_spawn_status(catalogs, obj)
    return obj_def


def is_handled_elsewhere(catalogs, obj) -> bool:
    obj_def = catalogs.get_obj_def(obj.guid)
    if obj_def is not None and obj_def.is_gate:
        return True
    if catalogs.has_ccol(obj.guid):
        return True
    is_diag = _is_diag_quat(obj.quat)
    if catalogs.get_opening_data(obj.guid, is_diag, int(obj.model_idx)) is not None:
        return True
    return False


def collect_sink_cutouts(lot, catalogs=None) -> Dict[int, Tuple[int, Tuple[float, float, float], Tuple[float, float, float, float], float, float]]:
    if catalogs is None:
        catalogs = getattr(lot, "catalogs", None)
    if catalogs is None:
        return {}
    return _collect_sink_cutouts(lot, catalogs)


def iter_objects_meshes_for_level(
    lot,
    level: int,
    cutouts: Optional[Dict[int, Tuple[int, Tuple[float, float, float], Tuple[float, float, float, float], float, float]]] = None,
    chunk_time: float = 0.14,
    chunk_max: int = 64,
    stats: Optional[dict] = None,
):
    catalogs = getattr(lot, "catalogs", None)
    if catalogs is None:
        yield ("DONE", [])
        return

    level_objs = [o for o in getattr(lot, "objects", ()) if int(o.level) == level]
    total = len(level_objs)
    if total == 0:
        yield ("DONE", [])
        return

    if cutouts is None:
        cutouts = _collect_sink_cutouts(lot, catalogs)
    md = MeshData(name=f"Sims4_Objects_L{level}", level=level, category="objects")
    md_cut = MeshData(name=f"Sims4_Objects_Cutouts_L{level}", level=level, category="objects")
    acc = _NpMeshAccumulator()
    acc_cut = _NpMeshAccumulator()
    mat_key = ("objects",)

    yield ("PROG", 0, total)
    t_chunk = time.perf_counter()
    in_chunk = 0
    logged_errors = 0
    max_logged_errors = 20

    for idx, obj in enumerate(level_objs, 1):
        snap_acc = acc.snapshot()
        snap_cut = acc_cut.snapshot()
        try:
            obj_def, obj_status = resolve_object_for_spawn_status(catalogs, obj)
            if obj_status == "missing":
                if stats is not None:
                    stats["missing"] = int(stats.get("missing", 0)) + 1
            elif obj_status == "spawn" and obj_def is not None:
                midx = int(obj.model_idx)
                if midx < 0 or midx >= len(obj_def.models):
                    midx = 0
                mk = obj_def.models[midx]
                meshes = catalogs.get_best_modl_meshes(mk, variant_hash=obj_def.variant_hash, include_colors=True)
                if not meshes:
                    if stats is not None:
                        stats["missing"] = int(stats.get("missing", 0)) + 1
                else:
                    sc = float(obj.scale) if obj.scale else 1.0
                    c_spec = cutouts.get(int(getattr(obj, "obj_id", 0)))
                    _append_ts4_mesh_quat_fast(
                        acc,
                        meshes,
                        mat_key,
                        (float(obj.pos[0]), float(obj.pos[1]), float(obj.pos[2])),
                        obj.quat,
                        sc,
                        cutout_spec=c_spec,
                        acc_cutout=acc_cut if c_spec is not None else None,
                    )
        except Exception as exc:
            acc.restore(snap_acc)
            acc_cut.restore(snap_cut)
            if stats is not None:
                stats["failed"] = int(stats.get("failed", 0)) + 1
            if logged_errors < max_logged_errors:
                guid_i = int(getattr(obj, "guid", 0) or 0)
                obj_id = int(getattr(obj, "obj_id", 0) or 0)
                print(
                    f"[sims4] skipped broken object L{level} "
                    f"(id={obj_id}, guid=0x{guid_i:08x}): {type(exc).__name__}: {exc}"
                )
                logged_errors += 1

        in_chunk += 1
        if idx < total and (in_chunk >= chunk_max or (time.perf_counter() - t_chunk) >= chunk_time):
            yield ("PROG", idx, total)
            t_chunk = time.perf_counter()
            in_chunk = 0

    acc.finalize_into(md)
    acc_cut.finalize_into(md_cut)

    out: List[MeshData] = []
    if not md.is_empty():
        out.append(md)
    if not md_cut.is_empty():
        out.append(md_cut)
    yield ("DONE", out)


def build_objects_meshes_for_level(
    lot,
    level: int,
    cutouts: Optional[Dict[int, Tuple[int, Tuple[float, float, float], Tuple[float, float, float, float], float, float]]] = None,
) -> List[MeshData]:
    result: List[MeshData] = []
    for item in iter_objects_meshes_for_level(lot, level, cutouts=cutouts, chunk_time=1e9, chunk_max=10**9):
        if item[0] == "DONE":
            result = item[1]
    return result


def build_objects_mesh_for_level(lot, level: int) -> Optional[MeshData]:
    mds = build_objects_meshes_for_level(lot, level)
    return mds[0] if mds else None
