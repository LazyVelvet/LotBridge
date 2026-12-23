# -*- coding: utf-8 -*-

import math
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


def _append_ts4_mesh_quat_fast(
    md: MeshData,
    raw_meshes: list,
    mat_key: tuple,
    origin_ts4: Tuple[float, float, float],
    quat: Tuple[float, float, float, float],
    scale: float = 1.0,
    cutout_spec: Optional[Tuple[int, Tuple[float, float, float], Tuple[float, float, float, float], float, float]] = None,
    md_cutout: Optional[MeshData] = None,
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
        lx = verts_ts4[:, 0].astype(np.float64) * scale
        ly = verts_ts4[:, 1].astype(np.float64) * scale
        lz = verts_ts4[:, 2].astype(np.float64) * scale

        vx = ox + r00 * lx + r01 * ly + r02 * lz
        vy = oy + r10 * lx + r11 * ly + r12 * lz
        vz = oz + r20 * lx + r21 * ly + r22 * lz

        if mat_info is not None and mat_info.shader_hash == FNV_RUG:
            vy = vy + RUG_LIFT_M

        mk = s4_mat_key(mat_info, mat_key)
        use_vcol = (
            cols is not None
            and len(cols) == len(verts_ts4)
            and mat_info is not None
            and mat_info.shader_hash in FOLIAGE_VCOL_SHADERS
        )
        has_uvs = (uvs is not None and len(uvs) == len(verts_ts4))

        cut_mask = None
        if cutout_spec is not None and md_cutout is not None and mk and mk[0] == "s4_mat":
            c_inst, rel_pos, r_inv, y_min, y_max = cutout_spec
            ly_tri = ly[tris]
            m = ((ly_tri >= y_min) & (ly_tri <= y_max)).all(axis=1)
            if m.any():
                cut_mask = m
                c_tris = tris[m]
                c_base = len(md_cutout.verts)
                md_cutout.verts.extend(np.stack((vz, vx, vy), axis=1).tolist())
                md_cutout.faces.extend(map(tuple, (c_tris + c_base).tolist()))
                cmk = ("s4_mat_cut",) + mk[1:] + (int(c_inst),)
                md_cutout.mat_keys.extend([cmk] * len(c_tris))
                if has_uvs:
                    md_cutout.uvs.extend(uvs[c_tris].tolist())
                else:
                    md_cutout.uvs.extend([[(0.0, 0.0), (0.0, 0.0), (0.0, 0.0)]] * len(c_tris))
                if use_vcol:
                    if len(md_cutout.colors) < len(md_cutout.faces) - len(c_tris):
                        for _ in range(len(md_cutout.faces) - len(c_tris) - len(md_cutout.colors)):
                            md_cutout.colors.append([(1.0, 1.0, 1.0, 1.0)] * 3)
                    md_cutout.colors.extend(cols[c_tris].tolist())
                elif md_cutout.colors:
                    md_cutout.colors.extend([[(1.0, 1.0, 1.0, 1.0)] * 3] * len(c_tris))

                rx, ry, rz = rel_pos
                cuv_faces = []
                for tri_idx in c_tris:
                    face_uv = []
                    for vi in tri_idx:
                        sx, _sy, sz = _quat_rot(r_inv, (float(lx[vi]) - rx, float(ly[vi]) - ry, float(lz[vi]) - rz))
                        face_uv.append((sx + 0.5, 0.5 - sz))
                    cuv_faces.append(face_uv)
                md_cutout.cutout_uvs.extend(cuv_faces)

        norm_tris = tris if cut_mask is None else tris[~cut_mask]
        if len(norm_tris) == 0:
            continue

        base_idx = len(md.verts)
        # X_bl = z_ts4, Y_bl = x_ts4, Z_bl = y_ts4_up (det = +1)
        md.verts.extend(np.stack((vz, vx, vy), axis=1).tolist())
        md.faces.extend(map(tuple, (norm_tris + base_idx).tolist()))
        md.mat_keys.extend([mk] * len(norm_tris))
        if has_uvs:
            md.uvs.extend(uvs[norm_tris].tolist())
        else:
            md.uvs.extend([[(0.0, 0.0), (0.0, 0.0), (0.0, 0.0)]] * len(norm_tris))
        if use_vcol:
            md.colors.extend(cols[norm_tris].tolist())
        else:
            md.colors.extend([[(1.0, 1.0, 1.0, 1.0), (1.0, 1.0, 1.0, 1.0), (1.0, 1.0, 1.0, 1.0)]] * len(norm_tris))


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


def build_objects_meshes_for_level(lot, level: int) -> List[MeshData]:
    catalogs = getattr(lot, "catalogs", None)
    if catalogs is None:
        return []

    cutouts = _collect_sink_cutouts(lot, catalogs)
    md = MeshData(name=f"Sims4_Objects_L{level}", level=level, category="objects")
    md_cut = MeshData(name=f"Sims4_Objects_Cutouts_L{level}", level=level, category="objects")
    mat_key = ("objects",)

    for obj in getattr(lot, "objects", ()):
        if int(obj.level) != level:
            continue
        if is_handled_elsewhere(catalogs, obj):
            continue
        obj_def = catalogs.get_obj_def(obj.guid)
        if obj_def is None or not obj_def.models:
            continue
        midx = int(obj.model_idx)
        if midx < 0 or midx >= len(obj_def.models):
            midx = 0
        mk = obj_def.models[midx]
        meshes = catalogs.get_best_modl_meshes(mk, variant_hash=obj_def.variant_hash, include_colors=True)
        if not meshes:
            continue
        sc = float(obj.scale) if obj.scale else 1.0
        c_spec = cutouts.get(int(getattr(obj, "obj_id", 0)))
        _append_ts4_mesh_quat_fast(
            md,
            meshes,
            mat_key,
            (float(obj.pos[0]), float(obj.pos[1]), float(obj.pos[2])),
            obj.quat,
            sc,
            cutout_spec=c_spec,
            md_cutout=md_cut if c_spec is not None else None,
        )

    out: List[MeshData] = []
    if not md.is_empty():
        out.append(md)
    if not md_cut.is_empty():
        out.append(md_cut)
    return out


def build_objects_mesh_for_level(lot, level: int) -> Optional[MeshData]:
    mds = build_objects_meshes_for_level(lot, level)
    return mds[0] if mds else None
