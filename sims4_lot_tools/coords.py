# -*- coding: utf-8 -*-

import numpy as np

P = np.array([
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
], dtype=np.float64)

P_T = P.T


def ts4_to_bl(x_ts4: float, y_ts4_up: float, z_ts4: float):
    return (float(z_ts4), float(x_ts4), float(y_ts4_up))


def grid_to_bl(gx: float, gz: float):
    return (float(gz), float(gx))


def grid_to_bl_int(gx: int, gz: int):
    return (int(gz), int(gx))


def bl_to_grid(x_bl: float, y_bl: float):
    return (float(y_bl), float(x_bl))


def ts4_verts_to_bl(verts_np: np.ndarray) -> np.ndarray:
    return verts_np @ P_T


def quat_ts4_to_rot3(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    n = qx * qx + qy * qy + qz * qz + qw * qw
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    s = 2.0 / n
    xx, yy, zz = qx * qx * s, qy * qy * s, qz * qz * s
    xy, xz, yz = qx * qy * s, qx * qz * s, qy * qz * s
    wx, wy, wz = qw * qx * s, qw * qy * s, qw * qz * s
    return np.array([
        [1.0 - (yy + zz), xy - wz, xz + wy],
        [xy + wz, 1.0 - (xx + zz), yz - wx],
        [xz - wy, yz + wx, 1.0 - (xx + yy)],
    ], dtype=np.float64)


def ts4_transform_to_bl_4x4(pos_ts4, quat_ts4, scale: float = 1.0) -> np.ndarray:
    r_ts4 = quat_ts4_to_rot3(*quat_ts4)
    r_bl = (P @ r_ts4 @ P_T) * float(scale)
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = r_bl
    m[:3, 3] = (float(pos_ts4[2]), float(pos_ts4[0]), float(pos_ts4[1]))
    return m
