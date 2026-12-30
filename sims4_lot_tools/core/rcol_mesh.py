# -*- coding: utf-8 -*-

import struct
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

FNV_DROPSHADOW = 0xC09C7582      # fnv32("Dropshadow")
SHADOW_MATD_SHADER = 0x21FE207D  # fnv32("ShadowMap") / shadow LOD MATD shader
FNV_SHADOW_DECAL = 0x97EBBC70
FNV_OCCLUDER = 0x071FD3D4
FNV_BACKDROP = 0x3BACC0D7
MLOD_FLAG_VISIBLE = 0x00100000

FNV_FLAT_MIRROR = 0xA68D9E29               # fnv32("FlatMirror")
FNV_PHONG = 0xB9105A6D                     # fnv32("Phong")
FNV_GLASS_FOR_OBJECTS = 0x492ECA7C         # fnv32("GlassForObjects")
FNV_GLASS_FOR_OBJECTS_TRANS = 0x849CF021   # fnv32("GlassForObjectsTranslucent")
FNV_INSTANCED_GLASS = 0x3FABBC7C           # fnv32("InstancedGlass")
FNV_GLASS_FOR_PORTALS = 0x81DD204D         # fnv32("GlassForPortals")
FNV_DOOR_GLASS_D507C79E = 0xD507C79E
FNV_FULL_BRIGHT = 0x14FA335E               # fnv32("FullBright")
FNV_ANIMATED_TREE = 0x498A636A             # fnv32("AnimatedTree")
FNV_INSTANCED_GRASS = 0x64A22356           # fnv32("InstancedGrass")
FNV_INSTANCED = 0x0CB82EB8
FNV_RUG = 0x2A72B9A1
FNV_ROOF = 0x7BD05F63
FNV_WALL = 0x213D6300
FNV_STAIR_RAILINGS = 0xBB85A5B7

GLASS_SHADERS = frozenset((
    FNV_GLASS_FOR_OBJECTS,
    FNV_GLASS_FOR_OBJECTS_TRANS,
    FNV_INSTANCED_GLASS,
    FNV_GLASS_FOR_PORTALS,
    FNV_DOOR_GLASS_D507C79E,
))
ALPHA_CLIP_SHADERS = frozenset((
    FNV_ANIMATED_TREE,
    FNV_INSTANCED_GRASS,
    FNV_INSTANCED,
    FNV_RUG,
))
FOLIAGE_VCOL_SHADERS = frozenset((
    FNV_ANIMATED_TREE,
    FNV_INSTANCED_GRASS,
))

PARAM_DIFFUSE_MAP = 0x6CC0FD85          # type=4, TGI (t=0x00B2D882)
PARAM_MASKED_UV_MODE_DIFFUSE_MAP = 0x5C1F6596  # type=4, TGI (t=0x00B2D882, FloorTrim w=1 cap)
PARAM_ROOF_TOP_MAP = 0xAB1ACA8D
PARAM_ROOF_RIDGE_MAP = 0xB4584A5A
PARAM_ROOF_UV_SCALE = 0x3E3F5D85
PARAM_ALPHA_MASK_THRESHOLD = 0xE77A2B60
PARAM_DOUBLE_SIDED = 0x1B9D3AC5         # int1
PARAM_DIFFUSE_TINT = 0x637DAA05         # float3 / float4
PARAM_TRANSPARENCY = 0x05D22FD3         # float1
PARAM_UV_SCALES = 0x420520E9            # float4
PARAM_DIFFUSE_UV_SCALE = 0x2D4E507E     # float2 (CWAL/CFLR)
PARAM_TRIM_UV_MODE = 0xB744DD5A

PARAM_NORMAL_MAP = 0x6E56548A           # type=4, TGI (DST5 DXT5nm normal map)
PARAM_OVERLAY_MAP = 0xDC75C12B
PARAM_NORMAL_UV_SCALE = 0xBA2D1AB9      # float2
PARAM_OVERLAY_UV_SCALE = 0xCFDEF198     # float2
PARAM_NORMAL_MAP_SCALE = 0x3C45E334     # float1
PARAM_SPECULAR_POWER = 0x3A4053CD       # float1
PARAM_SPECULAR_STRENGTH = 0x4F457F95    # float1
PARAM_WINDOW_TINT_COLOR = 0xB7836507

DEFAULT_UV_SCALE = 1.0 / 32767.0


@dataclass(frozen=True)
class WaterMaterialInfo:
    style_inst: int = 0
    shader_hash: int = 0
    diffuse_inst: int = 0
    diffuse_grp: int = 0
    normal_inst: int = 0
    normal_grp: int = 0
    overlay_inst: int = 0
    overlay_grp: int = 0
    diffuse_color: Tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    window_tint_color: Tuple[float, float, float, float] = (1.0, 1.0, 1.0, 0.3)
    diffuse_uv_scale: Tuple[float, float] = (1.0, 1.0)
    normal_uv_scale: Tuple[float, float] = (1.0, 1.0)
    overlay_uv_scale: Tuple[float, float] = (1.0, 1.0)
    normal_map_scale: float = 1.0
    specular_power: float = 500.0
    specular_strength: float = 1.0


@dataclass(frozen=True)
class MaterialInfo:
    diffuse_inst: int = 0
    diffuse_grp: int = 0
    shader_hash: int = 0
    alpha_threshold: float = 0.0
    double_sided: bool = False
    tint: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    transparency: float = 1.0
    uv_scales: Tuple[float, float] = (DEFAULT_UV_SCALE, DEFAULT_UV_SCALE)
    diffuse_uv_scale: Tuple[float, float] = (1.0, 1.0)
    uv_mode: int = 0
    ridge_inst: int = 0
    ridge_grp: int = 0
    masked_diffuse_inst: int = 0
    masked_diffuse_grp: int = 0

    def cache_key(self) -> tuple:
        return (
            self.diffuse_inst,
            self.shader_hash,
            round(self.alpha_threshold, 3),
            self.tint,
        )


def _rcol_parse_refs(d: bytes) -> Tuple[List[Tuple[int, int, int]], List[Tuple[int, int, int]]]:
    if len(d) < 20:
        return [], []
    ver, npub, unused, nex, nint = struct.unpack_from("<5I", d, 0)
    if ver != 3 or unused != 0 or nint > 512 or nex > 512 or npub > nint:
        return [], []
    int_tgis: List[Tuple[int, int, int]] = []
    ext_tgis: List[Tuple[int, int, int]] = []
    off = 20
    for _ in range(nint):
        if off + 16 > len(d):
            break
        inst, typ, grp = struct.unpack_from("<QII", d, off)
        int_tgis.append((int(inst), int(typ), int(grp)))
        off += 16
    for _ in range(nex):
        if off + 16 > len(d):
            break
        inst, typ, grp = struct.unpack_from("<QII", d, off)
        ext_tgis.append((int(inst), int(typ), int(grp)))
        off += 16
    return int_tgis, ext_tgis


def _resolve_tgi_ref(ref_u32: int, int_tgis: List[Tuple[int, int, int]], ext_tgis: List[Tuple[int, int, int]]) -> Tuple[int, int, int]:
    ref_type = ref_u32 >> 28
    idx = (ref_u32 & 0x0FFFFFFF) - 1
    if ref_type == 2 and 0 <= idx < len(ext_tgis):
        return ext_tgis[idx]
    if ref_type == 1 and 0 <= idx < len(int_tgis):
        return int_tgis[idx]
    return (0, 0, 0)


def _resolve_matd_idx(
    d: bytes,
    ch: List[Tuple[int, int, bytes]],
    mat_idx: Optional[int],
    mi: int,
    variant_hash: int = 0,
) -> Optional[int]:
    if mat_idx is None or mat_idx < 0 or mat_idx >= len(ch):
        return None
    mpos, msz, mtag = ch[mat_idx]
    if mtag == b"MATD":
        return mat_idx
    if mtag != b"MTST" or msz < 32:
        return None
    cnt = struct.unpack_from("<I", d, mpos + 16)[0]
    if cnt == 0:
        return None
    chosen_ref = 0
    for i in range(cnt):
        ep = mpos + 20 + i * 12
        if ep + 12 > mpos + msz:
            break
        ref, h1, h2 = struct.unpack_from("<3I", d, ep)
        if i == 0:
            chosen_ref = ref
        if variant_hash and (h1 == variant_hash or h2 == variant_hash):
            chosen_ref = ref
            break
    if (chosen_ref >> 24) == 0x10:
        ti = mi + (chosen_ref & 0xFFFFFF)
        if 0 <= ti < len(ch) and ch[ti][2] == b"MATD":
            return ti
    return None


def _parse_matd_info(
    d: bytes,
    mpos: int,
    msz: int,
    int_tgis: List[Tuple[int, int, int]],
    ext_tgis: List[Tuple[int, int, int]],
) -> Optional[MaterialInfo]:
    if msz < 16 or d[mpos:mpos + 4] != b"MATD":
        return None
    shader_hash = struct.unpack_from("<I", d, mpos + 0x0C)[0]
    diffuse_inst = 0
    diffuse_grp = 0
    masked_diffuse_inst = 0
    masked_diffuse_grp = 0
    roof_top_inst = 0
    roof_top_grp = 0
    roof_ridge_inst = 0
    roof_ridge_grp = 0
    roof_uv_scale: Optional[Tuple[float, float]] = None
    alpha_threshold = 0.0
    double_sided = False
    tint = (1.0, 1.0, 1.0)
    transparency = 1.0
    uv_scales = (DEFAULT_UV_SCALE, DEFAULT_UV_SCALE)
    diffuse_uv_scale = (1.0, 1.0)
    uv_mode = 0

    mtrl_off = mpos + 28
    mend = mpos + msz
    if mtrl_off + 16 <= mend:
        mmagic = d[mtrl_off:mtrl_off + 4]
        if mmagic in (b"MTRL", b"MTNF"):
            _ver, _data_len, n_params = struct.unpack_from("<3I", d, mtrl_off + 4)
            is_mtnf = (mmagic == b"MTNF")
            for idx in range(min(n_params, 256)):
                ep = mtrl_off + (idx + 1) * 16
                if ep + 16 > mend:
                    break
                name_hash, ptype, _flags, pcount, data_off = struct.unpack_from("<IHHII", d, ep)
                doff = mtrl_off + data_off
                if name_hash == PARAM_DIFFUSE_MAP and ptype == 4:
                    if is_mtnf and doff + 4 <= mend:
                        ref_u32 = struct.unpack_from("<I", d, doff)[0]
                        inst, typ, grp = _resolve_tgi_ref(ref_u32, int_tgis, ext_tgis)
                        if inst and (typ == 0 or typ == 0x00B2D882):
                            diffuse_inst = inst
                            diffuse_grp = grp
                    elif not is_mtnf and doff + 16 <= mend:
                        inst, typ, grp = struct.unpack_from("<QII", d, doff)
                        if inst and (typ == 0 or typ == 0x00B2D882):
                            diffuse_inst = int(inst)
                            diffuse_grp = int(grp)
                elif name_hash == PARAM_MASKED_UV_MODE_DIFFUSE_MAP and ptype == 4:
                    if is_mtnf and doff + 4 <= mend:
                        ref_u32 = struct.unpack_from("<I", d, doff)[0]
                        inst, typ, grp = _resolve_tgi_ref(ref_u32, int_tgis, ext_tgis)
                        if inst and (typ == 0 or typ == 0x00B2D882):
                            masked_diffuse_inst = inst
                            masked_diffuse_grp = grp
                    elif not is_mtnf and doff + 16 <= mend:
                        inst, typ, grp = struct.unpack_from("<QII", d, doff)
                        if inst and (typ == 0 or typ == 0x00B2D882):
                            masked_diffuse_inst = int(inst)
                            masked_diffuse_grp = int(grp)
                elif name_hash == PARAM_ROOF_TOP_MAP and ptype == 4:
                    if is_mtnf and doff + 4 <= mend:
                        ref_u32 = struct.unpack_from("<I", d, doff)[0]
                        inst, typ, grp = _resolve_tgi_ref(ref_u32, int_tgis, ext_tgis)
                        if inst and (typ == 0 or typ == 0x00B2D882):
                            roof_top_inst = inst
                            roof_top_grp = grp
                    elif not is_mtnf and doff + 16 <= mend:
                        inst, typ, grp = struct.unpack_from("<QII", d, doff)
                        if inst and (typ == 0 or typ == 0x00B2D882):
                            roof_top_inst = int(inst)
                            roof_top_grp = int(grp)
                elif name_hash == PARAM_ROOF_RIDGE_MAP and ptype == 4:
                    if is_mtnf and doff + 4 <= mend:
                        ref_u32 = struct.unpack_from("<I", d, doff)[0]
                        inst, typ, grp = _resolve_tgi_ref(ref_u32, int_tgis, ext_tgis)
                        if inst and (typ == 0 or typ == 0x00B2D882):
                            roof_ridge_inst = inst
                            roof_ridge_grp = grp
                    elif not is_mtnf and doff + 16 <= mend:
                        inst, typ, grp = struct.unpack_from("<QII", d, doff)
                        if inst and (typ == 0 or typ == 0x00B2D882):
                            roof_ridge_inst = int(inst)
                            roof_ridge_grp = int(grp)
                elif name_hash == PARAM_ROOF_UV_SCALE and ptype == 1 and pcount >= 2:
                    if doff + 8 <= mend:
                        su, sv = struct.unpack_from("<2f", d, doff)
                        if np.isfinite(su) and np.isfinite(sv) and (abs(su) > 0.0 or abs(sv) > 0.0):
                            roof_uv_scale = (float(su), float(sv))
                elif name_hash == PARAM_ALPHA_MASK_THRESHOLD and ptype == 1 and pcount >= 1:
                    if doff + 4 <= mend:
                        val = struct.unpack_from("<f", d, doff)[0]
                        if np.isfinite(val) and val > 0.0:
                            alpha_threshold = max(0.0, min(1.0, float(val) / 255.0))
                elif name_hash == PARAM_DOUBLE_SIDED and ptype == 2 and pcount >= 1:
                    if doff + 4 <= mend:
                        double_sided = struct.unpack_from("<I", d, doff)[0] != 0
                elif name_hash == PARAM_DIFFUSE_TINT and ptype == 1 and pcount >= 3:
                    if doff + 12 <= mend:
                        r, g, b = struct.unpack_from("<3f", d, doff)
                        if np.isfinite(r) and np.isfinite(g) and np.isfinite(b):
                            tint = (
                                round(max(0.0, min(2.0, float(r))), 3),
                                round(max(0.0, min(2.0, float(g))), 3),
                                round(max(0.0, min(2.0, float(b))), 3),
                            )
                elif name_hash == PARAM_TRANSPARENCY and ptype == 1 and pcount >= 1:
                    if doff + 4 <= mend:
                        val = struct.unpack_from("<f", d, doff)[0]
                        if np.isfinite(val):
                            transparency = max(0.0, min(1.0, float(val)))
                elif name_hash == PARAM_UV_SCALES and ptype == 1 and pcount >= 2:
                    if doff + 8 <= mend:
                        su, sv = struct.unpack_from("<2f", d, doff)
                        if np.isfinite(su) and np.isfinite(sv) and (abs(su) > 0.0 or abs(sv) > 0.0):
                            uv_scales = (float(su), float(sv))
                elif name_hash == PARAM_DIFFUSE_UV_SCALE and ptype == 1 and pcount >= 2:
                    if doff + 8 <= mend:
                        su, sv = struct.unpack_from("<2f", d, doff)
                        if np.isfinite(su) and np.isfinite(sv) and (abs(su) > 0.0 or abs(sv) > 0.0):
                            diffuse_uv_scale = (float(su), float(sv))
                elif name_hash == PARAM_TRIM_UV_MODE and ptype == 1 and pcount >= 1:
                    if doff + 4 <= mend:
                        val = struct.unpack_from("<f", d, doff)[0]
                        if np.isfinite(val):
                            uv_mode = int(np.floor(float(val) + 0.1)) & 0xFF

    if int(shader_hash) == FNV_ROOF:
        if roof_top_inst:
            diffuse_inst = roof_top_inst
            diffuse_grp = roof_top_grp
        if roof_uv_scale is not None:
            diffuse_uv_scale = roof_uv_scale

    return MaterialInfo(
        diffuse_inst=diffuse_inst,
        diffuse_grp=diffuse_grp,
        shader_hash=int(shader_hash),
        alpha_threshold=alpha_threshold,
        double_sided=double_sided,
        tint=tint,
        transparency=transparency,
        uv_scales=uv_scales,
        diffuse_uv_scale=diffuse_uv_scale,
        uv_mode=uv_mode,
        ridge_inst=roof_ridge_inst,
        ridge_grp=roof_ridge_grp,
        masked_diffuse_inst=masked_diffuse_inst,
        masked_diffuse_grp=masked_diffuse_grp,
    )


def parse_matd_resource(buf: bytes) -> Optional[MaterialInfo]:
    if not buf or len(buf) < 28:
        return None
    ch = rcol_parse_chunks(buf)
    if not ch:
        return None
    int_tgis, ext_tgis = _rcol_parse_refs(buf)
    for pos, sz, tag in ch:
        if tag == b"MATD":
            return _parse_matd_info(buf, pos, sz, int_tgis, ext_tgis)
    return None


def _read_mtrl_tex_ref(d: bytes, doff: int, mend: int, is_mtnf: bool, int_tgis, ext_tgis) -> Tuple[int, int]:
    if is_mtnf and doff + 4 <= mend:
        ref_u32 = struct.unpack_from("<I", d, doff)[0]
        inst, typ, grp = _resolve_tgi_ref(ref_u32, int_tgis, ext_tgis)
        if inst and (typ == 0 or typ == 0x00B2D882):
            return int(inst), int(grp)
    elif not is_mtnf and doff + 16 <= mend:
        inst, typ, grp = struct.unpack_from("<QII", d, doff)
        if inst and (typ == 0 or typ == 0x00B2D882):
            return int(inst), int(grp)
    return 0, 0


def parse_water_matd_resource(buf: bytes, style_inst: int = 0) -> Optional[WaterMaterialInfo]:
    if not buf or len(buf) < 28:
        return None
    ch = rcol_parse_chunks(buf)
    if not ch:
        return None
    int_tgis, ext_tgis = _rcol_parse_refs(buf)
    for mpos, msz, mtag in ch:
        if mtag != b"MATD" or msz < 16:
            continue
        shader_hash = int(struct.unpack_from("<I", buf, mpos + 0x0C)[0])
        mtrl_off = mpos + 28
        mend = mpos + msz
        if mtrl_off + 16 > mend:
            return None
        mmagic = buf[mtrl_off:mtrl_off + 4]
        if mmagic not in (b"MTRL", b"MTNF"):
            return None
        _ver, _data_len, n_params = struct.unpack_from("<3I", buf, mtrl_off + 4)
        is_mtnf = (mmagic == b"MTNF")

        diff_inst = diff_grp = 0
        norm_inst = norm_grp = 0
        over_inst = over_grp = 0
        diff_col = (1.0, 1.0, 1.0, 1.0)
        win_tint = (1.0, 1.0, 1.0, 0.3)
        diff_uv = (1.0, 1.0)
        norm_uv = (1.0, 1.0)
        over_uv = (1.0, 1.0)
        norm_scale = 1.0
        spec_pow = 500.0
        spec_str = 1.0

        for idx in range(min(n_params, 256)):
            ep = mtrl_off + (idx + 1) * 16
            if ep + 16 > mend:
                break
            nh, ptype, _flags, pcount, data_off = struct.unpack_from("<IHHII", buf, ep)
            doff = mtrl_off + data_off
            if nh == PARAM_DIFFUSE_MAP and ptype == 4:
                diff_inst, diff_grp = _read_mtrl_tex_ref(buf, doff, mend, is_mtnf, int_tgis, ext_tgis)
            elif nh == PARAM_NORMAL_MAP and ptype == 4:
                norm_inst, norm_grp = _read_mtrl_tex_ref(buf, doff, mend, is_mtnf, int_tgis, ext_tgis)
            elif nh == PARAM_OVERLAY_MAP and ptype == 4:
                over_inst, over_grp = _read_mtrl_tex_ref(buf, doff, mend, is_mtnf, int_tgis, ext_tgis)
            elif nh == PARAM_DIFFUSE_TINT and ptype == 1 and pcount >= 3 and doff + 12 <= mend:
                if pcount >= 4 and doff + 16 <= mend:
                    r, g, b, a = struct.unpack_from("<4f", buf, doff)
                    if np.isfinite(r) and np.isfinite(g) and np.isfinite(b) and np.isfinite(a):
                        diff_col = (float(r), float(g), float(b), float(a))
                else:
                    r, g, b = struct.unpack_from("<3f", buf, doff)
                    if np.isfinite(r) and np.isfinite(g) and np.isfinite(b):
                        diff_col = (float(r), float(g), float(b), 1.0)
            elif nh == PARAM_WINDOW_TINT_COLOR and ptype == 1 and pcount >= 4 and doff + 16 <= mend:
                r, g, b, a = struct.unpack_from("<4f", buf, doff)
                if np.isfinite(r) and np.isfinite(g) and np.isfinite(b) and np.isfinite(a):
                    win_tint = (float(r), float(g), float(b), float(a))
            elif nh == PARAM_DIFFUSE_UV_SCALE and ptype == 1 and pcount >= 2 and doff + 8 <= mend:
                su, sv = struct.unpack_from("<2f", buf, doff)
                if np.isfinite(su) and np.isfinite(sv):
                    diff_uv = (float(su), float(sv))
            elif nh == PARAM_NORMAL_UV_SCALE and ptype == 1 and pcount >= 2 and doff + 8 <= mend:
                su, sv = struct.unpack_from("<2f", buf, doff)
                if np.isfinite(su) and np.isfinite(sv):
                    norm_uv = (float(su), float(sv))
            elif nh == PARAM_OVERLAY_UV_SCALE and ptype == 1 and pcount >= 2 and doff + 8 <= mend:
                su, sv = struct.unpack_from("<2f", buf, doff)
                if np.isfinite(su) and np.isfinite(sv):
                    over_uv = (float(su), float(sv))
            elif nh == PARAM_NORMAL_MAP_SCALE and ptype == 1 and pcount >= 1 and doff + 4 <= mend:
                v = struct.unpack_from("<f", buf, doff)[0]
                if np.isfinite(v):
                    norm_scale = float(v)
            elif nh == PARAM_SPECULAR_POWER and ptype == 1 and pcount >= 1 and doff + 4 <= mend:
                v = struct.unpack_from("<f", buf, doff)[0]
                if np.isfinite(v):
                    spec_pow = float(v)
            elif nh == PARAM_SPECULAR_STRENGTH and ptype == 1 and pcount >= 1 and doff + 4 <= mend:
                v = struct.unpack_from("<f", buf, doff)[0]
                if np.isfinite(v):
                    spec_str = float(v)

        return WaterMaterialInfo(
            style_inst=int(style_inst),
            shader_hash=shader_hash,
            diffuse_inst=diff_inst,
            diffuse_grp=diff_grp,
            normal_inst=norm_inst,
            normal_grp=norm_grp,
            overlay_inst=over_inst,
            overlay_grp=over_grp,
            diffuse_color=diff_col,
            window_tint_color=win_tint,
            diffuse_uv_scale=diff_uv,
            normal_uv_scale=norm_uv,
            overlay_uv_scale=over_uv,
            normal_map_scale=norm_scale,
            specular_power=spec_pow,
            specular_strength=spec_str,
        )
    return None


def parse_modl_material(buf: bytes, variant_hash: int = 0) -> Optional[MaterialInfo]:
    if not buf or len(buf) < 28:
        return None
    ch = rcol_parse_chunks(buf)
    if not ch:
        return None
    int_tgis, ext_tgis = _rcol_parse_refs(buf)
    vh = int(variant_hash) & 0xFFFFFFFF

    mtst_fallback: Optional[int] = None
    for idx, (mpos, msz, mtag) in enumerate(ch):
        if mtag != b"MTST" or msz < 32:
            continue
        cnt = struct.unpack_from("<I", buf, mpos + 16)[0]
        if cnt == 0:
            continue
        first_ref = 0
        matched_ref = 0
        for i in range(cnt):
            ep = mpos + 20 + i * 12
            if ep + 12 > mpos + msz:
                break
            ref, h1, h2 = struct.unpack_from("<3I", buf, ep)
            if i == 0:
                first_ref = ref
            if vh and (h1 == vh or h2 == vh):
                matched_ref = ref
                break
        mlod_i = next((j for j, c in enumerate(ch) if c[2] == b"MLOD"), 0)
        for chosen in ([matched_ref] if matched_ref else []) + ([first_ref] if first_ref else []):
            if (chosen >> 24) == 0x10:
                ti = mlod_i + (chosen & 0xFFFFFF)
                if 0 <= ti < len(ch) and ch[ti][2] == b"MATD":
                    if matched_ref and chosen == matched_ref:
                        return _parse_matd_info(buf, ch[ti][0], ch[ti][1], int_tgis, ext_tgis)
                    if mtst_fallback is None:
                        mtst_fallback = ti

    if mtst_fallback is not None:
        p, s, _ = ch[mtst_fallback]
        return _parse_matd_info(buf, p, s, int_tgis, ext_tgis)

    for pos, sz, tag in ch:
        if tag == b"MATD":
            info = _parse_matd_info(buf, pos, sz, int_tgis, ext_tgis)
            if info is not None and (info.diffuse_inst or info.shader_hash):
                return info
    return None


def _is_shadow_material(d: bytes, ch: List[Tuple[int, int, bytes]], tags: List[bytes], mat_idx: Optional[int],
                        mi: int) -> bool:
    ti = _resolve_matd_idx(d, ch, mat_idx, mi)
    if ti is None:
        return False
    tpos, tsz, ttag = ch[ti]
    if ttag != b"MATD" or tsz < 16:
        return False
    shader_hash = struct.unpack_from("<I", d, tpos + 0x0C)[0]
    return shader_hash in (FNV_DROPSHADOW, SHADOW_MATD_SHADER, FNV_SHADOW_DECAL, FNV_OCCLUDER, FNV_BACKDROP)


def parse_ftpt_chunk(d: bytes) -> Tuple[Tuple[int, int, int], List[Tuple[int, int, int, List[Tuple[float, float]]]]]:
    ch = rcol_parse_chunks(d)
    if not ch:
        return (0, 0, 0), []
    for pos, sz, tag in ch:
        if tag != b"FTPT" or sz < 25:
            continue
        raw = d[pos:pos + sz]
        ver = struct.unpack_from("<I", raw, 4)[0]
        tmpl_inst, tmpl_type, tmpl_grp = struct.unpack_from("<QII", raw, 8)
        n_areas = raw[24]
        p = 25
        area_tail = 41 if ver >= 12 else 0
        areas: List[Tuple[int, int, int, List[Tuple[float, float]]]] = []
        for _ in range(n_areas):
            if p + 10 > len(raw):
                break
            name_hash, priority, area_flags, n_pts = struct.unpack_from("<IBIB", raw, p)
            p += 10
            if p + n_pts * 8 > len(raw):
                break
            coords = struct.unpack_from(f"<{n_pts * 2}f", raw, p)
            p += n_pts * 8
            if area_tail and p + area_tail > len(raw):
                break
            p += area_tail
            pts = [(float(coords[2 * i]), float(coords[2 * i + 1])) for i in range(n_pts)]
            areas.append((int(name_hash), int(priority), int(area_flags), pts))
        return (int(tmpl_inst), int(tmpl_type), int(tmpl_grp)), areas
    return (0, 0, 0), []


def rcol_parse_chunks(d: bytes) -> Optional[List[Tuple[int, int, bytes]]]:
    if len(d) < 20:
        return None
    ver, npub, unused, nex, nint = struct.unpack_from("<5I", d, 0)
    if ver != 3 or unused != 0 or nint > 512 or nex > 512 or npub > nint:
        return None
    dir_off = 20 + 16 * (nint + nex)
    if dir_off + 8 * nint > len(d):
        return None
    chunks = []
    for i in range(nint):
        pos, size = struct.unpack_from("<II", d, dir_off + 8 * i)
        if pos + size > len(d):
            return None
        chunks.append((pos, size, d[pos:pos + 4]))
    return chunks


def _decode_vbuf_positions_and_uv(
    d: bytes,
    vb_off: int,
    vb_size: int,
    voff: int,
    vcount: int,
    stride: int,
    vrtf: Optional[Tuple[int, int]],
    uv_scales: Tuple[float, float] = (DEFAULT_UV_SCALE, DEFAULT_UV_SCALE),
    decode_colors: bool = False,
):
    if vb_size < 16 or stride <= 0 or vcount <= 0:
        return (None, None, None) if decode_colors else (None, None)
    ver = struct.unpack_from("<I", d, vb_off + 4)[0]
    hdr_sz = 0x10 if ver > 0xFF else 0x0C
    data_start = vb_off + hdr_sz + voff
    if data_start + vcount * stride > vb_off + vb_size:
        return (None, None, None) if decode_colors else (None, None)

    # usage == 0: Position (fmt == 2: 3*f32; fmt == 7: 4*i16 xyz/w)
    # usage == 1: Normal   (fmt == 8: 4*u8)
    # usage == 6: Color    (uidx == 0: Color0, fmt == 8: 4*u8 RGBA)
    pos_off = 0
    pos_fmt = 7
    uv_off = -1
    uv_fmt = -1
    col_off = -1
    col_fmt = -1
    if vrtf is not None and vrtf[1] >= 20:
        vo, vs = vrtf
        if d[vo:vo + 4] == b"VRTF":
            n_el = struct.unpack_from("<I", d, vo + 12)[0]
            ep = vo + 0x14
            for _ in range(min(n_el, 32)):
                if ep + 4 > vo + vs:
                    break
                usage, uidx, dtype, offset = d[ep], d[ep + 1], d[ep + 2], d[ep + 3]
                ep += 4
                if usage == 0 and uidx == 0:
                    pos_fmt = dtype
                    pos_off = offset
                elif usage == 2 and uidx == 0:
                    uv_fmt = dtype
                    uv_off = offset
                elif usage == 6 and uidx == 0:
                    col_fmt = dtype
                    col_off = offset

    raw = np.frombuffer(d, dtype=np.uint8, count=vcount * stride, offset=data_start).reshape(vcount, stride)
    verts: Optional[np.ndarray] = None
    if pos_fmt == 7 and pos_off + 8 <= stride:
        q = np.ascontiguousarray(raw[:, pos_off:pos_off + 8]).view("<i2").reshape(vcount, 4).astype(np.float32)
        w = q[:, 3:4]
        w = np.where(w != 0.0, w, 1.0)
        verts = (q[:, :3] / w).astype(np.float32, copy=False)
    elif pos_fmt == 2 and pos_off + 12 <= stride:
        pos = np.ascontiguousarray(raw[:, pos_off:pos_off + 12]).view("<f4").reshape(vcount, 3)
        verts = pos.astype(np.float32, copy=True)
    if verts is None:
        return (None, None, None) if decode_colors else (None, None)

    uvs: Optional[np.ndarray] = None
    if uv_off >= 0 and uv_fmt == 6 and uv_off + 4 <= stride:
        uv_raw = np.ascontiguousarray(raw[:, uv_off:uv_off + 4]).view("<i2").reshape(vcount, 2).astype(np.float32)
        su, sv = uv_scales
        uvs = np.empty_like(uv_raw, dtype=np.float32)
        uvs[:, 0] = uv_raw[:, 0] * su
        uvs[:, 1] = 1.0 - (uv_raw[:, 1] * sv)
    elif uv_off >= 0 and uv_fmt == 1 and uv_off + 8 <= stride:
        uv_raw = np.ascontiguousarray(raw[:, uv_off:uv_off + 8]).view("<f4").reshape(vcount, 2).astype(np.float32)
        uvs = np.empty_like(uv_raw, dtype=np.float32)
        uvs[:, 0] = uv_raw[:, 0]
        uvs[:, 1] = 1.0 - uv_raw[:, 1]

    if not decode_colors:
        return verts, uvs

    colors: Optional[np.ndarray] = None
    if col_off >= 0 and col_fmt == 8 and col_off + 4 <= stride:
        colors = (np.ascontiguousarray(raw[:, col_off:col_off + 4]).astype(np.float32) * (1.0 / 255.0))
    return verts, uvs, colors


def _decode_ibuf_tris(d: bytes, ib_off: int, ib_size: int, istart: int, tcount: int) -> Optional[np.ndarray]:
    if ib_size < 12 or tcount <= 0:
        return None
    ver, flags = struct.unpack_from("<II", d, ib_off + 4)
    hdr_sz = 0x10 if ver >= 2 else 0x0C
    is_u32 = (flags & 6) != 0
    is_delta = (flags & 5) == 1
    elem_sz = 4 if is_u32 else 2
    n_idx_total = (ib_size - hdr_sz) // elem_sz
    if n_idx_total <= 0 or istart + tcount * 3 > n_idx_total:
        return None
    if is_delta:
        dt = np.int32 if is_u32 else np.int16
        arr = np.frombuffer(d, dtype=dt, count=n_idx_total, offset=ib_off + hdr_sz).astype(np.int32)
        arr = np.cumsum(arr, dtype=np.int32)
        if not is_u32:
            arr &= 0xFFFF
        tris = arr[istart:istart + tcount * 3].reshape(tcount, 3)
        return tris
    dt = np.uint32 if is_u32 else np.uint16
    arr = np.frombuffer(d, dtype=dt, count=tcount * 3, offset=ib_off + hdr_sz + istart * elem_sz)
    return arr.astype(np.int32).reshape(tcount, 3)


def decode_modl_meshes(
    d: bytes,
    skip_dropshadow: bool = True,
    variant_hash: int = 0,
    include_colors: bool = False,
):
    try:
        ch = rcol_parse_chunks(d)
    except Exception as e:
        print(f"[sims4] MODL/MLOD parse failed (chunks): {e}")
        return []
    if not ch:
        return []
    try:
        int_tgis, ext_tgis = _rcol_parse_refs(d)
    except Exception as e:
        print(f"[sims4] MODL/MLOD parse failed (refs): {e}")
        return []
    tags = [c[2] for c in ch]
    if b"MLOD" not in tags:
        return []
    mi = tags.index(b"MLOD")
    mp, ms = ch[mi][0], ch[mi][1]
    if ms < 12:
        return []
    mlod_ver = struct.unpack_from("<I", d, mp + 4)[0]
    nmesh = struct.unpack_from("<I", d, mp + 8)[0]
    rs = mp + 0x0C
    out = []

    def resolve_ref(x: int) -> Optional[int]:
        if (x >> 24) == 0x10:
            i = mi + (x & 0xFFFFFF)
            return i if 0 <= i < len(ch) else None
        return None

    for _ in range(nmesh):
        if rs + 0x48 > mp + ms:
            break
        size = struct.unpack_from("<I", d, rs)[0]
        rend = rs + 4 + size
        if rend > mp + ms or size < 0x48:
            break
        w = struct.unpack_from(f"<{size // 4}I", d, rs + 4)
        rs = rend
        if skip_dropshadow and mlod_ver > 0x204 and (w[5] & MLOD_FLAG_VISIBLE) == 0:
            continue
        mat_idx = resolve_ref(w[1]) if w[1] else None
        if skip_dropshadow and _is_shadow_material(d, ch, tags, mat_idx, mi):
            continue
        mat_info: Optional[MaterialInfo] = None
        matd_i = _resolve_matd_idx(d, ch, mat_idx, mi, variant_hash=variant_hash)
        if matd_i is not None:
            mat_info = _parse_matd_info(d, ch[matd_i][0], ch[matd_i][1], int_tgis, ext_tgis)
        vrt = resolve_ref(w[2]) if w[2] else None
        vbf = resolve_ref(w[3])
        ibf = resolve_ref(w[4])
        voff, istart, vcount, tcount = w[6], w[8], w[10], w[11]
        if vbf is None or ibf is None or tags[vbf] != b"VBUF" or tags[ibf] != b"IBUF" or not vcount or not tcount:
            continue
        vb, ib = ch[vbf], ch[ibf]

        stride = None
        if vb[1] >= 16:
            iref = resolve_ref(struct.unpack_from("<I", d, vb[0] + 12)[0])
            if iref is not None and ch[iref][1] >= 16:
                iw = struct.unpack_from(f"<{ch[iref][1] // 4}I", d, ch[iref][0])
                for j in range(1, len(iw) - 2):
                    if iw[j + 1] == vcount and iw[j + 2] == voff and 0 < iw[j] < 256:
                        stride = iw[j]
                        break
        if stride is None and vrt is not None and ch[vrt][1] >= 12 and tags[vrt] == b"VRTF":
            s_cand = struct.unpack_from("<I", d, ch[vrt][0] + 8)[0]
            if 12 <= s_cand < 256:
                stride = s_cand
        if stride is None:
            ver_vb = struct.unpack_from("<I", d, vb[0] + 4)[0]
            hdr_vb = 0x10 if ver_vb > 0xFF else 0x0C
            rem_vb = vb[1] - hdr_vb - voff
            if vcount > 0 and rem_vb > 0 and rem_vb % vcount == 0:
                stride = rem_vb // vcount
        if not stride:
            continue

        uv_scales = mat_info.uv_scales if mat_info is not None else (DEFAULT_UV_SCALE, DEFAULT_UV_SCALE)
        try:
            if include_colors:
                verts, uvs, colors = _decode_vbuf_positions_and_uv(
                    d, vb[0], vb[1], voff, vcount, stride,
                    (ch[vrt][0], ch[vrt][1]) if vrt is not None else None,
                    uv_scales=uv_scales,
                    decode_colors=True,
                )
            else:
                verts, uvs = _decode_vbuf_positions_and_uv(
                    d, vb[0], vb[1], voff, vcount, stride,
                    (ch[vrt][0], ch[vrt][1]) if vrt is not None else None,
                    uv_scales=uv_scales,
                )
                colors = None
            tris = _decode_ibuf_tris(d, ib[0], ib[1], istart, tcount)
        except Exception as e:
            print(f"[sims4] MODL/MLOD sub-mesh decode skipped: {e}")
            continue
        if verts is None or tris is None or len(verts) == 0 or len(tris) == 0:
            continue
        if not np.isfinite(verts).all():
            print("[sims4] MODL/MLOD sub-mesh skipped: non-finite vertex coordinates")
            continue
        if len(tris) and (tris.min() < 0 or tris.max() >= len(verts)):
            continue
        if include_colors:
            out.append((verts, tris, uvs, mat_info, colors))
        else:
            out.append((verts, tris, uvs, mat_info))
    return out
