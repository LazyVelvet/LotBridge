# -*- coding: utf-8 -*-

import math
import os
from typing import Dict, Optional, Tuple

import bpy

from .config import BASE_GRASS_COLOR, CATEGORY_COLORS, WATER_COLOR
from .core.dst import (
    AlphaFlagsCache,
    DEFAULT_MAX_CC_TEXTURE_SIZE,
    clear_mods_dds_cache,
    dds_has_semitransparent_glass_alpha,
    dds_has_translucent_alpha,
    decode_dds_rgba_mip0,
    default_mods_dds_dir,
    ensure_dds_cached,
    prefetch_dds_cache,
)
from .geom.terrain import TERRAIN_PAINT_MAX_LAYERS, TERRAIN_PAINT_UV_SCALE, compute_terrain_paint_weights
from .core.rcol_mesh import (
    ALPHA_CLIP_SHADERS,
    FNV_FLAT_MIRROR,
    FNV_FULL_BRIGHT,
    FNV_PHONG,
    FNV_ROOF,
    FNV_STAIR_RAILINGS,
    FNV_WALL,
    FOLIAGE_VCOL_SHADERS,
    GLASS_SHADERS,
)
from .scene import mark_ours


_SUN_SHADE_GROUP_NAME = "S4_SunShade_Group"


def _get_sun_shade_group() -> bpy.types.ShaderNodeTree:
    ng = bpy.data.node_groups.get(_SUN_SHADE_GROUP_NAME)
    if ng is not None and len(ng.nodes) > 0 and "Color" in ng.inputs and "Shaded" in ng.outputs:
        return ng
    if ng is None:
        ng = bpy.data.node_groups.new(_SUN_SHADE_GROUP_NAME, 'ShaderNodeTree')
    ng.nodes.clear()
    ng.inputs.clear()
    ng.outputs.clear()
    mark_ours(ng)

    in_col = ng.inputs.new('NodeSocketColor', 'Color')
    in_col.default_value = (0.8, 0.8, 0.8, 1.0)
    ng.outputs.new('NodeSocketColor', 'Shaded')

    n_in = ng.nodes.new("NodeGroupInput")
    n_in.location = (-380.0, 0.0)
    n_out = ng.nodes.new("NodeGroupOutput")
    n_out.location = (420.0, 0.0)

    geom = ng.nodes.new("ShaderNodeNewGeometry")
    geom.location = (-380.0, 220.0)

    dot = ng.nodes.new("ShaderNodeVectorMath")
    dot.operation = 'DOT_PRODUCT'
    dot.inputs[1].default_value = (0.45, 0.35, 0.82)
    dot.location = (-180.0, 220.0)

    mrange = ng.nodes.new("ShaderNodeMapRange")
    mrange.clamp = True
    mrange.inputs["From Min"].default_value = -1.0
    mrange.inputs["From Max"].default_value = 1.0
    mrange.inputs["To Min"].default_value = 0.45
    mrange.inputs["To Max"].default_value = 1.05
    mrange.location = (20.0, 220.0)

    scale = ng.nodes.new("ShaderNodeVectorMath")
    scale.operation = 'SCALE'
    scale.location = (220.0, 80.0)

    ng.links.new(geom.outputs["Normal"], dot.inputs[0])
    ng.links.new(dot.outputs["Value"], mrange.inputs["Value"])
    ng.links.new(n_in.outputs["Color"], scale.inputs[0])
    ng.links.new(mrange.outputs["Result"], scale.inputs["Scale"])
    ng.links.new(scale.outputs["Vector"], n_out.inputs["Shaded"])
    return ng


def _add_sun_shade_nodes(nt, color_socket, fallback_rgb=(0.8, 0.8, 0.8), base_x: float = -300.0, base_y: float = 0.0):
    grp = nt.nodes.new("ShaderNodeGroup")
    grp.node_tree = _get_sun_shade_group()
    grp.location = (base_x, base_y)
    if color_socket is not None:
        nt.links.new(color_socket, grp.inputs["Color"])
    else:
        grp.inputs["Color"].default_value = (fallback_rgb[0], fallback_rgb[1], fallback_rgb[2], 1.0)
    return grp.outputs["Shaded"]


def _make_flat_material(name: str, rgba, roughness: float = 0.75, alpha_blend: bool = False) -> bpy.types.Material:
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
        mark_ours(mat)
    mat.diffuse_color = rgba
    mat.roughness = roughness

    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (600.0, 0.0)
    shaded = _add_sun_shade_nodes(nt, None, (rgba[0], rgba[1], rgba[2]), base_x=-200.0, base_y=0.0)

    emis = nt.nodes.new("ShaderNodeEmission")
    emis.inputs["Strength"].default_value = 1.0
    emis.location = (200.0, 0.0)
    nt.links.new(shaded, emis.inputs["Color"])

    if alpha_blend and len(rgba) >= 4 and rgba[3] < 1.0:
        mix = nt.nodes.new("ShaderNodeMixShader")
        mix.inputs["Fac"].default_value = rgba[3]
        mix.location = (400.0, 0.0)
        trans = nt.nodes.new("ShaderNodeBsdfTransparent")
        trans.location = (200.0, -140.0)
        nt.links.new(trans.outputs["BSDF"], mix.inputs[1])
        nt.links.new(emis.outputs["Emission"], mix.inputs[2])
        nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
        mat.blend_method = 'BLEND'
    else:
        nt.links.new(emis.outputs["Emission"], out.inputs["Surface"])
        mat.blend_method = 'OPAQUE'

    try:
        mat.shadow_method = 'NONE'
    except Exception:
        pass
    return mat


def _make_s4_material(
    name: str,
    image: Optional[bpy.types.Image],
    shader_hash: int,
    alpha_threshold: float,
    tint: Tuple[float, float, float],
    double_sided: bool,
    transparency: float,
    use_vcol: bool = False,
    has_blend_alpha: bool = False,
    cutout_image: Optional[bpy.types.Image] = None,
) -> bpy.types.Material:
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
        mark_ours(mat)

    is_mirror = (shader_hash == FNV_FLAT_MIRROR)
    is_glass = (shader_hash in GLASS_SHADERS)
    is_phong_glass = (shader_hash == FNV_PHONG) and bool(has_blend_alpha) and (image is not None)
    is_explicit_clip = (alpha_threshold > 0.0) and (not is_glass) and (not is_phong_glass)
    is_blend_alpha = bool(has_blend_alpha) and (image is not None) and (not is_mirror) and (not is_explicit_clip)
    is_fullbright = (shader_hash == FNV_FULL_BRIGHT)
    is_clip = (not is_glass) and (not is_blend_alpha) and (is_explicit_clip or (shader_hash in ALPHA_CLIP_SHADERS))

    if is_mirror:
        base_rgb = (0.78, 0.84, 0.88)
        mat.diffuse_color = (*base_rgb, 1.0)
        mat.metallic = 0.9
        mat.roughness = 0.05
    elif is_glass:
        base_rgb = tint if tint != (1.0, 1.0, 1.0) else (0.72, 0.86, 0.92)
        alpha_val = transparency if transparency < 0.99 else 0.42
        mat.diffuse_color = (*base_rgb, alpha_val)
        mat.roughness = 0.1
    else:
        base_rgb = tint
        mat.diffuse_color = (tint[0], tint[1], tint[2], 1.0)
        mat.roughness = 0.7

    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (700.0, 0.0)
    color_sock = None
    alpha_sock = None
    col_x = -680.0

    if image is not None and not is_mirror:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = image
        tex.interpolation = 'Linear'
        tex.location = (col_x, -40.0)
        color_sock = tex.outputs["Color"]
        alpha_sock = tex.outputs["Alpha"]
        col_x += 300.0
        if tint != (1.0, 1.0, 1.0):
            mul = nt.nodes.new("ShaderNodeVectorMath")
            mul.operation = 'MULTIPLY'
            mul.inputs[1].default_value = tint
            mul.location = (col_x, 0.0)
            nt.links.new(color_sock, mul.inputs[0])
            color_sock = mul.outputs["Vector"]
            col_x += 180.0
        if use_vcol and shader_hash in FOLIAGE_VCOL_SHADERS:
            vcol = nt.nodes.new("ShaderNodeAttribute")
            vcol.attribute_name = "Color0"
            vcol.location = (col_x - 180.0, -220.0)
            mul_vc = nt.nodes.new("ShaderNodeVectorMath")
            mul_vc.operation = 'MULTIPLY'
            mul_vc.location = (col_x, -80.0)
            nt.links.new(color_sock, mul_vc.inputs[0])
            nt.links.new(vcol.outputs["Color"], mul_vc.inputs[1])
            color_sock = mul_vc.outputs["Vector"]
            col_x += 180.0

    emis = nt.nodes.new("ShaderNodeEmission")
    emis.inputs["Strength"].default_value = 1.0
    emis.location = (260.0, 40.0)
    if is_fullbright:
        if color_sock is not None:
            nt.links.new(color_sock, emis.inputs["Color"])
        else:
            emis.inputs["Color"].default_value = (base_rgb[0], base_rgb[1], base_rgb[2], 1.0)
    else:
        shaded = _add_sun_shade_nodes(nt, color_sock, base_rgb, base_x=-180.0, base_y=120.0)
        nt.links.new(shaded, emis.inputs["Color"])

    if cutout_image is not None:
        uv_node = nt.nodes.new("ShaderNodeUVMap")
        uv_node.uv_map = "CutoutUV"
        uv_node.location = (-380.0, -340.0)

        cut_tex = nt.nodes.new("ShaderNodeTexImage")
        cut_tex.image = cutout_image
        cut_tex.interpolation = 'Linear'
        cut_tex.extension = 'EXTEND'
        cut_tex.location = (-180.0, -340.0)
        nt.links.new(uv_node.outputs["UV"], cut_tex.inputs["Vector"])

        cut_gt = nt.nodes.new("ShaderNodeMath")
        cut_gt.operation = 'GREATER_THAN'
        cut_gt.inputs[1].default_value = 0.5
        cut_gt.location = (80.0, -340.0)
        nt.links.new(cut_tex.outputs["Alpha"], cut_gt.inputs[0])

        fac_sock = cut_gt.outputs["Value"]
        if is_clip and alpha_sock is not None:
            thr = alpha_threshold if alpha_threshold > 0.0 else 0.5
            gt = nt.nodes.new("ShaderNodeMath")
            gt.operation = 'GREATER_THAN'
            gt.inputs[1].default_value = thr
            gt.location = (80.0, -200.0)
            nt.links.new(alpha_sock, gt.inputs[0])
            mul_c = nt.nodes.new("ShaderNodeMath")
            mul_c.operation = 'MULTIPLY'
            mul_c.location = (260.0, -260.0)
            nt.links.new(gt.outputs["Value"], mul_c.inputs[0])
            nt.links.new(fac_sock, mul_c.inputs[1])
            fac_sock = mul_c.outputs["Value"]

        mix = nt.nodes.new("ShaderNodeMixShader")
        mix.location = (480.0, 0.0)
        trans = nt.nodes.new("ShaderNodeBsdfTransparent")
        trans.location = (260.0, -100.0)
        nt.links.new(fac_sock, mix.inputs["Fac"])
        nt.links.new(trans.outputs["BSDF"], mix.inputs[1])
        nt.links.new(emis.outputs["Emission"], mix.inputs[2])
        nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
        mat.blend_method = 'CLIP'
        mat.alpha_threshold = 0.5
        try:
            mat.show_transparent_back = False
        except Exception:
            pass
    elif is_glass or is_blend_alpha:
        mix = nt.nodes.new("ShaderNodeMixShader")
        mix.location = (480.0, 0.0)
        trans = nt.nodes.new("ShaderNodeBsdfTransparent")
        trans.location = (260.0, -100.0)
        if alpha_sock is not None:
            if transparency < 0.99:
                mul_a = nt.nodes.new("ShaderNodeMath")
                mul_a.operation = 'MULTIPLY'
                mul_a.inputs[1].default_value = transparency
                mul_a.location = (60.0, -200.0)
                nt.links.new(alpha_sock, mul_a.inputs[0])
                nt.links.new(mul_a.outputs["Value"], mix.inputs["Fac"])
            else:
                nt.links.new(alpha_sock, mix.inputs["Fac"])
        else:
            mix.inputs["Fac"].default_value = transparency if transparency < 0.99 else 0.42
        nt.links.new(trans.outputs["BSDF"], mix.inputs[1])
        nt.links.new(emis.outputs["Emission"], mix.inputs[2])
        nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
        mat.blend_method = 'BLEND'
    elif is_clip and alpha_sock is not None:
        thr = alpha_threshold if alpha_threshold > 0.0 else 0.5
        gt = nt.nodes.new("ShaderNodeMath")
        gt.operation = 'GREATER_THAN'
        gt.inputs[1].default_value = thr
        gt.location = (60.0, -200.0)
        nt.links.new(alpha_sock, gt.inputs[0])

        mix = nt.nodes.new("ShaderNodeMixShader")
        mix.location = (480.0, 0.0)
        trans = nt.nodes.new("ShaderNodeBsdfTransparent")
        trans.location = (260.0, -100.0)
        nt.links.new(gt.outputs["Value"], mix.inputs["Fac"])
        nt.links.new(trans.outputs["BSDF"], mix.inputs[1])
        nt.links.new(emis.outputs["Emission"], mix.inputs[2])
        nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
        mat.blend_method = 'CLIP'
        mat.alpha_threshold = thr
        try:
            mat.show_transparent_back = False
        except Exception:
            pass
    else:
        nt.links.new(emis.outputs["Emission"], out.inputs["Surface"])
        mat.blend_method = 'OPAQUE'

    mat.use_backface_culling = False if (is_clip or double_sided or cutout_image is not None) else True
    try:
        mat.shadow_method = 'CLIP' if ((is_clip and alpha_sock is not None) or cutout_image is not None) else 'NONE'
    except Exception:
        pass
    return mat


def _make_roof_material(
    name: str,
    diff_image: Optional[bpy.types.Image],
    ridge_image: Optional[bpy.types.Image],
    diffuse_uv_scale: Tuple[float, float],
    alpha_threshold: float,
    tint: Tuple[float, float, float],
    double_sided: bool,
    transparency: float,
    has_blend_alpha: bool = False,
) -> bpy.types.Material:
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
        mark_ours(mat)

    mat.diffuse_color = (tint[0], tint[1], tint[2], 1.0)
    mat.roughness = 0.7
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (760.0, 0.0)

    du = float(diffuse_uv_scale[0]) if abs(float(diffuse_uv_scale[0])) > 1e-6 else 1.0
    dv = float(diffuse_uv_scale[1]) if abs(float(diffuse_uv_scale[1])) > 1e-6 else 1.0

    color_sock = None
    alpha_sock = None

    if diff_image is not None:
        uv_map = nt.nodes.new("ShaderNodeUVMap")
        uv_map.uv_map = "UVMap"
        uv_map.location = (-1040.0, 160.0)

        map_d = nt.nodes.new("ShaderNodeMapping")
        map_d.vector_type = 'POINT'
        map_d.inputs["Location"].default_value = (0.0, 1.0, 0.0)
        map_d.inputs["Scale"].default_value = (du, -dv, 1.0)
        map_d.location = (-840.0, 160.0)
        nt.links.new(uv_map.outputs["UV"], map_d.inputs["Vector"])

        diff_tex = nt.nodes.new("ShaderNodeTexImage")
        diff_tex.image = diff_image
        diff_tex.interpolation = 'Linear'
        diff_tex.extension = 'REPEAT'
        diff_tex.location = (-620.0, 160.0)
        nt.links.new(map_d.outputs["Vector"], diff_tex.inputs["Vector"])
        color_sock = diff_tex.outputs["Color"]
        alpha_sock = diff_tex.outputs["Alpha"]

    if ridge_image is not None:
        uv_atlas = nt.nodes.new("ShaderNodeUVMap")
        uv_atlas.uv_map = "UVAtlas"
        uv_atlas.location = (-1040.0, -180.0)

        map_r = nt.nodes.new("ShaderNodeMapping")
        map_r.vector_type = 'POINT'
        map_r.inputs["Location"].default_value = (0.0, 1.0, 0.0)
        map_r.inputs["Scale"].default_value = (1.0, -1.0, 1.0)
        map_r.location = (-840.0, -180.0)
        nt.links.new(uv_atlas.outputs["UV"], map_r.inputs["Vector"])

        ridge_tex = nt.nodes.new("ShaderNodeTexImage")
        ridge_tex.image = ridge_image
        ridge_tex.interpolation = 'Linear'
        ridge_tex.extension = 'EXTEND'
        ridge_tex.location = (-620.0, -180.0)
        nt.links.new(map_r.outputs["Vector"], ridge_tex.inputs["Vector"])

        if color_sock is not None:
            mix_rgb = nt.nodes.new("ShaderNodeMixRGB")
            mix_rgb.blend_type = 'MIX'
            mix_rgb.location = (-340.0, 40.0)
            nt.links.new(ridge_tex.outputs["Alpha"], mix_rgb.inputs["Fac"])
            nt.links.new(color_sock, mix_rgb.inputs["Color1"])
            nt.links.new(ridge_tex.outputs["Color"], mix_rgb.inputs["Color2"])
            color_sock = mix_rgb.outputs["Color"]
        else:
            color_sock = ridge_tex.outputs["Color"]
            alpha_sock = ridge_tex.outputs["Alpha"]

    col_x = -160.0
    if color_sock is not None and tint != (1.0, 1.0, 1.0):
        mul = nt.nodes.new("ShaderNodeVectorMath")
        mul.operation = 'MULTIPLY'
        mul.inputs[1].default_value = tint
        mul.location = (col_x, 40.0)
        nt.links.new(color_sock, mul.inputs[0])
        color_sock = mul.outputs["Vector"]
        col_x += 180.0

    shaded = _add_sun_shade_nodes(nt, color_sock, tint, base_x=col_x, base_y=80.0)
    emis = nt.nodes.new("ShaderNodeEmission")
    emis.inputs["Strength"].default_value = 1.0
    emis.location = (280.0, 40.0)
    nt.links.new(shaded, emis.inputs["Color"])

    is_explicit_clip = alpha_threshold > 0.0
    is_blend = bool(has_blend_alpha) and (diff_image is not None) and (not is_explicit_clip)
    if is_blend:
        mix = nt.nodes.new("ShaderNodeMixShader")
        mix.location = (520.0, 0.0)
        trans = nt.nodes.new("ShaderNodeBsdfTransparent")
        trans.location = (280.0, -120.0)
        if alpha_sock is not None:
            if transparency < 0.99:
                mul_a = nt.nodes.new("ShaderNodeMath")
                mul_a.operation = 'MULTIPLY'
                mul_a.inputs[1].default_value = transparency
                mul_a.location = (80.0, -200.0)
                nt.links.new(alpha_sock, mul_a.inputs[0])
                nt.links.new(mul_a.outputs["Value"], mix.inputs["Fac"])
            else:
                nt.links.new(alpha_sock, mix.inputs["Fac"])
        else:
            mix.inputs["Fac"].default_value = max(0.0, min(1.0, transparency))
        nt.links.new(trans.outputs["BSDF"], mix.inputs[1])
        nt.links.new(emis.outputs["Emission"], mix.inputs[2])
        nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
        mat.blend_method = 'BLEND'
    elif is_explicit_clip and alpha_sock is not None:
        mix = nt.nodes.new("ShaderNodeMixShader")
        mix.location = (520.0, 0.0)
        trans = nt.nodes.new("ShaderNodeBsdfTransparent")
        trans.location = (280.0, -120.0)
        gt = nt.nodes.new("ShaderNodeMath")
        gt.operation = 'GREATER_THAN'
        gt.inputs[1].default_value = max(0.05, min(0.95, alpha_threshold))
        gt.location = (80.0, -200.0)
        nt.links.new(alpha_sock, gt.inputs[0])
        nt.links.new(gt.outputs["Value"], mix.inputs["Fac"])
        nt.links.new(trans.outputs["BSDF"], mix.inputs[1])
        nt.links.new(emis.outputs["Emission"], mix.inputs[2])
        nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
        mat.blend_method = 'CLIP'
        mat.alpha_threshold = max(0.05, min(0.95, alpha_threshold))
    else:
        nt.links.new(emis.outputs["Emission"], out.inputs["Surface"])
        mat.blend_method = 'OPAQUE'

    mat.use_backface_culling = False if (is_explicit_clip or double_sided) else True
    try:
        mat.shadow_method = 'CLIP' if (is_explicit_clip and alpha_sock is not None) else 'NONE'
    except Exception:
        pass
    return mat


def _srgb_to_linear_np(arr):
    import numpy as np
    c = np.clip(arr, 0.0, 1.0)
    return np.where(c <= 0.04045, c * (1.0 / 12.92), ((c + 0.055) * (1.0 / 1.055)) ** 2.4).astype(np.float32)


def _linear_to_srgb_np(arr):
    import numpy as np
    c = np.clip(arr, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * (c ** (1.0 / 2.4)) - 0.055).astype(np.float32)


def _bilinear_sample_clamp(grid, gx, gy):
    import numpy as np
    h, w = grid.shape
    cx = np.clip(gx, 0.0, float(w - 1))
    cy = np.clip(gy, 0.0, float(h - 1))
    x0 = np.floor(cx).astype(np.int32)
    y0 = np.floor(cy).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (cx - x0).astype(np.float32)
    fy = (cy - y0).astype(np.float32)
    v00 = grid[y0, x0]
    v10 = grid[y0, x1]
    v01 = grid[y1, x0]
    v11 = grid[y1, x1]
    top = v00 + (v10 - v00) * fx
    bot = v01 + (v11 - v01) * fx
    return top + (bot - top) * fy


def _bilinear_sample_repeat_rgb(rgb, tx, ty):
    import numpy as np
    th, tw, _ = rgb.shape
    wx = np.mod(tx, float(tw))
    wy = np.mod(ty, float(th))
    x0 = np.floor(wx).astype(np.int32) % tw
    y0 = np.floor(wy).astype(np.int32) % th
    x1 = (x0 + 1) % tw
    y1 = (y0 + 1) % th
    fx = (wx - np.floor(wx)).astype(np.float32)[..., None]
    fy = (wy - np.floor(wy)).astype(np.float32)[..., None]
    v00 = rgb[y0, x0]
    v10 = rgb[y0, x1]
    v01 = rgb[y1, x0]
    v11 = rgb[y1, x1]
    top = v00 + (v10 - v00) * fx
    bot = v01 + (v11 - v01) * fx
    return top + (bot - top) * fy


_CACHED_TERRAIN_TEX_BUDGET: Optional[int] = None


def _get_terrain_node_layer_limit(total_layers: int) -> int:
    global _CACHED_TERRAIN_TEX_BUDGET
    if total_layers <= 0:
        return 0
    if _CACHED_TERRAIN_TEX_BUDGET is None:
        max_units = 0
        if not getattr(bpy.app, "background", False):
            try:
                import gpu
                max_units = int(gpu.capabilities.max_textures_frag_get())
            except Exception:
                max_units = 0
        if max_units <= 0:
            max_units = 16
        reserve = 8 if max_units > 16 else 6
        _CACHED_TERRAIN_TEX_BUDGET = max(4, max_units - reserve)

    budget = _CACHED_TERRAIN_TEX_BUDGET
    if total_layers + ((total_layers + 3) // 4) <= budget:
        return total_layers
    for L in range(total_layers - 1, -1, -1):
        if L + ((L + 3) // 4) + 1 <= budget:
            return L
    return 0


def _bake_overflow_terrain_rgba(wn: int, hn: int, overflow_items: list, max_dim: int = 1024):
    import numpy as np

    if not overflow_items:
        return None
    scale = min(6, max(1, int(max_dim) // max(1, max(wn, hn))))
    ow = max(1, int(hn) * scale)
    oh = max(1, int(wn) * scale)

    us = (np.arange(ow, dtype=np.float32) + 0.5) / float(ow)
    vs = (np.arange(oh, dtype=np.float32) + 0.5) / float(oh)
    gz4_1d = us * float(hn) - 0.5
    gx4_1d = vs * float(wn) - 0.5
    gz4, gx4 = np.meshgrid(gz4_1d, gx4_1d)  # shape (oh, ow)

    u_dx = gx4 * np.float32(0.125)
    v_dx = gz4 * np.float32(0.125)

    rgb_sum = np.zeros((oh, ow, 3), dtype=np.float32)
    w_sum = np.zeros((oh, ow), dtype=np.float32)
    baked_count = 0

    for dds_path, w_grid in overflow_items:
        if not dds_path:
            continue
        w_samp = _bilinear_sample_clamp(w_grid, gz4, gx4)
        nz = w_samp > 1e-5
        if not np.any(nz):
            continue
        try:
            with open(dds_path, "rb") as f:
                dds_bytes = f.read()
            rgba_u8 = decode_dds_rgba_mip0(dds_bytes)
        except Exception:
            rgba_u8 = None
        if rgba_u8 is None:
            continue
        th, tw = int(rgba_u8.shape[0]), int(rgba_u8.shape[1])
        tex_lin = _srgb_to_linear_np(rgba_u8[:, :, :3].astype(np.float32) * np.float32(1.0 / 255.0))
        tx = u_dx[nz] * float(tw) - 0.5
        ty = v_dx[nz] * float(th) - 0.5
        col = _bilinear_sample_repeat_rgb(tex_lin, tx, ty)
        w_nz = w_samp[nz]
        rgb_sum[nz] += col * w_nz[..., None]
        w_sum[nz] += w_nz
        baked_count += 1

    if baked_count == 0 or not np.any(w_sum > 1e-5):
        return None

    out_rgba = np.zeros((oh, ow, 4), dtype=np.float32)
    nz_all = w_sum > 1e-5
    straight_lin = rgb_sum[nz_all] / w_sum[nz_all, None]
    out_rgba[nz_all, :3] = _linear_to_srgb_np(straight_lin)
    out_rgba[:, :, 3] = np.clip(w_sum, 0.0, 1.0)
    return out_rgba, ow, oh


def _make_terrain_paint_material(
    name: str,
    layer_images: list,
    mask_images: list,
    fallback_rgb: Tuple[float, float, float],
    overlay_image: Optional[bpy.types.Image] = None,
) -> bpy.types.Material:
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
        mark_ours(mat)

    mat.diffuse_color = (fallback_rgb[0], fallback_rgb[1], fallback_rgb[2], 1.0)
    mat.roughness = 0.9
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (1150.0, 0.0)

    # u = Y_bl * 0.5, v = 1.0 - X_bl * 0.5  <=>  T(0,1,0) * Rz(-90°) * S(0.5,0.5,0) * (X_bl, Y_bl, Z_bl).
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1100.0, 220.0)
    uv_scale = nt.nodes.new("ShaderNodeMapping")
    uv_scale.vector_type = 'POINT'
    uv_scale.inputs["Location"].default_value = (0.0, 1.0, 0.0)
    uv_scale.inputs["Rotation"].default_value = (0.0, 0.0, -math.pi * 0.5)
    uv_scale.inputs["Scale"].default_value = (TERRAIN_PAINT_UV_SCALE, TERRAIN_PAINT_UV_SCALE, 0.0)
    uv_scale.location = (-900.0, 220.0)
    nt.links.new(tc.outputs["Object"], uv_scale.inputs["Vector"])

    weight_socks = []
    for mi, m_img in enumerate(mask_images):
        my = -220.0 - mi * 260.0
        m_tex = nt.nodes.new("ShaderNodeTexImage")
        m_tex.image = m_img
        m_tex.interpolation = 'Linear'
        m_tex.extension = 'EXTEND'
        m_tex.location = (-900.0, my)

        sep = nt.nodes.new("ShaderNodeSeparateRGB")
        sep.location = (-600.0, my + 40.0)
        nt.links.new(m_tex.outputs["Color"], sep.inputs["Image"])

        weight_socks.extend([
            sep.outputs["R"],
            sep.outputs["G"],
            sep.outputs["B"],
            m_tex.outputs["Alpha"],
        ])

    accum_sock = None
    wsum_sock = None
    for li, img in enumerate(layer_images):
        ly = 320.0 - li * 220.0
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = img
        tex.interpolation = 'Linear'
        tex.extension = 'REPEAT'
        tex.location = (-560.0, ly)
        nt.links.new(uv_scale.outputs["Vector"], tex.inputs["Vector"])

        w_sock = weight_socks[li]
        mul = nt.nodes.new("ShaderNodeVectorMath")
        mul.operation = 'SCALE'
        mul.location = (-260.0, ly)
        nt.links.new(tex.outputs["Color"], mul.inputs[0])
        nt.links.new(w_sock, mul.inputs["Scale"])

        if accum_sock is None:
            accum_sock = mul.outputs["Vector"]
            wsum_sock = w_sock
        else:
            add_c = nt.nodes.new("ShaderNodeVectorMath")
            add_c.operation = 'ADD'
            add_c.location = (-40.0, ly)
            nt.links.new(accum_sock, add_c.inputs[0])
            nt.links.new(mul.outputs["Vector"], add_c.inputs[1])
            accum_sock = add_c.outputs["Vector"]

            add_w = nt.nodes.new("ShaderNodeMath")
            add_w.operation = 'ADD'
            add_w.location = (-40.0, ly - 110.0)
            nt.links.new(wsum_sock, add_w.inputs[0])
            nt.links.new(w_sock, add_w.inputs[1])
            wsum_sock = add_w.outputs["Value"]

    if overlay_image is not None:
        ov_y = 320.0 - len(layer_images) * 220.0
        ov_tex = nt.nodes.new("ShaderNodeTexImage")
        ov_tex.image = overlay_image
        ov_tex.interpolation = 'Linear'
        ov_tex.extension = 'EXTEND'
        ov_tex.location = (-560.0, ov_y)

        ov_mul = nt.nodes.new("ShaderNodeVectorMath")
        ov_mul.operation = 'SCALE'
        ov_mul.location = (-260.0, ov_y)
        nt.links.new(ov_tex.outputs["Color"], ov_mul.inputs[0])
        nt.links.new(ov_tex.outputs["Alpha"], ov_mul.inputs["Scale"])

        if accum_sock is None:
            accum_sock = ov_mul.outputs["Vector"]
            wsum_sock = ov_tex.outputs["Alpha"]
        else:
            add_oc = nt.nodes.new("ShaderNodeVectorMath")
            add_oc.operation = 'ADD'
            add_oc.location = (-40.0, ov_y)
            nt.links.new(accum_sock, add_oc.inputs[0])
            nt.links.new(ov_mul.outputs["Vector"], add_oc.inputs[1])
            accum_sock = add_oc.outputs["Vector"]

            add_ow = nt.nodes.new("ShaderNodeMath")
            add_ow.operation = 'ADD'
            add_ow.location = (-40.0, ov_y - 110.0)
            nt.links.new(wsum_sock, add_ow.inputs[0])
            nt.links.new(ov_tex.outputs["Alpha"], add_ow.inputs[1])
            wsum_sock = add_ow.outputs["Value"]

    rem_w = nt.nodes.new("ShaderNodeMath")
    rem_w.operation = 'SUBTRACT'
    rem_w.use_clamp = True
    rem_w.inputs[0].default_value = 1.0
    rem_w.location = (200.0, -140.0)
    nt.links.new(wsum_sock, rem_w.inputs[1])

    base_mul = nt.nodes.new("ShaderNodeVectorMath")
    base_mul.operation = 'SCALE'
    base_mul.inputs[0].default_value = fallback_rgb
    base_mul.location = (380.0, -140.0)
    nt.links.new(rem_w.outputs["Value"], base_mul.inputs["Scale"])

    final_add = nt.nodes.new("ShaderNodeVectorMath")
    final_add.operation = 'ADD'
    final_add.location = (560.0, 20.0)
    nt.links.new(accum_sock, final_add.inputs[0])
    nt.links.new(base_mul.outputs["Vector"], final_add.inputs[1])

    shaded = _add_sun_shade_nodes(nt, final_add.outputs["Vector"], fallback_rgb, base_x=660.0, base_y=120.0)
    emis = nt.nodes.new("ShaderNodeEmission")
    emis.inputs["Strength"].default_value = 1.0
    emis.location = (960.0, 0.0)
    nt.links.new(shaded, emis.inputs["Color"])
    nt.links.new(emis.outputs["Emission"], out.inputs["Surface"])

    mat.blend_method = 'OPAQUE'
    mat.use_backface_culling = True
    try:
        mat.shadow_method = 'NONE'
    except Exception:
        pass
    return mat


def _make_water_material(
    name: str,
    diff_img: Optional[bpy.types.Image],
    norm_img: Optional[bpy.types.Image],
    over_img: Optional[bpy.types.Image],
    diffuse_rgb: Tuple[float, float, float],
    window_tint_a: float,
    diff_uv: Tuple[float, float],
    norm_uv: Tuple[float, float],
    over_uv: Tuple[float, float],
    normal_scale: float,
    spec_power: float,
    spec_strength: float,
) -> bpy.types.Material:
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
        mark_ours(mat)

    a_base = max(0.0, min(1.0, float(window_tint_a)))
    mat.diffuse_color = (diffuse_rgb[0], diffuse_rgb[1], diffuse_rgb[2], a_base)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (820.0, 0.0)

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (480.0, 0.0)
    sp_norm = max(0.0, min(1.0, float(spec_power) / 1000.0))
    bsdf.inputs["Roughness"].default_value = max(0.05, min(0.65, 1.0 - math.sqrt(sp_norm)))
    if "Specular" in bsdf.inputs:
        bsdf.inputs["Specular"].default_value = max(0.0, min(1.0, float(spec_strength) * 0.5))
    elif "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = max(0.0, min(1.0, float(spec_strength) * 0.5))

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-960.0, 80.0)

    # 1. Base Color = DiffuseMap.rgb * Diffuse.rgb
    color_sock = None
    if diff_img is not None:
        uv_d = nt.nodes.new("ShaderNodeVectorMath")
        uv_d.operation = 'MULTIPLY'
        uv_d.inputs[1].default_value = (float(diff_uv[0]), float(diff_uv[1]), 1.0)
        uv_d.location = (-720.0, 260.0)
        nt.links.new(tc.outputs["UV"], uv_d.inputs[0])

        tex_d = nt.nodes.new("ShaderNodeTexImage")
        tex_d.image = diff_img
        tex_d.interpolation = 'Linear'
        tex_d.extension = 'REPEAT'
        tex_d.location = (-500.0, 260.0)
        nt.links.new(uv_d.outputs["Vector"], tex_d.inputs["Vector"])

        mul_d = nt.nodes.new("ShaderNodeVectorMath")
        mul_d.operation = 'MULTIPLY'
        mul_d.inputs[1].default_value = (float(diffuse_rgb[0]), float(diffuse_rgb[1]), float(diffuse_rgb[2]))
        mul_d.location = (-180.0, 260.0)
        nt.links.new(tex_d.outputs["Color"], mul_d.inputs[0])
        color_sock = mul_d.outputs["Vector"]

    if over_img is not None and color_sock is not None:
        uv_o = nt.nodes.new("ShaderNodeVectorMath")
        uv_o.operation = 'MULTIPLY'
        uv_o.inputs[1].default_value = (float(over_uv[0]), float(over_uv[1]), 1.0)
        uv_o.location = (-720.0, -20.0)
        nt.links.new(tc.outputs["UV"], uv_o.inputs[0])

        tex_o = nt.nodes.new("ShaderNodeTexImage")
        tex_o.image = over_img
        tex_o.interpolation = 'Linear'
        tex_o.extension = 'REPEAT'
        tex_o.location = (-500.0, -20.0)
        nt.links.new(uv_o.outputs["Vector"], tex_o.inputs["Vector"])

        mul_oa = nt.nodes.new("ShaderNodeVectorMath")
        mul_oa.operation = 'SCALE'
        mul_oa.location = (-180.0, -20.0)
        nt.links.new(tex_o.outputs["Color"], mul_oa.inputs[0])
        nt.links.new(tex_o.outputs["Alpha"], mul_oa.inputs["Scale"])

        add_o = nt.nodes.new("ShaderNodeVectorMath")
        add_o.operation = 'ADD'
        add_o.location = (80.0, 180.0)
        nt.links.new(color_sock, add_o.inputs[0])
        nt.links.new(mul_oa.outputs["Vector"], add_o.inputs[1])
        color_sock = add_o.outputs["Vector"]

    if color_sock is not None:
        nt.links.new(color_sock, bsdf.inputs["Base Color"])
    else:
        bsdf.inputs["Base Color"].default_value = (diffuse_rgb[0], diffuse_rgb[1], diffuse_rgb[2], 1.0)

    if norm_img is not None:
        uv_n = nt.nodes.new("ShaderNodeVectorMath")
        uv_n.operation = 'MULTIPLY'
        uv_n.inputs[1].default_value = (float(norm_uv[0]), float(norm_uv[1]), 1.0)
        uv_n.location = (-720.0, -320.0)
        nt.links.new(tc.outputs["UV"], uv_n.inputs[0])

        tex_n = nt.nodes.new("ShaderNodeTexImage")
        tex_n.image = norm_img
        tex_n.interpolation = 'Linear'
        tex_n.extension = 'REPEAT'
        tex_n.location = (-500.0, -320.0)
        nt.links.new(uv_n.outputs["Vector"], tex_n.inputs["Vector"])

        sep = nt.nodes.new("ShaderNodeSeparateRGB")
        sep.location = (-200.0, -320.0)
        nt.links.new(tex_n.outputs["Color"], sep.inputs["Image"])

        comb = nt.nodes.new("ShaderNodeCombineRGB")
        comb.location = (-10.0, -320.0)
        comb.inputs["B"].default_value = 1.0
        nt.links.new(tex_n.outputs["Alpha"], comb.inputs["R"])
        nt.links.new(sep.outputs["B"], comb.inputs["G"])

        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.inputs["Strength"].default_value = max(0.0, float(normal_scale))
        nmap.location = (210.0, -300.0)
        nt.links.new(comb.outputs["Image"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.3
    lw.location = (-10.0, -80.0)

    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.clamp = True
    mr.inputs["From Min"].default_value = 0.0
    mr.inputs["From Max"].default_value = 1.0
    mr.inputs["To Min"].default_value = a_base
    mr.inputs["To Max"].default_value = min(1.0, a_base + 0.45)
    mr.location = (210.0, -80.0)
    nt.links.new(lw.outputs["Facing"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], bsdf.inputs["Alpha"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mat.blend_method = 'BLEND'
    mat.use_backface_culling = False
    try:
        mat.shadow_method = 'NONE'
    except Exception:
        pass
    return mat


class MaterialManager:

    def __init__(
        self,
        base_name: str,
        store=None,
        dds_dir: str = "",
        dds_mods_dir: str = "",
        max_cc_texture_size: int = DEFAULT_MAX_CC_TEXTURE_SIZE,
    ):
        self.base_name = base_name
        self.store = store
        self.dds_dir = dds_dir
        self.dds_mods_dir = dds_mods_dir if dds_mods_dir else default_mods_dds_dir(dds_dir)
        self.max_cc_texture_size = int(max_cc_texture_size)
        self._cache: Dict[tuple, bpy.types.Material] = {}
        self._images: Dict[str, Optional[bpy.types.Image]] = {}
        self._nc_images: Dict[str, Optional[bpy.types.Image]] = {}
        self._cutout_images: Dict[str, Optional[bpy.types.Image]] = {}
        self._alpha_cache: Dict[str, bool] = {}
        self._semi_alpha_cache: Dict[str, bool] = {}
        self._failed_dst: set = set()
        self._alpha_store: Optional[AlphaFlagsCache] = AlphaFlagsCache(dds_dir) if dds_dir else None
        self._alpha_mods_store: Optional[AlphaFlagsCache] = (
            AlphaFlagsCache(self.dds_mods_dir)
            if (self.dds_mods_dir and os.path.normcase(os.path.abspath(self.dds_mods_dir)) != os.path.normcase(os.path.abspath(dds_dir)))
            else self._alpha_store
        )
        self._dds_paths: Dict[int, str] = {}
        self.stats = {
            "tex_requested": 0,
            "tex_loaded": 0,
            "tex_missing": 0,
            "cc_tex_loaded": 0,
            "cc_tex_downscaled": 0,
            "cc_npot_tex": 0,
            "unsupported_dst": 0,
            "cutout_loaded": 0,
            "mats_created": 0,
            "terrain_layers": 0,
            "terrain_layers_baked": 0,
            "terrain_masks": 0,
            "ctpt_missing": 0,
            "water_mats_created": 0,
            "water_overlay_loaded": 0,
        }

    def save_caches(self):
        if self._alpha_store is not None:
            self._alpha_store.save()
        if self._alpha_mods_store is not None and self._alpha_mods_store is not self._alpha_store:
            self._alpha_mods_store.save()

    def clear_mods_cache(self) -> int:
        removed = clear_mods_dds_cache(self.dds_mods_dir) if self.dds_mods_dir else 0
        if self.dds_mods_dir:
            self._alpha_mods_store = AlphaFlagsCache(self.dds_mods_dir)
        self._images.clear()
        self._nc_images.clear()
        self._cutout_images.clear()
        self._alpha_cache.clear()
        self._semi_alpha_cache.clear()
        self._dds_paths.clear()
        self._failed_dst.clear()
        self._cache.clear()
        return removed

    def _is_mod_dds_path(self, dds_path: str) -> bool:
        if not dds_path or not self.dds_mods_dir:
            return False
        try:
            return os.path.normcase(os.path.dirname(os.path.abspath(dds_path))) == os.path.normcase(os.path.abspath(self.dds_mods_dir))
        except Exception:
            return False

    def _alpha_store_for(self, dds_path: str) -> Optional[AlphaFlagsCache]:
        if self._is_mod_dds_path(dds_path) and self._alpha_mods_store is not None:
            return self._alpha_mods_store
        return self._alpha_store

    def _resolve_dds_path(self, inst: int, group_id: int = 0) -> Optional[str]:
        if self.store is None or not self.dds_dir:
            return None
        inst_u64 = int(inst) & 0xFFFFFFFFFFFFFFFF
        g_use = int(group_id) if group_id else None
        if g_use is not None and hasattr(self.store, "resolve_source"):
            if self.store.resolve_source(0x00B2D882, inst_u64, group_id=g_use) is None:
                if hasattr(self.store, "is_deleted_in_overlay") and self.store.is_deleted_in_overlay(0x00B2D882, inst_u64, g_use):
                    return None
                g_use = None
            if (inst_u64, g_use) in self._failed_dst:
                return None
            p = ensure_dds_cached(
                self.store,
                inst_u64,
                self.dds_dir,
                group_id=g_use,
                mods_cache_dir=self.dds_mods_dir,
                max_cc_texture_size=self.max_cc_texture_size,
                stats=self.stats,
            )
            if p is None:
                self._failed_dst.add((inst_u64, g_use))
            return p
        if (inst_u64, g_use) in self._failed_dst:
            return None
        dds_path = None
        if group_id:
            dds_path = ensure_dds_cached(
                self.store,
                inst_u64,
                self.dds_dir,
                group_id=group_id,
                mods_cache_dir=self.dds_mods_dir,
                max_cc_texture_size=self.max_cc_texture_size,
                stats=self.stats,
            )
        if dds_path is None:
            dds_path = ensure_dds_cached(
                self.store,
                inst_u64,
                self.dds_dir,
                group_id=None,
                mods_cache_dir=self.dds_mods_dir,
                max_cc_texture_size=self.max_cc_texture_size,
                stats=self.stats,
            )
        if dds_path is None:
            self._failed_dst.add((inst_u64, g_use))
        return dds_path

    def _img_cache_name(self, prefix: str, inst: int, dds_path: str) -> str:
        if self._is_mod_dds_path(dds_path):
            stem = os.path.splitext(os.path.basename(dds_path))[0]
            return f"{prefix}_m_{stem}"
        return f"{prefix}_{inst:016x}"

    def _existing_image_matches(self, img: Optional[bpy.types.Image], dds_path: str) -> bool:
        if img is None:
            return False
        fp = bpy.path.abspath(img.filepath) if img.filepath else ""
        if not fp or not dds_path:
            return False
        try:
            return os.path.normcase(os.path.abspath(fp)) == os.path.normcase(os.path.abspath(dds_path))
        except Exception:
            return False

    def warm_dds_batch(self, keys) -> int:
        if self.store is None or not self.store.ready or not self.dds_dir:
            return 0
        reqs = []
        seen = set()
        for key in keys:
            if not isinstance(key, tuple) or not key:
                continue
            tag = key[0]
            if tag == "s4_mat" and len(key) >= 8:
                inst = int(key[1]) & 0xFFFFFFFFFFFFFFFF
                sh = int(key[2])
                grp = int(key[7]) or None
                if inst and sh != FNV_FLAT_MIRROR and (inst, grp) not in seen:
                    seen.add((inst, grp))
                    reqs.append((inst, grp))
            elif tag == "s4_mat_cut" and len(key) >= 9:
                inst = int(key[1]) & 0xFFFFFFFFFFFFFFFF
                sh = int(key[2])
                grp = int(key[7]) or None
                c_inst = int(key[8]) & 0xFFFFFFFFFFFFFFFF
                if inst and sh != FNV_FLAT_MIRROR and (inst, grp) not in seen:
                    seen.add((inst, grp))
                    reqs.append((inst, grp))
                if c_inst and (c_inst, None) not in seen:
                    seen.add((c_inst, None))
                    reqs.append((c_inst, None))
            elif tag == "s4_roof_mat" and len(key) >= 11:
                inst = int(key[1]) & 0xFFFFFFFFFFFFFFFF
                grp = int(key[7]) or None
                r_inst = int(key[8]) & 0xFFFFFFFFFFFFFFFF
                r_grp = int(key[9]) or None
                if inst and (inst, grp) not in seen:
                    seen.add((inst, grp))
                    reqs.append((inst, grp))
                if r_inst and (r_inst, r_grp) not in seen:
                    seen.add((r_inst, r_grp))
                    reqs.append((r_inst, r_grp))
            elif tag == "s4_water" and len(key) >= 16:
                for ti, tg in ((key[2], key[3]), (key[4], key[5]), (key[6], key[7])):
                    inst = int(ti) & 0xFFFFFFFFFFFFFFFF
                    grp = int(tg) or None
                    if inst and (inst, grp) not in seen:
                        seen.add((inst, grp))
                        reqs.append((inst, grp))
        if not reqs:
            return 0
        return prefetch_dds_cache(
            self.store,
            reqs,
            self.dds_dir,
            mods_cache_dir=self.dds_mods_dir,
            max_cc_texture_size=self.max_cc_texture_size,
            stats=self.stats,
            failed_out=self._failed_dst,
        )

    def _has_translucent_alpha(self, dds_path: str) -> bool:
        if not dds_path:
            return False
        a_store = self._alpha_store_for(dds_path)
        if a_store is not None:
            return a_store.get_translucent(dds_path)
        return dds_has_translucent_alpha(dds_path)

    def _has_semi_glass_alpha(self, dds_path: str) -> bool:
        if not dds_path:
            return False
        a_store = self._alpha_store_for(dds_path)
        if a_store is not None:
            return a_store.get_semitransparent_glass(dds_path)
        return dds_has_semitransparent_glass_alpha(dds_path)

    def _get_image(self, diffuse_inst: int, diffuse_grp: int = 0) -> Optional[bpy.types.Image]:
        if not diffuse_inst:
            return None
        inst = int(diffuse_inst) & 0xFFFFFFFFFFFFFFFF
        self.stats["tex_requested"] += 1
        dds_path = self._resolve_dds_path(inst, diffuse_grp)
        if not dds_path:
            self._alpha_cache[f"missing:{inst:016x}"] = False
            self.stats["tex_missing"] += 1
            return None

        self._dds_paths[inst] = dds_path
        norm_key = os.path.normcase(os.path.abspath(dds_path))
        if norm_key in self._images:
            return self._images[norm_key]

        img_name = self._img_cache_name("s4_tex", inst, dds_path)
        existing = bpy.data.images.get(img_name)
        if existing is not None and self._existing_image_matches(existing, dds_path):
            self._images[norm_key] = existing
            if norm_key not in self._alpha_cache:
                self._alpha_cache[norm_key] = self._has_translucent_alpha(dds_path)
            return existing

        if norm_key not in self._alpha_cache:
            self._alpha_cache[norm_key] = self._has_translucent_alpha(dds_path)

        try:
            img = bpy.data.images.load(dds_path, check_existing=False)
            img.name = img_name
            try:
                img.colorspace_settings.name = "sRGB"
                img.alpha_mode = 'CHANNEL_PACKED'
            except Exception:
                pass
            mark_ours(img)
            self._images[norm_key] = img
            self.stats["tex_loaded"] += 1
            if self._is_mod_dds_path(dds_path):
                self.stats["cc_tex_loaded"] += 1
            return img
        except Exception as e:
            print(f"[sims4] failed to load DDS {dds_path}: {e}")
            self._images[norm_key] = None
            self.stats["tex_missing"] += 1
            return None

    def _get_cutout_image(self, cutout_inst: int) -> Optional[bpy.types.Image]:
        if not cutout_inst:
            return None
        inst = int(cutout_inst) & 0xFFFFFFFFFFFFFFFF
        dds_path = self._resolve_dds_path(inst, 0)
        if not dds_path:
            return None

        norm_key = os.path.normcase(os.path.abspath(dds_path))
        if norm_key in self._cutout_images:
            return self._cutout_images[norm_key]

        img_name = self._img_cache_name("s4_cut", inst, dds_path)
        existing = bpy.data.images.get(img_name)
        if existing is not None and self._existing_image_matches(existing, dds_path):
            self._cutout_images[norm_key] = existing
            return existing
        try:
            img = bpy.data.images.load(dds_path, check_existing=False)
            img.name = img_name
            try:
                img.colorspace_settings.name = 'Non-Color'
                img.alpha_mode = 'CHANNEL_PACKED'
            except Exception:
                pass
            mark_ours(img)
            self._cutout_images[norm_key] = img
            self.stats["cutout_loaded"] += 1
            return img
        except Exception:
            self._cutout_images[norm_key] = None
            return None

    def _get_noncolor_image(self, tex_inst: int, tex_grp: int = 0) -> Optional[bpy.types.Image]:
        if not tex_inst:
            return None
        inst = int(tex_inst) & 0xFFFFFFFFFFFFFFFF
        self.stats["tex_requested"] += 1
        dds_path = self._resolve_dds_path(inst, tex_grp)
        if not dds_path:
            self.stats["tex_missing"] += 1
            return None

        norm_key = os.path.normcase(os.path.abspath(dds_path))
        if norm_key in self._nc_images:
            return self._nc_images[norm_key]

        img_name = self._img_cache_name("s4_nrm", inst, dds_path)
        existing = bpy.data.images.get(img_name)
        if existing is not None and self._existing_image_matches(existing, dds_path):
            self._nc_images[norm_key] = existing
            return existing

        try:
            img = bpy.data.images.load(dds_path, check_existing=False)
            img.name = img_name
            try:
                img.colorspace_settings.name = 'Non-Color'
                img.alpha_mode = 'CHANNEL_PACKED'
            except Exception:
                pass
            mark_ours(img)
            self._nc_images[norm_key] = img
            self.stats["tex_loaded"] += 1
            if self._is_mod_dds_path(dds_path):
                self.stats["cc_tex_loaded"] += 1
            return img
        except Exception:
            self._nc_images[norm_key] = None
            self.stats["tex_missing"] += 1
            return None

    def get_material(self, key, has_vcol: bool = False) -> bpy.types.Material:
        if isinstance(key, tuple) and key and key[0] == "s4_water" and len(key) >= 16:
            (
                style_inst,
                diff_inst, diff_grp,
                norm_inst, norm_grp,
                over_inst, over_grp,
                diff_rgb, win_a,
                diff_uv, norm_uv, over_uv,
                norm_scale, spec_pow, spec_str,
            ) = key[1:16]
            cache_k = ("s4_water", int(style_inst))
            mat = self._cache.get(cache_k)
            if mat is not None:
                return mat
            diff_img = self._get_image(int(diff_inst), int(diff_grp)) if diff_inst else None
            norm_img = self._get_noncolor_image(int(norm_inst), int(norm_grp)) if norm_inst else None
            over_img = self._get_image(int(over_inst), int(over_grp)) if over_inst else None
            if over_img is not None:
                self.stats["water_overlay_loaded"] += 1
            mat_name = f"S4_water_{int(style_inst):08x}"
            mat = _make_water_material(
                mat_name,
                diff_img,
                norm_img,
                over_img,
                tuple(diff_rgb),
                float(win_a),
                tuple(diff_uv),
                tuple(norm_uv),
                tuple(over_uv),
                float(norm_scale),
                float(spec_pow),
                float(spec_str),
            )
            self._cache[cache_k] = mat
            self.stats["mats_created"] += 1
            self.stats["water_mats_created"] += 1
            return mat

        if isinstance(key, tuple) and key and key[0] == "s4_roof_mat" and len(key) >= 11:
            (
                diffuse_inst, shader_hash, alpha_threshold, tint, double_sided,
                transparency, diffuse_grp, ridge_inst, ridge_grp, diff_uv_scale,
            ) = key[1:11]
            du, dv = float(diff_uv_scale[0]), float(diff_uv_scale[1])
            cache_k = (
                "s4_roof_mat",
                int(diffuse_inst),
                int(shader_hash),
                round(float(alpha_threshold), 3),
                tuple(tint),
                int(double_sided),
                round(float(transparency), 3),
                int(diffuse_grp),
                int(ridge_inst),
                int(ridge_grp),
                (round(du, 4), round(dv, 4)),
            )
            mat = self._cache.get(cache_k)
            if mat is not None:
                return mat
            diff_img = self._get_image(int(diffuse_inst), int(diffuse_grp)) if diffuse_inst else None
            ridge_img = self._get_image(int(ridge_inst), int(ridge_grp)) if ridge_inst else None
            has_blend = False
            if diff_img is not None and alpha_threshold <= 0.0:
                if transparency < 0.99:
                    has_blend = True
                else:
                    fp = self._dds_paths.get(int(diffuse_inst) & 0xFFFFFFFFFFFFFFFF, "")
                    alpha_key = os.path.normcase(os.path.abspath(fp)) if fp else ""
                    has_blend = bool(self._alpha_cache.get(alpha_key, False))
            t_tag = f"{int(round(tint[0]*100)):03d}{int(round(tint[1]*100)):03d}{int(round(tint[2]*100)):03d}"
            mat_name = f"S4_roof_{int(diffuse_inst):016x}_{int(ridge_inst):016x}_{t_tag}"
            mat = _make_roof_material(
                mat_name,
                diff_img,
                ridge_img,
                (du, dv),
                float(alpha_threshold),
                tuple(tint),
                bool(double_sided),
                float(transparency),
                has_blend_alpha=has_blend,
            )
            self._cache[cache_k] = mat
            self.stats["mats_created"] += 1
            return mat

        if isinstance(key, tuple) and key and key[0] == "s4_mat_cut" and len(key) >= 9:
            diffuse_inst, shader_hash, alpha_threshold, tint, double_sided, transparency, diffuse_grp, cutout_inst = key[1:9]
            use_vcol = bool(has_vcol) and (int(shader_hash) in FOLIAGE_VCOL_SHADERS)
            cache_k = (
                "s4_mat_cut",
                int(diffuse_inst),
                int(shader_hash),
                round(float(alpha_threshold), 3),
                tuple(tint),
                1 if double_sided else 0,
                round(float(transparency), 3),
                1 if use_vcol else 0,
                int(cutout_inst),
            )
            mat = self._cache.get(cache_k)
            if mat is not None:
                return mat
            img = self._get_image(diffuse_inst, diffuse_grp) if shader_hash != FNV_FLAT_MIRROR else None
            cut_img = self._get_cutout_image(cutout_inst)
            t_tag = f"{int(round(tint[0]*100)):03d}{int(round(tint[1]*100)):03d}{int(round(tint[2]*100)):03d}"
            mat_name = f"S4cut_{int(diffuse_inst):016x}_{int(cutout_inst):016x}_{t_tag}"
            mat = _make_s4_material(
                mat_name,
                img,
                int(shader_hash),
                float(alpha_threshold),
                tuple(tint),
                bool(double_sided),
                float(transparency),
                use_vcol=use_vcol,
                has_blend_alpha=False,
                cutout_image=cut_img,
            )
            self._cache[cache_k] = mat
            self.stats["mats_created"] += 1
            return mat

        if isinstance(key, tuple) and key and key[0] == "s4_mat" and len(key) >= 8:
            diffuse_inst, shader_hash, alpha_threshold, tint, double_sided, transparency, diffuse_grp = key[1:8]
            use_vcol = bool(has_vcol) and (int(shader_hash) in FOLIAGE_VCOL_SHADERS)
            cache_k = (
                int(diffuse_inst),
                int(shader_hash),
                round(float(alpha_threshold), 3),
                tuple(tint),
                1 if double_sided else 0,
                round(float(transparency), 3),
                1 if use_vcol else 0,
            )
            mat = self._cache.get(cache_k)
            if mat is not None:
                return mat
            img = self._get_image(diffuse_inst, diffuse_grp) if shader_hash != FNV_FLAT_MIRROR else None
            has_blend_alpha = False
            if img is not None:
                inst_u64 = int(diffuse_inst) & 0xFFFFFFFFFFFFFFFF
                sh_i = int(shader_hash)
                fp = self._dds_paths.get(inst_u64, "")
                alpha_key = os.path.normcase(os.path.abspath(fp)) if fp else ""
                if sh_i in (FNV_WALL, FNV_ROOF):
                    has_blend_alpha = (float(alpha_threshold) <= 0.0) and bool(self._alpha_cache.get(alpha_key, False))
                elif (
                    (
                        (sh_i == FNV_PHONG and float(alpha_threshold) > 0.0)
                        or (sh_i == FNV_STAIR_RAILINGS and float(alpha_threshold) <= 0.0)
                    )
                    and self._alpha_cache.get(alpha_key, False)
                ):
                    if alpha_key not in self._semi_alpha_cache:
                        self._semi_alpha_cache[alpha_key] = self._has_semi_glass_alpha(fp) if fp else False
                    has_blend_alpha = bool(self._semi_alpha_cache[alpha_key])
            t_tag = f"{int(round(tint[0]*100)):03d}{int(round(tint[1]*100)):03d}{int(round(tint[2]*100)):03d}"
            vc_tag = "_vc" if use_vcol else ""
            mat_name = f"S4_{int(diffuse_inst):016x}_{int(shader_hash):08x}_{int(round(alpha_threshold*255)):03d}_{t_tag}{vc_tag}"
            mat = _make_s4_material(
                mat_name,
                img,
                int(shader_hash),
                float(alpha_threshold),
                tuple(tint),
                bool(double_sided),
                float(transparency),
                use_vcol=use_vcol,
                has_blend_alpha=has_blend_alpha,
            )
            self._cache[cache_k] = mat
            self.stats["mats_created"] += 1
            return mat

        if key in self._cache:
            return self._cache[key]
        kind = key[0] if isinstance(key, tuple) and key else str(key)
        if kind == "terrain":
            mat = _make_flat_material("S4mat_Geom_Terrain", BASE_GRASS_COLOR, roughness=0.9)
        elif kind == "water":
            mat = _make_flat_material("S4mat_Geom_Water", WATER_COLOR, roughness=0.15, alpha_blend=True)
        else:
            rgba = CATEGORY_COLORS.get(kind, (0.78, 0.78, 0.78, 1.0))
            is_alpha = (len(rgba) >= 4 and rgba[3] < 0.99)
            mat = _make_flat_material(f"S4mat_Geom_{kind}", rgba, roughness=0.7, alpha_blend=is_alpha)
            if kind == "ceilings":
                mat["sims4_ceiling"] = 1
                mat.use_backface_culling = bool(getattr(bpy.context.scene, "sims4_ceiling_backface", True))
            elif kind in ("roofs", "roof_underside"):
                mat.use_backface_culling = True
        self._cache[key] = mat
        return mat

    def get_terrain_material(self, lot) -> bpy.types.Material:
        cache_k = ("s4_terrain_paint", self.base_name)
        cached = self._cache.get(cache_k)
        if cached is not None:
            return cached

        catalogs = getattr(lot, "catalogs", None)
        paint = compute_terrain_paint_weights(lot)
        if paint is None or catalogs is None:
            return self.get_material(("terrain",))

        wn, hn, resolved, _base_rem = paint
        valid = []
        for ctpt_grp, ctpt_inst, w_grid in resolved:
            info = catalogs.get_ctpt_material(ctpt_inst, group_id=ctpt_grp)
            if info is None or not info.diffuse_inst:
                self.stats["ctpt_missing"] += 1
                continue
            img = self._get_image(info.diffuse_inst, info.diffuse_grp)
            if img is None:
                self.stats["ctpt_missing"] += 1
                continue
            dds_path = self._dds_paths.get(int(info.diffuse_inst) & 0xFFFFFFFFFFFFFFFF, "")
            valid.append((ctpt_inst, img, w_grid, dds_path))

        if not valid:
            return self.get_material(("terrain",))

        valid.sort(key=lambda item: float(item[2].sum()), reverse=True)
        node_limit = _get_terrain_node_layer_limit(len(valid))
        overflow = []
        if len(valid) > node_limit:
            overflow = [(item[3], item[2]) for item in valid[node_limit:]]
            print(
                f"[sims4] terrain: {len(valid)} CTPT layers — top {node_limit} tiled 512x512 "
                f"(GPU budget={_CACHED_TERRAIN_TEX_BUDGET}), remaining {len(overflow)} smallest-area "
                f"layers baked into 1 RGBA overlay (no loss)."
            )
            valid = valid[:node_limit]

        import numpy as np

        layer_images = [item[1] for item in valid]
        mask_images = []
        n_masks = (len(valid) + 3) // 4
        for mi in range(n_masks):
            rgba = np.zeros((wn, hn, 4), dtype=np.float32)
            chunk = valid[mi * 4:(mi + 1) * 4]
            for ch, (_inst, _img, w_grid, _dds_path) in enumerate(chunk):
                rgba[:, :, ch] = w_grid
            m_name = f"s4_tmask_{self.base_name}_{mi}"
            old_img = bpy.data.images.get(m_name)
            if old_img is not None:
                try:
                    bpy.data.images.remove(old_img)
                except Exception:
                    pass
            m_img = bpy.data.images.new(m_name, width=hn, height=wn, alpha=True)
            try:
                m_img.colorspace_settings.name = 'Non-Color'
                m_img.alpha_mode = 'CHANNEL_PACKED'
            except Exception:
                pass
            m_img.pixels.foreach_set(rgba.ravel())
            try:
                m_img.pack()
            except Exception:
                pass
            mark_ours(m_img)
            mask_images.append(m_img)

        overlay_image = None
        if overflow:
            baked = _bake_overflow_terrain_rgba(wn, hn, overflow)
            if baked is not None:
                ov_rgba, ow, oh = baked
                ov_name = f"s4_toverlay_{self.base_name}"
                old_ov = bpy.data.images.get(ov_name)
                if old_ov is not None:
                    try:
                        bpy.data.images.remove(old_ov)
                    except Exception:
                        pass
                overlay_image = bpy.data.images.new(ov_name, width=ow, height=oh, alpha=True)
                try:
                    overlay_image.colorspace_settings.name = 'sRGB'
                    overlay_image.alpha_mode = 'CHANNEL_PACKED'
                except Exception:
                    pass
                overlay_image.pixels.foreach_set(ov_rgba.ravel())
                try:
                    overlay_image.pack()
                except Exception:
                    pass
                mark_ours(overlay_image)
                self.stats["terrain_layers_baked"] = len(overflow)

        fallback_rgb = (float(BASE_GRASS_COLOR[0]), float(BASE_GRASS_COLOR[1]), float(BASE_GRASS_COLOR[2]))
        mat_name = f"S4mat_TerrainPaint_{self.base_name}"
        mat = _make_terrain_paint_material(mat_name, layer_images, mask_images, fallback_rgb, overlay_image=overlay_image)
        self._cache[cache_k] = mat
        self.stats["mats_created"] += 1
        self.stats["terrain_layers"] = len(layer_images)
        self.stats["terrain_masks"] = len(mask_images)
        return mat
