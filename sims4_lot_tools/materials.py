# -*- coding: utf-8 -*-

from typing import Dict, Optional, Tuple

import bpy

from .config import BASE_GRASS_COLOR, CATEGORY_COLORS, WATER_COLOR
from .core.dst import (
    dds_has_semitransparent_glass_alpha,
    dds_has_translucent_alpha,
    decode_dds_rgba_mip0,
    ensure_dds_cached,
    extract_ridge_strip_rgba,
)
from .geom.terrain import TERRAIN_PAINT_MAX_LAYERS, TERRAIN_PAINT_UV_SCALE, compute_terrain_paint_weights
from .core.rcol_mesh import (
    ALPHA_CLIP_SHADERS,
    FNV_FLAT_MIRROR,
    FNV_FULL_BRIGHT,
    FNV_PHONG,
    FNV_ROOF,
    FNV_WALL,
    FOLIAGE_VCOL_SHADERS,
    GLASS_SHADERS,
)
from .scene import mark_ours


def _add_sun_shade_nodes(nt, color_socket, fallback_rgb=(0.8, 0.8, 0.8), base_x: float = -300.0, base_y: float = 0.0):
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    geom.location = (base_x - 360.0, base_y + 240.0)

    dot = nt.nodes.new("ShaderNodeVectorMath")
    dot.operation = 'DOT_PRODUCT'
    dot.inputs[1].default_value = (0.45, 0.35, 0.82)
    dot.location = (base_x - 180.0, base_y + 240.0)

    mrange = nt.nodes.new("ShaderNodeMapRange")
    mrange.clamp = True
    mrange.inputs["From Min"].default_value = -1.0
    mrange.inputs["From Max"].default_value = 1.0
    mrange.inputs["To Min"].default_value = 0.45
    mrange.inputs["To Max"].default_value = 1.05
    mrange.location = (base_x, base_y + 240.0)

    scale = nt.nodes.new("ShaderNodeVectorMath")
    scale.operation = 'SCALE'
    scale.location = (base_x + 200.0, base_y + 100.0)
    if color_socket is not None:
        nt.links.new(color_socket, scale.inputs[0])
    else:
        scale.inputs[0].default_value = fallback_rgb

    nt.links.new(geom.outputs["Normal"], dot.inputs[0])
    nt.links.new(dot.outputs["Value"], mrange.inputs["Value"])
    nt.links.new(mrange.outputs["Result"], scale.inputs["Scale"])
    return scale.outputs["Vector"]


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
    is_blend_alpha = bool(has_blend_alpha) and (image is not None) and (not is_mirror)
    is_fullbright = (shader_hash == FNV_FULL_BRIGHT)
    is_clip = (not is_glass) and (not is_blend_alpha) and ((alpha_threshold > 0.0) or (shader_hash in ALPHA_CLIP_SHADERS))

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


def _make_terrain_paint_material(
    name: str,
    layer_images: list,
    mask_images: list,
    fallback_rgb: Tuple[float, float, float],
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

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1100.0, 220.0)
    uv_scale = nt.nodes.new("ShaderNodeVectorMath")
    uv_scale.operation = 'SCALE'
    uv_scale.inputs["Scale"].default_value = TERRAIN_PAINT_UV_SCALE
    uv_scale.location = (-900.0, 220.0)
    nt.links.new(tc.outputs["Object"], uv_scale.inputs[0])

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


class MaterialManager:

    def __init__(self, base_name: str, store=None, dds_dir: str = ""):
        self.base_name = base_name
        self.store = store
        self.dds_dir = dds_dir
        self._cache: Dict[tuple, bpy.types.Material] = {}
        self._images: Dict[int, Optional[bpy.types.Image]] = {}
        self._cutout_images: Dict[int, Optional[bpy.types.Image]] = {}
        self._ridge_images: Dict[int, Optional[bpy.types.Image]] = {}
        self._alpha_cache: Dict[int, bool] = {}
        self._semi_alpha_cache: Dict[int, bool] = {}
        self._dds_paths: Dict[int, str] = {}
        self.stats = {
            "tex_requested": 0,
            "tex_loaded": 0,
            "tex_missing": 0,
            "cutout_loaded": 0,
            "mats_created": 0,
            "terrain_layers": 0,
            "terrain_masks": 0,
            "ctpt_missing": 0,
        }

    def _get_image(self, diffuse_inst: int, diffuse_grp: int = 0) -> Optional[bpy.types.Image]:
        if not diffuse_inst:
            return None
        inst = int(diffuse_inst) & 0xFFFFFFFFFFFFFFFF
        if inst in self._images:
            return self._images[inst]

        img_name = f"s4_tex_{inst:016x}"
        existing = bpy.data.images.get(img_name)
        if existing is not None:
            self._images[inst] = existing
            if inst not in self._alpha_cache:
                fp = bpy.path.abspath(existing.filepath) if existing.filepath else ""
                if fp:
                    self._dds_paths[inst] = fp
                self._alpha_cache[inst] = dds_has_translucent_alpha(fp) if fp else False
            return existing

        self.stats["tex_requested"] += 1
        dds_path = None
        if self.store is not None and self.dds_dir:
            if diffuse_grp:
                dds_path = ensure_dds_cached(self.store, inst, self.dds_dir, group_id=diffuse_grp)
            if dds_path is None:
                dds_path = ensure_dds_cached(self.store, inst, self.dds_dir, group_id=None)

        if not dds_path:
            self._images[inst] = None
            self._alpha_cache[inst] = False
            self.stats["tex_missing"] += 1
            return None

        self._dds_paths[inst] = dds_path
        if inst not in self._alpha_cache:
            self._alpha_cache[inst] = dds_has_translucent_alpha(dds_path)

        try:
            img = bpy.data.images.load(dds_path, check_existing=True)
            img.name = img_name
            try:
                img.colorspace_settings.name = "sRGB"
                img.alpha_mode = 'CHANNEL_PACKED'
            except Exception:
                pass
            mark_ours(img)
            self._images[inst] = img
            self.stats["tex_loaded"] += 1
            return img
        except Exception:
            self._images[inst] = None
            self.stats["tex_missing"] += 1
            return None

    def _get_ridge_strip_image(self, ridge_inst: int, ridge_grp: int = 0) -> Optional[bpy.types.Image]:
        if not ridge_inst:
            return None
        inst = int(ridge_inst) & 0xFFFFFFFFFFFFFFFF
        if inst in self._ridge_images:
            return self._ridge_images[inst]

        img_name = f"s4_ridge_{inst:016x}"
        existing = bpy.data.images.get(img_name)
        if existing is not None:
            self._ridge_images[inst] = existing
            return existing

        self.stats["tex_requested"] += 1
        dds_path = None
        if self.store is not None and self.dds_dir:
            if ridge_grp:
                dds_path = ensure_dds_cached(self.store, inst, self.dds_dir, group_id=ridge_grp)
            if dds_path is None:
                dds_path = ensure_dds_cached(self.store, inst, self.dds_dir, group_id=None)

        if not dds_path:
            self._ridge_images[inst] = None
            self.stats["tex_missing"] += 1
            return None

        img = None
        try:
            with open(dds_path, "rb") as f:
                dds_bytes = f.read()
            rgba = decode_dds_rgba_mip0(dds_bytes)
            if rgba is None:
                self._ridge_images[inst] = None
                self.stats["tex_missing"] += 1
                return None
            strip, _x0, _x1 = extract_ridge_strip_rgba(rgba)
            sh, sw = int(strip.shape[0]), int(strip.shape[1])
            img = bpy.data.images.new(img_name, sw, sh, alpha=False)
            try:
                img.colorspace_settings.name = "sRGB"
            except Exception:
                pass
            flat = (strip[::-1].astype("float32") / 255.0).ravel()
            img.pixels.foreach_set(flat)
            try:
                img.pack()
            except Exception:
                pass
            mark_ours(img)
            self._ridge_images[inst] = img
            self.stats["tex_loaded"] += 1
            return img
        except Exception:
            if img is not None:
                try:
                    bpy.data.images.remove(img)
                except Exception:
                    pass
            self._ridge_images[inst] = None
            self.stats["tex_missing"] += 1
            return None

    def _get_cutout_image(self, cutout_inst: int) -> Optional[bpy.types.Image]:
        if not cutout_inst:
            return None
        inst = int(cutout_inst) & 0xFFFFFFFFFFFFFFFF
        if inst in self._cutout_images:
            return self._cutout_images[inst]

        img_name = f"s4_cut_{inst:016x}"
        existing = bpy.data.images.get(img_name)
        if existing is not None:
            self._cutout_images[inst] = existing
            return existing

        dds_path = ensure_dds_cached(self.store, inst, self.dds_dir) if (self.store is not None and self.dds_dir) else None
        if not dds_path:
            self._cutout_images[inst] = None
            return None
        try:
            img = bpy.data.images.load(dds_path, check_existing=False)
            img.name = img_name
            try:
                img.colorspace_settings.name = 'Non-Color'
                img.alpha_mode = 'CHANNEL_PACKED'
            except Exception:
                pass
            mark_ours(img)
            self._cutout_images[inst] = img
            self.stats["cutout_loaded"] += 1
            return img
        except Exception:
            self._cutout_images[inst] = None
            return None

    def get_material(self, key, has_vcol: bool = False) -> bpy.types.Material:
        if isinstance(key, tuple) and key and key[0] == "s4_ridge" and len(key) >= 4:
            ridge_inst, ridge_grp, tint = key[1:4]
            cache_k = ("s4_ridge", int(ridge_inst), tuple(tint))
            mat = self._cache.get(cache_k)
            if mat is not None:
                return mat
            img = self._get_ridge_strip_image(int(ridge_inst), int(ridge_grp))
            t_tag = f"{int(round(tint[0]*100)):03d}{int(round(tint[1]*100)):03d}{int(round(tint[2]*100)):03d}"
            mat_name = f"S4_ridge_{int(ridge_inst):016x}_{t_tag}"
            mat = _make_s4_material(
                mat_name,
                img,
                FNV_ROOF,
                0.0,
                tuple(tint),
                True,
                1.0,
                use_vcol=False,
                has_blend_alpha=False,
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
                if sh_i in (FNV_WALL, FNV_ROOF):
                    has_blend_alpha = bool(self._alpha_cache.get(inst_u64, False))
                elif sh_i == FNV_PHONG and float(alpha_threshold) > 0.0 and self._alpha_cache.get(inst_u64, False):
                    if inst_u64 not in self._semi_alpha_cache:
                        fp = self._dds_paths.get(inst_u64, "")
                        self._semi_alpha_cache[inst_u64] = dds_has_semitransparent_glass_alpha(fp) if fp else False
                    has_blend_alpha = bool(self._semi_alpha_cache[inst_u64])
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
                mat.use_backface_culling = bool(getattr(bpy.context.scene, "sims4_ceiling_backface", True))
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
            valid.append((ctpt_inst, img, w_grid))

        if not valid:
            return self.get_material(("terrain",))

        if len(valid) > TERRAIN_PAINT_MAX_LAYERS:
            valid.sort(key=lambda item: float(item[2].sum()), reverse=True)
            print(
                f"[sims4] terrain: {len(valid)} CTPT layers, limited to {TERRAIN_PAINT_MAX_LAYERS} "
                f"to save EEVEE texture slots (GT 610M); remainder falls back to base grass."
            )
            valid = valid[:TERRAIN_PAINT_MAX_LAYERS]

        import numpy as np

        layer_images = [item[1] for item in valid]
        mask_images = []
        n_masks = (len(valid) + 3) // 4
        for mi in range(n_masks):
            rgba = np.zeros((wn, hn, 4), dtype=np.float32)
            chunk = valid[mi * 4:(mi + 1) * 4]
            for ch, (_inst, _img, w_grid) in enumerate(chunk):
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
            except Exception:
                pass
            m_img.pixels.foreach_set(rgba.ravel())
            try:
                m_img.pack()
            except Exception:
                pass
            mark_ours(m_img)
            mask_images.append(m_img)

        fallback_rgb = (float(BASE_GRASS_COLOR[0]), float(BASE_GRASS_COLOR[1]), float(BASE_GRASS_COLOR[2]))
        mat_name = f"S4mat_TerrainPaint_{self.base_name}"
        mat = _make_terrain_paint_material(mat_name, layer_images, mask_images, fallback_rgb)
        self._cache[cache_k] = mat
        self.stats["mats_created"] += 1
        self.stats["terrain_layers"] = len(layer_images)
        self.stats["terrain_masks"] = len(mask_images)
        return mat
