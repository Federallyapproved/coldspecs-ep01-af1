#!/usr/bin/env python3
"""
High-Contrast Multi-Scene 3D Engineering Cutaway Video in Headless Blender (scene_af1.py v2)
Compatible with BLENDER_EEVEE (4.0/4.1) and BLENDER_EEVEE_NEXT (4.2+/5.x).

Upgrades in v2:
  1. True-scale GPL-2.0 Boeing 747-8 Intercontinental (76.5m x 68.4m) + 16-wheel landing gear +
     spinning GEnx-2B67 composite fan blades + exact 6-pane cockpit windshield glass + 2048x1024 UV liveries.
  2. 8 distinct, purpose-built 3D environments/places (Briefing Stage -> Boeing Everett Factory Line ->
     Sun-Baked Mojave Desert Boneyard -> USAF Jacked Modification Hangar with Belly Pit ->
     Qatar VVIP Diplomatic Ramp -> 35,000 ft Cloud-Deck Night Flight -> San Antonio TEXAS HANGAR ->
     Heavy Lufthansa Teardown & Parts Reclamation Bay).
  3. 24 word-locked mechanical & camera actions synced frame-accurately to timing.json.
  4. Pixel-exact seamless loop (Frame end_frame == Frame 1, max pixel diff = 0).
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import bpy
import bmesh
from mathutils import Euler, Matrix, Vector
from bpy_extras.object_utils import world_to_camera_view


ASSET_DIR = Path("/home/antigravity/assets_747_8i")
LIV_DIR = ASSET_DIR / "liveries"
OBJ_PATH = Path("/home/antigravity/747.obj")
FONT_PATH = "/usr/share/fonts/opentype/montserrat/Montserrat-ExtraBold.otf"


# ---------------------------------------------------------------------------
# Color, Math & Shader Helpers
# ---------------------------------------------------------------------------

def srgb_to_lin(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def hex_rgba(hex_str: str, alpha: float = 1.0):
    h = hex_str.lstrip("#")
    return (
        srgb_to_lin(int(h[0:2], 16) / 255.0),
        srgb_to_lin(int(h[2:4], 16) / 255.0),
        srgb_to_lin(int(h[4:6], 16) / 255.0),
        alpha,
    )


def clamp01(x: float) -> float:
    return 0.0 if x <= 0.0 else (1.0 if x >= 1.0 else x)


def smootherstep(e0: float, e1: float, x: float) -> float:
    if abs(e1 - e0) < 1e-6:
        return 1.0 if x >= e1 else 0.0
    t = clamp01((x - e0) / (e1 - e0))
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def lerp_vec(a: Vector, b: Vector, t: float) -> Vector:
    return a + (b - a) * t


def lerp_col(c0, c1, t: float):
    return tuple(lerp(c0[i], c1[i], t) for i in range(len(c0)))


def set_principled(bsdf, base_color=None, metallic=None, roughness=None,
                   emission_color=None, emission_strength=None, alpha=None):
    inp = bsdf.inputs
    if base_color is not None and "Base Color" in inp:
        inp["Base Color"].default_value = base_color
    if metallic is not None and "Metallic" in inp:
        inp["Metallic"].default_value = metallic
    if roughness is not None and "Roughness" in inp:
        inp["Roughness"].default_value = roughness
    if emission_color is not None:
        for nm in ("Emission Color", "Emission"):
            if nm in inp:
                inp[nm].default_value = emission_color
                break
    if emission_strength is not None and "Emission Strength" in inp:
        inp["Emission Strength"].default_value = emission_strength
    if alpha is not None and "Alpha" in inp:
        inp["Alpha"].default_value = alpha


def make_solid_mat(name: str, hex_col: str, metallic: float = 0.35, roughness: float = 0.32,
                   emit_hex: str = None, emit_strength: float = 0.0):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    set_principled(
        bsdf,
        base_color=hex_rgba(hex_col),
        metallic=metallic,
        roughness=roughness,
        emission_color=hex_rgba(emit_hex) if emit_hex else (0.0, 0.0, 0.0, 1.0),
        emission_strength=emit_strength,
    )
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_emissive_mat(name: str, hex_col: str, strength: float = 8.0):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = hex_rgba(hex_col)
    val = nt.nodes.new("ShaderNodeValue")
    val.name = "EmitStrength"
    val.outputs[0].default_value = strength
    nt.links.new(val.outputs[0], em.inputs["Strength"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def make_uv_tex_mat(name: str, img_path: Path, metallic: float = 0.25, roughness: float = 0.24,
                    tint_hex: str = None):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    set_principled(bsdf, metallic=metallic, roughness=roughness)

    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(img_path), check_existing=True)
    tex.interpolation = "Smart"

    if tint_hex:
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.inputs[0].default_value = 1.0
        mix.inputs[7].default_value = hex_rgba(tint_hex)
        nt.links.new(tex.outputs["Color"], mix.inputs[6])
        nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
    else:
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_hero_wipe_uv_mat(af1_png: Path, primer_png: Path, qatar_png: Path):
    """
    UV-textured 3-stage hero livery shader on the Scene-1 Center 747-8I:
      - Stage A (Frame 1 & Frame end_frame): Authentic AF1.png ("UNITED STATES OF AMERICA", US Flag, Seal)
      - Stage B (f55..f117): Cyan laser scan-plane peels AF1 paint nose-to-tail to Boeing Green Primer!
      - Stage C (f203..f265): Golden scan-plane transforms Primer into Qatar Amiri Royal VVIP livery!
    """
    mat = bpy.data.materials.new(name="Mat_HeroUV_Wipe")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = 0.28
    bsdf.inputs["Roughness"].default_value = 0.22

    t_af1 = nt.nodes.new("ShaderNodeTexImage")
    t_af1.image = bpy.data.images.load(str(af1_png), check_existing=True)
    t_pri = nt.nodes.new("ShaderNodeTexImage")
    t_pri.image = bpy.data.images.load(str(primer_png), check_existing=True)
    t_qat = nt.nodes.new("ShaderNodeTexImage")
    t_qat.image = bpy.data.images.load(str(qatar_png), check_existing=True)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])

    # Wipe1Y: Object.Y < Wipe1Y shows AF1; starts at +45 (all AF1), sweeps +40 -> -45 (all Primer)
    w1 = nt.nodes.new("ShaderNodeValue"); w1.name = "WipeAF1_Y"; w1.outputs[0].default_value = 48.0
    # Wipe2Y: Object.Y > Wipe2Y shows Qatar; starts at +48 (none), sweeps +40 -> -45 (all Qatar)
    w2 = nt.nodes.new("ShaderNodeValue"); w2.name = "WipeQatar_Y"; w2.outputs[0].default_value = 48.0

    # Primer -> Qatar blend
    sub_q = nt.nodes.new("ShaderNodeMath"); sub_q.operation = "SUBTRACT"
    nt.links.new(sep.outputs["Y"], sub_q.inputs[0])
    nt.links.new(w2.outputs[0], sub_q.inputs[1])
    mask_q = nt.nodes.new("ShaderNodeMapRange")
    mask_q.inputs["From Min"].default_value = -0.45
    mask_q.inputs["From Max"].default_value = 0.45
    mask_q.clamp = True
    nt.links.new(sub_q.outputs[0], mask_q.inputs["Value"])

    mix_pq = nt.nodes.new("ShaderNodeMix"); mix_pq.data_type = "RGBA"
    nt.links.new(mask_q.outputs["Result"], mix_pq.inputs[0])
    nt.links.new(t_pri.outputs["Color"], mix_pq.inputs[6])
    nt.links.new(t_qat.outputs["Color"], mix_pq.inputs[7])

    # (Primer/Qatar) -> AF1 blend
    sub_a = nt.nodes.new("ShaderNodeMath"); sub_a.operation = "SUBTRACT"
    nt.links.new(w1.outputs[0], sub_a.inputs[0])
    nt.links.new(sep.outputs["Y"], sub_a.inputs[1])
    mask_a = nt.nodes.new("ShaderNodeMapRange")
    mask_a.inputs["From Min"].default_value = -0.45
    mask_a.inputs["From Max"].default_value = 0.45
    mask_a.clamp = True
    nt.links.new(sub_a.outputs[0], mask_a.inputs["Value"])

    mix_final = nt.nodes.new("ShaderNodeMix"); mix_final.data_type = "RGBA"
    nt.links.new(mask_a.outputs["Result"], mix_final.inputs[0])
    nt.links.new(mix_pq.outputs[2], mix_final.inputs[6])
    nt.links.new(t_af1.outputs["Color"], mix_final.inputs[7])
    nt.links.new(mix_final.outputs[2], bsdf.inputs["Base Color"])

    # Glowing laser scan line on both wipes
    abs1 = nt.nodes.new("ShaderNodeMath"); abs1.operation = "ABSOLUTE"
    nt.links.new(sub_a.outputs[0], abs1.inputs[0])
    g1 = nt.nodes.new("ShaderNodeMapRange")
    g1.inputs["From Min"].default_value = 0.0; g1.inputs["From Max"].default_value = 0.75
    g1.inputs["To Min"].default_value = 9.0; g1.inputs["To Max"].default_value = 0.0; g1.clamp = True
    nt.links.new(abs1.outputs[0], g1.inputs["Value"])

    abs2 = nt.nodes.new("ShaderNodeMath"); abs2.operation = "ABSOLUTE"
    nt.links.new(sub_q.outputs[0], abs2.inputs[0])
    g2 = nt.nodes.new("ShaderNodeMapRange")
    g2.inputs["From Min"].default_value = 0.0; g2.inputs["From Max"].default_value = 0.75
    g2.inputs["To Min"].default_value = 8.0; g2.inputs["To Max"].default_value = 0.0; g2.clamp = True
    nt.links.new(abs2.outputs[0], g2.inputs["Value"])

    gsum = nt.nodes.new("ShaderNodeMath"); gsum.operation = "MAXIMUM"
    nt.links.new(g1.outputs["Result"], gsum.inputs[0])
    nt.links.new(g2.outputs["Result"], gsum.inputs[1])

    for nm in ("Emission Color", "Emission"):
        if nm in bsdf.inputs:
            bsdf.inputs[nm].default_value = hex_rgba("#00EEFF")
            break
    if "Emission Strength" in bsdf.inputs:
        nt.links.new(gsum.outputs[0], bsdf.inputs["Emission Strength"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_procedural_ground_mat(name: str, col_a: str, col_b: str, roughness: float = 0.78,
                               metallic: float = 0.08, noise_scale: float = 0.045):
    """Fast procedural noise tarmac / concrete / desert sand shader."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    set_principled(bsdf, metallic=metallic, roughness=roughness)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    ns = nt.nodes.new("ShaderNodeTexNoise")
    ns.inputs["Scale"].default_value = noise_scale
    ns.inputs["Detail"].default_value = 4.0
    nt.links.new(tc.outputs["Object"], ns.inputs["Vector"])

    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = 0.32
    mr.inputs["From Max"].default_value = 0.68
    mr.clamp = True
    nt.links.new(ns.outputs["Fac"], mr.inputs["Value"])

    mx = nt.nodes.new("ShaderNodeMix"); mx.data_type = "RGBA"
    mx.inputs[6].default_value = hex_rgba(col_a)
    mx.inputs[7].default_value = hex_rgba(col_b)
    nt.links.new(mr.outputs["Result"], mx.inputs[0])
    nt.links.new(mx.outputs[2], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


# ---------------------------------------------------------------------------
# Geometry Helpers & True Boeing 747-8I Template Importer
# ---------------------------------------------------------------------------

def link_only_to(obj, collection):
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    collection.objects.link(obj)


def create_box_bm(bm, center, size):
    m = Matrix.Translation(center) @ Matrix.Diagonal((size[0], size[1], size[2], 1.0))
    bmesh.ops.create_cube(bm, size=1.0, matrix=m)


def make_mesh_obj(name: str, bm: bmesh.types.BMesh, mat, col, parent=None, loc=(0, 0, 0)):
    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    if mat:
        obj.data.materials.append(mat)
    col.objects.link(obj)
    if parent:
        obj.parent = parent
    obj.location = loc
    return obj


def make_3d_text(name: str, text_str: str, size: float, extrude: float, mat, col,
                 loc=(0, 0, 0), rot_deg=(90, 0, 0), align_x="CENTER", parent=None):
    fdata = bpy.data.curves.new(name=name + "_Font", type="FONT")
    fdata.body = text_str
    fdata.size = size
    fdata.extrude = extrude
    fdata.bevel_depth = size * 0.015
    fdata.align_x = align_x
    fdata.align_y = "CENTER"
    if Path(FONT_PATH).exists():
        fdata.font = bpy.data.fonts.load(FONT_PATH, check_existing=True)
    tobj = bpy.data.objects.new(name, fdata)
    tobj.data.materials.append(mat)
    col.objects.link(tobj)
    if parent:
        tobj.parent = parent
    tobj.location = loc
    tobj.rotation_euler = tuple(math.radians(a) for a in rot_deg)
    return tobj


def add_edge_split(obj, deg: float = 38.0):
    if obj and obj.type == "MESH":
        for p in obj.data.polygons:
            p.use_smooth = True
        es = obj.modifiers.new(name="CrispNormals", type="EDGE_SPLIT")
        es.split_angle = math.radians(deg)
        es.use_edge_angle = True


def join_tagged(objs, name: str, keep_pivot_center: bool = False):
    bpy.ops.object.select_all(action="DESELECT")
    valid = [o for o in objs if o is not None and o.type == "MESH" and len(o.data.vertices) > 0]
    if not valid:
        m = bpy.data.meshes.new(name + "_Mesh")
        o = bpy.data.objects.new(name, m)
        bpy.context.scene.collection.objects.link(o)
        return o
    for o in valid:
        o.select_set(True)
    bpy.context.view_layer.objects.active = valid[0]
    if len(valid) > 1:
        bpy.ops.object.join()
    j = bpy.context.view_layer.objects.active
    j.name = name
    j.data.name = name + "_Mesh"
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    if keep_pivot_center:
        # Center object origin on bounding-box center (essential for spinning fan discs!)
        vs = [j.matrix_world @ v.co for v in j.data.vertices]
        cx = 0.5 * (min(v.x for v in vs) + max(v.x for v in vs))
        cy = 0.5 * (min(v.y for v in vs) + max(v.y for v in vs))
        cz = 0.5 * (min(v.z for v in vs) + max(v.z for v in vs))
        center = Vector((cx, cy, cz))
        for v in j.data.vertices:
            v.co -= center
        j.location = center
    return j


def split_hull_for_cutaway(full_hull_mesh: bpy.types.Mesh):
    """
    Pre-slice the 747-8I hull cleanly along the upper cabin crown (Y in [-21.5, +22.5], Z >= 6.45)
    using bmesh.ops.bisect_plane so cutaway opening/closing is instantaneous, artifact-free,
    and preserves 100% of the 2048x1024 UV livery coordinates!
    """
    bm = bmesh.new()
    bm.from_mesh(full_hull_mesh)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.002)

    for co, no in (
        ((0.0, 0.0, 6.45), (0.0, 0.0, 1.0)),
        ((0.0, -21.5, 0.0), (0.0, 1.0, 0.0)),
        ((0.0, 22.5, 0.0), (0.0, 1.0, 0.0)),
    ):
        geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
        bmesh.ops.bisect_plane(bm, geom=geom, dist=0.0005, plane_co=co, plane_no=no)

    bm_lower = bm.copy()
    bm_upper = bm.copy()
    bm.free()

    def is_crown_face(f):
        c = f.calc_center_median()
        return (-21.48 < c.y < 22.48) and (c.z > 6.46)

    del_low = [f for f in bm_lower.faces if is_crown_face(f)]
    bmesh.ops.delete(bm_lower, geom=del_low, context="FACES")

    del_up = [f for f in bm_upper.faces if not is_crown_face(f)]
    bmesh.ops.delete(bm_upper, geom=del_up, context="FACES")

    m_low = bpy.data.meshes.new("Template_HullLower_Mesh")
    bm_lower.to_mesh(m_low)
    bm_lower.free()

    m_up = bpy.data.meshes.new("Template_HullCrown_Mesh")
    bm_upper.to_mesh(m_up)
    bm_upper.free()

    return m_low, m_up


def import_747_8i_templates(tmpl_col):
    bpy.ops.wm.obj_import(filepath=str(OBJ_PATH))
    imported = list(bpy.context.selected_objects)

    buckets = {}
    for o in imported:
        prefix = o.name.split("__", 1)[0] if "__" in o.name else "FUSE"
        buckets.setdefault(prefix, []).append(o)

    # Include cabinwindows inside FUSE so both share the exact livery PNG seamlessly
    fuse_all = buckets.get("FUSE", []) + buckets.get("WINDOWS", [])
    hull = join_tagged(fuse_all, "Tmpl_Hull")
    wings = join_tagged(buckets.get("WING", []), "Tmpl_Wings")
    glass = join_tagged(buckets.get("GLASS", []), "Tmpl_CockpitGlass")
    wipers = join_tagged(buckets.get("WIPER", []), "Tmpl_Wipers")
    cockpit_int = join_tagged(buckets.get("COCKPIT", []), "Tmpl_CockpitInt")
    # Discard raw interior shell duplicates so open cutaways have clean custom C-frames
    for o in buckets.get("INT", []):
        bpy.data.objects.remove(o, do_unlink=True)

    gear = join_tagged(buckets.get("GEAR", []), "Tmpl_GearStruts")
    tires = join_tagged(buckets.get("TIRE", []), "Tmpl_GearTires")

    engines = []
    fans = []
    for i in range(1, 5):
        e = join_tagged(buckets.get(f"ENG{i}", []), f"Tmpl_Eng_{i}")
        f = join_tagged(buckets.get(f"FAN{i}", []), f"Tmpl_Fan_{i}", keep_pivot_center=True)
        engines.append(e)
        fans.append(f)

    hull_low_mesh, hull_crown_mesh = split_hull_for_cutaway(hull.data)

    all_tmpls = [hull, wings, glass, wipers, cockpit_int, gear, tires] + engines + fans
    for t in all_tmpls:
        link_only_to(t, tmpl_col)

    return {
        "hull": hull,
        "hull_low_mesh": hull_low_mesh,
        "hull_crown_mesh": hull_crown_mesh,
        "wings": wings,
        "glass": glass,
        "wipers": wipers,
        "cockpit_int": cockpit_int,
        "gear": gear,
        "tires": tires,
        "engines": engines,
        "fans": fans,
    }


def spawn_747_8i(
    name: str,
    tmpl: dict,
    col,
    mats: dict,
    fuse_mat,
    eng_mat,
    loc=(0.0, 0.0, 0.0),
    rot_z_deg: float = 0.0,
    cutaway: bool = False,
    rim_mat=None,
):
    """Spawn a complete, articulated Boeing 747-8I instance inside `col`."""
    root = bpy.data.objects.new(f"Jet_{name}", None)
    root.location = loc
    root.rotation_euler = (0.0, 0.0, math.radians(rot_z_deg))
    col.objects.link(root)

    crown_obj = None
    if cutaway:
        hull_obj = bpy.data.objects.new(f"HullLow_{name}", tmpl["hull_low_mesh"].copy())
        hull_obj.data.materials.clear()
        hull_obj.data.materials.append(fuse_mat)
        hull_obj.data.materials.append(mats["hull_inner"])
        hull_obj.data.materials.append(rim_mat or mats["cut_rim_orange"])
        col.objects.link(hull_obj)
        hull_obj.parent = root
        add_edge_split(hull_obj, 38.0)
        sol = hull_obj.modifiers.new(name="SolidifyHull", type="SOLIDIFY")
        sol.thickness = 0.24
        sol.offset = -1.0
        sol.material_offset = 1
        sol.material_offset_rim = 2

        crown_obj = bpy.data.objects.new(f"HullCrown_{name}", tmpl["hull_crown_mesh"].copy())
        crown_obj.data.materials.clear()
        crown_obj.data.materials.append(fuse_mat)
        crown_obj.data.materials.append(mats["hull_inner"])
        crown_obj.data.materials.append(rim_mat or mats["cut_rim_orange"])
        col.objects.link(crown_obj)
        crown_obj.parent = root
        add_edge_split(crown_obj, 38.0)
        sol2 = crown_obj.modifiers.new(name="SolidifyCrown", type="SOLIDIFY")
        sol2.thickness = 0.22
        sol2.offset = -1.0
        sol2.material_offset = 1
        sol2.material_offset_rim = 2
    else:
        hull_obj = bpy.data.objects.new(f"Hull_{name}", tmpl["hull"].data.copy())
        hull_obj.data.materials.clear()
        hull_obj.data.materials.append(fuse_mat)
        col.objects.link(hull_obj)
        hull_obj.parent = root
        add_edge_split(hull_obj, 38.0)

    wings_obj = bpy.data.objects.new(f"Wings_{name}", tmpl["wings"].data)
    if not wings_obj.data.materials:
        wings_obj.data.materials.append(mats["wings_uv"])
    col.objects.link(wings_obj)
    wings_obj.parent = root
    add_edge_split(wings_obj, 36.0)

    glass_obj = bpy.data.objects.new(f"Glass_{name}", tmpl["glass"].data.copy())
    glass_obj.data.materials.clear()
    glass_obj.data.materials.append(mats["cockpit_glass"])
    col.objects.link(glass_obj)
    glass_obj.parent = root
    add_edge_split(glass_obj, 42.0)

    wipers_obj = bpy.data.objects.new(f"Wipers_{name}", tmpl["wipers"].data)
    if not wipers_obj.data.materials:
        wipers_obj.data.materials.append(mats["dark_metal"])
    col.objects.link(wipers_obj)
    wipers_obj.parent = glass_obj

    ck_int_obj = bpy.data.objects.new(f"CockpitInt_{name}", tmpl["cockpit_int"].data)
    if not ck_int_obj.data.materials:
        ck_int_obj.data.materials.append(mats["cockpit_uv"])
    col.objects.link(ck_int_obj)
    ck_int_obj.parent = root
    add_edge_split(ck_int_obj, 40.0)

    gear_root = bpy.data.objects.new(f"GearRoot_{name}", None)
    col.objects.link(gear_root)
    gear_root.parent = root

    g_struts = bpy.data.objects.new(f"GearStruts_{name}", tmpl["gear"].data)
    if not g_struts.data.materials:
        g_struts.data.materials.append(mats["gear_uv"])
    col.objects.link(g_struts)
    g_struts.parent = gear_root
    add_edge_split(g_struts, 40.0)

    g_tires = bpy.data.objects.new(f"GearTires_{name}", tmpl["tires"].data)
    if not g_tires.data.materials:
        g_tires.data.materials.append(mats["tire_uv"])
    col.objects.link(g_tires)
    g_tires.parent = gear_root
    add_edge_split(g_tires, 45.0)

    eng_objs = []
    fan_objs = []
    for i in range(4):
        eo = bpy.data.objects.new(f"Eng_{name}_{i+1}", tmpl["engines"][i].data.copy())
        eo.data.materials.clear()
        eo.data.materials.append(eng_mat)
        col.objects.link(eo)
        eo.parent = root
        add_edge_split(eo, 38.0)

        fo = bpy.data.objects.new(f"Fan_{name}_{i+1}", tmpl["fans"][i].data.copy())
        fo.data.materials.clear()
        fo.data.materials.append(eng_mat)
        fo.location = tmpl["fans"][i].location.copy()
        col.objects.link(fo)
        fo.parent = eo
        add_edge_split(fo, 42.0)

        eng_objs.append(eo)
        fan_objs.append(fo)

    return {
        "root": root,
        "hull": hull_obj,
        "crown": crown_obj,
        "wings": wings_obj,
        "glass": glass_obj,
        "gear_root": gear_root,
        "gear_objs": [g_struts, g_tires],
        "engines": eng_objs,
        "fans": fan_objs,
    }


# ---------------------------------------------------------------------------
# Engineering Cutaway Interior & Architectural Scene Builders
# ---------------------------------------------------------------------------

def build_cframe_ribs(parent_obj, col, mat_rib):
    bm = bmesh.new()
    for y_pos in range(-21, 23, 2):
        rx = 3.08
        rz = 3.35 if y_pos < 4 else 3.72
        cz = 5.45 if y_pos < 4 else 5.65
        segs = 26
        pts = [(rx * math.cos(2 * math.pi * s / segs), y_pos, cz + rz * math.sin(2 * math.pi * s / segs)) for s in range(segs)]
        for s in range(segs):
            p0 = Vector(pts[s])
            p1 = Vector(pts[(s + 1) % segs])
            # Leave top open above z=6.45 so ribs look like realistic cut fuselage rings!
            if p0.z > 6.55 and p1.z > 6.55:
                continue
            mid = 0.5 * (p0 + p1)
            ang = math.atan2(p1.z - p0.z, p1.x - p0.x)
            m = Matrix.Translation(mid) @ Euler((0, -ang, 0), "XYZ").to_matrix().to_4x4() @ Matrix.Diagonal(((p1 - p0).length + 0.03, 0.14, 0.18, 1.0))
            bmesh.ops.create_cube(bm, size=1.0, matrix=m)
        create_box_bm(bm, (0.0, y_pos, 5.15), (5.85, 0.16, 0.20))
        create_box_bm(bm, (0.0, y_pos, 3.05), (4.10, 0.14, 0.18))
    for xk in (-1.2, 0.0, 1.2):
        create_box_bm(bm, (xk, 0.5, 2.88), (0.20, 44.0, 0.22))
    return make_mesh_obj("CabinCFrames", bm, mat_rib, col, parent=parent_obj)


def build_commercial_seats_and_bins(parent_obj, col, mat_seat, mat_bin):
    clusters = []
    seat_xs = [-2.52, -2.05, -1.58, -0.70, -0.23, 0.23, 0.70, 1.58, 2.05, 2.52]
    for c_i in range(6):
        bm = bmesh.new()
        y0 = -19.5 + c_i * 6.8
        for r in range(4):
            yr = y0 + r * 1.55
            for sx in seat_xs:
                create_box_bm(bm, (sx, yr, 5.52), (0.41, 0.44, 0.14))
                create_box_bm(bm, (sx, yr - 0.17, 5.96), (0.40, 0.11, 0.82))
                create_box_bm(bm, (sx, yr - 0.19, 6.42), (0.34, 0.12, 0.18))
        obj_s = make_mesh_obj(f"CabinSeatCluster_{c_i}", bm, mat_seat, col, parent=parent_obj)

        bm_b = bmesh.new()
        for bx in (-2.25, 0.0, 2.25):
            create_box_bm(bm_b, (bx, y0 + 2.3, 6.55), (0.75, 5.9, 0.34))
        obj_b = make_mesh_obj(f"OverheadBins_{c_i}", bm_b, mat_bin, col, parent=obj_s)
        clusters.append((obj_s, obj_b))
    return clusters


def build_everett_factory_stage(col, tmpl, mats):
    """Scene 2A: Boeing Everett Final Assembly Hall (gantries, cranes, assembly line, custom wireframes)."""
    bpy.ops.mesh.primitive_plane_add(size=420.0, location=(0, 0, -0.02))
    flr = bpy.context.active_object
    flr.name = "EverettFloor"
    flr.data.materials.append(mats["concrete_dark"])
    link_only_to(flr, col)

    # Yellow factory assembly lane stripes
    bm_st = bmesh.new()
    for sx in (-19.0, 19.0):
        create_box_bm(bm_st, (sx, 0.0, 0.01), (0.55, 220.0, 0.02))
    for yd in range(-90, 95, 12):
        create_box_bm(bm_st, (0.0, yd, 0.01), (1.2, 5.5, 0.02))
    make_mesh_obj("EverettFloorStripes", bm_st, mats["yellow_paint"], col)

    # Steel factory columns, roof trusses & side work-scaffolding
    bm_steel = bmesh.new()
    for y_bay in range(-80, 90, 24):
        for sx in (-46.0, 46.0):
            create_box_bm(bm_steel, (sx, y_bay, 16.0), (1.8, 1.8, 32.0))
        create_box_bm(bm_steel, (0.0, y_bay, 31.5), (94.0, 1.4, 2.2))
    # Side assembly scaffolding decks flanking main jig
    for sx in (-8.5, 8.5):
        create_box_bm(bm_steel, (sx, 0.0, 5.2), (4.2, 68.0, 0.35))
        for yp in range(-30, 35, 10):
            create_box_bm(bm_steel, (sx, yp, 2.6), (0.35, 0.35, 5.2))
    make_mesh_obj("EverettGantrySteel", bm_steel, mats["steel_struct"], col)

    # 2 Overhead Yellow Bridge Cranes (move along Y then grind to a halt!)
    cranes = []
    for ci, cy in enumerate((-18.0, 22.0)):
        bm_c = bmesh.new()
        create_box_bm(bm_c, (0.0, 0.0, 28.5), (88.0, 2.4, 1.9))
        create_box_bm(bm_c, (-12.0 + ci * 24.0, 0.0, 26.2), (4.5, 3.2, 2.6))
        cobj = make_mesh_obj(f"EverettBridgeCrane_{ci}", bm_c, mats["crane_yellow"], col, loc=(0, cy, 0))
        cranes.append(cobj)

    # Row overhead light strips (shut off row-by-row from back to front as line winds down!)
    bay_lights = []
    for li, ly in enumerate((-60.0, -32.0, -4.0, 24.0, 52.0)):
        lmat = make_emissive_mat(f"Mat_FactoryRowLight_{li}", "#DCEEFF", strength=9.0)
        bm_l = bmesh.new()
        for lx in (-24.0, 0.0, 24.0):
            create_box_bm(bm_l, (lx, ly, 30.1), (9.5, 1.2, 0.35))
        lobj = make_mesh_obj(f"EverettLightRow_{li}", bm_l, lmat, col)
        bay_lights.append((lobj, lmat.node_tree.nodes["EmitStrength"].outputs[0]))

    # 3D Factory Header Sign
    make_3d_text(
        "EverettSign", "BOEING 747 ASSEMBLY LINE", 3.4, 0.22,
        mats["cyan_leader"], col, loc=(0.0, -56.0, 26.2), rot_deg=(90, 0, 180)
    )

    # Aging 1990 Jumbo rolling out in foreground + Primer 747-8I halting on center line
    old_af1 = spawn_747_8i("Aging1990_AF1", tmpl, col, mats, mats["af1_fuse"], mats["af1_eng"], loc=(-28.0, 32.0, 0.0), rot_z_deg=-18.0)
    line_jet = spawn_747_8i("Everett_Primer747", tmpl, col, mats, mats["primer_fuse"], mats["primer_eng"], loc=(0.0, -4.0, 0.0))

    # Two expensive "custom frames from scratch" wireframe skeletons on side bays
    wire_mat = make_emissive_mat("Mat_ExpensiveFrameWire", "#FF3B1F", strength=6.5)
    custom_frames = []
    for idx, sx in enumerate((-34.0, 34.0)):
        wf_obj = bpy.data.objects.new(f"CustomScratchFrame_{idx}", tmpl["hull"].data.copy())
        wf_obj.data.materials.clear()
        wf_obj.data.materials.append(wire_mat)
        wf_mod = wf_obj.modifiers.new(name="ScratchWire", type="WIREFRAME")
        wf_mod.thickness = 0.14
        wf_mod.use_replace = True
        col.objects.link(wf_obj)
        wf_obj.location = (sx, -14.0, 0.0)
        custom_frames.append(wf_obj)

    # Heavy factory blast doors at front (+Y = 66m) that slide shut at end of Scene 2A
    f_doors = []
    for side, sgn in (("L", -1.0), ("R", 1.0)):
        bm_d = bmesh.new()
        create_box_bm(bm_d, (0.0, 0.0, 15.5), (48.0, 1.2, 31.0))
        dobj = make_mesh_obj(f"EverettDoor_{side}", bm_d, mats["hangar_panel"], col, loc=(sgn * 62.0, 66.0, 0.0))
        f_doors.append((dobj, sgn))

    return {
        "old_af1": old_af1,
        "line_jet": line_jet,
        "cranes": cranes,
        "bay_lights": bay_lights,
        "custom_frames": custom_frames,
        "wire_emit": wire_mat.node_tree.nodes["EmitStrength"].outputs[0],
        "doors": f_doors,
    }


def build_mojave_boneyard_stage(col, tmpl, mats):
    """Scene 2B: Sun-baked Mojave Desert Boneyard (sandy alkali terrain, desert mesas, 2 stranded Transaero 747-8Is)."""
    # Sun-baked desert floor + weathered storage apron
    bpy.ops.mesh.primitive_plane_add(size=900.0, location=(0, 0, -0.04))
    sand = bpy.context.active_object
    sand.name = "MojaveDesertSand"
    sand.data.materials.append(mats["mojave_sand"])
    link_only_to(sand, col)

    # Weathered desert tarmac strips & white storage stall lines
    bm_apron = bmesh.new()
    create_box_bm(bm_apron, (0.0, -10.0, 0.01), (150.0, 210.0, 0.03))
    make_mesh_obj("MojaveStorageTarmac", bm_apron, mats["mojave_tarmac"], col)

    bm_lines = bmesh.new()
    for lx in (-26.0, 26.0):
        create_box_bm(bm_lines, (lx, -10.0, 0.04), (0.45, 175.0, 0.02))
        create_box_bm(bm_lines, (lx - 18.0, -10.0, 0.04), (0.28, 150.0, 0.02))
        create_box_bm(bm_lines, (lx + 18.0, -10.0, 0.04), (0.28, 150.0, 0.02))
    make_mesh_obj("MojaveStallMarkings", bm_lines, mats["faded_white"], col)

    # Rugged Mojave Desert Mesas & Mountain Ridges around background (-Y and +/-X)
    bm_mtn = bmesh.new()
    mesa_specs = [
        (-180, -240, 38, 140, 85), (-60, -270, 52, 165, 95), (85, -255, 44, 155, 90),
        (210, -220, 36, 130, 80), (-250, -90, 30, 95, 140), (255, -80, 34, 95, 140),
    ]
    for mx, my, mh, sx, sy in mesa_specs:
        m = Matrix.Translation((mx, my, mh * 0.45)) @ Matrix.Diagonal((sx, sy, mh, 1.0))
        bmesh.ops.create_cone(bm_mtn, cap_ends=True, cap_tris=False, segments=7, radius1=0.65, radius2=0.22, depth=1.0, matrix=m)
    make_mesh_obj("MojaveMountainRange", bm_mtn, mats["mojave_mesa"], col)

    # Two Stranded Unpainted/Transaero 747-8Is with Red Boneyard Engine Covers, Wheel Chocks & Foil Sunshields
    tso_1 = spawn_747_8i("Mojave_Transaero_1", tmpl, col, mats, mats["tso_mojave_fuse"], mats["tso_eng"], loc=(-26.0, 8.0, 0.0), rot_z_deg=8.0)
    tso_2 = spawn_747_8i("Mojave_Transaero_2", tmpl, col, mats, mats["tso_mojave_fuse"], mats["tso_eng"], loc=(26.0, -24.0, 0.0), rot_z_deg=8.0)

    # Add bright red weather-sealed boneyard engine intake covers + reflective silver foil over cockpit glass
    plug_locs = [(-21.08, -2.95, 4.35, 1.42), (-11.90, 5.68, 3.18, 1.42),
                 ( 11.90, 5.68, 3.18, 1.42), ( 21.08, -2.95, 4.35, 1.42)]
    for jet_d in (tso_1, tso_2):
        bm_cov = bmesh.new()
        for px, py, pz, pr in plug_locs:
            m = Matrix.Translation((px, py + 0.7, pz)) @ Euler((math.pi / 2, 0, 0), "XYZ").to_matrix().to_4x4()
            bmesh.ops.create_cone(bm_cov, cap_ends=True, cap_tris=False, segments=24, radius1=pr, radius2=pr * 0.96, depth=0.35, matrix=m)
        # Yellow wheel chocks
        create_box_bm(bm_cov, (0.0, 27.6, 0.25), (2.1, 0.45, 0.42))
        make_mesh_obj(f"BoneyardCovers_{jet_d['root'].name}", bm_cov, mats["boneyard_red"], col, parent=jet_d["root"])
        # Silver reflective desert sunshield on cockpit glass
        jet_d["glass"].data.materials[0] = mats["silver_foil"]

    # Pentagon acquisition green/cyan lock brackets around both jets (activate on "Buying two unpainted...")
    acq_brackets = []
    for idx, jet_d in enumerate((tso_1, tso_2)):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 9.5))
        ab = bpy.context.active_object
        ab.name = f"MojaveAcqBracket_{idx}"
        ab.scale = (70.0, 79.0, 19.0)
        bpy.ops.object.transform_apply(scale=True)
        wf = ab.modifiers.new(name="AcqWire", type="WIREFRAME")
        wf.thickness = 0.32
        wf.use_replace = True
        ab.data.materials.append(mats["cyan_leader"])
        link_only_to(ab, col)
        ab.parent = jet_d["root"]
        acq_brackets.append(ab)

    return {"tso_1": tso_1, "tso_2": tso_2, "acq_brackets": acq_brackets}


def build_usaf_mod_hangar_stage(col, tmpl, mats):
    """Scene 3: High-Security USAF Modification Hangar (hydraulic jacks, scaffolding, belly pit, gutting, doors, cracks, wiring)."""
    # Floor with recessed maintenance pit under belly (X in [-4.5, +4.5], Y in [-24, +24])
    bm_flr = bmesh.new()
    create_box_bm(bm_flr, (-54.5, 0.0, -0.5), (100.0, 200.0, 1.0))
    create_box_bm(bm_flr, ( 54.5, 0.0, -0.5), (100.0, 200.0, 1.0))
    create_box_bm(bm_flr, (  0.0, -62.0, -0.5), (9.0, 76.0, 1.0))
    create_box_bm(bm_flr, (  0.0,  62.0, -0.5), (9.0, 76.0, 1.0))
    create_box_bm(bm_flr, (  0.0,   0.0, -2.6), (9.4, 48.5, 0.4))
    make_mesh_obj("ModHangarFloorWithPit", bm_flr, mats["hangar_floor"], col)

    # Yellow pit safety hazard curbing + yellow hydraulic tripod aircraft jacks
    bm_yel = bmesh.new()
    for sx in (-4.65, 4.65):
        create_box_bm(bm_yel, (sx, 0.0, 0.06), (0.35, 48.6, 0.14))
    for jx, jy, jh in ((-2.4, 24.5, 3.1), (-4.2, -2.5, 3.8), (4.2, -2.5, 3.8), (0.0, -24.0, 4.2)):
        m = Matrix.Translation((jx, jy, jh * 0.5))
        bmesh.ops.create_cone(bm_yel, cap_ends=True, cap_tris=False, segments=4, radius1=1.35, radius2=0.35, depth=jh, matrix=m)
    make_mesh_obj("ModHangarJacksAndPit", bm_yel, mats["crane_yellow"], col)

    # Multi-tier steel hangar arches & flanking maintenance scaffolding
    bm_scaf = bmesh.new()
    for yb in range(-56, 64, 20):
        for sx in (-42.0, 42.0):
            create_box_bm(bm_scaf, (sx, yb, 15.0), (1.5, 1.5, 30.0))
        create_box_bm(bm_scaf, (0.0, yb, 29.5), (86.0, 1.2, 1.8))
    for sx in (-6.8, 6.8):
        create_box_bm(bm_scaf, (sx, 0.0, 4.8), (2.4, 48.0, 0.22))
        create_box_bm(bm_scaf, (sx, 0.0, 8.2), (2.4, 44.0, 0.22))
        for yp in range(-22, 26, 8):
            create_box_bm(bm_scaf, (sx, yp, 4.2), (0.24, 0.24, 8.4))
    make_mesh_obj("ModHangarScaffolding", bm_scaf, mats["steel_struct"], col)

    # Jacked-up Transaero 747-8I (elevated +0.85m on hydraulic jacks so belly pit is ultra-clear!)
    jet = spawn_747_8i(
        "ModHangar_747", tmpl, col, mats, mats["tso_mojave_fuse"], mats["tso_eng"],
        loc=(0.0, 0.0, 0.85), cutaway=True, rim_mat=mats["cut_rim_orange"]
    )
    jroot = jet["root"]
    ribs = build_cframe_ribs(jroot, col, mats["rib_frame"])
    seat_clusters = build_commercial_seats_and_bins(jroot, col, mats["airline_seat"], mats["light_metal"])

    # Backup military power plant pods (try to lower at f1260..f1390 while seats block them!)
    bm_pp = bmesh.new()
    for py in (-8.0, 9.5):
        create_box_bm(bm_pp, (0.0, py, 0.0), (2.8, 4.6, 1.85))
        create_box_bm(bm_pp, (-1.5, py, 0.0), (0.25, 3.8, 1.4))
        create_box_bm(bm_pp, ( 1.5, py, 0.0), (0.25, 3.8, 1.4))
    power_pods = make_mesh_obj("MilitaryBackupPowerPods", bm_pp, mats["crane_yellow"], col, parent=jroot, loc=(0, 0, 14.0))

    bm_col_x = bmesh.new()
    for py in (-8.0, 9.5):
        create_box_bm(bm_col_x, (0.0, py, -1.3), (4.8, 5.8, 0.22))
    block_warn = make_mesh_obj("CabinBlockedWarn", bm_col_x, mats["warn_red"], col, parent=power_pods)

    # Belly Laser Cutters + Dropping Belly Door Panels + Molten Orange Structural Cracks
    laser_curves = []
    door_panels = []
    door_zones = [(-1.0, 13.5, 7.2), (1.0, 13.5, 7.2), (-1.0, -9.5, 6.8), (1.0, -9.5, 6.8)]
    for idx, (sgn, cy, sy) in enumerate(door_zones):
        cdata = bpy.data.curves.new(f"BellyLaser_{idx}", type="CURVE")
        cdata.dimensions = "3D"
        cdata.bevel_depth = 0.15
        spl = cdata.splines.new("POLY")
        rect = [
            (sgn * 1.95, cy - sy * 0.5, 2.38),
            (sgn * 3.32, cy - sy * 0.5, 4.35),
            (sgn * 3.32, cy + sy * 0.5, 4.35),
            (sgn * 1.95, cy + sy * 0.5, 2.38),
            (sgn * 1.95, cy - sy * 0.5, 2.38),
        ]
        spl.points.add(len(rect) - 1)
        for k, p in enumerate(rect):
            spl.points[k].co = (p[0], p[1], p[2], 1.0)
        lobj = bpy.data.objects.new(f"BellyLaser_{idx}", cdata)
        lobj.data.materials.append(mats["red_laser"])
        col.objects.link(lobj)
        lobj.parent = jroot
        laser_curves.append(lobj)

        bm_dp = bmesh.new()
        create_box_bm(bm_dp, (0, 0, 0), (0.28, sy * 0.92, 2.05))
        dp = make_mesh_obj(f"CutBellyDoorSlab_{idx}", bm_dp, mats["tso_mojave_fuse"], col, parent=jroot, loc=(sgn * 2.68, cy, 3.32))
        dp.rotation_euler = (0.0, sgn * 0.55, 0.0)
        door_panels.append((dp, Vector(dp.location)))

    crack_paths = [
        [(-2.05, 17.2, 2.45), (-2.85, 19.8, 3.15), (-2.40, 22.4, 2.75), (-3.15, 25.0, 3.55)],
        [(-2.10,  9.8, 2.45), (-2.95,  6.5, 3.25), (-2.45,  3.2, 2.70), (-3.20,  0.2, 3.55)],
        [( 2.05, 17.2, 2.45), ( 2.85, 19.8, 3.15), ( 2.40, 22.4, 2.75), ( 3.15, 25.0, 3.55)],
        [( 2.10,  9.8, 2.45), ( 2.95,  6.5, 3.25), ( 2.45,  3.2, 2.70), ( 3.20,  0.2, 3.55)],
        [( 0.00, 18.0, 2.12), (-0.55, 13.5, 2.08), ( 0.55,  8.5, 2.08), (-0.45,  3.5, 2.10), (0.40, -2.5, 2.10)],
    ]
    crack_objs = []
    for i, pts in enumerate(crack_paths):
        cd = bpy.data.curves.new(f"StressCrack_{i}", type="CURVE")
        cd.dimensions = "3D"
        cd.bevel_depth = 0.14
        sp = cd.splines.new("POLY")
        sp.points.add(len(pts) - 1)
        for k, p in enumerate(pts):
            sp.points[k].co = (p[0], p[1], p[2], 1.0)
        co = bpy.data.objects.new(f"StressCrack_{i}", cd)
        co.data.materials.append(mats["orange_crack"])
        col.objects.link(co)
        co.parent = jroot
        crack_objs.append(co)

    # 6 Glowing Cyan Armored Cable Harnesses snaking nose-to-tail
    cable_routes = [
        [(-0.95, 26.0, 5.2), (-1.55, 14.0, 4.4), (-1.85,  0.0, 3.8), (-1.50, -14.0, 4.3), (-0.75, -24.0, 5.8)],
        [( 0.95, 26.0, 5.2), ( 1.55, 14.0, 4.4), ( 1.85,  0.0, 3.8), ( 1.50, -14.0, 4.3), ( 0.75, -24.0, 5.8)],
        [( 0.00, 27.5, 6.1), (-0.55, 15.0, 5.5), ( 0.55,  1.0, 5.5), (-0.45, -13.0, 5.5), ( 0.00, -25.0, 6.2)],
        [(-0.40, 24.0, 3.1), (-0.50,  8.0, 2.95),( 0.45, -6.0, 2.95),( 0.45, -20.0, 3.2)],
    ]
    cables = []
    for i, pts in enumerate(cable_routes):
        cd = bpy.data.curves.new(f"ArmoredCable_{i}", type="CURVE")
        cd.dimensions = "3D"
        cd.bevel_depth = 0.14
        sp = cd.splines.new("POLY")
        sp.points.add(len(pts) - 1)
        for k, p in enumerate(pts):
            sp.points[k].co = (p[0], p[1], p[2], 1.0)
        co = bpy.data.objects.new(f"ArmoredCable_{i}", cd)
        co.data.materials.append(mats["cyan_cable"])
        col.objects.link(co)
        co.parent = jroot
        cables.append(co)

    # 2028+ Delay Warning Beacons & Overhead Hold Gantry
    delay_sign = make_3d_text(
        "Delay2028Banner", "DELAYED PAST 2028", 3.2, 0.20,
        mats["warn_red"], col, parent=jroot, loc=(0.0, 4.0, 12.8), rot_deg=(90, 0, -32)
    )

    return {
        "jet": jet,
        "ribs": ribs,
        "seats": seat_clusters,
        "power_pods": power_pods,
        "block_warn": block_warn,
        "lasers": laser_curves,
        "doors": door_panels,
        "cracks": crack_objs,
        "cables": cables,
        "delay_sign": delay_sign,
    }


def build_qatar_vvip_ramp_stage(col, tmpl, mats):
    """Scene 4A: Luxury Diplomatic Apron -> Royal Gold Palace Lounge -> Rushed 10-Month Military Server Rack Retrofit."""
    bpy.ops.mesh.primitive_plane_add(size=500.0, location=(0, 0, -0.02))
    flr = bpy.context.active_object
    flr.name = "QatarVVIPApron"
    flr.data.materials.append(mats["vvip_tarmac"])
    link_only_to(flr, col)

    # Diplomatic Red & Gold Carpet + VIP Airstairs beside forward door
    bm_vip = bmesh.new()
    create_box_bm(bm_vip, (-16.0, 18.0, 0.02), (22.0, 4.2, 0.04))
    for s in range(10):
        create_box_bm(bm_vip, (-5.2 - s * 0.48, 18.0, 0.28 + s * 0.48), (0.55, 2.4, 0.52))
    make_mesh_obj("QatarDiplomaticCarpetStairs", bm_vip, mats["qatar_maroon_gold"], col)

    jet = spawn_747_8i(
        "Qatar_VVIP_747", tmpl, col, mats, mats["qatar_fuse"], mats["qatar_eng"],
        loc=(0.0, 0.0, 0.0), cutaway=True, rim_mat=mats["cut_rim_gold"]
    )
    qroot = jet["root"]
    ribs = build_cframe_ribs(qroot, col, mats["rib_frame"])

    # Opulent Gold & Marble Royal Palace Interior
    bm_lng = bmesh.new()
    for ys in (-14.0, -4.5, 5.0, 14.5):
        create_box_bm(bm_lng, (-1.95, ys, 5.65), (1.15, 5.4, 0.62))
        create_box_bm(bm_lng, (-2.42, ys, 6.22), (0.30, 5.4, 0.92))
        create_box_bm(bm_lng, ( 1.95, ys, 5.65), (1.15, 5.4, 0.62))
        create_box_bm(bm_lng, ( 2.42, ys, 6.22), (0.30, 5.4, 0.92))
        create_box_bm(bm_lng, ( 0.00, ys, 5.95), (1.55, 4.2, 0.18))
        create_box_bm(bm_lng, ( 0.00, ys, 5.52), (0.52, 2.6, 0.72))
    lounge = make_mesh_obj("QatarRoyalPalaceLounge", bm_lng, mats["gold_plush"], col, parent=qroot)

    # Rushed Military C4ISR Server Racks + Encrypted Comms LEDs + Dorsal SATCOM Radome
    bm_rk = bmesh.new()
    bm_led = bmesh.new()
    for yr in range(-17, 19, 4):
        for sx in (-1.75, 1.75):
            create_box_bm(bm_rk, (sx, yr, 6.35), (1.12, 2.35, 2.35))
            for zl in (5.6, 6.15, 6.7, 7.25):
                create_box_bm(bm_led, (sx * 0.63, yr, zl), (0.09, 1.98, 0.09))
    # Dorsal military SATCOM hump antenna
    m_sat = Matrix.Translation((0.0, -6.0, 9.35)) @ Matrix.Diagonal((1.65, 5.2, 0.75, 1.0))
    bmesh.ops.create_icosphere(bm_rk, subdivisions=2, radius=1.0, matrix=m_sat)
    racks = make_mesh_obj("QatarMilitaryServerRacks", bm_rk, mats["server_dark"], col, parent=qroot)
    leds = make_mesh_obj("QatarServerLEDs", bm_led, mats["led_cyan"], col, parent=racks)

    return {"jet": jet, "ribs": ribs, "lounge": lounge, "racks": racks, "leds": leds}


def build_airborne_flight_stage(col, tmpl, mats):
    """Scene 4B: 35,000 ft Night Flight from China over scrolling moonlit 3D cloud deck + Missing Missile Defenses."""
    jet = spawn_747_8i(
        "Airborne_Interim_747", tmpl, col, mats, mats["qatar_fuse"], mats["qatar_eng"],
        loc=(0.0, 0.0, 18.0)
    )
    # Retract landing gear cleanly for cruise flight!
    for go in jet["gear_objs"]:
        go.hide_render = True
        go.hide_viewport = True

    # Scrolling 3D Cloud Deck beneath the aircraft (Z = -18m .. -8m)
    bm_cld = bmesh.new()
    for i in range(95):
        cx = ((i * 53) % 260) - 130.0
        cy = ((i * 97) % 520) - 260.0
        cz = -16.0 + (i % 5) * 1.4
        rx = 14.0 + (i % 7) * 4.5
        ry = 18.0 + (i % 6) * 5.5
        rz = 2.6 + (i % 3) * 1.1
        m = Matrix.Translation((cx, cy, cz)) @ Matrix.Diagonal((rx, ry, rz, 1.0))
        bmesh.ops.create_icosphere(bm_cld, subdivisions=2, radius=1.0, matrix=m)
    cloud_deck = make_mesh_obj("ScrollingCloudDeck", bm_cld, mats["moonlit_cloud"], col)

    # 4 Jet Contrail Ribbons streaming behind the 4 GEnx engines
    bm_con = bmesh.new()
    eng_pts = [(-21.08, -7.5, 4.35), (-11.90, 1.1, 3.18), (11.90, 1.1, 3.18), (21.08, -7.5, 4.35)]
    for ex, ey, ez in eng_pts:
        m = Matrix.Translation((ex, ey - 48.0, ez)) @ Euler((math.pi / 2, 0, 0), "XYZ").to_matrix().to_4x4()
        bmesh.ops.create_cone(bm_con, cap_ends=False, cap_tris=False, segments=12, radius1=2.4, radius2=0.75, depth=92.0, matrix=m)
    contrails = make_mesh_obj("JetContrails", bm_con, mats["contrail_glow"], col, parent=jet["root"])

    # Missing LAIRCM Missile-Defense Turrets + Flashing Red Threat Rings under belly/wings/tail
    hardpoints = [(-15.5, 4.0, 2.65, 3.2), (15.5, 4.0, 2.65, 3.2), (0.0, -26.5, 5.2, 3.8), (0.0, 22.5, 2.2, 3.0)]
    warn_objs = []
    for idx, (hx, hy, hz, sz) in enumerate(hardpoints):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, radius=sz * 0.42, location=(hx, hy, hz))
        pod = bpy.context.active_object
        pod.name = f"MissingMissilePod_{idx}"
        wf = pod.modifiers.new(name="GhostWire", type="WIREFRAME")
        wf.thickness = 0.16
        wf.use_replace = True
        pod.data.materials.append(mats["warn_red"])
        link_only_to(pod, col)
        pod.parent = jet["root"]

        bpy.ops.mesh.primitive_cube_add(size=sz, location=(hx, hy, hz))
        brk = bpy.context.active_object
        brk.name = f"MissileGapBracket_{idx}"
        wf2 = brk.modifiers.new(name="BrkWire", type="WIREFRAME")
        wf2.thickness = 0.22
        wf2.use_replace = True
        brk.data.materials.append(mats["warn_red"])
        link_only_to(brk, col)
        brk.parent = jet["root"]
        warn_objs.extend([pod, brk])

    return {"jet": jet, "clouds": cloud_deck, "contrails": contrails, "warn_objs": warn_objs}


def build_texas_hangar_stage(col, tmpl, mats):
    """
    Scene 4C: San Antonio, TEXAS Modification Hangar!
    Massive solid corrugated-steel hangar bay with bold 3D 'TEXAS MODIFICATION HANGAR' header signage,
    warm lit interior bay, concrete airfield apron with yellow lead-in taxi stripe, and giant rolling steel doors!
    """
    # Concrete Texas Airfield Apron
    bpy.ops.mesh.primitive_plane_add(size=650.0, location=(0, 0, -0.02))
    apron = bpy.context.active_object
    apron.name = "TexasConcreteApron"
    apron.data.materials.append(mats["texas_concrete"])
    link_only_to(apron, col)

    # Yellow Taxiway Lead-In Centerline + Edge Guidelines leading straight into hangar mouth (Y = +95 -> -40)
    bm_tx = bmesh.new()
    create_box_bm(bm_tx, (0.0, 25.0, 0.02), (0.65, 220.0, 0.02))
    for sx in (-36.5, 36.5):
        create_box_bm(bm_tx, (sx, 45.0, 0.02), (0.40, 120.0, 0.02))
    make_mesh_obj("TexasTaxiCenterline", bm_tx, mats["yellow_paint"], col)

    # Solid Architectural Steel Hangar Building centered at Y = -36m (Portal Mouth at Y = +12m, Back Wall at Y = -86m!)
    # Wait: Jet taxis along -Y or +Y? In our convention, Jet Nose points +Y!
    # So if Camera stands on the apron at (24, +115, 14) looking toward (0, +10, 10) OR stands at (18, -95, 13) looking toward +Y:
    # Let's place Hangar Mouth at Y = +16m (opening facing -Y!) so the Jet starts at Y = -48m (Nose pointing +Y toward the hangar!)
    # and TAXIS FORWARD (+Y: -48m -> +36m) RIGHT PAST CAMERA INTO THE ILLUMINATED TEXAS HANGAR BAY!!
    # Let's double check that!
    #   - Jet at Y = -42m -> +26m (Nose +Y!).
    #   - Hangar Portal Mouth at Y = +18m (facing -Y toward camera!), Back Wall at Y = +112m!
    #   - Camera at (-24, -78, 14.5) looking at (0, +18, 10.5):
    #     Camera sees the jet from rear-quarter / side-quarter actively rolling forward INTO the huge front portal of
    #     'TEXAS MODIFICATION HANGAR' (sign facing -Y right toward the camera!), and as the tail clears Y=+18m,
    #     the two massive steel hangar doors at Y=+17.2m roll shut right across the portal!!
    # THAT CAMERA BLOCKING IS PURE CINEMA!!

    bm_hgr = bmesh.new()
    # Left & Right corrugated hangar walls (Y in [+18, +114], X = ±45m, height 28m)
    create_box_bm(bm_hgr, (-45.0, 66.0, 14.0), (2.4, 96.0, 28.0))
    create_box_bm(bm_hgr, ( 45.0, 66.0, 14.0), (2.4, 96.0, 28.0))
    # Back wall (Y = +114m)
    create_box_bm(bm_hgr, (  0.0, 114.0, 14.0), (92.4, 2.4, 28.0))
    # Monumental Header Fascia Truss above the 86m-wide hangar portal (Z in [23.5, 30.5], Y = +18m)
    create_box_bm(bm_hgr, (  0.0, 18.0, 27.2), (94.0, 3.6, 7.2))
    # Arched roof crown above header
    create_box_bm(bm_hgr, (  0.0, 66.0, 29.8), (92.0, 96.0, 2.2))
    # Massive side door pockets / buttress towers flanking portal at X = ±47m, Y = +17.5m
    create_box_bm(bm_hgr, (-47.5, 17.5, 15.0), (6.5, 4.8, 30.0))
    create_box_bm(bm_hgr, ( 47.5, 17.5, 15.0), (6.5, 4.8, 30.0))
    make_mesh_obj("TexasHangarBuilding", bm_hgr, mats["texas_hangar_steel"], col)

    # Fascia Accent Backing Plate + Bold Illuminated 3D Sign: "TEXAS MODIFICATION HANGAR" facing camera (-Y)!
    bm_plate = bmesh.new()
    create_box_bm(bm_plate, (0.0, 16.05, 27.2), (82.0, 0.35, 5.6))
    make_mesh_obj("TexasSignBackplate", bm_plate, mats["hangar_panel"], col)

    # Facing -Y: rotation_euler = (90 deg, 0, 0) faces -Y in Blender! Let's verify:
    # Default Blender FONT object lies in XY plane facing +Z, reading +X.
    # Rotating +90 deg around X maps +Y -> +Z (up) and +Z -> -Y (facing -Y!), while +X stays +X (left-to-right when viewed from -Y looking +Y)!
    make_3d_text(
        "TexasHangarMainSign", "TEXAS MODIFICATION HANGAR", 3.35, 0.28,
        mats["texas_amber_sign"], col, loc=(0.0, 15.75, 27.7), rot_deg=(90, 0, 0)
    )
    make_3d_text(
        "TexasHangarSubSign", "SAN ANTONIO · USAF DEPOT", 1.55, 0.16,
        mats["cyan_leader"], col, loc=(0.0, 15.80, 25.1), rot_deg=(90, 0, 0)
    )

    # Warm High-Bay Interior Floodlights inside Hangar (so the open hangar bay glows warm & inviting!)
    bm_ibay = bmesh.new()
    for iy in (32.0, 52.0, 72.0, 92.0):
        for ix in (-24.0, 0.0, 24.0):
            create_box_bm(bm_ibay, (ix, iy, 27.8), (10.0, 1.8, 0.4))
    make_mesh_obj("TexasInteriorLightStrips", bm_ibay, mats["warm_bay_glow"], col)

    idata = bpy.data.lights.new(name="TexasHangarBayLight", type="AREA")
    idata.shape = "RECTANGLE"
    idata.size = 65.0
    idata.size_y = 65.0
    idata.color = hex_rgba("#FFD298")[:3]
    idata.energy = 185000.0
    ibay_light = bpy.data.objects.new("TexasHangarBayLight", idata)
    ibay_light.location = (0.0, 55.0, 25.5)
    ibay_light.rotation_euler = (0.0, 0.0, 0.0)
    col.objects.link(ibay_light)

    # Two Giant Corrugated Steel Rolling Hangar Doors (each 44m wide x 23.6m tall at Y = +16.9m)
    doors = []
    for side, sgn in (("Left", -1.0), ("Right", 1.0)):
        bm_d = bmesh.new()
        create_box_bm(bm_d, (0.0, 0.0, 11.8), (44.2, 0.95, 23.6))
        # Vertical structural ribs + yellow/black hazard stripe along bottom edge
        for rx in range(-20, 22, 4):
            create_box_bm(bm_d, (rx, -0.55, 11.8), (0.38, 0.25, 23.4))
        dobj = make_mesh_obj(f"TexasSteelDoor_{side}", bm_d, mats["hangar_door_corrugated"], col, loc=(sgn * 64.0, 16.9, 0.0))

        bm_hz = bmesh.new()
        create_box_bm(bm_hz, (0.0, -0.62, 1.2), (44.0, 0.15, 1.6))
        make_mesh_obj(f"TexasDoorStripe_{side}", bm_hz, mats["crane_yellow"], col, parent=dobj)
        doors.append((dobj, sgn))

    jet = spawn_747_8i(
        "Texas_Inbound_747", tmpl, col, mats, mats["qatar_fuse"], mats["qatar_eng"],
        loc=(0.0, -38.0, 0.0)
    )
    return {"jet": jet, "doors": doors}


def build_lufthansa_teardown_stage(col, tmpl, mats):
    """Scene 5: Aerospace Parts Reclamation Apron — 2 Lufthansa 747-8Is + Yellow Engine Hoist Gantries + CAD Leaders."""
    bpy.ops.mesh.primitive_plane_add(size=550.0, location=(0, 0, -0.02))
    flr = bpy.context.active_object
    flr.name = "TeardownApron"
    flr.data.materials.append(mats["hangar_floor"])
    link_only_to(flr, col)

    bm_lines = bmesh.new()
    for lx, ly in ((-20.0, 10.0), (22.0, -34.0)):
        create_box_bm(bm_lines, (lx, ly, 0.02), (0.45, 86.0, 0.02))
        for dx in (-32.0, 32.0):
            create_box_bm(bm_lines, (lx + dx, ly, 0.02), (0.35, 82.0, 0.02))
        for dy in (-41.0, 41.0):
            create_box_bm(bm_lines, (lx, ly + dy, 0.02), (64.4, 0.35, 0.02))
    make_mesh_obj("TeardownBayMarkings", bm_lines, mats["yellow_paint"], col)

    luf_1 = spawn_747_8i("Lufthansa_1", tmpl, col, mats, mats["dlh1_fuse"], mats["dlh_eng"], loc=(-20.0, 10.0, 0.0), rot_z_deg=-15.0)
    luf_2 = spawn_747_8i("Lufthansa_2", tmpl, col, mats, mats["dlh2_fuse"], mats["dlh_eng"], loc=( 22.0, -34.0, 0.0), rot_z_deg=-15.0)

    # Heavy Yellow Overhead Engine-Hoist Gantry Bridges over both Lufthansa jets
    gantries = []
    for idx, jdict in enumerate((luf_1, luf_2)):
        bm_g = bmesh.new()
        create_box_bm(bm_g, (-34.0, 1.0, 12.0), (1.4, 1.4, 24.0))
        create_box_bm(bm_g, ( 34.0, 1.0, 12.0), (1.4, 1.4, 24.0))
        create_box_bm(bm_g, (  0.0, 1.0, 23.8), (70.0, 1.8, 1.8))
        # Wheeled engine cradles underneath the 4 engine stations
        for ex, ey in ((-21.1, -2.9), (-11.9, 5.7), (11.9, 5.7), (21.1, -2.9)):
            create_box_bm(bm_g, (ex, ey, 0.55), (2.9, 4.8, 0.55))
        gobj = make_mesh_obj(f"TeardownHoistGantry_{idx}", bm_g, mats["crane_yellow"], col, parent=jdict["root"], loc=(0, -18.0, 0))
        gantries.append(gobj)

    # Target lock rings + Dashed Cyan CAD Leader Lines for all 8 engines & both 6-pane cockpit windshields
    eng_anchors = [Vector((-21.08, -2.95, 4.35)), Vector((-11.90, 5.68, 3.18)),
                   Vector(( 11.90, 5.68, 3.18)),  Vector(( 21.08, -2.95, 4.35))]
    ck_anchor = Vector((0.0, 28.4, 9.25))

    reticles = []
    leaders = []
    for idx, jdict in enumerate((luf_1, luf_2)):
        jroot = jdict["root"]
        for ei, anc in enumerate(eng_anchors):
            bpy.ops.mesh.primitive_torus_add(major_radius=2.15, minor_radius=0.11, location=(0, 0, 0))
            tor = bpy.context.active_object
            tor.name = f"TargetRing_{idx}_{ei}"
            tor.rotation_euler = (math.pi / 2, 0, 0)
            tor.data.materials.append(mats["texas_amber_sign"])
            link_only_to(tor, col)
            tor.parent = jroot
            tor.location = anc + Vector((0, 2.2, 0))
            reticles.append(tor)

            bm_ld = bmesh.new()
            for d in range(8):
                z0 = (d + 0.15) / 8.0
                z1 = (d + 0.72) / 8.0
                create_box_bm(bm_ld, (0, 0, 0.5 * (z0 + z1)), (0.14, 0.14, z1 - z0))
            ld = make_mesh_obj(f"EngLeader_{idx}_{ei}", bm_ld, mats["cyan_leader"], col, parent=jroot, loc=anc)
            leaders.append((ld, "eng", ei))

        bm_ck = bmesh.new()
        for d in range(7):
            z0 = (d + 0.15) / 7.0
            z1 = (d + 0.72) / 7.0
            create_box_bm(bm_ck, (0, 0, 0.5 * (z0 + z1)), (0.14, 0.14, z1 - z0))
        ld_c = make_mesh_obj(f"GlassLeader_{idx}", bm_ck, mats["cyan_leader"], col, parent=jroot, loc=ck_anchor)
        leaders.append((ld_c, "ck", 0))

    make_3d_text(
        "Banner400M", "$400M PARTS DONOR FLEET", 3.6, 0.24,
        mats["texas_amber_sign"], col, loc=(0.0, -78.0, 31.5), rot_deg=(90, 0, 180)
    )

    return {"luf_1": luf_1, "luf_2": luf_2, "gantries": gantries, "reticles": reticles, "leaders": leaders}


# ---------------------------------------------------------------------------
# Master Multi-Scene Assembly
# ---------------------------------------------------------------------------

def build_master_world_and_scenes(res_w: int, res_h: int):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    engines = {e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items}
    scene.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in engines else "BLENDER_EEVEE"

    scene.render.resolution_x = res_w
    scene.render.resolution_y = res_h
    scene.render.resolution_percentage = 100
    scene.render.fps = 30
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.compression = 8

    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0

    eevee = scene.eevee
    if hasattr(eevee, "taa_render_samples"):
        eevee.taa_render_samples = 1
    if hasattr(eevee, "use_bloom"):
        eevee.use_bloom = True
        eevee.bloom_threshold = 2.2
        eevee.bloom_intensity = 0.05
        eevee.bloom_radius = 4.8
    if hasattr(eevee, "use_gtao"):
        eevee.use_gtao = False
    if hasattr(eevee, "use_ssr"):
        eevee.use_ssr = False
    if hasattr(eevee, "shadow_cube_size"):
        eevee.shadow_cube_size = "512"
    if hasattr(eevee, "shadow_cascade_size"):
        eevee.shadow_cascade_size = "1024"

    world = bpy.data.worlds.new("ColdSpecsDynamicWorld")
    scene.world = world
    world.use_nodes = True
    bg_node = world.node_tree.nodes.get("Background")
    bg_node.inputs["Color"].default_value = hex_rgba("#030509")
    bg_node.inputs["Strength"].default_value = 1.0

    # Shared Material Palette + 2048x1024 UV Aircraft Textures
    mats = {
        "hero_wipe": make_hero_wipe_uv_mat(
            LIV_DIR / "af1_fuselage.png", LIV_DIR / "primer_fuselage.png", LIV_DIR / "qatar_fuselage.png"
        ),
        "af1_fuse": make_uv_tex_mat("Mat_AF1_Fuse", LIV_DIR / "af1_fuselage.png", metallic=0.28, roughness=0.20),
        "af1_eng": make_uv_tex_mat("Mat_AF1_Eng", LIV_DIR / "af1_turbofan.png", metallic=0.45, roughness=0.22),
        "primer_fuse": make_uv_tex_mat("Mat_Primer_Fuse", LIV_DIR / "primer_fuselage.png", metallic=0.22, roughness=0.36),
        "primer_eng": make_uv_tex_mat("Mat_Primer_Eng", LIV_DIR / "primer_turbofan.png", metallic=0.35, roughness=0.32),
        "tso_fuse": make_uv_tex_mat("Mat_TSO_Fuse", LIV_DIR / "transaero_fuselage.png", metallic=0.24, roughness=0.22),
        "tso_mojave_fuse": make_uv_tex_mat("Mat_TSO_MojaveFuse", LIV_DIR / "transaero_mojave_fuselage.png", metallic=0.20, roughness=0.32),
        "tso_eng": make_uv_tex_mat("Mat_TSO_Eng", LIV_DIR / "transaero_turbofan.png", metallic=0.42, roughness=0.24),
        "qatar_fuse": make_uv_tex_mat("Mat_Qatar_Fuse", LIV_DIR / "qatar_fuselage.png", metallic=0.38, roughness=0.19),
        "qatar_eng": make_uv_tex_mat("Mat_Qatar_Eng", LIV_DIR / "qatar_turbofan.png", metallic=0.52, roughness=0.20),
        "dlh1_fuse": make_uv_tex_mat("Mat_DLH1_Fuse", LIV_DIR / "lufthansa_1_fuselage.png", metallic=0.25, roughness=0.20),
        "dlh2_fuse": make_uv_tex_mat("Mat_DLH2_Fuse", LIV_DIR / "lufthansa_2_fuselage.png", metallic=0.25, roughness=0.20),
        "dlh_eng": make_uv_tex_mat("Mat_DLH_Eng", LIV_DIR / "lufthansa_turbofan.png", metallic=0.45, roughness=0.22),
        "wings_uv": make_uv_tex_mat("Mat_Wings_UV", ASSET_DIR / "wings.png", metallic=0.45, roughness=0.28),
        "cockpit_uv": make_uv_tex_mat("Mat_Cockpit_UV", ASSET_DIR / "cockpit.png", metallic=0.15, roughness=0.45),
        "gear_uv": make_uv_tex_mat("Mat_Gear_UV", ASSET_DIR / "747-8i_gear_t.png", metallic=0.65, roughness=0.32),
        "tire_uv": make_uv_tex_mat("Mat_Tire_UV", ASSET_DIR / "747-8i_tire1.png", metallic=0.08, roughness=0.72),
        "cockpit_glass": make_solid_mat("Mat_CockpitGlass", "#07182B", metallic=0.90, roughness=0.06, emit_hex="#00B8FF", emit_strength=0.35),
        "silver_foil": make_solid_mat("Mat_MojaveFoil", "#D8DEE6", metallic=0.92, roughness=0.16),
        "dark_metal": make_solid_mat("Mat_DarkMetal", "#1A222D", metallic=0.72, roughness=0.32),
        "light_metal": make_solid_mat("Mat_LightBins", "#BFCAD6", metallic=0.25, roughness=0.38),
        "hull_inner": make_solid_mat("Mat_HullInner", "#1A2432", metallic=0.45, roughness=0.42),
        "rib_frame": make_solid_mat("Mat_RibFrame", "#728AA4", metallic=0.75, roughness=0.26),
        "airline_seat": make_solid_mat("Mat_AirlineSeat", "#1E6AD4", metallic=0.12, roughness=0.42, emit_hex="#1E6AD4", emit_strength=0.28),
        "cut_rim_orange": make_emissive_mat("Mat_CutRimOrange", "#FF5A00", strength=8.5),
        "cut_rim_gold": make_emissive_mat("Mat_CutRimGold", "#FFB82E", strength=7.5),
        "briefing_floor": make_procedural_ground_mat("Mat_BriefingSlate", "#050912", "#0B1322", roughness=0.72, metallic=0.15, noise_scale=0.06),
        "concrete_dark": make_procedural_ground_mat("Mat_EverettConcrete", "#121821", "#1B2432", roughness=0.68, metallic=0.12, noise_scale=0.05),
        "mojave_sand": make_procedural_ground_mat("Mat_MojaveSand", "#9E7850", "#BD9668", roughness=0.92, metallic=0.02, noise_scale=0.035),
        "mojave_tarmac": make_procedural_ground_mat("Mat_MojaveTarmac", "#7E6952", "#967F66", roughness=0.84, metallic=0.04, noise_scale=0.08),
        "mojave_mesa": make_procedural_ground_mat("Mat_MojaveMesa", "#6E4D34", "#8C6648", roughness=0.95, metallic=0.0, noise_scale=0.025),
        "faded_white": make_solid_mat("Mat_FadedWhite", "#D6CFC2", metallic=0.05, roughness=0.80),
        "boneyard_red": make_solid_mat("Mat_BoneyardCoverRed", "#D9261C", metallic=0.12, roughness=0.36, emit_hex="#FF3318", emit_strength=0.65),
        "hangar_floor": make_procedural_ground_mat("Mat_ModHangarEpoxy", "#090E16", "#111A28", roughness=0.68, metallic=0.15, noise_scale=0.07),
        "vvip_tarmac": make_procedural_ground_mat("Mat_VVIPTarmac", "#0A0D14", "#151B26", roughness=0.58, metallic=0.15, noise_scale=0.08),
        "texas_concrete": make_procedural_ground_mat("Mat_TexasConcrete", "#272E38", "#353E4A", roughness=0.76, metallic=0.06, noise_scale=0.06),
        "texas_hangar_steel": make_solid_mat("Mat_TexasHangarSteel", "#222B38", metallic=0.68, roughness=0.36),
        "hangar_door_corrugated": make_solid_mat("Mat_CorrugatedDoor", "#17202B", metallic=0.74, roughness=0.32),
        "hangar_panel": make_solid_mat("Mat_DarkPanel", "#0B1018", metallic=0.65, roughness=0.34),
        "steel_struct": make_solid_mat("Mat_SteelTruss", "#263345", metallic=0.72, roughness=0.34),
        "crane_yellow": make_solid_mat("Mat_IndustrialYellow", "#E8A317", metallic=0.38, roughness=0.30, emit_hex="#FFAA00", emit_strength=0.18),
        "yellow_paint": make_solid_mat("Mat_TaxiYellow", "#E5A812", metallic=0.08, roughness=0.55, emit_hex="#FFAE00", emit_strength=0.25),
        "qatar_maroon_gold": make_solid_mat("Mat_VIPCarpet", "#781430", metallic=0.18, roughness=0.65, emit_hex="#9E1B40", emit_strength=0.2),
        "gold_plush": make_solid_mat("Mat_RoyalGoldLounge", "#E6B444", metallic=0.68, roughness=0.22, emit_hex="#E8A628", emit_strength=0.55),
        "server_dark": make_solid_mat("Mat_MilitaryRack", "#121A26", metallic=0.72, roughness=0.26),
        "led_cyan": make_emissive_mat("Mat_RackLED", "#00FFA8", strength=8.5),
        "cyan_cable": make_emissive_mat("Mat_CyanCable", "#00EAFF", strength=9.5),
        "cyan_leader": make_emissive_mat("Mat_CyanLeader", "#00F0FF", strength=8.0),
        "texas_amber_sign": make_emissive_mat("Mat_TexasSignGlow", "#FF9E1B", strength=7.5),
        "warm_bay_glow": make_emissive_mat("Mat_WarmBayLights", "#FFE0A8", strength=9.0),
        "red_laser": make_emissive_mat("Mat_RedLaser", "#FF1818", strength=14.0),
        "orange_crack": make_emissive_mat("Mat_StressCrack", "#FF6E00", strength=12.5),
        "warn_red": make_emissive_mat("Mat_WarnRed", "#FF1E1E", strength=12.0),
        "moonlit_cloud": make_solid_mat("Mat_MoonlitCloud", "#2B3E58", metallic=0.02, roughness=0.92, emit_hex="#1D2E46", emit_strength=0.35),
        "contrail_glow": make_solid_mat("Mat_Contrail", "#CFE6FF", metallic=0.0, roughness=0.85, emit_hex="#8AB8EB", emit_strength=0.55),
    }

    tmpl_col = bpy.data.collections.new("Templates_Hidden")
    scene.collection.children.link(tmpl_col)
    tmpl_col.hide_render = True
    tmpl_col.hide_viewport = True
    tmpl = import_747_8i_templates(tmpl_col)

    def make_stage_col(nm: str):
        c = bpy.data.collections.new(nm)
        scene.collection.children.link(c)
        return c

    # --- STAGE 1: Briefing Spotlight Lineup (0.0s - 13.7s & Seamless Loop Seam) ---
    c_s1 = make_stage_col("Stage_1_Briefing")
    bpy.ops.mesh.primitive_plane_add(size=600.0, location=(0, 0, -0.02))
    s1_flr = bpy.context.active_object
    s1_flr.name = "S1_Floor"
    s1_flr.data.materials.append(mats["briefing_floor"])
    link_only_to(s1_flr, c_s1)

    bm_s1_lines = bmesh.new()
    for sx in (-88, -44, 0, 44, 88):
        create_box_bm(bm_s1_lines, (sx, -25.0, 0.01), (0.28, 130.0, 0.02))
    for sy in range(-80, 45, 20):
        create_box_bm(bm_s1_lines, (0.0, sy, 0.01), (220.0, 0.18, 0.02))
    make_mesh_obj("S1_RunwayGridLines", bm_s1_lines, mats["cyan_leader"], c_s1)

    s1_hero = spawn_747_8i("S1_CenterHero", tmpl, c_s1, mats, mats["hero_wipe"], mats["af1_eng"], loc=(0.0, 0.0, 0.0))
    s1_rus1 = spawn_747_8i("S1_Rus1", tmpl, c_s1, mats, mats["tso_fuse"], mats["tso_eng"], loc=(-44.0, -34.0, 0.0))
    s1_rus2 = spawn_747_8i("S1_Rus2", tmpl, c_s1, mats, mats["tso_fuse"], mats["tso_eng"], loc=(-86.0, -68.0, 0.0))
    s1_luf1 = spawn_747_8i("S1_Luf1", tmpl, c_s1, mats, mats["dlh1_fuse"], mats["dlh_eng"], loc=( 44.0, -34.0, 0.0))
    s1_luf2 = spawn_747_8i("S1_Luf2", tmpl, c_s1, mats, mats["dlh2_fuse"], mats["dlh_eng"], loc=( 86.0, -68.0, 0.0))

    # Target reticles on S1 Lufthansa engines for the 11.6s "ripped for spare parts" teaser!
    s1_rip_rings = []
    for lj in (s1_luf1, s1_luf2):
        for ex, ey, ez in ((-21.1, -0.8, 4.35), (-11.9, 7.8, 3.18), (11.9, 7.8, 3.18), (21.1, -0.8, 4.35), (0.0, 28.4, 9.2)):
            bpy.ops.mesh.primitive_torus_add(major_radius=2.3, minor_radius=0.14, location=(ex, ey, ez))
            tr = bpy.context.active_object
            tr.rotation_euler = (math.pi / 2, 0, 0)
            tr.data.materials.append(mats["warn_red"])
            link_only_to(tr, c_s1)
            tr.parent = lj["root"]
            s1_rip_rings.append(tr)

    # --- STAGES 2A, 2B, 3, 4A, 4B, 4C, 5 ---
    c_s2a = make_stage_col("Stage_2A_Everett")
    s2a = build_everett_factory_stage(c_s2a, tmpl, mats)

    c_s2b = make_stage_col("Stage_2B_Mojave")
    s2b = build_mojave_boneyard_stage(c_s2b, tmpl, mats)

    c_s3 = make_stage_col("Stage_3_ModHangar")
    s3 = build_usaf_mod_hangar_stage(c_s3, tmpl, mats)

    c_s4a = make_stage_col("Stage_4A_QatarRamp")
    s4a = build_qatar_vvip_ramp_stage(c_s4a, tmpl, mats)

    c_s4b = make_stage_col("Stage_4B_Airborne")
    s4b = build_airborne_flight_stage(c_s4b, tmpl, mats)

    c_s4c = make_stage_col("Stage_4C_TexasHangar")
    s4c = build_texas_hangar_stage(c_s4c, tmpl, mats)

    c_s5 = make_stage_col("Stage_5_Lufthansa")
    s5 = build_lufthansa_teardown_stage(c_s5, tmpl, mats)

    # --- Master Tracking 3-Point Studio / Sun Lighting Rig ---
    rig_root = bpy.data.objects.new("MasterLightRig", None)
    scene.collection.objects.link(rig_root)

    def make_area_light(nm, loc, rot_deg, sx, sy, hex_c, energy, shadow=False, spec=1.0):
        ld = bpy.data.lights.new(name=nm, type="AREA")
        ld.shape = "RECTANGLE"
        ld.size = sx
        ld.size_y = sy
        ld.color = hex_rgba(hex_c)[:3]
        ld.energy = energy
        ld.use_shadow = shadow
        if hasattr(ld, "specular_factor"):
            ld.specular_factor = spec
        lo = bpy.data.objects.new(nm, ld)
        lo.location = loc
        lo.rotation_euler = tuple(math.radians(a) for a in rot_deg)
        scene.collection.objects.link(lo)
        lo.parent = rig_root
        return lo

    key_light = make_area_light("KeyLight", (38.0, 68.0, 52.0), (52.0, 0.0, 148.0), 46.0, 34.0, "#F8FAFF", 95000.0, shadow=True, spec=0.55)
    rim_light = make_area_light("RimLight", (-54.0, -52.0, 30.0), (72.0, 0.0, -42.0), 48.0, 26.0, "#A8D8FF", 84000.0, shadow=False, spec=0.12)
    fill_light = make_area_light("UnderFill", (0.0, 14.0, -5.5), (168.0, 0.0, 180.0), 44.0, 48.0, "#FFC58E", 28000.0, shadow=False, spec=0.12)

    # --- Vertical 1080x1920 Camera (38mm-45mm focal length, Safe Zone y: 380..1320px) ---
    cam_target = bpy.data.objects.new("CamTarget", None)
    scene.collection.objects.link(cam_target)

    cam_data = bpy.data.cameras.new("MainCam")
    cam_data.lens = 42.0
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = 36.0
    cam_data.clip_start = 0.4
    cam_data.clip_end = 1500.0
    cam_data.shift_y = -0.055

    cam_obj = bpy.data.objects.new("MainCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    trk = cam_obj.constraints.new(type="TRACK_TO")
    trk.target = cam_target
    trk.track_axis = "TRACK_NEGATIVE_Z"
    trk.up_axis = "UP_Y"

    stages = {
        "S1": c_s1, "S2A": c_s2a, "S2B": c_s2b, "S3": c_s3,
        "S4A": c_s4a, "S4B": c_s4b, "S4C": c_s4c, "S5": c_s5,
    }

    return {
        "scene": scene,
        "bg_node": bg_node,
        "cam": cam_obj,
        "cam_data": cam_data,
        "cam_target": cam_target,
        "rig_root": rig_root,
        "key_light": key_light,
        "rim_light": rim_light,
        "fill_light": fill_light,
        "mats": mats,
        "stages": stages,
        "s1": {"hero": s1_hero, "rus1": s1_rus1, "rus2": s1_rus2, "luf1": s1_luf1, "luf2": s1_luf2, "rip_rings": s1_rip_rings},
        "s2a": s2a,
        "s2b": s2b,
        "s3": s3,
        "s4a": s4a,
        "s4b": s4b,
        "s4c": s4c,
        "s5": s5,
    }


# ---------------------------------------------------------------------------
# Word-Locked Multi-Scene Choreographer
# ---------------------------------------------------------------------------

def make_animator(ctx: dict, timing: dict):
    end_f = int(timing["end_frame"])  # 2826
    loop_start = end_f - 18           # 2808..2826 whip-pan seamless loop back to Frame 1

    # Exact word-locked frame cues derived from timing.json (30 fps):
    F_S1_PEEL     = 55    # 1.82s: "wasn't built for a president."
    F_S1_RUS      = 124   # 4.12s: "Two of them were built for a Russian airline."
    F_S1_QAT      = 203   # 6.76s: "One was built for a Qatari royal,"
    F_S1_GER      = 282   # 9.40s: "and two more came from Germany,"
    F_S1_RIP      = 349   # 11.64s: "just to be ripped for spare parts."

    F_S2A_START   = 412   # 13.70s: "When the Air Force needed to replace its aging 1990 jumbos,"
    F_S2A_WIND    = 536   # 17.88s: "Boeing's 747 assembly line was winding down."
    F_S2A_SCRATCH = 641   # 21.36s: "Ordering two custom frames from scratch was so expensive,"

    F_S2B_MOJAVE  = 753   # 25.10s: "the Pentagon went bargain hunting in the Mojave Desert."
    F_S2B_BUYING  = 830   # 27.64s: "Buying two unpainted airliners stranded when Russian carrier Transaero..."

    F_S3_START    = 1023  # 34.08s: "On paper, buying finished planes saved money. Inside the hangar,"
    F_S3_NIGHTM   = 1168  # 38.94s: "it triggered an engineering nightmare."
    F_S3_BLOCKED  = 1250  # 41.68s: "Crews couldn't install armored wiring and backup power plants..."
    F_S3_GUT      = 1417  # 47.22s: "They had to gut completed airliners from the inside out."
    F_S3_DOORS    = 1522  # 50.72s: "Cutting giant doors into load-bearing belly frames"
    F_S3_CRACKS   = 1606  # 53.52s: "caused structural cracks,"
    F_S3_WIRING   = 1640  # 54.66s: "wiring reworks,"
    F_S3_DELAYS   = 1694  # 56.46s: "and four years of delays past 2028."

    F_S4A_QATAR   = 1792  # 59.70s: "Too impatient to wait, the U.S. accepted a flying palace..."
    F_S4A_PALACE  = 1870  # 62.32s: "flying palace originally delivered to Qatar's royal fleet"
    F_S4A_RETRO   = 1982  # 66.08s: "and rushed a 10-month military retrofit"
    F_S4A_AIRBORN = 2065  # 68.82s: "to get it airborne as an Interim Air Force One."

    F_S4B_FLIGHT  = 2136  # 71.20s: "Even after flying 15 hours nonstop from China,"
    F_S4B_DEFENSE = 2267  # 75.58s: "rushed security gaps lacked full missile defenses,"

    F_S4C_TEXAS   = 2351  # 78.36s: "forcing it right back into a Texas hangar."
    F_S4C_DOORS   = 2406  # 80.20s: "...into a Texas hangar." (doors slam shut!)

    F_S5_LUF      = 2443  # 81.39s: "And because Boeing shut down 747 production forever,"
    F_S5_400M     = 2566  # 85.54s: "the Pentagon just spent $400 million on two used Lufthansa jets"
    F_S5_STRIP_E  = 2724  # 90.80s: "just to strip their engines" (engines at 91.52s = f2747!)
    F_S5_STRIP_G  = 2756  # 91.86s: "and glass." (glass at 92.10s = f2764!)

    hero_nodes = ctx["mats"]["hero_wipe"].node_tree.nodes
    w_af1 = hero_nodes["WipeAF1_Y"].outputs[0]
    w_qat = hero_nodes["WipeQatar_Y"].outputs[0]
    crack_emit = ctx["mats"]["orange_crack"].node_tree.nodes["EmitStrength"].outputs[0]
    warn_emit = ctx["mats"]["warn_red"].node_tree.nodes["EmitStrength"].outputs[0]

    # Exact Frame-1 hero shot camera parameters (Presidential 747-8I 3/4 nose/forward fuselage)
    f1_cam_loc = Vector((26.5, 52.0, 11.2))
    f1_cam_tgt = Vector((0.0, 14.5, 5.8))
    f1_lens = 42.0

    def set_active_stage(stage_key: str):
        for k, col in ctx["stages"].items():
            hide = (k != stage_key)
            if col.hide_render != hide:
                col.hide_render = hide

    def set_world_and_lights(bg_hex: str, key_hex: str, key_e: float, rim_hex: str, rim_e: float, fill_e: float, rig_loc: Vector):
        ctx["bg_node"].inputs["Color"].default_value = hex_rgba(bg_hex)
        ctx["key_light"].data.color = hex_rgba(key_hex)[:3]
        ctx["key_light"].data.energy = key_e
        ctx["rim_light"].data.color = hex_rgba(rim_hex)[:3]
        ctx["rim_light"].data.energy = rim_e
        ctx["fill_light"].data.energy = fill_e
        ctx["rig_root"].location = rig_loc

    def spin_fans(jet_dict: dict, f: int, speed: float = 0.55):
        ang = (f - 1) * speed
        # Ensure Frame 1 and end_frame match identically when called at f=1
        for fo in jet_dict["fans"]:
            fo.rotation_euler = (0.0, ang, 0.0)

    def apply_scene_state(frame: int):
        # Pixel-for-pixel exact loop guarantee: end_frame evaluates Frame 1!
        f = 1 if frame >= end_f else frame

        # =====================================================================
        # SCENE 1: BRIEFING SPOTLIGHT STAGE (f1 .. f411) & LOOP SEAM (f2808..f2825)
        # =====================================================================
        if f < F_S2A_START or f >= loop_start:
            set_active_stage("S1")
            s1 = ctx["s1"]

            if f < F_S2A_START:
                set_world_and_lights("#030509", "#F7FAFF", 96000.0, "#A2D6FF", 84000.0, 26000.0, Vector((0, -10, 0)))
                spin_fans(s1["hero"], f, 0.52 if f > 1 else 0.0)

                # Livery peel: AF1 -> Primer (f55..f118), then Primer -> Qatar Royal (f203..f262)
                if f == 1:
                    w_af1.default_value = 48.0
                    w_qat.default_value = 48.0
                else:
                    w_af1.default_value = lerp(42.0, -45.0, smootherstep(F_S1_PEEL, F_S1_PEEL + 62, f))
                    w_qat.default_value = lerp(42.0, -45.0, smootherstep(F_S1_QAT, F_S1_QAT + 58, f))

                # Russian Transaero 747-8Is roll forward into left formation at f124 ("Two of them...")
                rus_t = smootherstep(F_S1_RUS - 10, F_S1_RUS + 58, f)
                s1["rus1"]["root"].location = (-44.0, lerp(-88.0, -30.0, rus_t), 0.0)
                s1["rus2"]["root"].location = (-86.0, lerp(-128.0, -64.0, rus_t), 0.0)
                s1["rus1"]["root"].hide_render = (f < F_S1_RUS - 12)
                s1["rus2"]["root"].hide_render = (f < F_S1_RUS - 12)

                # German Lufthansa 747-8Is roll forward into right formation at f282 ("and two more came from Germany")
                ger_t = smootherstep(F_S1_GER - 10, F_S1_GER + 55, f)
                s1["luf1"]["root"].location = (44.0, lerp(-88.0, -30.0, ger_t), 0.0)
                s1["luf2"]["root"].location = (86.0, lerp(-128.0, -64.0, ger_t), 0.0)
                s1["luf1"]["root"].hide_render = (f < F_S1_GER - 12)
                s1["luf2"]["root"].hide_render = (f < F_S1_GER - 12)

                # "just to be ripped for spare parts" (f349): pulsing red target rings on Lufthansa engines & windshields!
                show_rip = (f >= F_S1_RIP - 4)
                warn_emit.default_value = 15.0 if ((f // 4) % 2 == 0) else 3.5
                for tr in s1["rip_rings"]:
                    tr.hide_render = not show_rip

                # Dynamic Scene 1 Camera: Hero AF1 -> Pullback for Russian -> Center Qatar -> Right Germany
                t_wide = smootherstep(45, 175, f)
                loc_a = lerp_vec(f1_cam_loc, Vector((-18.0, 125.0, 44.0)), t_wide)
                tgt_a = lerp_vec(f1_cam_tgt, Vector((-22.0, -24.0, 5.5)), t_wide)

                t_qat_cam = smootherstep(F_S1_QAT - 12, F_S1_QAT + 45, f)
                loc_b = lerp_vec(loc_a, Vector((0.0, 146.0, 56.0)), t_qat_cam)
                tgt_b = lerp_vec(tgt_a, Vector((0.0, -28.0, 5.5)), t_qat_cam)

                t_ger_cam = smootherstep(F_S1_GER - 8, F_S1_RIP + 25, f)
                cam_loc = lerp_vec(loc_b, Vector((26.0, 136.0, 48.0)), t_ger_cam)
                cam_tgt = lerp_vec(tgt_b, Vector((28.0, -30.0, 6.0)), t_ger_cam)
                lens = lerp(f1_lens, 39.0, t_wide)
            else:
                # Final 18-frame whip-pan loop reset (f2808 -> f2826 == Frame 1!)
                lt = smootherstep(loop_start, end_f, f)
                set_world_and_lights("#030509", "#F7FAFF", 96000.0, "#A2D6FF", 84000.0, 26000.0, lerp_vec(Vector((0, -10, 0)), Vector((0, -10, 0)), lt))
                w_af1.default_value = lerp(-45.0, 48.0, lt)
                w_qat.default_value = 48.0
                for k_hide in ("rus1", "rus2", "luf1", "luf2"):
                    s1[k_hide]["root"].hide_render = True
                for tr in s1["rip_rings"]:
                    tr.hide_render = True
                for fo in s1["hero"]["fans"]:
                    fo.rotation_euler = (0.0, 0.0, 0.0)
                cam_loc = lerp_vec(Vector((68.0, 74.0, 22.0)), f1_cam_loc, lt)
                cam_tgt = lerp_vec(Vector((12.0, 18.0, 6.5)), f1_cam_tgt, lt)
                lens = lerp(38.5, f1_lens, lt) - math.sin(math.pi * lt) * 3.5

            ctx["cam"].location = cam_loc
            ctx["cam_target"].location = cam_tgt
            ctx["cam_data"].lens = lens
            return

        # =====================================================================
        # SCENE 2A: BOEING EVERETT FACTORY ASSEMBLY LINE (f412 .. f752)
        # =====================================================================
        if f < F_S2B_MOJAVE:
            set_active_stage("S2A")
            s2a = ctx["s2a"]
            shut_t = smootherstep(F_S2A_WIND - 10, F_S2A_WIND + 85, f)
            set_world_and_lights("#060A12", "#DCEEFF", lerp(92000.0, 38000.0, shut_t), "#6CA8E0", 62000.0, 22000.0, Vector((0, 0, 0)))

            # Aging 1990 AF1 jumbo rolls out past camera (f412..f535)
            old_t = smootherstep(F_S2A_START, F_S2A_WIND + 10, f)
            s2a["old_af1"]["root"].location = (lerp(-14.0, -52.0, old_t), lerp(24.0, 82.0, old_t), 0.0)
            s2a["old_af1"]["root"].hide_render = (f > F_S2A_WIND + 20)

            # Assembly line primer 747-8I rolls forward slowly and decelerates to a dead stop at "winding down"!
            move_p = smootherstep(F_S2A_START, F_S2A_WIND + 55, f)
            s2a["line_jet"]["root"].location = (0.0, lerp(-22.0, 2.0, move_p), 0.0)
            s2a["cranes"][0].location = (0.0, lerp(-28.0, -12.0, move_p), 0.0)
            s2a["cranes"][1].location = (0.0, lerp(10.0, 24.0, move_p), 0.0)

            # Factory bay lights shut off row-by-row from back to front during "winding down"!
            for li, (_, emit_sock) in enumerate(s2a["bay_lights"]):
                off_f = F_S2A_WIND + li * 16
                emit_sock.default_value = lerp(9.5, 0.25, smootherstep(off_f, off_f + 14, f))

            # "Ordering two custom frames from scratch was so expensive" (f641..f752)
            show_scratch = (f >= F_S2A_SCRATCH - 8)
            pulse_s = 0.5 + 0.5 * math.sin(2.0 * math.pi * (f - F_S2A_SCRATCH) / 10.0)
            s2a["wire_emit"].default_value = lerp(4.0, 13.5, pulse_s)
            for wf_o in s2a["custom_frames"]:
                wf_o.hide_render = not show_scratch

            # Factory blast doors begin closing at f705..f752
            d_close = smootherstep(702, F_S2B_MOJAVE - 2, f)
            for dobj, sgn in s2a["doors"]:
                dobj.location = (sgn * lerp(68.0, 24.1, d_close), 66.0, 0.0)

            t_cam1 = smootherstep(F_S2A_START, F_S2A_WIND + 30, f)
            loc1 = lerp_vec(Vector((24.0, 88.0, 15.5)), Vector((28.0, 78.0, 20.5)), t_cam1)
            tgt1 = lerp_vec(Vector((-6.0, 12.0, 6.5)), Vector((0.0, -4.0, 8.5)), t_cam1)

            t_cam2 = smootherstep(F_S2A_SCRATCH - 15, F_S2B_MOJAVE - 8, f)
            ctx["cam"].location = lerp_vec(loc1, Vector((0.0, 118.0, 25.0)), t_cam2)
            ctx["cam_target"].location = lerp_vec(tgt1, Vector((0.0, -8.0, 9.0)), t_cam2)
            ctx["cam_data"].lens = lerp(41.0, 38.5, t_cam2)
            return

        # =====================================================================
        # SCENE 2B: MOJAVE DESERT BONEYARD — DAYLIGHT DESERT! (f753 .. f1022)
        # =====================================================================
        if f < F_S3_START:
            set_active_stage("S2B")
            s2b = ctx["s2b"]
            # Warm golden Mojave desert sun & dusty amber horizon!
            set_world_and_lights("#3A2A1C", "#FFF0D4", 155000.0, "#FFB86C", 92000.0, 48000.0, Vector((0, 0, 0)))

            # Pentagon acquisition brackets snap on right at "Buying two unpainted airliners" (f830)!
            show_acq = (f >= F_S2B_BUYING + 12)
            for ab in s2b["acq_brackets"]:
                ab.hide_render = not show_acq

            # Sweeping aerial descent over Mojave boneyard & desert mesas -> low push onto stranded Transaero 747-8I
            t_desc = smootherstep(F_S2B_MOJAVE, F_S2B_BUYING + 25, f)
            loc_a = lerp_vec(Vector((-62.0, 138.0, 56.0)), Vector((-48.0, 82.0, 22.0)), t_desc)
            tgt_a = lerp_vec(Vector((0.0, -18.0, 6.0)), Vector((-8.0, -4.0, 6.2)), t_desc)

            t_push = smootherstep(F_S2B_BUYING + 25, F_S3_START - 6, f)
            ctx["cam"].location = lerp_vec(loc_a, Vector((-46.0, 56.0, 12.5)), t_push)
            ctx["cam_target"].location = lerp_vec(tgt_a, Vector((-22.0, 4.0, 6.0)), t_push)
            ctx["cam_data"].lens = lerp(39.0, 42.5, t_push)
            return

        # =====================================================================
        # SCENE 3: USAF MODIFICATION HANGAR — WORD-LOCKED GUTTING & CRACKS (f1023 .. f1791)
        # =====================================================================
        if f < F_S4A_QATAR:
            set_active_stage("S3")
            s3 = ctx["s3"]
            belly_t = smootherstep(F_S3_DOORS - 24, F_S3_DOORS + 16, f) * (1.0 - smootherstep(F_S3_DELAYS - 12, F_S3_DELAYS + 20, f))
            set_world_and_lights("#04070D", "#EEF6FF", 82000.0, "#8AC8FF", 68000.0, lerp(24000.0, 52000.0, belly_t), Vector((0, 0, 0)))

            # Roll onto jacks (f1023..f1125)
            roll_in = smootherstep(F_S3_START, F_S3_START + 95, f)
            s3["jet"]["root"].location = (0.0, lerp(-28.0, 0.0, roll_in), lerp(0.0, 0.85, smootherstep(F_S3_START + 65, F_S3_START + 115, f)))

            # Upper fuselage crown unlatches & lifts open right at "triggered an engineering nightmare" (f1168)!
            crown_open = smootherstep(F_S3_NIGHTM - 4, F_S3_NIGHTM + 52, f)
            crown = s3["jet"]["crown"]
            if crown_open <= 0.001:
                crown.hide_render = False
                crown.location = (0.0, 0.0, 0.0)
                crown.rotation_euler = (0.0, 0.0, 0.0)
            elif crown_open < 0.98:
                crown.hide_render = False
                crown.location = (5.5 * crown_open, 0.0, 14.5 * (crown_open ** 1.25))
                crown.rotation_euler = (0.0, 0.42 * crown_open, 0.0)
            else:
                crown.hide_render = True

            s3["ribs"].hide_render = (crown_open < 0.02)

            # Backup power-plant pods descend and bounce against blocked commercial cabin (f1250..f1400)!
            if F_S3_BLOCKED <= f < F_S3_GUT + 5:
                s3["power_pods"].hide_render = False
                desc_t = smootherstep(F_S3_BLOCKED + 5, F_S3_BLOCKED + 55, f)
                retract_t = smootherstep(F_S3_GUT - 35, F_S3_GUT, f)
                z_pod = lerp(14.5, 8.15, desc_t) + 6.5 * retract_t
                s3["power_pods"].location = (0.0, 0.0, z_pod)
                hit_flash = (F_S3_BLOCKED + 48 <= f <= F_S3_GUT - 25) and ((f // 4) % 2 == 0)
                s3["block_warn"].hide_render = not hit_flash
            else:
                s3["power_pods"].hide_render = True
                s3["block_warn"].hide_render = True

            # WORD-LOCKED AT f1417 (47.22s "They had to gut completed airliners from the inside out"):
            # All 6 commercial seat + bin clusters rip upward & outward sequentially!
            for idx, (sc_obj, _) in enumerate(s3["seats"]):
                if crown_open < 0.02:
                    sc_obj.hide_render = True
                else:
                    gut_t = smootherstep(F_S3_GUT + idx * 9, F_S3_GUT + 54 + idx * 9, f)
                    if gut_t >= 0.99:
                        sc_obj.hide_render = True
                    else:
                        sc_obj.hide_render = False
                        sgn = -1.0 if idx % 2 == 0 else 1.0
                        sc_obj.location = (sgn * 4.8 * gut_t, 0.0, 19.5 * (gut_t ** 1.3))
                        sc_obj.rotation_euler = (0.28 * gut_t, sgn * 0.52 * gut_t, 0.0)

            # WORD-LOCKED AT f1522 (50.72s "Cutting giant doors into load-bearing belly frames"):
            show_doors = (f >= F_S3_DOORS - 4)
            laser_t = smootherstep(F_S3_DOORS, F_S3_DOORS + 48, f)
            for lobj in s3["lasers"]:
                lobj.hide_render = not show_doors
                lobj.data.bevel_factor_end = laser_t

            slab_drop = smootherstep(F_S3_DOORS + 42, F_S3_DOORS + 82, f)
            for dp, base_l in s3["doors"]:
                if not show_doors or slab_drop >= 0.98:
                    dp.hide_render = True
                else:
                    dp.hide_render = False
                    dp.location = base_l + Vector((0.0, 0.0, -3.3 * (slab_drop ** 1.5)))

            # WORD-LOCKED AT f1606 (53.52s "caused structural cracks"):
            show_cracks = (f >= F_S3_CRACKS - 3)
            crack_t = smootherstep(F_S3_CRACKS, F_S3_CRACKS + 32, f)
            crack_emit.default_value = lerp(8.5, 22.0, 0.5 + 0.5 * math.sin(2.0 * math.pi * (f - F_S3_CRACKS) / 8.0))
            for co in s3["cracks"]:
                co.hide_render = not show_cracks
                co.data.bevel_factor_end = crack_t

            # WORD-LOCKED AT f1640 (54.66s "wiring reworks"):
            show_cables = (f >= F_S3_WIRING - 4)
            cable_t = smootherstep(F_S3_WIRING, F_S3_WIRING + 46, f)
            for cbo in s3["cables"]:
                cbo.hide_render = not show_cables
                cbo.data.bevel_factor_end = cable_t

            # WORD-LOCKED AT f1694 (56.46s "and four years of delays past 2028"):
            s3["delay_sign"].hide_render = not (f >= F_S3_DELAYS)
            warn_emit.default_value = 15.0 if ((f // 5) % 2 == 0) else 4.0

            # Multi-angle Hangar Camera: Roll-in -> High Cutaway -> Dive into Belly Pit -> Pullback to 2028 Delay Banner
            c0_loc, c0_tgt = Vector((-32.0, 56.0, 14.5)), Vector((0.0, 2.0, 6.2))
            c1_loc, c1_tgt = Vector((-32.0, 42.0, 22.5)), Vector((0.0, 2.5, 6.8))
            c2_loc, c2_tgt = Vector((-20.5, 36.0, 2.25)), Vector((0.0, 7.5, 4.5))
            c3_loc, c3_tgt = Vector(( 21.0, 34.0, 2.45)), Vector((0.0, 5.5, 4.5))
            c4_loc, c4_tgt = Vector((-34.0, 52.0, 20.5)), Vector((0.0, 2.0, 7.8))

            ta = smootherstep(F_S3_NIGHTM - 18, F_S3_NIGHTM + 35, f)
            la, ga = lerp_vec(c0_loc, c1_loc, ta), lerp_vec(c0_tgt, c1_tgt, ta)

            tb = smootherstep(F_S3_DOORS - 24, F_S3_DOORS + 14, f)
            lb, gb = lerp_vec(la, c2_loc, tb), lerp_vec(ga, c2_tgt, tb)

            tc = smootherstep(F_S3_CRACKS - 8, F_S3_WIRING + 35, f)
            lc, gc = lerp_vec(lb, c3_loc, tc), lerp_vec(gb, c3_tgt, tc)

            td = smootherstep(F_S3_DELAYS - 12, F_S3_DELAYS + 32, f)
            ctx["cam"].location = lerp_vec(lc, c4_loc, td)
            ctx["cam_target"].location = lerp_vec(gc, c4_tgt, td)
            ctx["cam_data"].lens = lerp(41.5, 39.0, tb)
            return

        # =====================================================================
        # SCENE 4A: QATAR ROYAL VVIP APRON -> 10-MONTH MILITARY RETROFIT (f1792 .. f2135)
        # =====================================================================
        if f < F_S4B_FLIGHT:
            set_active_stage("S4A")
            s4a = ctx["s4a"]
            set_world_and_lights("#060810", "#FFF6E6", 102000.0, "#FFD488", 78000.0, 30000.0, Vector((0, 0, 0)))

            # Taxi in (f1792..f1860), hold for palace->military swap, then accelerate down runway at "get it airborne" (f2075..f2135)!
            taxi_in = smootherstep(F_S4A_QATAR, F_S4A_PALACE - 8, f)
            takeoff_roll = smootherstep(F_S4A_AIRBORN + 12, F_S4B_FLIGHT, f) ** 2.0
            jet_y = lerp(-24.0, 0.0, taxi_in) + 68.0 * takeoff_roll
            jet_pitch = -math.radians(5.5) * smootherstep(F_S4B_FLIGHT - 25, F_S4B_FLIGHT, f)
            s4a["jet"]["root"].location = (0.0, jet_y, 3.2 * smootherstep(F_S4B_FLIGHT - 22, F_S4B_FLIGHT, f))
            s4a["jet"]["root"].rotation_euler = (jet_pitch, 0.0, 0.0)
            spin_fans(s4a["jet"], f, 0.72)

            # Crown opens at "flying palace" (f1870) AND snaps shut right at "get it airborne" (f2065)!
            q_open = smootherstep(F_S4A_PALACE - 6, F_S4A_PALACE + 36, f) * (1.0 - smootherstep(F_S4A_AIRBORN - 14, F_S4A_AIRBORN + 14, f))
            qcrown = s4a["jet"]["crown"]
            if q_open <= 0.002:
                qcrown.hide_render = False
                qcrown.location = (0.0, 0.0, 0.0)
                qcrown.rotation_euler = (0.0, 0.0, 0.0)
            else:
                qcrown.hide_render = False
                qcrown.location = (4.2 * q_open, 0.0, 10.5 * q_open)
                qcrown.rotation_euler = (0.0, 0.32 * q_open, 0.0)

            s4a["ribs"].hide_render = (q_open < 0.02)

            # WORD-LOCKED AT f1982 (66.08s "rushed a 10-month military retrofit"):
            # Royal gold lounge ejects while dark military server racks + SATCOM slam in!
            swap_t = smootherstep(F_S4A_RETRO - 4, F_S4A_RETRO + 44, f)
            if q_open > 0.02 and swap_t < 0.98:
                s4a["lounge"].hide_render = False
                s4a["lounge"].location = (-6.5 * swap_t, 0.0, 12.0 * (swap_t ** 1.3))
            else:
                s4a["lounge"].hide_render = True

            show_rk = (swap_t > 0.03)
            s4a["racks"].hide_render = not show_rk
            s4a["leds"].hide_render = not (show_rk and q_open > 0.02)
            if show_rk:
                s4a["racks"].location = (0.0, 0.0, lerp(9.5, 0.0, swap_t))

            t_c1 = smootherstep(F_S4A_PALACE - 12, F_S4A_PALACE + 30, f)
            loc_1 = lerp_vec(Vector((-38.0, 56.0, 15.0)), Vector((-33.0, 42.0, 22.5)), t_c1)
            tgt_1 = lerp_vec(Vector((0.0, -2.0, 6.0)), Vector((0.0, 2.0, 6.5)), t_c1)

            t_c2 = smootherstep(F_S4A_AIRBORN - 10, F_S4B_FLIGHT, f)
            ctx["cam"].location = lerp_vec(loc_1, Vector((-36.0, 64.0, 12.0)), t_c2)
            ctx["cam_target"].location = lerp_vec(tgt_1, Vector((0.0, jet_y * 0.65 + 4.0, 6.5)), t_c2)
            ctx["cam_data"].lens = 41.0
            return

        # =====================================================================
        # SCENE 4B: 35,000 FT NIGHT FLIGHT FROM CHINA -> MISSING MISSILE DEFENSES (f2136 .. f2350)
        # =====================================================================
        if f < F_S4C_TEXAS:
            set_active_stage("S4B")
            s4b = ctx["s4b"]
            set_world_and_lights("#050D1E", "#C8E4FF", 105000.0, "#5CA8FF", 95000.0, 34000.0, Vector((0, 0, 18.0)))

            spin_fans(s4b["jet"], f, 0.95)
            # Gentle aerodynamic cruise bank + fast-scrolling cloud deck beneath (-Y)!
            rel_f = f - F_S4B_FLIGHT
            bank = math.radians(6.5 * math.sin(rel_f * 0.035))
            bob = 0.65 * math.sin(rel_f * 0.05)
            s4b["jet"]["root"].location = (0.0, 0.0, 18.0 + bob)
            s4b["jet"]["root"].rotation_euler = (math.radians(-2.2), bank, 0.0)
            s4b["clouds"].location = (0.0, -1.85 * rel_f, 0.0)

            # WORD-LOCKED AT f2267 (75.58s "rushed security gaps lacked full missile defenses"):
            show_def = (f >= F_S4B_DEFENSE - 4)
            flash = ((f // 4) % 2 == 0)
            warn_emit.default_value = 18.0 if flash else 3.0
            for wo in s4b["warn_objs"]:
                wo.hide_render = not show_def

            # Air-to-Air Cruise Shot -> Swoop Underneath Airborne Belly to Expose Missing Missile Defenses!
            t_under = smootherstep(F_S4B_DEFENSE - 18, F_S4B_DEFENSE + 24, f)
            loc_cruise = Vector((-38.0, 52.0, 26.5))
            tgt_cruise = Vector((0.0, 2.0, 18.2))
            loc_belly = Vector((-28.0, 46.0, 11.5))
            tgt_belly = Vector((0.0, 0.0, 18.0))

            ctx["cam"].location = lerp_vec(loc_cruise, loc_belly, t_under)
            ctx["cam_target"].location = lerp_vec(tgt_cruise, tgt_belly, t_under)
            ctx["cam_data"].lens = lerp(42.0, 39.0, t_under)
            return

        # =====================================================================
        # SCENE 4C: TEXAS MODIFICATION HANGAR ARRIVAL & DOOR SLAM! (f2351 .. f2442)
        # =====================================================================
        if f < F_S5_LUF:
            set_active_stage("S4C")
            s4c = ctx["s4c"]
            # Warm Texas dusk/amber sky & crisp apron floodlights
            set_world_and_lights("#121622", "#FFF2DC", 112000.0, "#FFAE52", 78000.0, 32000.0, Vector((0, 0, 0)))

            spin_fans(s4c["jet"], f, 0.55)
            # Jet actively taxis 78 meters forward (+Y: -36m -> +46m) RIGHT INTO THE TEXAS HANGAR BAY!
            taxi_t = smootherstep(F_S4C_TEXAS, F_S4C_DOORS + 18, f)
            s4c["jet"]["root"].location = (0.0, lerp(-34.0, 52.0, taxi_t), 0.0)

            # Giant corrugated steel hangar doors roll shut right on "Texas hangar" (f2404 -> f2438)!
            door_t = smootherstep(F_S4C_DOORS - 4, F_S5_LUF - 5, f)
            for dobj, sgn in s4c["doors"]:
                dobj.location = (sgn * lerp(65.0, 22.1, door_t), 16.9, 0.0)

            # Dramatic apron camera looking straight at "TEXAS MODIFICATION HANGAR" as 747-8I taxis inside!
            t_cam = smootherstep(F_S4C_TEXAS, F_S5_LUF - 4, f)
            ctx["cam"].location = lerp_vec(Vector((-26.0, -92.0, 15.5)), Vector((-12.0, -76.0, 16.5)), t_cam)
            ctx["cam_target"].location = lerp_vec(Vector((0.0, 8.0, 11.5)), Vector((0.0, 18.0, 14.5)), t_cam)
            ctx["cam_data"].lens = 38.5
            return

        # =====================================================================
        # SCENE 5: LUFTHANSA TEARDOWN BAY — WORD-LOCKED ENGINE & GLASS STRIP (f2443 .. f2807)
        # =====================================================================
        set_active_stage("S5")
        s5 = ctx["s5"]
        set_world_and_lights("#04070E", "#F5F9FF", 104000.0, "#88CCFF", 88000.0, 30000.0, Vector((0, -8, 0)))

        # Yellow teardown gantries roll into position over wings during "$400 million on two used Lufthansa jets" (f2566..f2685)
        gantry_t = smootherstep(F_S5_400M, F_S5_400M + 110, f)
        for gobj in s5["gantries"]:
            gobj.location = (0.0, lerp(-24.0, 0.0, gantry_t), 0.0)

        # Target lock rings snap onto all 8 INTACT engines during "two used Lufthansa jets" (f2650..f2724)
        show_ret = (F_S5_400M + 75 <= f < F_S5_STRIP_E + 18)
        for tor in s5["reticles"]:
            tor.hide_render = not show_ret
            tor.rotation_euler = (math.pi / 2, 0.08 * (f - F_S5_400M), 0.0)

        # WORD-LOCKED AT f2724..f2762 (90.80s-91.86s "just to strip their engines"):
        # Engines stay 100% bolted to wings until f2724, then all 8 GEnx turbofans hoist cleanly off!
        det_eng = smootherstep(F_S5_STRIP_E, F_S5_STRIP_E + 36, f)
        # WORD-LOCKED AT f2756..f2792 (91.86s-92.44s "and glass."):
        # Both 6-pane cockpit windshields stay 100% sealed until f2756, then lift cleanly off!
        det_ck = smootherstep(F_S5_STRIP_G, F_S5_STRIP_G + 34, f)

        eng_lifts = [12.5, 10.5, 10.5, 12.5]
        ck_lift = 9.5
        for jdict in (s5["luf_1"], s5["luf_2"]):
            for ei, eobj in enumerate(jdict["engines"]):
                eobj.location = (0.0, 3.8 * det_eng, eng_lifts[ei] * det_eng)
            jdict["glass"].location = (0.0, 2.2 * det_ck, ck_lift * det_ck)

        for ld_obj, kind, ei in s5["leaders"]:
            amt = det_eng if kind == "eng" else det_ck
            if amt <= 0.03:
                ld_obj.hide_render = True
            else:
                ld_obj.hide_render = False
                h = (eng_lifts[ei] if kind == "eng" else ck_lift) * amt
                ld_obj.scale = (1.0, 1.0, max(0.2, h))

        # Camera sweeps across both intact Lufthansa 747-8Is -> frames both noses, windshields, and all 8 engines!
        t_sweep = smootherstep(F_S5_LUF, F_S5_400M + 95, f)
        loc_a = lerp_vec(Vector((-32.0, 112.0, 32.0)), Vector((16.0, 108.0, 31.0)), t_sweep)
        tgt_a = lerp_vec(Vector((-4.0, -8.0, 8.5)), Vector((0.0, -8.0, 9.5)), t_sweep)

        t_punch = smootherstep(F_S5_STRIP_E - 18, F_S5_STRIP_G + 20, f)
        ctx["cam"].location = lerp_vec(loc_a, Vector((10.0, 98.0, 29.5)), t_punch)
        ctx["cam_target"].location = lerp_vec(tgt_a, Vector((0.0, -4.0, 11.0)), t_punch)
        ctx["cam_data"].lens = lerp(38.5, 40.0, t_punch)

    return apply_scene_state


# ---------------------------------------------------------------------------
# Safe-Zone Projection Diagnostic & CLI Render Loop
# ---------------------------------------------------------------------------

def report_safe_zone(scene, cam, target_pos: Vector, frame: int):
    bpy.context.view_layer.update()
    ndc = world_to_camera_view(scene, cam, target_pos)
    px_x = ndc.x * scene.render.resolution_x
    px_y = (1.0 - ndc.y) * scene.render.resolution_y
    scale = scene.render.resolution_y / 1920.0
    print(
        f"[SAFE-ZONE] Frame {frame:4d}: target=({px_x:6.1f}, {px_y:6.1f}) "
        f"(1920-equiv y={px_y / scale:6.1f}px | safe zone: 380..1320px)"
    )


def parse_cli():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("timing_json")
    p.add_argument("output_dir")
    p.add_argument("--width", type=int, default=1080)
    p.add_argument("--height", type=int, default=1920)
    p.add_argument("--frames", type=str, default="")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=0)
    return p.parse_args(argv)


def main():
    args = parse_cli()
    timing = json.loads(Path(args.timing_json).resolve().read_text(encoding="utf-8"))
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    t_build = time.time()
    ctx = build_master_world_and_scenes(args.width, args.height)
    animator = make_animator(ctx, timing)
    scene = ctx["scene"]

    end_f = int(timing["end_frame"])
    scene.frame_start = 1
    scene.frame_end = end_f
    print(f"[BUILD] Built 8-stage 747-8I world in {time.time() - t_build:.2f}s (engine={scene.render.engine})")

    if args.frames:
        frame_list = [int(x.strip()) for x in args.frames.split(",") if x.strip()]
    else:
        s_f = args.start if args.start > 0 else 1
        e_f = args.end if args.end > 0 else end_f
        frame_list = list(range(s_f, e_f + 1))

    t0 = time.time()
    total = len(frame_list)
    for idx, f in enumerate(frame_list, 1):
        scene.frame_set(f)
        animator(f)
        if args.frames or f in (1, 360, 660, 880, 1200, 1460, 1590, 1900, 2040, 2290, 2395, 2660, 2780, end_f):
            report_safe_zone(scene, ctx["cam"], ctx["cam_target"].location, f)
        out_file = out_dir / f"frame_{f:04d}.png"
        scene.render.filepath = str(out_file)
        bpy.ops.render.render(write_still=True)
        if idx % 50 == 0 or idx == total or args.frames:
            elapsed = time.time() - t0
            fps_r = idx / max(elapsed, 1e-3)
            rem = (total - idx) / max(fps_r, 1e-4)
            print(f"[RENDER] {idx}/{total} (frame {f}) | {fps_r:.2f} fps | ETA {rem / 60.0:.1f} min", flush=True)


if __name__ == "__main__":
    main()
