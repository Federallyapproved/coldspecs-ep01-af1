#!/usr/bin/env python3
"""
Step 3: High-Contrast 3D Engineering Cutaway Scene in Headless Blender (scene_af1.py)
Compatible with BLENDER_EEVEE (4.0/4.1) and BLENDER_EEVEE_NEXT (4.2+/5.x).

Usage:
  blender -b -P scene_af1.py -- timing.json frames/ [--width 1080 --height 1920] [--frames 1,700,...] [--start S --end E]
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


# ---------------------------------------------------------------------------
# Color & Math Utilities
# ---------------------------------------------------------------------------

def srgb_channel_to_linear(c: float) -> float:
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def hex_to_rgba(hex_str: str, alpha: float = 1.0):
    h = hex_str.lstrip("#")
    r = srgb_channel_to_linear(int(h[0:2], 16) / 255.0)
    g = srgb_channel_to_linear(int(h[2:4], 16) / 255.0)
    b = srgb_channel_to_linear(int(h[4:6], 16) / 255.0)
    return (r, g, b, alpha)


def clamp01(x: float) -> float:
    return 0.0 if x <= 0.0 else (1.0 if x >= 1.0 else x)


def smootherstep(edge0: float, edge1: float, x: float) -> float:
    if abs(edge1 - edge0) < 1e-6:
        return 1.0 if x >= edge1 else 0.0
    t = clamp01((x - edge0) / (edge1 - edge0))
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def lerp_vec(a: Vector, b: Vector, t: float) -> Vector:
    return a + (b - a) * t


def set_principled(bsdf, base_color=None, metallic=None, roughness=None,
                   emission_color=None, emission_strength=None, alpha=None):
    """Blender 4.0 / 4.2+ / 5.x safe Principled BSDF socket setter."""
    inputs = bsdf.inputs
    if base_color is not None and "Base Color" in inputs:
        inputs["Base Color"].default_value = base_color
    if metallic is not None and "Metallic" in inputs:
        inputs["Metallic"].default_value = metallic
    if roughness is not None and "Roughness" in inputs:
        inputs["Roughness"].default_value = roughness
    if emission_color is not None:
        for nm in ("Emission Color", "Emission"):
            if nm in inputs:
                inputs[nm].default_value = emission_color
                break
    if emission_strength is not None and "Emission Strength" in inputs:
        inputs["Emission Strength"].default_value = emission_strength
    if alpha is not None and "Alpha" in inputs:
        inputs["Alpha"].default_value = alpha


# ---------------------------------------------------------------------------
# Material Library (@ColdSpecs / OddFrame High-Contrast CAD Aesthetic)
# ---------------------------------------------------------------------------

def make_solid_mat(name: str, hex_col: str, metallic: float = 0.35, roughness: float = 0.28,
                   emit_hex: str = None, emit_strength: float = 0.0, alpha: float = 1.0):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    set_principled(
        bsdf,
        base_color=hex_to_rgba(hex_col),
        metallic=metallic,
        roughness=roughness,
        emission_color=hex_to_rgba(emit_hex) if emit_hex else (0.0, 0.0, 0.0, 1.0),
        emission_strength=emit_strength,
        alpha=alpha,
    )
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    if alpha < 0.999 and hasattr(mat, "blend_method"):
        mat.blend_method = "BLEND"
    return mat


def make_emissive_mat(name: str, hex_col: str, strength: float = 8.0):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = hex_to_rgba(hex_col)
    em.inputs["Strength"].default_value = strength
    val = nt.nodes.new("ShaderNodeValue")
    val.name = "EmitStrength"
    val.outputs[0].default_value = strength
    nt.links.new(val.outputs[0], em.inputs["Strength"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def generate_blueprint_tile_png(tile_path: Path):
    """Generate a crisp 512x512 tileable #080D16 + faint cyan 4x4 sub-grid PNG for ultra-fast EEVEE shading."""
    import zlib, struct as _st
    sz = 512
    # Base #080D16 in sRGB = (8, 13, 22); Major cyan line = (14, 155, 215); Minor cyan line = (10, 68, 98)
    rows = []
    for y in range(sz):
        row = bytearray([0])  # PNG filter type 0
        maj_y = (y < 4 or y >= sz - 4)
        min_y = (not maj_y) and ((y % 128) < 2 or (y % 128) >= 126)
        for x in range(sz):
            maj_x = (x < 4 or x >= sz - 4)
            min_x = (not maj_x) and ((x % 128) < 2 or (x % 128) >= 126)
            if maj_x or maj_y:
                row.extend((14, 150, 210))
            elif min_x or min_y:
                row.extend((10, 62, 92))
            else:
                row.extend((8, 13, 22))
        rows.append(bytes(row))
    raw_data = b"".join(rows)

    def png_chunk(tag: bytes, data: bytes) -> bytes:
        return _st.pack(">I", len(data)) + tag + data + _st.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = _st.pack(">IIBBBBB", sz, sz, 8, 2, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", ihdr)
        + png_chunk(b"IDAT", zlib.compress(raw_data, 1))
        + png_chunk(b"IEND", b"")
    )
    tile_path.write_bytes(png_bytes)


def make_blueprint_grid_mat():
    """
    #080D16 dark metallic technical blueprint floor with crisp faint cyan 12m + 3m grid lines
    that fade cleanly into #030509 obsidian toward the horizon (fast image-tile + radial fade).
    """
    tile_path = Path("/tmp/coldspecs_blueprint_tile.png")
    generate_blueprint_tile_png(tile_path)
    img = bpy.data.images.load(str(tile_path), check_existing=True)

    mat = bpy.data.materials.new(name="Mat_BlueprintFloor")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    set_principled(bsdf, base_color=hex_to_rgba("#080D16"), metallic=0.20, roughness=0.65)
    for spec_nm in ("Specular IOR Level", "Specular"):
        if spec_nm in bsdf.inputs:
            bsdf.inputs[spec_nm].default_value = 0.06
            break

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    # Plane size is 700m -> Object coords in [-350, +350]; scale by 1/12 so each tile = 12m major / 3m minor!
    mapping.inputs["Scale"].default_value = (1.0 / 12.0, 1.0 / 12.0, 1.0)
    nt.links.new(tex_coord.outputs["Object"], mapping.inputs["Vector"])

    tex_img = nt.nodes.new("ShaderNodeTexImage")
    tex_img.image = img
    tex_img.interpolation = "Linear"
    tex_img.extension = "REPEAT"
    nt.links.new(mapping.outputs["Vector"], tex_img.inputs["Vector"])

    # Radial distance fade using Vector Math LENGTH(Object) -> MapRange(45..250 -> 1..0)
    vec_len = nt.nodes.new("ShaderNodeVectorMath")
    vec_len.operation = "LENGTH"
    nt.links.new(tex_coord.outputs["Object"], vec_len.inputs[0])

    fade_map = nt.nodes.new("ShaderNodeMapRange")
    fade_map.inputs["From Min"].default_value = 45.0
    fade_map.inputs["From Max"].default_value = 250.0
    fade_map.inputs["To Min"].default_value = 0.85
    fade_map.inputs["To Max"].default_value = 0.0
    fade_map.clamp = True
    nt.links.new(vec_len.outputs["Value"], fade_map.inputs["Value"])

    mix_bg = nt.nodes.new("ShaderNodeMix")
    mix_bg.data_type = "RGBA"
    mix_bg.inputs[6].default_value = hex_to_rgba("#030509")
    nt.links.new(fade_map.outputs["Result"], mix_bg.inputs[0])
    nt.links.new(tex_img.outputs["Color"], mix_bg.inputs[7])

    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = 0.92
    nt.links.new(mix_bg.outputs[2], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def make_hero_wipe_livery_mat():
    """
    Animated 3-stage livery shader on Lead 747 (Jet_Qatar):
      Stage A (Frame 1 & Frame end_frame): Iconic Presidential Air Force One Blue & White + Navy/Gold cheatline!
      Stage B (Beat 1 wipe): Peels Presidential paint along local Y with a glowing cyan/amber laser edge
              back to Zinc-Chromate Aerospace Bare Primer (#566B59)!
      Stage C (Qatar reveal): Transitions bare primer into gleaming Royal Metallic Gold (#E0A838) & Ivory crown!
    Controlled cleanly via two Value nodes:
      - 'WipeY'   : Y threshold (starts at -45.0 so entire jet Y > -45 has Presidential livery; sweeps +40 -> -45?
                     Wait: Nose is +36, Tail is -36! If Presidential is shown where Y < WipeY:
                     At Frame 1: WipeY = +45.0 -> ALL Y in [-36, +36] < +45 -> 100% Presidential!
                     During Beat 1 peel (nose to tail): WipeY sweeps from +38.0 down to -42.0 -> peels from Nose (+36) back to Tail (-36)!)
      - 'GoldMix' : 0.0 = Bare Primer behind wipe, 1.0 = Royal Metallic Gold!
    """
    mat = bpy.data.materials.new(name="Mat_HeroWipeLivery")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tex_coord.outputs["Object"], sep.inputs["Vector"])

    wipe_val = nt.nodes.new("ShaderNodeValue")
    wipe_val.name = "WipeY"
    wipe_val.outputs[0].default_value = 45.0

    gold_val = nt.nodes.new("ShaderNodeValue")
    gold_val.name = "GoldMix"
    gold_val.outputs[0].default_value = 0.0

    # Presidential livery based on local Z height:
    #   Z > 6.55 : Glossy White (#F3F7FC)
    #   5.75..6.55 : Deep Presidential Navy/Gold cheatline (#0C2E6B)
    #   Z < 5.75 : Robin's-Egg Presidential Blue (#58ACE8)
    gt_upper = nt.nodes.new("ShaderNodeMath"); gt_upper.operation = "GREATER_THAN"; gt_upper.inputs[1].default_value = 6.55
    gt_lower = nt.nodes.new("ShaderNodeMath"); gt_lower.operation = "GREATER_THAN"; gt_lower.inputs[1].default_value = 5.75
    nt.links.new(sep.outputs["Z"], gt_upper.inputs[0])
    nt.links.new(sep.outputs["Z"], gt_lower.inputs[0])

    mix_blue_navy = nt.nodes.new("ShaderNodeMix")
    mix_blue_navy.data_type = "RGBA"
    mix_blue_navy.inputs[6].default_value = hex_to_rgba("#58ACE8")  # Robin's-egg blue belly
    mix_blue_navy.inputs[7].default_value = hex_to_rgba("#0A2B63")  # Navy cheatline
    nt.links.new(gt_lower.outputs[0], mix_blue_navy.inputs[0])

    mix_pres = nt.nodes.new("ShaderNodeMix")
    mix_pres.data_type = "RGBA"
    mix_pres.inputs[7].default_value = hex_to_rgba("#F2F6FC")       # Glossy white upper fuselage
    nt.links.new(gt_upper.outputs[0], mix_pres.inputs[0])
    nt.links.new(mix_blue_navy.outputs[2], mix_pres.inputs[6])

    # Bare Primer vs Royal Metallic Gold (with royal gold belly/stripe + pearl gold crown)
    gt_qatar = nt.nodes.new("ShaderNodeMath"); gt_qatar.operation = "GREATER_THAN"; gt_qatar.inputs[1].default_value = 6.90
    nt.links.new(sep.outputs["Z"], gt_qatar.inputs[0])

    mix_qatar_two_tone = nt.nodes.new("ShaderNodeMix")
    mix_qatar_two_tone.data_type = "RGBA"
    mix_qatar_two_tone.inputs[6].default_value = hex_to_rgba("#D89B28")  # Rich Metallic Royal Gold
    mix_qatar_two_tone.inputs[7].default_value = hex_to_rgba("#F2D078")  # Champagne Gold upper deck
    nt.links.new(gt_qatar.outputs[0], mix_qatar_two_tone.inputs[0])

    mix_primer_gold = nt.nodes.new("ShaderNodeMix")
    mix_primer_gold.data_type = "RGBA"
    mix_primer_gold.inputs[6].default_value = hex_to_rgba("#5A6E5C")     # Zinc-chromate bare primer
    nt.links.new(gold_val.outputs[0], mix_primer_gold.inputs[0])
    nt.links.new(mix_qatar_two_tone.outputs[2], mix_primer_gold.inputs[7])

    # Presidential mask: 1.0 where Object.Y < WipeY (smooth 0.5m transition)
    sub_y = nt.nodes.new("ShaderNodeMath"); sub_y.operation = "SUBTRACT"
    nt.links.new(wipe_val.outputs[0], sub_y.inputs[0])
    nt.links.new(sep.outputs["Y"], sub_y.inputs[1])

    pres_mask = nt.nodes.new("ShaderNodeMapRange")
    pres_mask.inputs["From Min"].default_value = -0.35
    pres_mask.inputs["From Max"].default_value = 0.35
    pres_mask.inputs["To Min"].default_value = 0.0
    pres_mask.inputs["To Max"].default_value = 1.0
    pres_mask.clamp = True
    nt.links.new(sub_y.outputs[0], pres_mask.inputs["Value"])

    final_col = nt.nodes.new("ShaderNodeMix")
    final_col.data_type = "RGBA"
    nt.links.new(pres_mask.outputs["Result"], final_col.inputs[0])
    nt.links.new(mix_primer_gold.outputs[2], final_col.inputs[6])
    nt.links.new(mix_pres.outputs[2], final_col.inputs[7])

    # Metallic & Roughness adapt cleanly across Presidential -> Primer -> Metallic Gold
    primer_gold_met = nt.nodes.new("ShaderNodeMapRange")
    primer_gold_met.inputs["To Min"].default_value = 0.18
    primer_gold_met.inputs["To Max"].default_value = 0.88
    nt.links.new(gold_val.outputs[0], primer_gold_met.inputs["Value"])

    final_met = nt.nodes.new("ShaderNodeMix")
    final_met.data_type = "FLOAT"
    final_met.inputs[3].default_value = 0.25  # Presidential paint metallic
    nt.links.new(pres_mask.outputs["Result"], final_met.inputs[0])
    nt.links.new(primer_gold_met.outputs["Result"], final_met.inputs[2])

    # Glowing laser peel line right along |WipeY - Y| < 0.55m!
    abs_edge = nt.nodes.new("ShaderNodeMath"); abs_edge.operation = "ABSOLUTE"
    nt.links.new(sub_y.outputs[0], abs_edge.inputs[0])
    edge_glow = nt.nodes.new("ShaderNodeMapRange")
    edge_glow.inputs["From Min"].default_value = 0.0
    edge_glow.inputs["From Max"].default_value = 0.65
    edge_glow.inputs["To Min"].default_value = 7.5
    edge_glow.inputs["To Max"].default_value = 0.0
    edge_glow.clamp = True
    nt.links.new(abs_edge.outputs[0], edge_glow.inputs["Value"])

    nt.links.new(final_col.outputs[2], bsdf.inputs["Base Color"])
    nt.links.new(final_met.outputs[0], bsdf.inputs["Metallic"])
    bsdf.inputs["Roughness"].default_value = 0.21

    for nm in ("Emission Color", "Emission"):
        if nm in bsdf.inputs:
            bsdf.inputs[nm].default_value = hex_to_rgba("#00E5FF")
            break
    if "Emission Strength" in bsdf.inputs:
        nt.links.new(edge_glow.outputs["Result"], bsdf.inputs["Emission Strength"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_two_tone_livery(name: str, upper_hex: str, stripe_hex: str, lower_hex: str,
                         metallic: float = 0.45, roughness: float = 0.24):
    """Crisp two-tone + cheatline airline livery along local Z height."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tex_coord.outputs["Object"], sep.inputs["Vector"])

    gt_u = nt.nodes.new("ShaderNodeMath"); gt_u.operation = "GREATER_THAN"; gt_u.inputs[1].default_value = 6.45
    gt_l = nt.nodes.new("ShaderNodeMath"); gt_l.operation = "GREATER_THAN"; gt_l.inputs[1].default_value = 5.55
    nt.links.new(sep.outputs["Z"], gt_u.inputs[0])
    nt.links.new(sep.outputs["Z"], gt_l.inputs[0])

    m1 = nt.nodes.new("ShaderNodeMix"); m1.data_type = "RGBA"
    m1.inputs[6].default_value = hex_to_rgba(lower_hex)
    m1.inputs[7].default_value = hex_to_rgba(stripe_hex)
    nt.links.new(gt_l.outputs[0], m1.inputs[0])

    m2 = nt.nodes.new("ShaderNodeMix"); m2.data_type = "RGBA"
    m2.inputs[7].default_value = hex_to_rgba(upper_hex)
    nt.links.new(gt_u.outputs[0], m2.inputs[0])
    nt.links.new(m1.outputs[2], m2.inputs[6])

    set_principled(bsdf, metallic=metallic, roughness=roughness)
    nt.links.new(m2.outputs[2], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


# ---------------------------------------------------------------------------
# Procedural 747 Fallback & Internal Engineering Sub-Assemblies
# ---------------------------------------------------------------------------

def import_or_build_747_template(obj_path: Path):
    """
    Import GPL-2.0 747.obj and consolidate 181 sub-objects into 7 clean, manifold-ready template meshes:
      hull_mesh, wings_gear_mesh, tail_mesh, cockpit_mesh, eng_meshes[0..3]
    Includes full procedural 747-8 fallback if 747.obj is missing or fails to import.
    """
    if obj_path.exists():
        bpy.ops.wm.obj_import(filepath=str(obj_path))
        imported = list(bpy.context.selected_objects)
        if len(imported) >= 10:
            return consolidate_imported_747(imported)

    print("[WARN] Falling back to procedural multi-part Boeing 747-8 generator...")
    return build_procedural_747_template()


def join_objects_to_mesh(objs, new_name: str):
    bpy.ops.object.select_all(action="DESELECT")
    valid = [o for o in objs if o is not None and o.type == "MESH"]
    if not valid:
        m = bpy.data.meshes.new(new_name)
        o = bpy.data.objects.new(new_name, m)
        bpy.context.scene.collection.objects.link(o)
        return o
    for o in valid:
        o.select_set(True)
    bpy.context.view_layer.objects.active = valid[0]
    if len(valid) > 1:
        bpy.ops.object.join()
    joined = bpy.context.view_layer.objects.active
    joined.name = new_name
    joined.data.name = new_name + "_Mesh"
    # Apply transforms so local coords == aircraft world-aligned coords (Nose +Y, Up +Z, ground Z=0)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    # Smooth shading with sharp 35-deg edges via bmesh clean normals
    for poly in joined.data.polygons:
        poly.use_smooth = True
    return joined


def consolidate_imported_747(imported):
    by_name = {o.name: o for o in imported}

    hull_names = {
        "Fuselage", "Nose", "Cabin", "CabinObstructed", "Undercarriage",
        "ForwardCargoDoor", "AftCargoDoor", "BulkCargoDoor", "ExitDoor",
        "LeftForwardDoor", "Left2Door", "Left3Door", "Left4Door", "LeftAftDoor",
        "RightForwardDoor", "Right2Door", "Right3Door", "Right4Door", "RightAftDoor",
    }
    cockpit_names = {"Cockpit", "Front"}
    tail_names = {"VerticleStablizer", "RudderTop", "RudderBottom"}
    eng_groups = [
        {"Engine1", "EngineFan.1"},
        {"Engine2", "EngineFan.2"},
        {"Engine3", "EngineFan.3"},
        {"Engine4", "EngineFan.4"},
    ]
    assigned = set(hull_names) | cockpit_names | tail_names | set().union(*eng_groups)

    hull_objs = [o for nm, o in by_name.items() if nm in hull_names or nm.startswith("Fuselage")]
    assigned.update(o.name for o in hull_objs)
    cockpit_objs = [by_name[nm] for nm in cockpit_names if nm in by_name]
    tail_objs = [by_name[nm] for nm in tail_names if nm in by_name]
    eng_objs_list = [[by_name[nm] for nm in grp if nm in by_name] for grp in eng_groups]
    wings_gear_objs = [o for o in imported if o.name not in assigned]

    hull = join_objects_to_mesh(hull_objs, "Template_Hull")
    # Weld close vertices on Hull so SOLIDIFY + BOOLEAN (FLOAT) produces crisp watertight cross-sections!
    bm = bmesh.new()
    bm.from_mesh(hull.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.008)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(hull.data)
    bm.free()

    cockpit = join_objects_to_mesh(cockpit_objs, "Template_Cockpit")
    tail = join_objects_to_mesh(tail_objs, "Template_Tail")
    wings_gear = join_objects_to_mesh(wings_gear_objs, "Template_WingsGear")
    engines = [join_objects_to_mesh(grp, f"Template_Engine_{i+1}") for i, grp in enumerate(eng_objs_list)]

    return {
        "hull": hull,
        "cockpit": cockpit,
        "tail": tail,
        "wings_gear": wings_gear,
        "engines": engines,
    }


def build_procedural_747_template():
    """High-detail procedural Boeing 747-8 template fallback if external OBJ is unavailable."""
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=32, radius=3.3, location=(0, 0, 6.2))
    hull = bpy.context.active_object
    hull.scale = (1.0, 10.6, 1.15)
    bpy.ops.object.transform_apply(scale=True)
    hull.name = "Template_Hull"

    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16, radius=2.1, location=(0, 28.0, 9.0))
    cockpit = bpy.context.active_object
    cockpit.scale = (0.95, 1.8, 0.55)
    bpy.ops.object.transform_apply(scale=True)
    cockpit.name = "Template_Cockpit"

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, -26.5, 14.2))
    tail = bpy.context.active_object
    tail.scale = (0.55, 11.0, 10.2)
    bpy.ops.object.transform_apply(scale=True)
    tail.name = "Template_Tail"

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, -2.0, 4.8))
    wings = bpy.context.active_object
    wings.scale = (59.2, 9.5, 0.65)
    bpy.ops.object.transform_apply(scale=True)
    wings.name = "Template_WingsGear"

    eng_coords = [(-21.4, 2.0, 3.9), (-12.1, 7.2, 3.1), (12.1, 7.2, 3.1), (21.4, 2.0, 3.9)]
    engines = []
    for idx, loc in enumerate(eng_coords):
        bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=1.42, depth=5.6, location=loc, rotation=(math.pi/2, 0, 0))
        e = bpy.context.active_object
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        e.name = f"Template_Engine_{idx+1}"
        engines.append(e)

    return {"hull": hull, "cockpit": cockpit, "tail": tail, "wings_gear": wings, "engines": engines}


# ---------------------------------------------------------------------------
# Procedural Interior Engineering Assemblies (Ribs, Seats, Cables, Racks, Doors)
# ---------------------------------------------------------------------------

def create_box_bmesh(bm, center, size):
    mat = Matrix.Translation(center) @ Matrix.Diagonal((size[0], size[1], size[2], 1.0))
    bmesh.ops.create_cube(bm, size=1.0, matrix=mat)


def build_fuselage_ribs_and_floor(parent_obj, mat_rib):
    """Build 22 circumferential C-frame bulkhead rings + transverse main-deck floor beams + belly keel beams."""
    bm = bmesh.new()
    for y_pos in range(-26, 28, 3):
        # Taper radius near nose/tail
        taper = 1.0 if -18 <= y_pos <= 20 else max(0.58, 1.0 - (abs(y_pos) - 19) * 0.04)
        rx = 3.05 * taper
        rz = 3.55 * taper
        cz = 6.15
        segs = 28
        ring_pts = []
        for s in range(segs):
            ang = 2.0 * math.pi * s / segs
            px = rx * math.cos(ang)
            pz = cz + rz * math.sin(ang)
            ring_pts.append((px, y_pos, pz))
        for s in range(segs):
            p0 = Vector(ring_pts[s])
            p1 = Vector(ring_pts[(s + 1) % segs])
            mid = 0.5 * (p0 + p1)
            ln = (p1 - p0).length
            ang = math.atan2(p1.z - p0.z, p1.x - p0.x)
            m = Matrix.Translation(mid) @ Euler((0.0, -ang, 0.0), "XYZ").to_matrix().to_4x4() @ Matrix.Diagonal((ln + 0.04, 0.16, 0.20, 1.0))
            bmesh.ops.create_cube(bm, size=1.0, matrix=m)
        # Main-deck floor cross-beam at Z = 5.45
        create_box_bmesh(bm, (0.0, y_pos, 5.42), (rx * 1.88, 0.18, 0.22))
        # Cargo floor cross-beam at Z = 2.85
        create_box_bmesh(bm, (0.0, y_pos, 2.88), (rx * 1.25, 0.18, 0.20))

    # Longitudinal belly keel beams
    for x_keel in (-1.15, 0.0, 1.15):
        create_box_bmesh(bm, (x_keel, 0.0, 2.68), (0.22, 52.0, 0.26))

    mesh = bpy.data.meshes.new("InternalRibs_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("InternalRibs", mesh)
    obj.data.materials.append(mat_rib)
    bpy.context.scene.collection.objects.link(obj)
    obj.parent = parent_obj
    return obj


def build_commercial_seat_clusters(parent_obj, mat_seat):
    """Build 6 dense row clusters (24 rows of 3-4-3 economy + upper-deck business seats) that lift/explode in Beat 3."""
    clusters = []
    seat_xs = [-2.45, -1.98, -1.51, -0.68, -0.22, 0.22, 0.68, 1.51, 1.98, 2.45]
    for c_idx in range(6):
        bm = bmesh.new()
        y_base = -21.0 + c_idx * 8.2
        for r in range(4):
            y_row = y_base + r * 1.85
            for sx in seat_xs:
                # Seat cushion + angled backrest
                create_box_bmesh(bm, (sx, y_row, 5.82), (0.40, 0.46, 0.14))
                create_box_bmesh(bm, (sx, y_row - 0.18, 6.28), (0.39, 0.12, 0.86))
            # Upper deck 2-2 seats toward forward hump (y > 4)
            if y_row > 4.0:
                for ux in (-1.35, -0.82, 0.82, 1.35):
                    create_box_bmesh(bm, (ux, y_row, 8.22), (0.44, 0.50, 0.15))
                    create_box_bmesh(bm, (ux, y_row - 0.20, 8.68), (0.42, 0.13, 0.84))

        mesh = bpy.data.meshes.new(f"SeatCluster_{c_idx}_Mesh")
        bm.to_mesh(mesh)
        bm.free()
        obj = bpy.data.objects.new(f"SeatCluster_{c_idx}", mesh)
        obj.data.materials.append(mat_seat)
        bpy.context.scene.collection.objects.link(obj)
        obj.parent = parent_obj
        clusters.append(obj)
    return clusters


def build_armored_cyan_conduits(parent_obj, mat_cyan_cable):
    """6 glowing cyan armored cable bundles snaking through the fuselage core via animated bevel_factor_end."""
    routes = [
        [(-0.85, 29.0, 5.2), (-1.45, 16.0, 4.4), (-1.80, 2.0, 3.6), (-1.50, -14.0, 4.2), (-0.70, -28.0, 6.4)],
        [( 0.85, 29.0, 5.2), ( 1.45, 16.0, 4.4), ( 1.80, 2.0, 3.6), ( 1.50, -14.0, 4.2), ( 0.70, -28.0, 6.4)],
        [( 0.00, 30.5, 7.6), (-0.55, 19.0, 7.9), (-0.95, 5.0, 5.6), (-0.45, -12.0, 5.6), ( 0.00, -29.5, 9.8)],
        [(-0.35, 27.0, 3.2), (-0.45, 10.0, 2.9), ( 0.35, -4.0, 2.9), ( 0.45, -19.0, 3.3), ( 0.20, -27.0, 5.0)],
        [(-1.20, 12.0, 5.1), (-8.50,  6.5, 4.5), (-18.0,  2.5, 4.2)],
        [( 1.20, 12.0, 5.1), ( 8.50,  6.5, 4.5), ( 18.0,  2.5, 4.2)],
    ]
    curves = []
    for i, pts in enumerate(routes):
        cdata = bpy.data.curves.new(f"CyanCable_{i}_Curve", type="CURVE")
        cdata.dimensions = "3D"
        cdata.bevel_depth = 0.13
        cdata.bevel_resolution = 4
        cdata.use_fill_caps = True
        spl = cdata.splines.new("POLY")
        spl.points.add(len(pts) - 1)
        for k, (px, py, pz) in enumerate(pts):
            spl.points[k].co = (px, py, pz, 1.0)
        cobj = bpy.data.objects.new(f"CyanCable_{i}", cdata)
        cobj.data.materials.append(mat_cyan_cable)
        bpy.context.scene.collection.objects.link(cobj)
        cobj.parent = parent_obj
        curves.append(cobj)
    return curves


def build_belly_doors_and_cracks(parent_obj, mat_red_laser, mat_orange_crack, mat_panel):
    """
    Beat 3 belly engineering nightmare:
      - Oversized glowing red laser perimeter cut-frames on lower port & starboard belly flanks + keel
      - Carved belly door panels that drop away
      - Jagged glowing orange structural fracture meshes radiating across load-bearing belly ribs!
    """
    laser_curves = []
    door_panels = []
    # Place on BOTH port (-X) and starboard (+X) lower belly skin (outside radius 3.31m -> ±2.4m..±3.38m)
    door_zones = [
        (-1.0, 18.5, 3.55, 7.6),
        ( 1.0, 18.5, 3.55, 7.6),
        (-1.0, -7.5, 3.45, 7.2),
        ( 1.0, -7.5, 3.45, 7.2),
    ]

    for idx, (sgn, cy, cz, sy) in enumerate(door_zones):
        cdata = bpy.data.curves.new(f"BellyLaser_{idx}", type="CURVE")
        cdata.dimensions = "3D"
        cdata.bevel_depth = 0.15
        cdata.bevel_resolution = 3
        spl = cdata.splines.new("POLY")
        rect = [
            (sgn * 2.15, cy - sy * 0.5, 2.52),
            (sgn * 3.42, cy - sy * 0.5, 4.55),
            (sgn * 3.42, cy + sy * 0.5, 4.55),
            (sgn * 2.15, cy + sy * 0.5, 2.52),
            (sgn * 2.15, cy - sy * 0.5, 2.52),
        ]
        spl.points.add(len(rect) - 1)
        for k, p in enumerate(rect):
            spl.points[k].co = (p[0], p[1], p[2], 1.0)
        lobj = bpy.data.objects.new(f"BellyLaser_{idx}", cdata)
        lobj.data.materials.append(mat_red_laser)
        bpy.context.scene.collection.objects.link(lobj)
        lobj.parent = parent_obj
        laser_curves.append(lobj)

        bm = bmesh.new()
        create_box_bmesh(bm, (0.0, 0.0, 0.0), (0.28, sy * 0.90, 2.15))
        pmesh = bpy.data.meshes.new(f"CarvedBellyDoor_{idx}_Mesh")
        bm.to_mesh(pmesh)
        bm.free()
        pobj = bpy.data.objects.new(f"CarvedBellyDoor_{idx}", pmesh)
        pobj.location = (sgn * 2.85, cy, 3.50)
        pobj.rotation_euler = (0.0, sgn * 0.54, 0.0)
        pobj.data.materials.append(mat_panel)
        bpy.context.scene.collection.objects.link(pobj)
        pobj.parent = parent_obj
        door_panels.append((pobj, Vector(pobj.location)))

    # Jagged glowing orange structural cracks hugging outer lower belly skin & keel
    crack_paths = [
        [(-2.25, 14.5, 2.55), (-2.85, 11.8, 3.15), (-2.50,  9.2, 2.75), (-3.15,  6.4, 3.55), (-2.65,  3.5, 2.85)],
        [(-3.40, 22.3, 4.45), (-3.48, 24.8, 4.95), (-3.25, 27.4, 4.35)],
        [( 2.25, 14.5, 2.55), ( 2.85, 11.8, 3.15), ( 2.50,  9.2, 2.75), ( 3.15,  6.4, 3.55), ( 2.65,  3.5, 2.85)],
        [( 3.40, 22.3, 4.45), ( 3.48, 24.8, 4.95), ( 3.25, 27.4, 4.35)],
        [(-2.30, -3.6, 2.60), (-2.95, -0.8, 3.25), (-2.45,  1.8, 2.70)],
        [( 2.30, -3.6, 2.60), ( 2.95, -0.8, 3.25), ( 2.45,  1.8, 2.70)],
        [( 0.00, 21.0, 2.12), (-0.45, 17.5, 2.10), ( 0.45, 14.0, 2.10), (-0.40, 10.5, 2.10), ( 0.35,  7.0, 2.12)],
    ]
    crack_objs = []
    for i, pts in enumerate(crack_paths):
        cdata = bpy.data.curves.new(f"BellyCrack_{i}", type="CURVE")
        cdata.dimensions = "3D"
        cdata.bevel_depth = 0.13
        cdata.bevel_resolution = 2
        spl = cdata.splines.new("POLY")
        spl.points.add(len(pts) - 1)
        for k, p in enumerate(pts):
            spl.points[k].co = (p[0], p[1], p[2], 1.0)
        cobj = bpy.data.objects.new(f"BellyCrack_{i}", cdata)
        cobj.data.materials.append(mat_orange_crack)
        bpy.context.scene.collection.objects.link(cobj)
        cobj.parent = parent_obj
        crack_objs.append(cobj)

    return laser_curves, door_panels, crack_objs


def build_qatar_palace_and_racks(parent_obj, mat_gold_plush, mat_server_dark, mat_led_cyan, mat_warn_red):
    """
    Beat 4 interior & exterior props on Gold Qatari 747:
      - Plush Royal Gold Lounge divans + marble/gold banquet table
      - Dark military C4ISR server racks with glowing cyan telemetry strips
      - 4 flashing red 3D HUD warning brackets around empty wing/tail missile-defense hardpoints
    """
    # 1. Plush Gold Royal Lounge
    bm_lounge = bmesh.new()
    for y_sec in (-14.0, -4.0, 6.0, 15.0):
        # Curved VIP divans port & starboard + royal gold banquet table
        create_box_bmesh(bm_lounge, (-1.95, y_sec, 6.05), (1.15, 5.8, 0.65))
        create_box_bmesh(bm_lounge, (-2.38, y_sec, 6.65), (0.32, 5.8, 0.95))
        create_box_bmesh(bm_lounge, ( 1.95, y_sec, 6.05), (1.15, 5.8, 0.65))
        create_box_bmesh(bm_lounge, ( 2.38, y_sec, 6.65), (0.32, 5.8, 0.95))
        create_box_bmesh(bm_lounge, ( 0.00, y_sec, 6.32), (1.55, 4.4, 0.18))
        create_box_bmesh(bm_lounge, ( 0.00, y_sec, 5.85), (0.55, 2.8, 0.78))
    lmesh = bpy.data.meshes.new("QatarRoyalLounge_Mesh")
    bm_lounge.to_mesh(lmesh)
    bm_lounge.free()
    lounge_obj = bpy.data.objects.new("QatarRoyalLounge", lmesh)
    lounge_obj.data.materials.append(mat_gold_plush)
    bpy.context.scene.collection.objects.link(lounge_obj)
    lounge_obj.parent = parent_obj

    # 2. Dark Military Server Racks + Glowing Status Strips
    bm_racks = bmesh.new()
    bm_leds = bmesh.new()
    for r_idx, y_rk in enumerate(range(-18, 20, 4)):
        for sx in (-1.75, 1.75):
            create_box_bmesh(bm_racks, (sx, y_rk, 6.85), (1.15, 2.4, 2.45))
            for z_led in (6.0, 6.6, 7.2, 7.8):
                create_box_bmesh(bm_leds, (sx * 0.64, y_rk, z_led), (0.08, 2.05, 0.09))
    rmesh = bpy.data.meshes.new("MilitaryServerRacks_Mesh")
    bm_racks.to_mesh(rmesh)
    bm_racks.free()
    racks_obj = bpy.data.objects.new("MilitaryServerRacks", rmesh)
    racks_obj.data.materials.append(mat_server_dark)
    bpy.context.scene.collection.objects.link(racks_obj)
    racks_obj.parent = parent_obj

    led_mesh = bpy.data.meshes.new("ServerRackLEDs_Mesh")
    bm_leds.to_mesh(led_mesh)
    bm_leds.free()
    leds_obj = bpy.data.objects.new("ServerRackLEDs", led_mesh)
    leds_obj.data.materials.append(mat_led_cyan)
    bpy.context.scene.collection.objects.link(leds_obj)
    leds_obj.parent = racks_obj

    # 3. Flashing Red Warning Brackets on Empty Countermeasure Hardpoints (under wings & tail/nose)
    hardpoints = [
        (-16.5, 4.5, 2.85, 3.2),
        ( 16.5, 4.5, 2.85, 3.2),
        (  0.0, -29.0, 6.40, 3.8),
        (  0.0, 27.5, 3.20, 3.0),
    ]
    warn_brackets = []
    for idx, (hx, hy, hz, sz) in enumerate(hardpoints):
        bpy.ops.mesh.primitive_cube_add(size=sz, location=(0, 0, 0))
        wb = bpy.context.active_object
        wb.name = f"MissileDefWarnBracket_{idx}"
        wf = wb.modifiers.new(name="Wire", type="WIREFRAME")
        wf.thickness = 0.24
        wf.use_replace = True
        wb.data.materials.append(mat_warn_red)
        wb.parent = parent_obj
        wb.location = (hx, hy, hz)
        warn_brackets.append(wb)

    return lounge_obj, racks_obj, leds_obj, warn_brackets


def build_texas_wireframe_hangar(parent_obj, mat_hangar_frame, mat_hangar_panel):
    """Dark wireframe hangar arch + sliding left/right hangar doors enclosing the Qatari 747 in Beat 4."""
    # Structural wireframe hangar bay shell
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, -2.0, 12.0))
    shell = bpy.context.active_object
    shell.name = "TexasHangar_WireShell"
    shell.scale = (68.0, 82.0, 24.0)
    bpy.ops.object.transform_apply(scale=True)
    sub = shell.modifiers.new(name="Sub", type="SUBSURF")
    sub.subdivision_type = "SIMPLE"
    sub.levels = 2
    sub.render_levels = 2
    wf = shell.modifiers.new(name="Wire", type="WIREFRAME")
    wf.thickness = 0.22
    wf.use_replace = True
    shell.data.materials.append(mat_hangar_frame)
    shell.parent = parent_obj

    doors = []
    for side, sign in (("Left", -1.0), ("Right", 1.0)):
        # Sliding hangar door leaf at front (+Y = +39m) + wireframe cross-bracing
        bm = bmesh.new()
        create_box_bmesh(bm, (0.0, 0.0, 12.0), (34.0, 0.65, 24.0))
        dmesh = bpy.data.meshes.new(f"HangarDoor_{side}_Mesh")
        bm.to_mesh(dmesh)
        bm.free()
        dobj = bpy.data.objects.new(f"HangarDoor_{side}", dmesh)
        dobj.data.materials.append(mat_hangar_panel)
        bpy.context.scene.collection.objects.link(dobj)
        dobj.parent = parent_obj

        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.45, 12.0))
        dwire = bpy.context.active_object
        dwire.name = f"HangarDoorWire_{side}"
        dwire.scale = (34.0, 0.2, 24.0)
        bpy.ops.object.transform_apply(scale=True)
        s2 = dwire.modifiers.new(name="Sub", type="SUBSURF")
        s2.subdivision_type = "SIMPLE"
        s2.levels = 2
        s2.render_levels = 2
        w2 = dwire.modifiers.new(name="Wire", type="WIREFRAME")
        w2.thickness = 0.20
        w2.use_replace = True
        dwire.data.materials.append(mat_hangar_frame)
        dwire.parent = dobj

        dobj.location = (sign * 55.0, 39.5, 0.0)
        doors.append((dobj, dwire, sign))

    return shell, doors


def build_dashed_leader_line(name: str, parent_obj, anchor_pt: Vector, n_dashes: int, mat_cyan_line):
    """Dashed cyan CAD leader line stretching vertically from anchor_pt by dynamic height dz."""
    bm = bmesh.new()
    for d in range(n_dashes):
        z0 = (d + 0.15) / n_dashes
        z1 = (d + 0.72) / n_dashes
        zm = 0.5 * (z0 + z1)
        zh = (z1 - z0)
        create_box_bmesh(bm, (0.0, 0.0, zm), (0.14, 0.14, zh))
    # Plus crisp CAD ring collar at top (z = 1.0)
    segs = 20
    rad = 2.05
    for s in range(segs):
        if s % 2 == 1:
            continue
        a0 = 2.0 * math.pi * s / segs
        a1 = 2.0 * math.pi * (s + 0.75) / segs
        p0 = Vector((rad * math.cos(a0), rad * math.sin(a0), 1.0))
        p1 = Vector((rad * math.cos(a1), rad * math.sin(a1), 1.0))
        mid = 0.5 * (p0 + p1)
        ang = math.atan2(p1.y - p0.y, p1.x - p0.x)
        m = Matrix.Translation(mid) @ Euler((0, 0, ang), "XYZ").to_matrix().to_4x4() @ Matrix.Diagonal(((p1 - p0).length, 0.12, 0.12, 1.0))
        bmesh.ops.create_cube(bm, size=1.0, matrix=m)

    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.data.materials.append(mat_cyan_line)
    bpy.context.scene.collection.objects.link(obj)
    obj.parent = parent_obj
    obj.location = anchor_pt
    return obj


# ---------------------------------------------------------------------------
# Complete 5-Jet Scene Builder
# ---------------------------------------------------------------------------

def build_full_scene(res_w: int, res_h: int):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    # Compatible with both BLENDER_EEVEE (4.0/4.1) and BLENDER_EEVEE_NEXT (4.2+/5.x)
    available_engines = {
        e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items
    }
    if "BLENDER_EEVEE_NEXT" in available_engines:
        scene.render.engine = "BLENDER_EEVEE_NEXT"
    else:
        scene.render.engine = "BLENDER_EEVEE"

    # Enable CUDA / OptiX GPU in preferences automatically if present
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for dev_type in ("OPTIX", "CUDA", "HIP", "METAL"):
            try:
                prefs.compute_device_type = dev_type
                prefs.get_devices()
                for d in prefs.devices:
                    d.use = True
                if any(d.type != "CPU" for d in prefs.devices):
                    print(f"[GPU] Enabled hardware device type: {dev_type}")
                    break
            except Exception:
                continue
    except Exception:
        pass

    scene.render.resolution_x = res_w
    scene.render.resolution_y = res_h
    scene.render.resolution_percentage = 100
    scene.render.fps = 30
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.compression = 10

    # Crisp high-contrast color management with #030509 deep obsidian background
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0

    eevee = scene.eevee
    if hasattr(eevee, "taa_render_samples"):
        eevee.taa_render_samples = 1
    if hasattr(eevee, "use_bloom"):
        eevee.use_bloom = True
        eevee.bloom_threshold = 2.4
        eevee.bloom_intensity = 0.055
        eevee.bloom_radius = 5.0
    if hasattr(eevee, "use_gtao"):
        eevee.use_gtao = False
    if hasattr(eevee, "use_ssr"):
        eevee.use_ssr = False

    # World: Deep Matte Obsidian (#030509)
    world = bpy.data.worlds.new("ColdSpecsWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = hex_to_rgba("#030509")
    bg.inputs["Strength"].default_value = 1.0

    # Floor: #080D16 Technical Blueprint Grid
    mat_floor = make_blueprint_grid_mat()
    bpy.ops.mesh.primitive_plane_add(size=700.0, location=(0.0, -20.0, -0.02))
    floor = bpy.context.active_object
    floor.name = "BlueprintGridFloor"
    floor.data.materials.append(mat_floor)

    # Materials
    mats = {
        "hero_wipe": make_hero_wipe_livery_mat(),
        "russia": make_two_tone_livery("Mat_TransaeroRed", "#E8ECF2", "#C9151E", "#9E1118", metallic=0.42, roughness=0.26),
        "russia_tail": make_solid_mat("Mat_TransaeroTail", "#C9151E", metallic=0.45, roughness=0.24),
        "lufthansa": make_two_tone_livery("Mat_LufthansaSilver", "#DCE3EC", "#FFAD00", "#8B98A9", metallic=0.68, roughness=0.22),
        "lufthansa_tail": make_solid_mat("Mat_LufthansaTail", "#FFAD00", metallic=0.52, roughness=0.22, emit_hex="#FFAD00", emit_strength=0.12),
        "qatar_tail": make_solid_mat("Mat_QatarTail", "#D89B28", metallic=0.88, roughness=0.22),
        "wings_silver": make_solid_mat("Mat_WingsMetallic", "#9AA8B8", metallic=0.72, roughness=0.26),
        "cockpit_glass": make_solid_mat("Mat_CockpitGlass", "#0A2238", metallic=0.85, roughness=0.08, emit_hex="#00B8FF", emit_strength=0.45),
        "engine_silver": make_solid_mat("Mat_EngineCowl", "#B8C4D2", metallic=0.78, roughness=0.22),
        "engine_red": make_solid_mat("Mat_EngineRed", "#BA1620", metallic=0.52, roughness=0.24),
        "engine_gold": make_solid_mat("Mat_EngineGold", "#D49B2A", metallic=0.85, roughness=0.22),
        "engine_luf": make_solid_mat("Mat_EngineLuf", "#F5AB00", metallic=0.62, roughness=0.22),
        "orange_plug": make_solid_mat("Mat_IntakePlug", "#FF5500", metallic=0.15, roughness=0.32, emit_hex="#FF5500", emit_strength=2.8),
        "desert_pad": make_emissive_mat("Mat_MojaveMarker", "#FF8C1A", strength=3.2),
        "cut_rim_orange": make_emissive_mat("Mat_OrangeCutRim", "#FF5A00", strength=8.0),
        "hull_inner": make_solid_mat("Mat_HullInterior", "#18222F", metallic=0.55, roughness=0.42),
        "rib_frame": make_solid_mat("Mat_StructuralRibs", "#627A96", metallic=0.72, roughness=0.28),
        "airline_seat": make_solid_mat("Mat_CommercialSeat", "#2874C8", metallic=0.15, roughness=0.42, emit_hex="#2874C8", emit_strength=0.35),
        "cyan_cable": make_emissive_mat("Mat_CyanArmoredCable", "#00E8FF", strength=9.5),
        "red_laser": make_emissive_mat("Mat_RedLaserCut", "#FF1414", strength=14.0),
        "orange_crack": make_emissive_mat("Mat_StructuralCrack", "#FF6A00", strength=12.0),
        "gold_plush": make_solid_mat("Mat_RoyalLoungeGold", "#E8B43C", metallic=0.72, roughness=0.22, emit_hex="#E8A428", emit_strength=0.75),
        "server_dark": make_solid_mat("Mat_MilitaryRack", "#141D2B", metallic=0.68, roughness=0.26),
        "led_cyan": make_emissive_mat("Mat_RackLED", "#00FFA6", strength=8.5),
        "warn_red": make_emissive_mat("Mat_WarningBracket", "#FF1E1E", strength=14.0),
        "hangar_wire": make_emissive_mat("Mat_HangarWire", "#2D80C8", strength=3.4),
        "hangar_panel": make_solid_mat("Mat_HangarDoorSteel", "#0B111B", metallic=0.75, roughness=0.32),
        "cyan_leader": make_emissive_mat("Mat_CyanLeader", "#00F0FF", strength=8.5),
    }

    # Import / consolidate 747 template parts once, then instance 5 distinct aircraft!
    tmpl = import_or_build_747_template(Path("/home/antigravity/747.obj"))

    # Hide template collection from render/viewport
    tmpl_col = bpy.data.collections.new("Templates_Hidden")
    scene.collection.children.link(tmpl_col)
    tmpl_col.hide_render = True
    tmpl_col.hide_viewport = True
    for part in [tmpl["hull"], tmpl["cockpit"], tmpl["tail"], tmpl["wings_gear"]] + tmpl["engines"]:
        for c in list(part.users_collection):
            c.objects.unlink(part)
        tmpl_col.objects.link(part)

    # 5-Jet Formation on the dark grid (Nose points +Y, Tail points -Y, Ground Z=0):
    jet_specs = [
        ("Qatar",       Vector((  0.0,   0.0, 0.0)), mats["hero_wipe"], mats["qatar_tail"],     mats["engine_silver"], True,  False),
        ("Russia_1",    Vector((-44.0, -36.0, 0.0)), mats["russia"],    mats["russia_tail"],    mats["engine_red"],    True,  False),
        ("Russia_2",    Vector((-88.0, -72.0, 0.0)), mats["russia"],    mats["russia_tail"],    mats["engine_red"],    False, False),
        ("Lufthansa_1", Vector(( 44.0, -36.0, 0.0)), mats["lufthansa"], mats["lufthansa_tail"], mats["engine_luf"],    False, True),
        ("Lufthansa_2", Vector(( 88.0, -72.0, 0.0)), mats["lufthansa"], mats["lufthansa_tail"], mats["engine_luf"],    False, True),
    ]

    jets = {}
    for jname, jpos, hull_mat, tail_mat, eng_mat, need_cutaway, separate_engines in jet_specs:
        root = bpy.data.objects.new(f"Jet_{jname}", None)
        root.location = jpos
        scene.collection.objects.link(root)

        # Hull (copied mesh if cutaway needed, else shared mesh)
        hull_mesh = tmpl["hull"].data.copy() if need_cutaway else tmpl["hull"].data
        hull_obj = bpy.data.objects.new(f"Hull_{jname}", hull_mesh)
        hull_obj.data.materials.clear()
        hull_obj.data.materials.append(hull_mat)               # Slot 0: Exterior livery
        hull_obj.data.materials.append(mats["hull_inner"])     # Slot 1: Interior wall
        hull_obj.data.materials.append(mats["cut_rim_orange"]) # Slot 2: Glowing Orange Cut Rim (Emission 8.0)
        scene.collection.objects.link(hull_obj)
        hull_obj.parent = root

        cutter_obj = None
        bool_mod = None
        if need_cutaway:
            # Solidify hull wall (0.30m) so Boolean cross-section rim is bold & glowing orange!
            sol = hull_obj.modifiers.new(name="SolidifyHull", type="SOLIDIFY")
            sol.thickness = 0.32
            sol.offset = -1.0
            sol.material_offset = 1
            sol.material_offset_rim = 2

            # Create cutter centered strictly at origin (0,0,0) before parenting so Z=10.35 slices Z in [5.75, 14.95]!
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.0))
            cutter_obj = bpy.context.active_object
            cutter_obj.name = f"CutawayBox_{jname}"
            cutter_obj.scale = (8.8, 60.0, 9.2)
            bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
            cutter_obj.data.materials.append(mats["cut_rim_orange"])
            cutter_obj.hide_render = True
            cutter_obj.display_type = "WIRE"
            cutter_obj.parent = root

            bool_mod = hull_obj.modifiers.new(name="UpperCutaway", type="BOOLEAN")
            bool_mod.operation = "DIFFERENCE"
            if hasattr(bool_mod, "solver"):
                bool_mod.solver = "EXACT"
            if hasattr(bool_mod, "use_hole_tolerant"):
                bool_mod.use_hole_tolerant = True
            if hasattr(bool_mod, "material_mode"):
                bool_mod.material_mode = "TRANSFER"
            bool_mod.object = cutter_obj
            bool_mod.show_render = False  # Only enabled during active cutaway frames!

        # Tail, Wings+Gear, Cockpit
        tail_obj = bpy.data.objects.new(f"Tail_{jname}", tmpl["tail"].data.copy())
        tail_obj.data.materials.clear()
        tail_obj.data.materials.append(hull_mat if jname == "Qatar" else tail_mat)
        scene.collection.objects.link(tail_obj)
        tail_obj.parent = root

        wg_obj = bpy.data.objects.new(f"WingsGear_{jname}", tmpl["wings_gear"].data.copy())
        wg_obj.data.materials.clear()
        wg_obj.data.materials.append(mats["wings_silver"])
        scene.collection.objects.link(wg_obj)
        wg_obj.parent = root

        ck_obj = bpy.data.objects.new(f"Cockpit_{jname}", tmpl["cockpit"].data.copy())
        ck_obj.data.materials.clear()
        ck_obj.data.materials.append(mats["cockpit_glass"])
        scene.collection.objects.link(ck_obj)
        ck_obj.parent = root

        eng_objs = []
        for idx, te in enumerate(tmpl["engines"]):
            eo = bpy.data.objects.new(f"Engine_{jname}_{idx+1}", te.data.copy())
            eo.data.materials.clear()
            eo.data.materials.append(eng_mat)
            scene.collection.objects.link(eo)
            eo.parent = root
            eng_objs.append(eo)

        jets[jname] = {
            "root": root,
            "pos": jpos,
            "hull": hull_obj,
            "tail": tail_obj,
            "wings": wg_obj,
            "cockpit": ck_obj,
            "engines": eng_objs,
            "cutter": cutter_obj,
            "bool_mod": bool_mod,
        }

    # --- Beat 2 Props: Mojave Desert Grid Markers & Orange Engine Intake Plugs on Transaero Jets ---
    mojave_props = []
    plug_coords = [(-21.38, 2.75, 3.72, 1.02), (-12.12, 11.98, 2.84, 1.02),
                   ( 12.07, 11.98, 2.84, 1.02), ( 21.37, 2.75, 3.72, 1.02)]
    for rname in ("Russia_1", "Russia_2"):
        rroot = jets[rname]["root"]
        bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0.0, 0.0, 0.04))
        pad = bpy.context.active_object
        pad.name = f"MojaveDesertPad_{rname}"
        pad.scale = (64.0, 76.0, 1.0)
        bpy.ops.object.transform_apply(scale=True)
        wf = pad.modifiers.new(name="Wire", type="WIREFRAME")
        wf.thickness = 0.42
        wf.use_replace = True
        pad.data.materials.append(mats["desert_pad"])
        pad.parent = rroot
        mojave_props.append(pad)

        for p_idx, (px, py, pz, prad) in enumerate(plug_coords):
            bpy.ops.mesh.primitive_cylinder_add(
                vertices=24, radius=prad, depth=0.45,
                location=(px, py, pz), rotation=(math.pi / 2.0, 0.0, 0.0)
            )
            plug = bpy.context.active_object
            plug.name = f"IntakePlug_{rname}_{p_idx+1}"
            plug.data.materials.append(mats["orange_plug"])
            plug.parent = rroot
            mojave_props.append(plug)

    # --- Beat 2 & 3 Props Inside Russia_1 ---
    r1_root = jets["Russia_1"]["root"]
    r1_ribs = build_fuselage_ribs_and_floor(r1_root, mats["rib_frame"])
    r1_seats = build_commercial_seat_clusters(r1_root, mats["airline_seat"])
    r1_cables = build_armored_cyan_conduits(r1_root, mats["cyan_cable"])
    r1_lasers, r1_doors, r1_cracks = build_belly_doors_and_cracks(
        r1_root, mats["red_laser"], mats["orange_crack"], mats["russia"]
    )

    # --- Beat 4 Props on Qatar Jet ---
    q_root = jets["Qatar"]["root"]
    q_ribs = build_fuselage_ribs_and_floor(q_root, mats["rib_frame"])
    q_lounge, q_racks, q_rack_leds, q_warn_brackets = build_qatar_palace_and_racks(
        q_root, mats["gold_plush"], mats["server_dark"], mats["led_cyan"], mats["warn_red"]
    )
    q_hangar_shell, q_hangar_doors = build_texas_wireframe_hangar(
        q_root, mats["hangar_wire"], mats["hangar_panel"]
    )

    # --- Beat 5 Props on Lufthansa_1 & Lufthansa_2 (Dashed Cyan CAD Leader Lines) ---
    luf_leaders = []
    eng_anchor_pts = [Vector((-21.38, -1.5, 4.1)), Vector((-12.12, 7.2, 3.2)),
                      Vector(( 12.07, 7.2, 3.2)),  Vector(( 21.37, -1.5, 4.1))]
    cockpit_anchor = Vector((0.0, 28.3, 9.2))
    for lname in ("Lufthansa_1", "Lufthansa_2"):
        lroot = jets[lname]["root"]
        for e_i in range(4):
            ld = build_dashed_leader_line(
                f"LeaderEng_{lname}_{e_i+1}", lroot, eng_anchor_pts[e_i], 8, mats["cyan_leader"]
            )
            luf_leaders.append((ld, "eng", e_i))
        ld_ck = build_dashed_leader_line(
            f"LeaderCockpit_{lname}", lroot, cockpit_anchor, 7, mats["cyan_leader"]
        )
        luf_leaders.append((ld_ck, "ck", 0))

    # --- Crisp 3-Point Studio Area Lighting Rig (Balanced Exposure, Zero Floor Glare) ---
    rig_root = bpy.data.objects.new("StudioLightRig", None)
    scene.collection.objects.link(rig_root)

    def add_area_light(name, loc, rot_deg, size_x, size_y, hex_col, energy, shadow=False, parent=rig_root):
        ldata = bpy.data.lights.new(name=name, type="AREA")
        ldata.shape = "RECTANGLE"
        ldata.size = size_x
        ldata.size_y = size_y
        ldata.color = hex_to_rgba(hex_col)[:3]
        ldata.energy = energy
        ldata.use_shadow = shadow
        lobj = bpy.data.objects.new(name, ldata)
        lobj.location = loc
        lobj.rotation_euler = tuple(math.radians(a) for a in rot_deg)
        scene.collection.objects.link(lobj)
        if parent:
            lobj.parent = parent
        return lobj

    # 1. Neutral Studio Key Light (crisp shadows, balanced highlight without blowing out white paint)
    key_light = add_area_light("Studio_KeyLight", (34.0, 68.0, 48.0), (54.0, 0.0, 148.0), 42.0, 30.0, "#F7FAFF", 78000.0, shadow=True)
    # 2. Cool Ice-Blue Rim Light angled across upper hull/tail so silhouettes pop cleanly without floor hotspots
    rim_light = add_area_light("Studio_IceRimLight", (-52.0, -48.0, 26.0), (74.0, 0.0, -42.0), 46.0, 22.0, "#A8D8FF", 76000.0, shadow=False)
    # 3. Subtle Warm Under-Fill Light beneath aircraft (boosted during Beat 3 belly sweep!)
    under_fill = add_area_light("Studio_WarmUnderFill", (0.0, 12.0, -6.0), (168.0, 0.0, 180.0), 42.0, 48.0, "#FFC085", 26000.0, shadow=False)

    if hasattr(eevee, "shadow_cube_size"):
        eevee.shadow_cube_size = "512"
    if hasattr(eevee, "shadow_cascade_size"):
        eevee.shadow_cascade_size = "512"

    # --- Vertical 9:16 Camera (38mm-45mm focal length, Track-To Target, Safe Zone y: 380..1320px) ---
    cam_target = bpy.data.objects.new("CamTarget", None)
    scene.collection.objects.link(cam_target)

    cam_data = bpy.data.cameras.new("MainCam")
    cam_data.lens = 41.0
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = 36.0
    cam_data.clip_start = 0.4
    cam_data.clip_end = 1200.0
    cam_data.shift_y = -0.055

    cam_obj = bpy.data.objects.new("MainCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    trk = cam_obj.constraints.new(type="TRACK_TO")
    trk.target = cam_target
    trk.track_axis = "TRACK_NEGATIVE_Z"
    trk.up_axis = "UP_Y"

    return {
        "scene": scene,
        "cam": cam_obj,
        "cam_data": cam_data,
        "cam_target": cam_target,
        "rig_root": rig_root,
        "under_fill": under_fill,
        "mats": mats,
        "jets": jets,
        "mojave_props": mojave_props,
        "r1_ribs": r1_ribs,
        "r1_seats": r1_seats,
        "r1_cables": r1_cables,
        "r1_lasers": r1_lasers,
        "r1_doors": r1_doors,
        "r1_cracks": r1_cracks,
        "q_ribs": q_ribs,
        "q_lounge": q_lounge,
        "q_racks": q_racks,
        "q_rack_leds": q_rack_leds,
        "q_warn_brackets": q_warn_brackets,
        "q_hangar_shell": q_hangar_shell,
        "q_hangar_doors": q_hangar_doors,
        "luf_leaders": luf_leaders,
    }


# ---------------------------------------------------------------------------
# Deterministic Frame-by-Frame Choreography & Pixel-Exact Seamless Loop
# ---------------------------------------------------------------------------

def make_animator(ctx: dict, timing: dict):
    bf = timing["beat_frames"]
    cf = timing.get("cue_frames", {})
    end_f = int(timing["end_frame"])

    b1 = 1
    b2 = int(bf["b2_mojave"])
    b3 = int(bf["b3_hangar"])
    b4 = int(bf["b4_qatar"])
    b5 = int(bf["b5_lufthansa"])
    loop_start = end_f - 15  # Final 15 frames whip-pan & reset to match Frame 1 pixel-for-pixel!

    # Sub-beat cues
    c_b1_qatar = int(cf.get("b1_one_qatari", 204))
    c_b3_doors = int(cf.get("b3_doors", b3 + int((b4 - b3) * 0.48)))
    c_b3_cracks = int(cf.get("b3_cracks", b3 + int((b4 - b3) * 0.65)))
    c_b3_wiring = int(cf.get("b3_wiring", c_b3_cracks + 20))
    c_b4_retro = int(cf.get("b4_retrofit", b4 + int((b5 - b4) * 0.36)))
    c_b4_def = int(cf.get("b4_defenses", b4 + int((b5 - b4) * 0.72)))
    c_b4_hangar = int(cf.get("b4_hangar", b4 + int((b5 - b4) * 0.88)))

    jets = ctx["jets"]
    r1_pos = jets["Russia_1"]["pos"]
    r2_pos = jets["Russia_2"]["pos"]
    q_pos = jets["Qatar"]["pos"]
    l1_pos = jets["Lufthansa_1"]["pos"]
    l2_pos = jets["Lufthansa_2"]["pos"]

    hero_nodes = ctx["mats"]["hero_wipe"].node_tree.nodes
    wipe_node = hero_nodes["WipeY"].outputs[0]
    gold_node = hero_nodes["GoldMix"].outputs[0]
    crack_emit_node = ctx["mats"]["orange_crack"].node_tree.nodes["EmitStrength"].outputs[0]
    warn_emit_node = ctx["mats"]["warn_red"].node_tree.nodes["EmitStrength"].outputs[0]

    # Exact Frame-1 hero shot camera parameters (Presidential 747 nose/forward fuselage inside y: 380..1320px!)
    f1_cam_loc = Vector((22.0, 58.0, 12.2))
    f1_cam_tgt = Vector((0.0, 18.0, 6.6))
    f1_lens = 42.0

    def compute_camera(f: int):
        """Piecewise smooth camera trajectory strictly framed inside vertical safe zone y: 380..1320px."""
        if f == 1 or f == end_f:
            return f1_cam_loc.copy(), f1_cam_tgt.copy(), f1_lens, Vector((0.0, 12.0, 0.0))

        # 5-Jet Wide Formation Shot (end of Beat 1)
        wide_loc = Vector((0.0, 152.0, 74.0))
        wide_tgt = Vector((0.0, -34.0, 5.0))

        # Beat 2: Outer port (-X) view of the 2 Red Transaero Jets -> Close-up Glowing Orange Cutaway on Russia_1
        b2_pair_loc = r1_pos + Vector((-28.0, 84.0, 32.0))
        b2_pair_tgt = 0.58 * r1_pos + 0.42 * r2_pos + Vector((0.0, 4.0, 5.5))
        b2_cut_loc = r1_pos + Vector((-36.0, 46.0, 25.0))
        b2_cut_tgt = r1_pos + Vector((0.0, 4.0, 6.2))

        # Beat 3: Hangar Seat Explosion -> Low Belly Keel Sweep under Russia_1 (strictly inside y: 380..1320px!)
        b3_high_loc = r1_pos + Vector((-34.0, 40.0, 23.5))
        b3_high_tgt = r1_pos + Vector((0.0, 3.0, 7.0))
        b3_belly_loc = r1_pos + Vector((-22.0, 42.0, 2.55))
        b3_belly_tgt = r1_pos + Vector((0.0, 8.5, 4.8))
        b3_belly2_loc = r1_pos + Vector((22.0, 40.0, 2.75))
        b3_belly2_tgt = r1_pos + Vector((0.0, 6.5, 4.8))

        # Beat 4: Gold Qatari 747 Cutaway -> Defenses Under-Wing/Tail -> Closing Wireframe Hangar
        b4_cut_loc = q_pos + Vector((-35.0, 48.0, 25.0))
        b4_cut_tgt = q_pos + Vector((0.0, 3.0, 6.4))
        b4_def_loc = q_pos + Vector((-42.0, 76.0, 17.5))
        b4_def_tgt = q_pos + Vector((0.0, -1.0, 5.5))
        b4_hgr_loc = q_pos + Vector((0.0, 128.0, 28.0))
        b4_hgr_tgt = q_pos + Vector((0.0, 2.0, 9.5))

        # Beat 5: Starboard (+X) view of the 2 Lufthansa Silver/Yellow 747s Exploded CAD Diagram
        b5_start_loc = l1_pos + Vector((34.0, 86.0, 31.0))
        b5_start_tgt = 0.65 * l1_pos + 0.35 * l2_pos + Vector((0.0, 2.0, 7.5))
        b5_exp_loc = l1_pos + Vector((30.0, 98.0, 34.0))
        b5_exp_tgt = 0.62 * l1_pos + 0.38 * l2_pos + Vector((0.0, 4.0, 10.2))

        if f < b2:
            t = smootherstep(24, b2 - 35, f)
            drift = smootherstep(b2 - 35, b2, f) * 0.08
            loc = lerp_vec(f1_cam_loc, wide_loc, clamp01(t + drift))
            tgt = lerp_vec(f1_cam_tgt, wide_tgt, clamp01(t + drift))
            lens = lerp(f1_lens, 39.0, t)
            rig = lerp_vec(Vector((0.0, 12.0, 0.0)), Vector((0.0, -25.0, 0.0)), t)
            return loc, tgt, lens, rig

        if f < b3:
            t_in = smootherstep(b2, b2 + 42, f)
            loc0 = lerp_vec(wide_loc, b2_pair_loc, t_in)
            tgt0 = lerp_vec(wide_tgt, b2_pair_tgt, t_in)
            t_cut = smootherstep(b2 + 160, b3 - 20, f)
            loc = lerp_vec(loc0, b2_cut_loc, t_cut)
            tgt = lerp_vec(tgt0, b2_cut_tgt, t_cut)
            return loc, tgt, lerp(39.0, 42.0, t_cut), r1_pos

        if f < b4:
            t1 = smootherstep(b3, b3 + 50, f)
            loc_a = lerp_vec(b2_cut_loc, b3_high_loc, t1)
            tgt_a = lerp_vec(b2_cut_tgt, b3_high_tgt, t1)

            t_sweep = smootherstep(c_b3_doors - 95, c_b3_doors + 15, f)
            loc_b = lerp_vec(loc_a, b3_belly_loc, t_sweep)
            tgt_b = lerp_vec(tgt_a, b3_belly_tgt, t_sweep)

            t_orbit = smootherstep(c_b3_doors + 20, b4 - 18, f)
            loc = lerp_vec(loc_b, b3_belly2_loc, t_orbit)
            tgt = lerp_vec(tgt_b, b3_belly2_tgt, t_orbit)
            return loc, tgt, lerp(42.0, 38.5, t_sweep), r1_pos

        if f < b5:
            t_whip = smootherstep(b4, b4 + 24, f)
            loc0 = lerp_vec(b3_belly2_loc, b4_cut_loc, t_whip)
            tgt0 = lerp_vec(b3_belly2_tgt, b4_cut_tgt, t_whip)

            t_def = smootherstep(c_b4_def - 35, c_b4_def + 20, f)
            loc1 = lerp_vec(loc0, b4_def_loc, t_def)
            tgt1 = lerp_vec(tgt0, b4_def_tgt, t_def)

            t_hgr = smootherstep(c_b4_hangar - 28, b5 - 6, f)
            loc = lerp_vec(loc1, b4_hgr_loc, t_hgr)
            tgt = lerp_vec(tgt1, b4_hgr_tgt, t_hgr)
            whip_fov = math.sin(math.pi * t_whip) * 3.0 if f <= b4 + 24 else 0.0
            return loc, tgt, lerp(41.5, 38.5, t_hgr) - whip_fov, q_pos

        if f < loop_start:
            t_whip = smootherstep(b5, b5 + 24, f)
            loc0 = lerp_vec(b4_hgr_loc, b5_start_loc, t_whip)
            tgt0 = lerp_vec(b4_hgr_tgt, b5_start_tgt, t_whip)

            t_exp = smootherstep(b5 + 65, loop_start - 15, f)
            loc = lerp_vec(loc0, b5_exp_loc, t_exp)
            tgt = lerp_vec(tgt0, b5_exp_tgt, t_exp)
            whip_fov = math.sin(math.pi * t_whip) * 3.0 if f <= b5 + 24 else 0.0
            return loc, tgt, lerp(40.5, 38.5, t_exp) - whip_fov, 0.5 * (l1_pos + l2_pos)

        t_loop = smootherstep(loop_start, end_f, f)
        loc = lerp_vec(b5_exp_loc, f1_cam_loc, t_loop)
        tgt = lerp_vec(b5_exp_tgt, f1_cam_tgt, t_loop)
        whip_fov = math.sin(math.pi * t_loop) * 3.5
        lens = lerp(38.5, f1_lens, t_loop) - whip_fov
        rig = lerp_vec(0.5 * (l1_pos + l2_pos), Vector((0.0, 12.0, 0.0)), t_loop)
        return loc, tgt, lens, rig

    def apply_scene_state(frame: int):
        # Guarantee pixel-for-pixel exact match on end_frame == Frame 1!
        if frame >= end_f:
            frame_eval = 1
        else:
            frame_eval = frame

        f = frame_eval
        loop_t = smootherstep(loop_start, end_f, f) if f >= loop_start else 0.0

        # 1. Camera & Tracking Light Rig
        cam_loc, cam_tgt, lens, rig_loc = compute_camera(f)
        ctx["cam"].location = cam_loc
        ctx["cam_target"].location = cam_tgt
        ctx["cam_data"].lens = lens
        ctx["rig_root"].location = rig_loc

        # Boost warm under-fill light when sweeping beneath the belly in Beat 3!
        belly_boost = smootherstep(c_b3_doors - 80, c_b3_doors, f) * (1.0 - smootherstep(b4 - 10, b4 + 15, f))
        ctx["under_fill"].data.energy = lerp(26000.0, 96000.0, belly_boost)

        # 2. Beat 1: Presidential -> Bare Primer -> Qatari Gold Shader Wipe (resets to Presidential in final 15f!)
        if f == 1:
            wipe_node.default_value = 45.0
            gold_node.default_value = 0.0
        elif f < loop_start:
            peel_t = smootherstep(26, 138, f)
            wipe_node.default_value = lerp(42.0, -42.0, peel_t)
            gold_node.default_value = smootherstep(c_b1_qatar - 15, c_b1_qatar + 55, f)
        else:
            wipe_node.default_value = lerp(-42.0, 45.0, loop_t)
            gold_node.default_value = lerp(1.0, 0.0, loop_t)

        # 3. Beat 2 & Beat 3: Russia_1 Boolean Cutaway, Mojave Props, Seat Explosion, Belly Laser/Cracks/Cyan Conduits
        mojave_vis = (b2 - 30 <= f < b4 + 15) and (f < loop_start)
        for mp in ctx["mojave_props"]:
            mp.hide_render = not mojave_vis

        r1_cut_open = smootherstep(b2 + 150, b2 + 330, f) * (1.0 - smootherstep(b4 - 5, b4 + 20, f))
        r1_bool = jets["Russia_1"]["bool_mod"]
        r1_cutter = jets["Russia_1"]["cutter"]
        if r1_bool and r1_cutter:
            if r1_cut_open > 0.005 and f < loop_start:
                if not r1_bool.show_render:
                    r1_bool.show_render = True
                new_r1_loc = Vector((0.0, lerp(62.0, 4.0, r1_cut_open), 10.45))
                if (r1_cutter.location - new_r1_loc).length > 1e-4:
                    r1_cutter.location = new_r1_loc
            elif r1_bool.show_render:
                r1_bool.show_render = False

        ctx["r1_ribs"].hide_render = not (r1_cut_open > 0.01 or (b3 <= f < b4 + 15))

        # Commercial seat rows visible inside Beat 2 cutaway, then lift & explode upward out of hull in Beat 3!
        for idx, sc_obj in enumerate(ctx["r1_seats"]):
            if r1_cut_open <= 0.01 or f >= b4 + 15:
                sc_obj.hide_render = True
            else:
                explode_t = smootherstep(b3 + 12 + idx * 14, b3 + 135 + idx * 14, f)
                if explode_t >= 0.995:
                    sc_obj.hide_render = True
                else:
                    sc_obj.hide_render = False
                    sc_obj.location = (
                        (idx % 2 * 2 - 1) * 3.2 * explode_t,
                        0.0,
                        22.0 * (explode_t ** 1.35),
                    )
                    sc_obj.rotation_euler = (0.35 * explode_t, (idx % 2 * 2 - 1) * 0.45 * explode_t, 0.0)
                    s_fac = 1.0 - 0.55 * smootherstep(0.65, 1.0, explode_t)
                    sc_obj.scale = (s_fac, s_fac, s_fac)

        # Beat 3 Belly Laser Cut-Lines & Dropping Belly Door Panels
        laser_prog = smootherstep(c_b3_doors - 45, c_b3_doors + 55, f)
        show_belly_fx = (c_b3_doors - 50 <= f < b4 + 15)
        for l_obj in ctx["r1_lasers"]:
            l_obj.hide_render = not show_belly_fx
            l_obj.data.bevel_factor_end = laser_prog

        door_drop = smootherstep(c_b3_doors + 25, c_b3_doors + 95, f)
        for p_obj, base_loc in ctx["r1_doors"]:
            if not show_belly_fx or door_drop >= 0.98:
                p_obj.hide_render = True
            else:
                p_obj.hide_render = False
                p_obj.location = base_loc + Vector((0.0, 0.0, -3.4 * (door_drop ** 1.6)))

        # Beat 3 Pulsing Orange Structural Cracks along Belly Frame
        show_cracks = (c_b3_cracks - 30 <= f < b4 + 15)
        crack_grow = smootherstep(c_b3_cracks - 25, c_b3_cracks + 40, f)
        pulse = 0.5 + 0.5 * math.sin(2.0 * math.pi * (f - c_b3_cracks) / 10.0)
        crack_emit_node.default_value = lerp(8.0, 20.0, pulse)
        for c_obj in ctx["r1_cracks"]:
            c_obj.hide_render = not show_cracks
            c_obj.data.bevel_factor_end = crack_grow

        # Beat 3 Glowing Cyan Armored Cable Bundles Snaking Through Fuselage Core
        show_cables = (b3 + 60 <= f < b4 + 15)
        cable_snake = max(
            0.40 * smootherstep(b3 + 70, b3 + 220, f),
            smootherstep(c_b3_wiring - 55, c_b3_wiring + 65, f),
        )
        for cb_obj in ctx["r1_cables"]:
            cb_obj.hide_render = not show_cables
            cb_obj.data.bevel_factor_end = cable_snake

        # 4. Beat 4: Gold Qatari 747 Cutaway -> Plush Gold Lounge -> Military Server Racks -> Warning Brackets -> Hangar
        q_cut_open = smootherstep(b4 + 22, b4 + 115, f) * (1.0 - smootherstep(c_b4_hangar - 10, c_b4_hangar + 30, f))
        q_bool = jets["Qatar"]["bool_mod"]
        q_cutter = jets["Qatar"]["cutter"]
        if q_bool and q_cutter:
            if q_cut_open > 0.005 and f < loop_start:
                if not q_bool.show_render:
                    q_bool.show_render = True
                new_q_loc = Vector((0.0, lerp(62.0, 4.0, q_cut_open), 10.45))
                if (q_cutter.location - new_q_loc).length > 1e-4:
                    q_cutter.location = new_q_loc
            elif q_bool.show_render:
                q_bool.show_render = False

        ctx["q_ribs"].hide_render = not (q_cut_open > 0.01)

        swap_t = smootherstep(c_b4_retro - 25, c_b4_retro + 45, f)
        if q_cut_open > 0.01 and swap_t < 0.99:
            ctx["q_lounge"].hide_render = False
            ctx["q_lounge"].location = (0.0, 0.0, -3.2 * swap_t)
            s_l = max(0.05, 1.0 - 0.85 * swap_t)
            ctx["q_lounge"].scale = (s_l, 1.0, s_l)
        else:
            ctx["q_lounge"].hide_render = True

        show_racks = (q_cut_open > 0.01 and swap_t > 0.02)
        ctx["q_racks"].hide_render = not show_racks
        ctx["q_rack_leds"].hide_render = not show_racks
        if show_racks:
            ctx["q_racks"].location = (0.0, 0.0, lerp(5.5, 0.0, swap_t))

        # Flashing Red Warning Brackets on Empty Wing/Tail Countermeasure Hardpoints
        show_warn = (c_b4_def - 20 <= f < b5 + 10) and (f < loop_start)
        flash_on = (math.sin(2.0 * math.pi * (f - c_b4_def) / 8.0) > -0.25)
        warn_emit_node.default_value = 16.0 if flash_on else 2.5
        for wb in ctx["q_warn_brackets"]:
            wb.hide_render = not show_warn
            wb.rotation_euler = (0.0, 0.0, 0.04 * (f - c_b4_def))

        # Sliding Dark Wireframe Texas Hangar Doors around Qatari 747
        show_hangar = (c_b4_hangar - 35 <= f < b5 + 18) and (f < loop_start)
        hgr_close = smootherstep(c_b4_hangar - 25, b5 - 4, f)
        ctx["q_hangar_shell"].hide_render = not show_hangar
        for dobj, dwire, sign in ctx["q_hangar_doors"]:
            dobj.hide_render = not show_hangar
            dwire.hide_render = not show_hangar
            dobj.location = (sign * lerp(52.0, 17.2, hgr_close), 39.5, 0.0)

        # 5. Beat 5: Two Lufthansa Silver/Yellow 747s — All 8 Turbofan Engines & Both Cockpit Windshields Detach!
        if b5 + 35 <= f < loop_start:
            det_eng = smootherstep(b5 + 45, b5 + 195, f)
            det_ck = smootherstep(b5 + 95, b5 + 235, f)
        elif f >= loop_start:
            det_eng = 1.0 - loop_t
            det_ck = 1.0 - loop_t
        else:
            det_eng = 0.0
            det_ck = 0.0

        eng_lifts = [13.5, 11.2, 11.2, 13.5]
        ck_lift = 10.8
        for lname in ("Lufthansa_1", "Lufthansa_2"):
            ljet = jets[lname]
            for e_i, e_obj in enumerate(ljet["engines"]):
                e_obj.location = (0.0, 3.2 * det_eng, eng_lifts[e_i] * det_eng)
            ljet["cockpit"].location = (0.0, 1.8 * det_ck, ck_lift * det_ck)

        show_leaders = (det_eng > 0.04) and (f < loop_start + 8)
        for ld_obj, kind, idx_e in ctx["luf_leaders"]:
            if not show_leaders:
                ld_obj.hide_render = True
            else:
                amt = det_eng if kind == "eng" else det_ck
                if amt <= 0.04:
                    ld_obj.hide_render = True
                else:
                    ld_obj.hide_render = False
                    target_h = (eng_lifts[idx_e] if kind == "eng" else ck_lift) * amt
                    ld_obj.scale = (1.0, 1.0, max(0.2, target_h))

    return apply_scene_state


# ---------------------------------------------------------------------------
# Safe-Zone Projection Diagnostic & Render Entrypoint
# ---------------------------------------------------------------------------

def report_safe_zone(scene, cam, target_pos: Vector, frame: int):
    bpy.context.view_layer.update()
    ndc = world_to_camera_view(scene, cam, target_pos)
    px_x = ndc.x * scene.render.resolution_x
    px_y = (1.0 - ndc.y) * scene.render.resolution_y
    scale = scene.render.resolution_y / 1920.0
    print(f"[SAFE-ZONE] Frame {frame:4d}: hero target pixel=({px_x:6.1f}, {px_y:6.1f}) "
          f"(1920-equiv y={px_y/scale:6.1f}px | safe zone: 380..1320px)")


def parse_cli():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []

    p = argparse.ArgumentParser()
    p.add_argument("timing_json", help="Path to timing.json")
    p.add_argument("output_dir", help="Directory for rendered PNG frames")
    p.add_argument("--width", type=int, default=1080)
    p.add_argument("--height", type=int, default=1920)
    p.add_argument("--frames", type=str, default="", help="Comma-separated frame list for sanity check")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=0)
    return p.parse_args(argv)


def main():
    args = parse_cli()
    timing_path = Path(args.timing_json).resolve()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    timing = json.loads(timing_path.read_text(encoding="utf-8"))
    end_frame = int(timing["end_frame"])

    print(f"[SCENE] Building 5-jet Boeing 747 engineering cutaway scene ({args.width}x{args.height}, 1..{end_frame})...")
    ctx = build_full_scene(args.width, args.height)
    scene = ctx["scene"]
    scene.frame_start = 1
    scene.frame_end = end_frame

    apply_scene_state = make_animator(ctx, timing)

    if args.frames:
        frame_list = [int(x.strip()) for x in args.frames.split(",") if x.strip()]
    else:
        s_f = args.start if args.start > 0 else 1
        e_f = args.end if args.end > 0 else end_frame
        frame_list = list(range(s_f, e_f + 1))

    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    t0 = time.time()
    total = len(frame_list)
    try:
        for idx, f in enumerate(frame_list, 1):
            out_png = out_dir / f"frame_{f:04d}.png"
            # Resume support if interrupted
            if not args.frames and out_png.exists() and out_png.stat().st_size > 10000:
                continue

            apply_scene_state(f)
            scene.frame_set(1 if f == end_frame else f)
            if args.frames:
                report_safe_zone(scene, ctx["cam"], ctx["cam_target"].location, f)
            scene.render.filepath = str(out_png)

            sys.stdout.flush()
            saved_fd = os.dup(1)
            os.dup2(devnull_fd, 1)
            try:
                bpy.ops.render.render(write_still=True)
            finally:
                os.dup2(saved_fd, 1)
                os.close(saved_fd)

            if idx == 1 or idx % 40 == 0 or idx == total:
                elapsed = time.time() - t0
                rate = idx / max(0.001, elapsed)
                rem = (total - idx) / max(0.001, rate)
                print(f"[RENDER {s_f if not args.frames else 'SANITY'}] {idx}/{total} (frame {f:04d}) | {rate:.2f} fps | elapsed {elapsed:.1f}s | ETA {rem/60.0:.1f}m", flush=True)
    finally:
        os.close(devnull_fd)


if __name__ == "__main__":
    main()
