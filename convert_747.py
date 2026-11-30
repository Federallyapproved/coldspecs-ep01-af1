#!/usr/bin/env python3
"""
Convert GPL-2.0 FlightGear Boeing 747-8 Intercontinental (747-8i.ac + 747-8i_gear.ac)
into a clean, UV-mapped, multi-part Wavefront OBJ (747.obj) + glTF binary (747.glb),
and generate studio-grade 2048x1024 UV livery & GEnx turbofan textures in assets_747_8i/.
"""
import math
import shutil
import subprocess
import sys
from pathlib import Path
from PIL import Image, ImageChops, ImageDraw, ImageFont


SRC_DIR = Path("/tmp/fg_747_8i/Models")
ASSET_DIR = Path("/home/antigravity/assets_747_8i")
LIV_DIR = ASSET_DIR / "liveries"


def mat3_mul_vec(m, v):
    return (
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    )


def mat3_mul(a, b):
    return (
        a[0]*b[0] + a[1]*b[3] + a[2]*b[6], a[0]*b[1] + a[1]*b[4] + a[2]*b[7], a[0]*b[2] + a[1]*b[5] + a[2]*b[8],
        a[3]*b[0] + a[4]*b[3] + a[5]*b[6], a[3]*b[1] + a[4]*b[4] + a[5]*b[7], a[3]*b[2] + a[4]*b[5] + a[5]*b[8],
        a[6]*b[0] + a[7]*b[3] + a[8]*b[6], a[6]*b[1] + a[7]*b[4] + a[8]*b[7], a[6]*b[2] + a[7]*b[5] + a[8]*b[8],
    )


def parse_ac(ac_path: Path):
    lines = ac_path.read_text(errors="ignore").splitlines()
    idx = 0
    n = len(lines)

    def parse_object(parent_loc=(0.0, 0.0, 0.0), parent_rot=(1, 0, 0, 0, 1, 0, 0, 0, 1)):
        nonlocal idx
        idx += 1
        name = "unnamed"
        tex = None
        loc = (0.0, 0.0, 0.0)
        rot = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        verts = []
        surfs = []
        kids_count = 0

        while idx < n:
            line = lines[idx].strip()
            if not line:
                idx += 1
                continue
            parts = line.split()
            cmd = parts[0]

            if cmd == "name":
                name = line.split('"', 1)[1].rsplit('"', 1)[0]
                idx += 1
            elif cmd == "data":
                idx += 2
            elif cmd == "texture":
                tex = line.split('"', 1)[1].rsplit('"', 1)[0]
                idx += 1
            elif cmd in ("texrep", "texoff", "crease", "url", "subdiv"):
                idx += 1
            elif cmd == "loc":
                loc = (float(parts[1]), float(parts[2]), float(parts[3]))
                idx += 1
            elif cmd == "rot":
                rot = tuple(float(x) for x in parts[1:10])
                idx += 1
            elif cmd == "numvert":
                nv = int(parts[1])
                idx += 1
                for _ in range(nv):
                    vp = lines[idx].split()
                    verts.append((float(vp[0]), float(vp[1]), float(vp[2])))
                    idx += 1
            elif cmd == "numsurf":
                ns = int(parts[1])
                idx += 1
                for _ in range(ns):
                    surf_flags = 0
                    mat_id = 0
                    refs = []
                    while idx < n:
                        sl = lines[idx].strip()
                        if not sl:
                            idx += 1
                            continue
                        sp = sl.split()
                        if sp[0] == "SURF":
                            surf_flags = int(sp[1], 16)
                            idx += 1
                        elif sp[0] == "mat":
                            mat_id = int(sp[1])
                            idx += 1
                        elif sp[0] == "refs":
                            nr = int(sp[1])
                            idx += 1
                            for _ in range(nr):
                                rp = lines[idx].split()
                                refs.append((int(rp[0]), float(rp[1]), float(rp[2])))
                                idx += 1
                            break
                        else:
                            idx += 1
                    if (surf_flags & 0x0F) == 0 and len(refs) >= 3:
                        surfs.append((surf_flags, mat_id, refs))
            elif cmd == "kids":
                kids_count = int(parts[1])
                idx += 1
                break
            else:
                idx += 1

        world_rot = mat3_mul(parent_rot, rot)
        rot_loc = mat3_mul_vec(parent_rot, loc)
        world_loc = (
            parent_loc[0] + rot_loc[0],
            parent_loc[1] + rot_loc[1],
            parent_loc[2] + rot_loc[2],
        )

        world_verts = []
        for v in verts:
            rv = mat3_mul_vec(world_rot, v)
            world_verts.append((world_loc[0] + rv[0], world_loc[1] + rv[1], world_loc[2] + rv[2]))

        results = []
        if world_verts and surfs:
            results.append((name, tex, world_verts, surfs))

        for _ in range(kids_count):
            while idx < n and not lines[idx].strip().startswith("OBJECT"):
                idx += 1
            if idx < n:
                results.extend(parse_object(world_loc, world_rot))
        return results

    while idx < n and not lines[idx].strip().startswith("OBJECT"):
        idx += 1
    return parse_object()


def stage_assets_and_build_liveries():
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    LIV_DIR.mkdir(parents=True, exist_ok=True)

    if SRC_DIR.exists():
        for fname in (
            "747-8i.ac", "747-8i_gear.ac", "fuselage.png", "wings.png",
            "turbofan.png", "cockpit.png", "carpet.png",
            "747-8i_gear_t.png", "747-8i_tire1.png", "747-8i_tire2.png", "747-8i_tire3.png",
        ):
            src = SRC_DIR / fname
            if src.exists():
                shutil.copy2(src, ASSET_DIR / fname)

        liv_src = SRC_DIR / "Liveries" / "748I"
        for src_nm, dst_nm in (
            ("AF1.png", "af1_fuselage.png"),
            ("AF1_turbofan.png", "af1_turbofan.png"),
            ("DLH_fuselage.png", "lufthansa_1_fuselage.png"),
            ("DLH_turbofan.png", "lufthansa_turbofan.png"),
            ("DLH_2018.png", "dlh_2018_raw.png"),
        ):
            s = liv_src / src_nm
            if s.exists():
                shutil.copy2(s, LIV_DIR / dst_nm)

    base_fuse = Image.open(ASSET_DIR / "fuselage.png").convert("RGB")
    base_tf = Image.open(ASSET_DIR / "turbofan.png").convert("RGB")
    w, h = base_fuse.size  # 2048 x 1024

    # Fix DLH_2018 black background outside UV islands so seam filtering never bleeds black
    dlh18_raw_path = LIV_DIR / "dlh_2018_raw.png"
    if dlh18_raw_path.exists():
        dlh18 = Image.open(dlh18_raw_path).convert("RGB")
        px_raw = dlh18.load()
        dlh18_clean = dlh18.copy()
        px_out = dlh18_clean.load()
        for y in range(h):
            for x in range(w):
                r, g, b = px_raw[x, y]
                if r < 4 and g < 4 and b < 4:
                    # Only replace pure (0,0,0) background outside tail/fuselage islands
                    br, bg_c, bb = base_fuse.getpixel((x, y))
                    if abs(br - 192) <= 3 and abs(bg_c - 192) <= 3 and abs(bb - 192) <= 3:
                        px_out[x, y] = (192, 192, 192)
        # Restore crisp cabin window icons from DLH_fuselage
        dlh1 = Image.open(LIV_DIR / "lufthansa_1_fuselage.png").convert("RGB")
        win_patch = dlh1.crop((8, 245, 120, 315))
        dlh18_clean.paste(win_patch, (8, 245))
        dlh18_clean.save(LIV_DIR / "lufthansa_2_fuselage.png")

    font_path = "/usr/share/fonts/opentype/montserrat/Montserrat-ExtraBold.otf"
    if not Path(font_path).exists():
        font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    f_big = ImageFont.truetype(font_path, 54)
    f_med = ImageFont.truetype(font_path, 32)
    f_tail = ImageFont.truetype(font_path, 40)

    win_icon = base_fuse.crop((8, 245, 120, 315))

    # 1. Clean Boeing Everett Factory Zinc-Chromate Green Primer (primer_fuselage.png)
    primer_tint = Image.new("RGB", (w, h), (192, 192, 192))
    d = ImageDraw.Draw(primer_tint)
    # Fuselage & crown chromate green panels with realistic aerospace panel-shade variation
    d.rectangle([0, 10, w, 560], fill=(96, 152, 104))
    panel_shades = [(86, 140, 95), (108, 164, 114), (78, 130, 88), (118, 172, 120)]
    for i, x0 in enumerate(range(40, w - 40, 110)):
        d.rectangle([x0, 18, x0 + 52, 238], fill=panel_shades[i % len(panel_shades)])
        d.rectangle([x0, 330, x0 + 52, 552], fill=panel_shades[(i + 2) % len(panel_shades)])
        d.line([(x0, 18), (x0, 552)], fill=(68, 112, 76), width=2)
    # Radome tan/composite nose tip (left of port strip, right of starboard strip)
    d.ellipse([-55, 70, 85, 205], fill=(214, 196, 152))
    d.ellipse([w - 85, 385, w + 55, 520], fill=(214, 196, 152))
    # Tail fin chromate green + yellow primer composite leading/trailing rudder
    d.rectangle([0, 560, w, h], fill=(92, 148, 100))
    d.polygon([(590, 565), (805, 565), (660, 1015), (460, 1015)], fill=(198, 206, 82))
    d.polygon([(1240, 565), (1455, 565), (1585, 1015), (1385, 1015)], fill=(198, 206, 82))
    d.rectangle([980, 585, 1095, 1020], fill=(198, 206, 82))
    primer_img = ImageChops.multiply(base_fuse, primer_tint)
    primer_img.paste(win_icon, (8, 245))
    primer_img.save(LIV_DIR / "primer_fuselage.png")

    primer_tf = base_tf.copy()
    dtf = ImageDraw.Draw(primer_tf)
    tf_tint = Image.new("RGB", base_tf.size, (255, 255, 255))
    dt = ImageDraw.Draw(tf_tint)
    dt.rectangle([0, 0, 610, 420], fill=(110, 162, 116))
    dt.rectangle([0, 600, 610, 1020], fill=(110, 162, 116))
    ImageChops.multiply(primer_tf, tf_tint).save(LIV_DIR / "primer_turbofan.png")

    # 2. Russian Transaero Airlines 747-8I (transaero_fuselage.png & transaero_mojave_fuselage.png)
    tso_overlay = Image.new("RGB", (w, h), (252, 253, 255))
    dtso = ImageDraw.Draw(tso_overlay)
    # Cobalt-blue lower belly + crimson cheatline on port (y ~ 180..240) and starboard (y ~ 490..555)
    dtso.rectangle([0, 186, w, 245], fill=(18, 62, 148))
    dtso.rectangle([0, 174, w, 186], fill=(208, 22, 36))
    dtso.rectangle([0, 496, w, 558], fill=(18, 62, 148))
    dtso.rectangle([0, 484, w, 496], fill=(208, 22, 36))
    # Tail fin: Crisp white fin with bold iconic Transaero Crimson Red + Cobalt Blue sweeping diagonal bands
    dtso.polygon([(40, 995), (390, 565), (545, 565), (235, 995)], fill=(208, 22, 36))
    dtso.polygon([(250, 995), (560, 565), (710, 565), (440, 995)], fill=(18, 62, 148))
    dtso.polygon([(2008, 995), (1658, 565), (1503, 565), (1813, 995)], fill=(208, 22, 36))
    dtso.polygon([(1798, 995), (1488, 565), (1338, 565), (1608, 995)], fill=(18, 62, 148))
    dtso.rectangle([980, 585, 1095, 1020], fill=(18, 62, 148))
    dtso.text((310, 74), "TRANSAERO", fill=(18, 62, 148), font=f_big)
    dtso.text((1355, 386), "TRANSAERO", fill=(18, 62, 148), font=f_big)
    dtso.text((1440, 138), "EI-FBC", fill=(40, 48, 64), font=f_med)
    dtso.text((495, 450), "EI-FBC", fill=(40, 48, 64), font=f_med)
    tso_img = ImageChops.multiply(base_fuse, tso_overlay)
    tso_img.paste(win_icon, (8, 245))
    tso_img.save(LIV_DIR / "transaero_fuselage.png")

    # Mojave Boneyard "Stranded Unpainted / White-Tail Transaero" 747-8I:
    # Unpainted white/primer fuselage patchwork + Transaero tail fin + N894BA storage registration!
    moj_overlay = Image.new("RGB", (w, h), (242, 240, 234))
    dmoj = ImageDraw.Draw(moj_overlay)
    # Green primer nose radome & wing-root fairing / rudder sections + subtle desert dust tint on belly
    dmoj.ellipse([-45, 72, 92, 206], fill=(112, 162, 114))
    dmoj.ellipse([w - 92, 384, w + 45, 518], fill=(112, 162, 114))
    dmoj.rectangle([760, 175, 1220, 242], fill=(124, 168, 122))
    dmoj.rectangle([820, 486, 1280, 555], fill=(124, 168, 122))
    dmoj.rectangle([0, 198, w, 244], fill=(214, 206, 194))
    dmoj.rectangle([0, 508, w, 556], fill=(214, 206, 194))
    # Transaero tail branding still on vertical stabilizer
    dmoj.polygon([(40, 995), (390, 565), (545, 565), (235, 995)], fill=(208, 22, 36))
    dmoj.polygon([(250, 995), (560, 565), (710, 565), (440, 995)], fill=(18, 62, 148))
    dmoj.polygon([(2008, 995), (1658, 565), (1503, 565), (1813, 995)], fill=(208, 22, 36))
    dmoj.polygon([(1798, 995), (1488, 565), (1338, 565), (1608, 995)], fill=(18, 62, 148))
    dmoj.text((330, 82), "TRANSAERO", fill=(155, 164, 182), font=f_big)
    dmoj.text((1355, 394), "TRANSAERO", fill=(155, 164, 182), font=f_big)
    dmoj.text((1440, 138), "N894BA", fill=(65, 65, 65), font=f_med)
    dmoj.text((495, 450), "N894BA", fill=(65, 65, 65), font=f_med)
    moj_img = ImageChops.multiply(base_fuse, moj_overlay)
    moj_img.paste(win_icon, (8, 245))
    moj_img.save(LIV_DIR / "transaero_mojave_fuselage.png")

    tso_tf_tint = Image.new("RGB", base_tf.size, (255, 255, 255))
    dt2 = ImageDraw.Draw(tso_tf_tint)
    dt2.rectangle([0, 0, 610, 420], fill=(208, 28, 38))
    dt2.rectangle([0, 600, 610, 1020], fill=(242, 244, 248))
    ImageChops.multiply(base_tf.copy(), tso_tf_tint).save(LIV_DIR / "transaero_turbofan.png")

    # 3. Qatar Amiri Flight Royal VVIP 747-8KB BBJ (qatar_fuselage.png & qatar_turbofan.png)
    qat_overlay = Image.new("RGB", (w, h), (252, 249, 242))
    dqat = ImageDraw.Draw(qat_overlay)
    # Warm champagne-gold lower fuselage + sweeping Royal Gold & Qatari Maroon dual cheatlines
    dqat.rectangle([0, 182, w, 245], fill=(226, 198, 142))
    dqat.rectangle([0, 162, w, 174], fill=(214, 162, 46))   # Metallic Royal Gold stripe
    dqat.rectangle([0, 174, w, 185], fill=(124, 20, 50))    # Qatari Royal Maroon stripe
    dqat.rectangle([0, 492, w, 556], fill=(226, 198, 142))
    dqat.rectangle([0, 472, w, 484], fill=(214, 162, 46))
    dqat.rectangle([0, 484, w, 495], fill=(124, 20, 50))
    # Tail fin: Qatari Royal Maroon & Metallic Champagne Gold diagonal royal crest bands
    dqat.rectangle([0, 560, w, h], fill=(124, 20, 50))
    dqat.polygon([(35, 995), (370, 565), (565, 565), (260, 995)], fill=(224, 176, 68))
    dqat.polygon([(2013, 995), (1678, 565), (1483, 565), (1788, 995)], fill=(224, 176, 68))
    dqat.text((315, 86), "QATAR AMIRI", fill=(124, 20, 50), font=f_med)
    dqat.text((1450, 398), "QATAR AMIRI", fill=(124, 20, 50), font=f_med)
    dqat.text((1440, 128), "A7-HBJ", fill=(124, 20, 50), font=f_tail)
    dqat.text((495, 440), "A7-HBJ", fill=(124, 20, 50), font=f_tail)
    qat_img = ImageChops.multiply(base_fuse, qat_overlay)
    qat_img.paste(win_icon, (8, 245))
    qat_img.save(LIV_DIR / "qatar_fuselage.png")

    qat_tf_tint = Image.new("RGB", base_tf.size, (255, 255, 255))
    dt3 = ImageDraw.Draw(qat_tf_tint)
    dt3.rectangle([0, 0, 610, 420], fill=(226, 186, 96))
    dt3.rectangle([0, 600, 610, 1020], fill=(246, 238, 220))
    ImageChops.multiply(base_tf.copy(), qat_tf_tint).save(LIV_DIR / "qatar_turbofan.png")

    print(f"Generated 747-8i UV liveries in {LIV_DIR}")


def classify_747_8i_part(name: str, tex: str, source_tag: str, ox_center: float) -> str:
    """Assign semantic prefix so Blender builds razor-sharp, artifact-free sub-assemblies."""
    nl = name.lower()
    if source_tag == "gear":
        if "wheel" in nl or nl.startswith("blg.l") or nl.startswith("blg.r") or nl.startswith("wlg.l") or nl.startswith("wlg.r"):
            return "TIRE"
        return "GEAR"

    # Exact 6-pane cockpit windshield glass
    if name == "cockpitshell_0_0":
        return "GLASS"
    if "wiper" in nl:
        return "WIPER"
    if tex == "cockpit.png" or name.startswith("cockpitshell") or "lav" in nl or name == "cockpitdoor" or tex == "carpet.png":
        return "COCKPIT"
    if name.startswith("fuselage_in") or name.startswith("cabinlighting") or name.endswith(".in"):
        return "INT"
    if name == "cabinwindows":
        return "WINDOWS"

    # Engine fan discs (kept separate per engine so they can spin!)
    if name.startswith("blades_"):
        if ox_center < -16.5:
            return "FAN1"
        elif ox_center < 0.0:
            return "FAN2"
        elif ox_center < 16.5:
            return "FAN3"
        else:
            return "FAN4"

    # Engine cowlings, chevrons, intakes, spinners, pylons
    is_eng = (tex == "turbofan.png") or any(
        k in nl for k in ("intake", "corpo_", "pin_", "turbofan", "line")
    )
    if is_eng:
        if ox_center < -16.5:
            return "ENG1"
        elif ox_center < 0.0:
            return "ENG2"
        elif ox_center < 16.5:
            return "ENG3"
        else:
            return "ENG4"

    if tex == "wings.png" or nl.startswith("wing"):
        return "WING"

    return "FUSE"


def export_747_8i_obj(obj_path: Path):
    airframe_objs = parse_ac(ASSET_DIR / "747-8i.ac")
    gear_objs = parse_ac(ASSET_DIR / "747-8i_gear.ac")

    combined = [(nm, tx, vs, ss, "air") for nm, tx, vs, ss in airframe_objs] + [
        (nm, tx, vs, ss, "gear") for nm, tx, vs, ss in gear_objs
    ]

    # Pure right-handed rotation from AC3D (-X nose, +Y up, +Z port) to OBJ (-Z nose, +Y up, -X port / +X stbd):
    #   ox = -vz, oy = vy, oz = vx
    all_pts = [(-v[2], v[1], v[0]) for _, _, verts, _, _ in combined for v in verts]
    min_x = min(p[0] for p in all_pts)
    max_x = max(p[0] for p in all_pts)
    min_y = min(p[1] for p in all_pts)
    max_y = max(p[1] for p in all_pts)
    min_z = min(p[2] for p in all_pts)
    max_z = max(p[2] for p in all_pts)
    mid_z = 0.5 * (min_z + max_z)

    print(
        f"Boeing 747-8I bounds: Wingspan={max_x - min_x:.2f}m, "
        f"Height={max_y - min_y:.2f}m, Length={max_z - min_z:.2f}m"
    )

    # Split symmetric engine meshes (such as 'turbofan_capa_noz', 'line', 'line.001') per polygon centroid ox
    expanded_objects = []
    for name, tex, verts, surfs, src_tag in combined:
        nl = name.lower()
        may_span_wings = (tex == "turbofan.png") or any(k in nl for k in ("turbofan", "line", "intake"))
        if may_span_wings and src_tag == "air":
            buckets = {}
            for sf, mid, refs in surfs:
                poly_ox = sum(-verts[r[0]][2] for r in refs) / len(refs)
                tag = classify_747_8i_part(name, tex, src_tag, poly_ox)
                buckets.setdefault(tag, []).append((sf, mid, refs))
            for tag, b_surfs in buckets.items():
                expanded_objects.append((f"{tag}__{name}", verts, b_surfs))
        else:
            avg_ox = sum(-v[2] for v in verts) / len(verts)
            tag = classify_747_8i_part(name, tex, src_tag, avg_ox)
            expanded_objects.append((f"{tag}__{name}", verts, surfs))

    v_offset = 1
    vt_offset = 1
    seen_names = {}

    with obj_path.open("w") as out:
        out.write("# GPL-2.0 Boeing 747-8 Intercontinental + 16-Wheel Gear (UV-preserved)\n")
        for raw_name, verts, surfs in expanded_objects:
            count = seen_names.get(raw_name, 0)
            seen_names[raw_name] = count + 1
            unique_name = raw_name if count == 0 else f"{raw_name}.{count:03d}"
            clean_name = unique_name.replace(" ", "_")
            out.write(f"o {clean_name}\n")

            for vx, vy, vz in verts:
                ox = -vz
                oy = vy - min_y
                oz = vx - mid_z
                out.write(f"v {ox:.5f} {oy:.5f} {oz:.5f}\n")

            for _, _, refs in surfs:
                for _, u, v_tex in refs:
                    out.write(f"vt {u:.5f} {v_tex:.5f}\n")

            local_vt = vt_offset
            for _, _, refs in surfs:
                tokens = []
                for idx_v, _, _ in refs:
                    tokens.append(f"{v_offset + idx_v}/{local_vt}")
                    local_vt += 1
                out.write("f " + " ".join(tokens) + "\n")

            v_offset += len(verts)
            vt_offset = local_vt

    print(f"Exported {len(expanded_objects)} tagged 747-8I sub-objects to {obj_path}")


def export_glb_via_blender(obj_path: Path, glb_path: Path):
    blender_code = (
        "import bpy\n"
        "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
        f"bpy.ops.wm.obj_import(filepath={str(obj_path)!r})\n"
        f"bpy.ops.export_scene.gltf(filepath={str(glb_path)!r}, export_format='GLB')\n"
    )
    clean_env = {k: v for k, v in __import__("os").environ.items() if not k.startswith("PYTHON") and not k.startswith("PYENV")}
    clean_env["PATH"] = "/usr/bin:/bin"
    subprocess.run(["/usr/bin/blender", "-b", "--python-expr", blender_code], env=clean_env, check=True)
    print(f"Exported binary glTF to {glb_path} ({glb_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    stage_assets_and_build_liveries()
    obj_out = Path("/home/antigravity/747.obj")
    glb_out = Path("/home/antigravity/747.glb")
    export_747_8i_obj(obj_out)
    export_glb_via_blender(obj_out, glb_out)
