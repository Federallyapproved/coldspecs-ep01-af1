#!/usr/bin/env python3
"""
Convert GPL-2.0 FlightGear Boeing 747-200 AC3D (.ac) mesh into a clean multi-object Wavefront OBJ (747.obj).
Preserves all 183 named aircraft sub-parts (Fuselage, Cockpit, Engine1..4, EngineFan.1..4, Wings, Gear, Doors).
"""
import math
import sys
from pathlib import Path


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
    with ac_path.open("r", errors="ignore") as f:
        lines = [l.rstrip("\r\n") for l in f]

    idx = 0
    n = len(lines)

    def parse_object(parent_loc=(0.0, 0.0, 0.0), parent_rot=(1, 0, 0, 0, 1, 0, 0, 0, 1)):
        nonlocal idx
        obj_type = lines[idx].split()[1]
        idx += 1

        name = "unnamed"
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
                idx += 2  # skip data line
            elif cmd == "texture" or cmd == "texrep" or cmd == "texoff" or cmd == "crease" or cmd == "url" or cmd == "subdiv":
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
                    # Only keep polygon surfaces (type 0 = polygon; ignore lines/line-loops)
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
            wv = (world_loc[0] + rv[0], world_loc[1] + rv[1], world_loc[2] + rv[2])
            world_verts.append(wv)

        results = []
        if world_verts and surfs:
            results.append((name, world_verts, surfs))

        for _ in range(kids_count):
            while idx < n and not lines[idx].strip().startswith("OBJECT"):
                idx += 1
            if idx < n:
                results.extend(parse_object(world_loc, world_rot))
        return results

    while idx < n and not lines[idx].strip().startswith("OBJECT"):
        idx += 1

    return parse_object()


def export_obj(objects, obj_path: Path):
    """
    Export in standard Wavefront OBJ (Y-up, -Z forward) so Blender's OBJ importer
    (forward_axis='NEGATIVE_Z', up_axis='Y') places the 747 cleanly with:
      Nose pointing -Y (or we orient nose along -Y, wings along +/-X, +Z up in Blender!).
    Let's check AC3D coordinates first:
      AC3D: -X is Nose, +X is Tail, +Y is Up, +Z is Right Wing.
      If we map AC3D (x, y, z) -> OBJ (z, y, x):
        Right-handed check: det([[0,0,1],[0,1,0],[1,0,0]]) = -1 (flips winding! Let's avoid reflection!)
      Better right-handed rotation around Y by -90 deg:
        OBJ_X = -AC_Z  (Left/Right wing: AC +Z Right Wing -> -X, AC -Z Left Wing -> +X; wait: if Nose is -Z in OBJ:
                        Looking toward -Z (forward), Right Wing is +X!
                        Let's check: Rotate AC (-X forward, +Y up, +Z right) around +Y by +90 deg:
                        new_X = +AC_Z (Right wing = +X)
                        new_Y = +AC_Y (Up = +Y)
                        new_Z = +AC_X (Tail = +Z, Nose = -Z!)
                        Check determinant of [[0,0,1],[0,1,0],[1,0,0]] -> wait:
                        e_x_new = (0,0,1), e_y_new = (0,1,0), e_z_new = (-1,0,0)?
                        Let's check cross product: (+Z_ac) x (+Y_ac) = -X_ac!
                        Wait: in right-handed coords, X x Y = Z:
                        If X_obj = +Z_ac (right wing) and Y_obj = +Y_ac (up), then X_obj x Y_obj = Z_ac x Y_ac = -X_ac!
                        Then Z_obj = -X_ac means Nose (-X_ac) is +Z_obj, Tail (+X_ac) is -Z_obj!
                        Whereas if X_obj = -Z_ac (left wing) and Y_obj = +Y_ac (up), X_obj x Y_obj = (-Z_ac) x Y_ac = +X_ac (Tail = +Z_obj, Nose = -Z_obj)!
                        Let's check in AC3D itself: AC3D has X_ac = Tail (+X), Y_ac = Up (+Y), so X_ac x Y_ac = +Z_ac!
                        That means in AC3D, facing -X (out the cockpit), +Y is Up, and your RIGHT hand is -Z_ac (or +Z_ac? Facing -X: (-X) x (+Y) = -Z, so Right Wing is +Z_ac? Wait: forward x up = right! (-X) x (+Y) = -Z! So -Z is Right Wing and +Z is Left Wing!).
                        Either way, rotating around Y by -90 deg is a pure proper rotation (det = +1):
                          X_obj = -Z_ac
                          Y_obj = +Y_ac
                          Z_obj = +X_ac
                        det([[0, 0, -1], [0, 1, 0], [1, 0, 0]]) = -1 * (0 - 1) = +1!
                        Pure rotation! Winding order is 100% preserved, Nose (-X_ac) becomes -Z_obj, Tail (+X_ac) becomes +Z_obj, Up (+Y_ac) stays +Y_obj!
    """
    # Also shift Y so the lowest tire touches Y = 0.0, and center Z around fuselage midpoint!
    all_pts = [(-v[2], v[1], v[0]) for _, verts, _ in objects for v in verts]
    min_x = min(p[0] for p in all_pts)
    max_x = max(p[0] for p in all_pts)
    min_y = min(p[1] for p in all_pts)
    max_y = max(p[1] for p in all_pts)
    min_z = min(p[2] for p in all_pts)
    max_z = max(p[2] for p in all_pts)
    mid_z = 0.5 * (min_z + max_z)

    print(f"Raw rotated bounds: X=[{min_x:.2f}, {max_x:.2f}], Y=[{min_y:.2f}, {max_y:.2f}], Z=[{min_z:.2f}, {max_z:.2f}]")

    v_offset = 1
    vt_offset = 1
    seen_names = {}

    with obj_path.open("w") as out:
        out.write("# GPL-2.0 Boeing 747 multi-part mesh converted from FlightGear 747-200\n")
        for name, verts, surfs in objects:
            count = seen_names.get(name, 0)
            seen_names[name] = count + 1
            unique_name = name if count == 0 else f"{name}.{count:03d}"
            clean_name = unique_name.replace(" ", "_")
            out.write(f"o {clean_name}\n")

            for vx, vy, vz in verts:
                ox = -vz
                oy = vy - min_y  # lowest gear wheel sits at Y=0 (Z=0 in Blender)
                oz = vx - mid_z  # centered nose-to-tail at origin
                out.write(f"v {ox:.5f} {oy:.5f} {oz:.5f}\n")

            for _, _, refs in surfs:
                for _, u, v_tex in refs:
                    out.write(f"vt {u:.5f} {v_tex:.5f}\n")

            local_vt = vt_offset
            for flags, _, refs in surfs:
                face_tokens = []
                for idx_v, _, _ in refs:
                    face_tokens.append(f"{v_offset + idx_v}/{local_vt}")
                    local_vt += 1
                out.write("f " + " ".join(face_tokens) + "\n")

            v_offset += len(verts)
            vt_offset = local_vt

    print(f"Exported {len(objects)} objects to {obj_path} (ground-aligned, centered).")


if __name__ == "__main__":
    ac_file = Path("/tmp/fg747/Models/boeing747-200.ac")
    obj_file = Path("/home/antigravity/747.obj")
    objs = parse_ac(ac_file)
    export_obj(objs, obj_file)
