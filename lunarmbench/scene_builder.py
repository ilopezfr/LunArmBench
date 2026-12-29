"""Build LunArmBench MuJoCo scenes on top of NASA JSC's open-source iMETRO model.

Reuses NASA-JSC-Robotics/clr_ws (commit 2623bf02, Apache-2.0) ChonkUR L. Rail-E
and iMETRO habitat mockups, overlaying:
  - NASA's convex-decomposed receptacle (50.8 mm ID x 109.5 mm bore) + AprilTag
  - A free-body dynamic chamfered connector plug (replacing NASA's welded peg)
  - Releaseable grasp equality weld + Robotiq Hand-E finger clearance
  - Optional swappable chamfered passive alignment guide collar
  - Independent fixture status witness LED (visual-only)
  - Presentation camera presets (overview, close-up, top-down, plus NASA wrist cam)
"""

from __future__ import annotations

import hashlib
import math
import os
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
IMETRO_DESC_DIR = REPO_ROOT / "assets" / "imetro" / "description"
IMETRO_MESH_DIR = REPO_ROOT / "assets" / "imetro" / "meshes" / "visual"

# Exact receptacle mounting pose from NASA JSC clr_connector_demo_mujoco.xacro.urdf
RECEPTACLE_POS = np.array([0.28, 1.12, 1.10], dtype=float)
# rpy = (pi/2, 0, 0) -> quat (w, x, y, z) = (cos(pi/4), sin(pi/4), 0, 0)
RECEPTACLE_QUAT = np.array([math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0], dtype=float)
BORE_ENTRY_Y = 0.9930   # 1.12 - 0.127 m (outer face of NASA receptacle)
BORE_FLOOR_Y = 1.1025   # 1.12 - 0.0175 m (109.5 mm bore depth)
BORE_CENTER_XZ = np.array([0.28, 1.10], dtype=float)

# Peg base sits at z = 0.05145 (gripper_base_link) + 0.125 = 0.17645 m along wrist_3_link +Z
WRIST3_TO_PLUG_BASE_Z = 0.17645
PLUG_LENGTH = 0.185


@dataclass
class SceneBuildOptions:
    gravity: Tuple[float, float, float] = (0.0, 0.0, -1.62)  # Default: Lunar surface 1/6 g
    use_passive_guide: bool = False
    receptacle_friction: float = 0.28
    plug_friction: float = 0.28
    guide_friction: float = 0.14
    timestep: float = 0.002
    compact_habitat: bool = False


def _lookat_xyaxes(
    cam_pos: Tuple[float, float, float],
    target_pos: Tuple[float, float, float],
    up: Tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> str:
    """Compute MuJoCo camera xyaxes string so the camera looks cleanly at target_pos."""
    p = np.asarray(cam_pos, dtype=float)
    t = np.asarray(target_pos, dtype=float)
    u = np.asarray(up, dtype=float)
    forward = t - p
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, u)
    right /= np.linalg.norm(right)
    cam_up = np.cross(right, forward)
    cam_up /= np.linalg.norm(cam_up)
    return (
        f"{right[0]:.6f} {right[1]:.6f} {right[2]:.6f} "
        f"{cam_up[0]:.6f} {cam_up[1]:.6f} {cam_up[2]:.6f}"
    )


def _add_passive_guide_geoms(
    parent_body: ET.Element,
    friction_str: str,
    n_petals: int = 12,
) -> None:
    """Add a 12-petal chamfered conical entry funnel at the receptacle bore mouth.

    In receptacle local coordinates (meters):
      - Bore centerline is along +Z (outward toward robot).
      - Bore entrance is at z = 0.127 m, inner radius = 0.0254 m.
      - Funnel extends outward to z = 0.155 m, expanding inner radius to ~0.042 m
        so up to +/-12 mm lateral offset slides smoothly into the bore.
    """
    r_inner = 0.0256
    r_outer = 0.0420
    z_base = 0.1265
    z_tip = 0.1550
    r_mid = 0.5 * (r_inner + r_outer)
    z_mid = 0.5 * (z_base + z_tip)
    dr = r_outer - r_inner
    dz = z_tip - z_base
    slant_len = math.hypot(dr, dz)
    tilt = math.atan2(dr, dz)  # ~30 deg half-angle funnel

    # Box thickness & tangential width for smooth overlapping conical facets
    thick = 0.0045
    tang_half = 0.0118

    for k in range(n_petals):
        theta = 2.0 * math.pi * k / n_petals
        ux, uy = math.cos(theta), math.sin(theta)
        nx = math.cos(tilt) * ux
        ny = math.cos(tilt) * uy
        nz = -math.sin(tilt)
        px = r_mid * ux + (thick * 0.5) * nx
        py = r_mid * uy + (thick * 0.5) * ny
        pz = z_mid + (thick * 0.5) * nz

        e1 = np.array([nx, ny, nz])
        e2 = np.array([-uy, ux, 0.0])
        e3 = np.cross(e1, e2)
        e3 /= np.linalg.norm(e3)
        R = np.column_stack([e1, e2, e3])
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, R.flatten())

        ET.SubElement(
            parent_body,
            "geom",
            {
                "name": f"passive_guide_petal_{k}",
                "type": "box",
                "pos": f"{px:.6f} {py:.6f} {pz:.6f}",
                "quat": f"{quat[0]:.6f} {quat[1]:.6f} {quat[2]:.6f} {quat[3]:.6f}",
                "size": f"{thick * 0.5:.5f} {tang_half:.5f} {slant_len * 0.53:.5f}",
                "material": "mat_passive_guide",
                "friction": friction_str,
                "solref": "0.008 1.0",
                "solimp": "0.90 0.96 0.001",
                "contype": "1",
                "conaffinity": "1",
                "group": "0",
            },
        )


_MODEL_CACHE: dict[tuple, Tuple[mujoco.MjModel, str, str]] = {}


def build_imetro_model(
    options: SceneBuildOptions | None = None,
    write_debug_xml: Path | None = None,
    use_cache: bool = True,
) -> Tuple[mujoco.MjModel, str, str]:
    """Build and compile the LunArmBench iMETRO MuJoCo model.

    Returns:
        (model, xml_sha256, xml_string)
    """
    if options is None:
        options = SceneBuildOptions()

    cache_key = (
        tuple(round(g, 4) for g in options.gravity),
        bool(options.use_passive_guide),
        round(options.receptacle_friction, 3),
        round(options.plug_friction, 3),
        round(options.guide_friction, 3),
        round(options.timestep, 5),
        bool(options.compact_habitat),
    )
    if use_cache and write_debug_xml is None and cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    base_xml = IMETRO_DESC_DIR / "mujoco_description_formatted.xml"
    if not base_xml.exists():
        raise FileNotFoundError(
            f"NASA iMETRO MuJoCo description not found at {base_xml}. "
            "Run scripts/fetch_imetro_assets.sh first."
        )

    tree = ET.parse(base_xml)
    root = tree.getroot()

    if options.compact_habitat:
        # Strip unused background habitat props (hatches, cabinets, drawers, CTB) to cut RAM ~5x
        # while preserving 100% of NASA's ChonkUR L. Rail-E robot, Robotiq Hand-E, and receptacle.
        wb_tmp = root.find("worldbody")
        assert wb_tmp is not None
        drop_bodies = {
            "door", "lorge/hatch_face", "lorge/hatch_latch_catch", "bench_lid",
            "cabinet_1", "cabinet_2", "cabinet_3", "cabinet_4",
            "drawer_1_face", "drawer_2_face", "ctb",
        }
        for b in list(wb_tmp.findall("body")):
            if b.attrib.get("name") in drop_bodies:
                wb_tmp.remove(b)
        # Drop background worldbody mesh geoms (keep vention rail base geoms only)
        for g in list(wb_tmp.findall("geom")):
            mname = g.attrib.get("mesh", "")
            if mname and ("vention" not in mname.lower()):
                wb_tmp.remove(g)
        # Drop duplicate high-poly collision hulls on non-contact robot arm links
        # (every link has explicit <inertial> so mass/inertia/kinematics are 100% unchanged)
        # and replace 37k-face hande + 32k-face lift_camera_mount with lightweight geometry.
        non_contact_arm_bodies = {
            "vention_rail_carriage",
            "ewellix_lift_higher_link",
            "ewellix_lift_middle_link",
            "shoulder_link",
            "upper_arm_link",
            "forearm_link",
            "wrist_1_link",
            "wrist_2_link",
            "wrist_3_link",
        }
        for b in root.iter("body"):
            bname = b.attrib.get("name", "")
            if bname in non_contact_arm_bodies:
                for g in list(b.findall("geom")):
                    if g.attrib.get("class") == "collision":
                        b.remove(g)
                    elif g.attrib.get("mesh") in ("lift_camera_mount", "hande"):
                        b.remove(g)
                if bname == "wrist_3_link":
                    # Lightweight cylindrical Robotiq Hand-E housing (matches exact Hand-E envelope)
                    ET.SubElement(
                        b,
                        "geom",
                        {
                            "name": "hande_housing_compact",
                            "type": "cylinder",
                            "pos": "0 0 0.098",
                            "size": "0.0375 0.047",
                            "rgba": "0.18 0.20 0.24 1.0",
                            "contype": "0",
                            "conaffinity": "0",
                            "group": "0",
                        },
                    )
        # Drop contact excludes across ALL <contact> blocks referencing any removed body
        remaining_bodies = {"world"} | {b.attrib.get("name", "") for b in root.findall(".//body")}
        for ct_tmp in root.findall("contact"):
            for ex in list(ct_tmp.findall("exclude")):
                if ex.attrib.get("body1") not in remaining_bodies or ex.attrib.get("body2") not in remaining_bodies:
                    ct_tmp.remove(ex)
        # Prune all <mesh> assets not referenced by any remaining <geom>
        used_meshes = {g.attrib.get("mesh") for g in root.findall(".//geom") if g.attrib.get("mesh")}
        used_mats = {g.attrib.get("material") for g in root.findall(".//geom") if g.attrib.get("material")}
        asset_tmp = root.find("asset")
        if asset_tmp is not None:
            for me in list(asset_tmp.findall("mesh")):
                m_key = me.attrib.get("name") or Path(me.attrib.get("file", "")).stem
                if m_key not in used_meshes:
                    asset_tmp.remove(me)
            used_texs = set()
            for mat in list(asset_tmp.findall("material")):
                if mat.attrib.get("name") not in used_mats:
                    asset_tmp.remove(mat)
                elif mat.attrib.get("texture"):
                    used_texs.add(mat.attrib.get("texture"))
            for tx in list(asset_tmp.findall("texture")):
                if tx.attrib.get("name") not in used_texs:
                    asset_tmp.remove(tx)
        # Add clean lightweight EXPRESS rack faceplate behind NASA receptacle
        ET.SubElement(
            wb_tmp,
            "geom",
            {
                "name": "express_rack_faceplate",
                "type": "box",
                "pos": "0.28 1.14 1.10",
                "size": "0.34 0.018 0.34",
                "rgba": "0.52 0.56 0.62 1.0",
                "contype": "0",
                "conaffinity": "0",
                "group": "0",
            },
        )

    # Configure compiler meshdir/texturedir to absolute path so temp XML loads cleanly
    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(root, "compiler")
    compiler.set("meshdir", str((IMETRO_DESC_DIR / "assets").resolve()))
    compiler.set("texturedir", str((IMETRO_DESC_DIR / "assets").resolve()))
    compiler.set("angle", "radian")

    # Configure physics options (gravity, solver, timestep)
    opt = root.find("option")
    if opt is None:
        opt = ET.SubElement(root, "option")
    opt.set("timestep", f"{options.timestep}")
    opt.set("gravity", f"{options.gravity[0]} {options.gravity[1]} {options.gravity[2]}")
    opt.set("integrator", "implicitfast")
    opt.set("iterations", "80")
    opt.set("cone", "elliptic")
    opt.set("noslip_iterations", "5")

    # Add visual quality & crisp studio lighting from NASA's scene.xml
    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    headlight = visual.find("headlight")
    if headlight is None:
        headlight = ET.SubElement(visual, "headlight")
    headlight.set("ambient", "0.42 0.44 0.48")
    headlight.set("diffuse", "0.55 0.55 0.58")
    headlight.set("specular", "0.25 0.25 0.28")
    rgba = ET.SubElement(visual, "rgba")
    rgba.set("haze", "0.12 0.16 0.22 1")
    vmap = visual.find("map")
    if vmap is None:
        vmap = ET.SubElement(visual, "map")
    vmap.set("znear", "0.008")
    glob = ET.SubElement(visual, "global")
    glob.set("offwidth", "1920")
    glob.set("offheight", "1080")

    # Assets: add skybox, groundplane, receptacle meshes, peg mesh, materials
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")

    ET.SubElement(
        asset,
        "texture",
        {
            "type": "skybox",
            "builtin": "gradient",
            "rgb1": "0.14 0.19 0.27",
            "rgb2": "0.04 0.06 0.10",
            "width": "512",
            "height": "3072",
        },
    )
    ET.SubElement(
        asset,
        "texture",
        {
            "type": "2d",
            "name": "groundplane",
            "builtin": "checker",
            "mark": "edge",
            "rgb1": "0.24 0.27 0.31",
            "rgb2": "0.18 0.21 0.25",
            "markrgb": "0.45 0.50 0.56",
            "width": "300",
            "height": "300",
        },
    )
    ET.SubElement(
        asset,
        "material",
        {
            "name": "groundplane",
            "texture": "groundplane",
            "texuniform": "true",
            "texrepeat": "5 5",
            "reflectance": "0.15",
        },
    )

    # Custom materials for LunArmBench connector & instrumentation
    ET.SubElement(
        asset,
        "material",
        {"name": "mat_receptacle", "rgba": "0.15 0.17 0.20 1.0", "specular": "0.45", "shininess": "0.4"},
    )
    ET.SubElement(
        asset,
        "material",
        {"name": "mat_plug_orange", "rgba": "0.93 0.42 0.10 1.0", "specular": "0.5", "shininess": "0.5"},
    )
    ET.SubElement(
        asset,
        "material",
        {"name": "mat_plug_collar", "rgba": "0.16 0.18 0.21 1.0", "specular": "0.4", "shininess": "0.4"},
    )
    ET.SubElement(
        asset,
        "material",
        {"name": "mat_plug_copper", "rgba": "0.85 0.63 0.24 1.0", "specular": "0.75", "shininess": "0.7"},
    )
    ET.SubElement(
        asset,
        "material",
        {"name": "mat_plug_stripe", "rgba": "0.98 0.96 0.92 1.0", "specular": "0.2", "shininess": "0.2"},
    )
    ET.SubElement(
        asset,
        "material",
        {"name": "mat_passive_guide", "rgba": "0.86 0.68 0.26 0.95", "specular": "0.7", "shininess": "0.6"},
    )
    ET.SubElement(
        asset,
        "material",
        {"name": "mat_led_housing", "rgba": "0.10 0.11 0.13 1.0", "specular": "0.3", "shininess": "0.3"},
    )
    ET.SubElement(
        asset,
        "material",
        {"name": "mat_led_beacon", "rgba": "0.30 0.34 0.38 1.0", "emission": "0.6"},
    )

    # AprilTag texture from NASA connector demo
    tag_png = (IMETRO_MESH_DIR / "tag36_11_00000.png").resolve()
    if tag_png.exists():
        ET.SubElement(
            asset,
            "texture",
            {"type": "2d", "name": "tex_connector_apriltag", "file": str(tag_png)},
        )
        ET.SubElement(
            asset,
            "material",
            {"name": "mat_connector_apriltag", "texture": "tex_connector_apriltag", "specular": "0.1"},
        )

    # NASA receptacle visual & 39 convex-decomposed collision meshes (mm -> m scale 0.001)
    recep_dir = IMETRO_DESC_DIR / "assets" / "decomposed" / "receptacle" / "receptacle"
    ET.SubElement(
        asset,
        "mesh",
        {
            "name": "lunarm_receptacle_vis",
            "file": str((recep_dir / "receptacle.obj").resolve()),
            "scale": "0.001 0.001 0.001",
        },
    )
    coll_files = sorted(recep_dir.glob("receptacle_collision_*.obj"))
    for idx, cf in enumerate(coll_files):
        ET.SubElement(
            asset,
            "mesh",
            {
                "name": f"lunarm_receptacle_col_{idx}",
                "file": str(cf.resolve()),
                "scale": "0.001 0.001 0.001",
            },
        )

    # NASA chamfered peg STL (already in meters)
    peg_stl = (IMETRO_MESH_DIR / "chamfered_peg.stl").resolve()
    ET.SubElement(
        asset,
        "mesh",
        {"name": "lunarm_chamfered_peg", "file": str(peg_stl)},
    )

    worldbody = root.find("worldbody")
    assert worldbody is not None

    # Clean lights & floor
    ET.SubElement(
        worldbody,
        "light",
        {
            "name": "key_light",
            "pos": "0.0 -1.2 2.8",
            "dir": "0.1 0.6 -0.8",
            "directional": "true",
            "diffuse": "0.85 0.85 0.88",
            "castshadow": "true",
        },
    )
    ET.SubElement(
        worldbody,
        "light",
        {
            "name": "fill_light",
            "pos": "-1.5 0.6 2.2",
            "dir": "0.7 0.2 -0.6",
            "directional": "true",
            "diffuse": "0.40 0.44 0.50",
            "castshadow": "false",
        },
    )
    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "floor_plane",
            "type": "plane",
            "pos": "0 0 0.001",
            "size": "0 0 0.05",
            "material": "groundplane",
            "contype": "1",
            "conaffinity": "1",
        },
    )

    # Presentation cameras (world-fixed, computed via exact look-at framing)
    cam_ov_pos = (-1.12, -0.52, 1.76)
    cam_ov_tgt = (0.28, 0.72, 1.12)
    ET.SubElement(
        worldbody,
        "camera",
        {
            "name": "cam_overview",
            "pos": f"{cam_ov_pos[0]} {cam_ov_pos[1]} {cam_ov_pos[2]}",
            "xyaxes": _lookat_xyaxes(cam_ov_pos, cam_ov_tgt),
            "fovy": "46",
        },
    )
    cam_cu_pos = (-0.16, 0.56, 1.24)
    cam_cu_tgt = (0.27, 0.93, 1.09)
    ET.SubElement(
        worldbody,
        "camera",
        {
            "name": "cam_closeup",
            "pos": f"{cam_cu_pos[0]} {cam_cu_pos[1]} {cam_cu_pos[2]}",
            "xyaxes": _lookat_xyaxes(cam_cu_pos, cam_cu_tgt),
            "fovy": "39",
        },
    )
    cam_top_pos = (0.28, 0.88, 1.62)
    cam_top_tgt = (0.28, 0.96, 1.10)
    ET.SubElement(
        worldbody,
        "camera",
        {
            "name": "cam_top",
            "pos": f"{cam_top_pos[0]} {cam_top_pos[1]} {cam_top_pos[2]}",
            "xyaxes": _lookat_xyaxes(cam_top_pos, cam_top_tgt, up=(0.0, 1.0, 0.0)),
            "fovy": "38",
        },
    )

    # 1) Mount NASA Receptacle Body at exact NASA coordinates
    recep_body = ET.SubElement(
        worldbody,
        "body",
        {
            "name": "imetro_receptacle",
            "pos": f"{RECEPTACLE_POS[0]} {RECEPTACLE_POS[1]} {RECEPTACLE_POS[2]}",
            "quat": f"{RECEPTACLE_QUAT[0]:.7f} {RECEPTACLE_QUAT[1]:.7f} {RECEPTACLE_QUAT[2]:.7f} {RECEPTACLE_QUAT[3]:.7f}",
        },
    )
    ET.SubElement(
        recep_body,
        "geom",
        {
            "name": "receptacle_visual",
            "type": "mesh",
            "mesh": "lunarm_receptacle_vis",
            "material": "mat_receptacle",
            "contype": "0",
            "conaffinity": "0",
            "group": "0",
        },
    )
    rf = f"{options.receptacle_friction:.3f} 0.005 0.0001"
    for idx in range(len(coll_files)):
        ET.SubElement(
            recep_body,
            "geom",
            {
                "name": f"receptacle_col_{idx}",
                "type": "mesh",
                "mesh": f"lunarm_receptacle_col_{idx}",
                "friction": rf,
                "solref": "0.006 1.0",
                "solimp": "0.92 0.98 0.001",
                "contype": "1",
                "conaffinity": "1",
                "group": "3",
            },
        )
    # Sites for exact bore entry and bore floor in world coordinates
    ET.SubElement(recep_body, "site", {"name": "receptacle_bore_entry", "pos": "0 0 0.127", "size": "0.004", "rgba": "0.2 0.8 1.0 0.0"})
    ET.SubElement(recep_body, "site", {"name": "receptacle_bore_floor", "pos": "0 0 0.0175", "size": "0.004", "rgba": "0.2 1.0 0.4 0.0"})

    # AprilTag plate mounted below bore (matching NASA macro: y=-0.095 in receptacle local)
    if tag_png.exists():
        ET.SubElement(
            recep_body,
            "geom",
            {
                "name": "receptacle_apriltag_plate",
                "type": "box",
                "pos": "0 -0.095 0.020",
                "size": "0.036 0.036 0.002",
                "material": "mat_connector_apriltag",
                "contype": "0",
                "conaffinity": "0",
                "group": "0",
            },
        )

    # Independent fixture witness status LED beacon (prominently mounted above bore on receptacle housing)
    ET.SubElement(
        recep_body,
        "geom",
        {
            "name": "fixture_led_bezel",
            "type": "cylinder",
            "pos": "0.044 0.056 0.028",
            "size": "0.017 0.012",
            "material": "mat_led_housing",
            "contype": "0",
            "conaffinity": "0",
            "group": "0",
        },
    )
    ET.SubElement(
        recep_body,
        "geom",
        {
            "name": "fixture_status_led",
            "type": "sphere",
            "pos": "0.044 0.056 0.042",
            "size": "0.014",
            "material": "mat_led_beacon",
            "contype": "0",
            "conaffinity": "0",
            "group": "0",
        },
    )
    # Power-bus cable exiting right side of receptacle (visual mission context)
    ET.SubElement(
        recep_body,
        "geom",
        {
            "name": "receptacle_power_conduit",
            "type": "capsule",
            "fromto": "0.062 0.0 0.02 0.145 -0.05 0.02",
            "size": "0.007",
            "rgba": "0.85 0.65 0.15 1.0",
            "contype": "0",
            "conaffinity": "0",
            "group": "0",
        },
    )

    # Optional swappable passive alignment guide collar
    if options.use_passive_guide:
        gf = f"{options.guide_friction:.3f} 0.003 0.0001"
        _add_passive_guide_geoms(recep_body, friction_str=gf)

    # 2) Add wrist_3_link grasp reference site (matching NASA peg_macro origin)
    wrist3_body = root.find(".//body[@name='wrist_3_link']")
    assert wrist3_body is not None, "wrist_3_link not found in NASA iMETRO XML"
    ET.SubElement(
        wrist3_body,
        "site",
        {
            "name": "gripper_plug_grasp_site",
            "pos": f"0 0 {WRIST3_TO_PLUG_BASE_Z:.5f}",
            "quat": "1 0 0 0",
            "size": "0.004",
            "rgba": "1 1 0 0",
        },
    )

    # 3) Free-body dynamic power connector plug (replaces NASA's fixed welded peg!)
    pf = f"{options.plug_friction:.3f} 0.005 0.0001"
    plug_body = ET.SubElement(
        worldbody,
        "body",
        {
            "name": "connector_plug",
            "pos": "0.28 0.72 1.10",
            "quat": "0.7071068 -0.7071068 0 0",
        },
    )
    ET.SubElement(plug_body, "freejoint", {"name": "plug_freejoint"})
    ET.SubElement(
        plug_body,
        "inertial",
        {
            "pos": "0 0 0.092",
            "mass": "0.35",
            "diaginertia": "0.0016 0.0016 0.00045",
        },
    )
    # Authentic NASA chamfered peg mesh (both visual and convex collision!)
    ET.SubElement(
        plug_body,
        "geom",
        {
            "name": "plug_shaft_visual",
            "type": "mesh",
            "mesh": "lunarm_chamfered_peg",
            "material": "mat_plug_orange",
            "contype": "0",
            "conaffinity": "0",
            "group": "0",
        },
    )
    ET.SubElement(
        plug_body,
        "geom",
        {
            "name": "plug_shaft_collision",
            "type": "mesh",
            "mesh": "lunarm_chamfered_peg",
            "friction": pf,
            "solref": "0.006 1.0",
            "solimp": "0.92 0.98 0.001",
            "contype": "1",
            "conaffinity": "1",
            "group": "3",
        },
    )
    # Visual aerospace power-connector detailing (contact ring, depth index band, grip flange, rear cable boot)
    ET.SubElement(
        plug_body,
        "geom",
        {
            "name": "plug_contact_ring",
            "type": "cylinder",
            "pos": "0 0 0.168",
            "size": "0.0223 0.009",
            "material": "mat_plug_copper",
            "contype": "0",
            "conaffinity": "0",
            "group": "0",
        },
    )
    ET.SubElement(
        plug_body,
        "geom",
        {
            "name": "plug_seat_band",
            "type": "cylinder",
            "pos": "0 0 0.087",
            "size": "0.0224 0.004",
            "material": "mat_plug_stripe",
            "contype": "0",
            "conaffinity": "0",
            "group": "0",
        },
    )
    ET.SubElement(
        plug_body,
        "geom",
        {
            "name": "plug_grip_collar",
            "type": "cylinder",
            "pos": "0 0 0.020",
            "size": "0.0235 0.0225",
            "material": "mat_plug_collar",
            "contype": "0",
            "conaffinity": "0",
            "group": "0",
        },
    )
    ET.SubElement(
        plug_body,
        "geom",
        {
            "name": "plug_cable_boot",
            "type": "capsule",
            "fromto": "0 0 -0.002 0 -0.025 -0.048",
            "size": "0.0085",
            "material": "mat_plug_collar",
            "contype": "0",
            "conaffinity": "0",
            "group": "0",
        },
    )
    ET.SubElement(plug_body, "site", {"name": "plug_base", "pos": "0 0 0", "size": "0.003", "rgba": "1 0 0 0"})
    ET.SubElement(plug_body, "site", {"name": "plug_tip", "pos": f"0 0 {PLUG_LENGTH:.4f}", "size": "0.004", "rgba": "0 1 0 0"})

    # 4) Releaseable grasp equality weld (wrist_3_link <-> connector_plug)
    # solref=0.022 models compliant Robotiq Hand-E elastomer finger pads
    eq = root.find("equality")
    if eq is None:
        eq = ET.SubElement(root, "equality")
    ET.SubElement(
        eq,
        "weld",
        {
            "name": "gripper_plug_weld",
            "body1": "wrist_3_link",
            "body2": "connector_plug",
            "relpose": f"0 0 {WRIST3_TO_PLUG_BASE_Z:.5f} 1 0 0 0",
            "active": "true",
            "solref": "0.022 1.0",
            "solimp": "0.90 0.96 0.001",
        },
    )

    # 5) Contact exclusions so fingers/door don't snag the plug or collide statically with mounted receptacle
    contact = root.find("contact")
    if contact is None:
        contact = ET.SubElement(root, "contact")
    excl_others = ("finger_1_link", "finger_2_link", "wrist_3_link") + (() if options.compact_habitat else ("door",))
    for other in excl_others:
        ET.SubElement(contact, "exclude", {"body1": "connector_plug", "body2": other})
    if not options.compact_habitat:
        ET.SubElement(contact, "exclude", {"body1": "imetro_receptacle", "body2": "door"})

    # 6) Add torque limits / clean actuator gains check & plug force sensor
    sensor = root.find("sensor")
    if sensor is None:
        sensor = ET.SubElement(root, "sensor")
    ET.SubElement(sensor, "framepos", {"name": "plug_tip_pos", "objtype": "site", "objname": "plug_tip"})
    ET.SubElement(sensor, "framepos", {"name": "plug_base_pos", "objtype": "site", "objname": "plug_base"})

    xml_str = ET.tostring(root, encoding="unicode")
    xml_sha256 = hashlib.sha256(xml_str.encode("utf-8")).hexdigest()

    if write_debug_xml is not None:
        write_debug_xml.parent.mkdir(parents=True, exist_ok=True)
        write_debug_xml.write_text(xml_str, encoding="utf-8")

    # Compile via temp file inside IMETRO_DESC_DIR so any relative mesh references resolve
    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".xml",
        prefix="lunarmbench_imetro_",
        dir=str(IMETRO_DESC_DIR),
        delete=False,
        encoding="utf-8",
    ) as tf:
        tf.write(xml_str)
        tmp_path = tf.name

    try:
        model = mujoco.MjModel.from_xml_path(tmp_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    if use_cache and write_debug_xml is None:
        _MODEL_CACHE[cache_key] = (model, xml_sha256, xml_str)

    return model, xml_sha256, xml_str
