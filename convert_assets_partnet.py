#!/usr/bin/env python3
"""
Build merged OBJ meshes and companion USD files for the PartNet export dataset.

- Reads per-object metadata from <root>/<object_id>/annotation.json
- Uses the annotated uniform scale factor from scale_annotation
- Loads each part from the listed obj_files entries
- Emits a merged OBJ plus a USD with per-part collision, physics, and visual materials

Outputs are written either under <output>/{obj,usd}/<object_id>.{obj,usd}
or directly into <root>/<object_id>/<object_id>.{obj,usd}.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import trimesh


ROOT_DIR = Path(__file__).resolve().parent
_DEFAULT_DATASET_ROOT = Path("/cluster/scratch/yangyu1/exports/dataset_partnet")
_DEFAULT_MATERIAL_ROOT = Path("/cluster/scratch/yangyu1/dataset_obj/material")
_DEFAULT_MATERIAL_CONFIG_PATH = ROOT_DIR / "material_config_partnet.json"

DATASET_ROOT = _DEFAULT_DATASET_ROOT
OUTPUT_OBJ = DATASET_ROOT / "converted" / "obj"
OUTPUT_USD = DATASET_ROOT / "converted" / "usd"
MATERIAL_DIR = _DEFAULT_MATERIAL_ROOT
MATERIAL_CONFIG_PATH = _DEFAULT_MATERIAL_CONFIG_PATH
OUTPUT_LAYOUT = "grouped"

_SIM_APP = None
_MATERIAL_CONFIG: Dict[str, object] | None = None
_VISUAL_PREVIEW_PROFILES: Dict[str, Dict[str, float | Tuple[float, float, float]]] = {
    "plastic": {
        "diffuseColor": (0.70, 0.70, 0.72),
        "roughness": 0.42,
        "metallic": 0.0,
        "opacity": 1.0,
    },
    "steel": {
        "diffuseColor": (0.66, 0.67, 0.69),
        "roughness": 0.18,
        "metallic": 1.0,
        "opacity": 1.0,
    },
    "aluminum": {
        "diffuseColor": (0.77, 0.78, 0.80),
        "roughness": 0.15,
        "metallic": 1.0,
        "opacity": 1.0,
    },
    "rubber": {
        "diffuseColor": (0.10, 0.10, 0.11),
        "roughness": 0.86,
        "metallic": 0.0,
        "opacity": 1.0,
    },
    "wood": {
        "diffuseColor": (0.45, 0.30, 0.18),
        "roughness": 0.62,
        "metallic": 0.0,
        "opacity": 1.0,
    },
    "ceramic_glass": {
        "diffuseColor": (0.86, 0.86, 0.84),
        "roughness": 0.24,
        "metallic": 0.0,
        "opacity": 1.0,
    },
    "clear_glass": {
        "diffuseColor": (0.76, 0.84, 0.90),
        "roughness": 0.04,
        "metallic": 0.0,
        "opacity": 0.18,
    },
}


def _configure_stdio() -> None:
    """Best-effort line buffering so cluster logs show progress promptly."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(line_buffering=True)


def log(message: str) -> None:
    print(message, flush=True)


def log_error(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _normalize_path(path_value: Path | None) -> Path | None:
    if path_value is None:
        return None
    return path_value.expanduser()


def configure_paths(
    dataset_root: Path | None = None,
    output_root: Path | None = None,
    material_root: Path | None = None,
    material_config_path: Path | None = None,
    output_layout: str = "grouped",
) -> None:
    """Update global IO paths using provided overrides or defaults."""
    global DATASET_ROOT, OUTPUT_OBJ, OUTPUT_USD, MATERIAL_DIR, MATERIAL_CONFIG_PATH, OUTPUT_LAYOUT, _MATERIAL_CONFIG

    DATASET_ROOT = _normalize_path(dataset_root) or _DEFAULT_DATASET_ROOT
    MATERIAL_DIR = _normalize_path(material_root) or _DEFAULT_MATERIAL_ROOT
    MATERIAL_CONFIG_PATH = _normalize_path(material_config_path) or _DEFAULT_MATERIAL_CONFIG_PATH
    OUTPUT_LAYOUT = output_layout
    _MATERIAL_CONFIG = None

    out_root = _normalize_path(output_root)
    if out_root is None:
        out_root = DATASET_ROOT / "converted"
    OUTPUT_OBJ = out_root / "obj"
    OUTPUT_USD = out_root / "usd"


def get_output_paths(object_id: str) -> Tuple[Path, Path]:
    if OUTPUT_LAYOUT == "source":
        object_dir = DATASET_ROOT / object_id
        return object_dir / f"{object_id}.obj", object_dir / f"{object_id}.usd"
    return OUTPUT_OBJ / f"{object_id}.obj", OUTPUT_USD / f"{object_id}.usd"


def ensure_sim_app():
    """Start Kit/Isaac so pxr/omni modules are available."""
    global _SIM_APP
    if _SIM_APP is None:
        log("[Step] Initializing Isaac SimulationApp")
        from isaacsim import SimulationApp  # type: ignore

        _SIM_APP = SimulationApp({"headless": True})
        log("[Step] Isaac SimulationApp ready")
    return _SIM_APP


def load_material_config() -> Dict[str, object]:
    """Load unified PartNet material config once."""
    global _MATERIAL_CONFIG
    if _MATERIAL_CONFIG is None:
        with MATERIAL_CONFIG_PATH.open("r") as fh:
            _MATERIAL_CONFIG = json.load(fh)
    return _MATERIAL_CONFIG


def get_material_entry(material_name: str) -> Tuple[str, Dict[str, object]]:
    """Resolve a dataset material label to a config entry, with fallback."""
    config = load_material_config()
    materials = config.get("materials", {})
    default_key = str(config.get("default_material", "plastic"))

    key = str(material_name or default_key).strip().lower()
    entry = materials.get(key)
    if entry is None:
        log(f"[Warn] Unknown material '{material_name}', falling back to '{default_key}'.")
        key = default_key
        entry = materials[key]
    return key, entry


def sample_physics_value(
    mean: float,
    sigma: float,
    rng: np.random.Generator,
    minimum: float,
    maximum: float | None = None,
) -> float:
    value = float(rng.normal(mean, sigma)) if sigma > 0.0 else float(mean)
    value = max(minimum, value)
    if maximum is not None:
        value = min(maximum, value)
    return value


def parse_density(value: object, default_density: float) -> float:
    """Parse density strings like '1.2 g/cm^3' to kg/m^3."""
    if value is None:
        return default_density
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip().lower()
        num = None
        for token in text.replace("/", " ").replace("*", " ").split():
            try:
                num = float(token)
                break
            except ValueError:
                continue
        if num is None:
            return default_density
        if "g" in text and "cm" in text:
            return num * 1000.0
        if "kg" in text and "m" in text:
            return num
        return num
    return default_density


def choose_visual_binding(
    material_entry: Dict[str, object],
    visual_mode: str,
    rng: np.random.Generator,
) -> Dict[str, str]:
    visual = material_entry.get("visual", {})
    default_binding = visual.get("default", {})
    candidates = list(visual.get("candidates", []))
    valid_candidates = [
        candidate
        for candidate in candidates
        if candidate.get("mdl") and candidate.get("sub_identifier")
    ]

    if default_binding.get("mdl") and default_binding.get("sub_identifier"):
        fallback = default_binding
    elif valid_candidates:
        fallback = valid_candidates[0]
    else:
        fallback = {"mdl": "Plastics/Plastic.mdl", "sub_identifier": "Plastic"}

    if visual_mode != "random" or not valid_candidates:
        return {
            "mdl": str(fallback["mdl"]),
            "sub_identifier": str(fallback["sub_identifier"]),
        }

    selected = valid_candidates[int(rng.integers(0, len(valid_candidates)))]
    return {
        "mdl": str(selected["mdl"]),
        "sub_identifier": str(selected["sub_identifier"]),
    }


def get_visual_preview_profile(material_key: str) -> Dict[str, float | Tuple[float, float, float]]:
    profile = _VISUAL_PREVIEW_PROFILES.get(material_key)
    if profile is not None:
        return profile
    return _VISUAL_PREVIEW_PROFILES["plastic"]


def is_laptop_screen_part(category: str, part_name: str) -> bool:
    return category.strip().lower() == "laptop" and part_name.strip().lower() == "screen"


def choose_laptop_screen_backing_material(parts: Sequence[Dict[str, object]]) -> str:
    """Choose the material that should be reused for the back of laptop screens."""
    named_materials = [
        (
            str(part.get("name", "")).strip().lower(),
            str(part.get("material", "plastic")).strip().lower(),
        )
        for part in parts
    ]

    for target_name in ("screen_frame", "display_frame", "screen_bezel", "bezel"):
        for part_name, material_name in named_materials:
            if part_name == target_name:
                return material_name

    for part_name, material_name in named_materials:
        if "screen" in part_name and "frame" in part_name:
            return material_name

    for part_name, material_name in named_materials:
        if part_name.endswith("frame") and "base" not in part_name:
            return material_name

    for part_name, material_name in named_materials:
        if part_name == "base_frame":
            return material_name

    return "plastic"


def resolve_physics_profile(
    material_name: str,
    explicit_density: object,
    default_friction: float,
    default_density: float,
    rng: np.random.Generator,
) -> Tuple[str, Dict[str, object], float, float]:
    material_key, material_entry = get_material_entry(material_name)
    physics = material_entry.get("physics", {})

    friction_mean = float(physics.get("friction", default_friction))
    friction_sigma = float(physics.get("friction_sigma", physics.get("sigma", 0.0)))
    friction = sample_physics_value(
        mean=friction_mean,
        sigma=friction_sigma,
        rng=rng,
        minimum=0.0,
        maximum=1.0,
    )

    if explicit_density is None:
        density_mean = float(physics.get("density", default_density))
        density_sigma = float(physics.get("density_sigma", 0.0))
        density = sample_physics_value(
            mean=density_mean,
            sigma=density_sigma,
            rng=rng,
            minimum=1.0,
        )
    else:
        density = parse_density(explicit_density, default_density)

    return material_key, material_entry, friction, density


def get_scale_factor(annotation: Dict[str, object]) -> float:
    scale_annotation = annotation.get("scale_annotation") or {}
    scale_factor = scale_annotation.get("estimated_uniform_scale_factor")
    if scale_factor is not None:
        return float(scale_factor)

    part_scales = []
    for part in annotation.get("parts", []):
        value = part.get("scale_factor_applied")
        if value is not None:
            part_scales.append(float(value))
    if part_scales:
        return float(np.median(part_scales))

    log("[Warn] Missing scale_annotation.estimated_uniform_scale_factor, using 1.0.")
    return 1.0


def read_object_annotation(object_id: str) -> Dict[str, object]:
    """Load per-object metadata from PartNet export directory."""
    file_path = DATASET_ROOT / object_id / "annotation.json"
    with file_path.open("r") as fh:
        data = json.load(fh)

    parts = []
    for part_index, part in enumerate(data.get("parts", [])):
        obj_files = [str(path) for path in part.get("obj_files", []) if path]
        if not obj_files:
            continue
        parts.append(
            {
                "part_id": int(part.get("part_index", part_index)),
                "part_name": part.get("part_name", f"part_{part_index}"),
                "part_material": part.get("material", "plastic"),
                "part_density": part.get("density"),
                "scale_factor_applied": part.get("scale_factor_applied"),
                "obj_files": obj_files,
            }
        )

    return {
        "file_id": object_id,
        "object_name": data.get("object_name", ""),
        "category": data.get("category", ""),
        "scale_factor": get_scale_factor(data),
        "raw_bounding_box": data.get("bounding_box"),
        "parts": parts,
    }


def load_mesh(path: Path) -> trimesh.Trimesh | None:
    """Load a single OBJ as Trimesh, flattening scenes if needed."""
    if not path.exists():
        return None

    mesh = trimesh.load(path, force="mesh", skip_materials=True, process=False)
    if isinstance(mesh, trimesh.Scene):
        geometry = [g for g in mesh.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not geometry:
            return None
        mesh = trimesh.util.concatenate(geometry)
    if not isinstance(mesh, trimesh.Trimesh):
        return None
    if mesh.vertices.size == 0 or mesh.faces.size == 0:
        return None
    return mesh


def merge_meshes(meshes: Sequence[trimesh.Trimesh]) -> trimesh.Trimesh:
    verts_all: List[np.ndarray] = []
    faces_all: List[np.ndarray] = []
    vert_offset = 0
    for mesh in meshes:
        verts = np.asarray(mesh.vertices)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        verts_all.append(verts)
        faces_all.append(faces + vert_offset)
        vert_offset += len(verts)
    return trimesh.Trimesh(vertices=np.vstack(verts_all), faces=np.vstack(faces_all), process=False)


def load_scaled_parts(object_id: str, scale_factor: float, parts_meta: List[Dict[str, object]]) -> List[Dict[str, object]]:
    """Load, scale, and collect per-part mesh data from obj_files entries."""
    object_dir = DATASET_ROOT / object_id
    parts: List[Dict[str, object]] = []

    for part in parts_meta:
        meshes: List[trimesh.Trimesh] = []
        part_scale_applied = part.get("scale_factor_applied")
        try:
            part_scale_applied = float(part_scale_applied) if part_scale_applied is not None else None
        except (TypeError, ValueError):
            part_scale_applied = None

        # The exported PartNet part OBJ files already carry scale_factor_applied.
        # To avoid shrinking the object twice, only apply the residual scale that
        # would be needed to reach the desired annotation scale.
        additional_scale = scale_factor
        if part_scale_applied is not None and part_scale_applied > 0.0:
            additional_scale = scale_factor / part_scale_applied
        log(
            f"[Step] {object_id}: part={part.get('part_name', 'unknown')} "
            f"scale_factor_applied={part_scale_applied} additional_scale={additional_scale:.6f}"
        )

        for rel_path in part.get("obj_files", []):
            obj_path = object_dir / rel_path
            mesh = load_mesh(obj_path)
            if mesh is None:
                log(f"[Warn] Missing or invalid part OBJ: {obj_path}")
                continue
            if not np.isclose(additional_scale, 1.0):
                mesh.apply_scale(additional_scale)
            meshes.append(mesh)

        if not meshes:
            continue

        part_mesh = merge_meshes(meshes)
        parts.append(
            {
                "label": int(part["part_id"]),
                "name": str(part.get("part_name", f"part_{part['part_id']}")),
                "material": str(part.get("part_material", "plastic")).lower(),
                "density": part.get("part_density"),
                "vertices": np.asarray(part_mesh.vertices),
                "faces": np.asarray(part_mesh.faces, dtype=np.int64),
            }
        )
    return parts


def merge_parts_data(parts: List[Dict[str, object]]) -> trimesh.Trimesh:
    """Merge already scaled part meshes into a single Trimesh."""
    verts_all: List[np.ndarray] = []
    faces_all: List[np.ndarray] = []
    vert_offset = 0
    for part in parts:
        verts = np.asarray(part["vertices"])
        faces = np.asarray(part["faces"], dtype=np.int64)
        verts_all.append(verts)
        faces_all.append(faces + vert_offset)
        vert_offset += len(verts)
    return trimesh.Trimesh(vertices=np.vstack(verts_all), faces=np.vstack(faces_all), process=False)


def _flatten_bounding_box(raw_bounding_box: object) -> List[float]:
    values: List[float] = []
    if isinstance(raw_bounding_box, list):
        for item in raw_bounding_box:
            if isinstance(item, list):
                if item:
                    values.append(float(item[0]))
            else:
                values.append(float(item))
    return values


def write_usd_from_parts(
    object_id: str,
    object_name: str,
    category: str,
    scale_factor: float,
    raw_bounding_box: object,
    parts: List[Dict[str, object]],
    out_path: Path,
    default_friction: float,
    default_density: float,
    collision_approx: str,
    is_rotate: bool,
    visual_mode: str,
    rng: np.random.Generator,
) -> None:
    """Create USD with per-part meshes, visual materials, and non-visual/physics metadata."""
    log(f"[Step] [{object_id}] Preparing USD authoring for {len(parts)} parts -> {out_path}")
    ensure_sim_app()
    from isaacsim.sensors.rtx import apply_nonvisual_material  # type: ignore
    from pxr import Gf, PhysxSchema, Sdf, Tf, Usd, UsdGeom, UsdPhysics, UsdShade  # type: ignore

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()

    log(f"[Step] [{object_id}] Creating USD stage")
    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    obj_xform = UsdGeom.Xform.Define(stage, Sdf.Path("/object"))
    UsdPhysics.RigidBodyAPI.Apply(obj_xform.GetPrim())
    physx_body = PhysxSchema.PhysxRigidBodyAPI.Apply(obj_xform.GetPrim())
    physx_body.GetEnableCCDAttr().Set(True)
    physx_body.GetDisableGravityAttr().Set(True)

    visual_cache: Dict[str, UsdShade.Material] = {}
    laptop_screen_backing_material = None
    if category.strip().lower() == "laptop":
        laptop_screen_backing_material = choose_laptop_screen_backing_material(parts)
        log(
            f"[Step] [{object_id}] Laptop screen backing will reuse material "
            f"'{laptop_screen_backing_material}'."
        )
    vertex_rotation = None
    if is_rotate:
        angle = np.deg2rad(90.0)
        vertex_rotation = trimesh.transformations.rotation_matrix(angle, [1.0, 0.0, 0.0])[:3, :3]

    obj_path_str = obj_xform.GetPath().pathString
    looks_scope_path = f"{obj_path_str}/Looks"
    phys_scope_path = f"{obj_path_str}/PhysicsMaterials"
    stage.DefinePrim(looks_scope_path, "Scope")
    stage.DefinePrim(phys_scope_path, "Scope")
    log(f"[Step] [{object_id}] Stage initialized with Looks and Physics scopes")

    def get_or_create_visual_material(
        cache_key: str,
        material_key: str,
        visual_binding: Dict[str, str],
        preview_profile: Dict[str, float | Tuple[float, float, float]],
        nv_base: str,
        nv_coat: str,
        nv_attribute: str,
        debug_label: str,
    ) -> UsdShade.Material:
        if cache_key not in visual_cache:
            material_token = Tf.MakeValidIdentifier(
                cache_key.replace("/", "_").replace(":", "__")
            )
            visual_mat_path = Sdf.Path(f"{looks_scope_path}/{material_token}")
            visual_mat = UsdShade.Material.Define(stage, visual_mat_path)
            shader = UsdShade.Shader.Define(stage, visual_mat_path.AppendPath("Shader"))
            mdl_asset_path = str((MATERIAL_DIR / visual_binding["mdl"]).as_posix())
            # Follow the current Omniverse MDL schema so RTX/headless render paths
            # consume the bound material as an MDL material rather than falling
            # back to a debug-like appearance.
            shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
            shader.SetSourceAsset(mdl_asset_path, "mdl")
            shader.SetSourceAssetSubIdentifier(visual_binding["sub_identifier"], "mdl")
            visual_mat.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
            visual_mat.CreateDisplacementOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
            visual_mat.CreateVolumeOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
            # Also author a UsdPreviewSurface fallback so generic RGB viewers still
            # show a sensible visual material when they do not consume MDL outputs.
            preview_shader = UsdShade.Shader.Define(stage, visual_mat_path.AppendPath("PreviewSurface"))
            preview_shader.CreateIdAttr("UsdPreviewSurface")
            preview_shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
                Gf.Vec3f(*preview_profile["diffuseColor"])
            )
            preview_shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(preview_profile["roughness"]))
            preview_shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(preview_profile["metallic"]))
            preview_shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(preview_profile["opacity"]))
            preview_shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
            visual_mat.CreateSurfaceOutput().ConnectToSource(preview_shader.ConnectableAPI(), "surface")
            log(
                f"[Step] [{object_id}] Applying non-visual material to {debug_label}: "
                f"base={nv_base} coat={nv_coat} attribute={nv_attribute}"
            )
            apply_nonvisual_material(visual_mat.GetPrim(), nv_base, nv_coat, nv_attribute)
            visual_cache[cache_key] = visual_mat
        return visual_cache[cache_key]

    for part in parts:
        label = int(part["label"])
        part_name = str(part.get("name", f"part_{label}"))
        material_name = str(part.get("material", "plastic")).lower()
        verts = np.asarray(part["vertices"])
        if vertex_rotation is not None:
            verts = verts @ vertex_rotation.T
        faces = np.asarray(part["faces"], dtype=np.int64)
        log(
            f"[Step] [{object_id}] Authoring part {label} "
            f"name={part['name']} material={material_name} "
            f"verts={len(verts)} faces={len(faces)}"
        )

        mesh_path = Sdf.Path(f"/object/part_{label}")
        mesh_prim = UsdGeom.Mesh.Define(stage, mesh_path)
        mesh_prim.CreatePointsAttr(verts.tolist())
        mesh_prim.CreateFaceVertexCountsAttr([3] * len(faces))
        mesh_prim.CreateFaceVertexIndicesAttr(faces.flatten().tolist())
        mesh_prim.CreateSubdivisionSchemeAttr("none")

        mesh_prim_prim = mesh_prim.GetPrim()
        UsdPhysics.CollisionAPI.Apply(mesh_prim_prim)
        PhysxSchema.PhysxCollisionAPI.Apply(mesh_prim_prim)
        UsdPhysics.MeshCollisionAPI.Apply(mesh_prim_prim)
        if collision_approx == "convexDecomposition":
            PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(mesh_prim_prim)
        elif collision_approx == "convexHull":
            PhysxSchema.PhysxConvexHullCollisionAPI.Apply(mesh_prim_prim)
        mesh_prim_prim.GetAttribute("physics:approximation").Set(collision_approx)

        material_key, material_entry, part_friction, part_density = resolve_physics_profile(
            material_name=material_name,
            explicit_density=part.get("density"),
            default_friction=default_friction,
            default_density=default_density,
            rng=rng,
        )
        visual_binding = choose_visual_binding(material_entry, visual_mode=visual_mode, rng=rng)
        preview_profile = get_visual_preview_profile(material_key)
        log(
            f"[Step] [{object_id}] Part {label} resolved material "
            f"canonical={material_key} friction={part_friction:.4f} "
            f"density={part_density:.2f} mdl={visual_binding['mdl']}"
        )

        non_visual = material_entry.get("non_visual", {})
        nv_base = str(non_visual.get("base", material_key))
        nv_coat = str(non_visual.get("coat", "none"))
        nv_attribute = str(non_visual.get("attribute", "none"))

        cache_key = f"{material_key}:{visual_binding['mdl']}:{visual_binding['sub_identifier']}"
        visual_mat = get_or_create_visual_material(
            cache_key=cache_key,
            material_key=material_key,
            visual_binding=visual_binding,
            preview_profile=preview_profile,
            nv_base=nv_base,
            nv_coat=nv_coat,
            nv_attribute=nv_attribute,
            debug_label=f"part {label}",
        )
        UsdShade.MaterialBindingAPI.Apply(mesh_prim_prim).Bind(visual_mat)

        if is_laptop_screen_part(category, part_name) and laptop_screen_backing_material is not None:
            backing_material_key, backing_material_entry = get_material_entry(laptop_screen_backing_material)
            backing_visual_binding = choose_visual_binding(
                backing_material_entry,
                visual_mode=visual_mode,
                rng=rng,
            )
            backing_preview_profile = get_visual_preview_profile(backing_material_key)
            backing_non_visual = backing_material_entry.get("non_visual", {})
            backing_nv_base = str(backing_non_visual.get("base", backing_material_key))
            backing_nv_coat = str(backing_non_visual.get("coat", "none"))
            backing_nv_attribute = str(backing_non_visual.get("attribute", "none"))
            backing_cache_key = (
                f"{backing_material_key}:{backing_visual_binding['mdl']}:"
                f"{backing_visual_binding['sub_identifier']}"
            )
            backing_visual_mat = get_or_create_visual_material(
                cache_key=backing_cache_key,
                material_key=backing_material_key,
                visual_binding=backing_visual_binding,
                preview_profile=backing_preview_profile,
                nv_base=backing_nv_base,
                nv_coat=backing_nv_coat,
                nv_attribute=backing_nv_attribute,
                debug_label=f"laptop screen backing {label}",
            )

            backing_mesh = UsdGeom.Mesh.Define(stage, Sdf.Path(f"/object/part_{label}_backing"))
            backing_mesh.CreatePointsAttr(verts.tolist())
            backing_mesh.CreateFaceVertexCountsAttr([3] * len(faces))
            backing_mesh.CreateFaceVertexIndicesAttr(faces[:, ::-1].flatten().tolist())
            backing_mesh.CreateSubdivisionSchemeAttr("none")
            backing_prim = backing_mesh.GetPrim()
            backing_prim.CreateAttribute("customData:generated_role", Sdf.ValueTypeNames.String).Set(
                "laptop_screen_backing"
            )
            backing_prim.CreateAttribute("customData:source_part_name", Sdf.ValueTypeNames.String).Set(part_name)
            backing_prim.CreateAttribute("customData:source_part_material", Sdf.ValueTypeNames.String).Set(material_name)
            backing_prim.CreateAttribute("customData:backing_material", Sdf.ValueTypeNames.String).Set(
                laptop_screen_backing_material
            )
            UsdShade.MaterialBindingAPI.Apply(backing_prim).Bind(backing_visual_mat)
            log(
                f"[Step] [{object_id}] Added laptop screen backing for part {label} "
                f"using frame material '{laptop_screen_backing_material}'."
            )

        physics_token = Tf.MakeValidIdentifier(f"{material_key}_part{label}")
        phys_mat_path = Sdf.Path(f"{phys_scope_path}/{physics_token}")
        phys_mat = UsdShade.Material.Define(stage, phys_mat_path)
        mat_api = UsdPhysics.MaterialAPI.Apply(phys_mat.GetPrim())
        mat_api.CreateStaticFrictionAttr(part_friction)
        mat_api.CreateDynamicFrictionAttr(part_friction)
        mat_api.CreateDensityAttr(part_density)
        UsdShade.MaterialBindingAPI.Apply(mesh_prim_prim).Bind(
            phys_mat,
            bindingStrength=UsdShade.Tokens.weakerThanDescendants,
            materialPurpose="physics",
        )

        mesh_prim_prim.CreateAttribute("customData:part_id", Sdf.ValueTypeNames.Int).Set(label)
        mesh_prim_prim.CreateAttribute("customData:part_name", Sdf.ValueTypeNames.String).Set(part_name)
        mesh_prim_prim.CreateAttribute("customData:part_material", Sdf.ValueTypeNames.String).Set(material_name)
        mesh_prim_prim.CreateAttribute("customData:canonical_material", Sdf.ValueTypeNames.String).Set(material_key)
        mesh_prim_prim.CreateAttribute("customData:non_visual_base", Sdf.ValueTypeNames.String).Set(nv_base)
        mesh_prim_prim.CreateAttribute("customData:non_visual_coat", Sdf.ValueTypeNames.String).Set(nv_coat)
        mesh_prim_prim.CreateAttribute("customData:non_visual_attribute", Sdf.ValueTypeNames.String).Set(nv_attribute)
        mesh_prim_prim.CreateAttribute("customData:visual_mdl", Sdf.ValueTypeNames.String).Set(visual_binding["mdl"])
        mesh_prim_prim.CreateAttribute("customData:visual_sub_identifier", Sdf.ValueTypeNames.String).Set(
            visual_binding["sub_identifier"]
        )

    obj_xform.GetPrim().CreateAttribute("customData:file_id", Sdf.ValueTypeNames.String).Set(object_id)
    obj_xform.GetPrim().CreateAttribute("customData:object_name", Sdf.ValueTypeNames.String).Set(object_name)
    obj_xform.GetPrim().CreateAttribute("customData:category", Sdf.ValueTypeNames.String).Set(category)
    obj_xform.GetPrim().CreateAttribute("customData:scale_factor", Sdf.ValueTypeNames.Double).Set(scale_factor)

    bbox = _flatten_bounding_box(raw_bounding_box)
    if len(bbox) == 3:
        obj_xform.GetPrim().CreateAttribute("customData:raw_bounding_box", Sdf.ValueTypeNames.Double3).Set(
            tuple(bbox)
        )

    log(f"[Step] [{object_id}] Saving USD stage")
    stage.SetDefaultPrim(obj_xform.GetPrim())
    stage.GetRootLayer().Save()
    log(f"[Step] [{object_id}] USD stage saved")


def process_one(
    object_id: str,
    friction: float,
    density: float,
    collision_approx: str,
    is_rotate: bool,
    visual_mode: str,
    rng: np.random.Generator,
    force: bool,
) -> None:
    obj_out, usd_out = get_output_paths(object_id)

    if not force and obj_out.exists() and usd_out.exists():
        log(f"[Skip] {object_id}: outputs exist -> {obj_out.name}, {usd_out.name}")
        return

    log(f"[Step] Reading annotation for {object_id}")
    meta = read_object_annotation(object_id)
    parts_meta = meta["parts"]
    if not parts_meta:
        log(f"[Skip] No parts listed for {object_id}")
        return

    scale_factor = float(meta["scale_factor"])
    log(f"[Step] {object_id}: scale_factor={scale_factor:.6f}, parts={len(parts_meta)}")
    parts = load_scaled_parts(object_id, scale_factor, parts_meta)
    if not parts:
        log_error(f"[Error] No valid parts loaded for {object_id}")
        return

    merged = merge_parts_data(parts)
    obj_out.parent.mkdir(parents=True, exist_ok=True)
    if force and obj_out.exists():
        obj_out.unlink()

    if is_rotate:
        angle = np.deg2rad(90.0)
        rotation = trimesh.transformations.rotation_matrix(angle, [1.0, 0.0, 0.0])
        merged.apply_transform(rotation)

    log(f"[Step] Writing merged OBJ -> {obj_out}")
    merged.export(obj_out)

    log(f"[Step] Writing USD -> {usd_out}")
    write_usd_from_parts(
        object_id=object_id,
        object_name=str(meta.get("object_name", "")),
        category=str(meta.get("category", "")),
        scale_factor=scale_factor,
        raw_bounding_box=meta.get("raw_bounding_box"),
        parts=parts,
        out_path=usd_out,
        default_friction=friction,
        default_density=density,
        collision_approx=collision_approx,
        is_rotate=is_rotate,
        visual_mode=visual_mode,
        rng=rng,
    )
    log(f"[OK] {object_id}: OBJ->{obj_out}, USD->{usd_out}, scale_factor={scale_factor:.6f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build merged OBJ and USD assets from PartNet export parts.")
    parser.add_argument("--ids", nargs="*", help="Object ids to process (default: all object folders).")
    parser.add_argument("--friction", type=float, default=1.0, help="Fallback friction if material config is missing.")
    parser.add_argument("--density", type=float, default=1000.0, help="Fallback density (kg/m^3).")
    parser.add_argument(
        "--collision-approx",
        choices=["convexDecomposition", "convexHull"],
        default="convexDecomposition",
        help="Collision approximation per part.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=_DEFAULT_DATASET_ROOT,
        help="PartNet export root (default: /cluster/scratch/yangyu1/exports/dataset_partnet).",
    )
    parser.add_argument(
        "--material-root",
        type=Path,
        default=_DEFAULT_MATERIAL_ROOT,
        help="MDL material root (default: /cluster/scratch/yangyu1/dataset_obj/material).",
    )
    parser.add_argument(
        "--material-config",
        type=Path,
        default=_DEFAULT_MATERIAL_CONFIG_PATH,
        help="Unified material config JSON.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output root directory (default: <root>/converted).",
    )
    parser.add_argument(
        "--output-layout",
        choices=["grouped", "source"],
        default="grouped",
        help="Write outputs under <output>/{obj,usd} or back into each source object directory.",
    )
    parser.add_argument(
        "--visual-mode",
        choices=["default", "random"],
        default="default",
        help="Use the default MDL binding or sample from the configured candidate pool.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed used for visual candidate and physics sampling.",
    )
    parser.add_argument(
        "--rotate-merged-obj",
        action="store_true",
        help="Rotate exported OBJ and USD geometry by +90 deg about X during authoring.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing OBJ/USD outputs.",
    )
    return parser.parse_args()


def iter_object_ids() -> Iterable[str]:
    for annotation in sorted(DATASET_ROOT.glob("*/annotation.json")):
        yield annotation.parent.name


def main() -> None:
    _configure_stdio()
    args = parse_args()
    configure_paths(
        dataset_root=args.root,
        output_root=args.output,
        material_root=args.material_root,
        material_config_path=args.material_config,
        output_layout=args.output_layout,
    )
    if OUTPUT_LAYOUT == "grouped":
        OUTPUT_OBJ.mkdir(parents=True, exist_ok=True)
        OUTPUT_USD.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    ids = args.ids or list(iter_object_ids())
    log(f"[Info] Processing {len(ids)} objects...")

    global _SIM_APP

    for object_id in ids:
        log(f"[Info] Start processing {object_id}")
        try:
            process_one(
                object_id=object_id,
                friction=args.friction,
                density=args.density,
                collision_approx=args.collision_approx,
                is_rotate=args.rotate_merged_obj,
                visual_mode=args.visual_mode,
                rng=rng,
                force=args.force,
            )
        except Exception as exc:
            log_error(f"[Error] {object_id}: {exc}")
            traceback.print_exc(file=sys.stderr)

    if _SIM_APP is not None:
        _SIM_APP.close()


if __name__ == "__main__":
    main()
