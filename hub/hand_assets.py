from __future__ import annotations

import hashlib
import re
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from django.conf import settings
from django.db.utils import OperationalError, ProgrammingError

from hub.helpers import default, exists
from hub.models import ActuatorMode, AssetFormat, HandAsset

# constants

RUKA_RAW = 'https://raw.githubusercontent.com/ruka-hand-v2/RUKA-v2/main/assets/'
WUJI_RAW = 'https://raw.githubusercontent.com/wuji-technology/wuji-hand-description/main/'

LOCAL_RUKA_CANDIDATES = (
    (
        Path(__file__).resolve().parents[2]
        / 'supermimic-pytorch'
        / 'results_video_ruka_multi'
        / 'cache'
        / 'ruka_v2'
    ),
    Path.home() / '.cache' / 'supermimic' / 'hand_assets' / 'ruka_v2'
)

LOCAL_WUJI_CANDIDATES = (
    Path.home() / '.cache' / 'supermimic' / 'wuji_handson' / 'wuji_hand_description',
    Path.home() / '.cache' / 'supermimic' / 'hand_assets' / 'wuji_hand_description'
)

RUKA_FINGER_SPANS: list[list[Any]] = [
    ['mcp', 'index_actual_tip', 5, 8],
    ['mcp_2', 'middle_actual_tip', 9, 12],
    ['mcp_3', 'ring_actual_tip', 13, 16],
    ['mcp_4', 'pinky_actual_tip', 17, 20]
]

RUKA_RETARGET_BONES: list[list[Any]] = [
    ['thumb___joint_1', 'thumb___joint_2', 2, 3],
    ['thumb___joint_2', 'thumb___joint_3', 3, 4],
    ['thumb___joint_1', 'thumb_actual_tip', 2, 4],
    ['mcp', 'pip', 5, 6],
    ['pip', 'finger___joint_3', 6, 7],
    ['mcp_2', 'pip_2', 9, 10],
    ['pip_2', 'finger___joint_3_2', 10, 11],
    ['mcp_3', 'pip_3', 13, 14],
    ['pip_3', 'finger___joint_3_3', 14, 15],
    ['mcp_4', 'pinky___joint_2', 17, 18],
    ['pinky___joint_2', 'pinky___joint_3', 18, 19],
    *RUKA_FINGER_SPANS
]

WUJI_EXTRA_BODIES: list[dict[str, Any]] = [
    dict(
        parent = 'right_finger1_link4',
        name = 'right_finger1_tip',
        pos = [-0.00105, -0.0002, 0.0313]
    ),
    dict(
        parent = 'right_finger2_link4',
        name = 'right_finger2_tip',
        pos = [-0.00105, 0.0002, 0.0267]
    ),
    dict(
        parent = 'right_finger3_link4',
        name = 'right_finger3_tip',
        pos = [-0.00105, 0.0002, 0.0267]
    ),
    dict(
        parent = 'right_finger4_link4',
        name = 'right_finger4_tip',
        pos = [-0.00106, 0.00019, 0.0267]
    ),
    dict(
        parent = 'right_finger5_link4',
        name = 'right_finger5_tip',
        pos = [-0.00104, 0.00021, 0.0267]
    )
]

WUJI_FINGER_SPANS: list[list[Any]] = [
    ['right_finger2_link2', 'right_finger2_tip', 5, 8],
    ['right_finger3_link2', 'right_finger3_tip', 9, 12],
    ['right_finger4_link2', 'right_finger4_tip', 13, 16],
    ['right_finger5_link2', 'right_finger5_tip', 17, 20]
]

WUJI_RETARGET_BONES: list[list[Any]] = [
    ['right_finger1_link1', 'right_finger1_link2', 1, 2],
    ['right_finger1_link2', 'right_finger1_link3', 2, 3],
    ['right_finger1_link3', 'right_finger1_link4', 3, 4],
    ['right_finger1_link2', 'right_finger1_tip', 2, 4],
    ['right_finger2_link2', 'right_finger2_link3', 5, 6],
    ['right_finger2_link3', 'right_finger2_link4', 6, 7],
    ['right_finger2_link4', 'right_finger2_tip', 7, 8],
    ['right_finger3_link2', 'right_finger3_link3', 9, 10],
    ['right_finger3_link3', 'right_finger3_link4', 10, 11],
    ['right_finger3_link4', 'right_finger3_tip', 11, 12],
    ['right_finger4_link2', 'right_finger4_link3', 13, 14],
    ['right_finger4_link3', 'right_finger4_link4', 14, 15],
    ['right_finger4_link4', 'right_finger4_tip', 15, 16],
    ['right_finger5_link2', 'right_finger5_link3', 17, 18],
    ['right_finger5_link3', 'right_finger5_link4', 18, 19],
    ['right_finger5_link4', 'right_finger5_tip', 19, 20],
    *WUJI_FINGER_SPANS
]

BUILTIN_HAND_PRESETS: tuple[dict[str, Any], ...] = (
    dict(
        slug = 'ruka_v2',
        name = 'RUKA-v2 Dexterous Hand (18-DOF)',
        description = (
            'Open-source tendon-driven RUKA-v2 URDF with 18 actuated finger DOFs '
            'and torque control, matching supermimic train_video_ruka.py.'
        ),
        asset_format = AssetFormat.URDF,
        source_path = '',
        mesh_dir = '',
        actuator_mode = ActuatorMode.TORQUE,
        actuator_gear = 0.32,
        joint_damping = 0.015,
        joint_armature = 0.002,
        substeps = 8,
        config = dict(
            preset_downloader = 'ruka_v2',
            locked_joints = ['base_pitch', 'wrist_yaw', 'base_yaw'],
            extra_bodies = [],
            tip_bodies = [
                'thumb_actual_tip',
                'index_actual_tip',
                'middle_actual_tip',
                'ring_actual_tip',
                'pinky_actual_tip'
            ],
            finger_spans = RUKA_FINGER_SPANS,
            retarget_bones = RUKA_RETARGET_BONES,
            palm_across_bodies = ['mcp', 'mcp_4'],
            strip_collision_geoms = True,
            camera = dict(
                lookat = [0.015, -0.005, 0.125],
                distance = 0.34,
                elevation = -8.0,
                azimuth = 90.0
            )
        )
    ),
    dict(
        slug = 'wuji_right',
        name = 'Wuji Hand 1 Right (20-DOF)',
        description = (
            'Wuji Technology 20-DOF dexterous right hand MJCF with native PD '
            'position actuators and all 5 fingers mapped to 21 MANO keypoints.'
        ),
        asset_format = AssetFormat.MJCF,
        source_path = '',
        mesh_dir = '',
        actuator_mode = ActuatorMode.NATIVE,
        actuator_gear = 0.32,
        joint_damping = 0.005,
        joint_armature = 0.0005,
        substeps = 8,
        config = dict(
            preset_downloader = 'wuji_right',
            locked_joints = [],
            extra_bodies = WUJI_EXTRA_BODIES,
            tip_bodies = [
                'right_finger1_tip',
                'right_finger2_tip',
                'right_finger3_tip',
                'right_finger4_tip',
                'right_finger5_tip'
            ],
            finger_spans = WUJI_FINGER_SPANS,
            retarget_bones = WUJI_RETARGET_BONES,
            palm_across_bodies = ['right_finger2_link2', 'right_finger5_link2'],
            strip_collision_geoms = True,
            camera = dict(
                lookat = [0.0, 0.0, 0.10],
                distance = 0.34,
                elevation = -12.0,
                azimuth = 25.0
            )
        )
    )
)

# errors & spec

class HandAssetError(ValueError):
    pass

@dataclass(frozen = True, slots = True)
class HandAssetSpec:
    slug: str
    name: str
    asset_format: str
    source_path: str = ''
    mesh_dir: str = ''
    actuator_mode: str = ActuatorMode.AUTO
    actuator_gear: float = 0.32
    joint_damping: float = 0.015
    joint_armature: float = 0.002
    substeps: int = 8
    locked_joints: tuple[str, ...] = ()
    extra_bodies: tuple[dict[str, Any], ...] = ()
    tip_bodies: tuple[str, ...] = ()
    finger_spans: tuple[tuple[str, str, int, int], ...] = ()
    retarget_bones: tuple[tuple[str, str, int, int], ...] = ()
    palm_across_bodies: tuple[str, str] | None = None
    strip_collision_geoms: bool = True
    camera: dict[str, Any] = field(default_factory = dict)
    preset_downloader: str = ''

    def to_metadata(self) -> dict[str, Any]:
        return dict(
            slug = self.slug,
            name = self.name,
            asset_format = self.asset_format,
            source_path = self.source_path,
            actuator_mode = self.actuator_mode,
            actuator_gear = self.actuator_gear,
            joint_damping = self.joint_damping,
            joint_armature = self.joint_armature,
            substeps = self.substeps,
            locked_joints = list(self.locked_joints),
            tip_bodies = list(self.tip_bodies),
            finger_spans = [list(item) for item in self.finger_spans],
            retarget_bones = [list(item) for item in self.retarget_bones],
            palm_across_bodies = (
                list(self.palm_across_bodies)
                if exists(self.palm_across_bodies)
                else None
            ),
            camera = dict(self.camera)
        )

# preset seeding & conversion

def default_hand_assets_dir() -> Path:
    return Path(
        getattr(
            settings,
            'CROWDEGO_HAND_ASSETS_DIR',
            Path.home() / '.cache' / 'supermimic' / 'hand_assets'
        )
    ).expanduser().resolve()

def ensure_builtin_hand_assets() -> list[HandAsset]:
    assets: list[HandAsset] = []
    for preset in BUILTIN_HAND_PRESETS:
        obj, _ = HandAsset.objects.get_or_create(
            slug = preset['slug'],
            defaults = dict(
                name = preset['name'],
                description = preset['description'],
                asset_format = preset['asset_format'],
                source_path = preset['source_path'],
                mesh_dir = preset['mesh_dir'],
                actuator_mode = preset['actuator_mode'],
                actuator_gear = preset['actuator_gear'],
                joint_damping = preset['joint_damping'],
                joint_armature = preset['joint_armature'],
                substeps = preset['substeps'],
                config = preset['config'],
                is_builtin = True
            )
        )
        assets.append(obj)
    return assets

def list_hand_asset_slugs() -> tuple[str, ...]:
    fallback = tuple(preset['slug'] for preset in BUILTIN_HAND_PRESETS)
    try:
        ensure_builtin_hand_assets()
        slugs = tuple(HandAsset.objects.values_list('slug', flat = True))
        return slugs or fallback
    except (OperationalError, ProgrammingError):
        return fallback

def _parse_bone_tuples(
    raw: Any,
    field_name: str
) -> tuple[tuple[str, str, int, int], ...]:
    if not raw:
        return ()
    if not isinstance(raw, list):
        raise HandAssetError(
            f"'{field_name}' must be a list of [body_a, body_b, mano_a, mano_b]."
        )
    out: list[tuple[str, str, int, int]] = []
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 4:
            raise HandAssetError(
                f"Each entry in '{field_name}' must have 4 elements: "
                '[body_a, body_b, mano_a, mano_b].'
            )
        body_a, body_b, mano_a, mano_b = item
        out.append((str(body_a), str(body_b), int(mano_a), int(mano_b)))
    return tuple(out)

def hand_asset_to_spec(asset: HandAsset) -> HandAssetSpec:
    cfg = asset.config if isinstance(asset.config, dict) else {}
    resolved_source = asset.source_path.strip()
    if not resolved_source and asset.asset_file:
        resolved_source = asset.asset_file.path

    palm_raw = cfg.get('palm_across_bodies')
    palm_across: tuple[str, str] | None = None
    if isinstance(palm_raw, (list, tuple)) and len(palm_raw) == 2:
        palm_across = (str(palm_raw[0]), str(palm_raw[1]))

    return HandAssetSpec(
        slug = asset.slug,
        name = asset.name,
        asset_format = asset.asset_format,
        source_path = resolved_source,
        mesh_dir = asset.mesh_dir.strip(),
        actuator_mode = asset.actuator_mode,
        actuator_gear = float(asset.actuator_gear),
        joint_damping = float(asset.joint_damping),
        joint_armature = float(asset.joint_armature),
        substeps = max(1, int(asset.substeps)),
        locked_joints = tuple(str(j) for j in (cfg.get('locked_joints') or [])),
        extra_bodies = tuple(
            dict(item)
            for item in (cfg.get('extra_bodies') or [])
            if isinstance(item, Mapping)
        ),
        tip_bodies = tuple(str(b) for b in (cfg.get('tip_bodies') or [])),
        finger_spans = _parse_bone_tuples(cfg.get('finger_spans'), 'finger_spans'),
        retarget_bones = _parse_bone_tuples(
            cfg.get('retarget_bones'), 'retarget_bones'
        ),
        palm_across_bodies = palm_across,
        strip_collision_geoms = bool(cfg.get('strip_collision_geoms', True)),
        camera = dict(cfg.get('camera') or {}),
        preset_downloader = str(cfg.get('preset_downloader', '')).strip()
    )

def resolve_hand_asset(slug_or_path: str) -> tuple[HandAsset | None, HandAssetSpec]:
    ensure_builtin_hand_assets()
    key = slug_or_path.strip()
    if not key:
        key = 'ruka_v2'

    asset = HandAsset.objects.filter(slug = key).first()
    if exists(asset):
        return asset, hand_asset_to_spec(asset)

    raise HandAssetError(
        f"Unknown hand asset '{key}'. Register it under /hand-assets/ or use one of: "
        f"{', '.join(list_hand_asset_slugs())}."
    )

# preset downloaders & asset file resolution

def _download_file(url: str, dst: Path) -> Path:
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    dst.parent.mkdir(parents = True, exist_ok = True)
    tmp = dst.with_suffix(dst.suffix + '.part')
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dst)
    return dst

def ensure_ruka_v2_files(cache_root: Path | None = None) -> Path:
    for candidate in LOCAL_RUKA_CANDIDATES:
        urdf = candidate / 'robot.urdf'
        if urdf.is_file():
            return urdf

    root = default(cache_root, default_hand_assets_dir()) / 'ruka_v2'
    urdf_path = _download_file(RUKA_RAW + 'robot.urdf', root / 'robot.urdf')
    urdf_txt = urdf_path.read_text()
    meshes = sorted({
        el.attrib['filename'].split('/')[-1]
        for el in ET.fromstring(urdf_txt).findall('.//mesh')
        if 'filename' in el.attrib
    })
    for mesh in meshes:
        _download_file(RUKA_RAW + mesh, root / mesh)
    return urdf_path

def ensure_wuji_right_files(cache_root: Path | None = None) -> Path:
    for candidate in LOCAL_WUJI_CANDIDATES:
        xml_path = candidate / 'mjcf' / 'right.xml'
        if xml_path.is_file():
            return xml_path

    root = default(cache_root, default_hand_assets_dir()) / 'wuji_hand_description'
    xml_path = _download_file(
        f'{WUJI_RAW}mjcf/right.xml', root / 'mjcf' / 'right.xml'
    )
    mesh_tasks = []
    for mesh_el in ET.parse(xml_path).findall('.//asset/mesh'):
        fname = mesh_el.attrib.get('file', '')
        if not fname:
            continue
        dst = root / 'meshes' / 'right' / fname
        if not (dst.exists() and dst.stat().st_size > 0):
            mesh_tasks.append((f'{WUJI_RAW}meshes/right/{fname}', dst))

    if mesh_tasks:
        with ThreadPoolExecutor(max_workers = 8) as pool:
            list(pool.map(lambda item: _download_file(*item), mesh_tasks))
    return xml_path

def resolve_asset_model_file(spec: HandAssetSpec) -> Path:
    if spec.source_path:
        path = Path(spec.source_path).expanduser().resolve()
        if path.is_file():
            return path
        if path.is_dir():
            ext_order = (
                ('.urdf', '.xml')
                if spec.asset_format == AssetFormat.URDF
                else ('.xml', '.urdf')
            )
            for ext in ext_order:
                matches = sorted(path.glob(f'*{ext}'))
                if matches:
                    return matches[0]
        raise HandAssetError(f'Hand asset path does not exist: {path}')

    if spec.preset_downloader == 'ruka_v2':
        return ensure_ruka_v2_files()
    if spec.preset_downloader == 'wuji_right':
        return ensure_wuji_right_files()

    raise HandAssetError(
        f"Hand asset '{spec.slug}' has no source_path, uploaded file, "
        'or preset downloader.'
    )

# MuJoCo compilation & validation

def _prepare_urdf_for_mujoco(urdf_path: Path, mesh_dir: str) -> Path:
    txt = urdf_path.read_text()
    resolved_mesh_dir = (
        Path(mesh_dir).expanduser().resolve()
        if mesh_dir
        else urdf_path.parent.resolve()
    )
    cleaned = re.sub(r'package://[^"\s]+/', '', txt)
    if '<mujoco>' not in cleaned:
        compiler = (
            f'<mujoco><compiler meshdir="{resolved_mesh_dir}" '
            f'discardvisual="false" fusestatic="false"/></mujoco></robot>'
        )
        cleaned = cleaned.replace('</robot>', compiler)

    out_dir = default_hand_assets_dir() / '_compiled'
    out_dir.mkdir(parents = True, exist_ok = True)
    digest = hashlib.sha1(f'{urdf_path}:{resolved_mesh_dir}'.encode()).hexdigest()[:10]
    mj_urdf = out_dir / f'{urdf_path.stem}_{digest}_mj.urdf'
    mj_urdf.write_text(cleaned)
    return mj_urdf

def compile_hand_model(spec: HandAssetSpec, *, fps: float = 30.0) -> Any:
    import mujoco

    model_file = resolve_asset_model_file(spec)
    is_urdf = (
        spec.asset_format == AssetFormat.URDF
        or model_file.suffix.lower() == '.urdf'
    )

    if is_urdf:
        load_path = _prepare_urdf_for_mujoco(model_file, spec.mesh_dir)
    else:
        load_path = model_file

    mjspec = mujoco.MjSpec.from_file(str(load_path))
    if not is_urdf and spec.mesh_dir:
        mjspec.meshdir = str(Path(spec.mesh_dir).expanduser().resolve())

    # remove locked joints
    if spec.locked_joints:
        locked = set(spec.locked_joints)
        for joint in list(mjspec.joints):
            if joint.name in locked:
                mjspec.delete(joint)

    # attach synthetic bodies (e.g. exact fingertip frames)
    for body_def in spec.extra_bodies:
        parent_name = str(body_def.get('parent', '')).strip()
        body_name = str(body_def.get('name', '')).strip()
        pos = [float(x) for x in body_def.get('pos', [0.0, 0.0, 0.0])]
        if not parent_name or not body_name:
            continue
        parent = mjspec.body(parent_name)
        if not exists(parent):
            raise HandAssetError(
                f"extra_bodies parent '{parent_name}' not found in '{spec.slug}'."
            )
        if exists(mjspec.body(body_name)):
            continue
        child = parent.add_body(name = body_name, pos = pos)
        child.mass = float(body_def.get('mass', 1e-6))
        child.inertia = [float(x) for x in body_def.get('inertia', [1e-9, 1e-9, 1e-9])]

    # disable collisions / keep visual geoms when configured
    if spec.strip_collision_geoms:
        has_group_1 = any(g.group == 1 for g in mjspec.geoms)
        for geom in list(mjspec.geoms):
            if has_group_1 and geom.group == 0:
                mjspec.delete(geom)
            else:
                geom.contype = 0
                geom.conaffinity = 0
                geom.group = 0

    mjspec.option.timestep = 1.0 / (max(1.0, float(fps)) * max(1, int(spec.substeps)))
    mjspec.option.gravity = [0.0, 0.0, -9.81]

    # actuator wiring
    existing_actuators = list(mjspec.actuators)
    num_joints = len(list(mjspec.joints))
    should_synthesize_torque = (
        spec.actuator_mode == ActuatorMode.TORQUE
        or (
            spec.actuator_mode == ActuatorMode.AUTO
            and len(existing_actuators) < num_joints
        )
    )

    if should_synthesize_torque:
        for act in existing_actuators:
            mjspec.delete(act)
        for joint in mjspec.joints:
            mjspec.add_actuator(
                name = f'act_{joint.name}',
                target = joint.name,
                trntype = mujoco.mjtTrn.mjTRN_JOINT,
                gear = [float(spec.actuator_gear), 0.0, 0.0, 0.0, 0.0, 0.0],
                ctrllimited = True,
                ctrlrange = [-1.0, 1.0]
            )

    # studio lighting & gradient skybox when absent
    if len(list(mjspec.lights)) == 0:
        mjspec.worldbody.add_light(
            pos = [0.2, -0.6, 0.5],
            dir = [-0.2, 0.8, -0.5],
            diffuse = [0.85, 0.85, 0.85],
            specular = [0.25, 0.25, 0.25],
            castshadow = False
        )
        mjspec.worldbody.add_light(
            pos = [-0.3, -0.2, 0.6],
            dir = [0.4, 0.3, -0.7],
            diffuse = [0.4, 0.42, 0.46],
            castshadow = False
        )

    if not any(t.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX for t in mjspec.textures):
        mjspec.add_texture(
            name = 'crowdego_sky',
            type = mujoco.mjtTexture.mjTEXTURE_SKYBOX,
            builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
            rgb1 = [0.93, 0.95, 0.98],
            rgb2 = [0.80, 0.84, 0.90],
            width = 64,
            height = 64
        )

    model = mjspec.compile()
    if spec.joint_damping >= 0.0 and spec.actuator_mode != ActuatorMode.NATIVE:
        model.dof_damping[:] = float(spec.joint_damping)
    elif spec.joint_damping > 0.0:
        model.dof_damping[:] = [
            max(float(d), float(spec.joint_damping)) for d in model.dof_damping
        ]

    if spec.joint_armature >= 0.0 and spec.actuator_mode != ActuatorMode.NATIVE:
        model.dof_armature[:] = float(spec.joint_armature)
    elif spec.joint_armature > 0.0:
        model.dof_armature[:] = [
            max(float(a), float(spec.joint_armature)) for a in model.dof_armature
        ]

    if model.nq <= 0 or model.nu <= 0:
        raise HandAssetError(
            f"Compiled hand asset '{spec.slug}' must have nq > 0 and nu > 0 "
            f'(got nq={model.nq}, nu={model.nu}).'
        )

    return model

def inspect_hand_asset(spec: HandAssetSpec) -> dict[str, Any]:
    import mujoco

    model = compile_hand_model(spec)
    body_names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or f'body_{i}'
        for i in range(model.nbody)
    ]
    joint_names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) or f'joint_{i}'
        for i in range(model.njnt)
    ]
    body_set = set(body_names)

    missing_tips = [b for b in spec.tip_bodies if b not in body_set]
    referenced_retarget = sorted({
        b
        for a, b_name, _, _ in (*spec.finger_spans, *spec.retarget_bones)
        for b in (a, b_name)
    })
    missing_retarget = [b for b in referenced_retarget if b not in body_set]
    missing_palm = (
        [b for b in spec.palm_across_bodies if b not in body_set]
        if exists(spec.palm_across_bodies)
        else []
    )

    errors: list[str] = []
    if not spec.retarget_bones:
        errors.append('config.retarget_bones must define at least one bone mapping.')
    if not spec.tip_bodies:
        errors.append('config.tip_bodies must define at least one fingertip body.')
    if missing_tips:
        errors.append(f'Unknown tip_bodies: {", ".join(missing_tips)}')
    if missing_retarget:
        errors.append(f'Unknown retarget bodies: {", ".join(missing_retarget)}')
    if missing_palm:
        errors.append(f'Unknown palm_across_bodies: {", ".join(missing_palm)}')
    if model.nu != model.nq:
        errors.append(
            f'Actuator count nu={model.nu} must match joint count nq={model.nq}.'
        )

    return dict(
        slug = spec.slug,
        valid = len(errors) == 0,
        errors = errors,
        nq = int(model.nq),
        nu = int(model.nu),
        nbody = int(model.nbody),
        joint_names = joint_names,
        body_names = body_names,
        model_file = str(resolve_asset_model_file(spec))
    )
