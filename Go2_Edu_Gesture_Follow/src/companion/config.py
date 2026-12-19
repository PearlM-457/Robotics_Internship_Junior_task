"""Load and validate the YAML files in configs/.

Each file becomes a typed, frozen dataclass. Loading fails loudly (ConfigError) on
missing keys, unknown keys (usually typos), wrong types, or unsafe values, so a bad
config is caught before anything moves.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"

# Absolute ceilings for safety.yaml, as a guard against typos (e.g. 4.0 instead of 0.4).
# These are NOT the operating limits: safety.yaml sets those. Changing these needs
# the owner's approval, like safety.yaml itself.
SAFETY_CEILINGS = {"vx_max": 1.0, "vy_max": 0.6, "vyaw_max": 1.5, "v_total_max": 1.0}


class ConfigError(ValueError):
    """A config file is missing, malformed, or has an invalid value."""


# ---------------------------------------------------------------- helpers


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ConfigError(f"{path.name}: top level must be a mapping")
    return data


def _check_keys(section: dict[str, Any], required: set[str], where: str) -> None:
    missing = required - section.keys()
    unknown = section.keys() - required
    if missing:
        raise ConfigError(f"{where}: missing keys {sorted(missing)}")
    if unknown:
        raise ConfigError(f"{where}: unknown keys {sorted(unknown)} (typo?)")


def _number(value: Any, where: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{where}: expected a number, got {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise ConfigError(f"{where}: must be finite, got {value}")
    if positive and value <= 0:
        raise ConfigError(f"{where}: must be > 0, got {value}")
    return value


def _section(data: dict[str, Any], key: str, where: str) -> dict[str, Any]:
    value = data.get(key)
    if not isinstance(value, dict):
        raise ConfigError(f"{where}: '{key}' must be a mapping")
    return value


# ---------------------------------------------------------------- safety.yaml


@dataclass(frozen=True)
class SafetyConfig:
    """Operating limits enforced by control/safe_move.py. Units: m/s, rad/s, s, m."""

    vx_max: float
    vy_max: float
    vyaw_max: float
    v_total_max: float
    watchdog_s: float
    min_distance_m: float
    lost_target_stop_s: float
    back_off_max: float
    tricks_min_distance_m: float
    tricks_on_real_robot: bool
    search_vyaw_max: float
    search_max_s: float


def load_safety(path: Path | None = None) -> SafetyConfig:
    """Load safety.yaml; every value must be > 0 and speeds must be under SAFETY_CEILINGS."""
    path = path or CONFIG_DIR / "safety.yaml"
    data = _read_yaml(path)
    fields = set(SafetyConfig.__dataclass_fields__)
    _check_keys(data, fields, path.name)
    flags = {"tricks_on_real_robot"}
    for k in flags:
        if not isinstance(data[k], bool):
            raise ConfigError(f"{path.name}:{k}: expected true/false")
    values = {k: _number(data[k], f"{path.name}:{k}", positive=True) for k in fields - flags}
    values.update({k: data[k] for k in flags})
    for key, ceiling in SAFETY_CEILINGS.items():
        if values[key] > ceiling:
            raise ConfigError(
                f"{path.name}:{key}={values[key]} is above the hard ceiling {ceiling}"
            )
    if values["back_off_max"] > values["vx_max"]:
        raise ConfigError(f"{path.name}: back_off_max must not exceed vx_max")
    if values["search_vyaw_max"] > values["vyaw_max"]:
        raise ConfigError(f"{path.name}: search_vyaw_max must not exceed vyaw_max")
    return SafetyConfig(**values)


# ---------------------------------------------------------------- modes.yaml

MODE_NAMES = ("track", "behind", "diagonal", "diagonal_left", "side_left", "side_right")


@dataclass(frozen=True)
class ModeOffset:
    """Target position in the person's frame: dx forward, dy left [m]."""

    dx: float
    dy: float
    translate: bool


@dataclass(frozen=True)
class ControllerConfig:
    """Follow-controller gains and limits (units in configs/modes.yaml comments)."""

    kp_lin: float
    ki_lin: float
    i_max: float
    kp_yaw: float
    deadband_m: float
    deadband_yaw_rad: float
    accel_lin: float
    accel_yaw: float
    heading_filter_tau_s: float
    stale_s: float
    approach_stop_m: float
    approach_gain: float
    keep_in_view_deg: float
    on_approach: str
    rear_clearance_m: float
    back_off_speed: float
    back_up_max_m: float
    search_vyaw: float
    search_max_s: float
    position_filter_tau_s: float = 0.3  # smoothing of the person's position [s]; 0 = off
    behind_uses_heading: bool = False  # behind mode: False = just keep the distance
    face_to_face_deg: float = 60.0  # person faces the robot within this: keep distance [deg]


@dataclass(frozen=True)
class ModesConfig:
    modes: dict[str, ModeOffset]
    default_mode: str
    controller: ControllerConfig


def load_modes(path: Path | None = None) -> ModesConfig:
    """Load modes.yaml; all five modes must be present and default_mode must be one of them."""
    path = path or CONFIG_DIR / "modes.yaml"
    data = _read_yaml(path)
    _check_keys(data, {"modes", "default_mode", "controller"}, path.name)
    raw = _section(data, "modes", path.name)
    _check_keys(raw, set(MODE_NAMES), f"{path.name}:modes")

    modes: dict[str, ModeOffset] = {}
    for name in MODE_NAMES:
        where = f"{path.name}:modes.{name}"
        entry = _section(raw, name, f"{path.name}:modes")
        _check_keys(entry, {"dx", "dy", "translate"}, where)
        if not isinstance(entry["translate"], bool):
            raise ConfigError(f"{where}.translate: expected true/false")
        modes[name] = ModeOffset(
            dx=_number(entry["dx"], f"{where}.dx"),
            dy=_number(entry["dy"], f"{where}.dy"),
            translate=entry["translate"],
        )

    default_mode = data["default_mode"]
    if default_mode not in modes:
        raise ConfigError(f"{path.name}: default_mode {default_mode!r} is not a known mode")
    ctl = _section(data, "controller", path.name)
    fields = set(ControllerConfig.__dataclass_fields__)
    _check_keys(ctl, fields, f"{path.name}:controller")
    zero_ok = {"deadband_m", "deadband_yaw_rad", "search_vyaw", "search_max_s",
               "position_filter_tau_s", "face_to_face_deg"}  # fmt: skip
    flags = {"behind_uses_heading"}
    if ctl["on_approach"] not in ("hold", "back_off", "back_off_if_clear"):
        raise ConfigError(
            f"{path.name}:controller.on_approach must be hold, back_off or back_off_if_clear"
        )
    values = {
        k: _non_negative(ctl[k], f"{path.name}:controller.{k}")
        if k in zero_ok
        else _number(ctl[k], f"{path.name}:controller.{k}", positive=True)
        for k in fields
        if k != "on_approach" and k not in flags and k in ctl
    }
    values["on_approach"] = ctl["on_approach"]
    for k in flags & set(ctl):
        if not isinstance(ctl[k], bool):
            raise ConfigError(f"{path.name}:controller.{k}: expected true or false")
        values[k] = ctl[k]
    if values["keep_in_view_deg"] >= 90:
        raise ConfigError(f"{path.name}:controller.keep_in_view_deg must be < 90")
    controller = ControllerConfig(**values)
    return ModesConfig(modes=modes, default_mode=default_mode, controller=controller)


# ---------------------------------------------------------------- default.yaml


@dataclass(frozen=True)
class CameraConfig:
    webcam_index: int
    width: int
    height: int
    hfov_webcam_deg: float
    hfov_go2_deg: float


@dataclass(frozen=True)
class ModelsConfig:
    person_pose: str
    gesture: str
    hand_shapes: str


@dataclass(frozen=True)
class PerceptionConfig:
    """Detector thresholds, assumed person height [m], tracker limits, camera offsets [m]."""

    conf: float
    iou: float
    person_height_m: float
    track_iou_min: float
    track_max_lost: int
    camera_x_webcam_m: float
    camera_x_go2_m: float
    reid_threshold: float
    reid_window_s: float


@dataclass(frozen=True)
class GesturesConfig:
    """Gesture -> Command mapping and debounce times [s]."""

    mapping: dict[str, str]
    min_score: float
    hold_s: float
    stop_hold_s: float
    pause_hold_s: float
    repeat_block_s: float
    only_target: bool
    shape_min_prob: float


@dataclass(frozen=True)
class PhotosConfig:
    """Photo gesture: countdown [s], photos per burst, gap [s], cap per run, folder."""

    countdown_s: float
    burst: int
    interval_s: float
    max_per_session: int
    folder: str


@dataclass(frozen=True)
class RatesConfig:
    perception_hz: float
    control_hz: float


@dataclass(frozen=True)
class SimPerceptionConfig:
    """Fake camera of the 2D sim: range [m], delay [s], noise [m, rad], dropout chance."""

    max_range_m: float
    delay_s: float
    noise_pos_m: float
    noise_heading_rad: float
    dropout_prob: float


@dataclass(frozen=True)
class SimConfig:
    """2D sim: time step, robot lag and delay [s], scripted person speed [m/s]."""

    dt: float
    robot_tau_s: float
    cmd_delay_s: float
    person_speed: float
    perception: SimPerceptionConfig


@dataclass(frozen=True)
class LidarConfig:
    """Which LiDAR feeds the people-finder: "3d" (Unitree L1) or "2d" (one flat scan)."""

    kind: str
    plane_height_m: float


@dataclass(frozen=True)
class DefaultConfig:
    camera: CameraConfig
    models: ModelsConfig
    perception: PerceptionConfig
    gestures: GesturesConfig
    rates: RatesConfig
    sim: SimConfig
    lidar: LidarConfig
    photos: PhotosConfig


def _non_negative(value: Any, where: str) -> float:
    value = _number(value, where)
    if value < 0:
        raise ConfigError(f"{where}: must be >= 0, got {value}")
    return value


def _int(value: Any, where: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{where}: expected an integer, got {value!r}")
    if value < minimum:
        raise ConfigError(f"{where}: must be >= {minimum}, got {value}")
    return value


def load_default(path: Path | None = None) -> DefaultConfig:
    """Load default.yaml (camera, model names, loop rates, sim step)."""
    path = path or CONFIG_DIR / "default.yaml"
    data = _read_yaml(path)
    name = path.name
    _check_keys(
        data,
        {"camera", "models", "perception", "gestures", "rates", "sim", "lidar", "photos"},
        name,
    )

    lid = _section(data, "lidar", name)
    _check_keys(lid, set(LidarConfig.__dataclass_fields__), f"{name}:lidar")
    if lid["kind"] not in ("2d", "3d"):
        raise ConfigError(f"{name}:lidar.kind must be '2d' or '3d', got {lid['kind']!r}")
    lidar = LidarConfig(
        kind=lid["kind"],
        plane_height_m=_number(
            lid["plane_height_m"], f"{name}:lidar.plane_height_m", positive=True
        ),
    )

    cam = _section(data, "camera", name)
    _check_keys(cam, set(CameraConfig.__dataclass_fields__), f"{name}:camera")
    camera = CameraConfig(
        webcam_index=_int(cam["webcam_index"], f"{name}:camera.webcam_index"),
        width=_int(cam["width"], f"{name}:camera.width", minimum=1),
        height=_int(cam["height"], f"{name}:camera.height", minimum=1),
        hfov_webcam_deg=_number(
            cam["hfov_webcam_deg"], f"{name}:camera.hfov_webcam_deg", positive=True
        ),
        hfov_go2_deg=_number(cam["hfov_go2_deg"], f"{name}:camera.hfov_go2_deg", positive=True),
    )
    for key in ("hfov_webcam_deg", "hfov_go2_deg"):
        if getattr(camera, key) >= 360:
            raise ConfigError(f"{name}:camera.{key} must be < 360")

    mod = _section(data, "models", name)
    _check_keys(mod, set(ModelsConfig.__dataclass_fields__), f"{name}:models")
    for key, value in mod.items():
        if not isinstance(value, str) or not value:
            raise ConfigError(f"{name}:models.{key}: expected a non-empty string")
    models = ModelsConfig(**mod)

    per_raw = _section(data, "perception", name)
    _check_keys(per_raw, set(PerceptionConfig.__dataclass_fields__), f"{name}:perception")
    w = f"{name}:perception"
    perception = PerceptionConfig(
        conf=_number(per_raw["conf"], f"{w}.conf", positive=True),
        iou=_number(per_raw["iou"], f"{w}.iou", positive=True),
        person_height_m=_number(per_raw["person_height_m"], f"{w}.person_height_m", positive=True),
        track_iou_min=_number(per_raw["track_iou_min"], f"{w}.track_iou_min", positive=True),
        track_max_lost=_int(per_raw["track_max_lost"], f"{w}.track_max_lost", minimum=1),
        camera_x_webcam_m=_number(per_raw["camera_x_webcam_m"], f"{w}.camera_x_webcam_m"),
        camera_x_go2_m=_number(per_raw["camera_x_go2_m"], f"{w}.camera_x_go2_m"),
        reid_threshold=_number(per_raw["reid_threshold"], f"{w}.reid_threshold", positive=True),
        reid_window_s=_number(per_raw["reid_window_s"], f"{w}.reid_window_s", positive=True),
    )
    for key in ("conf", "iou", "track_iou_min", "reid_threshold"):
        if getattr(perception, key) >= 1:
            raise ConfigError(f"{w}.{key} must be < 1")

    g = _section(data, "gestures", name)
    _check_keys(g, set(GesturesConfig.__dataclass_fields__), f"{name}:gestures")
    mapping = _section(g, "mapping", f"{name}:gestures")
    for key, value in mapping.items():
        if not isinstance(value, str) or not value:
            raise ConfigError(f"{name}:gestures.mapping.{key}: expected a command name")
    if not isinstance(g["only_target"], bool):
        raise ConfigError(f"{name}:gestures.only_target: expected true/false")
    gw = f"{name}:gestures"
    gestures = GesturesConfig(
        mapping=dict(mapping),
        min_score=_number(g["min_score"], f"{gw}.min_score", positive=True),
        hold_s=_number(g["hold_s"], f"{gw}.hold_s", positive=True),
        stop_hold_s=_number(g["stop_hold_s"], f"{gw}.stop_hold_s", positive=True),
        pause_hold_s=_number(g["pause_hold_s"], f"{gw}.pause_hold_s", positive=True),
        repeat_block_s=_non_negative(g["repeat_block_s"], f"{gw}.repeat_block_s"),
        only_target=g["only_target"],
        shape_min_prob=_number(g["shape_min_prob"], f"{gw}.shape_min_prob", positive=True),
    )
    if gestures.shape_min_prob > 1:
        raise ConfigError(f"{gw}.shape_min_prob must be <= 1")

    ph = _section(data, "photos", name)
    _check_keys(ph, set(PhotosConfig.__dataclass_fields__), f"{name}:photos")
    pw = f"{name}:photos"
    if not isinstance(ph["folder"], str) or not ph["folder"]:
        raise ConfigError(f"{pw}.folder: expected a folder name")
    photos = PhotosConfig(
        countdown_s=_non_negative(ph["countdown_s"], f"{pw}.countdown_s"),
        burst=_int(ph["burst"], f"{pw}.burst", minimum=1),
        interval_s=_number(ph["interval_s"], f"{pw}.interval_s", positive=True),
        max_per_session=_int(ph["max_per_session"], f"{pw}.max_per_session", minimum=1),
        folder=ph["folder"],
    )

    rat = _section(data, "rates", name)
    _check_keys(rat, set(RatesConfig.__dataclass_fields__), f"{name}:rates")
    rates = RatesConfig(
        **{k: _number(v, f"{name}:rates.{k}", positive=True) for k, v in rat.items()}
    )

    sim_raw = _section(data, "sim", name)
    _check_keys(sim_raw, set(SimConfig.__dataclass_fields__), f"{name}:sim")
    per = _section(sim_raw, "perception", f"{name}:sim")
    _check_keys(per, set(SimPerceptionConfig.__dataclass_fields__), f"{name}:sim.perception")
    w = f"{name}:sim.perception"
    dropout = _non_negative(per["dropout_prob"], f"{w}.dropout_prob")
    if dropout >= 1:
        raise ConfigError(f"{w}.dropout_prob must be < 1, got {dropout}")
    sim = SimConfig(
        dt=_number(sim_raw["dt"], f"{name}:sim.dt", positive=True),
        robot_tau_s=_number(sim_raw["robot_tau_s"], f"{name}:sim.robot_tau_s", positive=True),
        cmd_delay_s=_non_negative(sim_raw["cmd_delay_s"], f"{name}:sim.cmd_delay_s"),
        person_speed=_number(sim_raw["person_speed"], f"{name}:sim.person_speed", positive=True),
        perception=SimPerceptionConfig(
            max_range_m=_number(per["max_range_m"], f"{w}.max_range_m", positive=True),
            delay_s=_non_negative(per["delay_s"], f"{w}.delay_s"),
            noise_pos_m=_non_negative(per["noise_pos_m"], f"{w}.noise_pos_m"),
            noise_heading_rad=_non_negative(per["noise_heading_rad"], f"{w}.noise_heading_rad"),
            dropout_prob=dropout,
        ),
    )

    return DefaultConfig(
        camera=camera,
        models=models,
        perception=perception,
        gestures=gestures,
        rates=rates,
        sim=sim,
        lidar=lidar,
        photos=photos,
    )


# ---------------------------------------------------------------- all together


@dataclass(frozen=True)
class AppConfig:
    default: DefaultConfig
    modes: ModesConfig
    safety: SafetyConfig


def load_all(config_dir: Path | None = None) -> AppConfig:
    """Load all three files and check that they agree with each other.

    Cross-check: the safety watchdog must allow at least two control periods, or it
    would stop the robot during normal operation.
    """
    d = config_dir or CONFIG_DIR
    cfg = AppConfig(
        default=load_default(d / "default.yaml"),
        modes=load_modes(d / "modes.yaml"),
        safety=load_safety(d / "safety.yaml"),
    )
    control_period = 1.0 / cfg.default.rates.control_hz
    if cfg.safety.watchdog_s < 2 * control_period:
        raise ConfigError(
            f"safety.watchdog_s={cfg.safety.watchdog_s} is shorter than two control "
            f"periods ({2 * control_period:.3f} s at {cfg.default.rates.control_hz} Hz)"
        )
    return cfg
