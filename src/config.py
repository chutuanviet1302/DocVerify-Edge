"""Centralized YAML + environment configuration loader for DocVerify-Edge."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PIPELINE_CONFIG = PROJECT_ROOT / "configs" / "pipeline.yaml"
DEFAULT_TRT_CONFIG = PROJECT_ROOT / "configs" / "trt_config.yaml"


@dataclass(frozen=True)
class PreprocessingConfig:
    max_image_dim: int = 1600
    pdf_render_dpi: int = 200
    enable_deskew: bool = True
    deskew_max_angle_deg: float = 25.0
    enable_illumination_norm: bool = True
    enable_denoise: bool = True
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: int = 8
    blur_threshold: float = 80.0
    severe_blur_threshold: float = 35.0
    low_contrast_std_threshold: float = 32.0


@dataclass(frozen=True)
class InferenceConfig:
    backend: str = "auto"
    device: str = "auto"
    batch_size: int = 8
    det_input_size: tuple[int, int] = (640, 640)
    rec_input_height: int = 32
    rec_input_width: int = 128
    min_text_score: float = 0.40
    models: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class VerificationConfig:
    confidence_threshold: float = 0.85
    arithmetic_tolerance: float = 0.01
    require_merchant_name: bool = True
    require_total: bool = True
    require_date: bool = False
    max_skew_warning_deg: float = 15.0


@dataclass(frozen=True)
class AppSettings:
    name: str = "DocVerify-Edge"
    version: str = "1.0.0"
    environment: str = "local"
    upload_dir: Path = PROJECT_ROOT / "data" / "uploads"
    sample_dir: Path = PROJECT_ROOT / "data" / "sample_receipts"
    eval_dir: Path = PROJECT_ROOT / "data" / "eval_reports"
    model_dir: Path = PROJECT_ROOT / "artifacts" / "models"
    database_url: str = f"sqlite:///{(PROJECT_ROOT / 'data' / 'docverify.db').as_posix()}"
    mlflow_tracking_uri: str = f"file:///{(PROJECT_ROOT / 'mlruns').as_posix()}"
    mlflow_experiment_name: str = "docverify-edge-benchmarks"
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    verification: VerificationConfig = field(default_factory=VerificationConfig)


def _resolve_path(raw_path: str) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def load_yaml_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(data).__name__}")
    return data


def load_settings(config_path: Path | None = None) -> AppSettings:
    """Load pipeline settings from YAML with environment-variable overrides."""
    path = config_path or Path(os.getenv("DOCVERIFY_CONFIG", str(DEFAULT_PIPELINE_CONFIG)))
    raw = load_yaml_file(path)

    app_raw = raw.get("app", {})
    pre_raw = raw.get("preprocessing", {})
    inf_raw = raw.get("inference", {})
    ver_raw = raw.get("verification", {})
    db_raw = raw.get("database", {})
    mlf_raw = raw.get("mlflow", {})

    det_size_raw = inf_raw.get("det_input_size", [640, 640])
    det_size = (int(det_size_raw[0]), int(det_size_raw[1]))

    default_db_url = db_raw.get("default_url", "sqlite:///./data/docverify.db")
    if default_db_url.startswith("sqlite:///./"):
        rel = default_db_url.removeprefix("sqlite:///./")
        default_db_url = f"sqlite:///{(PROJECT_ROOT / rel).as_posix()}"

    database_url = os.getenv("DATABASE_URL", default_db_url)
    backend_override = os.getenv("DOCVERIFY_BACKEND", inf_raw.get("backend", "auto"))
    default_mlflow_uri = mlf_raw.get("tracking_uri", "sqlite:///./mlruns/mlflow.db")
    if default_mlflow_uri.startswith("sqlite:///./"):
        rel_ml = default_mlflow_uri.removeprefix("sqlite:///./")
        ml_path = PROJECT_ROOT / rel_ml
        ml_path.parent.mkdir(parents=True, exist_ok=True)
        default_mlflow_uri = f"sqlite:///{ml_path.as_posix()}"
    mlflow_uri = os.getenv("MLFLOW_TRACKING_URI", default_mlflow_uri)

    return AppSettings(
        name=str(app_raw.get("name", "DocVerify-Edge")),
        version=str(app_raw.get("version", "1.0.0")),
        environment=os.getenv("DOCVERIFY_ENV", str(app_raw.get("environment", "local"))),
        upload_dir=_resolve_path(str(app_raw.get("upload_dir", "data/uploads"))),
        sample_dir=_resolve_path(str(app_raw.get("sample_dir", "data/sample_receipts"))),
        eval_dir=_resolve_path(str(app_raw.get("eval_dir", "data/eval_reports"))),
        model_dir=_resolve_path(str(app_raw.get("model_dir", "artifacts/models"))),
        database_url=database_url,
        mlflow_tracking_uri=mlflow_uri,
        mlflow_experiment_name=str(mlf_raw.get("experiment_name", "docverify-edge-benchmarks")),
        preprocessing=PreprocessingConfig(
            max_image_dim=int(pre_raw.get("max_image_dim", 1600)),
            pdf_render_dpi=int(pre_raw.get("pdf_render_dpi", 200)),
            enable_deskew=bool(pre_raw.get("enable_deskew", True)),
            deskew_max_angle_deg=float(pre_raw.get("deskew_max_angle_deg", 25.0)),
            enable_illumination_norm=bool(pre_raw.get("enable_illumination_norm", True)),
            enable_denoise=bool(pre_raw.get("enable_denoise", True)),
            clahe_clip_limit=float(pre_raw.get("clahe_clip_limit", 2.0)),
            clahe_tile_grid_size=int(pre_raw.get("clahe_tile_grid_size", 8)),
            blur_threshold=float(pre_raw.get("blur_threshold", 80.0)),
            severe_blur_threshold=float(pre_raw.get("severe_blur_threshold", 35.0)),
            low_contrast_std_threshold=float(pre_raw.get("low_contrast_std_threshold", 32.0)),
        ),
        inference=InferenceConfig(
            backend=str(backend_override),
            device=str(inf_raw.get("device", "auto")),
            batch_size=int(inf_raw.get("batch_size", 8)),
            det_input_size=det_size,
            rec_input_height=int(inf_raw.get("rec_input_height", 32)),
            rec_input_width=int(inf_raw.get("rec_input_width", 128)),
            min_text_score=float(inf_raw.get("min_text_score", 0.40)),
            models={k: str(_resolve_path(v)) for k, v in inf_raw.get("models", {}).items()},
        ),
        verification=VerificationConfig(
            confidence_threshold=float(ver_raw.get("confidence_threshold", 0.85)),
            arithmetic_tolerance=float(ver_raw.get("arithmetic_tolerance", 0.01)),
            require_merchant_name=bool(ver_raw.get("require_merchant_name", True)),
            require_total=bool(ver_raw.get("require_total", True)),
            require_date=bool(ver_raw.get("require_date", False)),
            max_skew_warning_deg=float(ver_raw.get("max_skew_warning_deg", 15.0)),
        ),
    )
