"""Build TensorRT FP16 and INT8 engines from ONNX models for NVIDIA GTX 1650 (4GB VRAM).

Usage:
    python scripts/build_trt_engine.py --precision fp16
    python scripts/build_trt_engine.py --precision int8 --calib-dir data/sample_receipts
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_TRT_CONFIG, load_yaml_file


def _prepare_calibration_batches(
    calib_dir: Path,
    input_shape: tuple[int, int, int, int],
    max_samples: int = 32,
) -> list[np.ndarray]:
    _, _, h, w = input_shape
    images = sorted(calib_dir.glob("*.png"))[:max_samples]
    batches: list[np.ndarray] = []
    for img_path in images:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        resized = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        chw = np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[None, ...])
        batches.append(chw)
    return batches


def build_engine(
    onnx_path: Path,
    engine_path: Path,
    precision: str,
    profile_cfg: dict[str, list[int]],
    workspace_mb: int = 1024,
    calib_dir: Path | None = None,
    cache_file: Path | None = None,
) -> Path:
    """Compile an ONNX graph into a serialized TensorRT .engine file."""
    try:
        import tensorrt as trt  # type: ignore[import-not-found]
    except ImportError as exc:
        trtexec_flags = "--fp16" if precision == "fp16" else "--int8 --fp16"
        raise RuntimeError(
            "TensorRT Python package is not installed on this host.\n"
            "Install TensorRT (or run inside nvcr.io/nvidia/tensorrt container) or execute:\n"
            f"  trtexec --onnx={onnx_path} --saveEngine={engine_path} "
            f"--memPoolSize=workspace:{workspace_mb}M {trtexec_flags}"
        ) from exc

    if not onnx_path.exists():
        raise FileNotFoundError(
            f"ONNX model not found at {onnx_path}. Run `python scripts/export_onnx.py` first."
        )

    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)

    if not parser.parse(onnx_path.read_bytes()):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError(f"Failed to parse ONNX model {onnx_path}:\n" + "\n".join(errors))

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb * (1 << 20))

    # Optimization profile for dynamic batch / spatial dimensions
    profile = builder.create_optimization_profile()
    input_tensor = network.get_input(0)
    profile.set_shape(
        input_tensor.name,
        tuple(profile_cfg["min_shape"]),
        tuple(profile_cfg["opt_shape"]),
        tuple(profile_cfg["max_shape"]),
    )
    config.add_optimization_profile(profile)

    if precision in {"fp16", "int8"} and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)

    if precision == "int8":
        if not builder.platform_has_fast_int8:
            raise RuntimeError("Target GPU does not advertise fast INT8 support.")
        config.set_flag(trt.BuilderFlag.INT8)
        if calib_dir and calib_dir.exists():
            config.int8_calibrator = _make_entropy_calibrator(
                trt=trt,
                calib_dir=calib_dir,
                opt_shape=tuple(profile_cfg["opt_shape"]),
                cache_file=cache_file or engine_path.with_suffix(".cache"),
            )

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"TensorRT failed to build engine for {onnx_path}")

    engine_path.parent.mkdir(parents=True, exist_ok=True)
    engine_path.write_bytes(bytes(serialized))
    return engine_path


def _make_entropy_calibrator(
    trt: Any,
    calib_dir: Path,
    opt_shape: tuple[int, int, int, int],
    cache_file: Path,
) -> Any:
    import pycuda.driver as cuda  # type: ignore[import-not-found]

    batches = _prepare_calibration_batches(calib_dir, opt_shape)

    class ReceiptEntropyCalibrator(trt.IInt8EntropyCalibrator2):
        def __init__(self) -> None:
            super().__init__()
            self.index = 0
            sample_nbytes = int(np.prod(opt_shape)) * np.dtype(np.float32).itemsize
            self.device_input = cuda.mem_alloc(sample_nbytes)

        def get_batch_size(self) -> int:
            return opt_shape[0]

        def get_batch(self, names: list[str]) -> list[int] | None:
            if self.index >= len(batches):
                return None
            batch = batches[self.index]
            self.index += 1
            cuda.memcpy_htod(self.device_input, batch)
            return [int(self.device_input)]

        def read_calibration_cache(self) -> bytes | None:
            return cache_file.read_bytes() if cache_file.exists() else None

        def write_calibration_cache(self, cache: bytes) -> None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_bytes(cache)

    return ReceiptEntropyCalibrator()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build TensorRT FP16/INT8 engines for GTX 1650.")
    parser.add_argument("--precision", choices=["fp16", "int8"], default="fp16")
    parser.add_argument("--config", type=Path, default=DEFAULT_TRT_CONFIG)
    parser.add_argument("--models-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "models")
    parser.add_argument("--calib-dir", type=Path, default=PROJECT_ROOT / "data" / "sample_receipts")
    args = parser.parse_args()

    cfg = load_yaml_file(args.config)
    workspace_mb = int(cfg.get("hardware_target", {}).get("max_workspace_mb", 1024))

    targets = [
        ("detector", "dbnet_det_fp32.onnx", f"dbnet_det_{args.precision}.engine"),
        ("recognizer", "parseq_rec_fp32.onnx", f"parseq_rec_{args.precision}.engine"),
    ]
    for section, src_name, dst_name in targets:
        onnx_path = args.models_dir / src_name
        engine_path = args.models_dir / dst_name
        try:
            built = build_engine(
                onnx_path=onnx_path,
                engine_path=engine_path,
                precision=args.precision,
                profile_cfg=cfg[section]["trt_profile"],
                workspace_mb=workspace_mb,
                calib_dir=args.calib_dir,
            )
            print(f"[TensorRT] Built {built} ({built.stat().st_size / 1e6:.2f} MB)")
        except RuntimeError as err:
            print(f"[TensorRT INFO] {err}")
            sys.exit(0)


if __name__ == "__main__":
    main()
