"""Deploy DocVerify-Edge to Hugging Face Spaces (Static Showcase = 100% Free, or Docker = Pro).

Usage:
    python scripts/deploy_hf_space.py --sdk static
    python scripts/deploy_hf_space.py --sdk docker
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
import time
from pathlib import Path

from huggingface_hub import HfApi

PROJECT_ROOT = Path(__file__).resolve().parent.parent

STATIC_FRONTMATTER = """---
title: DocVerify-Edge
emoji: 🧾
colorFrom: blue
colorTo: green
sdk: static
pinned: true
short_description: On-premise Receipt OCR, SpatialLayoutKIE ONNX & HITL Studio
---

"""

DOCKER_FRONTMATTER = """---
title: DocVerify-Edge
emoji: 🧾
colorFrom: blue
colorTo: green
sdk: docker
app_port: 8000
pinned: true
short_description: On-premise Receipt OCR, SpatialLayoutKIE ONNX & HITL Studio
---

"""

INCLUDE_FILES = (
    "Dockerfile",
    "pyproject.toml",
    "README.md",
    "artifacts/models/spatial_kie.onnx",
)

INCLUDE_DIRS = (
    "configs",
    "src",
    "ui",
    "scripts",
    "data/sample_receipts",
    "data/eval_reports",
    "docs/screenshots",
)


def _stage_static_bundle(staging_dir: Path) -> None:
    demo_dir = PROJECT_ROOT / "docs" / "demo"
    if not (demo_dir / "index.html").exists():
        raise FileNotFoundError(
            f"Static demo bundle not found at {demo_dir}. Run `python scripts/build_static_demo.py` first."
        )
    shutil.copytree(demo_dir, staging_dir, dirs_exist_ok=True)
    readme_text = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    (staging_dir / "README.md").write_text(STATIC_FRONTMATTER + readme_text, encoding="utf-8")


def _stage_docker_bundle(staging_dir: Path) -> None:
    for rel_file in INCLUDE_FILES:
        src = PROJECT_ROOT / rel_file
        if not src.exists():
            raise FileNotFoundError(f"Required deploy file missing: {src}")
        dst = staging_dir / rel_file
        dst.parent.mkdir(parents=True, exist_ok=True)
        if rel_file == "README.md":
            dst.write_text(DOCKER_FRONTMATTER + src.read_text(encoding="utf-8"), encoding="utf-8")
        else:
            shutil.copy2(src, dst)

    for rel_dir in INCLUDE_DIRS:
        src_dir = PROJECT_ROOT / rel_dir
        if not src_dir.exists():
            continue
        shutil.copytree(
            src_dir,
            staging_dir / rel_dir,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"),
        )


def deploy_to_hf_space(
    space_name: str = "DocVerify-Edge",
    sdk: str = "static",
    wait: bool = True,
) -> dict[str, str]:
    api = HfApi()
    user_info = api.whoami()
    username = user_info["name"]
    repo_id = f"{username}/{space_name}"
    space_url = f"https://huggingface.co/spaces/{repo_id}"
    suffix = "static.hf.space" if sdk == "static" else "hf.space"
    direct_url = f"https://{username.lower().replace('_', '-')}-{space_name.lower().replace('_', '-')}.{suffix}"

    print(f"[HF Spaces] Authenticated as '{username}'. Creating/updating {sdk} Space: {repo_id}", flush=True)
    api.create_repo(
        repo_id=repo_id,
        repo_type="space",
        space_sdk=sdk,
        private=False,
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory(prefix="docverify_hf_space_") as tmp:
        staging = Path(tmp)
        if sdk == "static":
            _stage_static_bundle(staging)
        else:
            _stage_docker_bundle(staging)

        print(f"[HF Spaces] Uploading {sdk} bundle to {repo_id}...", flush=True)
        api.upload_folder(
            folder_path=str(staging),
            repo_id=repo_id,
            repo_type="space",
            commit_message=f"Deploy DocVerify-Edge ({sdk} Space)",
        )

    stage = "RUNNING"
    if wait and sdk != "static":
        deadline = time.time() + 600
        while time.time() < deadline:
            runtime = api.get_space_runtime(repo_id=repo_id)
            stage = str(runtime.stage)
            print(f"[HF Spaces] Runtime stage: {stage}", flush=True)
            if stage == "RUNNING":
                break
            if stage in {"BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR"}:
                raise RuntimeError(f"Space failed: {stage}")
            time.sleep(10)
    else:
        runtime = api.get_space_runtime(repo_id=repo_id)
        stage = str(runtime.stage)

    return {
        "repo_id": repo_id,
        "sdk": sdk,
        "space_url": space_url,
        "direct_url": direct_url,
        "stage": stage,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Deploy DocVerify-Edge to Hugging Face Spaces.")
    parser.add_argument("--space-name", type=str, default="DocVerify-Edge")
    parser.add_argument("--sdk", choices=["static", "docker"], default="static")
    parser.add_argument("--no-wait", action="store_true")
    args = parser.parse_args()

    result = deploy_to_hf_space(space_name=args.space_name, sdk=args.sdk, wait=not args.no_wait)
    print("\n=== DEPLOYMENT SUMMARY ===")
    for k, v in result.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
