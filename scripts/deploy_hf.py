"""Deploy FinSight to two free Hugging Face Docker Spaces (API + UI).

Usage (HF_TOKEN in env; GROQ_API_KEY in env is optional and is stored as a Space *secret*):
  python scripts/deploy_hf.py --api-space <user>/finsight-api --ui-space <user>/finsight
"""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]

API_README = """---
title: FinSight API
emoji: 📑
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
short_description: Grounded RAG API over Indian financial documents
---

FastAPI backend for [FinSight]({repo}). Open `/docs` for the interactive API.
"""

UI_README = """---
title: FinSight
emoji: 📑
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
short_description: Ask Indian bank reports & RBI circulars, with cited answers
---

Streamlit UI for [FinSight]({repo}) - hybrid retrieval, page-level citations, abstention.
"""


def space_url(space: str) -> str:
    """https://<owner>-<name>.hf.space."""
    return (
        "https://"
        + space.replace("/", "-").replace("_", "-").replace(".", "-").lower()
        + ".hf.space"
    )


def stage(files: dict[str, Path], readme: str) -> Path:
    """Copy files/dirs into a temp folder laid out for the Space."""
    tmp = Path(tempfile.mkdtemp(prefix="finsight-space-"))
    for dest, src in files.items():
        target = tmp / dest
        target.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, target, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        else:
            shutil.copy(src, target)
    (tmp / "README.md").write_text(readme)
    return tmp


def main() -> None:
    """Create/update both Spaces."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--api-space", required=True)
    ap.add_argument("--ui-space", required=True)
    ap.add_argument("--repo-url", default=os.environ.get("REPO_URL", "https://github.com"))
    args = ap.parse_args()
    api = HfApi(token=os.environ["HF_TOKEN"])

    # ---- API Space
    api.create_repo(args.api_space, repo_type="space", space_sdk="docker", exist_ok=True)
    api_dir = stage(
        {
            "Dockerfile": ROOT / "docker" / "Dockerfile.api",
            "requirements.txt": ROOT / "requirements.txt",
            "src": ROOT / "src",
            "configs": ROOT / "configs",
            "data/deploy": ROOT / "data" / "deploy",
        },
        API_README.format(repo=args.repo_url),
    )
    api.add_space_variable(args.api_space, "LLM_PROVIDER", os.environ.get("LLM_PROVIDER", "groq"))
    api.add_space_variable(args.api_space, "RATE_LIMIT_PER_MIN", "10")
    if os.environ.get("GROQ_API_KEY"):
        api.add_space_secret(args.api_space, "GROQ_API_KEY", os.environ["GROQ_API_KEY"])
    api.upload_folder(
        folder_path=str(api_dir),
        repo_id=args.api_space,
        repo_type="space",
        commit_message="deploy FinSight API",
        delete_patterns=["src/**", "configs/**"],
    )
    print(
        "API Space:", f"https://huggingface.co/spaces/{args.api_space}", space_url(args.api_space)
    )

    # ---- UI Space
    api.create_repo(args.ui_space, repo_type="space", space_sdk="docker", exist_ok=True)
    ui_dir = stage(
        {
            "Dockerfile": ROOT / "docker" / "Dockerfile.ui",
            "requirements-ui.txt": ROOT / "requirements-ui.txt",
            "app": ROOT / "app",
            "reports": ROOT / "reports",
        },
        UI_README.format(repo=args.repo_url),
    )
    api.add_space_variable(args.ui_space, "API_URL", space_url(args.api_space))
    api.upload_folder(
        folder_path=str(ui_dir),
        repo_id=args.ui_space,
        repo_type="space",
        commit_message="deploy FinSight UI",
    )
    print("UI Space:", f"https://huggingface.co/spaces/{args.ui_space}", space_url(args.ui_space))


if __name__ == "__main__":
    main()
