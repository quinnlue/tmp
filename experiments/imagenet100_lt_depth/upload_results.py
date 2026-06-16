from __future__ import annotations

import argparse
import os
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", default="artifacts/imagenet100_lt_depth")
    parser.add_argument("--repo", default=os.environ.get("REPO"))
    parser.add_argument("--private", action="store_true", default=True)
    return parser.parse_args()


def main() -> None:
    from huggingface_hub import HfApi

    args = parse_args()
    token = os.environ["HF_TOKEN"]
    api = HfApi(token=token)
    me = api.whoami()["name"]
    repo_id = args.repo or f"{me}/imagenet100-lt-16k-depth-mgd"
    artifact_dir = Path(args.artifact_dir)
    api.create_repo(repo_id, repo_type="dataset", private=args.private, exist_ok=True)
    commit = api.upload_folder(
        folder_path=str(artifact_dir),
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Upload ImageNet-100-LT MGD depth artifacts",
        allow_patterns=["*.json", "*.md", "*.png"],
        ignore_patterns=["*.pt", "*.pth", "*.log"],
    )
    print(f"uploaded {artifact_dir} -> https://huggingface.co/datasets/{repo_id}", flush=True)
    print(f"commit {commit.oid} {commit.commit_url}", flush=True)


if __name__ == "__main__":
    main()

