"""Upload the two checkpoints to a single HF dataset repo as tagged commits.

checkpoint-1 commit -> tag `checkpoint-1`
checkpoint-2 commit -> tag `checkpoint-2`  (becomes main HEAD)

Needs HF_TOKEN (write) in the environment. Repo name via REPO env or --repo,
default <your-namespace>/imagenet100-lt-16k.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi

OUT = Path(os.environ.get("OUT", "/workspace/out"))


def upload_one(api, repo_id, folder, tag, message):
    commit = api.upload_folder(
        folder_path=str(folder),
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=message,
        delete_patterns=["data/*.parquet"],
    )
    tags = {t.name for t in api.list_repo_refs(repo_id, repo_type="dataset").tags}
    if tag in tags:
        api.delete_tag(repo_id, tag=tag, repo_type="dataset")
    api.create_tag(repo_id, tag=tag, revision=commit.oid, repo_type="dataset",
                   tag_message=message)
    print(f"{tag}: {commit.oid}  {commit.commit_url}", flush=True)
    return commit.oid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.environ.get("REPO"))
    ap.add_argument("--private", action="store_true", default=True)
    args = ap.parse_args()

    token = os.environ["HF_TOKEN"]
    api = HfApi(token=token)
    me = api.whoami()["name"]
    repo_id = args.repo or f"{me}/imagenet100-lt-16k"
    print("uploading as", me, "->", repo_id, flush=True)

    api.create_repo(repo_id, repo_type="dataset", private=args.private, exist_ok=True)
    upload_one(api, repo_id, OUT / "hub_ckpt1", "checkpoint-1",
               "Checkpoint 1: 16k long-tail train + 2k val + 2k test (standardized)")
    upload_one(api, repo_id, OUT / "hub_ckpt2", "checkpoint-2",
               "Checkpoint 2: add DINOv2-small embeddings + 128-way cluster ids")
    print("DONE ->", f"https://huggingface.co/datasets/{repo_id}", flush=True)


if __name__ == "__main__":
    main()
