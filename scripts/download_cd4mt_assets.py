#!/usr/bin/env python3
import os
import argparse
from pathlib import Path


def log(msg: str):
    print(f"[assets] {msg}")


def set_hf_endpoint(mirror: str | None):
    if mirror:
        os.environ["HF_ENDPOINT"] = mirror
        log(f"HF_ENDPOINT={mirror}")
    elif not os.environ.get("HF_ENDPOINT"):
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        log("HF_ENDPOINT=https://hf-mirror.com (default)")


def snapshot(repo_id: str, local_dir: Path, allow_patterns=None, ignore_patterns=None):
    from huggingface_hub import snapshot_download
    local_dir.mkdir(parents=True, exist_ok=True)
    log(f"snapshot {repo_id} -> {local_dir}")
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(local_dir),
        local_dir_use_symlinks=False,
        allow_patterns=allow_patterns,
        ignore_patterns=ignore_patterns,
        resume_download=True,
    )


def download_file(repo_id: str, filename: str, local_path: Path):
    from huggingface_hub import hf_hub_download
    local_path.parent.mkdir(parents=True, exist_ok=True)
    log(f"download {repo_id}/{filename} -> {local_path}")
    p = hf_hub_download(repo_id=repo_id, filename=filename)
    Path(p).replace(local_path)


def download_via_url(url: str, local_path: Path):
    import requests
    local_path.parent.mkdir(parents=True, exist_ok=True)
    log(f"GET {url} -> {local_path}")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(local_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)


def ensure_music2latent(cd4mt_root: Path):
    # weights live under src/music2latent/music2latent/models/music2latent.pt
    dst = cd4mt_root / "src/music2latent/music2latent/models/music2latent.pt"
    if dst.exists():
        log(f"exists: {dst}")
        return
    download_file("SonyCSLParis/music2latent", "music2latent.pt", dst)


def ensure_cd4mt_resume_example(cd4mt_root: Path):
    # Optional placeholder for resume path used in example config
    dst = cd4mt_root / "checkpoints/snapshots/ct_unet_ema_best_val0.073735.pth"
    if dst.exists():
        log(f"exists: {dst}")
        return
    log(f"placeholder created (supply your own file later): {dst}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    open(dst, "wb").close()


def ensure_cd4mt_clap(cd4mt_root: Path, url: str | None):
    # If you plan to enable CLAP+FiLM later
    dst = cd4mt_root / "checkpoints/clap-ckpt.pt"
    if dst.exists():
        log(f"exists: {dst}")
        return
    if url:
        download_via_url(url, dst)
    else:
        log(f"placeholder created (set --clap-url to download): {dst}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        open(dst, "wb").close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mirror", default=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"), help="HF mirror endpoint")
    p.add_argument("--cd4mt-root", default=str(Path(__file__).resolve().parents[1]), help="cd4mt repo root")
    p.add_argument("--clap-url", default="", help="optional direct URL to clap-ckpt.pt")
    args = p.parse_args()

    set_hf_endpoint(args.mirror)
    cdroot = Path(args.cd4mt_root)
    ensure_music2latent(cdroot)
    ensure_cd4mt_resume_example(cdroot)
    ensure_cd4mt_clap(cdroot, args.clap_url or None)
    log("done")


if __name__ == "__main__":
    main()

