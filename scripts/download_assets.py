#!/usr/bin/env python3
import os
import sys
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
            for chunk in r.iter_content(chunk_size=1<<20):
                if chunk:
                    f.write(chunk)

def ensure_music2latent(cd4mt_root: Path):
    # weights live under src/music2latent/music2latent/models/music2latent.pt
    dst = cd4mt_root/"src/music2latent/music2latent/models/music2latent.pt"
    if dst.exists():
        log(f"exists: {dst}")
        return
    # HF repo hosts the pt
    download_file("SonyCSLParis/music2latent", "music2latent.pt", dst)

def ensure_cd4mt_resume_example(cd4mt_root: Path):
    # Optional example path from config cd4mt_medium.yaml (you can overwrite or skip)
    dst = cd4mt_root/"checkpoints/snapshots/ct_unet_ema_best_val0.073735.pth"
    if dst.exists():
        log(f"exists: {dst}")
        return
    log(f"placeholder created (supply your own file later): {dst}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    open(dst, "wb").close()

def ensure_cd4mt_clap(cd4mt_root: Path, url: str | None):
    # If you plan to enable CLAP+FiLM
    dst = cd4mt_root/"checkpoints/clap-ckpt.pt"
    if dst.exists():
        log(f"exists: {dst}")
        return
    # Try user-provided URL first; otherwise leave placeholder
    if url:
        download_via_url(url, dst)
    else:
        log(f"placeholder created (set --cd4mt-clap-url to download): {dst}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        open(dst, "wb").close()

def ensure_audiolcm_main(audiolcm_root: Path):
    dst = audiolcm_root/"ckpt/audiolcm.ckpt"
    if dst.exists():
        log(f"exists: {dst}")
    else:
        # hosted under author’s repo
        download_file("liuhuadai/AudioLCM", "audiolcm.ckpt", dst)

def ensure_audiolcm_bigvgan(audiolcm_root: Path):
    # Expect two files in vocoder/logs/bigvnat16k93.5w
    base = audiolcm_root/"vocoder/logs/bigvnat16k93.5w"
    want = {
        "args.yml": ("liuhuadai/AudioLCM", "vocoder_logs_bigvnat16k93.5w_args.yml"),
        "best_netG.pt": ("liuhuadai/AudioLCM", "vocoder_logs_bigvnat16k93.5w_best_netG.pt"),
    }
    for fname, (repo, remote) in want.items():
        dst = base/fname
        if dst.exists():
            log(f"exists: {dst}")
            continue
        try:
            download_file(repo, remote, dst)
        except Exception as e:
            log(f"WARN: could not fetch {remote} from {repo}: {e}. Creating placeholder: {dst}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            open(dst, "wb").close()

def ensure_audiolcm_text_models(audiolcm_root: Path):
    # T5 and BERT snapshots
    t5_dir = audiolcm_root/"ldm/modules/encoders/CLAP/t5-v1_1-large"
    bert_dir = audiolcm_root/"ldm/modules/encoders/CLAP/bert-base-uncased"
    if not t5_dir.exists():
        snapshot("google/t5-v1_1-large", t5_dir)
    else:
        log(f"exists: {t5_dir}")
    if not bert_dir.exists():
        snapshot("google-bert/bert-base-uncased", bert_dir)
    else:
        log(f"exists: {bert_dir}")

def ensure_audiolcm_clap_weights(audiolcm_root: Path):
    dst = audiolcm_root/"useful_ckpts/CLAP/CLAP_weights_2022.pth"
    if dst.exists():
        log(f"exists: {dst}")
        return
    download_file("microsoft/msclap", "CLAP_weights_2022.pth", dst)

def ensure_audiolcm_lpaps(audiolcm_root: Path):
    # Pre-download to avoid runtime fetch in AudioLCM/ldm/util.get_ckpt_path
    base = audiolcm_root/"ldm/modules/autoencoder/lpaps"
    files = {
        "vggishish16.pt": "https://a3s.fi/swift/v1/AUTH_a235c0f452d648828f745589cde1219a/specvqgan_public/vggishish16.pt",
        "train_means_stds_melspec_10s_22050hz.txt": "https://a3s.fi/swift/v1/AUTH_a235c0f452d648828f745589cde1219a/specvqgan_public/train_means_stds_melspec_10s_22050hz.txt",
        "melception-21-05-10T09-28-40.pt": "https://a3s.fi/swift/v1/AUTH_a235c0f452d648828f745589cde1219a/specvqgan_public/melception-21-05-10T09-28-40.pt",
    }
    for fname, url in files.items():
        dst = base/fname
        if dst.exists():
            log(f"exists: {dst}")
            continue
        try:
            download_via_url(url, dst)
        except Exception as e:
            log(f"WARN: could not fetch {url}: {e}. Creating placeholder: {dst}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            open(dst, "wb").close()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mirror", default=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"), help="HF mirror endpoint")
    p.add_argument("--cd4mt-root", default="/data1/yuchen/cd4mt_a800", help="cd4mt repo root")
    p.add_argument("--audiolcm-root", default=str(Path(__file__).resolve().parents[1]/"AudioLCM"), help="AudioLCM repo root")
    p.add_argument("--cd4mt-clap-url", default="", help="optional direct URL to clap-ckpt.pt")
    p.add_argument("--which", nargs="+", default=["cd4mt", "audiolcm"], choices=["cd4mt", "audiolcm"], help="which assets to fetch")
    args = p.parse_args()

    set_hf_endpoint(args.mirror)

    if "cd4mt" in args.which:
        cdroot = Path(args.cd4mt_root)
        ensure_music2latent(cdroot)
        ensure_cd4mt_resume_example(cdroot)
        ensure_cd4mt_clap(cdroot, args.cd4mt_clap_url or None)

    if "audiolcm" in args.which:
        ar = Path(args.audiolcm_root)
        ensure_audiolcm_main(ar)
        ensure_audiolcm_bigvgan(ar)
        ensure_audiolcm_text_models(ar)
        ensure_audiolcm_clap_weights(ar)
        ensure_audiolcm_lpaps(ar)

    log("done")

if __name__ == "__main__":
    main()

