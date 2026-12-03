#!/usr/bin/env python3
"""Download and verify the model files listed in deploy/models.lock.

Run by deploy/setup.sh inside a small venv (huggingface_hub, PyYAML, gdown).

Per manifest entry:
  1. If the marker file ``<target>/.standin-<name>.json`` exists, matches the manifest
     entry and every recorded file is present with its recorded size: skip, no network.
  2. Otherwise download (Hugging Face: ``hf download`` which resumes partial files and skips
     complete ones; URL: HTTP Range resume; Google Drive: gdown with resume).
  3. Verify against the source (HF API sizes and LFS sha256; sha256 for URL entries), and
     only then write the marker.

Exit status is non-zero if any entry failed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import yaml

MARKER_FMT = ".standin-{name}.json"
CHUNK = 1024 * 1024


def log(msg: str) -> None:
    print(msg, flush=True)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def spec_hash(entry: dict) -> str:
    keys = ("source", "repo", "revision", "include", "url", "sha256", "gdrive_id", "filename", "target")
    spec = {k: entry.get(k) for k in keys}
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024
    return str(n)


def marker_path(dst: Path, entry: dict) -> Path:
    return dst / MARKER_FMT.format(name=entry["name"])


def marker_valid(dst: Path, entry: dict) -> bool:
    mp = marker_path(dst, entry)
    if not mp.is_file():
        return False
    try:
        marker = json.loads(mp.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if marker.get("spec") != spec_hash(entry) or not marker.get("files"):
        return False
    for rel, size in marker["files"].items():
        p = dst / rel
        if not p.is_file() or p.stat().st_size != size:
            return False
    return True


def write_marker(dst: Path, entry: dict, files: dict[str, int], extra: dict) -> None:
    marker = {
        "name": entry["name"],
        "spec": spec_hash(entry),
        "files": files,
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        **extra,
    }
    tmp = marker_path(dst, entry).with_suffix(".tmp")
    tmp.write_text(json.dumps(marker, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(marker_path(dst, entry))


# --------------------------------------------------------------------------- Hugging Face
def fetch_hf(entry: dict, dst: Path, hf_bin: str, dry_run: bool) -> tuple[dict[str, int], dict]:
    from huggingface_hub import HfApi
    from huggingface_hub.utils import filter_repo_objects

    repo, rev = entry["repo"], entry["revision"]
    include = entry.get("include") or []
    token = os.environ.get("HF_TOKEN") or None

    cmd = [hf_bin, "download", repo, "--revision", rev, "--local-dir", str(dst)]
    for pattern in include:
        cmd += ["--include", pattern]

    if dry_run:
        log(f"    [dry-run] {' '.join(cmd)}")
        return {}, {}

    dst.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, HF_HUB_DISABLE_TELEMETRY="1")
    last_rc = 0
    for attempt in range(1, 4):
        # `hf download` resumes *.incomplete files and skips files that are already complete.
        last_rc = subprocess.call(cmd, env=env)
        if last_rc == 0:
            break
        log(f"    hf download exited with {last_rc} (attempt {attempt}/3), retrying in {attempt * 10}s")
        time.sleep(attempt * 10)
    if last_rc != 0:
        raise RuntimeError(f"hf download failed for {repo} after 3 attempts")

    info = HfApi(token=token).model_info(repo, revision=rev, files_metadata=True)
    wanted = list(
        filter_repo_objects(info.siblings or [], allow_patterns=include or None, key=lambda s: s.rfilename)
    )
    if not wanted:
        raise RuntimeError(f"{repo}@{rev}: include patterns {include} match no files")
    files: dict[str, int] = {}
    for sib in wanted:
        local = dst / sib.rfilename
        if not local.is_file():
            raise RuntimeError(f"missing after download: {sib.rfilename}")
        size = local.stat().st_size
        if sib.size is not None and size != sib.size:
            raise RuntimeError(f"size mismatch for {sib.rfilename}: local {size}, hub {sib.size}")
        lfs = getattr(sib, "lfs", None)
        lfs_sha = getattr(lfs, "sha256", None) if lfs is not None else None
        if lfs_sha:
            log(f"    sha256 {sib.rfilename} ({human(size)})")
            if sha256_of(local) != lfs_sha:
                raise RuntimeError(f"sha256 mismatch for {sib.rfilename}")
        files[sib.rfilename] = size
    return files, {"repo": repo, "revision": rev, "resolved_sha": info.sha}


# --------------------------------------------------------------------------- plain URL
def fetch_url(entry: dict, dst: Path, dry_run: bool) -> tuple[dict[str, int], dict]:
    url, name, want = entry["url"], entry["filename"], entry["sha256"]
    if not want:
        raise RuntimeError(f"{entry['name']}: url entries need a sha256")
    final = dst / name
    part = dst / (name + ".part")
    if dry_run:
        log(f"    [dry-run] GET {url} -> {final} (sha256 {want[:12]}...)")
        return {}, {}
    dst.mkdir(parents=True, exist_ok=True)

    if final.is_file() and sha256_of(final) == want:
        return {name: final.stat().st_size}, {"url": url, "sha256": want}

    for attempt in range(1, 4):
        try:
            have = part.stat().st_size if part.exists() else 0
            req = urllib.request.Request(url, headers={"User-Agent": "standin-setup"})
            if have:
                req.add_header("Range", f"bytes={have}-")
            with urllib.request.urlopen(req, timeout=60) as resp:
                mode = "ab" if (have and resp.status == 206) else "wb"
                with part.open(mode) as out:
                    shutil.copyfileobj(resp, out, CHUNK)
            break
        except Exception as exc:  # noqa: BLE001 - retried, then reported
            if "416" in str(exc) and part.exists():
                break  # the .part file is already complete; the checksum below decides
            log(f"    download failed ({exc}), attempt {attempt}/3")
            if attempt == 3:
                raise
            time.sleep(attempt * 5)
    got = sha256_of(part)
    if got != want:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"sha256 mismatch for {url}: expected {want}, got {got}")
    part.replace(final)
    return {name: final.stat().st_size}, {"url": url, "sha256": want}


# --------------------------------------------------------------------------- Google Drive
def fetch_gdrive(entry: dict, dst: Path, dry_run: bool) -> tuple[dict[str, int], dict]:
    name, gid, want = entry["filename"], entry["gdrive_id"], entry.get("sha256")
    final = dst / name
    if dry_run:
        log(f"    [dry-run] gdown id={gid} -> {final}")
        return {}, {}
    dst.mkdir(parents=True, exist_ok=True)
    if not final.is_file():
        import gdown

        try:
            gdown.download(id=gid, output=str(final), quiet=False, resume=True, retries=3)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"Google Drive download failed ({exc}). Download the file manually from "
                f"https://drive.google.com/file/d/{gid}/view and save it as {final}, then re-run."
            ) from exc
    if not final.is_file() or final.stat().st_size == 0:
        raise RuntimeError(f"{final} is missing or empty")
    if want:
        if sha256_of(final) != want:
            raise RuntimeError(f"sha256 mismatch for {final}")
    else:
        log(f"    WARNING no sha256 pinned for {name}; only its presence is checked (TODO in models.lock)")
    return {name: final.stat().st_size}, {"gdrive_id": gid, "sha256": sha256_of(final) if not want else want}


# --------------------------------------------------------------------------- main
def main() -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lock", default=str(here / "models.lock"))
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--with-avatar", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="show what would be fetched; no network writes")
    ap.add_argument("--hf-bin", default=str(Path(sys.executable).with_name("hf")))
    args = ap.parse_args()

    entries = yaml.safe_load(Path(args.lock).read_text(encoding="utf-8"))["models"]
    groups = {"core"} | ({"avatar"} if args.with_avatar else set())
    models_dir = Path(args.models_dir)

    failures: list[str] = []
    done = skipped = 0
    for entry in entries:
        if entry.get("group", "core") not in groups:
            continue
        name = entry["name"]
        dst = models_dir / entry["target"]
        t0 = time.time()
        if marker_valid(dst, entry):
            log(f"[skip] {name}: complete ({entry['target']})")
            skipped += 1
            continue
        log(f"[get ] {name} -> {entry['target']}")
        if entry["source"] == "hf" and entry["revision"] in ("main", "master"):
            log("    note: revision is not pinned")
        try:
            if entry["source"] == "hf":
                files, extra = fetch_hf(entry, dst, args.hf_bin, args.dry_run)
            elif entry["source"] == "url":
                files, extra = fetch_url(entry, dst, args.dry_run)
            elif entry["source"] == "gdrive":
                files, extra = fetch_gdrive(entry, dst, args.dry_run)
            else:
                raise RuntimeError(f"unknown source {entry['source']!r}")
            if args.dry_run:
                continue
            write_marker(dst, entry, files, extra)
            total = sum(files.values())
            log(f"[ ok ] {name}: {len(files)} files, {human(total)}, {time.time() - t0:.0f}s")
            done += 1
        except Exception as exc:  # noqa: BLE001
            log(f"[FAIL] {name}: {exc}")
            failures.append(name)

    log(f"models: {done} downloaded, {skipped} already complete, {len(failures)} failed")
    if failures:
        log("failed: " + ", ".join(failures))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
