"""Idempotent downloader for the 7 open-access physiological/affective/esports benchmarks.

Downloads strictly into data/raw/<dataset>/ and leaves raw data untouched afterward.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import pickle
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
TMP_DIR = ROOT / "analysis" / "out" / "_tmp_downloads"
WESAD_URL = "https://uni-siegen.sciebo.de/s/HGdUkoNlW1Ub0Gx/download"
WESAD_EXPECTED_BYTES = 2_249_444_501
WESAD_SUBJECTS = ["S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10", "S11", "S13", "S14", "S15", "S16", "S17"]


def download_file(url: str, dest: Path, label: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024:
        print(f"[SKIP] {label}: already exists ({dest.stat().st_size / 1e6:.2f} MB)")
        return
    print(f"[DOWN] {label}: {url} -> {dest}")
    req = urllib.request.Request(url, headers={"User-Agent": "IEEE-TAFFC-Research-Downloader/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(dest, "wb") as f:
        shutil.copyfileobj(resp, f, length=1024 * 1024)
    print(f"[DONE] {label}: {dest.stat().st_size / 1e6:.2f} MB")


def extract_zip(zip_path: Path, out_dir: Path, label: str) -> None:
    marker = out_dir / ".extracted_ok"
    if marker.exists():
        print(f"[SKIP] {label}: already extracted at {out_dir}")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[UNZIP] {label}: {zip_path} -> {out_dir}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)
    marker.write_text("ok\n", encoding="utf-8")
    print(f"[OK] {label}: extracted")


def clone_ceap360vr(out_dir: Path) -> bool:
    marker = out_dir / ".extracted_ok"
    if marker.exists():
        print(f"[SKIP] ceap360vr: already cloned at {out_dir}")
        return True
    if out_dir.exists():
        shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    url = "https://github.com/cwi-dis/CEAP-360VR-Dataset.git"
    print(f"[GIT] Sparse cloning CEAP-360VR Physio + Annotation + Questionnaire -> {out_dir}")
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", url, str(out_dir)],
            check=True,
            capture_output=True,
            text=True,
            timeout=300,
        )
        subprocess.run(
            [
                "git",
                "-C",
                str(out_dir),
                "sparse-checkout",
                "set",
                "CEAP-360VR/2_QuestionnaireData",
                "CEAP-360VR/3_AnnotationData",
                "CEAP-360VR/5_PhysioData",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=600,
        )
        marker.write_text("ok\n", encoding="utf-8")
        print("[OK] ceap360vr: sparse checkout complete")
        return True
    except Exception as exc:
        print(f"[WARN] ceap360vr sparse clone failed: {exc}")
        return False


def _download_wesad_chunk(url: str, part_path: Path, start: int, end: int, cid: int) -> int:
    """Download an HTTP byte-range chunk with resume & retry support."""
    expected = end - start + 1
    part_path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(5):
        existing = part_path.stat().st_size if part_path.exists() else 0
        if existing >= expected:
            return expected
        cur_start = start + existing
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "IEEE-TAFFC-Research-Downloader/1.0",
                "Range": f"bytes={cur_start}-{end}",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                mode = "ab" if existing > 0 and resp.status == 206 else "wb"
                if mode == "wb" and existing > 0:
                    existing = 0
                    cur_start = start
                with open(part_path, mode) as f:
                    while True:
                        buf = resp.read(1024 * 256)
                        if not buf:
                            break
                        f.write(buf)
            done = part_path.stat().st_size
            if done >= expected:
                return expected
        except Exception as exc:
            print(f"[RETRY] wesad chunk {cid} attempt {attempt + 1}/5: {exc}", flush=True)
    raise RuntimeError(f"Failed WESAD chunk {cid} ({start}-{end})")


def download_wesad() -> bool:
    """Download & extract official University of Siegen WESAD archive (15 healthy subjects)."""
    out_dir = RAW_DIR / "wesad"
    marker = out_dir / ".extracted_ok"
    if marker.exists():
        print(f"[SKIP] wesad: already extracted and verified at {out_dir}", flush=True)
        return True

    zip_path = TMP_DIR / "WESAD.zip"
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Probe Content-Length via HEAD / small Range GET
    total_bytes = WESAD_EXPECTED_BYTES
    try:
        req = urllib.request.Request(WESAD_URL, method="HEAD", headers={"User-Agent": "IEEE-TAFFC-Research-Downloader/1.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            cl = r.headers.get("Content-Length")
            if cl and int(cl) > 100_000_000:
                total_bytes = int(cl)
    except Exception:
        pass

    if not (zip_path.exists() and zip_path.stat().st_size == total_bytes):
        n_parts = 4
        chunk_sz = total_bytes // n_parts
        ranges = []
        for idx in range(n_parts):
            s = idx * chunk_sz
            e = (total_bytes - 1) if idx == n_parts - 1 else (s + chunk_sz - 1)
            ranges.append((idx, s, e, TMP_DIR / f"WESAD.zip.part{idx}"))

        print(f"[DOWN] wesad: downloading {total_bytes / 1e9:.3f} GB in {n_parts} resumable range streams...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_parts) as ex:
            futs = [
                ex.submit(_download_wesad_chunk, WESAD_URL, p_path, s, e, idx)
                for idx, s, e, p_path in ranges
            ]
            for f in futs:
                f.result()

        print(f"[MERGE] wesad: assembling {zip_path}", flush=True)
        with open(zip_path, "wb") as out_f:
            for idx, s, e, p_path in ranges:
                expected = e - s + 1
                with open(p_path, "rb") as pf:
                    copied = 0
                    while copied < expected:
                        chunk = pf.read(min(4 * 1024 * 1024, expected - copied))
                        if not chunk:
                            break
                        out_f.write(chunk)
                        copied += len(chunk)
                p_path.unlink(missing_ok=True)

    actual_sz = zip_path.stat().st_size
    if actual_sz != total_bytes:
        raise RuntimeError(f"WESAD.zip size mismatch: got {actual_sz}, expected {total_bytes}")

    print("[CHECK] wesad: extracting S*/S*.pkl + readme files...", flush=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"Corrupt ZIP entry in WESAD.zip: {bad}")
        members = [
            m for m in zf.namelist()
            if (m.endswith(".pkl") or m.endswith("readme.txt") or m.endswith("README.md"))
        ]
        zf.extractall(out_dir, members=members)

    # Verify all 15 subjects load cleanly via pickle
    wesad_root = out_dir / "WESAD"
    if not wesad_root.exists():
        # Check if extracted directly inside out_dir without top-level WESAD/
        if (out_dir / "S2" / "S2.pkl").exists():
            wesad_root = out_dir
    for sid in WESAD_SUBJECTS:
        pkl_p = wesad_root / sid / f"{sid}.pkl"
        if not pkl_p.exists():
            raise RuntimeError(f"Missing extracted WESAD file: {pkl_p}")
        with open(pkl_p, "rb") as pf:
            obj = pickle.load(pf, encoding="latin1")
            assert "signal" in obj and "chest" in obj["signal"] and "label" in obj

    marker.write_text("ok\n", encoding="utf-8")
    zip_path.unlink(missing_ok=True)
    print(f"[OK] wesad: verified all {len(WESAD_SUBJECTS)} subjects at {wesad_root}", flush=True)
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Download open-access benchmark datasets.")
    parser.add_argument("--only", choices=["all", "wesad"], default="all", help="Download only a specific dataset.")
    args = parser.parse_args()

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    if args.only == "wesad":
        return 0 if download_wesad() else 1

    failures: list[str] = []

    jobs = [
        (
            "smerdov",
            "https://github.com/smerdov/eSports_Sensors_Dataset/archive/refs/heads/master.zip",
            TMP_DIR / "smerdov_master.zip",
            RAW_DIR / "smerdov",
            True,
        ),
        (
            "cepav",
            "https://osf.io/download/6wxh3/",
            RAW_DIR / "cepav" / "CEPAV_data_29112024.xlsx",
            RAW_DIR / "cepav",
            False,
        ),
        (
            "smarted",
            "https://zenodo.org/api/records/6900984/files/SMARTED.zip/content",
            TMP_DIR / "SMARTED.zip",
            RAW_DIR / "smarted",
            True,
        ),
        (
            "exam_stress",
            "https://physionet.org/content/wearable-exam-stress/get-zip/1.0.0/",
            TMP_DIR / "wearable_exam_stress.zip",
            RAW_DIR / "exam_stress",
            True,
        ),
        (
            "drivedb",
            "https://physionet.org/content/drivedb/get-zip/1.0.0/",
            TMP_DIR / "drivedb.zip",
            RAW_DIR / "drivedb",
            True,
        ),
    ]

    for name, url, dl_path, out_dir, is_zip in jobs:
        try:
            download_file(url, dl_path, name)
            if is_zip:
                extract_zip(dl_path, out_dir, name)
        except Exception as exc:
            print(f"[FAIL] {name}: {exc}")
            failures.append(name)

    if not clone_ceap360vr(RAW_DIR / "ceap360vr"):
        failures.append("ceap360vr")

    try:
        if not download_wesad():
            failures.append("wesad")
    except Exception as exc:
        print(f"[FAIL] wesad: {exc}")
        failures.append("wesad")

    # Remove temporary zips after successful extraction to save disk space
    for _, _, dl_path, out_dir, is_zip in jobs:
        if is_zip and (out_dir / ".extracted_ok").exists() and dl_path.exists():
            dl_path.unlink()

    print(f"\nSUMMARY: completed with {len(failures)} failure(s): {failures}")
    return 0 if len(failures) <= 1 else 1


if __name__ == "__main__":
    sys.exit(main())
