"""Selective idempotent downloader for CASE, EmoWear, and SWELL-KW into data/raw/.

Does NOT modify any existing folders under data/raw/{smerdov,cepav,ceap360vr,smarted,exam_stress,drivedb,wesad}.
Uses HTTP Range (206) ZIP Central Directory parsing so only needed files are downloaded
instead of wasting bandwidth/disk on redundant raw archives or heavy IMU streams.
"""

from __future__ import annotations

import struct
import time
import zlib
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"

CASE_URL = "https://ndownloader.figshare.com/files/16260497"
EMOWEAR_RECORD_API = "https://zenodo.org/api/records/10407278"
EMOWEAR_CSV_URL = "https://zenodo.org/api/records/10407279/files/csv.zip/content"

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) IEEE-TAFFC-Research/1.0"}


def _get_range(
    client: httpx.Client,
    url_ref: list[str],
    start: int,
    end: int,
    base_url: str | None = None,
    retries: int = 6,
) -> bytes:
    for attempt in range(retries):
        target = url_ref[0]
        try:
            resp = client.get(
                target,
                headers={**HEADERS, "Range": f"bytes={start}-{end}"},
                timeout=120.0,
                follow_redirects=True,
            )
            if resp.status_code in (200, 206):
                if resp.url and str(resp.url) != target:
                    url_ref[0] = str(resp.url)
                return resp.content
            if resp.status_code in (401, 403) and base_url:
                # Re-resolve pre-signed S3 redirect URL on expiry (e.g., Figshare 10s TTL)
                url_ref[0] = base_url
        except Exception:
            if base_url and attempt >= 1:
                url_ref[0] = base_url
            if attempt == retries - 1:
                raise
        time.sleep(min(2.0, 0.5 * (attempt + 1)))
    raise RuntimeError(f"Failed range {start}-{end} from {url_ref[0]}")


def _parse_remote_zip_entries(client: httpx.Client, url: str) -> tuple[list[str], list[dict]]:
    resp0 = client.get(url, headers={**HEADERS, "Range": "bytes=0-0"}, timeout=60.0, follow_redirects=True)
    if resp0.status_code not in (200, 206):
        raise RuntimeError(f"Probe failed ({resp0.status_code}) for {url}")
    url_ref = [str(resp0.url)]
    cr = resp0.headers.get("content-range", "")
    if "/" not in cr:
        raise RuntimeError(f"Server did not return Content-Range for {url}: {resp0.headers}")
    total_size = int(cr.split("/")[-1])

    tail_len = min(total_size, 65557)
    tail = _get_range(client, url_ref, total_size - tail_len, total_size - 1, base_url=url)
    eocd = tail.rfind(b"PK\x05\x06")
    if eocd < 0:
        raise RuntimeError(f"EOCD not found in {url}")
    cd_size, cd_offset = struct.unpack_from("<II", tail, eocd + 12)
    if cd_offset == 0xFFFFFFFF or cd_size == 0xFFFFFFFF:
        loc = tail.rfind(b"PK\x06\x07")
        e64_off = struct.unpack_from("<Q", tail, loc + 8)[0]
        e64 = _get_range(client, url_ref, e64_off, e64_off + 55, base_url=url)
        cd_size, cd_offset = struct.unpack_from("<QQ", e64, 40)

    cd = _get_range(client, url_ref, cd_offset, cd_offset + cd_size - 1, base_url=url)
    entries = []
    pos = 0
    while pos < len(cd) and cd[pos : pos + 4] == b"PK\x01\x02":
        (
            _ver_made, _ver_need, _flags, method, _mtime, _mdate,
            _crc, csize, usize, nlen, elen, clen, _disk, _iattr, _eattr, lfh_off
        ) = struct.unpack_from("<HHHHHHIIIHHHHHII", cd, pos + 4)
        name = cd[pos + 46 : pos + 46 + nlen].decode("utf-8", errors="replace")
        extra = cd[pos + 46 + nlen : pos + 46 + nlen + elen]

        epos = 0
        while epos + 4 <= len(extra):
            tag, dsz = struct.unpack_from("<HH", extra, epos)
            epos += 4
            if tag == 0x0001:
                zdata = extra[epos : epos + dsz]
                zpos = 0
                if usize == 0xFFFFFFFF and zpos + 8 <= len(zdata):
                    usize = struct.unpack_from("<Q", zdata, zpos)[0]
                    zpos += 8
                if csize == 0xFFFFFFFF and zpos + 8 <= len(zdata):
                    csize = struct.unpack_from("<Q", zdata, zpos)[0]
                    zpos += 8
                if lfh_off == 0xFFFFFFFF and zpos + 8 <= len(zdata):
                    lfh_off = struct.unpack_from("<Q", zdata, zpos)[0]
                    zpos += 8
                break
            epos += dsz

        entries.append({
            "name": name,
            "method": method,
            "csize": csize,
            "usize": usize,
            "lfh_off": lfh_off,
        })
        pos += 46 + nlen + elen + clen

    return url_ref, entries


def _download_zip_entry(client: httpx.Client, url_ref: list[str], base_url: str, entry: dict, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size == entry["usize"] and entry["usize"] > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    off = entry["lfh_off"]
    csize = entry["csize"]
    chunk = _get_range(client, url_ref, off, off + 30 + len(entry["name"]) + 512 + csize, base_url=base_url)
    if chunk[:4] != b"PK\x03\x04":
        raise RuntimeError(f"Bad local header for {entry['name']}")
    lfh_nlen, lfh_elen = struct.unpack_from("<HH", chunk, 26)
    data_start = 30 + lfh_nlen + lfh_elen
    need_end = data_start + csize
    if len(chunk) < need_end:
        extra_tail = _get_range(client, url_ref, off + len(chunk), off + need_end - 1, base_url=base_url)
        chunk = chunk + extra_tail
    payload = chunk[data_start:need_end]

    if entry["method"] == 0:
        raw = payload
    elif entry["method"] == 8:
        raw = zlib.decompress(payload, -zlib.MAX_WBITS)
    else:
        raise RuntimeError(f"Unsupported compression method {entry['method']} for {entry['name']}")

    if len(raw) != entry["usize"]:
        raise RuntimeError(f"Size mismatch for {entry['name']}: got {len(raw)}, expected {entry['usize']}")
    dest.write_bytes(raw)


def download_case(client: httpx.Client) -> None:
    out_dir = RAW_DIR / "case"
    marker = out_dir / ".extracted_ok"
    if marker.exists():
        print(f"[SKIP] case already downloaded at {out_dir}")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    print("[CASE] Reading remote ZIP directory from Figshare (CC0)...", flush=True)
    url_ref, entries = _parse_remote_zip_entries(client, CASE_URL)
    wanted = [
        e for e in entries
        if (e["name"].startswith("CASE_full/data/interpolated/") or e["name"].startswith("CASE_full/metadata/") or e["name"].endswith("README_scripts.txt"))
        and not e["name"].endswith("/")
    ]
    tot_comp = sum(e["csize"] for e in wanted)
    print(f"[CASE] Selective download: {len(wanted)}/{len(entries)} entries ({tot_comp/1e6:.1f} MB compressed)...", flush=True)
    for idx, e in enumerate(wanted, 1):
        rel = e["name"].removeprefix("CASE_full/")
        dest = out_dir / rel
        _download_zip_entry(client, url_ref, CASE_URL, e, dest)
        if idx % 15 == 0 or idx == len(wanted):
            print(f"  [CASE] {idx}/{len(wanted)} files saved (last: {rel})", flush=True)
    marker.write_text("ok\n", encoding="utf-8")
    print("[OK] CASE ready.", flush=True)


def download_emowear(client: httpx.Client) -> None:
    out_dir = RAW_DIR / "emowear"
    marker = out_dir / ".extracted_ok"
    if marker.exists():
        print(f"[SKIP] emowear already downloaded at {out_dir}")
        return
    out_dir.mkdir(parents=True, exist_ok=True)

    rec = client.get(EMOWEAR_RECORD_API, headers=HEADERS, timeout=30.0, follow_redirects=True).json()
    for fobj in rec["files"]:
        if fobj["key"] in ("meta.csv", "questionnaire.csv"):
            dest = out_dir / fobj["key"]
            if not dest.exists():
                r = client.get(fobj["links"]["self"], headers=HEADERS, timeout=60.0, follow_redirects=True)
                r.raise_for_status()
                dest.write_bytes(r.content)

    print("[EMOWEAR] Reading remote csv.zip directory from Zenodo (CC-BY-4.0)...", flush=True)
    url_ref, entries = _parse_remote_zip_entries(client, EMOWEAR_CSV_URL)
    keep_prefixes = (
        "markers-",
        "surveys.csv",
        "params.csv",
        "signals-e4-eda.csv",
        "signals-e4-hr.csv",
        "signals-e4-ibi.csv",
        "signals-bh3-bb.csv",
        "signals-bh3-rr.csv",
        "signals-bh3-hr.csv",
        "signals-bh3-hr_confidence.csv",
        "signals-bh3-ecg.csv",
    )
    wanted = [
        e for e in entries
        if not e["name"].endswith("/") and e["name"].split("/")[-1].lower().startswith(keep_prefixes)
    ]
    tot_comp = sum(e["csize"] for e in wanted)
    print(f"[EMOWEAR] Selective download: {len(wanted)}/{len(entries)} entries ({tot_comp/1e6:.1f} MB compressed)...", flush=True)
    for idx, e in enumerate(wanted, 1):
        dest = out_dir / e["name"]
        _download_zip_entry(client, url_ref, EMOWEAR_CSV_URL, e, dest)
        if idx % 50 == 0 or idx == len(wanted):
            print(f"  [EMOWEAR] {idx}/{len(wanted)} files saved (last: {e['name']})", flush=True)
    marker.write_text("ok\n", encoding="utf-8")
    print("[OK] EmoWear ready.", flush=True)


def download_swell(client: httpx.Client) -> None:
    import subprocess

    out_dir = RAW_DIR / "swell"
    marker = out_dir / ".extracted_ok"
    if marker.exists():
        print(f"[SKIP] swell already downloaded at {out_dir}")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = {
        189473: "D_Physiology_HR_HRV_SCL_final.csv",
        171827: "D_Physiology_SCL_per_minute.txt",
        171299: "Behavioral_features_per_minute.tab",
    }
    for fid, fname in targets.items():
        dest = out_dir / fname
        if not dest.exists() or dest.stat().st_size < 100:
            url = f"https://ssh.datastations.nl/api/access/datafile/{fid}"
            res = subprocess.run(
                ["curl.exe", "-fsSL", "-o", str(dest), url],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if res.returncode != 0:
                raise RuntimeError(f"curl failed for SWELL fid={fid}: {res.stderr}")
        print(f"  [SWELL] {fname}: {dest.stat().st_size/1024:.1f} KB", flush=True)
    marker.write_text("ok\n", encoding="utf-8")
    print("[OK] SWELL-KW ready.", flush=True)


def main():
    with httpx.Client(http2=False, timeout=120.0) as client:
        download_case(client)
        download_emowear(client)
        try:
            download_swell(client)
        except Exception as exc:
            print(f"[WARN] SWELL DANS download skipped due to server error: {exc}", flush=True)
    print("[ALL DONE] Selective download pass complete into data/raw/.", flush=True)


if __name__ == "__main__":
    main()
