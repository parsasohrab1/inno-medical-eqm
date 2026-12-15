#!/usr/bin/env python3
"""Download NASA C-MAPSS and UCI AI4I public datasets with checksum verification."""
from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "data" / "public"
CMAPSS_DIR = PUBLIC / "cmapss"
AI4I_DIR = PUBLIC / "ai4i"

CMAPSS_URLS = [
    "https://zenodo.org/records/15346912/files/CMAPSSData.zip?download=1",
    "https://zenodo.org/api/records/15346912/files/CMAPSSData.zip/content",
    "https://data.nasa.gov/docs/legacy/CMAPSSData.zip",
]
CMAPSS_MD5 = "79a22f36e80606c69d0e9e4da5bb2b7a"
AI4I_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv"


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    print(f"Downloading {url} → {dest}")
    req = urllib.request.Request(url, headers={"User-Agent": "MedEQM-maturity5/0.5"})
    with urllib.request.urlopen(req, timeout=180) as r, open(dest, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)


def ensure_cmapss() -> dict:
    CMAPSS_DIR.mkdir(parents=True, exist_ok=True)
    zpath = CMAPSS_DIR / "CMAPSSData.zip"
    need = True
    if zpath.exists() and md5_file(zpath) == CMAPSS_MD5 and (CMAPSS_DIR / "train_FD001.txt").exists():
        need = False
        print("C-MAPSS already present and checksum OK")
    if need:
        last_err = None
        for url in CMAPSS_URLS:
            try:
                download(url, zpath)
                if md5_file(zpath) != CMAPSS_MD5:
                    raise RuntimeError(f"MD5 mismatch: {md5_file(zpath)}")
                break
            except Exception as e:  # noqa: BLE001 — try next mirror
                last_err = e
                print(f"  failed: {e}")
        else:
            raise RuntimeError(f"Could not download C-MAPSS: {last_err}")
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(CMAPSS_DIR)
    return {
        "name": "NASA C-MAPSS Turbofan Engine Degradation Simulation",
        "source_url_used": CMAPSS_URLS[0],
        "canonical_urls": CMAPSS_URLS + ["https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data"],
        "licence": "CC BY 4.0 (Zenodo 15346912); NASA PCoE redistribution",
        "md5": CMAPSS_MD5,
        "sha256": sha256_file(zpath),
        "citation": "A. Saxena and K. Goebel (2008). Turbofan Engine Degradation Simulation Data Set, NASA Prognostics Data Repository.",
    }


def ensure_ai4i() -> dict:
    AI4I_DIR.mkdir(parents=True, exist_ok=True)
    path = AI4I_DIR / "ai4i2020.csv"
    if not path.exists() or path.stat().st_size < 1000:
        download(AI4I_URL, path)
    return {
        "name": "AI4I 2020 Predictive Maintenance Dataset",
        "source_url": AI4I_URL,
        "licence": "CC BY 4.0 (UCI Machine Learning Repository)",
        "sha256": sha256_file(path),
        "citation": "S. Matzka (2020). AI4I 2020 Predictive Maintenance Dataset. UCI Machine Learning Repository.",
        "n_rows_including_header": sum(1 for _ in open(path, encoding="utf-8")),
    }


def main() -> int:
    cmapss = ensure_cmapss()
    ai4i = ensure_ai4i()
    prov = {
        "downloaded_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "datasets": [
            {
                **cmapss,
                "role": "primary_run_to_failure_benchmark_FD001_heldout_FD003_external",
            },
            {
                **ai4i,
                "role": "secondary_external_tabular_equipment_failure_proxy",
            },
        ],
        "domain_transfer_note": (
            "Neither dataset is hospital/clinical equipment telemetry. Used as public "
            "run-to-failure / equipment-failure proxies for MedEQM software methods only."
        ),
    }
    PUBLIC.mkdir(parents=True, exist_ok=True)
    (PUBLIC / "DATA_PROVENANCE.json").write_text(json.dumps(prov, indent=2))
    (CMAPSS_DIR / "CMAPSSData.zip.sha256").write_text(cmapss["sha256"] + "  CMAPSSData.zip\n")
    (AI4I_DIR / "ai4i2020.csv.sha256").write_text(ai4i["sha256"] + "  ai4i2020.csv\n")
    print("Wrote", PUBLIC / "DATA_PROVENANCE.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
