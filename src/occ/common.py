"""Shared helpers: configuration, paths, HTTP with retries, provenance records."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

# Spark workers must run the same Python as the driver (the project venv).
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

# PySpark 3.5 imports distutils, which Python 3.12 removed; use the copy bundled with setuptools.
try:
    import distutils.version  # noqa: F401
except ImportError:
    import setuptools._distutils as _du
    import setuptools._distutils.version  # noqa: F401
    sys.modules["distutils"] = _du
    sys.modules["distutils.version"] = _du.version

import requests
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | os.PathLike | None = None) -> dict:
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["_path"] = str(path)
    cfg["_hash"] = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    return cfg


def snapshot_dir(cfg: dict) -> Path:
    d = ROOT / "data" / f"snapshot={cfg['snapshot']}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def results_dir() -> Path:
    d = ROOT / "results"
    (d / "figures").mkdir(parents=True, exist_ok=True)
    return d


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "src", "config.yaml"],
                               cwd=ROOT, capture_output=True, text=True).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "") if out.returncode == 0 else "unknown"
    except FileNotFoundError:
        return "unknown"


@contextmanager
def provenance(cfg: dict, stage: str, **extra):
    """Times a stage and writes a provenance record next to its outputs.

    The record holds the snapshot id, git commit, config hash, Python version,
    start/end time and runtime, plus anything the stage adds to the yielded dict.
    """
    rec = {
        "stage": stage,
        "snapshot": cfg["snapshot"],
        "git_commit": git_commit(),
        "config_hash": cfg["_hash"],
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **extra,
    }
    t0 = time.time()
    yield rec
    rec["runtime_s"] = round(time.time() - t0, 2)
    rec["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    out = snapshot_dir(cfg) / "provenance"
    out.mkdir(exist_ok=True)
    (out / f"{stage}.json").write_text(json.dumps(rec, indent=2, default=str))
    # Small copy that is committed with the results.
    rd = results_dir() / "provenance"
    rd.mkdir(exist_ok=True)
    (rd / f"{stage}.json").write_text(json.dumps(rec, indent=2, default=str))
    print(f"[{stage}] done in {rec['runtime_s']}s")


class Http:
    """requests.Session with an optional Socrata app token and exponential backoff."""

    def __init__(self, cfg: dict):
        h = cfg["http"]
        self.timeout = h["timeout_s"]
        self.retries = h["max_retries"]
        self.s = requests.Session()
        self.s.headers["User-Agent"] = "open-city-census/1.0 (research crawler)"
        token = os.environ.get(h["app_token_env"])
        if token:
            self.s.headers["X-App-Token"] = token

    def get(self, url: str, params: dict | None = None, allow_redirects: bool = True) -> requests.Response:
        last = None
        for attempt in range(self.retries):
            try:
                r = self.s.get(url, params=params, timeout=self.timeout, allow_redirects=allow_redirects)
                if r.status_code in (428, 429, 500, 502, 503, 504):
                    raise requests.HTTPError(f"{r.status_code}", response=r)
                return r
            except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as e:
                last = e
                time.sleep(min(60, 2 ** attempt))
        raise RuntimeError(f"GET failed after {self.retries} tries: {url} ({last})")

    def json(self, url: str, params: dict | None = None):
        r = self.get(url, params)
        r.raise_for_status()
        return r.json()
