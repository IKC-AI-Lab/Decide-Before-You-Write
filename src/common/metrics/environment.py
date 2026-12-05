"""Offline, pinned scoring environment for the HuggingFace `evaluate` metrics (BLEU, METEOR, ROUGE).

`fetch` (called by scripts/00_fetch_resources.sh) downloads the three metric scripts and the nltk data
into RESOURCES and checks the scripts against EVALUATE_MODULE_SHA256: the numbers depend on the exact
metric code, so a changed upstream script is an error, not a silent drift.
`pin_environment` gives one scoring worker private copies of those caches and switches every library
offline, so parallel workers cannot race on cache locks and nothing is fetched mid-run.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from src.common import paths

HF_MODULES = paths.RESOURCES / "hf_modules"       # copy of <HF_HOME>/modules holding evaluate_modules/
NLTK_DATA = paths.RESOURCES / "nltk_data"
NLTK_PACKAGES = ("wordnet", "omw-1.4", "punkt", "punkt_tab")

# Directory name under evaluate_modules/metrics/evaluate-metric--<name>/ is a content hash of the script.
EVALUATE_MODULE_SHA256 = {
    "bleu": "9e0985c1200e367cce45605ce0ecb5ede079894e0f24f54613fca08eeb8aff76",
    "meteor": "e7ed321a1b44c34fa4679192809db2cee7e3bd4bba0fe8b76061d807706c2374",
    "rouge": "6e5315f72865c2eaa764c8361360bb938740b9c120a2cf3a7ad218aa0ce452ed",
}


def verify_modules(modules_dir: Path = HF_MODULES) -> None:
    for name, expected in EVALUATE_MODULE_SHA256.items():
        found = sorted(p.name for p in (modules_dir / "evaluate_modules" / "metrics" / f"evaluate-metric--{name}").glob("*")
                       if p.is_dir() and p.name != "__pycache__")
        if found != [expected]:
            raise RuntimeError(f"evaluate metric '{name}' in {modules_dir}: found {found}, pinned {expected}; "
                               "run scripts/00_fetch_resources.sh")


def environment_sources() -> tuple[Path, Path]:
    for source in (HF_MODULES, NLTK_DATA):
        if not source.is_dir():
            raise RuntimeError(f"offline scoring needs {source}; run scripts/00_fetch_resources.sh")
    return HF_MODULES, NLTK_DATA


def pin_environment(cache_run_dir: Path, worker_id: str) -> Path:
    """Private HF and nltk caches for this worker, every library offline, single-threaded BLAS."""
    modules_src, nltk_src = environment_sources()
    verify_modules(modules_src)
    hf_home = Path(cache_run_dir) / "hf_home" / worker_id
    shutil.copytree(modules_src, hf_home / "modules",
                    ignore=shutil.ignore_patterns("__pycache__", "*.lock", "transformers_modules"))
    shutil.copytree(nltk_src, hf_home / "nltk_data")
    os.environ.update({
        "HF_HOME": str(hf_home),
        "HF_HUB_OFFLINE": "1", "HF_EVALUATE_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "NLTK_DATA": str(hf_home / "nltk_data"),
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "TOKENIZERS_PARALLELISM": "false",
    })
    return hf_home


def fetch() -> None:
    """Download nltk data and the evaluate metric scripts into RESOURCES, then verify the pinned hashes."""
    import nltk
    paths.RESOURCES.mkdir(parents=True, exist_ok=True)
    NLTK_DATA.mkdir(parents=True, exist_ok=True)
    for package in NLTK_PACKAGES:
        if not nltk.download(package, download_dir=str(NLTK_DATA), quiet=True):
            raise RuntimeError(f"nltk download of '{package}' failed")
    if HF_MODULES.is_dir():
        try:
            verify_modules()
            print(f"skip evaluate metrics: {HF_MODULES} verified")
            return
        except RuntimeError:
            shutil.rmtree(HF_MODULES)
    warm = Path(tempfile.mkdtemp(prefix="evaluate_warmup_", dir=paths.RESOURCES))
    try:
        # A fresh process with its own HF_HOME: evaluate reads the cache location at import time.
        env = {**os.environ, "HF_HOME": str(warm), "NLTK_DATA": str(NLTK_DATA)}
        for key in ("HF_HUB_OFFLINE", "HF_EVALUATE_OFFLINE", "HF_MODULES_CACHE", "HF_EVALUATE_CACHE"):
            env.pop(key, None)
        code = ("import evaluate\n"
                "for n in ('bleu', 'meteor', 'rouge'):\n"
                "    m = evaluate.load(n)\n"
                "print(evaluate.load('meteor').compute(predictions=['a b'], references=[['a b']])['meteor'])\n")
        subprocess.run([sys.executable, "-c", code], check=True, env=env)
        shutil.copytree(warm / "modules", HF_MODULES,
                        ignore=shutil.ignore_patterns("__pycache__", "*.lock", "transformers_modules"))
        verify_modules()
        print(f"evaluate metrics cached and verified in {HF_MODULES}")
    except BaseException:
        shutil.rmtree(HF_MODULES, ignore_errors=True)
        raise
    finally:
        shutil.rmtree(warm, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["fetch", "verify"])
    args = parser.parse_args()
    fetch() if args.command == "fetch" else verify_modules()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
