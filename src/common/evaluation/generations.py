"""Reading decoder output: WRITER/decodes/<name>/generations.json."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List


def load_generations(path, volumes: List[str]) -> List[str]:
    """Generated texts for `volumes` (ids without .nii.gz), text used exactly as stored."""
    rows = json.loads(Path(path).read_text())["generations"]
    by_volume: Dict[str, str] = {r["volume"].removesuffix(".nii.gz"): r["generated"] for r in rows}
    missing = [v for v in volumes if v not in by_volume]
    if missing:
        raise SystemExit(f"{path}: {len(missing)} volumes missing, e.g. {missing[:3]}")
    return [by_volume[v] for v in volumes]
