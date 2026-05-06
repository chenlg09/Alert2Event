from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict


def _jsonable(obj: Any) -> Any:
    """Convert object to JSON-serializable structure if possible."""
    if is_dataclass(obj):
        return asdict(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (set, tuple)):
        return list(obj)
    return obj


def make_run_dir(
    *,
    project_root: Path,
    input_path: Path,
    embed_mode: str,
    cluster_algo: str,
    run_cfg: Dict[str, Any],
    runs_root: str = "outputs/runs",
) -> Path:
    """Create independent output directory for each run and write run_config.json.

    Directory naming:
      <input_stem>__<embed_mode>__<cluster_algo>__<hash8>__<YYYYmmdd_HHMMSS>

    hash8 is the first 8 chars of md5(hash of parameter JSON with sorted keys).
    Avoids overly long directory names.
    """
    input_stem = input_path.stem
    payload = json.dumps(run_cfg, ensure_ascii=False, sort_keys=True, default=_jsonable).encode("utf-8")
    h = hashlib.md5(payload).hexdigest()[:8]
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    name = f"{input_stem}__{embed_mode}__{cluster_algo}__{h}__{ts}"
    run_dir = (project_root / runs_root / name).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    cfg_path = run_dir / "run_config.json"
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(run_cfg, f, ensure_ascii=False, indent=2, default=_jsonable)

    return run_dir
