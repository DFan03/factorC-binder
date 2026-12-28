"""Shared batch helpers for the handover scripts: read batch id/date from configs/handover_sets.yaml."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "handover_sets.yaml"


def load_config(path=DEFAULT_CONFIG) -> dict:
    """Return the config with {batch_id} expanded in the string values; validates batch_date."""
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    bid = cfg["batch_id"]
    if bid.split("_", 1)[1] != str(cfg["batch_date"]):
        raise ValueError(f"batch_date {cfg['batch_date']} != date in batch_id {bid}")
    return {k: v.format(batch_id=bid) if isinstance(v, str) else v for k, v in cfg.items()}


def batch_line(cfg: dict, lang: str) -> str:
    """'Batch N624-B01 · 2026-11-23' (ZH: '批次 ...')."""
    return f"{'批次' if lang == 'zh' else 'Batch'} {cfg['batch_id'].split('_')[0]} · {cfg['batch_date']}"
