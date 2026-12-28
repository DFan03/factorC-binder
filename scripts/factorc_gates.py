#!/usr/bin/env python3
"""Single-source-of-truth loader & evaluators for config/gates_factorc_v1_0_locked.yaml."""
from __future__ import annotations

import hashlib
import math
import statistics
import subprocess
from pathlib import Path
from typing import Any, Mapping, MutableMapping, Sequence

try:
    import yaml  # type: ignore
except ImportError:
    yaml = None

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GATES_YAML = REPO_ROOT / "config" / "gates_factorc_v1_0_locked.yaml"
_CACHE: dict[Path, tuple[dict[str, Any], str]] = {}


def _is_finite(val: Any) -> bool:
    if val is None or isinstance(val, bool):
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def _fval(val: Any) -> float | None:
    return float(val) if _is_finite(val) else None


def compute_gates_sha256(path: Path = DEFAULT_GATES_YAML) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _parse_yaml_scalar(token: str) -> Any:
    s = token.strip()
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    low = s.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "none", "~"):
        return None
    if s.startswith("{") and s.endswith("}"):
        out: dict[str, Any] = {}
        inner = s[1:-1].strip()
        if inner:
            for item in inner.split(","):
                k, v = item.split(":", 1)
                out[k.strip()] = _parse_yaml_scalar(v)
        return out
    try:
        if "." in s or "e" in low:
            return float(s)
        return int(s)
    except ValueError:
        return s


def _strip_yaml_comment(line: str) -> str:
    in_quote: str | None = None
    for i, ch in enumerate(line):
        if ch in ('"', "'"):
            if in_quote is None:
                in_quote = ch
            elif in_quote == ch:
                in_quote = None
        elif ch == "#" and in_quote is None:
            return line[:i]
    return line


def _fallback_safe_load_yaml(text: str) -> dict[str, Any]:
    """Minimal indentation-based YAML loader when PyYAML is absent."""
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]
    for raw in text.splitlines():
        cleaned = _strip_yaml_comment(raw).rstrip()
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        key, val_s = cleaned.lstrip(" ").split(":", 1)
        key = key.strip()
        val_s = val_s.strip()
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if not val_s:
            child: dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _parse_yaml_scalar(val_s)
    return root


def load_gates(path: Path = DEFAULT_GATES_YAML, *, use_cache: bool = True) -> dict[str, Any]:
    p = Path(path).resolve()
    if use_cache and p in _CACHE:
        return _CACHE[p][0]
    raw_bytes = p.read_bytes()
    text = raw_bytes.decode("utf-8")
    data = yaml.safe_load(text) if yaml is not None else _fallback_safe_load_yaml(text)
    if not isinstance(data, dict) or "gates_version" not in data:
        raise ValueError(f"Invalid gates YAML: {p}")
    sha = hashlib.sha256(raw_bytes).hexdigest()
    _CACHE[p] = (data, sha)
    return data


def get_gates_metadata(path: Path = DEFAULT_GATES_YAML) -> dict[str, str]:
    p = Path(path).resolve()
    cfg = load_gates(p)
    sha = compute_gates_sha256(p)
    return {
        "gates_version": str(cfg["gates_version"]),
        "gates_sha256": sha,
    }


def stamp_gates_metadata(
    payload: MutableMapping[str, Any],
    path: Path = DEFAULT_GATES_YAML,
) -> MutableMapping[str, Any]:
    """Stamp gates_version and gates_sha256 in-place and return payload."""
    meta = get_gates_metadata(path)
    payload["gates_version"] = meta["gates_version"]
    payload["gates_sha256"] = meta["gates_sha256"]
    return payload


def assert_gates_yaml_clean(
    *,
    allow_dirty: bool = False,
    path: Path = DEFAULT_GATES_YAML,
    repo_root: Path = REPO_ROOT,
) -> dict[str, str]:
    """Fail closed if config/gates_factorc_v1_0_locked.yaml has uncommitted git edits."""
    p = Path(path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Missing frozen gates YAML: {p}")
    meta = get_gates_metadata(p)
    if allow_dirty:
        return meta
    try:
        rel = p.relative_to(repo_root.resolve())
    except ValueError:
        rel = Path("config") / p.name
    proc = subprocess.run(
        ["git", "status", "--porcelain", "--", str(rel)],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git status check failed for {rel}: {proc.stderr.strip()}")
    if proc.stdout.strip():
        raise RuntimeError(
            f"Refusing to run with uncommitted edits to {rel}:\n{proc.stdout.strip()}"
        )
    return meta


def eval_sequence_hygiene(
    *,
    cys_count: int,
    pro_count: int,
    has_nxst_sequon: bool,
    has_pocket_weakening: bool = False,
    gates: Mapping[str, Any] | None = None,
) -> tuple[bool, list[str]]:
    cfg = (gates or load_gates())["sequence_hygiene"]
    fails: list[str] = []
    if int(cys_count) > int(cfg["forbid_cys_count_max"]):
        fails.append("HAS_CYS")
    if int(pro_count) > int(cfg["forbid_pro_count_max"]):
        fails.append("HAS_PRO")
    if bool(cfg["forbid_nxst_sequon"]) and bool(has_nxst_sequon):
        fails.append("HAS_NXST_SEQUON")
    if bool(cfg["no_intentional_pocket_weakening"]) and bool(has_pocket_weakening):
        fails.append("POCKET_WEAKENED")
    return len(fails) == 0, fails


def eval_cut_scar_and_domain_swap(
    *,
    unmitigated_cut_scars: int,
    cut_scar_delta_hyd_sasa: float | None,
    apo2x_ipsae: float | None,
    apo2x_iptm: float | None,
    rg_norm: float | None = None,
    gates: Mapping[str, Any] | None = None,
) -> tuple[bool, list[str]]:
    cfg = (gates or load_gates())["cut_scar_and_domain_swap"]
    fails: list[str] = []
    if int(unmitigated_cut_scars) > int(cfg["unmitigated_cut_scars_max"]):
        fails.append("UNMITIGATED_CUT_SCAR")
    ds = _fval(cut_scar_delta_hyd_sasa)
    if ds is None or ds > float(cfg["cut_scar_delta_hyd_sasa_max"]):
        fails.append("CUT_SCAR_HYD_SASA")
    ipsae = _fval(apo2x_ipsae)
    if ipsae is None or ipsae >= float(cfg["apo2x_homodimer_ipsae_max"]):
        fails.append("APO2X_IPSAE")
    iptm = _fval(apo2x_iptm)
    if iptm is None or iptm >= float(cfg["apo2x_homodimer_iptm_max"]):
        fails.append("APO2X_IPTM")
    if rg_norm is not None:
        rgn = _fval(rg_norm)
        if rgn is None or rgn > float(cfg["rod_collapse_rg_norm_max"]):
            fails.append("ROD_COLLAPSE_RG_NORM")
    return len(fails) == 0, fails


def eval_natural_lectin_parity(
    *,
    ch_pi_trp_tyr_count: int,
    ch_pi_min_dist_A: float | None,
    gal_o4_hbonds: int,
    gal_o4_max_dist_A: float | None,
    buried_oh_count: int,
    core_fuc_contacts: int,
    broken_glycan_bonds: int = 0,
    gates: Mapping[str, Any] | None = None,
) -> tuple[bool, list[str]]:
    cfg = (gates or load_gates())["natural_lectin_parity"]
    fails: list[str] = []
    cp_d = _fval(ch_pi_min_dist_A)
    if int(ch_pi_trp_tyr_count) < int(cfg["min_ch_pi_trp_tyr_count"]) or cp_d is None or cp_d > float(cfg["ch_pi_max_dist_A"]):
        fails.append("CH_PI_PARITY")
    hb_d = _fval(gal_o4_max_dist_A)
    if int(gal_o4_hbonds) < int(cfg["min_gal_o4_hbonds"]) or hb_d is None or hb_d > float(cfg["gal_o4_hbond_max_dist_A"]):
        fails.append("GAL_O4_HBONDS")
    if int(buried_oh_count) > int(cfg["max_buried_oh"]):
        fails.append("BURIED_SUGAR_OH")
    if int(core_fuc_contacts) > int(cfg["max_core_fuc_contacts"]):
        fails.append("CORE_FUC_STEM")
    if int(broken_glycan_bonds) > int(cfg["max_broken_glycan_bonds"]):
        fails.append("BROKEN_GLYCAN_BOND")
    return len(fails) == 0, fails


def eval_md_replicate_margin(
    *,
    on_target_reps: Sequence[float],
    off_target_reps: Sequence[float],
    equilibrated_window: bool,
    gates: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate statistical multi-replicate MD margin & equilibrated-window rule."""
    cfg = (gates or load_gates())["md_stats"]
    fails: list[str] = []
    min_reps = int(cfg["min_replicates"])
    if bool(cfg["equilibrated_window_required"]) and not bool(equilibrated_window):
        fails.append("NOT_EQUILIBRATED_WINDOW")
    on_vals = [float(x) for x in on_target_reps if _is_finite(x)]
    off_vals = [float(x) for x in off_target_reps if _is_finite(x)]
    if len(on_vals) < min_reps or len(off_vals) < min_reps:
        fails.append("INSUFFICIENT_REPLICATES")
        return {"pass": False, "fails": fails, "margin_sigma": None}
    mean_on = statistics.fmean(on_vals)
    mean_off = statistics.fmean(off_vals)
    sd_on = statistics.stdev(on_vals)
    sd_off = statistics.stdev(off_vals)
    pooled_se = math.sqrt((sd_on ** 2) / len(on_vals) + (sd_off ** 2) / len(off_vals))
    if pooled_se == 0.0:
        margin_sigma = math.inf if mean_on > mean_off else -math.inf
    else:
        margin_sigma = (mean_on - mean_off) / pooled_se
    if margin_sigma < float(cfg["min_margin_sigma"]):
        fails.append("INSUFFICIENT_MARGIN_SIGMA")
    if mean_on < float(cfg["control_min_f_3gal"]):
        fails.append("ON_TARGET_LOW")
    if mean_off > float(cfg["offtarget_max_f_3gal"]):
        fails.append("OFF_TARGET_HIGH")
    return {
        "pass": len(fails) == 0,
        "fails": fails,
        "mean_on": mean_on,
        "mean_off": mean_off,
        "margin_sigma": margin_sigma,
    }


def eval_process_compliance(
    *,
    used_rfd3: bool = False,
    used_prefilter_fastrelax: bool = True,
    intact_full_length_validated: bool = True,
    aa_only_order: bool = True,
    seqs_per_parent_backbone: int = 1,
    gates: Mapping[str, Any] | None = None,
) -> tuple[bool, list[str]]:
    all_cfg = gates or load_gates()
    cfg = all_cfg["process_and_tooling"]
    hyg = all_cfg["sequence_hygiene"]
    fails: list[str] = []
    if bool(cfg["forbid_rfd3"]) and bool(used_rfd3):
        fails.append("RFD3_BANNED")
    if bool(cfg["mandatory_prefilter_fastrelax"]) and not bool(used_prefilter_fastrelax):
        fails.append("MISSING_PREFILTER_FASTRELAX")
    if bool(cfg["intact_full_length_validation_required"]) and not bool(intact_full_length_validated):
        fails.append("MISSING_INTACT_VALIDATION")
    if bool(hyg["aa_only_orders"]) and not bool(aa_only_order):
        fails.append("NON_AA_ORDER")
    if int(seqs_per_parent_backbone) > int(cfg["max_seqs_per_parent_backbone"]):
        fails.append("EXCEEDS_SEQS_PER_PARENT_BACKBONE")
    return len(fails) == 0, fails
