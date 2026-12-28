"""Sequence-level helpers: forbidden residues (hard rule: no Cys, no Pro, optional 0 N-X-S/T sequons),
mutation sampling, annealing schedules, diffusion timestep schedules, and Metropolis rule."""
import math
import re

import numpy as np

FORBIDDEN = frozenset("CP")
AA_ALLOWED = "ADEFGHIKLMNQRSTVWY"  # 18 amino acids, no C, no P
SEQUON_LOOKAHEAD_RE = re.compile(r"(?=N[^P][ST])")
# approximate natural abundance (UniProt-like), renormalised over the 18 allowed residues (AFhall "frequency_adjusted" analogue)
_BG = dict(A=8.25, D=5.45, E=6.75, F=3.86, G=7.07, H=2.27, I=5.96, K=5.84, L=9.66, M=2.42, N=4.06, Q=3.93, R=5.53, S=6.56, T=5.34,
           V=6.87, W=1.08, Y=2.92)
AA_FREQ = np.array([_BG[a] for a in AA_ALLOWED]) / sum(_BG.values())


class ForbiddenResidueError(AssertionError):
    """Raised when a sequence contains Cys, Pro, or non-allowed residues."""


class ForbiddenSequonError(ForbiddenResidueError):
    """Raised when a sequence contains an N-X-S/T glycosylation sequon."""


def cp_count(seq):
    return sum(seq.count(a) for a in FORBIDDEN)


def sequon_count(seq):
    """Count overlapping N-X-S/T (X != P) sequon motifs in `seq`."""
    return len(SEQUON_LOOKAHEAD_RE.findall(seq.strip().upper()))


def assert_no_cp(seq, what="sequence"):
    """Hard check used before every prediction and on every accepted sequence."""
    n = cp_count(seq)
    if n:
        raise ForbiddenResidueError(f"{what} contains {n} Cys/Pro: {seq}")
    bad = set(seq) - set(AA_ALLOWED)
    if bad:
        raise ForbiddenResidueError(f"{what} contains non-standard residues {sorted(bad)}")


def assert_hygiene(seq, what="sequence", forbid_cp=True, forbid_sequon=True):
    """Hard sequence hygiene check: canonical AAs, 0 Cys, 0 Pro, and optional 0 N-X-S/T sequons."""
    s = seq.strip().upper()
    if forbid_cp:
        assert_no_cp(s, what)
    else:
        bad = set(s) - set("ACDEFGHIKLMNPQRSTVWY")
        if bad:
            raise ForbiddenResidueError(f"{what} contains non-standard residues {sorted(bad)}")
    if forbid_sequon:
        n_seq = sequon_count(s)
        if n_seq:
            raise ForbiddenSequonError(f"{what} contains {n_seq} N-X-S/T sequon(s): {s}")


def would_create_sequon(seq, pos, aa):
    """Return True if placing `aa` at 0-based `pos` creates an N-X-S/T motif overlapping `pos`."""
    s = list(seq)
    s[pos] = aa
    lo = max(0, pos - 2)
    hi = min(len(s), pos + 3)
    return bool(SEQUON_LOOKAHEAD_RE.search("".join(s[lo:hi])))


def random_sequence(length, rng, forbid_sequon=False):
    if not forbid_sequon:
        return "".join(rng.choice(list(AA_ALLOWED), size=length, p=AA_FREQ))
    out = []
    for i in range(length):
        if i >= 2 and out[i - 2] == "N" and out[i - 1] != "P":
            choices = [a for a in AA_ALLOWED if a not in ("S", "T")]
            p = np.array([_BG[a] for a in choices], dtype=float)
            out.append(str(rng.choice(choices, p=p / p.sum())))
        else:
            out.append(str(rng.choice(list(AA_ALLOWED), p=AA_FREQ)))
    return "".join(out)


def mutation_count(step, total_steps, rate="3-1"):
    """AFhall 'stepped linear decay' of the number of mutations per proposal: '3-1' goes 3 -> 1 over the run."""
    hi, lo = (int(x) for x in str(rate).split("-"))
    if total_steps <= 1:
        return hi
    return max(1, round(hi + (lo - hi) * step / (total_steps - 1)))


def temperature(step, t_init=0.01, half_life=1000.0, schedule="exp", total_steps=None, t_final=None):
    """Annealing schedule. exp: AFhall (halves every half_life steps); linear: t_init -> t_final over total_steps; const."""
    if schedule == "exp":
        return t_init * 0.5 ** (step / half_life)
    if schedule == "linear":
        assert total_steps and t_final is not None
        return t_init + (t_final - t_init) * min(step, total_steps) / total_steps
    if schedule == "const":
        return t_init
    raise ValueError(f"unknown temperature schedule {schedule}")


def diffusion_timesteps_for_step(step, total_steps, schedule=None, default=200):
    """Resolve Chai-1 num_diffn_timesteps for `step` from a schedule (e.g., '50->200' or {'early': 50, 'late': 200})."""
    if schedule is None or schedule == "":
        return int(default)
    if isinstance(schedule, (int, float)):
        return int(schedule)
    frac = float(step) / max(1, total_steps - 1) if total_steps > 1 else 1.0
    if isinstance(schedule, dict):
        if "stages" in schedule:
            stages = sorted((float(f), int(v)) for f, v in schedule["stages"])
            val = stages[0][1]
            for f, v in stages:
                if frac >= f:
                    val = v
            return val
        early = int(schedule.get("early", default))
        late = int(schedule.get("late", default))
        sw = float(schedule.get("switch_frac", 0.5))
        return early if frac < sw else late
    if isinstance(schedule, str):
        s = schedule.strip()
        if "->" in s:
            parts = [int(x.strip()) for x in s.split("->") if x.strip()]
            idx = min(len(parts) - 1, int(frac * len(parts)))
            return parts[idx]
        if "-" in s:
            parts = [int(x.strip()) for x in s.split("-") if x.strip()]
            if len(parts) == 2:
                return parts[0] if frac < 0.5 else parts[1]
        return int(s)
    raise ValueError(f"Unsupported diffn_timesteps schedule: {schedule!r}")


def metropolis_accept(delta, temp, margin, rng):
    """Metropolis rule with a noise margin. delta = loss_new - loss_old (lower loss is better).
    The margin is a hurdle: effective delta = delta + margin, so a proposal must beat the current state by more than the
    margin to be accepted outright; anything else is accepted with probability exp(-(delta+margin)/T).
    Returns (accepted, reason, p_accept, u)."""
    d = delta + margin
    if d < 0:
        return True, "improved", 1.0, float("nan")
    p = math.exp(-d / temp) if temp > 0 else 0.0
    u = float(rng.random())
    return (u < p), ("metropolis" if u < p else "worse"), p, u


def apply_mutations(seq, muts, forbid_sequon=False, forbid_cp=True):
    """muts: {position(0-based): residue}. Returns the new sequence; asserts no Cys/Pro (and optionally no sequons)."""
    s = list(seq)
    for i, a in muts.items():
        s[i] = a
    out = "".join(s)
    assert_hygiene(out, "mutant", forbid_cp=forbid_cp, forbid_sequon=forbid_sequon)
    return out


def sample_residue(rng, current, method="frequency_adjusted", seq=None, pos=None, forbid_sequon=False):
    """One substitution drawn from the allowed alphabet (never C/P, never current, never creating N-X-S/T if forbid_sequon)."""
    if method == "uniform":
        p = np.ones(len(AA_ALLOWED), dtype=float)
    elif method == "frequency_adjusted":
        p = AA_FREQ.copy()
    else:
        raise ValueError(f"unknown mutation method {method}")
    if current in AA_ALLOWED:
        p[AA_ALLOWED.index(current)] = 0.0
    if forbid_sequon and seq is not None and pos is not None:
        for idx, aa in enumerate(AA_ALLOWED):
            if p[idx] > 0 and would_create_sequon(seq, pos, aa):
                p[idx] = 0.0
    if p.sum() <= 0:
        raise ForbiddenSequonError(f"No valid non-sequon substitution at pos={pos}")
    return str(rng.choice(list(AA_ALLOWED), p=p / p.sum()))


def mutation_string(old, new):
    return ",".join(f"{a}{i + 1}{b}" for i, (a, b) in enumerate(zip(old, new)) if a != b) or "none"
