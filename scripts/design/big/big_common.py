"""Shared helpers for the big N624 runner (explicit UTC timestamps only, stdlib only)."""
import os, time, datetime
RUN = "<DATA_ROOT>/pd/runs/2026-11-20_N624_big"
LOGF = "<DATA_ROOT>/logs/n624_big.log"
STATE = RUN + "/state"
MPNN_BEST = "<DATA_ROOT>/pd/runs/2026-11-20_N624_pipeline/mpnn_best.json"
MIN_FREE_GB = 200
HOURS_TOTAL, HOURS_GEN, HOURS_ALL = 50.0, 26.0, 46.0

def utc(): return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
def log(tag, msg):
    with open(LOGF, "a") as f: f.write(f"[{utc()}] [{tag}] {msg}\n")
def t0():
    p = STATE + "/T0"
    os.makedirs(STATE, exist_ok=True)
    if not os.path.exists(p):
        with open(p, "w") as f: f.write(str(int(time.time())))
    return int(open(p).read())
def elapsed_h(): return (time.time() - t0()) / 3600
def free_gb(path="<DATA_ROOT>"):
    s = os.statvfs(path); return s.f_bavail * s.f_frsize / 1e9
def disk_ok(): return free_gb() >= MIN_FREE_GB
def read_int(name, default):
    try: return int(open(f"{STATE}/{name}").read().strip())
    except Exception: return default
def stop_requested(): return os.path.exists(STATE + "/STOP")
