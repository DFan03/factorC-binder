#!/usr/bin/env bash
# Fast, deterministic script-level git sync for factorC-binder (control plane).
# Guards against oversized (>5 MiB) or binary/bulk files in unpushed commits
# before fast-forward pushing to origin. Never force-pushes.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${GIT_SYNC_REPO:-$(cd "$SCRIPT_DIR/.." && pwd)}"
REMOTE="${GIT_SYNC_REMOTE:-origin}"
MAX_BLOB_MB="${GIT_SYNC_MAX_MB:-5}"
DRY_RUN=0
export GIT_TERMINAL_PROMPT=0

for arg in "$@"; do
  case "$arg" in
    --dry-run|-n) DRY_RUN=1 ;;
    -h|--help)
      echo "Usage: $0 [--dry-run]"
      exit 0
      ;;
    *)
      echo "Unknown argument: $arg" >&2
      exit 1
      ;;
  esac
done

LOCK_FILE="${GIT_SYNC_LOCK:-/tmp/protein-design-git-sync.lock}"
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  echo "git_sync: another sync is already running; skipping."
  exit 0
fi

cd "$REPO"

BRANCH="$(git rev-parse --abbrev-ref HEAD)"
if [ "$BRANCH" = "HEAD" ] || [ -z "$BRANCH" ]; then
  echo "git_sync: detached HEAD; refusing to push." >&2
  exit 1
fi

REMOTE_REF="$REMOTE/$BRANCH"
if ! git rev-parse --verify --quiet "$REMOTE_REF" >/dev/null; then
  echo "git_sync: remote ref $REMOTE_REF not found." >&2
  exit 1
fi

AHEAD_COUNT="$(git rev-list --count "$REMOTE_REF..HEAD")"
if [ "$AHEAD_COUNT" -eq 0 ]; then
  echo "git_sync: $BRANCH is up to date with $REMOTE_REF."
  exit 0
fi

# Verify fast-forward (remote must be ancestor of HEAD)
if ! git merge-base --is-ancestor "$REMOTE_REF" HEAD; then
  echo "git_sync: $REMOTE_REF is not an ancestor of HEAD (non-FF); aborting." >&2
  exit 1
fi

# Guard: scan newly introduced/modified paths in REMOTE_REF..HEAD for oversized or banned binaries
MAX_BYTES=$((MAX_BLOB_MB * 1024 * 1024))
GUARD_OUTPUT="$(
  python3 - "$REMOTE_REF" "$MAX_BYTES" <<'PY'
import re, subprocess, sys

remote_ref = sys.argv[1]
max_bytes = int(sys.argv[2])

banned_re = re.compile(
    r"(\.(pse|cif|pdb|png|dcd|chk|a3m|zip|gz)$|\.tar|confidences\.json$|_data\.json$)",
    re.IGNORECASE,
)

changed_paths = set(
    subprocess.check_output(
        ["git", "log", "--format=", "--name-only", f"{remote_ref}..HEAD"],
        text=True,
    ).splitlines()
)
changed_paths.discard("")
if not changed_paths:
    sys.exit(0)

# Resolve blob sizes at HEAD (and across commits via rev-list --objects)
violations = []
raw = subprocess.check_output(
    ["git", "rev-list", "--objects", f"{remote_ref}..HEAD"],
    text=True,
)
obj_lines = []
for line in raw.splitlines():
    parts = line.split(" ", 1)
    if len(parts) == 2 and parts[1]:
        obj_lines.append((parts[0], parts[1]))

# Also check all banned paths in changed_paths even if deduplicated by rev-list
for p in sorted(changed_paths):
    if banned_re.search(p):
        violations.append(f"banned_ext\t{p}")

if obj_lines:
    proc = subprocess.run(
        ["git", "cat-file", "--batch-check=%(objecttype) %(objectsize) %(rest)"],
        input="\n".join(f"{sha} {p}" for sha, p in obj_lines) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    for line in proc.stdout.splitlines():
        parts = line.split(" ", 2)
        if len(parts) == 3 and parts[0] == "blob":
            sz = int(parts[1])
            path = parts[2]
            if sz > max_bytes:
                violations.append(f"oversize({sz/1048576:.2f}MiB>{max_bytes/1048576:.0f}MiB)\t{path}")

if violations:
    seen = []
    s = set()
    for v in violations:
        if v not in s:
            s.add(v)
            seen.append(v)
    print("\n".join(seen[:25]))
    sys.exit(2)
PY
)" || {
  rc=$?
  if [ "$rc" -eq 2 ]; then
    echo "git_sync: BLOCKED — unpushed commits in $REMOTE_REF..HEAD contain oversized/binary files:" >&2
    echo "$GUARD_OUTPUT" >&2
    exit 2
  fi
  exit "$rc"
}

if [ "$DRY_RUN" -eq 1 ]; then
  echo "git_sync [dry-run]: would push $AHEAD_COUNT commit(s) from $BRANCH -> $REMOTE/$BRANCH"
  exit 0
fi

echo "git_sync: pushing $AHEAD_COUNT commit(s) on $BRANCH -> $REMOTE/$BRANCH..."
git push "$REMOTE" "$BRANCH"
echo "git_sync: push complete."
