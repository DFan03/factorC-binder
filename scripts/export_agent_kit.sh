#!/usr/bin/env bash
# Export the portable part of the user's private ~/.claude into this repo, so any agent that clones
# the repo gets the same skills, specialist-agent briefs, standards and conventions.
# Re-run when ~/.claude changes (then commit). Never copies secrets, hooks, memory, API tools or delegate scripts.
set -euo pipefail
SRC="${CLAUDE_HOME:-$HOME/.claude}"
DST="$(cd "$(dirname "$0")/.." && pwd)"
SKILLS="advisor code-standard field-survey lit-kb orchestrate pi-review sci-spec stat-check token-report voice-merge writer living-report academic-humanizer paper-digest statistical-analysis statistical-power scientific-visualization"
mkdir -p "$DST/.claude/skills" "$DST/.claude/agents" "$DST/docs/agent_kit"
for s in $SKILLS; do rm -rf "$DST/.claude/skills/$s"; cp -R "$SRC/skills/$s" "$DST/.claude/skills/$s"; done
cp "$SRC"/agents/*.md "$DST/.claude/agents/"
rm -rf "$DST/docs/agent_kit/standards"; cp -R "$SRC/standards" "$DST/docs/agent_kit/standards"
cp "$SRC/CLAUDE.md" "$DST/docs/agent_kit/global_CLAUDE.md"
rm -f "$DST/.claude/skills/scientific-visualization/scripts/image_metadata.py"  # EXIF/GPS reader: not wanted (location-privacy policy)
find "$DST/.claude" "$DST/docs/agent_kit" -name '__pycache__' -prune -exec rm -rf {} + 2>/dev/null || true
echo "exported: $(ls "$DST/.claude/skills" | wc -l) skills, $(ls "$DST/.claude/agents" | wc -l) agents"
