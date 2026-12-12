#!/bin/bash
# tools.sh: builds the offline translator (translate-dir, rect-gs) from the current xuma-vkshader and
# installs it where the runtime looks (~/.local/share/boxon/vkback), when its build differs from
# the installed one. It is its own cargo workspace: `cargo build -p boxon` does not build it, and
# a stale one makes every host shader with an old translator (xr30-xr63, 2026-12-11/12: the
# placed-view lookup never reached the GPU). Run before every game run; the precompile refuses a
# translator whose source is not the runtime's.
set -e
R=$(cd "$(dirname "$0")/../.." && pwd); OUT=${XUMA_TOOLS_DIR:-$USERPROFILE/.local/share/boxon/vkback}
cd "$R/greenfield/vkback/translate" && cargo build --release 2>&1 | grep -E "^(error|warning: unused)|Finished" || { echo "tools.sh: translate-dir did not build"; exit 1; }
for t in translate-dir rect-gs; do
  cmp -s target/release/$t.exe "$OUT/$t.exe" && continue
  [ -f "$OUT/$t.exe" ] && cp -p "$OUT/$t.exe" "$OUT/$t.exe.bak-$(date +%F)"
  cp target/release/$t.exe "$OUT/$t.exe" && echo "tools.sh: $t installed"
done
