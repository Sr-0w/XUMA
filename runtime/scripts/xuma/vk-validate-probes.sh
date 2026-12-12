#!/usr/bin/env bash
# The render core's GPU probes under the Khronos validation layer (docs/xuma/vk-conformance.md).
#
#   vk-validate-probes.sh OUT_DIR [MODE]
#
# MODE: XUMA_VK_VALIDATION's value (default `sync`: core and synchronization checks; `gpuav` or
# `sync,gpuav` add GPU-assisted validation). Each probe's output goes to OUT_DIR/<probe>.log;
# the distinct VUIDs of all of them to OUT_DIR/vuids.txt. Needs the probes built
# (cargo build --release -p xuma-render --bins) and the layer at XUMA_VVL_DIR (default
# ext/vvl beside the repository). Takes the GPU lock of the common brief; refuses while a bench
# holds BENCH.lock.
set -u
OUT=${1:?usage: vk-validate-probes.sh OUT_DIR [MODE]}
MODE=${2:-sync}
HERE=$(cd "$(dirname "$0")/../.." && pwd)
BIN=$HERE/target/release
VVL=${XUMA_VVL_DIR:-$HOME/Documents/Projects/ext/vvl}
STORE_DIR=${XUMA_SHADER_STORE:-$HOME/.local/share/xuma/shader-store}
TR=${XUMA_TR_DB:-$(ls -t "$STORE_DIR"/db/tr-*.sqlite 2>/dev/null | head -1)}
SRC=$STORE_DIR/source.sqlite
LOCKS=${XUMA_LOCK_DIR:-$HOME/Documents/Projects/Victory}
[ -e "$LOCKS/BENCH.lock" ] && { echo "BENCH.lock present: no GPU work now"; exit 2; }
[ -e "$LOCKS/AGENT_GPU.lock" ] && { echo "AGENT_GPU.lock held: $(cat "$LOCKS/AGENT_GPU.lock")"; exit 2; }
echo "vk-conformance $(date +%T)" > "$LOCKS/AGENT_GPU.lock"
trap 'rm -f "$LOCKS/AGENT_GPU.lock"' EXIT
mkdir -p "$OUT"
export VK_ADD_LAYER_PATH=$VVL XUMA_VK_VALIDATION=$MODE
run() {
    local name=$1; shift
    echo "== $name $*"
    timeout ${PROBE_TIMEOUT:-60} "$BIN/$name.exe" "$@" > "$OUT/$name.log" 2>&1
    echo "   exit $? errors $(grep -c '^vk validation ERROR' "$OUT/$name.log")"
}
run xr-format-probe
run xr-heap-probe
run xr-image-probe
run xr-fill-probe
run xr-writeback-probe
run xr-indirect-probe
run xr-rt-probe
run xr-gfx-probe "" ${GFX_COUNT:-300} "$TR"
run xr-pipe-probe "$TR" ${PIPE_COUNT:-20}
[ -n "${DRAW_PS:-}" ] && run xr-draw-probe "$TR" "$DRAW_PS" "$SRC" "${DRAW_VS:-}"
grep -ho '^vk validation [A-Za-z]* \[[^]]*\]' "$OUT"/*.log | sort | uniq -c | sort -rn > "$OUT/vuids.txt"
cat "$OUT/vuids.txt"
