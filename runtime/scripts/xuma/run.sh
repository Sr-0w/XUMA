#!/bin/bash
# run.sh TAG SECONDS: one XUMA run (Vulkan backend). Output in $XUMA_RUNS_DIR/TAG: out.log, err.log, a screen
# every XUMA_SHOT_SECS s (default 2; sN.png, N s after launch), exit.txt, commit.txt (committed memory before/after), stack dumps on a stall.
# Fullscreen; Enter every 20 s for the first 5 min; the reference save restored first.
# Required: XUMA_RUNS_DIR, XUMA_TITLE_EXE (the title's executable). Optional: XUMA_SAVE_DIR (the title's save folder
# the runtime uses) + XUMA_BENCH_SAVE (the reference save: saves/ and storage/), BOXON_EXE, RGD=1 (arm RGD).
# Run switches go in the environment, e.g. VKB_STRICT=1 for a STRICT validation run, BOXON_HW_RT=1.
# Needs an idle machine: no build or heavy job during a run (the title's 30 s watchdogs).
S=${XUMA_RUNS_DIR:?set XUMA_RUNS_DIR}; T=${XUMA_TITLE_EXE:?set XUMA_TITLE_EXE}; HERE=$(cd "$(dirname "$0")" && pwd)
D=$S/$1; SECS=${2:-1200}; mkdir -p $D; rm -f $D/*
# The executable is built from the sources as they are, or nothing runs (xr59 ran an old one after a
# failed build), and its shader contract holds. BOXON_EXE: that executable, as it is.
if [ -z "$BOXON_EXE" ]; then
  (cd "$HERE/../.." && cargo build --release -p boxon) > $D/build.log 2>&1 || { echo "exit build failed" > $D/exit.txt; grep -E "^error" -A6 $D/build.log | head -20; exit 1; }
fi
"${BOXON_EXE:-$HERE/../../target/release/boxon.exe}" contract > $D/contract.txt 2>&1 || { echo "exit contract refused" > $D/exit.txt; cat $D/contract.txt; exit 1; }
export BOXON_FULLSCREEN=${BOXON_FULLSCREEN:-1}
# The run's kind on the mini HUD (vkback present/menu.rs `run_label`): PERF TEST unless told
# (DISCOVERY...); STRICT shows by itself. XUMA_AB="<what is tested> WITH|WITHOUT" marks an A/B arm.
export XUMA_RUN_KIND=${XUMA_RUN_KIND:-PERF TEST}
export XUMA_RUN_TAG=$1
# Overlays (RTSS) and monitors (Afterburner) stay: presents go through a graphics queue (8135245).
# Afterburner's hardware log (GPU/CPU clocks, loads, power, VRAM per 250 ms), when it runs, is kept
# with the run: the lines written while the run lasted go to hw.hml.
HML="${XUMA_HML:-/c/Program Files (x86)/MSI Afterburner/HardwareMonitoring.hml}"
HML_FROM=$( [ -f "$HML" ] && wc -l < "$HML" || echo 0 )
if [ -n "$RGD" ]; then
  RT=${XUMA_RDTS:?set XUMA_RDTS (Radeon Developer Tool Suite folder)}
  ( cd "$RT"; ./RadeonDeveloperPanelCLI.exe -m crash -p boxon --rgd-enhanced --rgd-text-summary -o "$(cygpath -w $D/crash.rgd)" < /dev/null > $D/rgdcli.txt 2>&1 ) &
  for i in $(seq 1 120); do grep -q "Monitoring for GPU crashes" $D/rgdcli.txt 2>/dev/null && break; sleep 1; done
fi
KEYS=$(seq 20 20 300 | sed 's/$/:Enter/' | paste -sd,)
SHOT=${XUMA_SHOT_SECS:-2}
( for i in $(seq 1 $((SECS/SHOT))); do sleep $SHOT; tasklist | grep -q boxon.exe || break; ffmpeg -loglevel quiet -f gdigrab -offset_x 0 -offset_y 0 -video_size 2560x1440 -i desktop -frames:v 1 -vf scale=1280:720 -y $D/s$((i*SHOT)).png; done ) &
if [ -n "$XUMA_SAVE_DIR" ] && [ -d "$XUMA_BENCH_SAVE/saves" ]; then
  rm -rf "$XUMA_SAVE_DIR/saves" "$XUMA_SAVE_DIR/storage" && cp -a "$XUMA_BENCH_SAVE/saves" "$XUMA_BENCH_SAVE/storage" "$XUMA_SAVE_DIR/" && echo "save restored from $XUMA_BENCH_SAVE"
fi
commit() { powershell -NoProfile -c "[math]::Round((Get-Counter '\Memory\Committed Bytes').CounterSamples.CookedValue/1GB,2)"; }
echo "commit before $(commit) GB" > $D/commit.txt
EXE=${BOXON_EXE:-$HERE/../../target/release/boxon.exe}
bash $HERE/stalldump.sh $D "$(dirname "$EXE")" &
cd $D; NO_COLOR=1 BOXON_KEYS=$KEYS RUST_LOG=info timeout $SECS "$EXE" run "$T" --execute > out.log 2> err.log
echo "exit $?" > $D/exit.txt
[ -f "$HML" ] && { head -3 "$HML"; tail -n +$((HML_FROM + 1)) "$HML" | grep "^80,"; } > $D/hw.hml 2>/dev/null
(sleep 30; echo "commit after $(commit) GB" >> $D/commit.txt) &
sleep 20; taskkill //F //IM RadeonDeveloperPanelCLI.exe >/dev/null 2>&1; taskkill //F //IM RadeonDeveloperService.exe >/dev/null 2>&1
cat $D/exit.txt; sed 's/\x1b\[[0-9;]*m//g' $D/err.log | grep -a -E "DEVICE LOST|device fault|unhandled exception" | head -4 | cut -c1-300
