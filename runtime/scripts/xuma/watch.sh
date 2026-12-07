#!/usr/bin/env bash
# watch.sh DIR PLAY_SECONDS [MARKER_REGEX MARKER_SECONDS]: watches one run started by run.sh (output
# in DIR). Polls every 10 s and returns as soon as something happens, so the caller learns it at once:
#   GONE      the game process ended (crash or exit) before the time was up: exit code, last lines
#   STALLED   err.log did not grow for 120 s while the process runs (hang)
#   DEVICE LOST  the renderer lost the device (the process lives on): stopped at once
#   DONE      PLAY_SECONDS of play (from the first "fps," line) passed: the process is stopped
#   MARKED    MARKER_SECONDS after the first err.log line matching MARKER_REGEX: the process is stopped
#             (lead 2026-12-06: one minute of the static boat scene is enough; default marker is
#             the boat scene's first wave-simulation bind, d894b34b, and 240 s: the bind comes at the
#             chapter card, before the fast cut scenes; 60 s stopped in them, lead 2026-12-07)
# Before the game starts (pipeline precompile) only GONE applies.
D=$1; PLAY=${2:-1200}; MARK=${3:-"first bind.*hash=d894b34b"}; MARK_S=${4:-240}; marked=0
started=0; t0=0; last=-1; still=0
while true; do
  sleep 10
  if ! tasklist | grep -qi boxon.exe; then
    sleep 3
    echo "GONE at $(date +%T) (play $(( started ? $(date +%s) - t0 : 0 )) s): $(cat $D/exit.txt 2>/dev/null)"
    sed 's/\x1b\[[0-9;]*m//g' $D/err.log 2>/dev/null | grep -a -m3 "first-chance exception\|DEVICE LOST\|STRICT abort\|panicked" | cut -c1-300
    exit 0
  fi
  if [ $started = 0 ] && grep -a -q "fps," $D/err.log 2>/dev/null; then started=1; t0=$(date +%s); echo "game started $(date +%T)"; fi
  [ $started = 0 ] && continue
  # A lost device leaves the process alive and the log growing: stopped at once, said.
  if grep -a -q "DEVICE LOST" $D/err.log 2>/dev/null; then taskkill //F //IM boxon.exe >/dev/null 2>&1; sleep 5; echo "DEVICE LOST at $(date +%T) (play $(( started ? $(date +%s) - t0 : 0 )) s): $(sed 's/\[[0-9;]*m//g' $D/err.log | grep -a -m1 'DEVICE LOST' | cut -c1-200)"; exit 0; fi
  sz=$(stat -c %s $D/err.log 2>/dev/null || echo 0)
  if [ "$sz" = "$last" ]; then still=$((still+10)); else still=0; fi; last=$sz
  if [ $still -ge 120 ]; then echo "STALLED at $(date +%T): err.log unchanged for 120 s"; exit 0; fi
  if [ $marked = 0 ] && grep -a -q "$MARK" $D/err.log 2>/dev/null; then marked=$(date +%s); echo "marker seen $(date +%T)"; fi
  if [ $marked != 0 ] && [ $(( $(date +%s) - marked )) -ge $MARK_S ]; then taskkill //F //IM boxon.exe >/dev/null 2>&1; sleep 5; echo "MARKED at $(date +%T): $MARK_S s after the marker (play $(( $(date +%s) - t0 )) s)"; exit 0; fi
  if [ $(( $(date +%s) - t0 )) -ge $PLAY ]; then taskkill //F //IM boxon.exe >/dev/null 2>&1; sleep 5; echo "DONE at $(date +%T): $PLAY s of play"; exit 0; fi
done
