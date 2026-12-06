#!/usr/bin/env bash
# watch.sh DIR PLAY_SECONDS: watches one run started by run.sh (output in DIR). Polls every 10 s and
# returns as soon as something happens, so the caller learns it at once:
#   GONE      the game process ended (crash or exit) before the time was up: exit code, last lines
#   STALLED   err.log did not grow for 120 s while the process runs (hang)
#   DONE      PLAY_SECONDS of play (from the first "fps," line) passed: the process is stopped
# Before the game starts (pipeline precompile) only GONE applies.
D=$1; PLAY=${2:-1200}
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
  sz=$(stat -c %s $D/err.log 2>/dev/null || echo 0)
  if [ "$sz" = "$last" ]; then still=$((still+10)); else still=0; fi; last=$sz
  if [ $still -ge 120 ]; then echo "STALLED at $(date +%T): err.log unchanged for 120 s"; exit 0; fi
  if [ $(( $(date +%s) - t0 )) -ge $PLAY ]; then taskkill //F //IM boxon.exe >/dev/null 2>&1; sleep 5; echo "DONE at $(date +%T): $PLAY s of play"; exit 0; fi
done
