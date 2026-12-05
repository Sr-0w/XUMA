#!/bin/bash
# stalldump.sh DIR SYMBOLS_DIR: when the host fps lines stop for 8 s after the first one, dump every thread's stack with
# cdb (noninvasive, `cdbX64.exe` on PATH or $XUMA_CDB), twice 5 s apart.
D=$1; R=$2; CDB=${XUMA_CDB:-cdbX64.exe}
until sed 's/\x1b\[[0-9;]*m//g' $D/err.log 2>/dev/null | grep -aq "boxon_gpu::host: .*fps"; do sleep 2; tasklist | grep -q boxon.exe || [ ! -f $D/exit.txt ] || exit 0; done
n=0
while tasklist | grep -q boxon.exe; do
  t=$(sed 's/\x1b\[[0-9;]*m//g' $D/err.log | grep -a "boxon_gpu::host: .*fps" | tail -1 | cut -c12-19)
  now=$(date -u +%H:%M:%S); age=$(( $(date -u -d "$now" +%s) - $(date -u -d "$t" +%s) ))
  if [ $age -ge 8 ] && [ $n -lt 2 ]; then
    pid=$(tasklist //FI "IMAGENAME eq boxon.exe" //FO CSV //NH | head -1 | cut -d'"' -f4)
    "$CDB" -pv -p $pid -y "$(cygpath -w "$R")" -lines -c ".symopt+0x40;~*kn 40;qd" > $D/stacks$n.txt 2>&1
    n=$((n+1)); sleep 5; continue
  fi
  sleep 1
done
