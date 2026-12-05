#!/bin/bash
# pmcap.sh TAG N SECS: PresentMon on boxon.exe for SECS s, starting when the run $XUMA_RUNS_DIR/TAG has N
# "boxon_gpu::host: ... fps" lines (the same point of the game in two runs of the same save). PresentMon:
# `presentmon.exe` on PATH or $XUMA_PRESENTMON. Frame time percentiles: pmstat.py pm.csv.
D=${XUMA_RUNS_DIR:?set XUMA_RUNS_DIR}/$1; PM=${XUMA_PRESENTMON:-presentmon.exe}
until [ $(sed 's/\x1b\[[0-9;]*m//g' $D/err.log 2>/dev/null | grep -a -c -E "boxon_gpu::host: [0-9.]+ fps") -ge $2 ]; do tasklist | grep -q boxon.exe || exit 1; sleep 2; done
echo "start $(date +%T) at fps line $2" > $D/pm.txt
"$PM" --process_name boxon.exe --output_file "$(cygpath -w $D/pm.csv)" --timed $3 --terminate_after_timed > $D/pm.log 2>&1
echo "end $(date +%T)" >> $D/pm.txt
