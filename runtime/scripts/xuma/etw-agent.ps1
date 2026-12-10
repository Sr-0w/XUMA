# ETW capture agent for XUMA runs. Kernel tracing (context switches, ready-thread events) needs an
# elevated console; this script is the only elevated part. The lead starts it once, as
# Administrator; the run scripts then drive it with flag files, unelevated:
#   <dir>\start.flag  -> wpr -start CPU -filemode   (context switches, ready thread, CPU samples)
#   <dir>\stop.flag   -> wpr -stop <name>.etl       (name = the flag's contents)
#   <dir>\quit.flag   -> the agent exits
# Nothing else runs elevated. The trace stays on this machine.
param([string]$Dir = "$env:LOCALAPPDATA\xuma-etw")
New-Item -ItemType Directory -Force $Dir | Out-Null
Write-Host "XUMA ETW agent watching $Dir (Ctrl+C to stop)"
while ($true) {
    if (Test-Path "$Dir\quit.flag") { Remove-Item "$Dir\quit.flag"; break }
    if (Test-Path "$Dir\start.flag") {
        Remove-Item "$Dir\start.flag"
        wpr -cancel 2>$null | Out-Null
        wpr -start CPU -filemode
        "started $(Get-Date -Format o)" | Set-Content "$Dir\state.txt"
    }
    if (Test-Path "$Dir\stop.flag") {
        $name = (Get-Content "$Dir\stop.flag" -Raw).Trim(); if (-not $name) { $name = "capture" }
        Remove-Item "$Dir\stop.flag"
        wpr -stop "$Dir\$name.etl"
        "stopped $name $(Get-Date -Format o)" | Set-Content "$Dir\state.txt"
    }
    Start-Sleep -Milliseconds 250
}
