# Builds XUMA's dxil-spirv (upstream at BASE + xuma.patch) and dxil-probe, and installs both.
#   pwsh build-dxil-probe.ps1 -Source <dxil-spirv checkout> [-Out <folder>]
# The tool carries the hashes of its sources and of the library it is built with: the runtime checks
# them at every start (greenfield/translate contract.rs, which hashes the same files the same way).
param([Parameter(Mandatory)][string]$Source, [string]$Out = "$env:USERPROFILE\.local\share\boxon\vkback")
$ErrorActionPreference = 'Stop'
$here = $PSScriptRoot
$probe = (Resolve-Path "$here\..\..\greenfield\vkback\tools\probe.cpp").Path

function Get-Hash16([byte[]]$b) { [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($b)).Substring(0, 16).ToLower() }
# A text's hash whatever its line endings.
function Get-SourceHash([byte[]]$b) { Get-Hash16 ([byte[]]($b.Where({ $_ -ne 13 }))) }
function Assert-Done($what) { if ($LASTEXITCODE -ne 0) { throw "$what failed ($LASTEXITCODE)" } }

# The checkout is BASE plus the patch, and nothing else.
$base = (Get-Content "$here\BASE" -Raw).Trim()
$head = (git -C $Source rev-parse HEAD).Trim()
if ($head -ne $base) { throw "$Source is at $head, BASE is $base" }
$diff = [IO.Path]::GetTempFileName()
git -C $Source -c core.safecrlf=false diff --output=$diff; Assert-Done 'git diff'
$patch = Get-SourceHash ([IO.File]::ReadAllBytes("$here\xuma.patch"))
$have = Get-SourceHash ([IO.File]::ReadAllBytes($diff))
Remove-Item $diff
if ($have -ne $patch) { throw "$Source is not BASE + xuma.patch (its changes hash to $have, the patch to $patch)" }

# The compiler's environment.
$vs = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\2022\BuildTools"
cmd /c "`"$vs\VC\Auxiliary\Build\vcvars64.bat`" >nul && set" | ForEach-Object { if ($_ -match '^([^=]+)=(.*)$') { Set-Item "env:$($Matches[1])" $Matches[2] } }
cmake -S $Source -B "$Source\build" -G Ninja -DCMAKE_BUILD_TYPE=Release | Out-Null; Assert-Done 'cmake'
cmake --build "$Source\build" --parallel | Select-Object -Last 1; Assert-Done 'dxil-spirv'

New-Item -ItemType Directory -Force $Out | Out-Null
$stage = New-Item -ItemType Directory -Force "$Source\build\xuma-stage"
Copy-Item "$Source\build\dxil-spirv-c-shared.dll" $stage -Force
$library = Get-Hash16 ([IO.File]::ReadAllBytes("$stage\dxil-spirv-c-shared.dll"))
$source16 = Get-SourceHash ([IO.File]::ReadAllBytes($probe))
cl /nologo /O2 /std:c++17 /EHsc "/DXUMA_PROBE_SOURCE=$source16" "/DXUMA_DXIL_SPIRV_BASE=$base" "/DXUMA_DXIL_SPIRV_PATCH=$patch" "/DXUMA_DXIL_SPIRV_LIBRARY=$library" `
    $probe "/I$Source" "/Fe:$stage\dxil-probe.exe" "/Fo:$stage\" /link "/LIBPATH:$Source\build" dxil-spirv-c-shared.lib; Assert-Done 'dxil-probe'
foreach ($f in 'dxil-probe.exe', 'dxil-spirv-c-shared.dll') {
    if (Test-Path "$Out\$f") { Copy-Item "$Out\$f" "$Out\$f.bak-$(Get-Date -Format yyyy-MM-dd)" -Force }
    Copy-Item "$stage\$f" $Out -Force
}
& "$Out\dxil-probe.exe" --contract
