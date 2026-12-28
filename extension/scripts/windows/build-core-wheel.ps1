<#
.SYNOPSIS
Build the triton-windows core wheel that triton-intel links against (two passes, see docs/windows.md).

.DESCRIPTION
Prepares triton-windows at this repository's upstream base (scripts/sources.py pin) plus the delta of
triton-lang/triton-windows (-TritonWindowsRef) and builds it in a private venv (<WorkDir>\venv) with the
Python on PATH:

  1. Pass 1: core without an export list, with a link map.
  2. The export set (.def and llvm_libs.rsp) from the extension's objects (CMake target triton_intel_win_exports).
  3. Pass 2: core relinked with that export set.

The Pass 2 wheel goes to -OutDir, its import library to <WorkDir>\core for build-extension-wheel.ps1.
Rerun it when the extension starts to use a core or LLVM symbol that core does not export yet.

.PARAMETER LlvmDir
LLVM/MLIR at core's pinned commit, built with MLIR_USE_FALLBACK_TYPE_IDS=1 (default: $env:LLVM_SYSPATH).

.PARAMETER TritonWindowsDir
Use this triton-windows checkout as it is instead of preparing <WorkDir>\triton-windows.

.PARAMETER TritonWindowsRef
Branch or commit of triton-lang/triton-windows whose delta is applied to the upstream base (default: main-windows).

.PARAMETER WorkDir
Sources, build trees and the build venv (default: <repository>\build-windows).

.PARAMETER OutDir
Where the core wheel is copied (default: <WorkDir>\wheels).

.PARAMETER Jobs
Parallel compile jobs for core (default: 3 per 4 GB of RAM, at most one per logical CPU).

.PARAMETER Install
Install the core wheel into the Python on PATH (the active venv).

.PARAMETER WithTools
Also export the symbols the lit-test drivers (build-tools.ps1) need from libtriton.

.PARAMETER Help
Show this help.

.EXAMPLE
extension\scripts\windows\build-core-wheel.ps1 -LlvmDir C:\llvm-fallback-typeids -Install
#>
param(
  [string]$LlvmDir = $env:LLVM_SYSPATH,
  [string]$TritonWindowsDir,
  [string]$TritonWindowsRef = 'main-windows',
  [string]$WorkDir,
  [string]$OutDir,
  [int]$Jobs = 0,
  [switch]$Install,
  [switch]$WithTools,
  [switch]$Help
)
$ErrorActionPreference = 'Stop'
if ($Help) { Get-Help $PSCommandPath -Detailed; exit 0 }

# Native tools report progress on stderr, which Windows PowerShell 5.1 can turn into a terminating error:
# only the exit code decides.
function Invoke-Native([scriptblock]$Command) {
  $eap = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
  try { & $Command } finally { $ErrorActionPreference = $eap }
  if ($LASTEXITCODE -ne 0) { throw "exit code ${LASTEXITCODE}: $Command" }
}
function Test-Native([scriptblock]$Command) {
  $eap = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
  try { & $Command 2>$null | Out-Null } finally { $ErrorActionPreference = $eap }
  $LASTEXITCODE -eq 0
}
function Import-VsDevEnv {
  if (Get-Command cl.exe -ErrorAction SilentlyContinue) { return }
  $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
  $vs = if (Test-Path $vswhere) { & $vswhere -latest -products * -property installationPath `
    -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 }
  if (-not $vs) { throw 'MSVC not found: install Visual Studio (Build Tools) with the C++ x64 tools' }
  cmd /c "call `"$vs\VC\Auxiliary\Build\vcvars64.bat`" > nul && set" | ForEach-Object {
    if ($_ -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2]) }
  }
  if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) { throw "vcvars64.bat of $vs did not put cl.exe on PATH" }
}
function Get-Newest([string]$Dir, [string]$Name) {
  $f = Get-ChildItem $Dir -Recurse -File -Filter $Name | Sort-Object LastWriteTime | Select-Object -Last 1
  if (-not $f) { throw "no $Name under $Dir" }
  $f.FullName
}
function Step([string]$Name, [scriptblock]$Body) {
  Write-Host "==> $Name"
  $t = [Diagnostics.Stopwatch]::StartNew()
  & $Body
  Write-Host ("<== {0} ({1:n0} s)" -f $Name, $t.Elapsed.TotalSeconds)
}

$envBefore = @{}
Get-ChildItem env: | ForEach-Object { $envBefore[$_.Name] = $_.Value }
try {
  $ext = (Resolve-Path "$PSScriptRoot\..\..").Path
  $repo = Split-Path $ext
  if (-not $WorkDir) { $WorkDir = Join-Path $repo 'build-windows' }
  New-Item -ItemType Directory -Force $WorkDir | Out-Null
  $WorkDir = (Resolve-Path $WorkDir).Path
  if (-not $OutDir) { $OutDir = Join-Path $WorkDir 'wheels' }
  if (-not $LlvmDir) { throw '-LlvmDir (or LLVM_SYSPATH) is required: LLVM built with MLIR_USE_FALLBACK_TYPE_IDS=1, see docs/windows.md' }
  if (-not (Test-Path "$LlvmDir\lib\cmake\mlir\MLIRConfig.cmake")) { throw "$LlvmDir is not an LLVM/MLIR install (no lib\cmake\mlir)" }
  foreach ($tool in 'llvm-nm.exe', 'llvm-undname.exe') {
    if (-not (Test-Path "$LlvmDir\bin\$tool")) { throw "$LlvmDir\bin has no $tool (build LLVM with LLVM_BUILD_TOOLS=ON)" }
  }
  $llvm = (Resolve-Path $LlvmDir).Path -replace '\\', '/'
  $py = (Get-Command python -ErrorAction SilentlyContinue).Source
  if (-not $py) { throw 'no python on PATH: activate the venv the wheels are for' }
  if (-not (Test-Native { & $py -c 'import sys; sys.exit(sys.version_info < (3, 11))' })) { throw "$py is older than Python 3.11" }
  $ram = (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB
  # about 1.3 GB per cl.exe: 2 x logical CPUs (setup.py's default) runs out of heap (C1060) on 32 GB hosts
  if ($Jobs -le 0) { $Jobs = [Math]::Max(1, [Math]::Min([Environment]::ProcessorCount, [int]($ram * 3 / 4))) }
  $extJobs = [Math]::Max(1, [Math]::Min($Jobs, [int]($ram / 4)))
  Import-VsDevEnv
  $pin = Invoke-Native { & $py "$ext\scripts\sources.py" pin }

  $managed = -not $TritonWindowsDir
  if ($managed) {
    $TritonWindowsDir = Join-Path $WorkDir 'triton-windows'
    if (-not (Test-Path $TritonWindowsDir)) {
      Step "triton-windows: upstream $pin + triton-windows $TritonWindowsRef" {
        Invoke-Native { git -C $repo fetch --no-tags https://github.com/triton-lang/triton-windows.git $TritonWindowsRef }
        $tw = Invoke-Native { git -C $repo rev-parse FETCH_HEAD }
        $base = Invoke-Native { git -C $repo merge-base $tw $pin }
        Write-Host "triton-windows $tw, its delta from upstream $base"
        if ($base -eq $pin) { Write-Warning "triton-windows $TritonWindowsRef may contain upstream commits newer than $pin" }
        $delta = Join-Path $WorkDir 'triton-windows.patch'
        Invoke-Native { git -C $repo diff --binary "--output=$delta" $base $tw }
        Invoke-Native { git -C $repo worktree add --detach $TritonWindowsDir $pin }
        try { Invoke-Native { git -C $TritonWindowsDir apply -3 --whitespace=nowarn $delta } }
        catch { throw "the triton-windows delta conflicts with upstream ${pin}: resolve the files marked U in $TritonWindowsDir, git add them and rerun" }
      }
    }
  }
  $TritonWindowsDir = (Resolve-Path $TritonWindowsDir).Path
  if (Invoke-Native { git -C $TritonWindowsDir ls-files --unmerged }) {
    throw "unresolved conflicts in ${TritonWindowsDir}: resolve the files marked U, git add them and rerun"
  }
  # A managed tree stays at the pin of the run that prepared it: after an upstream merge it would build the old core.
  # The delta is uncommitted on top of the pin, so stash, checkout and stash pop move it with any manual resolutions.
  if ($managed) {
    $at = Invoke-Native { git -C $TritonWindowsDir rev-parse HEAD }
    if ($at -ne $pin) {
      $git = "git -C `"$TritonWindowsDir`""
      throw ("$TritonWindowsDir is prepared for upstream $at, not for this repository's pin ${pin}. To move it and " +
        "keep your conflict resolutions, run '$git stash', '$git checkout --detach $pin' and '$git stash pop', " +
        "resolve any files marked U, git add them and rerun. To prepare it again from scratch, run " +
        "'git -C `"$repo`" worktree remove --force `"$TritonWindowsDir`"' and rerun.")
    }
  }

  $venv = Join-Path $WorkDir 'venv'
  $vpy = "$venv\Scripts\python.exe"
  Step 'build venv' {
    if (-not (Test-Path $vpy)) { Invoke-Native { & $py -m venv $venv } }
    Invoke-Native { & $vpy -m pip install -q 'setuptools>=70.2.0' wheel 'cmake>=3.24,<4' 'ninja>=1.11.1,!=1.13.0' 'nanobind==2.10.2' }
  }
  $env:PATH = "$venv\Scripts;$env:PATH"  # setup.py runs cmake and ninja from PATH
  $env:TRITON_EXT_ENABLED = 'ON'
  $env:LLVM_SYSPATH = $llvm
  $env:MAX_JOBS = "$Jobs"
  # /OPT:NOREF keeps every linked symbol in the map; setup.py splits this variable with shlex: forward slashes
  $linkFlags = '"-DCMAKE_SHARED_LINKER_FLAGS=/MAP /OPT:NOREF"'

  $p1 = Join-Path $WorkDir 'core-p1'
  Step "Pass 1: core without .def ($Jobs jobs)" {
    if (Test-Path $p1) { Remove-Item -Recurse -Force $p1 }
    $env:TRITON_APPEND_CMAKE_ARGS = $linkFlags
    Invoke-Native { & $vpy -m pip wheel -v --no-build-isolation --no-deps -w $p1 $TritonWindowsDir }
    Invoke-Native { & $vpy -m pip install -q --force-reinstall --no-deps (Get-Item "$p1\triton_windows-*.whl").FullName }
    # Pass 2 overwrites both in the build tree
    Copy-Item (Get-Newest "$TritonWindowsDir\build" 'triton.lib') $p1
    Copy-Item (Get-Newest "$TritonWindowsDir\build" 'libtriton.map') $p1
  }

  $exports = Join-Path $WorkDir 'exports'
  Step "export set ($extJobs jobs)" {
    $p1f = $p1 -replace '\\', '/'
    $toolsFlag = if ($WithTools) { 'ON' } else { 'OFF' }
    Invoke-Native { cmake -S $ext -B $exports -G Ninja '-DCMAKE_BUILD_TYPE=Release' '-DTRITON_INTEL_BUILD_PROTON=OFF' `
      "-DTRITON_INTEL_BUILD_TOOLS=$toolsFlag" `
      "-DPython3_EXECUTABLE=$($vpy -replace '\\', '/')" "-DLLVM_ROOT=$llvm" "-DTRITON_INTEL_CORE_IMPORT_LIB=$p1f/triton.lib" `
      "-DTRITON_INTEL_CORE_LINK_MAP=$p1f/libtriton.map" }
    Invoke-Native { cmake --build $exports --target triton_intel_win_exports --parallel $extJobs }
  }

  $core = Join-Path $WorkDir 'core'
  Step 'Pass 2: core with .def' {
    if (Test-Path $core) { Remove-Item -Recurse -Force $core }
    $def = "$exports\triton_win_exports.def" -replace '\\', '/'
    $rsp = "$exports\llvm_libs.rsp" -replace '\\', '/'
    $env:TRITON_APPEND_CMAKE_ARGS = "$linkFlags `"-DTRITON_WIN_EXPORTS_DEF=$def`" `"-DTRITON_WIN_EXPORTS_RSP=$rsp`""
    Invoke-Native { & $vpy -m pip wheel -v --no-build-isolation --no-deps -w $core $TritonWindowsDir }
    Invoke-Native { & $vpy -m pip install -q --force-reinstall --no-deps (Get-Item "$core\triton_windows-*.whl").FullName }
    Copy-Item (Get-Newest "$TritonWindowsDir\build" 'triton.lib') $core
    if ($WithTools) { Set-Content "$core\with-tools" '1' }
  }
  $wheel = (Get-Item "$core\triton_windows-*.whl").FullName
  # build-extension-wheel.ps1 checks that the installed core is this one
  Invoke-Native { & $vpy -c @'
import hashlib, sys, zipfile
z = zipfile.ZipFile(sys.argv[1])
pyd = next(n for n in z.namelist() if n.startswith('triton/_C/libtriton') and n.endswith('.pyd'))
print(hashlib.sha256(z.read(pyd)).hexdigest())
'@ $wheel } | Set-Content "$core\libtriton.sha256"
  New-Item -ItemType Directory -Force $OutDir | Out-Null
  Copy-Item $wheel $OutDir
  if ($Install) { Invoke-Native { & $py -m pip install --force-reinstall --no-deps $wheel } }
  Write-Host "core wheel: $OutDir\$(Split-Path -Leaf $wheel)"
  Write-Host "import library: $core\triton.lib"
}
catch {
  [Console]::Error.WriteLine("error: $_")
  exit 1
}
finally {
  Get-ChildItem env: | Where-Object { -not $envBefore.ContainsKey($_.Name) } |
    ForEach-Object { [Environment]::SetEnvironmentVariable($_.Name, $null) }
  foreach ($k in $envBefore.Keys) { [Environment]::SetEnvironmentVariable($k, $envBefore[$k]) }
}
