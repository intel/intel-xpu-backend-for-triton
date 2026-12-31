<#
.SYNOPSIS
Build the triton-intel wheel against the triton-windows core installed in the active venv (see docs/windows.md).

.DESCRIPTION
Builds extension/ with scikit-build-core and Ninja in the Python on PATH (no build isolation: the build reads the
installed core's headers and library), with Proton off. The core must be the Pass 2 wheel of build-core-wheel.ps1
(installed with -Install), whose import library it links against.

.PARAMETER LlvmDir
The LLVM the core was built with (default: $env:LLVM_SYSPATH).

.PARAMETER WorkDir
build-core-wheel.ps1's work directory (default: <repository>\build-windows).

.PARAMETER CoreImportLib
The core's import library (default: <WorkDir>\core\triton.lib, checked against the installed core).

.PARAMETER OutDir
Where the wheel is written (default: <WorkDir>\wheels).

.PARAMETER BuildDir
Keep the CMake build tree here, for incremental rebuilds (default: a fresh temporary tree).

.PARAMETER Jobs
Parallel compile jobs (default: one per 4 GB of RAM, at most one per logical CPU).

.PARAMETER Install
Install the wheel into the active venv and check that the backend loads.

.PARAMETER Help
Show this help.

.EXAMPLE
extension\scripts\windows\build-extension-wheel.ps1 -LlvmDir C:\llvm-fallback-typeids -Install
#>
param(
  [string]$LlvmDir = $env:LLVM_SYSPATH,
  [string]$WorkDir,
  [string]$CoreImportLib,
  [string]$OutDir,
  [string]$BuildDir,
  [int]$Jobs = 0,
  [switch]$Install,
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

$envBefore = @{}
Get-ChildItem env: | ForEach-Object { $envBefore[$_.Name] = $_.Value }
try {
  $ext = (Resolve-Path "$PSScriptRoot\..\..").Path
  if (-not $WorkDir) { $WorkDir = Join-Path (Split-Path $ext) 'build-windows' }
  if (-not $OutDir) { $OutDir = Join-Path $WorkDir 'wheels' }
  if (-not $LlvmDir) { throw '-LlvmDir (or LLVM_SYSPATH) is required: the LLVM the core was built with' }
  $llvm = (Resolve-Path $LlvmDir).Path -replace '\\', '/'
  $py = (Get-Command python -ErrorAction SilentlyContinue).Source
  if (-not $py) { throw 'no python on PATH: activate the venv with the core installed' }
  $ram = (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB
  # the backend's objects need up to about 4 GB per cl.exe (C1060 at Ninja's default on 32 GB hosts)
  if ($Jobs -le 0) { $Jobs = [Math]::Max(1, [Math]::Min([Environment]::ProcessorCount, [int]($ram / 4))) }
  Import-VsDevEnv

  try {
    $installed = Invoke-Native { & $py -c @'
import glob, hashlib, importlib.metadata as m, importlib.util, os
print(m.version('triton-windows'))
pyd = glob.glob(os.path.join(importlib.util.find_spec('triton').submodule_search_locations[0], '_C', 'libtriton*.pyd'))[0]
print(hashlib.sha256(open(pyd, 'rb').read()).hexdigest())
'@ }
  }
  catch { throw "no triton-windows in ${py}: run build-core-wheel.ps1 -Install first" }
  if (-not $CoreImportLib) {
    $CoreImportLib = "$WorkDir\core\triton.lib"
    $built = "$WorkDir\core\libtriton.sha256"
    if (-not (Test-Path $CoreImportLib) -or -not (Test-Path $built)) { throw "no core build in $WorkDir\core: run build-core-wheel.ps1 -Install first" }
    if ((Get-Content $built) -ne $installed[1]) {
      throw "the installed triton-windows $($installed[0]) is not the core built in $WorkDir\core: run build-core-wheel.ps1 -Install"
    }
  }
  $lib = (Resolve-Path $CoreImportLib).Path -replace '\\', '/'

  Invoke-Native { & $py -m pip install -q 'scikit-build-core>=0.10' 'nanobind==2.10.2' 'cmake>=3.24,<4' ninja }
  $env:TRITON_INTEL_BUILD_PROTON = 'OFF'  # triton-windows ships libproton without an import library
  $env:CMAKE_GENERATOR = 'Ninja'  # the export-set rules need a single-config generator
  $env:CMAKE_BUILD_PARALLEL_LEVEL = "$Jobs"
  # Quoted: Windows PowerShell 5.1 splits an unquoted -Ccmake.define.X=... at its first dot.
  $pipArgs = @("-Ccmake.define.LLVM_ROOT=$llvm", "-Ccmake.define.TRITON_INTEL_CORE_IMPORT_LIB=$lib")
  if ($BuildDir) {
    New-Item -ItemType Directory -Force $BuildDir | Out-Null
    $pipArgs += "-Cbuild-dir=$((Resolve-Path $BuildDir).Path -replace '\\', '/')"
  }
  $raw = Join-Path ([IO.Path]::GetTempPath()) "triton-intel-wheel-$PID"
  if (Test-Path $raw) { Remove-Item -Recurse -Force $raw }
  Write-Host "==> triton-intel against triton-windows $($installed[0]) ($Jobs jobs)"
  $t = [Diagnostics.Stopwatch]::StartNew()
  # $ext is an absolute path: pip resolves a bare "extension" as a package name on PyPI
  Invoke-Native { & $py -m pip wheel -v --no-build-isolation --no-deps -w $raw @pipArgs $ext }
  Write-Host ("<== triton-intel ({0:n0} s)" -f $t.Elapsed.TotalSeconds)
  $wheel = (Get-Item "$raw\triton_intel-*.whl").FullName
  New-Item -ItemType Directory -Force $OutDir | Out-Null
  Copy-Item $wheel $OutDir -Force
  $wheel = Join-Path (Resolve-Path $OutDir).Path (Split-Path -Leaf $wheel)
  Remove-Item -Recurse -Force $raw
  if ($Install) {
    Invoke-Native { & $py -m pip install --force-reinstall --no-deps $wheel }
    Invoke-Native { & $py -c @'
import triton_intel as t
assert t.CORE_MISMATCH is None and t.NATIVE_ERROR is None, (t.CORE_MISMATCH, t.NATIVE_ERROR)
print('triton_intel loads:', t.__file__)
'@ }
  }
  Write-Host "triton-intel wheel: $wheel"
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
