<#
.SYNOPSIS
Build the lit-test drivers (triton-intel-opt, triton-intel-llvm-opt, triton-intel-translate) on Windows.

.DESCRIPTION
Configures and builds extension/tools against the triton-windows core installed in the active venv, with
TRITON_INTEL_BUILD_TOOLS=ON and Proton off. The installed core must be a Pass 2 wheel built with
`build-core-wheel.ps1 -WithTools -Install` so libtriton exports the symbols the lit drivers need.

.PARAMETER LlvmDir
The LLVM the core was built with (default: $env:LLVM_SYSPATH). Its bin\ directory should also carry
FileCheck.exe, not.exe and split-file.exe (LLVM_INSTALL_UTILS=ON) to run lit.

.PARAMETER WorkDir
build-core-wheel.ps1's work directory (default: <repository>\build-windows).

.PARAMETER CoreImportLib
The core's import library (default: <WorkDir>\core\triton.lib, checked against the installed core).

.PARAMETER BuildDir
CMake build directory for the tools and lit tree (default: <WorkDir>\tools).

.PARAMETER Jobs
Parallel compile jobs (default: one per 4 GB of RAM, at most one per logical CPU).

.PARAMETER Help
Show this help.

.EXAMPLE
extension\scripts\windows\build-tools.ps1 -LlvmDir C:\llvm-fallback-typeids
python extension\testing\run_tests.py --suites lit --lit-dir build-windows\tools\lit
#>
param(
  [string]$LlvmDir = $env:LLVM_SYSPATH,
  [string]$WorkDir,
  [string]$CoreImportLib,
  [string]$BuildDir,
  [int]$Jobs = 0,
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
  if (-not $BuildDir) { $BuildDir = Join-Path $WorkDir 'tools' }
  if (-not $LlvmDir) { throw '-LlvmDir (or LLVM_SYSPATH) is required: the LLVM the core was built with' }
  $llvm = (Resolve-Path $LlvmDir).Path -replace '\\', '/'
  $py = (Get-Command python -ErrorAction SilentlyContinue).Source
  if (-not $py) { throw 'no python on PATH: activate the venv with the core installed' }
  $ram = (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB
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
  catch { throw "no triton-windows in ${py}: run build-core-wheel.ps1 -WithTools -Install first" }
  if (-not $CoreImportLib) {
    $CoreImportLib = "$WorkDir\core\triton.lib"
    $built = "$WorkDir\core\libtriton.sha256"
    if (-not (Test-Path $CoreImportLib) -or -not (Test-Path $built)) {
      throw "no core build in $WorkDir\core: run build-core-wheel.ps1 -WithTools -Install first"
    }
    if ((Get-Content $built) -ne $installed[1]) {
      throw "the installed triton-windows $($installed[0]) is not the core built in $WorkDir\core: run build-core-wheel.ps1 -WithTools -Install"
    }
    if (-not (Test-Path "$WorkDir\core\with-tools")) {
      throw "the core in $WorkDir\core was built without tool exports: rerun build-core-wheel.ps1 -WithTools -Install"
    }
  }
  $lib = (Resolve-Path $CoreImportLib).Path -replace '\\', '/'

  foreach ($util in 'FileCheck.exe', 'not.exe', 'split-file.exe') {
    if (-not (Test-Path "$LlvmDir\bin\$util")) {
      Write-Warning "$LlvmDir\bin has no $util (build LLVM with LLVM_INSTALL_UTILS=ON to run lit)"
    }
  }

  Invoke-Native { & $py -m pip install -q 'cmake>=3.24,<4' 'ninja>=1.11.1,!=1.13.0' 'nanobind==2.10.2' lit }
  $env:PATH = "$(Split-Path $py);$env:PATH"  # prefer the venv's cmake and ninja over system ones
  Write-Host "==> triton-intel lit tools against triton-windows $($installed[0]) ($Jobs jobs)"
  $t = [Diagnostics.Stopwatch]::StartNew()
  Invoke-Native { cmake -S $ext -B $BuildDir -G Ninja '-DCMAKE_BUILD_TYPE=Release' `
    '-DTRITON_INTEL_BUILD_TOOLS=ON' '-DTRITON_INTEL_BUILD_PROTON=OFF' `
    "-DPython3_EXECUTABLE=$($py -replace '\\', '/')" "-DLLVM_ROOT=$llvm" `
    "-DTRITON_INTEL_CORE_IMPORT_LIB=$lib" }
  Invoke-Native { cmake --build $BuildDir --target triton-intel-opt triton-intel-llvm-opt triton-intel-translate --parallel $Jobs }
  Write-Host ("<== triton-intel lit tools ({0:n0} s)" -f $t.Elapsed.TotalSeconds)
  $resolved = (Resolve-Path $BuildDir).Path
  Write-Host "tools: $resolved\bin"
  Write-Host "lit:   python extension\testing\run_tests.py --suites lit --lit-dir $resolved\lit"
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
