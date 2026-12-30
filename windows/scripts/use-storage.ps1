# SPDX-License-Identifier: Apache-2.0
# Dot-source for command-line downloads, builds and manual worker tests.
# The standalone and managed VST3 worker read mrt-storage.ini directly.
$MrtStorageScript = Join-Path (Split-Path -Parent $PSScriptRoot) 'storage.py'
$MrtStorageJson = & py -3.12 -B $MrtStorageScript env
if ($LASTEXITCODE -ne 0) { throw 'D: project storage setup failed' }
$MrtStorageValues = $MrtStorageJson | ConvertFrom-Json
foreach ($Entry in $MrtStorageValues.PSObject.Properties) {
    [Environment]::SetEnvironmentVariable($Entry.Name, [string]$Entry.Value, 'Process')
}
$MrtDataRoot = $env:MRT_DATA_ROOT
$Assets = Join-Path $MrtDataRoot 'assets'
$MRT3Assets = Join-Path $MrtDataRoot 'mrt3'
$MRT3 = $MRT3Assets
$Style = Join-Path $MrtDataRoot 'musiccoca'
$Py = Join-Path (Split-Path -Parent $PSScriptRoot) '.venv\Scripts\python.exe'
# Optional environment overrides for tools launched from this shell.
$env:MRT_WINDOWS_DIR = Split-Path -Parent $PSScriptRoot
$env:MRT_PYTHON = $Py
Write-Host "Magenta project storage: $MrtDataRoot"
