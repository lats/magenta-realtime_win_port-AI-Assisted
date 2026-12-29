# SPDX-License-Identifier: Apache-2.0
param([string]$BuildDir = '', [string]$JucePath = '', [string]$SpeexPath = '')
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'use-storage.ps1')
$Root = Split-Path -Parent $PSScriptRoot
if (-not $BuildDir) { $BuildDir = Join-Path $Root 'build' }
foreach ($ProjectPath in @($BuildDir, $JucePath, $SpeexPath)) {
    if ($ProjectPath) {
        & py -3.12 -B (Join-Path $Root 'storage.py') check $ProjectPath
        if ($LASTEXITCODE -ne 0) { throw 'Build and dependency paths must be on D:' }
    }
}
$ArgsList = @('-S', $Root, '-B', $BuildDir, '-G', 'Visual Studio 17 2022', '-A', 'x64')
if ($JucePath) { $ArgsList += "-DMRT_JUCE_PATH=$JucePath" }
if ($SpeexPath) { $ArgsList += "-DMRT_SPEEX_PATH=$SpeexPath" }
cmake @ArgsList
if ($LASTEXITCODE -ne 0) { throw 'CMake configuration failed' }
cmake --build $BuildDir --config Release --parallel
if ($LASTEXITCODE -ne 0) { throw 'Build failed' }
ctest --test-dir $BuildDir -C Release --output-on-failure
if ($LASTEXITCODE -ne 0) { throw 'Tests failed' }
