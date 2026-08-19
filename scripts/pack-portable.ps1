# Assemble a self-contained Windows folder: exe + xvidgpu.dll + VC runtime + ffmpeg.
# Does not wipe build-cuda. Run after an incremental CUDA Release build.
#   powershell -File scripts\pack-portable.ps1

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Build = Join-Path $Root "build-cuda"
$Dist = Join-Path $Root "dist\xvidgpu-portable"
$Zip = Join-Path $Root "dist\xvidgpu-portable.zip"

function Require-File([string]$Path) {
    if (-not (Test-Path $Path)) {
        throw "Missing $Path. Build CUDA first: cmake --build build-cuda"
    }
}

Require-File (Join-Path $Build "xvidgpu.dll")
Require-File (Join-Path $Build "xvidgpuC.exe")
Require-File (Join-Path $Build "xvidgpuGUI.exe")

if (Test-Path $Dist) {
    Remove-Item $Dist -Recurse -Force
}
New-Item -ItemType Directory -Path $Dist -Force | Out-Null

Copy-Item (Join-Path $Build "xvidgpu.dll") $Dist
Copy-Item (Join-Path $Build "xvidgpuC.exe") $Dist
Copy-Item (Join-Path $Build "xvidgpuGUI.exe") $Dist

$crt = @(
    "msvcp140.dll",
    "vcruntime140.dll",
    "vcruntime140_1.dll",
    "vcomp140.dll"
)
foreach ($name in $crt) {
    $src = Join-Path $env:WINDIR "System32\$name"
    if (-not (Test-Path $src)) {
        throw "Missing $src. Install VC++ 2015-2022 x64 redistributable on the build machine."
    }
    Copy-Item $src $Dist
}

$ffHint = $env:FFMPEG_BIN
if (-not $ffHint) { $ffHint = "C:\FFmpeg\bin" }
if (-not (Test-Path (Join-Path $ffHint "ffmpeg.exe"))) {
    throw "ffmpeg.exe not found in $ffHint (set FFMPEG_BIN)"
}

$ffNeed = @(
    "ffmpeg.exe", "ffprobe.exe",
    "avcodec-61.dll", "avdevice-61.dll", "avfilter-10.dll", "avformat-61.dll",
    "avutil-59.dll", "postproc-58.dll", "swresample-5.dll", "swscale-8.dll"
)
foreach ($name in $ffNeed) {
    $src = Join-Path $ffHint $name
    if (-not (Test-Path $src)) {
        throw "Missing $src. Portable pack needs the shared ffmpeg build next to ffmpeg.exe"
    }
    Copy-Item $src $Dist
}

Copy-Item (Join-Path $PSScriptRoot "portable-readme.txt") (Join-Path $Dist "README.txt")

if (Test-Path $Zip) { Remove-Item $Zip -Force }
Compress-Archive -Path $Dist -DestinationPath $Zip -Force

Write-Host ""
Write-Host "Portable pack ready"
Write-Host "  $Dist"
Write-Host "  $Zip"
Get-ChildItem $Dist | Format-Table Name, Length
