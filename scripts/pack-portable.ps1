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

$version = (Get-Item -LiteralPath (Join-Path $Build "xvidgpu.dll")).VersionInfo.ProductVersion
$readme = Join-Path $PSScriptRoot "portable-readme.txt"
if (-not $version -or -not (Get-Content -LiteralPath $readme -Encoding UTF8 -TotalCount 1).StartsWith("xvidgpu $version ")) {
    throw "Update portable-readme.txt to match the DLL version ($version)"
}
foreach ($exe in "xvidgpuC.exe", "xvidgpuGUI.exe") {
    if ((Get-Item -LiteralPath (Join-Path $Build $exe)).VersionInfo.ProductVersion -ne $version) {
        throw "$exe does not match xvidgpu.dll $version"
    }
}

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

Copy-Item -LiteralPath $readme -Destination (Join-Path $Dist "README.txt")
$docFiles = @(
    "LICENSE", "THIRD_PARTY_NOTICES.md", "LICENSES\LGPL-2.1.txt",
    "docs\SPEC.md", "docs\API.md", "docs\ARCHITECTURE.md", "docs\BUILD.md",
    "docs\FORMAT.md", "docs\PORTABLE.md", "docs\STATUS.md", "docs\TESTING.md",
    "docs\BITSTREAM_LAYOUT.md", "docs\ffmpeg_vol_positions.md",
    "CONTEXT.md", "include\xvidgpu.h"
)
foreach ($file in $docFiles) {
    $dest = Join-Path $Dist $file
    New-Item -ItemType Directory -Path (Split-Path -Parent $dest) -Force | Out-Null
    Copy-Item -LiteralPath (Join-Path $Root $file) -Destination $dest
}
Copy-Item -LiteralPath (Join-Path $Root "docs\adr") -Destination (Join-Path $Dist "docs\adr") -Recurse
$ffLicense = Join-Path (Split-Path -Parent $ffHint) "LICENSE.txt"
Require-File $ffLicense
Copy-Item -LiteralPath $ffLicense -Destination (Join-Path $Dist "LICENSES\FFmpeg.txt")
$ffBuild = & (Join-Path $Dist "ffmpeg.exe") -version
if ($LASTEXITCODE -ne 0) { throw "Cannot run bundled ffmpeg" }
$ffBuild | Set-Content -Encoding UTF8 -LiteralPath (Join-Path $Dist "LICENSES\FFmpeg-build.txt")
$reported = & (Join-Path $Dist "xvidgpuC.exe") --version
if ($LASTEXITCODE -ne 0 -or $reported -ne "xvidgpuC $version") { throw "CLI version mismatch" }

if (Test-Path $Zip) { Remove-Item $Zip -Force }
Compress-Archive -LiteralPath $Dist -DestinationPath $Zip -Force
$hash = (Get-FileHash -LiteralPath $Zip -Algorithm SHA256).Hash.ToLowerInvariant()
"$hash  xvidgpu-portable.zip" | Set-Content -LiteralPath "$Zip.sha256" -Encoding ASCII

Write-Host ""
Write-Host "Portable pack ready"
Write-Host "  $Dist"
Write-Host "  $Zip"
Write-Host "  $Zip.sha256"
Get-ChildItem $Dist | Format-Table Name, Length
