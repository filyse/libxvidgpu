# Run in a scratch directory. Keep the 48 I/P references for inspection.
param([string]$Bin = (Join-Path (Split-Path -Parent $PSScriptRoot) "build-cuda"))
$ErrorActionPreference = "Stop"
$exe = (Resolve-Path -LiteralPath (Join-Path $Bin "xvidgpuC.exe")).Path
$path = Join-Path (Get-Location).Path ("recon-" + [guid]::NewGuid().ToString("N"))
$test = New-Item -ItemType Directory -Path $path
$dump = $env:XVIDGPU_DUMP_RECON
$stats = $env:XVIDGPU_STATS
$disable = $env:XVIDGPU_NO_4MV
Push-Location -LiteralPath $test.FullName
try {
    $env:XVIDGPU_DUMP_RECON = "ref"
    $env:XVIDGPU_STATS = "1"
    $env:XVIDGPU_NO_4MV = $null
    $count = 48
    & ffmpeg -nostdin -v error -f lavfi -i "testsrc2=size=720x400:rate=25" -frames:v $count -pix_fmt yuv420p input.yuv
    if ($LASTEXITCODE) { throw "Could not make the test input" }
    & $exe -i input.yuv -o encoded.m4v --output-res 720x400 --fps 25 --frames $count --gop-len 32 --bframes 0 --motion-quality --cbr 750 *> run.log
    if ($LASTEXITCODE) { throw "Encode failed in $path" }
    & ffmpeg -nostdin -v error -xerror -idct xvid -i encoded.m4v -pix_fmt yuv420p -f rawvideo decoded.yuv
    if ($LASTEXITCODE) { throw "Decode failed in $path" }
    $file = [IO.File]::Create((Join-Path $path "reference.yuv"))
    try {
        for ($i = 0; $i -lt $count; ++$i) {
            $buf = [IO.File]::ReadAllBytes((Join-Path $path "ref.$i.yuv"))
            if ($buf.Length -ne 432000) { throw "Invalid frame $i" }
            $file.Write($buf, 0, $buf.Length)
        }
    } finally { $file.Dispose() }
    if ((Get-FileHash -LiteralPath "decoded.yuv").Hash -ne (Get-FileHash -LiteralPath "reference.yuv").Hash) {
        throw "Reconstruction mismatch in $path"
    }
    $four = (Select-String -LiteralPath "run.log" -Pattern "^INTER4V=([0-9]+)" |
        ForEach-Object { [int]$_.Matches[0].Groups[1].Value } | Measure-Object -Sum).Sum
    Write-Output "$count I/P pictures matched. INTER4V macroblocks $four. Files in $path"
} finally {
    Pop-Location
    $env:XVIDGPU_DUMP_RECON = $dump
    $env:XVIDGPU_STATS = $stats
    $env:XVIDGPU_NO_4MV = $disable
}
