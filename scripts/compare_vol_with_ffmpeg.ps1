# Compare libxvidgpu stream head with FFmpeg reference (VOL + VOP header).
# Usage:
#   1. Create reference (720x400, 25fps): ffmpeg -y -f lavfi -i "color=c=black:s=720x400:r=25" -frames:v 1 -c:v mpeg4 -f m4v ref_ffmpeg.bin 2>$null
#   2. Encode one frame: .\build\encode_demo.exe our_encoded.bin 1
#   3. Run: .\scripts\compare_vol_with_ffmpeg.ps1 our_encoded.bin ref_ffmpeg.bin
# Exit code: 0 if head bytes match, 1 if diff or missing files.

param(
    [string]$OurFile = "encoded.bin",
    [string]$RefFile = "ref_ffmpeg.bin",
    [int]$CompareBytes = 35
)

# Resolve paths relative to current directory so .\build\encoded.bin works from repo root
if (-not [System.IO.Path]::IsPathRooted($OurFile)) {
    $OurFile = Join-Path (Get-Location) $OurFile
}
if (-not [System.IO.Path]::IsPathRooted($RefFile)) {
    $RefFile = Join-Path (Get-Location) $RefFile
}

if (-not (Test-Path $OurFile)) {
    Write-Host "Our file not found: $OurFile"
    Write-Host "Encode first: .\build\encode_demo.exe encoded.bin 1  (from build dir)"
    exit 1
}
$our = [System.IO.File]::ReadAllBytes($OurFile)
$ourLen = [Math]::Min($CompareBytes, $our.Length)
Write-Host "=== Our stream (first $ourLen bytes) ==="
$hex = ($our[0..($ourLen-1)] | ForEach-Object { $_.ToString("X2") }) -join " "
Write-Host $hex
if ($our.Length -ge 16) {
    $b14 = $our[14]
    $bit112 = ($b14 -shr 7) -band 1
    $bit113 = ($b14 -shr 6) -band 1
    Write-Host "Byte 14 = 0x$($b14.ToString('X2')) -> bit112=$bit112 bit113=$bit113 (ffmpeg expects marker at 113 -> bit113=1)"
}

# If ref not found, try build\ (user often runs ffmpeg from build and our file is build\our1.bin)
if (-not (Test-Path $RefFile)) {
    $buildRef = Join-Path (Get-Location) "build" ([System.IO.Path]::GetFileName($RefFile))
    if (Test-Path $buildRef) { $RefFile = $buildRef }
}
if (-not (Test-Path $RefFile)) {
    Write-Host ""
    Write-Host "No reference file. Create with:"
    Write-Host "  ffmpeg -y -f lavfi -i `"color=c=black:s=720x400:r=25`" -frames:v 1 -c:v mpeg4 -f m4v $RefFile 2>`$null"
    exit 1
}

$ref = [System.IO.File]::ReadAllBytes($RefFile)
$refLen = [Math]::Min($CompareBytes, $ref.Length)
Write-Host ""
Write-Host "=== FFmpeg reference (first $refLen bytes) ==="
$hexRef = ($ref[0..($refLen-1)] | ForEach-Object { $_.ToString("X2") }) -join " "
Write-Host $hexRef
if ($ref.Length -ge 16) {
    $b14r = $ref[14]
    $bit113r = ($b14r -shr 6) -band 1
    Write-Host "Byte 14 = 0x$($b14r.ToString('X2')) -> bit113=$bit113r"
}

$cmpLen = [Math]::Min($CompareBytes, [Math]::Min($ourLen, $refLen))
$firstDiff = -1
for ($i = 0; $i -lt $cmpLen; $i++) {
    if ($our[$i] -ne $ref[$i]) {
        $firstDiff = $i
        break
    }
}
if ($firstDiff -ge 0) {
    Write-Host ""
    Write-Host "FIRST DIFFERENCE at byte $firstDiff : our=0x$($our[$firstDiff].ToString('X2')) ref=0x$($ref[$firstDiff].ToString('X2'))"
    Write-Host "  (VOL ends ~byte 23; VOP start code 00 00 01 B6 at byte 23; adjust VOL padding or VOP header to match ref.)"
    exit 1
}
if ($ourLen -lt $CompareBytes -or $refLen -lt $CompareBytes) {
    Write-Host ""
    Write-Host "First $cmpLen bytes match (requested $CompareBytes; one file shorter)."
} else {
    Write-Host ""
    Write-Host "First $CompareBytes bytes match (VOL + VOP header)."
}
exit 0
