# Dump bytes after VOP start code (0x00 0x00 0x01 0xB6) for comparison with ffmpeg reference.
# Usage: .\dump_after_vop.ps1 -SourceFile <file.m4v> [-Bytes 64]
#        From build folder: ..\scripts\dump_after_vop.ps1 -SourceFile our1.bin -Bytes 80
#        -InputFile is accepted as alias for -SourceFile
param(
    [Parameter(Mandatory = $false)]
    [Alias('InputFile')]
    [string]$SourceFile = "encoded.bin",
    [Parameter(Mandatory = $false)]
    [int]$Bytes = 64
)

$resolvedPath = $SourceFile
if (-not [System.IO.Path]::IsPathRooted($resolvedPath)) {
    $resolvedPath = Join-Path -Path (Get-Location).Path -ChildPath $resolvedPath
}
if (-not (Test-Path -LiteralPath $resolvedPath)) {
    Write-Error "File not found: $resolvedPath"
    exit 1
}

# PowerShell 7+ dropped -Encoding Byte; use -AsByteStream. PS 5.1 uses -Encoding Byte.
$pathStr = [string]$resolvedPath
try {
    if ($PSVersionTable.PSVersion.Major -ge 6) {
        $fileBytes = Get-Content -LiteralPath $pathStr -AsByteStream
    } else {
        $fileBytes = Get-Content -LiteralPath $pathStr -Encoding Byte
    }
} catch {
    # Fallback: .NET (can fail in some PS hosts due to parameter binding)
    $fileBytes = [System.IO.File]::ReadAllBytes($pathStr)
}
if (-not $fileBytes -or $fileBytes.Length -eq 0) {
    Write-Error "File is empty or could not be read."
    exit 1
}

$found = $false
$maxI = $fileBytes.Length - 4
for ($i = 0; $i -le $maxI; $i++) {
    if ($fileBytes[$i] -eq 0 -and $fileBytes[$i+1] -eq 0 -and $fileBytes[$i+2] -eq 1 -and $fileBytes[$i+3] -eq 0xB6) {
        Write-Host "VOP start code at offset $i"
        $start = $i + 4
        $len = [Math]::Min($Bytes, $fileBytes.Length - $start)
        $slice = $fileBytes[$start..($start + $len - 1)]
        Write-Host ($slice | ForEach-Object { "{0:X2}" -f $_ }) -join " "
        $found = $true
        break
    }
}
if (-not $found) {
    Write-Host "No VOP start code (00 00 01 B6) found in file."
}
