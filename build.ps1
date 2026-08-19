# Build libxvidgpu on Windows. Requires CMake and Visual Studio (C++ workload).
# With CUDA: uses Ninja generator to avoid VS CUDA integration CudaToolkitDir bug.
# Always run from project root: cd C:\Scripts\Project\Active\libxvidgpu; .\build.ps1
# (Do not run "cmake --build ." from build\ without VS env — may fail with "cstdint: No such file".)
# Install: winget install Kitware.CMake
#          winget install Microsoft.VisualStudio.2022.BuildTools --override "--add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"

$ErrorActionPreference = "Stop"
$ProjectRoot = $PSScriptRoot
$BuildDir = Join-Path $ProjectRoot "build"

# Find cmake
$cmake = $null
if (Get-Command cmake -ErrorAction SilentlyContinue) {
    $cmake = "cmake"
} elseif (Test-Path "C:\Program Files\CMake\bin\cmake.exe") {
    $cmake = "C:\Program Files\CMake\bin\cmake.exe"
} elseif (Test-Path "${env:ProgramFiles(x86)}\CMake\bin\cmake.exe") {
    $cmake = "${env:ProgramFiles(x86)}\CMake\bin\cmake.exe"
}

if (-not $cmake) {
    Write-Host "CMake not found. Install: winget install Kitware.CMake" -ForegroundColor Yellow
    exit 1
}

# Refresh PATH so we see Ninja/CMake installed in this session (e.g. after winget)
$env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")

# With CUDA we use Ninja so CMake calls nvcc directly (avoids VS "CudaToolkitDir '' does not exist")
$UseNinja = $false
$CudaRoot = $null
foreach ($v in @("v13.3", "v13.1", "v12.9", "v12.8", "v12.6")) {
    $p = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\$v"
    if (Test-Path "$p\bin\nvcc.exe") { $CudaRoot = $p; $UseNinja = $true; break }
}
if ($env:CUDA_PATH -and (Test-Path "$env:CUDA_PATH\bin\nvcc.exe")) {
    $CudaRoot = $env:CUDA_PATH
    $UseNinja = $true
}

$Generator = $null
$Arch = $null
$ExtraArgs = @()

$ninja = $null
if (Get-Command ninja -ErrorAction SilentlyContinue) { $ninja = "ninja" }
elseif (Test-Path "C:\Program Files\CMake\bin\ninja.exe") { $ninja = "C:\Program Files\CMake\bin\ninja.exe" }

if ($UseNinja) {
    if ($ninja) {
        $Generator = "Ninja"
        $ExtraArgs = @("-DCMAKE_BUILD_TYPE=Release")
        if ($CudaRoot) { $ExtraArgs += "-DCUDAToolkit_ROOT=$CudaRoot" }
        Write-Host "Using Ninja + CUDA (avoids VS CudaToolkitDir issue)" -ForegroundColor Cyan
    } else {
        Write-Host "CUDA found but Ninja is required for CUDA build (VS generator has CudaToolkitDir bug)." -ForegroundColor Yellow
        Write-Host "  Install Ninja: winget install Ninja-build.Ninja" -ForegroundColor Cyan
        Write-Host "  Then run .\build.ps1 again." -ForegroundColor Yellow
        exit 1
    }
}

if (-not $Generator) {
    $Arch = "-A x64"
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $version = & $vswhere -latest -property catalog_productLineVersion 2>$null
        if ($version -match "17") { $Generator = "Visual Studio 17 2022" }
        elseif ($version -match "16") { $Generator = "Visual Studio 16 2019" }
    }
    if (-not $Generator) { $Generator = "Visual Studio 17 2022" }
    $ExtraArgs = @("-DCMAKE_BUILD_TYPE=Release")
}

if (-not (Test-Path $BuildDir)) {
    New-Item -ItemType Directory -Path $BuildDir | Out-Null
}
$cacheFile = Join-Path $BuildDir "CMakeCache.txt"
$cacheDir = Join-Path $BuildDir "CMakeFiles"
if (Test-Path $cacheFile) {
    Remove-Item $cacheFile -Force
    if (Test-Path $cacheDir) { Remove-Item $cacheDir -Recurse -Force }
}
# Force full rebuild of xvidgpu library (avoids stale .obj when encoder/syntax change)
$xvidgpuDir = Join-Path $BuildDir "CMakeFiles\xvidgpu.dir"
if (Test-Path $xvidgpuDir) { Remove-Item $xvidgpuDir -Recurse -Force }

# With Ninja we must run in VS environment so cl.exe is found
$vcvars = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if (-not (Test-Path $vcvars)) {
    $vcvars = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
}

function Run-CMake {
    $args = @($ProjectRoot, "-G", $Generator) + $ExtraArgs
    if ($Arch) { $args += $Arch }
    Write-Host "Configuring: $cmake $args"
    & $cmake @args
}

function Run-Build {
    if ($Generator -eq "Ninja") {
        & $cmake --build .
    } else {
        & $cmake --build . --config Release
    }
}

Push-Location $BuildDir
try {
    if ($Generator -eq "Ninja" -and (Test-Path $vcvars)) {
        $toolkitArg = if ($CudaRoot) { " -DCUDAToolkit_ROOT=`"$CudaRoot`"" } else { "" }
        $cmd = "call `"$vcvars`" && `"$cmake`" -G Ninja -DCMAKE_BUILD_TYPE=Release$toolkitArg `"$ProjectRoot`" && `"$cmake`" --build ."
        Write-Host "Configuring and building in VS environment (Ninja)..." -ForegroundColor Cyan
        cmd /c $cmd
        $exitCode = $LASTEXITCODE
    } else {
        Run-CMake
        $exitCode = $LASTEXITCODE
        if ($exitCode -eq 0) {
            Run-Build
            $exitCode = $LASTEXITCODE
        }
    }
    if ($exitCode -ne 0) {
        Write-Host ""
        if ($UseNinja -and -not (Get-Command ninja -ErrorAction SilentlyContinue)) {
            Write-Host "Ninja not found. Install: winget install Ninja-build.Ninja" -ForegroundColor Yellow
        }
        Write-Host "If the error is about missing compiler:" -ForegroundColor Yellow
        Write-Host '  winget install Microsoft.VisualStudio.2022.BuildTools --override "--add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"' -ForegroundColor Cyan
        exit $exitCode
    }
    Write-Host ""
    Write-Host "Build done. Running tests..." -ForegroundColor Green
    & $cmake --build . --target test
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Tests reported failures (exit code $LASTEXITCODE)." -ForegroundColor Yellow
    }
} finally {
    Pop-Location
}
