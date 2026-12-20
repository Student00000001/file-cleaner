$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

Write-Host "==> Checking required model files..."
if (-not (Test-Path "models\dinov2_vits14.onnx")) {
    Write-Host "Exporting DINOv2-small to ONNX..."
    & ".venv\Scripts\python.exe" "scripts\export_dinov2_onnx.py"
}
if (-not (Test-Path "models\face_landmarker.task")) {
    throw "Missing models\face_landmarker.task. Run '.venv\Scripts\file-cleaner.exe setup' first."
}

Write-Host "==> Cleaning previous dist/build..."
if (Test-Path "build\file_cleaner") { Remove-Item "build\file_cleaner" -Recurse -Force }
if (Test-Path "dist\FileCleaner") { Remove-Item "dist\FileCleaner" -Recurse -Force }
if (Test-Path "dist\FileCleaner-Setup.exe") { Remove-Item "dist\FileCleaner-Setup.exe" -Force }

Write-Host "==> Running PyInstaller (--onedir, --windowed, NO torch/timm)..."
& ".venv\Scripts\pyinstaller.exe" --noconfirm --clean "packaging\file_cleaner.spec"
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed with exit code $LASTEXITCODE" }

$isccCandidates = @(
    "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe",
    "C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
    "C:\Program Files\Inno Setup 6\ISCC.exe"
)
$iscc = $isccCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $iscc) {
    throw "Inno Setup 6 (ISCC.exe) not found. Install via: winget install JRSoftware.InnoSetup"
}

Write-Host "==> Compiling FileCleaner-Setup.exe with Inno Setup ($iscc)..."
& $iscc "packaging\installer.iss"
if ($LASTEXITCODE -ne 0) { throw "Inno Setup failed with exit code $LASTEXITCODE" }

$setupFile = Get-Item "dist\FileCleaner-Setup.exe"
$sizeMb = [math]::Round($setupFile.Length / 1MB, 1)
Write-Host ""
Write-Host "[OK] Built $($setupFile.FullName) ($sizeMb MB)"
