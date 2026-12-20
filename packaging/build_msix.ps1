$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

if (-not (Test-Path "dist\FileCleaner\FileCleaner.exe")) {
    throw "Missing dist\FileCleaner\FileCleaner.exe. Run packaging\build_release.ps1 first."
}

Write-Host "==> Generating MSIX visual assets..."
& ".venv\Scripts\python.exe" "scripts\generate_msix_assets.py"
if ($LASTEXITCODE -ne 0) { throw "Asset generation failed" }

$makeappx = Get-Command makeappx.exe -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source
if (-not $makeappx) {
    $makeappx = Get-ChildItem "build\sdk_buildtools\extracted" -Recurse -Filter "makeappx.exe" -ErrorAction SilentlyContinue |
        Where-Object { $_.FullName -like "*\x64\*" } |
        Select-Object -First 1 -ExpandProperty FullName
}
if (-not $makeappx) {
    $makeappx = Get-ChildItem "C:\Program Files (x86)\Windows Kits\10\bin" -Recurse -Filter "makeappx.exe" -ErrorAction SilentlyContinue |
        Where-Object { $_.FullName -like "*\x64\*" } |
        Select-Object -First 1 -ExpandProperty FullName
}
if (-not $makeappx) {
    throw "makeappx.exe not found."
}

Write-Host "==> Staging MSIX directory..."
$staging = "build\msix_staging"
if (Test-Path $staging) { Remove-Item $staging -Recurse -Force }
New-Item -ItemType Directory -Force -Path $staging | Out-Null

Copy-Item "dist\FileCleaner\*" $staging -Recurse -Force
Copy-Item "packaging\AppxManifest.xml" "$staging\AppxManifest.xml" -Force
New-Item -ItemType Directory -Force -Path "$staging\Assets" | Out-Null
Copy-Item "packaging\msix_assets\*" "$staging\Assets\" -Force

$outMsix = "dist\NebulaFileCleanerAI_0.1.0.0_x64.msix"
if (Test-Path $outMsix) { Remove-Item $outMsix -Force }

Write-Host "==> Packing unsigned MSIX with $makeappx ..."
& $makeappx pack /d $staging /p $outMsix /o
if ($LASTEXITCODE -ne 0) { throw "makeappx pack failed with exit code $LASTEXITCODE" }

$item = Get-Item $outMsix
$sizeMb = [math]::Round($item.Length / 1MB, 1)
Write-Host ""
Write-Host "[OK] Built $($item.FullName) ($sizeMb MB)"
Write-Host "Upload this unsigned .msix directly to Microsoft Partner Center (Microsoft re-signs it automatically for free)."
