# Records the terrace live (empty at night), then builds the empty-scene dataset.
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
New-Item -ItemType Directory -Force -Path "logs", "videos\raw\nuit", "videos\raw\nuit_test" | Out-Null
$Log = Join-Path $Root "logs\scenes_vides.log"
$env:PYTHONUNBUFFERED = "1"; $env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUTF8 = "1"
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$Py = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) { Write-Host "Lancez d'abord LANCER.bat" -ForegroundColor Red; Read-Host "Entree"; exit 1 }
Set-Content -Path $Log -Value "Debut $(Get-Date)" -Encoding UTF8
function Step($label, $list) {
    Write-Host "`n=== $label ===" -ForegroundColor Yellow
    Add-Content $Log "=== $label ===" -Encoding UTF8
    & $Py @list 2>&1 | ForEach-Object { Write-Host $_; Add-Content $Log "$_" -Encoding UTF8 }
    Add-Content $Log "code $LASTEXITCODE" -Encoding UTF8
}
function Clips($folder) { @(Get-ChildItem $folder -Filter "dining-live-*.mp4" -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName }) }
if ((Clips "videos\raw\nuit").Count -eq 0) {
    Step "Enregistrement de la terrasse, 6 min" @("scripts\record_live.py", "--seconds", "360", "--entrance=", "--out", "videos\raw\nuit")
}
if ((Clips "videos\raw\nuit_test").Count -eq 0) {
    Write-Host "Pause de 3 min avant l'enregistrement de test..."
    Start-Sleep -Seconds 180
    Step "Enregistrement de test, 90 s" @("scripts\record_live.py", "--seconds", "90", "--entrance=", "--out", "videos\raw\nuit_test")
}
$long = @(Clips "videos\raw\nuit") + @(Get-ChildItem "videos\raw" -Filter "dining-live-*-full.mp4" | ForEach-Object { $_.FullName })
$test = @(Clips "videos\raw\nuit_test") + @(Get-ChildItem "videos\raw" -Filter "dining-live-*.mp4" | Where-Object { $_.Name -notlike "*-full.mp4" } | ForEach-Object { $_.FullName })
Step "Preparation des images" (@("scripts\prepare_empty_scenes.py", "--long") + $long + @("--test") + $test)
Add-Content $Log "FINI" -Encoding UTF8
Write-Host "`nVerifiez les planches dans data\datasets\empty_scenes, puis lancez AFFINER_FASTER_RCNN.bat" -ForegroundColor Green
Read-Host "Entree pour fermer"
