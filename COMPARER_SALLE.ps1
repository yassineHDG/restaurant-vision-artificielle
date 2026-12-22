# Dining room, real customers: records 5 min of the live dining camera, then runs YOLO and
# Faster R-CNN on exactly the same images (one every 10 s). Count by hand, then:
#   python scripts\dining_ground_truth.py score --dir <folder>\yolo   (and <folder>\frcnn)
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
New-Item -ItemType Directory -Force -Path "logs", "videos\raw\salle" | Out-Null
$Log = Join-Path $Root "logs\comparer_salle.log"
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
Step "Enregistrement de la salle, 5 min" @("scripts\record_live.py", "--seconds", "310", "--entrance=", "--out", "videos\raw\salle")
$video = Get-ChildItem "videos\raw\salle" -Filter "dining-live-*.mp4" | Sort-Object LastWriteTime | Select-Object -Last 1
if (-not $video) { Add-Content $Log "FINI (pas de video)"; Read-Host "Enregistrement impossible. Entree"; exit 1 }
$out = "data\ground_truth\dining\" + $video.BaseName
Step "YOLO" @("scripts\dining_ground_truth.py", "extract", "--video", $video.FullName, "--out", "$out\yolo")
Step "Faster R-CNN" @("scripts\dining_ground_truth.py", "extract", "--video", $video.FullName, "--out", "$out\frcnn", "--model", "models\frcnn_person.pt")
Add-Content $Log "FINI" -Encoding UTF8
Write-Host "`nImages a compter: $out" -ForegroundColor Green
Read-Host "Entree pour fermer"
