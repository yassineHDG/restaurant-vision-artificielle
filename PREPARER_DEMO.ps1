# Fills the history charts with 14 simulated days (marked as simulated) so the
# dashboard has hourly/daily curves, peaks and table rotation for the demo.
# Run RETIRER_DONNEES_DEMO.bat to remove them.

$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$Py = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) { Write-Host "Lancez d'abord LANCER.bat une fois." -ForegroundColor Red; Read-Host "Entree"; exit 1 }
if ($args -contains "--remove") { & $Py scripts\seed_history.py --remove } else { & $Py scripts\seed_history.py --days 14 }
Write-Host ""
Write-Host "Termine. Rechargez le site (section Historique, periode 7 jours)." -ForegroundColor Green
Read-Host "Entree pour fermer"
