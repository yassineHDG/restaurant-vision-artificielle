# Fine-tunes our Faster R-CNN on the empty scenes, measures the threshold, compares.
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
New-Item -ItemType Directory -Force -Path "logs" | Out-Null
$Log = Join-Path $Root "logs\affiner_frcnn.log"
$env:PYTHONUNBUFFERED = "1"; $env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUTF8 = "1"
[Console]::OutputEncoding = [Text.Encoding]::UTF8
try {
    Add-Type -Name Power -Namespace RV -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);' -ErrorAction Stop
    [RV.Power]::SetThreadExecutionState([uint32]2147483649) | Out-Null
} catch { }
$Py = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) { Write-Host "Lancez d'abord LANCER.bat" -ForegroundColor Red; Read-Host "Entree"; exit 1 }
Set-Content -Path $Log -Value "Debut $(Get-Date)" -Encoding UTF8
& $Py "scripts\finetune_frcnn.py" 2>&1 | ForEach-Object { Write-Host $_; Add-Content $Log "$_" -Encoding UTF8 }
Add-Content $Log "code $LASTEXITCODE" -Encoding UTF8
Add-Content $Log "FINI" -Encoding UTF8
Write-Host "`nRelancez LANCER.bat pour utiliser le resultat." -ForegroundColor Green
Read-Host "Entree pour fermer"
