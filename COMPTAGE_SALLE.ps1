# Per-table counting error in the dining room:
#   1. records 6 min of the dining live stream if no recording exists
#   2. extracts 30 images (one every 10 s) + what the system counted
#   3. opens comptage.html: you type the real number of customers per table
#   4. computes the error (RESULTATS_COMPTAGE.md)

$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$Py = Join-Path $Root ".venv\Scripts\python.exe"
function Say($t, $c = "Cyan") { Write-Host $t -ForegroundColor $c }
function Fail($t) { Say "ECHEC: $t" "Red"; Read-Host "Entree pour fermer"; exit 1 }
if (-not (Test-Path $Py)) { Fail "environnement Python absent: lancez d'abord LANCER.bat une fois" }

$raw = Join-Path $Root "videos\raw"
$video = Get-ChildItem $raw -Filter "dining-live-*.mp4" -ErrorAction SilentlyContinue | Sort-Object LastWriteTime | Select-Object -Last 1
if (-not $video) {
    Say "Aucun enregistrement de la salle: enregistrement de 6 minutes du live..." "Yellow"
    & $Py scripts\record_live.py --seconds 360
    $video = Get-ChildItem $raw -Filter "dining-live-*.mp4" -ErrorAction SilentlyContinue | Sort-Object LastWriteTime | Select-Object -Last 1
    if (-not $video) { Fail "enregistrement impossible (live hors ligne ?)" }
}
$out = Join-Path $Root ("data\ground_truth\dining\" + $video.BaseName)
if (-not (Test-Path (Join-Path $out "predictions.csv"))) {
    Say "Extraction de 30 images de $($video.Name)..." "Yellow"
    & $Py scripts\dining_ground_truth.py extract --video "$($video.FullName)" --out "$out"
    if ($LASTEXITCODE -ne 0) { Fail "extraction" }
}
$sheet = Join-Path $out "comptage.csv"
if (-not (Test-Path $sheet)) {
    Start-Process (Join-Path $out "comptage.html")
    Say ""
    Say "La page de comptage est ouverte dans le navigateur." "Green"
    Say "Pour chaque image, tapez le nombre de CLIENTS a chaque table (pas le staff),"
    Say "puis cliquez 'Telecharger comptage.csv'. Vos saisies sont gardees si vous fermez la page."
    Read-Host "Quand le fichier est telecharge, appuyez sur Entree"
    $dl = Get-ChildItem (Join-Path $env:USERPROFILE "Downloads") -Filter "comptage*.csv" -ErrorAction SilentlyContinue | Sort-Object LastWriteTime | Select-Object -Last 1
    if (-not $dl) { Fail "comptage.csv introuvable dans Telechargements: copiez-le dans $out et relancez" }
    Copy-Item $dl.FullName $sheet
}
& $Py scripts\dining_ground_truth.py score --dir "$out"
if ($LASTEXITCODE -ne 0) { Fail "calcul (des lignes incompletes ?)" }
Say ""
Say "Resultats: $out\RESULTATS_COMPTAGE.md (et data\benchmarks\dining-count-latest.json)" "Green"
Say "Envoyez RESULTATS_COMPTAGE.md a Claude pour le rapport final."
Read-Host "Entree pour fermer"
