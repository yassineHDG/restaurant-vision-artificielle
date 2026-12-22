# One-click: install what is missing, download CrowdHuman + CAVIAR, train the
# project's own Faster R-CNN person detector on the GPU, benchmark it against
# YOLO and enable the YOLO / Faster R-CNN switch on the website.
# Safe to run again: downloads and training resume where they stopped.

$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
New-Item -ItemType Directory -Force -Path (Join-Path $Root "logs") | Out-Null
$Stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$Log = Join-Path $Root "logs\entrainer_faster_rcnn_$Stamp.log"
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
$env:UV_PYTHON_DOWNLOADS = "never"   # Smart App Control blocks uv-managed Python

function Say($text, $color = "Cyan") {
    Write-Host $text -ForegroundColor $color
    Add-Content -Path $Log -Value $text -Encoding UTF8
}

function Run($label, $command) {
    Say ""
    Say "=== $label ===" "Yellow"
    Say "> $command" "DarkGray"
    $tmp = Join-Path $env:TEMP "rv_frcnn_$([guid]::NewGuid().ToString('N')).cmd"
    Set-Content -Path $tmp -Value "@echo off`r`nchcp 65001 >nul`r`ncd /d `"$Root`"`r`n$command 2>&1" -Encoding ASCII
    cmd /c "`"$tmp`"" | ForEach-Object { Write-Host $_; Add-Content -Path $Log -Value $_ -Encoding UTF8 }
    $code = $LASTEXITCODE
    Remove-Item $tmp -ErrorAction SilentlyContinue
    return $code
}

function Fail($text) {
    Say ""
    Say "ECHEC: $text" "Red"
    Say "Journal complet: $Log" "Red"
    Read-Host "Appuyez sur Entree pour fermer"
    exit 1
}

# Keep the PC awake while this window is open (no system setting is changed).
try {
    Add-Type -Name Power -Namespace RV -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);' -ErrorAction Stop
    [RV.Power]::SetThreadExecutionState([uint32]2147483649) | Out-Null
} catch { }

Say "Restaurant Vision - entrainement du second detecteur (Faster R-CNN)" "Green"
Say "Dossier: $Root"
Say "Journal: $Log"

# ------------------------------------------------------------------ 1. Python
$Py = Join-Path $Root ".venv\Scripts\python.exe"
$needInstall = $true
if (Test-Path $Py) {
    $check = & $Py -c "import torch, torchvision, ultralytics; print(torch.cuda.is_available())" 2>$null
    if ($check -match "True") { $needInstall = $false }
}
if ($needInstall) {
    Say "Environnement Python absent ou incomplet: installation (10-20 min la premiere fois)." "Yellow"
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        Say "Installation de uv..."
        winget install --id astral-sh.uv -e --accept-source-agreements --accept-package-agreements | Out-Null
        $env:Path = [Environment]::GetEnvironmentVariable("Path", "User") + ";" + [Environment]::GetEnvironmentVariable("Path", "Machine")
        if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
            powershell -ExecutionPolicy Bypass -c "irm https://astral.sh/uv/install.ps1 | iex"
            $env:Path = "$env:USERPROFILE\.local\bin;" + $env:Path
        }
    }
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) { Fail "uv introuvable. Installez-le: https://docs.astral.sh/uv/" }
    $SysPy = Join-Path $env:LOCALAPPDATA "Programs\Python\Python312\python.exe"
    if (-not (Test-Path $SysPy)) {
        Say "Installation de Python 3.12 (python.org)..."
        winget install --id Python.Python.3.12 -e --scope user --accept-source-agreements --accept-package-agreements | Out-Null
    }
    if (-not (Test-Path $SysPy)) {
        $found = Get-ChildItem "C:\Program Files\Python312\python.exe", "$env:LOCALAPPDATA\Programs\Python\Python31*\python.exe" -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($found) { $SysPy = $found.FullName }
    }
    if (-not (Test-Path $SysPy)) { Fail "Python 3.12 introuvable. Installez-le depuis https://www.python.org/downloads/" }
    $env:UV_PYTHON = $SysPy
    if ((Run "Installation des dependances (uv sync)" "uv sync --inexact --python `"$SysPy`"") -ne 0) { Fail "uv sync a echoue" }
    $check = & $Py -c "import torch; print(torch.cuda.is_available())" 2>$null
    if (-not ($check -match "True")) { Fail "PyTorch ne voit pas le GPU (pilote NVIDIA a jour ?)" }
}
$gpu = & $Py -c "import torch; print(torch.cuda.get_device_name(0))" 2>$null
Say "GPU: $gpu" "Green"

if ((Run "Outils de telechargement" "uv pip install --python `"$Py`" gdown requests pillow") -ne 0) {
    if ((Run "Outils de telechargement (pip)" "`"$Py`" -m pip install gdown requests pillow") -ne 0) { Fail "installation de gdown/requests" }
}

# ------------------------------------------------------------ 2. Disk space
$drive = (Get-Item $Root).PSDrive
$freeGb = [math]::Round($drive.Free / 1GB)
Say "Espace libre sur ${drive}: $freeGb Go"
$crowdDone = Test-Path (Join-Path $Root "data\datasets\crowdhuman\.extracted_CrowdHuman_val.zip")
if (-not $crowdDone -and $freeGb -lt 30) {
    Say "Il faut environ 30 Go libres (CrowdHuman: 11 Go d'archives + 11 Go d'images)." "Red"
    $answer = Read-Host "Continuer quand meme ? (O/N)"
    if ($answer -notmatch "^[oOyY]") { exit 1 }
}

# --------------------------------------------------------------- 3. CAVIAR
$caviar = Join-Path $Root "data\datasets\caviar\raw"
$clips = @(Get-ChildItem $caviar -Filter *.mpg -ErrorAction SilentlyContinue).Count
if ($clips -lt 26) {
    Say "Clips CAVIAR: $clips / 26 (licence et citation: voir scripts\download_caviar.py)." "Yellow"
    if ((Run "Telechargement CAVIAR (26 clips, ~170 Mo)" "`"$Py`" scripts\download_caviar.py --accept-license --all") -ne 0) {
        Say "CAVIAR incomplet: l'entrainement continue avec CrowdHuman seul." "Yellow"
    }
}

# --------------------------------------------------- 4. CrowdHuman dataset
if ((Run "Telechargement + preparation CrowdHuman (reprend si coupe)" "`"$Py`" scripts\prepare_person_dataset.py --delete-zips") -ne 0) {
    Fail "preparation des donnees (relancez ce fichier: le telechargement reprend la ou il s'est arrete)"
}

# ------------------------------------------------------------- 5. Training
Say ""
Say "Entrainement: 12 epoques, environ 20 min chacune sur RTX 3090 (4 h au total)." "Yellow"
Say "Vous pouvez fermer la fenetre: en relancant ce fichier, l'entrainement reprend." "Yellow"
if ((Run "Entrainement Faster R-CNN sur le GPU" "`"$Py`" scripts\train_frcnn.py") -ne 0) {
    Fail "entrainement (relancez ce fichier pour reprendre)"
}
if (-not (Test-Path (Join-Path $Root "models\frcnn_person.pt"))) { Fail "models\frcnn_person.pt n'a pas ete cree" }

# ---------------------------------------------------------- 6. Benchmark
if ((Run "Comparaison YOLO vs Faster R-CNN (clips CAVIAR de test)" "`"$Py`" scripts\compare_detectors.py") -ne 0) {
    Say "La comparaison a echoue, le modele reste utilisable sur le site." "Yellow"
}

# ------------------------------------------------------- 7. Enable on site
$envFile = Join-Path $Root ".env"
if (-not (Test-Path $envFile)) {
    if (Test-Path (Join-Path $Root ".env.example")) { Copy-Item (Join-Path $Root ".env.example") $envFile }
    else { New-Item -ItemType File -Path $envFile | Out-Null }
}
$envText = Get-Content $envFile -Raw -ErrorAction SilentlyContinue
if ($envText -notmatch "(?m)^FRCNN_MODEL_PATH=") {
    Add-Content -Path $envFile -Value "`r`nFRCNN_MODEL_PATH=models/frcnn_person.pt" -Encoding ASCII
}
Run "Tests du detecteur" "`"$Py`" -m pytest -q tests\test_detectors.py" | Out-Null

Say ""
Say "TERMINE." "Green"
$results = Join-Path $Root "RESULTATS_FASTER_RCNN.md"
if (Test-Path $results) { Get-Content $results -Encoding UTF8 | ForEach-Object { Write-Host $_ } }
Say "Lancez LANCER.bat puis choisissez 'Faster R-CNN' en haut du site (bouton Detecteur)." "Green"
Say "Journal: $Log"
Read-Host "Appuyez sur Entree pour fermer"
