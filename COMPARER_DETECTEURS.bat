@echo off
rem Compares YOLO and Faster R-CNN on the CAVIAR test clips (no training).
cd /d "%~dp0"
if not exist logs mkdir logs
set PYTHONUTF8=1
set PYTHONUNBUFFERED=1
echo Comparaison en cours (quelques minutes)... Journal: logs\comparaison.log
".venv\Scripts\python.exe" scripts\compare_detectors.py > logs\comparaison.log 2>&1
if errorlevel 1 (echo ECHEC: voir logs\comparaison.log) else (echo TERMINE: RESULTATS_FASTER_RCNN.md)
pause
