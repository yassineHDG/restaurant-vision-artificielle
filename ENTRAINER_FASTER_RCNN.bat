@echo off
rem Double-click: installs, downloads the data, trains Faster R-CNN, compares with YOLO.
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0ENTRAINER_FASTER_RCNN.ps1"
