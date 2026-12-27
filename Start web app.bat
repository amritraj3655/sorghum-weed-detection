@echo off
title Sorghum weed detection
cd /d "%~dp0"
if not exist C:\weed\env\Scripts\python.exe (echo Python environment C:\weed\env not found. & pause & exit /b 1)
echo Starting, please wait...
start "" /min powershell -NoProfile -WindowStyle Hidden -Command "for($i=0;$i -lt 60;$i++){try{$null=Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8000/info;Start-Process http://127.0.0.1:8000;break}catch{Start-Sleep 1}}"
C:\weed\env\Scripts\python.exe webapp\app.py
pause
