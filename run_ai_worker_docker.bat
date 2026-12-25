@echo off
chcp 65001 >nul
title Doc Forge - Bat lai AI Worker trong Docker

echo ========================================================
echo   DOC FORGE - CHUYEN AI WORKER VE CHAY TRONG DOCKER
echo ========================================================
echo.

echo [1/2] Dung AI Worker dang chay tren Windows (neu co)...
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -like '*real_worker.py*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }" >nul 2>&1
echo   OK: Da dung tien trinh Windows real_worker.py.

echo [2/2] Bat lai DB, Backend, Frontend va AI Worker trong Docker...
docker start pbl4-doc_forge-backend-db-1 pbl4-doc_forge-backend-app-1 docforge-frontend pbl4-doc_forge-backend-ai-worker-1
echo.
docker ps --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}"
echo.
pause
