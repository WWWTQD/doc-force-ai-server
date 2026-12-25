@echo off
chcp 65001 >nul
title Doc Forge - AI Worker (Native Windows)

echo ========================================================
echo   DOC FORGE - KHOI DONG AI WORKER TRUC TIEP TREN WINDOWS
echo ========================================================
echo.

echo [1/4] Kiem tra va bat DB, Backend, Frontend trong Docker...
docker start pbl4-doc_forge-backend-db-1 pbl4-doc_forge-backend-app-1 docforge-frontend >nul 2>&1
if errorlevel 1 echo   [CANH BAO] Khong bat duoc container Docker. Hay mo Docker Desktop truoc!
if not errorlevel 1 echo   OK: DB, Backend port 8080 va Frontend port 3000 dang chay trong Docker.

echo [2/4] Dung container ai-worker trong Docker (giu nguyen de dung khi can)...
docker stop pbl4-doc_forge-backend-ai-worker-1 >nul 2>&1
echo   OK: Da dung pbl4-doc_forge-backend-ai-worker-1.

echo [3/4] Dong tien trinh real_worker.py cu tren Windows (neu co)...
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -like '*real_worker.py*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }" >nul 2>&1
echo   OK: San sang khoi dong 1 tien trinh duy nhat.

echo [4/4] Khoi dong AI Worker bang .venv truc tiep tren Windows...
echo       Nhan Ctrl+C de dung worker khi khong su dung.
echo.

cd /d C:\Users\imdrx\IdeaProjects\doc-force-ai-server\worker
set BACKEND_URL=http://localhost:8080
set WORKER_SECRET_KEY=worker-secret-local
set WORKER_INSTANCE_ID=ai-worker-win-native
set AI_DEVICE=cpu
set ENABLE_IMAGE_RESTORATION=true
set RESTORATION_CPU_MAX_SIDE=512
set TORCH_NUM_THREADS=8
set TYPO_MAX_WINDOWS=3
set SHARED_STORAGE_ROOT=none
..\.venv\Scripts\python.exe -u real_worker.py
pause
