@echo off
title AI Cheque Signature Verification Launcher
echo ==================================================
echo AI-Based Cheque Signature Verification System
echo ==================================================
echo.
echo [1/2] Starting FastAPI Backend API on http://127.0.0.1:8000 ...
start "Signature Verification Backend" cmd /k "python -m uvicorn app:app --port 8000 --host 127.0.0.1"

timeout /t 3 >nul

echo [2/2] Starting React Frontend UI on http://127.0.0.1:5173 ...
start "Signature Verification Frontend" cmd /k "cd frontend && npm run dev -- --port 5173"

echo.
echo ==================================================
echo BOTH SERVERS STARTED SUCCESSFULLY!
echo ==================================================
echo Frontend URL : http://127.0.0.1:5173
echo Backend API  : http://127.0.0.1:8000
echo.
echo Opening browser...
start http://127.0.0.1:5173
pause
