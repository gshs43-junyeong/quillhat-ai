@echo off
rem Double-click: starts the AI and opens the chat page. Closing this window stops the AI.
cd /d "%~dp0"
title Quillhat
if not exist quillhat.exe (
  echo quillhat.exe is missing. Download Quillhat again.
  pause
  exit /b 1
)
echo Starting Quillhat. To stop, close this window or press Ctrl+C.
echo.
if not defined WIZARD_PORT set WIZARD_PORT=8080
quillhat.exe serve --port %WIZARD_PORT%
if errorlevel 1 pause
