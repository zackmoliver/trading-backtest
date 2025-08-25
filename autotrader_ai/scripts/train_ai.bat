@echo off
setlocal enabledelayedexpansion
rem === change to this folder ===
cd /d "%%~dp0\.."
rem we are now at ...\backtest\autotrader_ai

rem === ensure venv ===
if not exist "..\.venv\Scripts\activate.bat" (
  echo [INFO] creating venv at ..\.venv
  python -m venv ..\.venv
ECHO is on.
