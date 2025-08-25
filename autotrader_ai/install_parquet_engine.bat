@echo off
setlocal
cd /d "%~dp0"
if exist "..\.venv\Scripts\activate" (
  call "..\.venv\Scripts\activate"
) else (
  echo [ERROR] venv not found at ..\.venv\Scripts\activate
  exit /b 1
)
pip install --upgrade pip
pip install -U pyarrow
pip show pyarrow
echo [OK] PyArrow installed and ready for Parquet.
