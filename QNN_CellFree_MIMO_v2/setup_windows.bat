@echo off
:: setup_windows.bat
:: ==========================================
:: Double-click this file to install everything
:: Works even if PowerShell execution policy blocks .ps1 files
:: ==========================================

echo.
echo ========================================
echo   QNN Cell-Free MIMO  Windows Setup
echo ========================================
echo.

:: ── Find Python ──────────────────────────────────────────────────────────────
echo [1/3] Finding Python...

where python >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    set PYTHON=python
    goto found_python
)

where py >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    set PYTHON=py
    goto found_python
)

echo ERROR: Python not found in PATH.
echo Download from https://www.python.org/downloads/
echo Make sure to tick "Add Python to PATH" during install.
pause
exit /b 1

:found_python
for /f "tokens=*" %%v in ('%PYTHON% --version 2^>^&1') do echo   Found: %%v

:: ── Bootstrap pip ────────────────────────────────────────────────────────────
echo.
echo [2/3] Checking pip...
%PYTHON% -m pip --version >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo   Bootstrapping pip...
    %PYTHON% -m ensurepip --upgrade
)
%PYTHON% -m pip install --upgrade pip --quiet
echo   pip ready.

:: ── Install packages ─────────────────────────────────────────────────────────
echo.
echo [3/3] Installing packages (may take a few minutes)...
echo.

%PYTHON% -m pip install numpy matplotlib scipy tqdm ^
    qiskit qiskit-aer ^
    pennylane pennylane-qiskit ^
    pytest --quiet

echo.
echo ========================================
echo   Done! Now run:
echo     %PYTHON% main.py
echo     %PYTHON% -m pytest tests\ -v
echo ========================================
echo.
pause
