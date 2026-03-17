# setup_windows.ps1
# ==========================================
# Run this ONCE to install everything needed
# Right-click → "Run with PowerShell"
# OR open PowerShell and run:
#   Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
#   .\setup_windows.ps1
# ==========================================

Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  QNN Cell-Free MIMO  —  Windows Setup  " -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# ── Step 1: Find Python ───────────────────────────────────────────────────────
Write-Host "[1/4] Finding Python..." -ForegroundColor Yellow

$pythonCmds = @("python", "python3", "py")
$python = $null

foreach ($cmd in $pythonCmds) {
    try {
        $ver = & $cmd --version 2>&1
        if ($LASTEXITCODE -eq 0) {
            $python = $cmd
            Write-Host "  Found: $cmd  →  $ver" -ForegroundColor Green
            break
        }
    } catch {}
}

if (-not $python) {
    Write-Host "  ERROR: Python not found!" -ForegroundColor Red
    Write-Host "  Download from: https://www.python.org/downloads/" -ForegroundColor Red
    Write-Host "  Make sure to tick 'Add Python to PATH' during install." -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit 1
}

# ── Step 2: Find / bootstrap pip ─────────────────────────────────────────────
Write-Host ""
Write-Host "[2/4] Checking pip..." -ForegroundColor Yellow

# Try python -m pip first (always works even if 'pip' isn't in PATH)
$pipCheck = & $python -m pip --version 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "  pip not found, bootstrapping via ensurepip..." -ForegroundColor Yellow
    & $python -m ensurepip --upgrade
    & $python -m pip install --upgrade pip
}

$pipVer = & $python -m pip --version 2>&1
Write-Host "  $pipVer" -ForegroundColor Green

# ── Step 3: Install packages ─────────────────────────────────────────────────
Write-Host ""
Write-Host "[3/4] Installing packages (this may take a few minutes)..." -ForegroundColor Yellow

$packages = @(
    "numpy",
    "matplotlib",
    "scipy",
    "tqdm",
    "qiskit",
    "qiskit-aer",
    "pennylane",
    "pennylane-qiskit",
    "pytest"
)

foreach ($pkg in $packages) {
    Write-Host "  Installing $pkg ..." -ForegroundColor Gray
    & $python -m pip install $pkg --quiet
    if ($LASTEXITCODE -eq 0) {
        Write-Host "    OK  $pkg" -ForegroundColor Green
    } else {
        Write-Host "    FAILED  $pkg" -ForegroundColor Red
    }
}

# ── Step 4: Verify ───────────────────────────────────────────────────────────
Write-Host ""
Write-Host "[4/4] Verifying imports..." -ForegroundColor Yellow

$checks = @(
    "import numpy; print('numpy', numpy.__version__)",
    "import matplotlib; print('matplotlib', matplotlib.__version__)",
    "import qiskit; print('qiskit', qiskit.__version__)",
    "from qiskit_aer import AerSimulator; print('qiskit-aer  OK')",
    "import pennylane as qml; print('pennylane', qml.__version__)",
    "import tqdm; print('tqdm  OK')"
)

$all_ok = $true
foreach ($check in $checks) {
    $result = & $python -c $check 2>&1
    if ($LASTEXITCODE -eq 0) {
        Write-Host "  OK   $result" -ForegroundColor Green
    } else {
        Write-Host "  FAIL $check" -ForegroundColor Red
        $all_ok = $false
    }
}

Write-Host ""
if ($all_ok) {
    Write-Host "========================================" -ForegroundColor Cyan
    Write-Host "  Setup complete!  Run the project:" -ForegroundColor Cyan
    Write-Host "    $python main.py" -ForegroundColor White
    Write-Host "    $python -m pytest tests\ -v" -ForegroundColor White
    Write-Host "========================================" -ForegroundColor Cyan
} else {
    Write-Host "Some packages failed. Try manually:" -ForegroundColor Red
    Write-Host "  $python -m pip install qiskit qiskit-aer pennylane pennylane-qiskit" -ForegroundColor Yellow
}

Write-Host ""
Read-Host "Press Enter to close"
