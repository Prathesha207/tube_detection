[CmdletBinding()]
param(
    [switch]$Clean
)

# ==============================================================================
# Vision Monitor - Windows Environment Setup Script
# Configures Python virtual environment, dependencies, CUDA PyTorch,
# tube inference dependencies, and Node.js frontend packages without errors.
# ==============================================================================
$ErrorActionPreference = 'Continue'

Write-Host "=======================================================" -ForegroundColor Cyan
Write-Host "       Vision Monitor - Automated Setup (Windows)      " -ForegroundColor Cyan
Write-Host "=======================================================" -ForegroundColor Cyan
Write-Host ""

# Determine directories
$BackendDir = if ($MyInvocation.MyCommand.Path) {
    Split-Path -Parent $MyInvocation.MyCommand.Path
} else {
    Get-Location
}
$ProjectRoot = Split-Path -Parent $BackendDir
$FrontendDir = Join-Path $ProjectRoot 'frontend'
if (-not (Test-Path (Join-Path $FrontendDir 'package.json'))) {
    throw "Frontend directory with package.json not found at $FrontendDir."
}

Write-Host "[SETUP] Backend Directory : $BackendDir"
Write-Host "[SETUP] Frontend Directory: $FrontendDir"
Write-Host ""

# ------------------------------------------------------------------------------
# 1. Locate and Validate Python (>= 3.10)
# ------------------------------------------------------------------------------
Write-Host "[1/7] Validating Python installation..." -ForegroundColor Yellow

function Find-ValidPython {
    $candidates = @('python', 'py', 'python3')
    foreach ($cmdName in $candidates) {
        $cmd = Get-Command $cmdName -ErrorAction SilentlyContinue
        if ($cmd) {
            $verOut = & $cmd.Source -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')" 2>$null
            if ($LASTEXITCODE -eq 0 -and $verOut -match '^(\d+)\.(\d+)') {
                $major = [int]$matches[1]
                $minor = [int]$matches[2]
                if ($major -eq 3 -and $minor -ge 10) {
                    return $cmd.Source
                }
            }
        }
    }

    # Check common system install locations
    $defaultPaths = @(
        "$env:LocalAppData\Programs\Python\Python312\python.exe",
        "$env:LocalAppData\Programs\Python\Python311\python.exe",
        "$env:LocalAppData\Programs\Python\Python310\python.exe",
        "C:\Program Files\Python312\python.exe",
        "C:\Program Files\Python311\python.exe",
        "C:\Program Files\Python310\python.exe",
        "C:\Python312\python.exe",
        "C:\Python311\python.exe",
        "C:\Python310\python.exe"
    )
    foreach ($p in $defaultPaths) {
        if (Test-Path $p) {
            $verOut = & $p -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')" 2>$null
            if ($LASTEXITCODE -eq 0 -and $verOut -match '^(\d+)\.(\d+)') {
                $major = [int]$matches[1]
                $minor = [int]$matches[2]
                if ($major -eq 3 -and $minor -ge 10) {
                    return $p
                }
            }
        }
    }
    return $null
}

$Python = Find-ValidPython
if (-not $Python) {
    Write-Host "[INFO] Python 3.10+ not found. Downloading Python 3.12..." -ForegroundColor Cyan
    $installerPath = "$env:TEMP\python-installer.exe"
    Invoke-WebRequest -Uri "https://www.python.org/ftp/python/3.12.9/python-3.12.9-amd64.exe" -OutFile $installerPath
    Write-Host "[INFO] Installing Python silently in background. This may take a minute..." -ForegroundColor Cyan
    Start-Process -FilePath $installerPath -ArgumentList "/quiet InstallAllUsers=0 PrependPath=1 Include_test=0" -Wait -NoNewWindow
    
    $pyDir = "$env:LocalAppData\Programs\Python\Python312"
    $env:Path = "$pyDir;$pyDir\Scripts;" + $env:Path
    
    $Python = Find-ValidPython
    if (-not $Python) {
        throw "Failed to install Python."
    }
    Write-Host "[SUCCESS] Python installed successfully!" -ForegroundColor Green
}

$PyVersion = & $Python --version 2>&1
Write-Host "[OK] Using Python: $PyVersion ($Python)" -ForegroundColor Green

# ------------------------------------------------------------------------------
# 2. Locate and Validate Node.js / npm
# ------------------------------------------------------------------------------
Write-Host ""
Write-Host "[2/7] Validating Node.js and npm..." -ForegroundColor Yellow

$NpmCmd = (Get-Command npm.cmd -ErrorAction SilentlyContinue)
if (-not $NpmCmd) {
    $NpmCmd = (Get-Command npm -ErrorAction SilentlyContinue)
}
if (-not $NpmCmd) {
    $portableNodeDir = "$env:LocalAppData\Programs\node-v20.18.0-win-x64"
    $nodePaths = @(
        "$portableNodeDir\npm.cmd",
        "$env:ProgramFiles\nodejs\npm.cmd",
        "${env:ProgramFiles(x86)}\nodejs\npm.cmd"
    )
    foreach ($np in $nodePaths) {
        if (Test-Path $np) {
            $NpmCmd = Get-Item $np
            $env:Path = (Split-Path -Parent $np) + ";" + $env:Path
            break
        }
    }
}

if (-not $NpmCmd) {
    Write-Host "[INFO] Node.js not found. Downloading portable Node.js..." -ForegroundColor Cyan
    $nodeZip = "$env:TEMP\node.zip"
    Invoke-WebRequest -Uri "https://nodejs.org/dist/v20.18.0/node-v20.18.0-win-x64.zip" -OutFile $nodeZip
    Write-Host "[INFO] Extracting Node.js silently in background..." -ForegroundColor Cyan
    Expand-Archive -Path $nodeZip -DestinationPath "$env:LocalAppData\Programs" -Force
    $nodeDir = "$env:LocalAppData\Programs\node-v20.18.0-win-x64"
    $env:Path = "$nodeDir;" + $env:Path
    # Save to user's permanent registry so it isn't forgotten!
    [Environment]::SetEnvironmentVariable("Path", [Environment]::GetEnvironmentVariable("Path", "User") + ";$nodeDir", "User")
    
    $NpmCmd = (Get-Command npm.cmd -ErrorAction SilentlyContinue)
    if (-not $NpmCmd) {
        throw "Failed to install Node.js."
    }
    Write-Host "[SUCCESS] Node.js installed successfully!" -ForegroundColor Green
}

$NpmExecutable = if ($NpmCmd.Source) { $NpmCmd.Source } else { $NpmCmd.FullName }
$NpmVersion = & $NpmExecutable --version 2>&1
Write-Host "[OK] Using npm: v$NpmVersion ($NpmExecutable)" -ForegroundColor Green

# ------------------------------------------------------------------------------
# 3. Configure Python Virtual Environment (.venv) & Backend Packages
# ------------------------------------------------------------------------------
Write-Host ""
Write-Host "[3/7] Setting up Python virtual environment..." -ForegroundColor Yellow

$VenvDir = Join-Path $BackendDir '.venv'
$VenvPython = Join-Path $VenvDir 'Scripts\python.exe'

if ($Clean) {
    Write-Host "[CLEAN] Clean setup requested. Terminating any running backend processes..." -ForegroundColor Yellow
    Get-Process -Name "python", "uvicorn" -ErrorAction SilentlyContinue | Where-Object {
        $_.Path -like "*$BackendDir*"
    } | Stop-Process -Force -ErrorAction SilentlyContinue
    Start-Sleep -Milliseconds 500

    if (Test-Path $VenvDir) {
        Write-Host "[CLEAN] Removing existing virtual environment at $VenvDir..." -ForegroundColor Yellow
        Remove-Item -LiteralPath $VenvDir -Recurse -Force -ErrorAction SilentlyContinue
    }
    $FrontendDist = Join-Path $FrontendDir 'dist'
    if (Test-Path $FrontendDist) {
        Write-Host "[CLEAN] Removing existing frontend build artifacts at $FrontendDist..." -ForegroundColor Yellow
        Remove-Item -LiteralPath $FrontendDist -Recurse -Force -ErrorAction SilentlyContinue
    }
}

if (-not (Test-Path $VenvPython)) {
    Write-Host "Creating fresh virtual environment in $VenvDir..."
    & $Python -m venv $VenvDir
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $VenvPython)) {
        throw "Failed to create Python virtual environment."
    }
    Write-Host "Upgrading pip, setuptools, and wheel..."
    & $VenvPython -m pip install --quiet --upgrade pip setuptools wheel
} else {
    Write-Host "Reusing existing virtual environment at $VenvDir."
}

# ------------------------------------------------------------------------------
# 3. Detect GPU / CUDA & Install PyTorch FIRST (before requirements.txt)
# ------------------------------------------------------------------------------
Write-Host ""
Write-Host "[3/7] Detecting GPU hardware and configuring PyTorch + torchvision FIRST..." -ForegroundColor Yellow

# 1. Comprehensive NVIDIA hardware and driver detection
$HasNvidia = $false
$ComputeCap = 0.0
$DriverVersion = $null
$DetectedGpuName = $null

# Try nvidia-smi first (extracts compute capability for exact CUDA version matching)
$SmiPath = "nvidia-smi"
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
    $SmiCandidates = @(
        "$env:SystemRoot\System32\nvidia-smi.exe",
        "$env:ProgramFiles\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
        "${env:ProgramFiles(x86)}\NVIDIA Corporation\NVSMI\nvidia-smi.exe"
    )
    foreach ($cand in $SmiCandidates) {
        if (Test-Path $cand) { $SmiPath = $cand; break }
    }
}
if ($SmiPath -ne "nvidia-smi" -or (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
    $SmiOutput = & $SmiPath --query-gpu=name,compute_cap,driver_version --format=csv,noheader 2>$null
    if ($LASTEXITCODE -eq 0 -and $null -ne $SmiOutput) {
        $HasNvidia = $true
        $GpuDetails = $SmiOutput | ForEach-Object {
            $parts = $_ -split ','
            if ($parts.Count -ge 3) {
                [PSCustomObject]@{
                    Name = $parts[0].Trim()
                    ComputeCap = [float]$parts[1].Trim()
                    DriverVersion = [version]$parts[2].Trim()
                }
            }
        }
        if ($GpuDetails) {
            $ComputeCap = ($GpuDetails | Measure-Object -Property ComputeCap -Maximum).Maximum
            $DriverVersion = ($GpuDetails | Select-Object -First 1).DriverVersion
            $DetectedGpuName = ($GpuDetails | Select-Object -First 1).Name
        }
        Write-Host "[GPU INFO] nvidia-smi detected NVIDIA GPU(s) with max Compute Capability: $ComputeCap; driver: $DriverVersion" -ForegroundColor Cyan
    }
}

# Fallback detection if nvidia-smi fails or is missing
if (-not $HasNvidia) {
    $AllVideoControllers = Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue
    $NvidiaGpus = @($AllVideoControllers) | Where-Object {
        ($_.Name -match 'NVIDIA|GeForce|Quadro|Tesla|RTX') -or
        ($_.Caption -match 'NVIDIA|GeForce|Quadro|Tesla|RTX') -or
        ($_.Description -match 'NVIDIA|GeForce|Quadro|Tesla|RTX') -or
        ($_.VideoProcessor -match 'NVIDIA|GeForce|RTX') -or
        ($_.AdapterCompatibility -match 'NVIDIA') -or
        ($_.PNPDeviceID -match 'VEN_10DE')
    }
    if ($null -ne $NvidiaGpus -and @($NvidiaGpus).Count -gt 0) {
        $HasNvidia = $true
    } else {
        $NvidiaDriverFiles = @(
            "$env:SystemRoot\System32\nvcuda.dll",
            "$env:SystemRoot\System32\nvapi64.dll"
        )
        foreach ($ndf in $NvidiaDriverFiles) {
            if (Test-Path $ndf) { $HasNvidia = $true; break }
        }
    }
}

# Test if an existing PyTorch and torchvision are already installed and whether CUDA is operational safely
$TorchCheck = try {
    & $VenvPython -c "
try:
    import torch
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        torch.cuda.init()
        t = torch.zeros((1, 1), device='cuda:0')
        _ = t + 1.0
        torch.cuda.synchronize(0)
        del t
        print('CUDA_OPERATIONAL|' + torch.__version__ + '|' + torch.cuda.get_device_name(0))
    else:
        print('CPU_OPERATIONAL|' + torch.__version__)
except Exception as e:
    print('CUDA_ERROR:' + str(e))
" 2>$null
} catch { $null }

$TorchVisionCheck = try {
    & $VenvPython -c "
try:
    import torch, torchvision, importlib.metadata
    _ = importlib.metadata.version('torchvision')
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0]], device='cuda:0')
        scores = torch.tensor([0.9], device='cuda:0')
        _ = torchvision.ops.nms(boxes, scores, 0.5)
        torch.cuda.synchronize(0)
        print('TV_CUDA_OK|' + torchvision.__version__)
    else:
        print('TV_OK|' + torchvision.__version__)
except Exception:
    pass
" 2>$null
} catch { $null }

$GpuName = if ($DetectedGpuName) {
    $DetectedGpuName
} elseif ($NvidiaGpus) {
    ($NvidiaGpus | Select-Object -First 1).Name
} else {
    'NVIDIA GPU'
}

$CudaIndex = 'https://download.pytorch.org/whl/cpu'
if ($HasNvidia) {
    if (-not $DriverVersion -or $ComputeCap -le 0) {
        throw "Could not determine the NVIDIA driver version and compute capability from nvidia-smi. Update/install the NVIDIA driver and ensure nvidia-smi is available, then run setup.bat again."
    }
    # PyTorch cu128 (PyTorch 2.7+, CUDA 12.8) supports Ampere/Ada (RTX 30/40) and Blackwell (RTX 50) on driver >= 572.61.
    if ($DriverVersion -ge [version]'572.61') {
        $TargetCuda = 'cu128'
        $CudaIndex = 'https://download.pytorch.org/whl/cu128'
    } elseif ($ComputeCap -ge 12.0) {
        throw "NVIDIA driver $DriverVersion is too old for the CUDA 12.8+ wheel required by this GPU (requires >= 572.61). Update the NVIDIA driver, then run setup.bat again."
    } elseif ($ComputeCap -ge 8.9) {
        if ($DriverVersion -ge [version]'551.61') {
            $TargetCuda = 'cu124'
            $CudaIndex = 'https://download.pytorch.org/whl/cu124'
        } elseif ($DriverVersion -ge [version]'452.39') {
            $TargetCuda = 'cu118'
            $CudaIndex = 'https://download.pytorch.org/whl/cu118'
            Write-Host "[GPU INFO] Driver $DriverVersion cannot run CUDA 12.4+. Selecting CUDA 11.8 for compatibility." -ForegroundColor Yellow
        } else {
            throw "NVIDIA driver $DriverVersion is too old for supported CUDA inference. Update the NVIDIA driver, then run setup.bat again."
        }
    } else {
        if ($DriverVersion -ge [version]'527.41') {
            $TargetCuda = 'cu121'
            $CudaIndex = 'https://download.pytorch.org/whl/cu121'
        } elseif ($DriverVersion -ge [version]'452.39') {
            $TargetCuda = 'cu118'
            $CudaIndex = 'https://download.pytorch.org/whl/cu118'
            Write-Host "[GPU INFO] Driver $DriverVersion cannot run CUDA 12.1+. Selecting CUDA 11.8 for compatibility." -ForegroundColor Yellow
        } else {
            throw "NVIDIA driver $DriverVersion is too old for supported CUDA inference. Update the NVIDIA driver, then run setup.bat again."
        }
    }
    if ($env:PYTORCH_CUDA_INDEX) {
        $CudaIndex = $env:PYTORCH_CUDA_INDEX
        if ($CudaIndex -match '/(cu\d+)$') { $TargetCuda = $Matches[1] }
    }

    $HasTargetCudaTorch = ($TorchCheck -like 'CUDA_OPERATIONAL|*') -and ($TorchCheck -match [regex]::Escape($TargetCuda)) -and ($TorchVisionCheck -like 'TV_CUDA_OK|*') -and ($TorchVisionCheck -match [regex]::Escape($TargetCuda))
    if ($HasTargetCudaTorch) {
        Write-Host "[OK] PyTorch ($TargetCuda) and torchvision are already installed and operational on $GpuName." -ForegroundColor Green
    } else {
        Write-Host "[INFO] NVIDIA GPU detected ($GpuName). Installing CUDA $TargetCuda PyTorch and torchvision FIRST from $CudaIndex..." -ForegroundColor Cyan
        & $VenvPython -m pip install --upgrade --force-reinstall --index-url $CudaIndex torch torchvision
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to install CUDA $TargetCuda PyTorch and torchvision from $CudaIndex."
        }
    }
} elseif (($TorchCheck -like 'CPU_OPERATIONAL|*') -and ($TorchVisionCheck -like 'TV_OK|*')) {
    Write-Host "[OK] CPU PyTorch and torchvision are already installed and operational for CPU inference." -ForegroundColor Green
} else {
    Write-Host "[INFO] No NVIDIA GPU hardware detected on this PC. Installing CPU-only PyTorch and torchvision FIRST..." -ForegroundColor Cyan
    & $VenvPython -m pip install --upgrade torch torchvision
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to install CPU PyTorch and torchvision."
    }
}

# ------------------------------------------------------------------------------
# 4. Install Backend Requirements & Verify Hardware Acceleration
# ------------------------------------------------------------------------------
Write-Host ""
Write-Host "[4/7] Installing backend requirements and verifying hardware acceleration..." -ForegroundColor Yellow

$BackendCheck = try {
    & $VenvPython -c "
import importlib.util as u, importlib.metadata as md
pkgs = ['fastapi', 'uvicorn', 'ultralytics', 'cv2', 'yaml', 'torch', 'torchvision', 'skimage', 'sympy', 'matplotlib', 'psutil']
ok = all(u.find_spec(p) is not None for p in pkgs)
if ok:
    uv = tuple(int(x) for x in md.version('ultralytics').split('.')[:3])
    ok = (8, 3, 0) <= uv < (8, 4, 80)
print('INSTALLED' if ok else 'MISSING')
" 2>$null
} catch { 'MISSING' }
function Install-BackendRequirementsSafe {
    param(
        [string]$PyExe,
        [string]$ReqPath,
        [string]$ExtraIndexUrl = ''
    )
    if (-not (Test-Path $ReqPath)) { return }
    # Pin the exact installed torch/torchvision versions via -c and filter them out of
    # requirements.txt so PyPI CPU wheels (e.g. torch 2.15.0) can never overwrite cu128,
    # while ultralytics still installs its other runtime deps (matplotlib, psutil, etc.).
    $FilteredReq = Join-Path $env:TEMP ("vision_monitor_req_" + [guid]::NewGuid().ToString("N") + ".txt")
    $ConstraintFile = Join-Path $env:TEMP ("vision_monitor_constraints_" + [guid]::NewGuid().ToString("N") + ".txt")
    try {
        Get-Content -LiteralPath $ReqPath | Where-Object {
            $_ -notmatch '^\s*(torch|torchvision)\b'
        } | Set-Content -LiteralPath $FilteredReq -Encoding UTF8

        $PinnedTorch = & $PyExe -c "
import importlib.metadata as md
for pkg in ('torch', 'torchvision'):
    try:
        print(f'{pkg}=={md.version(pkg)}')
    except Exception:
        pass
" 2>$null
        Set-Content -LiteralPath $ConstraintFile -Value $PinnedTorch -Encoding UTF8

        $PipArgs = @('-m', 'pip', 'install', '--prefer-binary')
        if ($ExtraIndexUrl) {
            $PipArgs += @('--extra-index-url', $ExtraIndexUrl)
        }
        if ($PinnedTorch) {
            $PipArgs += @('-c', $ConstraintFile)
        }
        $PipArgs += @('-r', $FilteredReq)
        & $PyExe @PipArgs
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to install Python requirements from $ReqPath."
        }
    } finally {
        Remove-Item -LiteralPath $FilteredReq -Force -ErrorAction SilentlyContinue
        Remove-Item -LiteralPath $ConstraintFile -Force -ErrorAction SilentlyContinue
    }
}

$ReqFile = Join-Path $BackendDir 'requirements.txt'
if ($BackendCheck -eq 'INSTALLED') {
    Write-Host "[OK] Backend dependencies (including PyTorch & torchvision) are already installed. (Skipping requirements reinstall)." -ForegroundColor Green
} else {
    Write-Host "Installing backend requirements (preserving installed PyTorch & torchvision)..."
    Install-BackendRequirementsSafe -PyExe $VenvPython -ReqPath $ReqFile -ExtraIndexUrl $(if ($HasNvidia) { $CudaIndex } else { '' })
}

# Strict verification: verify that torchvision metadata & CUDA ops are functional right now
$TorchVisionVerify = try {
    & $VenvPython -c "
import torch, torchvision, importlib.metadata
try:
    _ = importlib.metadata.version('torchvision')
    if '$HasNvidia' == 'True':
        assert torch.cuda.is_available() and torch.cuda.device_count() > 0, 'CUDA unavailable'
        assert '$TargetCuda' in torch.__version__, f'Expected $TargetCuda torch, got {torch.__version__}'
        assert '$TargetCuda' in torchvision.__version__, f'Expected $TargetCuda torchvision, got {torchvision.__version__}'
        boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 9.0, 9.0]], device='cuda:0')
        scores = torch.tensor([0.9, 0.8], device='cuda:0')
        _ = torchvision.ops.nms(boxes, scores, 0.5)
        conv = torch.nn.Conv2d(3, 4, 3, padding=1).cuda()
        _ = conv(torch.zeros((1, 3, 16, 16), device='cuda:0'))
        torch.cuda.synchronize(0)
    print('VERIFIED')
except Exception as e:
    print('FAILED:' + str(e))
" 2>$null
} catch { 'FAILED' }
if ($TorchVisionVerify -ne 'VERIFIED') {
    throw "PyTorch / torchvision verification failed ($TorchVisionVerify)."
}

# Confirm GPU hardware acceleration status (after requirements.txt to ensure CUDA torch was not overwritten)
$CudaFinalCheck = try {
    & $VenvPython -c "
import torch
if torch.cuda.is_available() and torch.cuda.device_count() > 0:
    probe = torch.ones((1,), device='cuda:0')
    assert (probe + 1).item() == 2
    torch.cuda.synchronize(0)
    print('CUDA_ACTIVE:' + torch.cuda.get_device_name(0))
else:
    print('CPU_ONLY')
" 2>$null
} catch { 'UNKNOWN' }

if ($CudaFinalCheck -like 'CUDA_ACTIVE:*') {
    $activeGpu = $CudaFinalCheck.Substring(12)
    Write-Host "[GPU SUCCESS] Hardware Acceleration Confirmed: $activeGpu is ready for ML inference!" -ForegroundColor Green
} elseif ($HasNvidia) {
    throw "[GPU ERROR] NVIDIA GPU hardware was detected, but PyTorch could not execute a CUDA kernel. Update the NVIDIA driver or select a compatible PYTORCH_CUDA_INDEX, then run setup.bat again."
} else {
    Write-Host "[INFO] ML Inference configured for CPU mode." -ForegroundColor Cyan
}

# ------------------------------------------------------------------------------
# 5. Verify tube inference dependencies & ML wheel
# ------------------------------------------------------------------------------
Write-Host ""
Write-Host "[5/7] Verifying tube inference packages and ML wheel..." -ForegroundColor Yellow
$TubeCheck = try {
    & $VenvPython -c "
import importlib.util as u
pkgs = ['ultralytics', 'cv2', 'numpy', 'torch', 'torchvision', 'skimage']
if all(u.find_spec(p) is not None for p in pkgs):
    print('INSTALLED')
else:
    print('MISSING')
" 2>$null
} catch { 'MISSING' }
if ($TubeCheck -ne 'INSTALLED') {
    Install-BackendRequirementsSafe -PyExe $VenvPython -ReqPath $ReqFile -ExtraIndexUrl $(if ($HasNvidia) { $CudaIndex } else { '' })
}

# Automatically install / update head_tail_analyzer wheel from backend/app/ml/whl
$WhlDir = Join-Path $BackendDir 'app\ml\whl'
if (Test-Path $WhlDir) {
    $WhlPath = & $VenvPython (Join-Path $BackendDir 'select_latest_analyzer_wheel.py') $WhlDir
    if ($LASTEXITCODE -eq 0 -and $WhlPath) {
        Write-Host "Installing latest ML wheel ($([System.IO.Path]::GetFileName($WhlPath)))..." -ForegroundColor Cyan
        & $VenvPython -m pip install --force-reinstall --no-deps $WhlPath
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to install ML wheel $WhlPath."
        }
        Write-Host "[OK] ML wheel $([System.IO.Path]::GetFileName($WhlPath)) installed successfully." -ForegroundColor Green
    } else {
        Write-Host "[WARN] No head_tail_analyzer wheel found in $WhlDir." -ForegroundColor Yellow
    }
}

# ------------------------------------------------------------------------------
# 6. Install Frontend Dependencies & Build Verification
# ------------------------------------------------------------------------------
Write-Host ""
Write-Host "[6/7] Verifying frontend dependencies..." -ForegroundColor Yellow

$NodeModulesDir = Join-Path $FrontendDir 'node_modules'
$DistHtml = Join-Path $FrontendDir 'dist\index.html'

if ((Test-Path $NodeModulesDir) -and (Test-Path $DistHtml)) {
    Write-Host "[OK] Frontend packages and production build are already up-to-date." -ForegroundColor Green
} else {
    Push-Location $FrontendDir
    try {
        Write-Host "Installing frontend dependencies..."
        if (Test-Path "package-lock.json") { Remove-Item -Force "package-lock.json" -ErrorAction SilentlyContinue }
        if (Test-Path "node_modules\@electron") { Remove-Item -Recurse -Force "node_modules\@electron", "node_modules\electron" -ErrorAction SilentlyContinue }
        & $NpmExecutable install --include=optional
        if ($LASTEXITCODE -ne 0) {
            throw "npm install failed in $FrontendDir."
        }

        Write-Host "Building frontend assets..."
        & $NpmExecutable run build
        if ($LASTEXITCODE -ne 0) {
            throw "Frontend build verification failed."
        }
        Write-Host "[OK] Frontend build verified successfully." -ForegroundColor Green
    }
    finally {
        Pop-Location
    }
}

# ------------------------------------------------------------------------------
# 7. End-to-End Pre-Flight Smoke Test (Model & Inference Readiness)
# ------------------------------------------------------------------------------
Write-Host ""
Write-Host "[7/7] Verifying inference engine, ML wheel, and model weights..." -ForegroundColor Yellow

$BackendDirEscaped = $BackendDir.Replace('\', '/')
$SmokeTestCode = @"
import sys, os
sys.path.insert(0, '$BackendDirEscaped')
try:
    import torch
    import torchvision
    import importlib.metadata
    tv = importlib.metadata.version('torchvision')
    from ultralytics import YOLO
    from head_tail_analyzer import run_video_frames as rvf
    import head_tail_analyzer
    whl_ver = getattr(head_tail_analyzer, '__version__', 'installed')
    from app.ml.tube_analyzer import TubeAnalyzer, MODEL_PATH, cuda_is_available
    if not os.path.isfile(MODEL_PATH):
        print(f'FAIL|Configured model weights not found at {MODEL_PATH}')
        sys.exit(1)
    if '$HasNvidia' == 'True' and not cuda_is_available():
        print(f'FAIL|NVIDIA GPU detected but TubeAnalyzer.cuda_is_available() returned False (torch={torch.__version__}, torchvision={tv})')
        sys.exit(1)
    print(f'PASS|torch={torch.__version__}|torchvision={tv}|cuda={cuda_is_available()}|wheel={whl_ver}|model={os.path.basename(MODEL_PATH)}')
except Exception as e:
    print(f'FAIL|{e}')
    sys.exit(1)
"@

$SmokeTestResult = & $VenvPython -c $SmokeTestCode 2>&1

if ($LASTEXITCODE -ne 0 -or -not ($SmokeTestResult -match 'PASS\|')) {
    throw "Pre-flight inference verification failed: $SmokeTestResult. Inference would fail at runtime."
}
Write-Host "[OK] Pre-flight inference smoke test PASSED! (tube inference, ML wheel, and model ready)." -ForegroundColor Green

# ------------------------------------------------------------------------------
# Completion Summary
# ------------------------------------------------------------------------------
Write-Host ""
Write-Host "=======================================================" -ForegroundColor Green
Write-Host "       SETUP COMPLETED SUCCESSFULLY WITH NO ERRORS!    " -ForegroundColor Green
Write-Host "=======================================================" -ForegroundColor Green
Write-Host ""

& $VenvPython -c "
import torch
import torchvision
print(f'  • PyTorch Version     : {torch.__version__}')
print(f'  • TorchVision Version : {torchvision.__version__}')
print(f'  • CUDA Enabled        : {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'  • GPU Device          : {torch.cuda.get_device_name(0)}')
"
Write-Host ""
Write-Host "Next Steps:" -ForegroundColor Cyan
Write-Host "  1. Run the application in development: Double-click run.bat" -ForegroundColor White
Write-Host "  2. Package the Windows desktop app   : Double-click build.bat" -ForegroundColor White
Write-Host "=======================================================" -ForegroundColor Green
