[CmdletBinding()]
param(
  [ValidateSet('cpu', 'cuda', 'auto')]
  [string]$Acceleration = 'auto',
  [switch]$SkipPyInstaller
)

# Produces a self-contained 64-bit Windows NSIS installer. Run this on a
# 64-bit Windows machine: PyInstaller and PyTorch must be built natively.
$ErrorActionPreference = 'Stop'
$BackendDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent $BackendDir
$FrontendDir = Join-Path $ProjectRoot 'frontend'
$ReleaseVenv = if (Test-Path (Join-Path $BackendDir '.venv')) {
  Join-Path $BackendDir '.venv'
} else {
  Join-Path $BackendDir '.venv-release'
}
$PythonCmd = Get-Command python -ErrorAction SilentlyContinue
if (-not $PythonCmd) {
  $PythonCmd = Get-Command py -ErrorAction SilentlyContinue
}
if (-not $PythonCmd) { throw 'Python was not found in PATH. Please install Python 3.10+ and add it to PATH.' }
$Python = $PythonCmd.Source

if (-not [Environment]::Is64BitOperatingSystem) { throw 'A 64-bit Windows host is required.' }
if (-not (Test-Path (Join-Path $FrontendDir 'package.json'))) { throw 'frontend directory with package.json must be beside backend.' }

if (-not (Test-Path $ReleaseVenv)) {
  & $Python -m venv $ReleaseVenv
}
$VenvPython = Join-Path $ReleaseVenv 'Scripts\python.exe'

# Auto-detect acceleration if 'auto' is specified
if ($Acceleration -eq 'auto') {
  $HasNvidia = $false
  $ComputeCap = 0.0
  $DriverVersion = $null

  # 1. Primary detection: nvidia-smi (reliable for Optimus laptops and all NVIDIA drivers)
  $SmiOutput = & nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader 2>$null
  if ($LASTEXITCODE -eq 0 -and $null -ne $SmiOutput) {
    $HasNvidia = $true
    $GpuDetails = $SmiOutput | ForEach-Object {
        $parts = $_ -split ','
        if ($parts.Count -ge 3) {
          [PSCustomObject]@{
            ComputeCap = [float]$parts[1].Trim()
            DriverVersion = [version]$parts[2].Trim()
          }
        }
    }
    if ($GpuDetails) {
      $ComputeCap = ($GpuDetails | Measure-Object -Property ComputeCap -Maximum).Maximum
      $DriverVersion = ($GpuDetails | Select-Object -First 1).DriverVersion
    }
    Write-Host "nvidia-smi detected NVIDIA GPU(s) with max Compute Capability: $ComputeCap; driver: $DriverVersion"
  } else {
    # 2. Fallback detection: WMI
    $NvidiaGpus = Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue | Where-Object { $_.Name -match "NVIDIA" }
    if ($null -ne $NvidiaGpus -and @($NvidiaGpus).Count -gt 0) {
      $HasNvidia = $true
      Write-Host "WMI detected NVIDIA GPU: $(($NvidiaGpus | Select-Object -First 1).Name)"
    }
  }

  if ($HasNvidia) {
    $Acceleration = 'cuda'
    if ($DriverVersion -and $DriverVersion -ge [version]'572.61') {
      $TargetCuda = "cu128"
      $CudaIndex = "https://download.pytorch.org/whl/cu128"
      Write-Host "Targeting CUDA 12.8 (cu128) for PyTorch 2.7+ (RTX 30/40/50 support)."
    } elseif ($ComputeCap -ge 12.0) {
      throw "NVIDIA driver $DriverVersion is too old for Blackwell CUDA 12.8+ support (requires >= 572.61)."
    } elseif ($ComputeCap -ge 8.9 -and (-not $DriverVersion -or $DriverVersion -ge [version]'551.61')) {
      $TargetCuda = "cu124"
      $CudaIndex = "https://download.pytorch.org/whl/cu124"
      Write-Host "Targeting CUDA 12.4 (cu124) for Ada/Ampere optimization."
    } elseif ($DriverVersion -and $DriverVersion -lt [version]'527.41') {
      $TargetCuda = "cu118"
      $CudaIndex = "https://download.pytorch.org/whl/cu118"
      Write-Host "Targeting CUDA 11.8 (cu118) for older NVIDIA driver compatibility."
    } else {
      $TargetCuda = "cu121"
      $CudaIndex = "https://download.pytorch.org/whl/cu121"
      Write-Host "Targeting CUDA 12.1 (cu121) for broad compatibility."
    }
  } else {
    $Acceleration = 'cpu'
    $TargetCuda = "cpu"
    Write-Host "No NVIDIA GPU detected on build host; targeting CPU acceleration."
  }
} else {
  $TargetCuda = if ($Acceleration -eq 'cuda') { "cu128" } else { "cpu" }
  $CudaIndex = if ($Acceleration -eq 'cuda') { "https://download.pytorch.org/whl/cu128" } else { "https://download.pytorch.org/whl/cpu" }
}

if ($env:PYTORCH_CUDA_INDEX) {
  $CudaIndex = $env:PYTORCH_CUDA_INDEX
  if ($CudaIndex -match '/(cu\d+)$') { $TargetCuda = $Matches[1] }
}

# Verify PyTorch and TorchVision status safely without triggering NativeCommandError on stderr
$CurrentTorchVer = try {
  & $VenvPython -c "try: import torch; print(torch.__version__)`nexcept Exception: pass" 2>$null
} catch { $null }

$CurrentTvVer = try {
  & $VenvPython -c "try: import torchvision; print(torchvision.__version__)`nexcept Exception: pass" 2>$null
} catch { $null }

$HasCudaOps = try {
  & $VenvPython -c "
try:
    import torch, torchvision
    assert torch.cuda.is_available() and torch.cuda.device_count() > 0
    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 9.0, 9.0]], device='cuda:0')
    scores = torch.tensor([0.9, 0.8], device='cuda:0')
    _ = torchvision.ops.nms(boxes, scores, 0.5)
    torch.cuda.synchronize(0)
    print('True')
except Exception:
    pass
" 2>$null
} catch { $null }

Write-Host "Installed PyTorch version: $CurrentTorchVer | TorchVision: $CurrentTvVer | CUDA ops: $HasCudaOps"

if ($Acceleration -eq 'cuda') {
  # Force reinstall if PyTorch or TorchVision doesn't match our targeted CUDA wheel or CUDA ops fail
  if ($CurrentTorchVer -notmatch $TargetCuda -or $CurrentTvVer -notmatch $TargetCuda -or $HasCudaOps -ne 'True') {
    Write-Host "Installing/Updating CUDA PyTorch & TorchVision from $CudaIndex..."
    & $VenvPython -m pip install --index-url $CudaIndex torch torchvision --upgrade --force-reinstall
    if ($LASTEXITCODE -ne 0) { throw "Could not install CUDA PyTorch from $CudaIndex." }
  } else {
    Write-Host "Correct CUDA PyTorch & TorchVision ($TargetCuda) are already installed."
  }
} elseif ($Acceleration -eq 'cpu') {
  if ($CurrentTorchVer -match 'cu' -or -not $CurrentTorchVer -or -not $CurrentTvVer) {
    Write-Host 'Installing CPU-only PyTorch & TorchVision for CPU bundle...'
    & $VenvPython -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision --upgrade --force-reinstall
    if ($LASTEXITCODE -ne 0) { throw "Could not install CPU PyTorch from PyTorch CPU index." }
  } else {
    Write-Host "Correct CPU PyTorch is already installed."
  }
}

$ReqFile = Join-Path $BackendDir 'requirements.txt'
$FilteredReq = Join-Path $env:TEMP ("vision_monitor_build_req_" + [guid]::NewGuid().ToString("N") + ".txt")
$ConstraintFile = Join-Path $env:TEMP ("vision_monitor_build_constraints_" + [guid]::NewGuid().ToString("N") + ".txt")
try {
  Get-Content -LiteralPath $ReqFile | Where-Object {
    $_ -notmatch '^\s*(torch|torchvision)\b'
  } | Set-Content -LiteralPath $FilteredReq -Encoding UTF8

  $PinnedTorch = & $VenvPython -c "
import importlib.metadata as md
for pkg in ('torch', 'torchvision'):
    try:
        print(f'{pkg}=={md.version(pkg)}')
    except Exception:
        pass
" 2>$null
  Set-Content -LiteralPath $ConstraintFile -Value $PinnedTorch -Encoding UTF8

  $PipArgs = @('-m', 'pip', 'install', '--prefer-binary')
  if ($Acceleration -eq 'cuda') {
    $PipArgs += @('--extra-index-url', $CudaIndex)
  }
  if ($PinnedTorch) {
    $PipArgs += @('-c', $ConstraintFile)
  }
  $PipArgs += @('-r', $FilteredReq)
  & $VenvPython @PipArgs
  if ($LASTEXITCODE -ne 0) { throw 'Failed to install backend requirements.' }
} finally {
  Remove-Item -LiteralPath $FilteredReq -Force -ErrorAction SilentlyContinue
  Remove-Item -LiteralPath $ConstraintFile -Force -ErrorAction SilentlyContinue
}

if ($Acceleration -eq 'cuda') {
  $PostVerify = & $VenvPython -c "
import torch, torchvision
assert torch.cuda.is_available() and torch.cuda.device_count() > 0, 'CUDA unavailable'
assert '$TargetCuda' in torch.__version__, f'Expected $TargetCuda torch, got {torch.__version__}'
assert '$TargetCuda' in torchvision.__version__, f'Expected $TargetCuda torchvision, got {torchvision.__version__}'
boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 9.0, 9.0]], device='cuda:0')
scores = torch.tensor([0.9, 0.8], device='cuda:0')
_ = torchvision.ops.nms(boxes, scores, 0.5)
conv = torch.nn.Conv2d(3, 4, 3, padding=1).cuda()
_ = conv(torch.zeros((1, 3, 16, 16), device='cuda:0'))
torch.cuda.synchronize(0)
print(f'CUDA_BUILD_OK|{torch.__version__}|{torchvision.__version__}|{torch.cuda.get_device_name(0)}')
"
  if ($LASTEXITCODE -ne 0) { throw "Post-requirements CUDA verification failed ($PostVerify)." }
  Write-Host $PostVerify
}
# Install latest head_tail_analyzer wheel
$WhlDir = Join-Path $BackendDir 'app\ml\whl'
if (Test-Path $WhlDir) {
  $WhlPath = & $VenvPython (Join-Path $BackendDir 'select_latest_analyzer_wheel.py') $WhlDir
  if ($LASTEXITCODE -eq 0 -and $WhlPath) {
    Write-Host "Installing latest ML wheel ($([System.IO.Path]::GetFileName($WhlPath)))..."
    & $VenvPython -m pip install --force-reinstall --no-deps $WhlPath
    if ($LASTEXITCODE -ne 0) { throw "Failed to install ML wheel $WhlPath." }
  }
}
if (-not $SkipPyInstaller -or -not (Test-Path (Join-Path $BackendDir 'dist\backend\backend.exe'))) {
  Push-Location $BackendDir
  try {
    Remove-Item -LiteralPath (Join-Path $BackendDir 'build') -Recurse -Force -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath (Join-Path $BackendDir 'dist') -Recurse -Force -ErrorAction SilentlyContinue

    $PyInstallerArgs = @(
      '--noconfirm', '--clean', '--onedir', '--name', 'backend', 'run.py',
      '--add-data', 'app/ml/model;app/ml/model',
      '--add-data', 'app/ml/config;app/ml/config',
      '--add-data', 'app/ml/torch_hub;app/ml/torch_hub',
      '--add-data', 'alembic;alembic'
    )
    $PyInstallerArgs += @(
      '--copy-metadata', 'torchvision',
      '--copy-metadata', 'ultralytics',
      '--copy-metadata', 'head_tail_analyzer',
      '--collect-all', 'sympy',
      '--collect-all', 'app', '--collect-all', 'fastapi', '--collect-all', 'starlette', '--collect-all', 'uvicorn',
      '--collect-all', 'sqlalchemy', '--collect-all', 'cv2', '--collect-all', 'torch', '--collect-all', 'torchvision',
      '--collect-all', 'ultralytics', '--collect-all', 'depthai',
      '--collect-all', 'av', '--collect-all', 'scipy', '--collect-all', 'skimage', '--collect-all', 'imageio_ffmpeg',
      '--hidden-import', 'head_tail_analyzer.main',
      '--hidden-import', 'head_tail_analyzer.run_video_frames',
      '--collect-all', 'head_tail_analyzer'
    )
    & $VenvPython -m PyInstaller @PyInstallerArgs
    if ($LASTEXITCODE -ne 0) { throw 'PyInstaller failed.' }
  } finally { Pop-Location }
} else {
  Write-Host 'Reusing existing dist\backend...'
}

$IconIco = Join-Path $FrontendDir 'public\icon.ico'
if (-not (Test-Path $IconIco)) {
  & $VenvPython (Join-Path $FrontendDir 'public\generate_icons.py')
}

$BackendDist = Join-Path $BackendDir 'dist\backend'
if (Test-Path $BackendDist) {
  Write-Host 'Optimizing dist\backend by removing non-runtime development files...'
  Get-ChildItem -Path $BackendDist -Recurse -Include *.lib, *.pdb, *.exp, *.a -File | Remove-Item -Force -ErrorAction SilentlyContinue
  Remove-Item -LiteralPath (Join-Path $BackendDist '_internal\torch\include') -Recurse -Force -ErrorAction SilentlyContinue
  Remove-Item -LiteralPath (Join-Path $BackendDist '_internal\torch\testing') -Recurse -Force -ErrorAction SilentlyContinue
  Remove-Item -LiteralPath (Join-Path $BackendDist '_internal\torch\test') -Recurse -Force -ErrorAction SilentlyContinue
  Remove-Item -LiteralPath (Join-Path $BackendDist '_internal\torch\bin') -Recurse -Force -ErrorAction SilentlyContinue
  Remove-Item -LiteralPath (Join-Path $BackendDist '_internal\jaxlib') -Recurse -Force -ErrorAction SilentlyContinue
  Remove-Item -LiteralPath (Join-Path $BackendDist '_internal\psycopg2_binary.libs') -Recurse -Force -ErrorAction SilentlyContinue
  Remove-Item -LiteralPath (Join-Path $BackendDist '_internal\hf_xet') -Recurse -Force -ErrorAction SilentlyContinue
  Remove-Item -LiteralPath (Join-Path $BackendDist '_internal\_polars_runtime_32') -Recurse -Force -ErrorAction SilentlyContinue
  Remove-Item -LiteralPath (Join-Path $BackendDist '_internal\app\ml\output') -Recurse -Force -ErrorAction SilentlyContinue
  Remove-Item -LiteralPath (Join-Path $BackendDist '_internal\app\unused') -Recurse -Force -ErrorAction SilentlyContinue
}

Push-Location $FrontendDir
try {
  Remove-Item -LiteralPath (Join-Path $FrontendDir 'dist_app\win-unpacked') -Recurse -Force -ErrorAction SilentlyContinue
  Remove-Item -Path (Join-Path $FrontendDir 'dist_app\*.nsis.7z*') -Force -ErrorAction SilentlyContinue
  Remove-Item -Path (Join-Path $FrontendDir 'dist_app\Vision-Monitor*') -Recurse -Force -ErrorAction SilentlyContinue

  if (-not (Test-Path (Join-Path $FrontendDir 'node_modules'))) {
    & npm.cmd ci --include=optional
    if ($LASTEXITCODE -ne 0) {
      Write-Host 'npm ci failed, falling back to npm install...'
      & npm.cmd install --include=optional
    }
  }
  & npm.cmd run package:win:x64
  if ($LASTEXITCODE -ne 0) { throw 'electron-builder NSIS packaging failed.' }
} finally { Pop-Location }

Write-Host "Installer ready in $FrontendDir\dist_app"
