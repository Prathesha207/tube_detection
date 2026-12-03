@echo off
echo =======================================================
echo     Vision Monitor Build (Windows Desktop App)
echo =======================================================
if not exist "%~dp0backend\build_windows_desktop.ps1" (
    echo [ERROR] build_windows_desktop.ps1 could not be found in backend\.
    pause
    exit /b 1
)
cd /d "%~dp0backend"
powershell -ExecutionPolicy Bypass -File build_windows_desktop.ps1
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] Build failed! Please check the logs above.
    pause
    exit /b %ERRORLEVEL%
)
echo.
echo =======================================================
echo Build completed successfully!
echo You can find the installer (.exe) in: frontend\dist_app
echo =======================================================
pause
