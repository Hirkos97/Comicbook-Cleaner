@echo off
REM ============================================================
REM  Builds ComicPageCleaner.exe (64-bit Windows)
REM  Double-click this file. Result: dist\ComicPageCleaner-v<version>.exe
REM ============================================================
setlocal
cd /d "%~dp0"

set "PY="
py -3 -c "import struct,sys,tkinter; sys.exit(0 if struct.calcsize('P')*8==64 and sys.version_info>=(3,10) else 1)" >nul 2>&1 && set "PY=py -3"
if not defined PY python -c "import struct,sys,tkinter; sys.exit(0 if struct.calcsize('P')*8==64 and sys.version_info>=(3,10) else 1)" >nul 2>&1 && set "PY=python"

if not defined PY goto :installpython
goto :build

:installpython
echo 64-bit Python 3.10 or newer was not found. Installing Python 3.12 with winget...
winget install -e --id Python.Python.3.12 --scope user --accept-package-agreements --accept-source-agreements
if errorlevel 1 goto :manual
echo.
echo Python was installed. Please CLOSE this window and double-click build_windows.bat again.
pause
exit /b 0

:manual
echo.
echo Could not install Python automatically.
echo Install the 64-bit version from https://www.python.org/downloads/windows/
echo (keep "tcl/tk and IDLE" ticked), then double-click build_windows.bat again.
pause
exit /b 1

:build
echo Using: %PY%
%PY% -m venv .buildenv || goto :fail
call .buildenv\Scripts\activate.bat || goto :fail
python -m pip install --upgrade pip || goto :fail
python -m pip install -r requirements.txt || goto :fail

REM ---- Safety checks before building, a few minutes. To skip them for a quick rebuild:  build_windows.bat nocheck
REM ---- No round brackets inside any if or for block below: a closing bracket in an echo line ends the block early and cmd stops.
if /i "%~1"=="nocheck" goto :buildexe
set PYTHONUTF8=1
set CHECKFAIL=0
echo.
echo Running the safety checks first. This takes a few minutes...
for %%t in (edge_tools_tests.py tools_tests.py cover_tests.py fuzz_tools.py) do call :runcheck %%t
python golden_tests.py --other-computer --report golden_report > checks_golden_tests.log 2>&1
if errorlevel 1 goto :goldenfailed
echo   passed: golden_tests.py
goto :checksdone
:goldenfailed
echo   FAILED: golden_tests.py - see checks_golden_tests.log and the pictures in the golden_report folder
set CHECKFAIL=1
:checksdone
if not "%CHECKFAIL%"=="1" goto :buildexe
echo.
echo At least one safety check failed. Attach the checks_*.log files to Claude, and the golden_report folder as a zip: right-click it, Send to, Compressed folder.
choice /c YN /n /m "Build the exe anyway? [Y/N] "
if errorlevel 2 goto :stopped

:buildexe
for /f %%v in ('python make_version_file.py') do set APPVER=%%v
pyinstaller --noconfirm --clean --onefile --windowed ^
    --collect-all tkinterdnd2 --name ComicPageCleaner-v%APPVER% --version-file version_info.txt ^
    --exclude-module matplotlib --exclude-module scipy --exclude-module skimage ^
    comic_cleaner_gui.py || goto :fail
if not exist "dist\ComicPageCleaner-v%APPVER%.exe" goto :nofile

echo.
echo ============================================================
echo  Done:  %~dp0dist\ComicPageCleaner-v%APPVER%.exe
echo ============================================================
pause
exit /b 0

:stopped
echo.
echo Nothing was built because a safety check failed.
pause
exit /b 1

:fail
echo.
echo The build failed - see the messages above.
pause
exit /b 1

:nofile
echo.
echo PyInstaller finished but dist\ComicPageCleaner-v%APPVER%.exe was not created. Scroll up for its messages.
pause
exit /b 1

:runcheck
python %~1 > "checks_%~1.log" 2>&1
if errorlevel 1 goto :runcheckfailed
echo   passed: %~1
exit /b 0
:runcheckfailed
echo   FAILED: %~1 - see checks_%~1.log
set CHECKFAIL=1
exit /b 0
