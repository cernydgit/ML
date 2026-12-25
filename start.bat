@echo off
rem ==========================================================================
rem  mlfx - spusteni webove aplikace jednim klikem (dvojklik na start.bat)
rem
rem  1. pokud chybi uv, nainstaluje ho (winget, jinak oficialni instalator)
rem  2. "uv sync" pripravi .venv (Python 3.12 + zavislosti, poprve i PyTorch)
rem  3. spusti Streamlit na http://localhost:8501 a otevre prohlizec
rem
rem  start.bat --setup   jen pripravi prostredi, aplikaci nespusti
rem  Ukonceni aplikace: zavrit toto okno nebo Ctrl+C.
rem ==========================================================================
setlocal
cd /d "%~dp0"
set "URL=http://localhost:8501"
set "HEALTH=%URL%/_stcore/health"
set "PATH=%USERPROFILE%\.local\bin;%LOCALAPPDATA%\Microsoft\WinGet\Links;%PATH%"

rem --- uz bezi? jen otevrit prohlizec -------------------------------------
if /i not "%~1"=="--setup" (
  powershell -NoProfile -Command "try { Invoke-WebRequest '%HEALTH%' -UseBasicParsing -TimeoutSec 2 | Out-Null; exit 0 } catch { exit 1 }"
  if not errorlevel 1 (
    echo Aplikace uz bezi, oteviram %URL%
    start "" "%URL%"
    exit /b 0
  )
)

rem --- uv -----------------------------------------------------------------
where uv >nul 2>nul
if errorlevel 1 (
  echo [1/3] Instaluji uv ^(spravce Pythonu a balicku^)...
  where winget >nul 2>nul
  if not errorlevel 1 (
    winget install --id astral-sh.uv -e --silent --accept-package-agreements --accept-source-agreements
  )
  where uv >nul 2>nul
  if errorlevel 1 (
    powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
  )
  where uv >nul 2>nul
  if errorlevel 1 (
    echo.
    echo CHYBA: uv se nepodarilo nainstalovat. Nainstaluj ho rucne: https://docs.astral.sh/uv/
    pause
    exit /b 1
  )
) else (
  echo [1/3] uv je nainstalovany.
)

rem --- virtualni prostredi --------------------------------------------------
echo [2/3] Pripravuji prostredi (.venv). Poprve se stahuje Python a PyTorch, muze to trvat nekolik minut...
uv sync
if errorlevel 1 (
  echo.
  echo CHYBA: uv sync selhal, podrobnosti jsou vyse.
  pause
  exit /b 1
)

if /i "%~1"=="--setup" (
  echo Prostredi je pripravene. Aplikaci spustis dvojklikem na start.bat.
  exit /b 0
)

rem --- aplikace -------------------------------------------------------------
echo [3/3] Spoustim aplikaci na %URL% ...
echo       (okno nech otevrene; zavrenim nebo Ctrl+C aplikaci ukoncis)
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "for ($i = 0; $i -lt 120; $i++) { try { Invoke-WebRequest '%HEALTH%' -UseBasicParsing -TimeoutSec 1 | Out-Null; Start-Process '%URL%'; break } catch { Start-Sleep -Seconds 1 } }"
uv run streamlit run app/Home.py --server.headless true --server.port 8501
if errorlevel 1 pause
