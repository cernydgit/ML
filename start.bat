@echo off
rem ==========================================================================
rem  mlfx - spusteni webove aplikace jednim klikem (dvojklik na start.bat)
rem
rem  1. pokud chybi uv, nainstaluje ho pres winget
rem  2. "uv sync" pripravi .venv (Python 3.12 + zavislosti, poprve i PyTorch)
rem  3. spusti Streamlit na http://localhost:8501, prohlizec se otevre sam
rem
rem  start.bat --setup   jen pripravi prostredi, aplikaci nespusti
rem  Ukonceni aplikace: zavrit toto okno nebo Ctrl+C.
rem ==========================================================================
setlocal
cd /d "%~dp0"
set "URL=http://localhost:8501"
set "PATH=%LOCALAPPDATA%\Microsoft\WinGet\Links;%LOCALAPPDATA%\Microsoft\WinGet\Packages\astral-sh.uv_Microsoft.Winget.Source_8wekyb3d8bbwe;%USERPROFILE%\.local\bin;%PATH%"

if /i "%~1"=="--setup" goto uv

rem --- uz bezi? jen otevrit prohlizec ---------------------------------------
curl.exe -s -f -o nul "%URL%/_stcore/health" 2>nul
if not errorlevel 1 (
  echo Aplikace uz bezi, oteviram %URL%
  start "" "%URL%"
  exit /b 0
)

:uv
where uv >nul 2>nul
if not errorlevel 1 goto sync
echo [1/3] Instaluji uv (spravce Pythonu a balicku) pres winget...
winget install --id astral-sh.uv --exact
where uv >nul 2>nul
if not errorlevel 1 goto sync
echo.
echo CHYBA: uv se nepodarilo najit ani nainstalovat.
echo Nainstaluj ho podle https://docs.astral.sh/uv/getting-started/installation/
echo a spust start.bat znovu.
pause
exit /b 1

:sync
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

rem Streamlit se pri prvnim spusteni pta na e-mail; prazdny credentials.toml to preskoci.
if not exist "%USERPROFILE%\.streamlit\credentials.toml" (
  if not exist "%USERPROFILE%\.streamlit" mkdir "%USERPROFILE%\.streamlit"
  > "%USERPROFILE%\.streamlit\credentials.toml" echo [general]
  >> "%USERPROFILE%\.streamlit\credentials.toml" echo email = ""
)

echo [3/3] Spoustim aplikaci na %URL% ...
echo       (okno nech otevrene; zavrenim nebo Ctrl+C aplikaci ukoncis)
uv run streamlit run app/Home.py --server.port 8501
if errorlevel 1 pause
