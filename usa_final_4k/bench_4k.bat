@echo off
rem ------------------------------------------------------------------------------
rem  UNITED STATES - time the 4K render presets on this PC's GPU (about 30-45 minutes)
rem  Renders 2 frames at each of 6 points in the film for each preset and writes
rem  bench\_bench.txt with the seconds per frame and the total render time each preset
rem  would take. Nothing else is changed; render_all.bat is not affected.
rem  Usage:   bench_4k.bat            presets B, F and Q
rem           bench_4k.bat B          one preset
rem ------------------------------------------------------------------------------
setlocal EnableExtensions
cd /d "%~dp0"
set "SCENE=usa_diorama.blend"
set "PRESETS=%~1"
if "%PRESETS%"=="" set "PRESETS=B,F,Q"
rem ---- 1. find Blender: BLENDER variable, then Blender 5.3 (installed, or unzipped in
rem      your user folder, Downloads or Desktop), PATH, newest install, Steam
if defined BLENDER set "BLENDER=%BLENDER:"=%"
if defined BLENDER if exist "%BLENDER%" goto :have_blender
set "BLENDER="
if exist "%ProgramFiles%\Blender Foundation\Blender 5.3\blender.exe" set "BLENDER=%ProgramFiles%\Blender Foundation\Blender 5.3\blender.exe"
if defined BLENDER goto :have_blender
for /d %%D in ("%USERPROFILE%\Blender*5.3*" "%USERPROFILE%\Downloads\blender-5.3*" "%USERPROFILE%\Desktop\blender-5.3*" "%LOCALAPPDATA%\Programs\Blender*5.3*") do (
  if exist "%%~D\blender.exe" set "BLENDER=%%~D\blender.exe"
  for /d %%E in ("%%~D\blender-5.3*") do if exist "%%~E\blender.exe" set "BLENDER=%%~E\blender.exe"
)
if defined BLENDER goto :have_blender
for /f "delims=" %%B in ('where blender.exe 2^>nul') do if not defined BLENDER set "BLENDER=%%B"
if defined BLENDER goto :have_blender
for /d %%D in ("%ProgramFiles%\Blender Foundation\Blender *") do if exist "%%~D\blender.exe" set "BLENDER=%%~D\blender.exe"
if defined BLENDER goto :have_blender
if exist "%ProgramFiles(x86)%\Steam\steamapps\common\Blender\blender.exe" set "BLENDER=%ProgramFiles(x86)%\Steam\steamapps\common\Blender\blender.exe"
if defined BLENDER goto :have_blender
echo Blender was not found. Install Blender 5.3 from blender.org, or open a command
echo window here and run
echo     set BLENDER=C:\path\to\blender.exe
echo     render_all.bat
goto :end_fail
:have_blender
echo Blender: "%BLENDER%"
"%BLENDER%" -b --factory-startup "%SCENE%" --python "%~dp0tools\bench_4k.py" -- --presets %PRESETS%
echo.
type bench\_bench.txt
:end_fail
if not defined NO_PAUSE pause
