@echo off
rem ------------------------------------------------------------------------------
rem  ROME - THE ETERNAL CITY - render the whole film without opening Blender (Windows)
rem
rem  Double-click it. It will:
rem    1. find Blender and switch Cycles to the NVIDIA GPU (OptiX, else CUDA)
rem    2. render frames\0001.png ... 14088.png in the background, keeping the PC awake;
rem       a fresh Blender process takes over every 300 frames (a process that renders for
rem       many hours can start dropping parts of the scene)
rem    3. once every frame exists, run finish.bat to make the two .mp4 films
rem
rem  Usage:   render_all.bat              the whole film, frames 1-14088
rem           render_all.bat 1 600        only frames 1-600, e.g. the opening as a test
rem
rem  Stopped, crashed or rebooted?  Run it again: finished frames are kept and it
rem  carries on where it stopped.
rem  Blender installed somewhere unusual?  In a command window run
rem      set BLENDER=D:\Apps\Blender\blender.exe
rem  and then start render_all.bat from that same window.
rem ------------------------------------------------------------------------------
setlocal EnableExtensions
cd /d "%~dp0"
title Rome - The Eternal City - rendering

set "SCENE=rome_diorama.blend"
set "FIRST=1"
set "LAST=14088"
set "CHUNK=300"
set "TRIES=3"

set "S=%~1"
if "%S%"=="" set "S=%FIRST%"
set "E=%~2"
if "%E%"=="" set "E=%LAST%"

if not exist "%SCENE%" (
  echo %SCENE% was not found next to this script. Unzip the whole kit into one folder.
  goto :end_fail
)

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

rem ---- 2. make sure the GPU is used ---------------------------------------------
echo Checking the GPU...
"%BLENDER%" -b --factory-startup --python-exit-code 3 --python "%~dp0tools\gpu_setup.py" -- --check
if errorlevel 4 goto :old_blender
if errorlevel 3 goto :no_gpu
goto :gpu_ok
:old_blender
echo.
echo  This Blender is older than 5.3, the version the scene was saved in, and it could
echo  drop parts of the scene. Install Blender 5.3 from blender.org, or open a command
echo  window here and run
echo      set BLENDER=C:\path\to\blender-5.3\blender.exe
echo      render_all.bat
goto :end_fail
:no_gpu
echo.
echo  WARNING: Blender cannot see an NVIDIA, AMD or Intel GPU, so it would render on the
echo  CPU, which takes many times longer. Update the graphics driver, or look at
echo  Blender: Edit - Preferences - System - Cycles Render Devices.
choice /c YN /n /m "Render on the CPU anyway? [Y/N] "
if errorlevel 2 goto :end_fail
:gpu_ok

set "HAVE_FFMPEG="
where ffmpeg >nul 2>nul && set "HAVE_FFMPEG=1"
if exist "%~dp0ffmpeg.exe" set "HAVE_FFMPEG=1"
if not defined HAVE_FFMPEG (
  echo.
  echo NOTE: ffmpeg is not installed, so the frames cannot be joined into a film yet.
  echo       Install it while Blender renders: open another command window and run
  echo           winget install Gyan.FFmpeg
  echo       then double-click finish.bat once the frames are done.
)

rem ---- keep Windows awake while Blender or ffmpeg runs - no admin rights needed --
start "keep-awake" /min powershell -NoProfile -WindowStyle Hidden -Command "Add-Type -Name P -Namespace W -MemberDefinition '[DllImport(\"kernel32.dll\")] public static extern uint SetThreadExecutionState(uint f);'; [void][W.P]::SetThreadExecutionState([uint32]2147483649); Start-Sleep 120; while (Get-Process blender,ffmpeg -ErrorAction SilentlyContinue) { Start-Sleep 60 }" >nul 2>nul

rem ---- 3. render, retrying if Blender stops early -------------------------------
set /a TRY=0
:render
set /a TRY+=1
call :clean
echo.
echo ==== Rendering frames %S%-%E%, attempt %TRY% of %TRIES% ====
echo      Finished frames are skipped. Close this window to stop; run it again to resume.
echo.
set /a CS=%S%
:chunk
set /a CE=CS+CHUNK-1
if %CE% GTR %E% set /a CE=%E%
call :count %CS% %CE%
if %MISSING% EQU 0 goto :chunk_next
echo ---- frames %CS%-%CE% ----
"%BLENDER%" -b --factory-startup "%SCENE%" --python "%~dp0tools\gpu_setup.py" -s %CS% -e %CE% -a
call :clean
:chunk_next
set /a CS=CE+1
if %CS% LEQ %E% goto :chunk
call :count %S% %E%
if %MISSING% EQU 0 goto :range_done
if %TRY% LSS %TRIES% goto :render
echo.
echo %MISSING% frames between %S% and %E% did not render. The first one is frame %FIRSTMISS%.
echo Run render_all.bat again. If the same frame keeps failing, render just that frame
echo to see Blender's error:   render_all.bat %FIRSTMISS% %FIRSTMISS%
goto :end_fail

:range_done
echo.
echo Frames %S%-%E% are all rendered.
call :count %FIRST% %LAST%
if %MISSING% GTR 0 (
  echo The film still needs %MISSING% more frames. Run render_all.bat with no numbers to
  echo render the rest; the film is put together once all %LAST% frames exist.
  goto :end_ok
)

rem ---- 4. join the frames, soundtrack and captions into the films ---------------
echo.
echo ==== All %LAST% frames rendered - making the films ====
set "HAVE_FFMPEG="
where ffmpeg >nul 2>nul && set "HAVE_FFMPEG=1"
if exist "%~dp0ffmpeg.exe" set "HAVE_FFMPEG=1"
if not defined HAVE_FFMPEG (
  echo ffmpeg was not found in this window. If you installed it during the render,
  echo just double-click finish.bat now. Otherwise first run:  winget install Gyan.FFmpeg
  goto :end_fail
)
set "NO_PAUSE=1"
call "%~dp0finish.bat" frames 1
if errorlevel 1 goto :end_fail
echo.
echo Done:  %~dp0rome_the_eternal_city.mp4
echo        %~dp0rome_the_eternal_city_nocaptions.mp4
goto :end_ok

rem ---- helpers --------------------------------------------------------------------
:clean
rem  Blender writes an empty placeholder when it starts a frame. If it stopped in the
rem  middle of one, delete it so that frame is rendered again.
if not exist "frames\" goto :eof
for %%F in ("frames\*.png") do if %%~zF EQU 0 del "%%~fF"
goto :eof

:count
rem  MISSING = how many of frames %1..%2 are not on disk; FIRSTMISS = the first of them
setlocal EnableDelayedExpansion
set /a M=0
set "FM="
for /l %%i in (%1,1,%2) do (
  set "N=000%%i"
  set "N=!N:~-4!"
  if %%i GEQ 10000 set "N=%%i"
  if not exist "frames\!N!.png" (
    set /a M+=1
    if not defined FM set "FM=%%i"
  )
)
endlocal & set "MISSING=%M%" & set "FIRSTMISS=%FM%"
goto :eof

:end_ok
title Rome - The Eternal City - finished
echo.
pause
exit /b 0

:end_fail
title Rome - The Eternal City - stopped
echo.
pause
exit /b 1
