@echo off
rem ------------------------------------------------------------------------------
rem  UNITED STATES - review animatic on the GPU (Windows)
rem
rem  Double-click it. It will:
rem    1. find Blender 5.3 and check that it can see the NVIDIA GPU
rem    2. render every 2nd film frame at 960p into frames\ - two Blender processes
rem       share the GPU, and finished frames are kept, so it resumes after a stop
rem    3. join the frames, soundtrack.m4a and captions.ass into preview_animatic.mp4
rem       (the one before is kept as preview_animatic_previous.mp4)
rem
rem  Usage:  render_preview.bat               the whole film
rem          render_preview.bat 15001 15400   only film frames 15001-15400, e.g. a quick test
rem
rem  A new usa_preview.blend starts a fresh set of frames by itself: the old ones are
rem  moved to frames_previous\. Progress is in frames\_progress.txt.
rem  Unattended runs: set NO_PAUSE=1 first, so it never waits for a key press.
rem ------------------------------------------------------------------------------
setlocal EnableExtensions
cd /d "%~dp0"
title USA review animatic - GPU render

set "SCENE=usa_preview.blend"
set "STEP=2"
set "RES=960"
set "SAMPLES=6"
set "WORKERS=2"
set "TRIES=3"

set "S=%~1"
set "E=%~2"
set "RANGE="
if not "%S%"=="" set "RANGE=--start %S%"
if not "%E%"=="" set "RANGE=%RANGE% --end %E%"

if not exist "%SCENE%" (
  echo %SCENE% was not found next to this script.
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
echo     render_preview.bat
goto :end_fail
:have_blender
echo Blender: "%BLENDER%"

rem ---- 2. make sure the GPU is used ---------------------------------------------
echo Checking the GPU...
"%BLENDER%" -b --factory-startup --python-exit-code 3 --python "%~dp0tools\preview_gpu.py" -- --check
if errorlevel 4 goto :old_blender
if errorlevel 3 goto :no_gpu
goto :gpu_ok
:old_blender
echo.
echo  This Blender is older than 5.3, the version the scene was saved in, and it could
echo  drop parts of the scene. Install Blender 5.3 from blender.org, or open a command
echo  window here and run
echo      set BLENDER=C:\path\to\blender-5.3\blender.exe
echo      render_preview.bat
goto :end_fail
:no_gpu
echo.
echo  WARNING: Blender cannot see an NVIDIA, AMD or Intel GPU, so it would render on the
echo  CPU, which takes many times longer. Update the graphics driver, or look at
echo  Blender: Edit - Preferences - System - Cycles Render Devices.
if defined NO_PAUSE goto :end_fail
choice /c YN /n /m "Render on the CPU anyway? [Y/N] "
if errorlevel 2 goto :end_fail
set "WORKERS=1"
:gpu_ok

set "FF="
if exist "%~dp0ffmpeg.exe" set "FF=%~dp0ffmpeg.exe"
if not defined FF for /f "delims=" %%F in ('where ffmpeg.exe 2^>nul') do if not defined FF set "FF=%%F"
if not defined FF (
  echo.
  echo NOTE: ffmpeg is not installed, so the frames cannot be joined into a video yet.
  echo       Install it while Blender renders - open another window and run
  echo           winget install Gyan.FFmpeg
  echo       then run render_preview.bat again once the frames are done.
)

rem ---- keep Windows awake while Blender or ffmpeg runs - no admin rights needed --
start "keep-awake" /min powershell -NoProfile -WindowStyle Hidden -Command "Add-Type -Name P -Namespace W -MemberDefinition '[DllImport(\"kernel32.dll\")] public static extern uint SetThreadExecutionState(uint f);'; [void][W.P]::SetThreadExecutionState([uint32]2147483649); Start-Sleep 120; while (Get-Process blender,ffmpeg -ErrorAction SilentlyContinue) { Start-Sleep 60 }" >nul 2>nul

rem ---- 3. render, retrying with one Blender process if something stops early -----
set "W=%WORKERS%"
set /a TRY=0
:render
set /a TRY+=1
echo.
echo ==== Rendering, attempt %TRY% of %TRIES% - finished frames are skipped ====
echo      Close this window to stop; run render_preview.bat again to carry on.
echo.
"%BLENDER%" -b --factory-startup "%SCENE%" --python "%~dp0tools\preview_gpu.py" -- %RANGE% --step %STEP% --res %RES% --samples %SAMPLES% --workers %W%
call :result
if not defined RANGE_MISSING goto :retry
if %RANGE_MISSING% EQU 0 goto :rendered
:retry
if %TRY% GEQ %TRIES% goto :render_failed
set "W=1"
goto :render

:render_failed
echo.
echo Some frames did not render. The first one missing is film frame %FIRST_MISSING%.
echo Run render_preview.bat again. If the same frame keeps failing, render only that
echo frame to see Blender's error:   render_preview.bat %FIRST_MISSING% %FIRST_MISSING%
goto :end_fail

:rendered
if %FILM_MISSING% EQU 0 goto :assemble
echo.
echo The frames asked for are done. The whole film still needs %FILM_MISSING% more frames:
echo run render_preview.bat with no numbers to render the rest, and the video is made then.
goto :end_ok

rem ---- 4. join frames, soundtrack and captions into the animatic ----------------
:assemble
if not defined FF for /f "delims=" %%F in ('where ffmpeg.exe 2^>nul') do if not defined FF set "FF=%%F"
if not defined FF (
  echo All frames are rendered, but ffmpeg was not found. Run   winget install Gyan.FFmpeg
  echo then run render_preview.bat again: it skips straight to making the video.
  goto :end_fail
)
echo.
echo ==== All frames rendered - making preview_animatic.mp4 ====
"%FF%" -hide_banner -loglevel error -y -framerate %FPS% -i "frames\%%05d.png" -i soundtrack.m4a -vf "scale=960:540:flags=lanczos,fps=24,vignette=angle=PI/5,subtitles=captions.ass:fontsdir=fonts,drawtext=fontfile=fonts/Cinzel-Regular.ttf:text='PREVIEW ANIMATIC  -  GPU, %RES%p, %SAMPLES% samples, %FPS% fps':x=14:y=12:fontsize=13:fontcolor=white@0.55" -map 0:v -map 1:a -c:v libx264 -preset medium -crf 20 -pix_fmt yuv420p -c:a aac -b:a 192k -shortest -movflags +faststart preview_animatic_new.mp4
if errorlevel 1 goto :ff_fail
if exist preview_animatic.mp4 move /y preview_animatic.mp4 preview_animatic_previous.mp4 >nul
move /y preview_animatic_new.mp4 preview_animatic.mp4 >nul
echo.
echo Done:  %~dp0preview_animatic.mp4
goto :end_ok

:ff_fail
echo ffmpeg reported an error - see above. The frames are kept.
goto :end_fail

rem ---- helpers --------------------------------------------------------------------
:result
rem  read RANGE_MISSING, FILM_MISSING, FIRST_MISSING and FPS from frames\_result.txt
set "RANGE_MISSING="
set "FILM_MISSING="
set "FIRST_MISSING="
set "FPS="
if not exist "frames\_result.txt" goto :eof
for /f "usebackq tokens=1,2 delims==" %%a in ("frames\_result.txt") do set "%%a=%%b"
goto :eof

:end_ok
title USA review animatic - finished
echo.
if not defined NO_PAUSE pause
exit /b 0

:end_fail
title USA review animatic - stopped
echo.
if not defined NO_PAUSE pause
exit /b 1
