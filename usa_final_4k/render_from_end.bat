@echo off
rem ------------------------------------------------------------------------------
rem  UNITED STATES - FROM SEA TO SHINING SEA - render from the END of the film, for a
rem  second PC working toward the first one, which runs render_all.bat from the start.
rem
rem  Double-click it on the second PC. It renders 19828 back toward frame 1, 50 frames
rem  at a time (the same 50-frame blocks as render_all.bat: 19801-19828, 19751-19800 ...),
rem  in this folder's frames\ (a fresh Blender process for each block).
rem
rem  Usage:   render_from_end.bat            from 19828 down to frame 1
rem           render_from_end.bat 4001       from 19828 down to frame 4001, then stop
rem
rem  It stops by itself when the two PCs meet if it can see the first PC's frames folder,
rem  e.g. through a shared folder on the office network. In a command window run
rem      set OTHER_FRAMES=\\FIRST-PC\usa_final_4k\frames
rem      render_from_end.bat
rem  Without it, close this window once its frame numbers have dropped below the ones
rem  in the first PC's window.
rem  Or, through Google Drive: render_from_end_then_shutdown.bat sets OTHER_PROGRESS to a
rem  file in which fetch_from_drive.bat on the first PC keeps writing how far it has got.
rem
rem  Then put all the frames in one folder with merge_frames.bat and run render_all.bat
rem  there: it renders anything still missing and makes the films.
rem
rem  Stopped, crashed or rebooted?  Run it again: finished frames are kept.
rem  Blender installed somewhere unusual?  In a command window run
rem      set BLENDER=D:\Apps\Blender\blender.exe
rem  and then start render_from_end.bat from that same window.
rem ------------------------------------------------------------------------------
setlocal EnableExtensions
cd /d "%~dp0"
title United States - rendering from the end

set "SCENE=usa_diorama.blend"
set "FIRST=1"
set "LAST=19828"
set "CHUNK=50"
set "TRIES=3"

set "S=%~1"
if "%S%"=="" set "S=%FIRST%"
set "E=%LAST%"
set "LOW=%S%"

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
echo Blender was not found. Install Blender 5.3 from blender.org (the same version as on
echo the first PC), or open a command window here and run
echo     set BLENDER=C:\path\to\blender.exe
echo     render_from_end.bat
goto :end_fail
:have_blender
set "BVER="
for /f "tokens=1,2" %%a in ('""%BLENDER%" --factory-startup --version 2^>nul"') do if "%%a"=="Blender" if not defined BVER set "BVER=%%b"
echo Blender %BVER%: "%BLENDER%"
echo   Both PCs should run the same Blender version, so the two halves of the film match.

rem ---- 2. make sure the GPU is used ---------------------------------------------
echo Checking the GPU...
"%BLENDER%" -b --factory-startup --python-exit-code 3 --python "%~dp0tools\gpu_setup.py" -- --check
if errorlevel 4 goto :old_blender
if errorlevel 3 goto :no_gpu
goto :gpu_ok
:old_blender
echo.
echo  This Blender is older than 5.3, the version the scene was saved in. Install the same
echo  Blender 5.3 as on the first PC, or open a command window here and run
echo      set BLENDER=C:\path\to\blender-5.3\blender.exe
echo      render_from_end.bat
goto :end_fail
:no_gpu
echo.
echo  Blender cannot see the GPU. Update the NVIDIA driver (an RTX 50-series card needs a
echo  2025 or newer driver) and run this again.
goto :end_fail
:gpu_ok

if not defined OTHER_FRAMES goto :no_other
set "OTHER_FRAMES=%OTHER_FRAMES:"=%"
if exist "%OTHER_FRAMES%\" (
  echo Watching the first PC's frames in "%OTHER_FRAMES%": this PC stops when it reaches them.
) else (
  echo.
  echo WARNING: "%OTHER_FRAMES%" cannot be reached, so this PC will not know when it meets
  echo          the first one. Close this window when its frame numbers pass the first PC's.
  set "OTHER_FRAMES="
)
:no_other
if not defined OTHER_PROGRESS goto :no_progress
set "OTHER_PROGRESS=%OTHER_PROGRESS:"=%"
echo Reading how far the first PC has got from "%OTHER_PROGRESS%"
echo   (checked before every block: this PC stops when the first PC gets there).
:no_progress

rem ---- keep Windows awake while Blender runs - no admin rights needed ------------
start "keep-awake" /min powershell -NoProfile -WindowStyle Hidden -Command "Add-Type -Name P -Namespace W -MemberDefinition '[DllImport(\"kernel32.dll\")] public static extern uint SetThreadExecutionState(uint f);'; [void][W.P]::SetThreadExecutionState([uint32]2147483649); Start-Sleep 120; while (Get-Process blender,ffmpeg -ErrorAction SilentlyContinue) { Start-Sleep 60 }" >nul 2>nul

rem ---- 3. render 50-frame blocks from the end, retrying if Blender stops early ----
set /a TRY=0
:render
set /a TRY+=1
call :clean
echo.
echo ==== Rendering frames %E% down to %LOW%, attempt %TRY% of %TRIES% ====
echo      Finished frames are skipped. Close this window to stop; run it again to resume.
echo.
set /a CE=%E%
:chunk
set /a CS=((CE-1)/CHUNK)*CHUNK+1
if %CS% LSS %LOW% set /a CS=%LOW%
call :count %CS% %CE%
if %MISSING% EQU 0 goto :chunk_next
set "STARTED="
if defined OTHER_PROGRESS call :reached %CS%
if not defined STARTED if defined OTHER_FRAMES call :started "%OTHER_FRAMES%" %CS% %CE%
if defined STARTED goto :met
echo ---- frames %CS%-%CE%   (started at %TIME:~0,5%) ----
if defined P4 echo      the first PC has reached frame %P4%
"%BLENDER%" -b --factory-startup "%SCENE%" --python "%~dp0tools\gpu_setup.py" -s %CS% -e %CE% -a
call :clean
:chunk_next
set /a CE=CS-1
if %CE% GEQ %LOW% goto :chunk
goto :pass_done

:met
echo.
echo ---- The first PC has reached frames %CS%-%CE%: the two PCs have met. ----
set /a LOW=CE+1
set "MET=1"
echo      The first PC renders everything up to frame %CE%; this one stops here.

:pass_done
if %LOW% GTR %E% goto :range_done
call :count %LOW% %E%
if %MISSING% EQU 0 goto :range_done
if %TRY% LSS %TRIES% goto :render
echo.
echo %MISSING% frames between %LOW% and %E% did not render. The first one is frame %FIRSTMISS%.
echo Run render_from_end.bat again. If the same frame keeps failing, render just that frame
echo to see Blender's error:   render_all.bat %FIRSTMISS% %FIRSTMISS%
goto :end_fail

:range_done
echo.
if %LOW% LEQ %E% echo This PC has rendered frames %LOW%-%E%.
call :count %FIRST% %LAST%
if %MISSING% EQU 0 goto :all_here
echo.
echo  To finish the film, put every frame in one folder: on the PC that will make the films,
echo  run merge_frames.bat with the other PC's frames folder (a shared folder or a USB drive):
echo      merge_frames.bat \\OTHER-PC\usa_final_4k\frames
echo      merge_frames.bat E:\frames
echo  It copies only the frames that folder is missing. Then double-click render_all.bat
echo  there: it renders any frame still missing and makes the two films.
echo  (Copy the smaller set: usually the first PC's frames onto this one.)
goto :end_ok

:all_here
echo All %LAST% frames are in this folder - making the films.
set "NO_PAUSE=1"
call "%~dp0finish.bat" frames 1
if errorlevel 1 goto :end_fail
goto :end_ok

rem ---- helpers --------------------------------------------------------------------
:clean
rem  Blender writes an empty placeholder when it starts a frame. If it stopped in the
rem  middle of one, delete it so that frame is rendered again.
if not exist "frames\" goto :eof
for %%F in ("frames\*.png") do if %%~zF EQU 0 del "%%~fF"
goto :eof

:count
rem  MISSING = how many of frames %1..%2 are not on disk here; FIRSTMISS = the first of them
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

:reached
rem  STARTED = 1 if the first PC has reached frame %1: OTHER_PROGRESS holds the first frame
rem  it does not have yet (fetch_from_drive.bat writes it). P4 = that number.
set "STARTED="
set "P4="
if not exist "%OTHER_PROGRESS%" goto :eof
set /p P4=<"%OTHER_PROGRESS%"
echo(%P4%| findstr /r /x "[0-9][0-9]*" >nul || (set "P4=" & goto :eof)
if %P4% GEQ %1 set "STARTED=1"
goto :eof

:started
rem  STARTED = 1 if the other PC has begun any of frames %2..%3 in folder %1
rem  (a frame it is rendering right now shows as an empty placeholder file)
setlocal EnableDelayedExpansion
set "F="
for /l %%i in (%2,1,%3) do (
  set "N=000%%i"
  set "N=!N:~-4!"
  if %%i GEQ 10000 set "N=%%i"
  if exist "%~1\!N!.png" set "F=1"
)
endlocal & set "STARTED=%F%"
goto :eof

:end_ok
title United States - rendering from the end - finished
echo.
if not defined NO_PAUSE pause
exit /b 0

:end_fail
title United States - rendering from the end - stopped
echo.
if not defined NO_PAUSE pause
exit /b 1
