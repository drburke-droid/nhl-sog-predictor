@echo off
rem ------------------------------------------------------------------------------
rem  Send this PC's rendered frames to the PC that will finish the film, so that this
rem  one can be shut down. Run it on the PC that ran render_from_end.bat, after closing
rem  that render window.
rem
rem  Easiest: drag the folder to send to onto this file. Or, in a command window:
rem      send_frames.bat E:\usa_frames                          (a USB drive)
rem      send_frames.bat \\OTHER-PC\usa_final_4k\frames         (the other PC's frames
rem                                                              folder, shared on the network)
rem
rem  Sent to a USB drive?  On the other PC, drag that folder onto merge_frames.bat.
rem  Sent straight into the other PC's frames folder?  Nothing more to do there.
rem  The other PC's render_all.bat skips these frames when it reaches them, renders the
rem  rest and then makes the films.
rem
rem  The newest few frames are left out, in case closing the render window cut one off
rem  half-written; the other PC renders them (a minute or two of its time).
rem  Run it again any time: it copies only what is missing or different.
rem ------------------------------------------------------------------------------
setlocal EnableExtensions
cd /d "%~dp0"
title Sending frames
set "DEST=%~1"
if "%DEST%"=="" goto :usage
set "DEST=%DEST:"=%"
if "%DEST:~-1%"=="\" set "DEST=%DEST:~0,-1%"
if "%DEST:~2%"=="" if "%DEST:~1,1%"==":" set "DEST=%DEST%\usa_frames"
rem  pointed at the other PC's kit folder rather than its frames folder? use its frames
if "%DEST:~0,2%"=="\\" if exist "%DEST%\frames\" set "DEST=%DEST%\frames"
for %%D in ("%DEST%") do set "DNAME=%%~nxD"

if /i "%DEST%"=="%~dp0frames" goto :own_folder
if not exist "frames\*.png" (
  echo There are no frames next to this script to send.
  goto :fail
)

tasklist /fi "imagename eq blender.exe" 2>nul | find /i "blender.exe" >nul
if not errorlevel 1 goto :still_rendering

if not exist "%DEST%\" mkdir "%DEST%" 2>nul
if not exist "%DEST%\" goto :no_dest

rem ---- leave out the 3 newest files: the frame that was rendering when the window was
rem      closed (an empty placeholder) and, in case one was being saved, the frames
rem      just before it
set /a NX=0
set /a NXZ=0
set "XF="
for /f "delims=" %%f in ('dir /b /a:-d /o:-d "frames\*.png"') do (
  call :exclude "%%f"
  if errorlevel 1 goto :excluded
)
:excluded

echo Sending this PC's frames to "%DEST%" ...
echo   left out for the other PC to render:%XF%
echo.
robocopy "frames" "%DEST%" *.png /MIN:1 /XO /XX /FFT /XF%XF% /MT:4 /R:3 /W:5 /NP /NDL /NFL /NJH
if errorlevel 8 goto :copy_failed

rem ---- check: list what would still be copied (should be nothing)
set "LEFT=0"
for /f %%n in ('robocopy "frames" "%DEST%" *.png /L /MIN:1 /XO /XX /FFT /XF%XF% /R:2 /W:2 /NJH /NJS /NDL /NC /NS /NP ^| find /c ".png"') do set "LEFT=%%n"
if not "%LEFT%"=="0" goto :not_all

rem ---- how many frames, and which
setlocal EnableDelayedExpansion
set /a CNT=0, LO=999999, HI=0
for %%F in ("frames\*.png") do if %%~zF GTR 0 (
  set "S=%%~nF"
  if "!S:~4,1!"=="" (set /a N=1!S!-10000) else (set /a N=!S!)
  set /a CNT+=1
  if !N! LSS !LO! set /a LO=!N!
  if !N! GTR !HI! set /a HI=!N!
)
endlocal & set "CNT=%CNT%" & set "LO=%LO%" & set "HI=%HI%"
set /a SENT=CNT-NXZ

echo.
echo ==== Done: %SENT% frames, %LO% to %HI%, are in "%DEST%" ====
echo It is safe to shut this PC down.
echo.
if "%DEST:~0,2%"=="\\" goto :said_network
echo Next, on the other PC: drag the %DNAME% folder from this USB drive onto
echo merge_frames.bat. Its render_all.bat can keep running while it copies.
goto :end_ok
:said_network
echo The other PC's render_all.bat uses these frames when it gets to them, renders the
echo few that were left out, and makes the films at the end. Nothing more to do there.
goto :end_ok

rem ---- helpers and messages ---------------------------------------------------------
:exclude
rem  add file %1 to the left-out list; NXZ counts the ones that hold a finished image
set /a NX+=1
set "XF=%XF% %~1"
for %%G in ("frames\%~1") do if %%~zG GTR 0 set /a NXZ+=1
if %NX% GEQ 3 exit /b 1
exit /b 0

:own_folder
echo That is this PC's own frames folder. Drag the USB drive's folder, or the other PC's
echo frames folder, onto send_frames.bat instead.
goto :fail

:still_rendering
echo Blender is still rendering on this PC. Close the render window first (the X at its
echo top right: only the frame in progress is lost), then run this again.
goto :fail

:no_dest
echo "%DEST%" cannot be reached. Check the USB drive letter or the network path.
goto :fail

:copy_failed
echo.
echo Some frames could not be copied (see above: the drive is full, or the connection
echo dropped). Fix that and run send_frames.bat again: it carries on where it stopped.
goto :fail

:not_all
echo.
echo %LEFT% frames are not in "%DEST%" yet. Run send_frames.bat again.
goto :fail

:usage
echo Drag the folder to send the frames to onto send_frames.bat, or run
echo     send_frames.bat E:\usa_frames
echo     send_frames.bat \\OTHER-PC\usa_final_4k\frames
:fail
echo.
pause
exit /b 1

:end_ok
echo.
pause
exit /b 0
