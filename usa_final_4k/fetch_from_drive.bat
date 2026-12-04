@echo off
rem ------------------------------------------------------------------------------
rem  Run this on the PC that renders from the start (render_all.bat), while the other
rem  PC renders from the end with render_from_end_then_shutdown.bat. Both PCs need
rem  Google Drive for desktop signed in to the same Google account, and the other
rem  PC's frames folder backed up to Google Drive.
rem
rem  Every 5 minutes it
rem    - writes how far this PC has got into My Drive\usa_4k_render\4060_progress.txt,
rem      so the other PC knows when they meet, stops, and shuts itself down;
rem    - copies the other PC's new frames from Google Drive into frames\. A frame that
rem      is already here is never replaced, and the 5 newest are left for later, in
rem      case one is still being saved.
rem  It stops by itself once every frame is here. Leave render_all.bat running in its
rem  own window: it skips the copied frames when it reaches them, renders any that are
rem  missing and makes the films at the end.
rem  Closed this window by mistake? Double-click it again: it carries on.
rem ------------------------------------------------------------------------------
setlocal EnableExtensions
cd /d "%~dp0"
title Fetching the other PC's frames from Google Drive
set "LAST=19828"

rem ---- Google Drive for desktop: the drive (or folder) that holds "My Drive"
set "GD="
for %%L in (G H I J K L M N O P Q R S T U V W X Y Z D E F) do if not defined GD if exist "%%L:\My Drive\" set "GD=%%L:"
if not defined GD if exist "%USERPROFILE%\My Drive\" set "GD=%USERPROFILE%"
if not defined GD goto :no_drive
set "STATUS=%GD%\My Drive\usa_4k_render"

rem ---- the other PC's frames: the backed-up computer whose frames folder has the last frame
set "SRC="
for /d %%C in ("%GD%\Other computers\*") do if exist "%%~fC\frames\%LAST%.png" set "SRC=%%~fC\frames"
if not defined SRC goto :no_src
if not exist "%STATUS%\" mkdir "%STATUS%" 2>nul
if not exist "frames\" mkdir frames
echo The other PC's frames:  "%SRC%"
echo Progress written to:    "%STATUS%\4060_progress.txt"
echo Leave this window and the render_all.bat window open.
echo.

set /a P=1
:loop
rem ---- how far this PC has got: P = the first frame of the first gap of 5 or more
call :progress
>"%STATUS%\4060_progress.txt" echo %P%
set /a DONE=P-1
echo [%DATE% %TIME:~0,5%] this PC has frames 1-%DONE%. Fetching the other PC's new frames...
if %P% GTR %LAST% goto :all_here

rem ---- copy the other PC's frames, leaving out its 5 newest
set /a NX=0
set "XF="
for /f "delims=" %%f in ('dir /b /a:-d /o:-d "%SRC%\*.png" 2^>nul') do (
  call :exclude "%%f"
  if errorlevel 1 goto :excluded
)
:excluded
robocopy "%SRC%" "frames" *.png /XC /XN /XO /MIN:1 /XF%XF% /MT:8 /R:2 /W:10 /NP /NDL /NFL /NJH /NJS >nul
if errorlevel 8 echo   Some frames did not copy this time; trying again in 5 minutes.
set "CNT=0"
for /f %%n in ('dir /b "frames\*.png" 2^>nul ^| find /c /v ""') do set "CNT=%%n"
echo   frames\ now holds %CNT% of %LAST% frames.
if %CNT% GEQ %LAST% goto :all_here
timeout /t 300 /nobreak >nul
goto :loop

:all_here
>"%STATUS%\4060_progress.txt" echo %LAST%
echo.
echo Every frame is here or being rendered. render_all.bat makes the films when it is done.
timeout /t 60 >nul
exit /b 0

rem ---- helpers ----------------------------------------------------------------------
:progress
rem  move P up past frames that exist (an empty placeholder means one being rendered)
if %P% GTR %LAST% goto :eof
call :name %P%
if exist "frames\%N%.png" (set /a P+=1 & goto :progress)
rem  P is missing: count the next 4 too; a single failed frame is not a gap
set /a M=0
for /l %%k in (1,1,4) do call :miss %%k
if %M% GEQ 4 goto :eof
set /a P+=1
goto :progress

:miss
set /a J=P+%1
if %J% GTR %LAST% (set /a M+=1 & goto :eof)
call :name %J%
if not exist "frames\%N%.png" set /a M+=1
goto :eof

:name
rem  N = file name of frame %1 (0001 ... 9999, 10000 ... 19828)
set "N=000%1"
set "N=%N:~-4%"
if %1 GEQ 10000 set "N=%1"
goto :eof

:exclude
set /a NX+=1
set "XF=%XF% %~1"
if %NX% GEQ 5 exit /b 1
exit /b 0

:no_drive
echo Google Drive for desktop was not found on this PC (no drive with a "My Drive"
echo folder). Install it from google.com/drive/download, sign in with the same Google
echo account as the other PC, and run this again. Or use a USB drive: see README_4K.txt.
goto :fail

:no_src
echo The other PC's frames were not found in Google Drive under
echo   "%GD%\Other computers"
echo (looking for a backed-up frames folder that holds %LAST%.png). Check in File Explorer
echo that Google Drive shows Other computers, then the other PC, then frames.
goto :fail

:fail
echo.
pause
exit /b 1
