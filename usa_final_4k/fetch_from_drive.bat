@echo off
rem  run inside a window that stays open, so any error message can be read
if "%USA_KEEP_OPEN%"=="1" goto :keep_open
set "USA_KEEP_OPEN=1"
cmd /k call "%~f0" %*
exit /b
:keep_open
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
rem
rem  It looks on every drive letter for Google Drive's "Other computers" folder. If it
rem  cannot find the other PC's frames, drag that frames folder onto this file, e.g.
rem      H:\Other computers\My Computer (1)\frames
rem  Closed this window by mistake? Double-click it again: it carries on.
rem ------------------------------------------------------------------------------
setlocal EnableExtensions
cd /d "%~dp0"
title Fetching the other PC's frames from Google Drive
set "LAST=19828"

rem ---- the other PC's frames: the folder dragged onto this file, or else the backed-up
rem      computer under "Other computers" (any drive letter) whose frames hold the last frame
set "SRC="
set "GD="
if "%~1"=="" goto :search
set "SRC=%~1"
set "GD=%~d1"
if "%SRC:~-1%"=="\" set "SRC=%SRC:~0,-1%"
goto :searched
:search
for %%L in (G H I J K L M N O P Q R S T U V W X Y Z D E F) do if not defined SRC call :find_src %%L:
:searched
if not defined SRC goto :no_src
if /i "%SRC%"=="%~dp0frames" goto :own_folder
if not exist "%SRC%\%LAST%.png" goto :no_src

rem ---- My Drive of the same Google account, for the progress file the other PC reads
set "MYD="
if exist "%GD%\My Drive\" set "MYD=%GD%\My Drive"
if not defined MYD if exist "%USERPROFILE%\My Drive\" set "MYD=%USERPROFILE%\My Drive"
set "STATUS="
if defined MYD set "STATUS=%MYD%\usa_4k_render"
if defined STATUS if not exist "%STATUS%\" mkdir "%STATUS%" 2>nul
if defined STATUS if not exist "%STATUS%\" set "STATUS="
if not exist "frames\" mkdir frames

echo The other PC's frames:  "%SRC%"
if defined STATUS echo Progress written to:    "%STATUS%\4060_progress.txt"
if not defined STATUS echo WARNING: "My Drive" was not found next to "Other computers", so the other PC
if not defined STATUS echo          cannot see how far this one has got. Frames are still fetched.
echo Leave this window and the render_all.bat window open.
echo.

set /a P=1
:loop
call :progress
if defined STATUS (>"%STATUS%\4060_progress.txt" echo %P%)
echo [%DATE% %TIME:~0,5%] this PC has reached frame %P%. Fetching the other PC's new frames...
if %P% GTR %LAST% goto :all_here

rem ---- leave out the 5 newest frames there, in case one is still being saved
set /a NX=0
set "XF="
pushd "%SRC%"
for /f "delims=" %%f in ('dir /b /a:-d /o:-d *.png 2^>nul') do (
  call :exclude "%%f"
  if errorlevel 1 goto :excluded
)
:excluded
popd
robocopy "%SRC%" "frames" *.png /XC /XN /XO /MIN:1 /XF%XF% /MT:8 /R:2 /W:10 /NP /NDL /NFL /NJH /NJS >nul
if errorlevel 8 echo   Some frames did not copy this time; trying again in 5 minutes.
set "CNT=0"
for /f %%n in ('dir /b "frames\*.png" 2^>nul ^| find /c /v ""') do set "CNT=%%n"
echo   frames\ now holds %CNT% of %LAST% frames.
if %CNT% GEQ %LAST% goto :all_here
timeout /t 300 /nobreak >nul
goto :loop

:all_here
if defined STATUS (>"%STATUS%\4060_progress.txt" echo %LAST%)
echo.
echo Every frame is here or being rendered. render_all.bat makes the films when it is done.
timeout /t 60 >nul
exit /b 0

rem ---- helpers ----------------------------------------------------------------------
:find_src
rem  %1 = a drive letter; look under its "Other computers" for a frames folder with the last frame
if not exist "%~1\Other computers\" goto :eof
for /d %%C in ("%~1\Other computers\*") do if exist "%%~fC\frames\%LAST%.png" (set "SRC=%%~fC\frames" & set "GD=%~1")
goto :eof

:progress
rem  P = the first frame of the first run of 5 missing frames on this PC (where render_all.bat is)
if %P% GTR %LAST% goto :eof
call :name %P%
if exist "frames\%N%.png" (set /a P+=1 & goto :progress)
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
rem  N = file name of frame %1 (0001 ... 9999, 10000 ...)
set "N=000%1"
set "N=%N:~-4%"
if %1 GEQ 10000 set "N=%1"
goto :eof

:exclude
set /a NX+=1
set "XF=%XF% %~1"
if %NX% GEQ 5 exit /b 1
exit /b 0

:own_folder
echo That is this PC's own frames folder. Drag the other PC's frames folder, from
echo Google Drive's Other computers, onto fetch_from_drive.bat instead.
goto :fail

:no_src
echo The other PC's frames were not found under "Other computers" in Google Drive
echo (looking for a backed-up frames folder that holds %LAST%.png).
echo Drag that frames folder onto fetch_from_drive.bat instead, e.g. from
echo   H:\Other computers\My Computer (1)\frames
goto :fail

:fail
echo.
pause
exit /b 1
