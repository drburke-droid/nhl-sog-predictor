@echo off
rem ------------------------------------------------------------------------------
rem  Copy rendered frames from another folder into this kit's frames\ folder, to put
rem  the two PCs' halves of the film together.
rem
rem  Easiest: drag the folder holding the frames onto this file. It can be
rem    - the other PC's frames, backed up to Google Drive: in File Explorer open
rem      Google Drive, then Other computers, the other PC's name, frames
rem    - a USB drive folder made by send_frames.bat, e.g. E:\usa_frames
rem    - the other PC's frames folder shared on the network, \\OTHER-PC\usa_final_4k\frames
rem  Or, in a command window:   merge_frames.bat "FOLDER"
rem
rem  Only frames this folder is missing are copied; frames already here are kept.
rem  Empty placeholders are skipped, and so are the 5 newest frames, in case one was
rem  half-written when the other PC stopped; render_all.bat renders those few here.
rem  You can run it while the other PC is still rendering and again later: each run
rem  copies only what is new.
rem  If render_all.bat is already running here, leave it running: it skips these
rem  frames when it reaches them and makes the films at the end. Otherwise
rem  double-click render_all.bat afterwards.
rem ------------------------------------------------------------------------------
setlocal EnableExtensions
cd /d "%~dp0"
title Merging frames
set "SRC=%~1"
if "%SRC%"=="" goto :usage
set "SRC=%SRC:"=%"
if "%SRC:~-1%"=="\" set "SRC=%SRC:~0,-1%"
if /i "%SRC%"=="%~dp0frames" goto :own_folder
if not exist "%SRC%\" goto :not_found
if not exist "%SRC%\*.png" goto :no_frames
if not exist "frames\" mkdir frames

rem ---- leave out the 5 newest frames there (see above)
set /a NX=0
set "XF="
for /f "delims=" %%f in ('dir /b /a:-d /o:-d "%SRC%\*.png" 2^>nul') do (
  call :exclude "%%f"
  if errorlevel 1 goto :excluded
)
:excluded

echo Copying the frames this folder is missing from
echo   "%SRC%"
echo   left out, to be rendered here:%XF%
echo From Google Drive this downloads several GB; it can take a while.
echo.
robocopy "%SRC%" "frames" *.png /XC /XN /XO /MIN:1 /XF%XF% /MT:8 /R:3 /W:10 /NP /NDL /NFL /NJH
if errorlevel 8 goto :copy_failed
set "N=0"
for /f %%n in ('dir /b "frames\*.png" 2^>nul ^| find /c /v ""') do set "N=%%n"
echo.
echo frames\ now holds %N% of the film's 19828 frames.
echo If render_all.bat is already running on this PC, leave it running: it skips these frames
echo when it reaches them, renders the rest and makes the films at the end.
echo Otherwise double-click render_all.bat: it renders any frame still missing, then makes the films.
echo.
pause
exit /b 0

:exclude
set /a NX+=1
set "XF=%XF% %~1"
if %NX% GEQ 5 exit /b 1
exit /b 0

:copy_failed
echo.
echo Some frames could not be copied (see above). Run merge_frames.bat again: it carries
echo on where it stopped. Any frame that never arrives is rendered here by render_all.bat.
goto :fail

:own_folder
echo That is this PC's own frames folder. Drag the other PC's frames folder onto
echo merge_frames.bat instead.
goto :fail

:not_found
echo "%SRC%" was not found.
goto :fail

:no_frames
echo There are no .png frames in "%SRC%".
goto :fail

:usage
echo Drag the folder holding the other PC's frames onto merge_frames.bat, or run
echo     merge_frames.bat "FOLDER"
echo   e.g. merge_frames.bat "G:\Other computers\My Computer (1)\frames"
echo        merge_frames.bat E:\usa_frames
:fail
echo.
pause
exit /b 1
