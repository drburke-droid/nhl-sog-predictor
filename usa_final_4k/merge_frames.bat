@echo off
rem ------------------------------------------------------------------------------
rem  Copy rendered frames from another folder into this kit's frames\ folder, to put
rem  the two PCs' halves of the film together.
rem
rem  Easiest: drag the folder holding the frames onto this file. Or, in a command window:
rem           merge_frames.bat \\OTHER-PC\usa_final_4k\frames      (a shared folder)
rem           merge_frames.bat E:\usa_frames                       (a USB drive)
rem
rem  Only frames this folder is missing are copied; frames already here are kept.
rem  Empty placeholder files (frames that were still rendering) are skipped.
rem  Close the render window on the other PC first, so no frame is copied half-written.
rem  Then double-click render_all.bat here: it renders anything still missing and makes
rem  the two films. If render_all.bat is already running here, leave it running: it skips
rem  these frames when it reaches them and makes the films at the end.
rem ------------------------------------------------------------------------------
setlocal
cd /d "%~dp0"
set "SRC=%~1"
if "%SRC%"=="" goto :usage
set "SRC=%SRC:"=%"
if not exist "%SRC%\" (
  echo "%SRC%" was not found.
  goto :fail
)
if not exist "frames\" mkdir frames
echo Copying the frames this folder is missing from "%SRC%" ...
robocopy "%SRC%" "frames" *.png /XC /XN /XO /MIN:1 /R:2 /W:5 /NP /NDL /NFL /NJH
if errorlevel 8 goto :fail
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

:usage
echo Usage:   merge_frames.bat FOLDER
echo   e.g.   merge_frames.bat \\OTHER-PC\usa_final_4k\frames
echo          merge_frames.bat E:\usa_frames
:fail
echo.
pause
exit /b 1
