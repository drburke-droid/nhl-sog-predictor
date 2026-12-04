@echo off
rem  run inside a window that stays open, so any error message can be read
if "%USA_KEEP_OPEN%"=="1" goto :keep_open
set "USA_KEEP_OPEN=1"
cmd /k call "%~f0" %*
exit /b
:keep_open
rem ------------------------------------------------------------------------------
rem  Run this on the PC that renders from the end, instead of render_from_end.bat, when
rem  the first PC runs fetch_from_drive.bat. Both PCs need Google Drive for desktop
rem  signed in to the same Google account, with this PC's frames folder backed up.
rem
rem  It renders from the end of the film toward the start, as render_from_end.bat does.
rem  Before each 50-frame block it reads how far the first PC has got (fetch_from_drive.bat
rem  writes it to My Drive\usa_4k_render). When the first PC has reached the block, it
rem  stops, waits 30 minutes so Google Drive can finish uploading its last frames, and
rem  shuts this PC down, with a 10-minute warning. To cancel the shutdown, open a
rem  command window and run:   shutdown /a
rem
rem  It finds the progress file on whichever drive letter Google Drive uses. If it cannot
rem  read the first PC's progress, it renders down to frame 7501 at most and then does
rem  the same (render_from_end_then_shutdown.bat 5001 sets another limit).
rem ------------------------------------------------------------------------------
setlocal EnableExtensions
cd /d "%~dp0"
set "LIMIT=7501"
if not "%~1"=="" set "LIMIT=%~1"

rem ---- the first PC's progress file, My Drive\usa_4k_render\4060_progress.txt, on
rem      whichever drive letter Google Drive for desktop uses (or in the user folder).
rem      Waits up to 10 minutes for it to arrive.
set "REL=My Drive\usa_4k_render\4060_progress.txt"
set "OTHER_PROGRESS="
set /a TRIES=0
:look
for %%L in (G H I J K L M N O P Q R S T U V W X Y Z D E F) do if not defined OTHER_PROGRESS if exist "%%L:\%REL%" set "OTHER_PROGRESS=%%L:\%REL%"
if not defined OTHER_PROGRESS if exist "%USERPROFILE%\%REL%" set "OTHER_PROGRESS=%USERPROFILE%\%REL%"
if defined OTHER_PROGRESS goto :found
set /a TRIES+=1
if %TRIES% GTR 20 goto :no_progress
if %TRIES% GTR 1 goto :wait
echo Looking in Google Drive for the first PC's progress file,
echo   %REL%
echo which fetch_from_drive.bat on the first PC writes. Waiting up to 10 minutes for it...
:wait
timeout /t 30 /nobreak >nul
goto :look

:found
for %%F in ("%OTHER_PROGRESS%") do set "STATUS=%%~dpF"
set "STATUS=%STATUS:~0,-1%"
set /p P4=<"%OTHER_PROGRESS%"
echo Found the first PC's progress: "%OTHER_PROGRESS%"
echo   It has reached frame %P4%.
goto :render

:no_progress
set "STATUS="
echo.
echo WARNING: the first PC's progress file did not turn up in Google Drive, so this PC cannot
echo see how far the first PC has got. It renders down to frame %LIMIT% and then shuts down.
echo Close this window now if that is not what you want: start fetch_from_drive.bat on the
echo first PC, wait until it says "Progress written to", then run this again.
timeout /t 60

:render
set "NO_PAUSE=1"
call "%~dp0render_from_end.bat" %LIMIT%
title United States - from the end - handing over

rem ---- tell the first PC (and you) that this one is done, then let Drive catch up
if defined STATUS (>"%STATUS%\5090_done.txt" echo Finished rendering %DATE% %TIME:~0,5%, shutting down 40 minutes later)
echo.
echo ==== Rendering on this PC is finished. ====
echo Waiting 30 minutes so Google Drive can finish uploading the last frames, then this PC
echo shuts down (with a 10-minute warning). Close this window now to keep it on.
powershell -NoProfile -Command "Add-Type -Name P -Namespace W -MemberDefinition '[DllImport(\"kernel32.dll\")] public static extern uint SetThreadExecutionState(uint f);'; [void][W.P]::SetThreadExecutionState([uint32]2147483649); Start-Sleep 1800"
shutdown /s /t 600 /c "The 4K render on this PC is finished. It shuts down in 10 minutes. To cancel: shutdown /a"
if errorlevel 1 goto :no_shutdown
echo This PC shuts down in 10 minutes. To cancel, open a command window and run:  shutdown /a
timeout /t 900 >nul
exit /b 0

:no_shutdown
echo Windows did not accept the shutdown command. The render is finished; shut this PC
echo down by hand.
pause
exit /b 1
