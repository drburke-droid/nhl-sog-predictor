@echo off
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
rem  If it cannot read the first PC's progress, it renders down to frame 7501 at most
rem  and then does the same (render_from_end_then_shutdown.bat 5001 sets another limit).
rem ------------------------------------------------------------------------------
setlocal EnableExtensions
cd /d "%~dp0"
set "LIMIT=7501"
if not "%~1"=="" set "LIMIT=%~1"

rem ---- Google Drive for desktop: the drive (or folder) that holds "My Drive"
set "GD="
for %%L in (G H I J K L M N O P Q R S T U V W X Y Z D E F) do if not defined GD if exist "%%L:\My Drive\" set "GD=%%L:"
if not defined GD if exist "%USERPROFILE%\My Drive\" set "GD=%USERPROFILE%"
if not defined GD goto :no_drive
set "STATUS=%GD%\My Drive\usa_4k_render"
if not exist "%STATUS%\" mkdir "%STATUS%" 2>nul
set "OTHER_PROGRESS=%STATUS%\4060_progress.txt"
if exist "%OTHER_PROGRESS%" goto :render
echo.
echo NOTE: the first PC's progress file is not in Google Drive yet:
echo   "%OTHER_PROGRESS%"
echo Start fetch_from_drive.bat on the first PC. This PC renders meanwhile and checks again
echo before every block.
goto :render

:no_drive
echo.
echo WARNING: Google Drive for desktop was not found on this PC, so it cannot see how far
echo the first PC has got. It renders down to frame %LIMIT% and then shuts down.
echo Close this window now if that is not what you want.
timeout /t 60

:render
set "NO_PAUSE=1"
call "%~dp0render_from_end.bat" %LIMIT%
title United States - from the end - handing over

rem ---- tell the first PC (and you) that this one is done, then let Drive catch up
if defined GD (>"%STATUS%\5090_done.txt" echo Finished rendering %DATE% %TIME:~0,5%, shutting down 40 minutes later)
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
