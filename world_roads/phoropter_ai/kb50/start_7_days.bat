@echo off
title KB-50S generation test (close this window to stop; start it again to resume)
cd /d "%~dp0"
echo The generation test is running. Leave this window open (you can minimise it).
echo Progress: runs_kb50\status.txt   ^|   To stop: close this window. To resume: double-click this file again.
echo.
py pbt.py %*
echo.
echo The run has stopped. Press any key to close this window.
pause >nul
