@echo off
rem ------------------------------------------------------------------------------
rem  UNITED STATES - FROM SEA TO SHINING SEA - finishing script (Windows)
rem  Turns the rendered 4K PNG frames into the final film:
rem    frames + soundtrack + burned-in captions (Cinzel) + vignette + light grain
rem  Usage:   finish.bat [frames_dir] [start_frame]
rem  Default: finish.bat frames 1          (Blender output path "//frames/")
rem  Needs ffmpeg.exe on the PATH (e.g. "winget install Gyan.FFmpeg") or next to this file.
rem  Encoding 4K takes a while (roughly 2-5 hours for both films, depending on the CPU);
rem  set PRESET=slow first for slightly smaller files, PRESET=fast for a quicker run.
rem ------------------------------------------------------------------------------
setlocal
cd /d "%~dp0"
set "FRAMES=%~1"
if "%FRAMES%"=="" set "FRAMES=frames"
set "START=%~2"
if "%START%"=="" set "START=1"
set "FPS=24"
if not defined PRESET set "PRESET=medium"
set "LOOK=format=yuv444p,vignette=angle=PI/5:mode=forward,noise=c0s=3:c0f=t"
set "SUBS=subtitles=captions.ass:fontsdir=fonts"

rem the soundtrack comes in two parts (GitHub takes files up to 100 MB): join them once
if not exist soundtrack.flac if exist soundtrack.flac.001 copy /b soundtrack.flac.001+soundtrack.flac.002 soundtrack.flac >nul
if not exist soundtrack.flac (
  echo soundtrack.flac was not found next to this script.
  if not defined NO_PAUSE pause
  exit /b 1
)

where ffmpeg >nul 2>nul
if errorlevel 1 if not exist "%~dp0ffmpeg.exe" (
  echo ffmpeg was not found. Install it ^(winget install Gyan.FFmpeg^) or put ffmpeg.exe next to this script.
  if not defined NO_PAUSE pause
  exit /b 1
)

echo ^>^> usa_from_sea_to_shining_sea.mp4 ^(with captions^)
ffmpeg -hide_banner -y -framerate %FPS% -start_number %START% -i "%FRAMES%\%%04d.png" -i soundtrack.flac -vf "%LOOK%,%SUBS%,format=yuv420p" -map 0:v:0 -map 1:a:0 -c:v libx264 -preset %PRESET% -crf 16 -pix_fmt yuv420p -c:a aac -b:a 320k -ar 48000 -shortest -movflags +faststart usa_from_sea_to_shining_sea.mp4
if errorlevel 1 goto :fail

echo ^>^> usa_from_sea_to_shining_sea_nocaptions.mp4
ffmpeg -hide_banner -y -framerate %FPS% -start_number %START% -i "%FRAMES%\%%04d.png" -i soundtrack.flac -vf "%LOOK%,format=yuv420p" -map 0:v:0 -map 1:a:0 -c:v libx264 -preset %PRESET% -crf 16 -pix_fmt yuv420p -c:a aac -b:a 320k -ar 48000 -shortest -movflags +faststart usa_from_sea_to_shining_sea_nocaptions.mp4
if errorlevel 1 goto :fail

echo done.
if not defined NO_PAUSE pause
exit /b 0

:fail
echo ffmpeg reported an error - see above.
if not defined NO_PAUSE pause
exit /b 1
