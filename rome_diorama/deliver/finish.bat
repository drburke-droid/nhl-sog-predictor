@echo off
rem ------------------------------------------------------------------------------
rem  ROME - THE ETERNAL CITY - finishing script (Windows)
rem  Turns the rendered PNG frames into the final film:
rem    frames + soundtrack.wav + burned-in captions (Cinzel) + soft glow on fires and lamps + vignette + light grain
rem  Usage:   finish.bat [frames_dir] [start_frame]
rem  Default: finish.bat frames 1          (Blender output path "//frames/")
rem  Needs ffmpeg.exe on the PATH (e.g. "winget install Gyan.FFmpeg") or next to this file.
rem ------------------------------------------------------------------------------
setlocal
cd /d "%~dp0"
set "FRAMES=%~1"
if "%FRAMES%"=="" set "FRAMES=frames"
set "START=%~2"
if "%START%"=="" set "START=1"
set "FPS=24"
set "LOOK=format=gbrp,split[gA][gB];[gB]curves=all='0/0 0.86/0 1/1',gblur=sigma=28[gC];[gA][gC]blend=all_mode=screen:all_opacity=0.6,format=yuv444p,vignette=angle=PI/5:mode=forward,noise=c0s=3:c0f=t"
set "SUBS=subtitles=captions.ass:fontsdir=fonts"

where ffmpeg >nul 2>nul
if errorlevel 1 if not exist "%~dp0ffmpeg.exe" (
  echo ffmpeg was not found. Install it ^(winget install Gyan.FFmpeg^) or put ffmpeg.exe next to this script.
  if not defined NO_PAUSE pause
  exit /b 1
)

echo ^>^> rome_the_eternal_city.mp4 ^(with captions^)
ffmpeg -hide_banner -y -framerate %FPS% -start_number %START% -i "%FRAMES%\%%04d.png" -i soundtrack.wav -vf "%LOOK%,%SUBS%,format=yuv420p" -map 0:v:0 -map 1:a:0 -c:v libx264 -preset slow -crf 16 -pix_fmt yuv420p -c:a aac -b:a 320k -ar 48000 -shortest -movflags +faststart rome_the_eternal_city.mp4
if errorlevel 1 goto :fail

echo ^>^> rome_the_eternal_city_nocaptions.mp4
ffmpeg -hide_banner -y -framerate %FPS% -start_number %START% -i "%FRAMES%\%%04d.png" -i soundtrack.wav -vf "%LOOK%,format=yuv420p" -map 0:v:0 -map 1:a:0 -c:v libx264 -preset slow -crf 16 -pix_fmt yuv420p -c:a aac -b:a 320k -ar 48000 -shortest -movflags +faststart rome_the_eternal_city_nocaptions.mp4
if errorlevel 1 goto :fail

echo done.
if not defined NO_PAUSE pause
exit /b 0

:fail
echo ffmpeg reported an error - see above.
if not defined NO_PAUSE pause
exit /b 1
