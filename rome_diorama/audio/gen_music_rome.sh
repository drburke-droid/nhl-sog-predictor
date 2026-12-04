#!/bin/bash
# The original score in one request (587 s; a request may be up to 600 s): music_plan_rome.json -> music/score_rome.wav
cd "$(dirname "$0")"
mkdir -p music
[ -s music/score_rome.mp3 ] || curl -sS -D music/hdr_rome.txt -o music/score_rome.mp3 -w "music %{http_code} %{size_download}\n" \
  -X POST "https://api.elevenlabs.io/v1/music?output_format=mp3_44100_192" \
  -H "Content-Type: application/json" -H "xi-api-key: dummy" --data @music_plan_rome.json --max-time 1500
if [ $(stat -c %s music/score_rome.mp3) -lt 100000 ]; then head -c 600 music/score_rome.mp3; echo; mv music/score_rome.mp3 music/score_rome_error.txt; exit 1; fi
ffmpeg -v error -y -i music/score_rome.mp3 -ar 48000 -ac 2 -c:a pcm_f32le music/score_rome.wav
ffprobe -v error -show_entries format=duration -of csv=p=0 music/score_rome.wav
