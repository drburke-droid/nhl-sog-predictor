#!/bin/bash
# Encode one film's rendered frames: the film look over all of it (filmlook.py: faded
# warm print, halation, grain, gate weave, flicker, vignette), the title over the cold
# open (intro.py, the hockey film's title: made at the frames' size and rate if it is
# not there yet; INTRO=none for none, CHANNEL= for a name under the logo), laid on after
# the vignette and before the grain as in the hockey film, the sound (sound.py:
# audio/soundtrack_<pos>.mp3, timed to the race; MUSIC= for another, MUSIC=none for
# none), and a fade to black on the last second. How the race is scored is told by the
# stadium scoreboard in the render itself (scoreboard.py, race.py EXPLAIN).
#
#   greatest_race_football/encode.sh rb|wr|qb FRAMES_DIR [FPS] [OUT.mp4]
#
# rb is the running backs' film, wr the receivers', qb the quarterbacks' (throws.py). FPS is the rate the frames were
# rendered for: 30 for every frame, 15 for a --frame-step 2 preview (the title is made
# at that rate; the sound is timed to the race's own 30 fps clock either way).
# FILM_LOOK=0.5 halves the look, FILM_LOOK=0 drops it;
# CRF=16 for a bigger, cleaner master (grain is costly to encode).
# On a Windows ffmpeg without glob input or ffprobe, FRAMES_DIR can be a folder of
# frames named 00000.png, 00001.png ... and RES=WxH given in the environment.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
pos="$1"
frames="$2"
fps="${3:-30}"
out="${4:-greatest_of_their_day_${pos}.mp4}"
case "$pos" in rb|wr|qb) ;; *) echo "first argument: rb, wr or qb" >&2; exit 1 ;; esac
py="${PYTHON:-python3}"
files=("$frames"/*.png)
res="${RES:-$(ffprobe -v error -select_streams v:0 -show_entries stream=width,height -of csv=s=x:p=0 "${files[0]}")}"
fade=$("$py" -c "print(max(0.0, ${#files[@]} / $fps - 1.0))")
look=$("$py" "$here/filmlook.py" --graph "$res" --strength "${FILM_LOOK:-1}")
look="${look%\[out\]}"
if [ -n "${RES:-}" ]; then
    inputs=(-framerate "$fps" -i "$frames/%05d.png")
else
    inputs=(-framerate "$fps" -pattern_type glob -i "$frames/*.png")
fi
n_in=1
graph="[0:v]${look}"
intro="${INTRO:-$here/out/intro_${pos}_${res}_${fps}.mov}"
if [ "$intro" != none ]; then
    if [ ! -f "$intro" ]; then
        "$py" "$here/intro.py" --position "$pos" --res "$res" --fps "$fps" ${CHANNEL:+--channel "$CHANNEL"} >/dev/null
        intro="$here/out/intro_${pos}_${res}_${fps}.mov"
    fi
    inputs+=(-i "$intro")
    pre="${look%%,format=yuv444p,noise*}"          # the look up to the vignette; then the title; then the grain
    post="${look#"$pre",}"
    graph="[0:v]${pre}[pv];[${n_in}:v]format=rgba[t];[pv][t]overlay=0:0:eof_action=pass,${post}"
    n_in=$((n_in + 1))
fi
graph="${graph},fade=t=out:st=${fade}:d=1,setsar=1[out]"     # (the gate weave crops and scales back: square pixels)
music="${MUSIC:-$here/audio/soundtrack_${pos}.mp3}"
audio=()
if [ "$music" != none ] && [ -f "$music" ]; then
    inputs+=(-i "$music")
    audio=(-map "${n_in}:a" -c:a aac -b:a 256k -shortest)
fi
"${FFMPEG:-ffmpeg}" -y -loglevel error -stats "${inputs[@]}" -filter_complex "$graph" -map "[out]" "${audio[@]}" \
    -c:v libx264 -crf "${CRF:-20}" -tune grain -preset slow -movflags +faststart "$out"
echo "$out"
