#!/bin/bash
# The 18 new Rome sound effects (ElevenLabs sound generation), two at a time (the account's limit).
# Reads sfx_prompts_rome.tsv (name, seconds, prompt); skips any that already exist.
cd "$(dirname "$0")"
mkdir -p sfx req
gen() {  # name seconds "prompt"
  [ -s "sfx/$1.mp3" ] && { echo "$1 exists"; return; }
  python3 -c "import json,sys; print(json.dumps({'text': sys.argv[1], 'duration_seconds': float(sys.argv[2]), 'prompt_influence': 0.55}))" "$3" "$2" > req/sfx_$1.json
  for try in 1 2 3; do
    curl -sS -o "sfx/$1.mp3" -w "$1 %{http_code} %{size_download}\n" -X POST "https://api.elevenlabs.io/v1/sound-generation?output_format=mp3_44100_192" \
      -H "Content-Type: application/json" -H "xi-api-key: dummy" --data @req/sfx_$1.json --max-time 300
    [ $(stat -c %s "sfx/$1.mp3") -gt 8000 ] && return
    head -c 300 "sfx/$1.mp3"; echo; rm -f "sfx/$1.mp3"; sleep 15
  done
}
n=0
while IFS=$'\t' read -r name secs prompt; do
  [ -z "$name" ] && continue
  gen "$name" "$secs" "$prompt" &
  n=$((n+1)); [ $((n % 2)) -eq 0 ] && wait
done < sfx_prompts_rome.tsv
wait
echo SFXDONE
