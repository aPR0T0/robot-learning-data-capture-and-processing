#!/bin/bash
# keyframes.sh <file or URL> out.mp4 [fps]: keep only the I-frames, without re-encoding. From a URL only those bytes are read.
set -euo pipefail
C=$(ffprobe -v error -select_streams v:0 -show_entries stream=codec_name -of csv=p=0 "$1")
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
ffmpeg -y -v error -discard:v nokey -i "$1" -map 0:v:0 -c copy -bsf:v "${C}_mp4toannexb" -f "$C" "$T/k"
ffmpeg -y -v error -r "${3:-2}" -f "$C" -i "$T/k" -c copy -map_metadata -1 "$2"
