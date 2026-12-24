#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export BASE="http://10.129.15.2:$2"
name=MXFP8-20261217-${1}_profile
[[ ! -e outputs/$name.body ]]
curl -fsS -X POST "$BASE/start_profile"
trap 'curl -fsS -X POST "$BASE/stop_profile"' EXIT
bash run_t2va.sh "$name" 362 4
grep '200 OK' "headers/$name.hdr"
md5sum "outputs/$name.body" | tee "mxfp8_experiments/${1}_profile.md5"
