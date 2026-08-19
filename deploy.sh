#!/usr/bin/env bash
# Publish this working copy to the live site at
#   https://54.160.228.98/mahmoud/evo-sim/
#
# The live site serves /home/ec2-user/website/public/ as static files, so
# publishing is just a copy — no restart, no route change. Run this whenever
# you want your edits to go public.
set -euo pipefail

SRC="$(cd "$(dirname "$0")" && pwd)/index.html"
DEST_DIR="/home/ec2-user/website/public/mahmoud/evo-sim"

[ -f "$SRC" ] || { echo "no index.html at $SRC" >&2; exit 1; }

mkdir -p "$DEST_DIR"
cp "$SRC" "$DEST_DIR/index.html"

code=$(curl -sk -o /dev/null -w '%{http_code}' https://127.0.0.1/mahmoud/evo-sim/)
if [ "$code" = "200" ] && \
   [ "$(md5sum < "$SRC" | cut -d' ' -f1)" = "$(curl -sk https://127.0.0.1/mahmoud/evo-sim/ | md5sum | cut -d' ' -f1)" ]; then
  echo "published -> https://54.160.228.98/mahmoud/evo-sim/  (HTTP $code, content verified)"
else
  echo "PROBLEM: served HTTP $code, or content did not match what was copied" >&2
  exit 1
fi
