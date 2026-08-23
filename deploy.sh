#!/usr/bin/env bash
# Publish this working copy to the live site at
#   https://54.160.228.98/mahmoud/evo-sim/
#
# The live site serves /home/ec2-user/website/public/ as static files, so publishing is
# a copy — no restart, no route change. What gets published is the BUILT single-file
# page (dist/index.html, produced by tools/build-page.mjs from index.html + src/), plus
# the results page (results-site/index.html) when one exists.
#
# Pipeline: build -> test -> publish -> md5-verify each published file.
# --skip-tests skips the test gate (use only for doc-only tweaks).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
DEST_DIR="/home/ec2-user/website/public/mahmoud/evo-sim"
BASE_URL="https://127.0.0.1/mahmoud/evo-sim"

echo "== build =="
node "$ROOT/tools/build-page.mjs"

if [ "${1:-}" != "--skip-tests" ]; then
  echo "== test gate (replay + invariants) =="
  (cd "$ROOT" && npm test --silent >/dev/null) || { echo "TESTS FAILED - not publishing" >&2; exit 1; }
  echo "tests green"
fi

publish_one() { # publish_one <src-file> <dest-rel-path>
  local src="$1" rel="$2"
  mkdir -p "$DEST_DIR/$(dirname "$rel")"
  cp "$src" "$DEST_DIR/$rel"
  local url="$BASE_URL/$rel"
  # directory-index URLs serve index.html
  case "$rel" in */index.html) url="$BASE_URL/${rel%index.html}";; index.html) url="$BASE_URL/";; esac
  local code
  code=$(curl -sk -o /dev/null -w '%{http_code}' "$url")
  if [ "$code" = "200" ] && \
     [ "$(md5sum < "$src" | cut -d' ' -f1)" = "$(curl -sk "$url" | md5sum | cut -d' ' -f1)" ]; then
    echo "published $rel  (HTTP $code, content verified)"
  else
    echo "PROBLEM publishing $rel: HTTP $code, or served content did not match" >&2
    exit 1
  fi
}

echo "== publish =="
publish_one "$ROOT/dist/index.html" "index.html"
if [ -f "$ROOT/results-site/index.html" ]; then
  publish_one "$ROOT/results-site/index.html" "results/index.html"
fi

echo "live: https://54.160.228.98/mahmoud/evo-sim/"
[ -f "$ROOT/results-site/index.html" ] && echo "results: https://54.160.228.98/mahmoud/evo-sim/results/"
exit 0
