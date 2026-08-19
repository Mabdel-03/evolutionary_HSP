#!/usr/bin/env bash
# Preview your local copy:  ./serve.sh  [port]
# Then open  http://<this-host>:${PORT}/   (or use an SSH tunnel — see README.md)
PORT="${1:-8090}"
cd "$(dirname "$0")"
echo "serving $(pwd) on http://0.0.0.0:${PORT}/  (ctrl-c to stop)"
exec python3 -m http.server "$PORT" --bind 0.0.0.0
