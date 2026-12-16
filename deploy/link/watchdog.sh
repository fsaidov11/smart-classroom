#!/bin/zsh
# Keeps the public link alive: every minute it checks the public link; when it fails twice in a row while the
# app itself works, it restarts the permanent tunnel (deploy/gateway/start_tunnel.sh).
# Run: nohup deploy/link/watchdog.sh > data/watchdog.log 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
LINK="${SC_PUBLIC_LINK:-$(cat data/public_link.txt 2>/dev/null)}"  # kept out of the public repo
[ -n "$LINK" ] || { echo "put the public link in data/public_link.txt"; exit 1; }
fails=0
while true; do
  code=$(curl -s -m 20 -o /dev/null -w "%{http_code}" "$LINK/api/proctor/rooms")
  local_ok=$(curl -s -m 5 -o /dev/null -w "%{http_code}" http://127.0.0.1:8000/api/proctor/rooms)
  if [ "$code" = 200 ]; then
    fails=0
  elif [ "$local_ok" = 200 ]; then  # the app works, the way in does not: the tunnel
    fails=$((fails + 1))
    echo "$(date '+%F %T') link $code (fail $fails)"
    if [ $fails -ge 2 ]; then
      echo "$(date '+%F %T') restarting the permanent tunnel"
      [ -f data/named_tunnel.pid ] && kill "$(cat data/named_tunnel.pid)" 2>/dev/null
      sleep 2
      deploy/gateway/start_tunnel.sh
      fails=0
      sleep 60
    fi
  fi
  sleep 60
done
