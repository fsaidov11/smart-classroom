#!/bin/zsh
# Keeps the public link alive. A free Cloudflare quick tunnel can be dropped by Cloudflare at any time
# ("Tunnel not found", the link shows error 530) while cloudflared keeps running. Every minute this checks the
# public link; after two failures in a row it starts a new tunnel and points the short link at it.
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
      echo "$(date '+%F %T') restarting the tunnel"
      [ -f data/tunnel.pid ] && kill "$(cat data/tunnel.pid)" 2>/dev/null
      sleep 2
      nohup cloudflared tunnel --no-autoupdate --url http://127.0.0.1:8000 > data/tunnel.log 2>&1 &
      echo $! > data/tunnel.pid
      url=""
      for i in {1..30}; do
        url=$(grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' data/tunnel.log | head -1)
        [ -n "$url" ] && break
        sleep 1
      done
      if [ -n "$url" ]; then
        echo "$url" > data/tunnel.url
        sleep 15  # let the new name reach DNS
        (cd deploy/link && ./update_link.sh > /dev/null 2>&1) && echo "$(date '+%F %T') link now -> $url"
      fi
      fails=0
      sleep 60
    fi
  fi
  sleep 60
done
