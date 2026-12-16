#!/bin/zsh
# Start the permanent Cloudflare Tunnel of Smart Classroom (after a restart of the computer).
# The tunnel ID is kept out of the public repo, in data/named_tunnel_id. Needs: wrangler signed in (wrangler login).
cd "$(dirname "$0")/../.." || exit 1
ID=$(cat data/named_tunnel_id 2>/dev/null) || { echo "no data/named_tunnel_id"; exit 1; }
WRANGLER_DIR="${WRANGLER_DIR:-$HOME/Documents/ElectiMath/SAT/dii-flow/cloudflare}"
nohup npx --prefix "$WRANGLER_DIR" wrangler tunnel run "$ID" > data/named_tunnel.log 2>&1 &
echo $! > data/named_tunnel.pid
echo "tunnel started (pid $(cat data/named_tunnel.pid)); log: data/named_tunnel.log"
