#!/usr/bin/env bash
# Point smartsinf.pages.dev at the current tunnel (data/tunnel.url) and deploy it to Cloudflare Pages.
# Runs wrangler from the folder whose settings name the Cloudflare account (WRANGLER_DIR).
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
WRANGLER_DIR="${WRANGLER_DIR:-$HOME/Documents/ElectiMath/SAT/dii-flow/cloudflare}"
TARGET=$(cat "$HERE/../../data/tunnel.url")
[ -n "$TARGET" ] || { echo "no tunnel address in data/tunnel.url"; exit 1; }
rm -rf "$HERE/site" && mkdir -p "$HERE/site"
sed "s#__TARGET__#${TARGET}#" "$HERE/worker.template.js" > "$HERE/site/_worker.js"
echo "<!doctype html><title>Smart Classroom</title>" > "$HERE/site/index.html"
cd "$WRANGLER_DIR"
npx --prefix . wrangler pages deploy "$HERE/site" --project-name smartsinf --branch main --commit-dirty=true
