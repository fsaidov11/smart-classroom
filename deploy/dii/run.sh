#!/usr/bin/env bash
# Start (or restart) the lite copy on a small CPU-only server. Run from the folder that holds
# .env, data/ and models/ (the code is in ./src).
# Published on port 80 through the server's existing Traefik (only 22 and 80 pass the DII network):
#   http://smart.<server-ip>.nip.io   (nip.io turns that name into the server IP, no DNS setup needed)
# Set SC_HOST to use a real internal name instead, e.g. SC_HOST=smart.dii.local ./run.sh
set -euo pipefail
cd "$(dirname "$0")"
IP=$(hostname -I | awk '{print $1}')
HOST=${SC_HOST:-smart.$IP.nip.io}
NET=${SC_TRAEFIK_NET:-student-servers_web}
docker rm -f smart-classroom >/dev/null 2>&1 || true
docker run -d --name smart-classroom --restart unless-stopped \
  --user "$(id -u):$(id -g)" -e HOME=/tmp \
  --cpus 0.8 --memory 3g \
  -p 127.0.0.1:8080:8000 --env-file .env \
  -v "$PWD/data:/app/data" -v "$PWD/models:/app/models" \
  --network "$NET" \
  -l traefik.enable=true \
  -l "traefik.http.routers.smart-classroom.rule=Host(\`$HOST\`)" \
  -l traefik.http.routers.smart-classroom.entrypoints=web \
  -l traefik.http.services.smart-classroom.loadbalancer.server.port=8000 \
  -l "traefik.docker.network=$NET" \
  smart-classroom:lite
echo "started: http://$HOST"
