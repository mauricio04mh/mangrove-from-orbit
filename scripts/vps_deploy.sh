#!/bin/bash
# One command, from your laptop, to build and run scripts/own_composites.py in Docker on a remote
# VPS -- and to check on it or bring the results back later. See the Dockerfile and
# docs/dataset-card.md for what it builds and why it moved off the laptop (the home network, and a
# VPN on it, kept stalling it: ~10% after 4 days).
#
# For a VPS someone else owns and you'd rather not get SSH access to (or give them yours), see
# scripts/vps_run.sh instead: they run it themselves, with nothing exchanged between you.
#
# Usage, from the repo root on your laptop:
#   scripts/vps_deploy.sh setup  usuario@host   primera vez: instala Docker si falta, construye la
#                                                imagen, arranca el contenedor
#   scripts/vps_deploy.sh status usuario@host   ve el avance
#   scripts/vps_deploy.sh fetch  usuario@host   trae los compuestos ya terminados a esta laptop
#   scripts/vps_deploy.sh stop   usuario@host   detiene y borra el contenedor
#
# Necesita de antemano:
#   - acceso SSH por llave a esa cuenta (tu llave pública en su authorized_keys)
#   - esa cuenta puede usar sudo sin pedir contraseña
#   - Ubuntu o Debian en la VPS, solo para el primer "setup" (instalar Docker); todo lo demás
#     corre dentro del contenedor, sin importar qué distro sea.
set -euo pipefail

CMD="${1:-}"
HOST="${2:-}"
BRANCH="Feature/#6/own-composites-2018-2025"
REPO=https://github.com/mauricio04mh/mangrove-from-orbit
REMOTE_DIR='~/mangrove-from-orbit'
IMAGE=own-composites

if [ -z "$CMD" ] || [ -z "$HOST" ]; then
  echo "Uso: $0 {setup|status|fetch|stop} usuario@host" >&2
  exit 1
fi

case "$CMD" in
  setup)
    echo "==> Instalando Docker (si falta), clonando y construyendo la imagen en $HOST..."
    ssh "$HOST" bash -s <<REMOTE
set -euo pipefail
if ! command -v docker >/dev/null; then
  curl -fsSL https://get.docker.com | sudo sh
fi
if [ ! -d "$REMOTE_DIR/.git" ]; then
  sudo apt-get update -qq
  sudo apt-get install -y -qq git
  git clone --branch "$BRANCH" "$REPO" "$REMOTE_DIR"
fi
cd "$REMOTE_DIR"
git fetch origin "$BRANCH" --quiet
git reset --hard "origin/$BRANCH" --quiet
sudo docker rm -f "$IMAGE" >/dev/null 2>&1 || true
sudo docker build -t "$IMAGE" .
mkdir -p data/processed/composites data/interim
REMOTE

    echo "==> Arrancando el contenedor (queda corriendo aunque cierres la sesión, se reinicia solo"
    echo "    si falla, y está limitado a 2 GB de RAM para no poder tocar nada más en esta máquina)..."
    ssh "$HOST" "cd $REMOTE_DIR && sudo docker run -d --name $IMAGE --restart unless-stopped \
      --memory=2g --memory-swap=2g \
      -v \$(pwd)/data/processed:/app/data/processed -v \$(pwd)/data/interim:/app/data/interim \
      $IMAGE 2018 2025"
    echo "Listo. '$0 status $HOST' para ver el avance."
    ;;

  status)
    ssh "$HOST" "cd $REMOTE_DIR && sudo docker run --rm --entrypoint python \
      -v \$(pwd)/data/processed:/app/data/processed $IMAGE scripts/own_composites_status.py"
    ;;

  fetch)
    echo "==> Trayendo los compuestos terminados..."
    mkdir -p data/processed/composites/own_2018 data/processed/composites/own_2025
    rsync -avz "$HOST:$REMOTE_DIR/data/processed/composites/own_2018/" data/processed/composites/own_2018/
    rsync -avz "$HOST:$REMOTE_DIR/data/processed/composites/own_2025/" data/processed/composites/own_2025/
    ;;

  stop)
    ssh "$HOST" "sudo docker stop $IMAGE && sudo docker rm $IMAGE" || true
    ;;

  *)
    echo "Comando desconocido: $CMD" >&2
    exit 1
    ;;
esac
