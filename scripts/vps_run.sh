#!/bin/bash
# For a VPS that belongs to someone else (a friend, say): THEY run this, entirely on their own
# machine. You never need their SSH access, and they never need yours or any file from you --
# everything this needs (code and data/processed/blocks.csv) comes from the public repo. Compare
# scripts/vps_deploy.sh, which drives all of this remotely over SSH, for a VPS that IS yours.
#
# What they do, start to finish:
#   1. Run this script once, on the VPS:
#        curl -fsSL https://raw.githubusercontent.com/mauricio04mh/mangrove-from-orbit/Feature/%236/own-composites-2018-2025/scripts/vps_run.sh | bash
#   2. Whenever they want, check progress with the command this script prints at the end.
#   3. Once it says 466/466 (100%), zip the results (command also printed below) and send the zip
#      back however's easiest for them (Drive, WeTransfer, email) -- that's the only manual step
#      left, since there's no SSH link to rsync it back through automatically.
#
# Needs: Docker (installed below if missing) and a normal Ubuntu/Debian VPS with at least ~6 GB
# free (see the Dockerfile for the measured memory reasoning). The container is capped at 4 GB of
# RAM so it can't ever take down whatever else runs on this machine -- an earlier, unbounded
# version of this once did exactly that on a shared VPS. If this VPS is dedicated to this job and
# has RAM to spare, running more than one block at once (own-composites 2018 2025 --parallel 2,
# say) is worth trying, but raise --memory here to match (~4 GB per --parallel slot) before you do.
set -euo pipefail

REPO=https://github.com/mauricio04mh/mangrove-from-orbit
BRANCH="Feature/#6/own-composites-2018-2025"
DIR=mangrove-from-orbit

if ! command -v docker >/dev/null; then
  echo "==> Instalando Docker..."
  curl -fsSL https://get.docker.com | sudo sh
fi

if [ ! -d "$DIR/.git" ]; then
  echo "==> Clonando el repositorio (público, no hace falta cuenta ni clave)..."
  command -v git >/dev/null || { sudo apt-get update -qq; sudo apt-get install -y -qq git; }
  git clone --branch "$BRANCH" "$REPO" "$DIR"
fi
cd "$DIR"

# Si ya se había corrido antes (por ejemplo para recoger un arreglo), trae lo último y no choques
# con el contenedor de la corrida anterior.
git fetch origin "$BRANCH" --quiet
git reset --hard "origin/$BRANCH" --quiet
sudo docker rm -f own-composites >/dev/null 2>&1 || true

echo "==> Construyendo la imagen (unos 2 minutos)..."
sudo docker build -t own-composites .
mkdir -p data/processed/composites data/interim

echo "==> Arrancando el contenedor (sigue corriendo aunque cierres esta sesión, y se reinicia"
echo "    solo si falla o si reinicias la VPS). Limitado a 4 GB de RAM, para que si algo se pasa"
echo "    de memoria se contenga ahí y nunca afecte a los demás servicios de esta máquina..."
sudo docker run -d --name own-composites --restart unless-stopped --memory=4g --memory-swap=4g \
  -v "$(pwd)/data/processed:/app/data/processed" -v "$(pwd)/data/interim:/app/data/interim" \
  own-composites 2018 2025

cat <<EOF

Arrancado. Son 466 archivos (233 bloques x 2018/2025) y puede tardar entre horas y un par de días.

Para ver el avance, en cualquier momento:
  cd $(pwd) && sudo docker run --rm --entrypoint python \\
    -v \$(pwd)/data/processed:/app/data/processed own-composites scripts/own_composites_status.py

Cuando diga 466/466 (100.0%), comprime los resultados y mándalos de vuelta (Drive, WeTransfer,
lo que sea más fácil):
  cd $(pwd)/data/processed/composites && zip -r own_composites.zip own_2018 own_2025
EOF
