#!/bin/bash
# Bootstraps a fresh Ubuntu/Debian VPS to run scripts/own_composites.py. Run on the VPS itself,
# once, right after creating it:
#
#   curl -fsSL https://raw.githubusercontent.com/mauricio04mh/mangrove-from-orbit/Feature/%236/own-composites-2018-2025/scripts/vps_setup.sh | bash
#
# or, if you already cloned the repo some other way, just `bash scripts/vps_setup.sh` from its root.
#
# What it does NOT do (see the PR description / chat for the full checklist):
#   - rent the VPS itself (that's a paid action only you can take)
#   - copy data/processed/blocks.csv (92 KB, gitignored on purpose -- scp it up separately)
#   - start the job or copy the finished composites back down
set -euo pipefail

REPO=https://github.com/mauricio04mh/mangrove-from-orbit
BRANCH="Feature/#6/own-composites-2018-2025"

if [ ! -f scripts/own_composites.py ]; then
  sudo apt-get update -qq
  sudo apt-get install -y -qq python3-venv git
  git clone --branch "$BRANCH" "$REPO" mangrove-from-orbit
  cd mangrove-from-orbit
fi

python3 -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -r requirements-own-composites.txt

mkdir -p data/processed data/interim

echo
echo "Listo. Antes de arrancar:"
echo "  1. Copia data/processed/blocks.csv desde tu laptop, por ejemplo:"
echo "       scp data/processed/blocks.csv USUARIO@ESTA_VPS:$(pwd)/data/processed/"
echo "  2. Arranca el job en una sesión que sobreviva a que cierres el SSH, por ejemplo:"
echo "       tmux new -s composites"
echo "       .venv/bin/python scripts/own_composites.py 2018 2025 --parallel 4 >> data/interim/own_composites.log 2>&1"
echo "     (Ctrl+B, D para salir de tmux sin matar el job; 'tmux attach -t composites' para volver)"
echo "  3. Para ver el avance: .venv/bin/python scripts/own_composites_status.py --watch"
echo "  4. Cuando termine, trae los compuestos de vuelta, por ejemplo:"
echo "       rsync -avz USUARIO@ESTA_VPS:$(pwd)/data/processed/composites/own_2018 data/processed/composites/"
echo "       rsync -avz USUARIO@ESTA_VPS:$(pwd)/data/processed/composites/own_2025 data/processed/composites/"
