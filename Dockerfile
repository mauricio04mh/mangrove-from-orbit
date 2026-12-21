# Runs scripts/own_composites.py (see its docstring, and docs/dataset-card.md) anywhere Docker is
# installed, without matching the host's Python/OS version by hand. Build and run from the repo root.
#
# --memory caps what this container can use (a Docker/cgroup limit, separate from and in addition
# to the Linux OOM killer) so a bad block, or too high a --parallel, can only ever take down this
# container -- never the host's other services, the way an unbounded container did once on a
# shared VPS. Budget ~2 GB per --parallel slot (one block-year building at once can hold several GB
# of scenes in memory before it medians them down) and raise --memory to match if you raise
# --parallel; the default below (--parallel 1, 2 GB) is the safe, already-tested baseline.
#
#   docker build -t own-composites .
#   docker run -d --name own-composites --restart unless-stopped --memory=2g --memory-swap=2g \
#     -v $(pwd)/data/processed:/app/data/processed -v $(pwd)/data/interim:/app/data/interim \
#     own-composites 2018 2025
#
# data/processed/blocks.csv (~92 KB, the one file kept out of the data/processed/ gitignore rule)
# must exist under the mounted data/processed/ before the container starts -- it's the only input
# this doesn't fetch itself, and a plain git clone already includes it.
#
# --restart unless-stopped means Docker relaunches the container on its own if it dies or the VPS
# reboots; own_composites.py skips files it already built, so that's safe. On a VPS that stays up,
# this replaces the sleep/wake-focused watchdog scripts/own_composites_watchdog.sh built for a
# laptop -- it isn't needed here.
#
# scripts/vps_deploy.sh drives all of this (setup/status/fetch/stop) over SSH from your laptop.
FROM python:3.12-slim

WORKDIR /app
# rasterio's wheel bundles GDAL itself but still dynamically links libexpat, missing from the
# slim base image (confirmed: ImportError: libexpat.so.1 without this).
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends libexpat1 \
    && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml requirements-own-composites.txt ./
COPY src ./src
RUN pip install --no-cache-dir -r requirements-own-composites.txt -e .
COPY scripts/own_composites.py scripts/esa_composites.py scripts/own_composites_status.py scripts/

ENTRYPOINT ["python", "scripts/own_composites.py"]
CMD ["2018", "2025"]
