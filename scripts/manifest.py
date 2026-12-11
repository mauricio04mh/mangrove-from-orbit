"""Checksums of the inputs.

    python scripts/manifest.py           writes data/raw_manifest.csv and data/remote_manifest.csv
    python scripts/manifest.py --check   compares data/raw and the remote files with them

data/raw_manifest.csv, in git, lists the size and SHA-256 of every file that the stages read from
data/raw. The ESA WorldCover composites are read straight from AWS (scripts/esa_composites.py), so
data/remote_manifest.csv lists instead the size and ETag of each of those files, for every block: the
ETag changes if ESA replaces a file. Anyone can check that their inputs are the ones the results came
from: --check ends with an error if a listed file has different content or a remote file has changed or
is gone; files not downloaded yet are only reported.
"""
import csv
import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor

import esa_composites
from mangrove import paths
from mangrove.dataset import load_blocks
from mangrove.download import head

SOURCES = ("geoboundaries", "gmw", "worldcover", "hgmf", "gmw_v4112")
MANIFEST = paths.ROOT / "data" / "raw_manifest.csv"
REMOTE_MANIFEST = paths.ROOT / "data" / "remote_manifest.csv"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def local_files():
    """{path under data/raw: (bytes, sha256)} of the downloaded files."""
    files = sorted(p for s in SOURCES for p in (paths.RAW / s).rglob("*") if p.is_file() and p.suffix != ".part")
    with ThreadPoolExecutor(8) as pool:
        hashes = list(pool.map(sha256, files))
    return {p.relative_to(paths.RAW).as_posix(): (p.stat().st_size, h) for p, h in zip(files, hashes)}


def remote_files():
    """{url: (bytes, etag)} of the ESA files of every block."""
    files = esa_composites.remote_files([r["block"] for r in load_blocks()])
    return {url: (size, etag) for url, size, etag in files.values()}


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    local = local_files()
    if "--check" not in sys.argv:
        write_csv(MANIFEST, ["file", "bytes", "sha256"], ([name, size, h] for name, (size, h) in local.items()))
        remote = remote_files()
        write_csv(REMOTE_MANIFEST, ["url", "bytes", "etag"], ([url, size, e] for url, (size, e) in remote.items()))
        print(f"{len(local)} files, {sum(s for s, _ in local.values()) / 1e9:.1f} GB, listed in data/raw_manifest.csv; "
              f"{len(remote)} remote files, {sum(s for s, _ in remote.values()) / 1e9:.1f} GB, "
              "in data/remote_manifest.csv")
        return
    with open(MANIFEST, encoding="utf-8") as f:
        listed = {r["file"]: (int(r["bytes"]), r["sha256"]) for r in csv.DictReader(f)}
    missing = sorted(set(listed) - set(local))
    different = sorted(n for n in set(listed) & set(local) if listed[n] != local[n])
    print(f"{len(listed)} files listed: {len(listed) - len(missing) - len(different)} match, "
          f"{len(different)} differ, {len(missing)} not downloaded")
    for name in different:
        print(f"   differs: {name}")
    for name in missing:
        print(f"   not downloaded: {name}")
    with open(REMOTE_MANIFEST, encoding="utf-8") as f:
        pinned = {r["url"]: (int(r["bytes"]), r["etag"]) for r in csv.DictReader(f)}
    with ThreadPoolExecutor(8) as pool:
        now = dict(zip(pinned, pool.map(head, pinned)))
    changed = sorted(url for url in pinned if now[url] != pinned[url])
    print(f"{len(pinned)} remote files listed: {len(pinned) - len(changed)} match, {len(changed)} changed or gone")
    for url in changed:
        print(f"   {'gone' if now[url] is None else 'changed'}: {url}")
    sys.exit(1 if different or changed else 0)


if __name__ == "__main__":
    main()
