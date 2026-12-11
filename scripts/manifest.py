"""Checksums of the downloads.

    python scripts/manifest.py           writes data/raw_manifest.csv
    python scripts/manifest.py --check   compares data/raw with it

data/raw_manifest.csv, in git, lists the size and SHA-256 of every file that the stages read from
data/raw, so anyone can check that their downloads are the ones the results came from. --check ends
with an error if a listed file has different content; files not downloaded yet are only reported.
"""
import csv
import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor

from mangrove import paths

SOURCES = ("geoboundaries", "gmw", "worldcover", "hgmf", "gmw_v4112", "esa_composites")
MANIFEST = paths.ROOT / "data" / "raw_manifest.csv"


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


def main():
    local = local_files()
    if "--check" not in sys.argv:
        with open(MANIFEST, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["file", "bytes", "sha256"])
            w.writerows([name, size, h] for name, (size, h) in local.items())
        print(f"{len(local)} files, {sum(s for s, _ in local.values()) / 1e9:.1f} GB, listed in data/raw_manifest.csv")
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
    sys.exit(1 if different else 0)


if __name__ == "__main__":
    main()
