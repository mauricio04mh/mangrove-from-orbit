import gzip
import http.client
import io
import shutil
import urllib.error
import urllib.request
import zipfile

from pystac_client import Client

EARTH_SEARCH = "https://earth-search.aws.element84.com/v1"
S2_COLLECTION = "sentinel-2-c1-l2a"
RETRIES = 5
NETWORK_ERRORS = (OSError, http.client.HTTPException)
# Some servers (Harvard Dataverse, for one) turn away Python's default User-Agent
HEADERS = {"User-Agent": "open-data-fetch/0.1"}


class HTTPRangeFile(io.RawIOBase):
    """Read-only remote file that only requests the bytes that are read."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        head = urllib.request.urlopen(urllib.request.Request(url, method="HEAD", headers=HEADERS))
        self.size = int(head.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = [offset, self.pos + offset, self.size + offset][whence]
        return self.pos

    def readinto(self, buf):
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(buf), self.size) - 1
        req = urllib.request.Request(self.url, headers={**HEADERS, "Range": f"bytes={self.pos}-{end}"})
        for attempt in range(RETRIES):
            try:
                data = urllib.request.urlopen(req, timeout=60).read()
                break
            except NETWORK_ERRORS:
                if attempt == RETRIES - 1:
                    raise
        buf[: len(data)] = data
        self.pos += len(data)
        return len(data)


def fetch(url, dest):
    """Download url to dest once. A dropped connection resumes from the bytes already saved,
    and an unfinished download never stays under the final name."""
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(RETRIES):
        done = part.stat().st_size if part.exists() else 0
        req = urllib.request.Request(url, headers={**HEADERS, **({"Range": f"bytes={done}-"} if done else {})})
        try:
            with urllib.request.urlopen(req, timeout=60) as response:
                # 206 means the server sent only the missing bytes; otherwise start over
                with open(part, "ab" if response.status == 206 else "wb") as f:
                    shutil.copyfileobj(response, f, 1 << 20)
            break
        except urllib.error.HTTPError as e:  # the server answered: only its own failures are worth a retry
            if e.code < 500 or attempt == RETRIES - 1:
                raise
        except NETWORK_ERRORS:
            if attempt == RETRIES - 1:
                raise
    part.replace(dest)
    return dest


def head(url):
    """Size in bytes and ETag of a remote file, or None if the server does not have it (404)."""
    req = urllib.request.Request(url, method="HEAD", headers=HEADERS)
    for attempt in range(RETRIES):
        try:
            with urllib.request.urlopen(req, timeout=60) as response:
                return int(response.headers["Content-Length"]), response.headers["ETag"].strip('"')
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if e.code < 500 or attempt == RETRIES - 1:
                raise
        except NETWORK_ERRORS:
            if attempt == RETRIES - 1:
                raise


def fetch_gunzip(url, dest):
    """Download a .gz file and keep only its decompressed content at dest."""
    if dest.exists():
        return dest
    gz = fetch(url, dest.with_name(dest.name + ".gz"))
    part = dest.with_name(dest.name + ".part")
    with gzip.open(gz) as src, open(part, "wb") as f:
        shutil.copyfileobj(src, f, 1 << 20)
    part.replace(dest)
    gz.unlink()
    return dest


def fetch_zip_members(url, names, dest_dir):
    """Extract some members of a remote zip, reading only their bytes. Names that are not
    in the zip are skipped; returns the paths that exist afterwards."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    missing = [n for n in names if not (dest_dir / n).exists()]
    if missing:
        with zipfile.ZipFile(io.BufferedReader(HTTPRangeFile(url), buffer_size=1 << 20)) as z:
            available = set(z.namelist())
            for name in missing:
                if name in available:
                    (dest_dir / name).write_bytes(z.read(name))
    return [dest_dir / n for n in names if (dest_dir / n).exists()]


def s2_items(**search):
    """Sentinel-2 L2A Collection 1 items from Earth Search."""
    return list(Client.open(EARTH_SEARCH, timeout=60).search(collections=[S2_COLLECTION], **search).items())
