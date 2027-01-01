"""Validation, step 2: a web page to label the reference points, one person at a time.

Serves, on this computer only (http://127.0.0.1:PORT), the page scripts/validation_app.html, the points of
annotations/validation/points.csv and their chips of data/processed/validation_chips/ (scripts/validation_sample.py).
The labeller sees the imagery of each season and says whether the centre pixel is mangrove, not mangrove or cannot be
seen; never our map, GMW or the stratum, so that the labels are blind.

Each labeller's answers go to annotations/validation/labels/<name>.csv, rewritten on every save: one row per point
with the label of each season (mangrove, no_mangrove, unclear), the confidence (high, low), a note and the time. Two
people labelling the same points give the double labels the agreement is measured with.

Run from the repository root, then open the address it prints:
    python scripts/validation_app.py [--port 8765]
"""
import argparse
import csv
import json
import re
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from mangrove import paths

PAGE = Path(__file__).with_name("validation_app.html")
POINTS = paths.ANNOTATIONS / "validation" / "points.csv"
LABELS = paths.ANNOTATIONS / "validation" / "labels"
CHIPS = paths.PROCESSED / "validation_chips"
SEASONS = ("2017-18", "2019-20", "2024-25")
FIELDS = ["id", *[f"label_{s}" for s in SEASONS], "confidence", "note", "saved_at"]
ANSWERS = {"mangrove", "no_mangrove", "unclear"}
NAME = re.compile(r"^[a-z0-9_-]{1,32}$")
CHIP = re.compile(r"^P\d{3,4}_\d{4}-\d{2}_(true|false)_(near|wide)\.png$")
lock = threading.Lock()


def point_ids():
    with open(POINTS, encoding="utf-8") as f:
        return {r["id"] for r in csv.DictReader(f)}


def read_labels(name):
    path = LABELS / f"{name}.csv"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def write_labels(name, labels):
    LABELS.mkdir(parents=True, exist_ok=True)
    path = LABELS / f"{name}.csv"
    part = path.with_suffix(".csv.part")
    with open(part, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(sorted(labels.values(), key=lambda r: r["id"]))
    part.replace(path)  # whole or not at all, even if the page is closed mid-save


class Handler(BaseHTTPRequestHandler):
    def send(self, status, body, kind="application/json; charset=utf-8"):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store" if kind.startswith("application/json") else "max-age=3600")
        self.end_headers()
        self.wfile.write(body)

    def error(self, status, message):
        self.send(status, json.dumps({"error": message}).encode())

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/":
            self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif url.path == "/points":
            with open(POINTS, encoding="utf-8") as f:
                self.send(200, json.dumps(list(csv.DictReader(f))).encode())
        elif url.path == "/labels":
            name = parse_qs(url.query).get("name", [""])[0]
            if not NAME.match(name):
                return self.error(400, "name: lowercase letters, digits, - or _")
            with lock:
                self.send(200, json.dumps(read_labels(name)).encode())
        elif url.path.startswith("/chips/") and CHIP.match(url.path[len("/chips/"):]):
            path = CHIPS / url.path[len("/chips/"):]
            if not path.exists():
                return self.error(404, f"no chip {path.name}: run scripts/validation_sample.py")
            self.send(200, path.read_bytes(), "image/png")
        else:
            self.error(404, "not found")

    def do_POST(self):
        if urlparse(self.path).path != "/labels":
            return self.error(404, "not found")
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            name, point = body["name"], body["id"]
            row = {"id": point, "confidence": body.get("confidence", "high"),
                   "note": str(body.get("note", ""))[:500].replace("\n", " "),
                   "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   **{f"label_{s}": body["labels"][s] for s in SEASONS}}
        except (ValueError, KeyError, TypeError):
            return self.error(400, "expected name, id, labels of every season, confidence, note")
        if point not in point_ids():
            return self.error(400, f"no point {point}")
        if not NAME.match(name) or row["confidence"] not in ("high", "low") or not all(
                row[f"label_{s}"] in ANSWERS for s in SEASONS):
            return self.error(400, "bad name, label or confidence")
        with lock:
            labels = read_labels(name)
            labels[point] = row
            write_labels(name, labels)
            self.send(200, json.dumps({"saved": point, "labelled": len(labels)}).encode())

    def log_message(self, *args):
        pass  # quiet: one line per chip would bury the address


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8765)
    port = parser.parse_args().port
    if not POINTS.exists() or not CHIPS.exists():
        raise SystemExit("No points or chips: run scripts/validation_sample.py first (or unzip the shared chips into "
                         f"{CHIPS})")
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Labelling page at http://127.0.0.1:{port} (Ctrl+C to stop); labels in {LABELS}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
