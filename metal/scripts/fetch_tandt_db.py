#!/usr/bin/env python3
"""Stream-extract selected scenes from official tandt_db.zip via HTTP Range requests."""
import argparse
import io
import os
import urllib.request
import zipfile

URL = "https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip"
SCENE_PREFIXES = {
    "truck": "tandt/truck/",
    "train": "tandt/train/",
    "playroom": "db/playroom/",
    "drjohnson": "db/drjohnson/",
}


class HttpRangeFile(io.RawIOBase):
    def __init__(self, url: str):
        self.url = url
        self.pos = 0
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=30) as resp:
            self.length = int(resp.headers["Content-Length"])
        self._buf = b""
        self._buf_start = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.length + offset
        self.pos = max(0, min(self.length, self.pos))
        return self.pos

    def _fetch(self, start: int, end: int) -> bytes:
        end = min(end, self.length - 1)
        if start > end:
            return b""
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            return resp.read()

    def read(self, size=-1):
        if self.pos >= self.length:
            return b""
        if size is None or size < 0:
            data = self._fetch(self.pos, self.length - 1)
            self.pos += len(data)
            return data
        end = min(self.length - 1, self.pos + size - 1)
        if self._buf_start <= self.pos and end < self._buf_start + len(self._buf):
            rel = self.pos - self._buf_start
            data = self._buf[rel:rel + size]
            self.pos += len(data)
            return data
        if size < 262144:
            fetch_end = min(self.length - 1, self.pos + 524287)
            self._buf = self._fetch(self.pos, fetch_end)
            self._buf_start = self.pos
            data = self._buf[:size]
            self.pos += len(data)
            return data
        data = self._fetch(self.pos, end)
        self.pos += len(data)
        return data


def scene_complete(out_root: str) -> bool:
    sparse = os.path.join(out_root, "sparse/0")
    images = os.path.join(out_root, "images")
    has_sparse = (
        os.path.isfile(os.path.join(sparse, "images.bin"))
        or os.path.isfile(os.path.join(sparse, "images.txt"))
    )
    return has_sparse and os.path.isdir(images) and len(os.listdir(images)) >= 50


def main():
    ap = argparse.ArgumentParser(description="Stream-extract Tanks & Temples / Deep Blending scenes")
    ap.add_argument("--scenes", nargs="+", default=["truck", "train", "playroom", "drjohnson"])
    ap.add_argument("--out", default="build/datasets")
    args = ap.parse_args()

    todo = []
    for s in args.scenes:
        if s not in SCENE_PREFIXES:
            raise SystemExit(f"Unknown scene: {s}")
        dst = os.path.join(args.out, s)
        if scene_complete(dst):
            print(f"[{s}] already present at {dst}; skipping.")
        else:
            todo.append((s, SCENE_PREFIXES[s], dst))

    if not todo:
        print("All requested scenes are already extracted.")
        return

    print(f"Opening {URL} via HTTP Range...")
    rf = HttpRangeFile(URL)
    print(f"Archive size: {rf.length / (1024*1024):.1f} MB")
    with zipfile.ZipFile(rf) as zf:
        infos = zf.infolist()
        for s, prefix, dst_root in todo:
            members = [m for m in infos if m.filename.startswith(prefix) and not m.is_dir()]
            total_bytes = sum(m.file_size for m in members)
            print(f"[{s}] Extracting {len(members)} files ({total_bytes / (1024*1024):.1f} MB) -> {dst_root}")
            os.makedirs(dst_root, exist_ok=True)
            done_bytes = 0
            for idx, m in enumerate(members, 1):
                rel = m.filename[len(prefix):]
                dst = os.path.join(dst_root, rel)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                with zf.open(m) as src, open(dst, "wb") as out:
                    while True:
                        chunk = src.read(262144)
                        if not chunk:
                            break
                        out.write(chunk)
                done_bytes += m.file_size
                if idx == 1 or idx % 50 == 0 or idx == len(members):
                    print(f"  [{s} {idx}/{len(members)}] {done_bytes / (1024*1024):.1f} / {total_bytes / (1024*1024):.1f} MB", flush=True)
            print(f"[{s}] Done.")


if __name__ == "__main__":
    main()
