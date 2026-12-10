"""M6.1: fetch only the VRSBench images named in eval/subsets/m6_subsets.json.

    PYTHONPATH=backend uv run --project backend python scripts/m6_fetch_vrsbench_images.py \
        --out ~/Datasets/VRSBench/images

Images_val.zip on Hugging Face is 4 GB; we need a few hundred images. The server
supports HTTP range requests, so this reads the zip's directory and then only the
bytes of the files we need (standard library only). Already present files are skipped.
"""

import argparse
import http.client
import io
import json
import time
import urllib.request
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SUBSETS = REPO_ROOT / "eval" / "subsets" / "m6_subsets.json"
URL = "https://huggingface.co/datasets/xiang709/VRSBench/resolve/main/Images_val.zip"
BLOCK = 1 << 20  # read in 1 MB blocks


class HttpRangeFile(io.RawIOBase):
    """Read-only, seekable view of a remote file, fetched with HTTP Range requests."""

    def __init__(self, url: str) -> None:
        self.url, self.pos, self.cache = url, 0, {}
        with urllib.request.urlopen(
            urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        ) as r:
            self.size = int(r.headers["Content-Range"].split("/")[1])
            self.url = r.geturl()  # follow the redirect once
        self.fetched = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def _block(self, index: int) -> bytes:
        if index not in self.cache:
            start = index * BLOCK
            end = min(start + BLOCK, self.size) - 1
            req = urllib.request.Request(
                self.url, headers={"Range": f"bytes={start}-{end}"}
            )
            for attempt in range(
                5
            ):  # the CDN occasionally times out; retry with a pause
                try:
                    with urllib.request.urlopen(req, timeout=60) as r:
                        self.cache[index] = r.read()
                    break
                except (TimeoutError, OSError, http.client.HTTPException):
                    if attempt == 4:
                        raise
                    time.sleep(5 * (attempt + 1))
            self.fetched += end - start + 1
            if len(self.cache) > 64:
                self.cache.pop(next(iter(self.cache)))
        return self.cache[index]

    def read(self, n: int = -1) -> bytes:
        if n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        out = bytearray()
        while len(out) < n:
            index, offset = divmod(self.pos, BLOCK)
            chunk = self._block(index)[offset : offset + n - len(out)]
            out += chunk
            self.pos += len(chunk)
        return bytes(out)

    def readinto(self, buffer) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


def needed_images(vqa_path: Path) -> set[str]:
    subsets = json.loads(SUBSETS.read_text())
    names = set(subsets["vrsbench_caption"]["image_ids"])
    wanted = {
        i
        for ids in subsets["vrsbench_vqa_closed"]["question_ids"].values()
        for i in ids
    }
    for q in json.loads(vqa_path.read_text()):
        if q["question_id"] in wanted:
            names.add(q["image_id"])
    return names


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--vqa", type=Path, default=Path("~/Datasets/VRSBench/VRSBench_EVAL_vqa.json")
    )
    args = parser.parse_args()
    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)

    names = needed_images(args.vqa.expanduser())
    remote = HttpRangeFile(URL)
    with zipfile.ZipFile(io.BufferedReader(remote, buffer_size=BLOCK)) as archive:
        by_base = {
            Path(i.filename).name: i for i in archive.infolist() if not i.is_dir()
        }
        missing = sorted(n for n in names if n not in by_base)
        todo = sorted(n for n in names if n in by_base and not (out / n).exists())
        print(
            f"needed {len(names)}, in zip {len(names) - len(missing)}, to fetch {len(todo)}"
        )
        for i, name in enumerate(todo, 1):
            (out / name).write_bytes(archive.read(by_base[name]))
            if i % 50 == 0:
                print(f"  {i}/{len(todo)}  ({remote.fetched / 1e6:.0f} MB transferred)")
    print(
        f"done: {len(names) - len(missing)} images in {out}; {remote.fetched / 1e6:.0f} MB transferred"
    )
    if missing:
        print("NOT in Images_val.zip:", missing[:10], f"... ({len(missing)} total)")


if __name__ == "__main__":
    main()
