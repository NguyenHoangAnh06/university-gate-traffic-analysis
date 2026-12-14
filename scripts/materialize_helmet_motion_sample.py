"""Fetch selected, fully annotated HELMET clips from the public OSF archive."""
import argparse
import io
import json
import urllib.request
import zipfile
from collections import OrderedDict
from pathlib import Path, PurePosixPath


class RangeArchive(io.RawIOBase):
    def __init__(self, url, size):
        self.url = url
        self.size = size
        self.position = 0
        self.blocks = OrderedDict()
        self.downloaded = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        origin = (0, self.position, self.size)[whence]
        self.position = origin + offset
        if self.position < 0:
            raise ValueError("Negative archive offset")
        return self.position

    def block(self, start, stop):
        for key, data in list(self.blocks.items()):
            left, right = key
            if left <= start and stop <= right:
                self.blocks.move_to_end(key)
                return data[start - left:stop - left]
        left = start if stop == self.size else start // (4 * 1024**2) * (4 * 1024**2)
        right = min(self.size, max(stop, left + 4 * 1024**2))
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={left}-{right - 1}"})
        with urllib.request.urlopen(request, timeout=45) as response:
            if response.status != 206 or response.headers.get("Content-Range") != (
                f"bytes {left}-{right - 1}/{self.size}"
            ):
                raise ValueError("Source returned a different byte range")
            data = response.read(right - left + 1)
        if len(data) != right - left:
            raise ValueError("Archive range was truncated")
        self.downloaded += len(data)
        self.blocks[left, right] = data
        if len(self.blocks) > 6:
            self.blocks.popitem(last=False)
        return data[start - left:stop - left]

    def read(self, length=-1):
        start = self.position
        stop = self.size if length < 0 else min(self.size, start + length)
        if start >= stop:
            return b""
        data = self.block(start, stop)
        self.position = stop
        return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--bytes", type=int, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("sequences", nargs="+")
    args = parser.parse_args()
    source = RangeArchive(args.url, args.bytes)
    args.output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(source) as archive, zipfile.ZipFile(args.annotations) as labels:
        folders = {name: {} for name in args.sequences}
        for info in archive.infolist():
            path = PurePosixPath(info.filename.replace(chr(92), "/"))
            if path.parent.name in folders and path.suffix.lower() == ".jpg":
                folders[path.parent.name][int(path.stem)] = info
        for name, files in folders.items():
            if sorted(files) not in (list(range(100)), list(range(1, 101))):
                raise ValueError(f"{name} does not have 100 consecutive frame files")
            target = args.output / name
            target.mkdir(exist_ok=True)
            (target / "annotation.csv").write_bytes(labels.read(f"annotation/{name}.csv"))
            offset_order = sorted(files.items(), key=lambda pair: pair[1].header_offset)
            for index, (frame, info) in enumerate(offset_order, start=1):
                path = target / f"{frame:03d}.jpg"
                if not path.is_file():
                    payload = archive.read(info)
                    if not payload.startswith(bytes((255, 216))):
                        raise ValueError(f"{info.filename} is not a JPEG")
                    temp = path.with_suffix(".part")
                    temp.write_bytes(payload)
                    temp.replace(path)
                if index % 10 == 0:
                    print(f"{name} {index}/100 frames, {source.downloaded:,} archive bytes", flush=True)
    (args.output / "manifest.json").write_text(json.dumps(dict(
        source=args.url, archive_size=args.bytes, downloaded=source.downloaded,
        sequences={name: sorted(files) for name, files in folders.items()},
    ), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
