"""Stage only pinned model configuration and weights, never remote Python code."""

import hashlib
import json
import shutil
import sys
import time
import urllib.request
from pathlib import Path


def matches(f, meta):
    if not f.is_file() or f.stat().st_size != meta["bytes"]:
        return False
    if "sha256" in meta:
        with f.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest() == meta["sha256"]
    raw = f.read_bytes()
    return (
        hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
        == meta["blob"]
    )


def stage(model, folder):
    info = json.loads(Path(__file__).with_name("models.json").read_bytes())[model]
    folder.mkdir(exist_ok=True, parents=True)
    for name, meta in info["files"].items():
        if Path(name).name != name:
            raise ValueError(name)
        out = folder / name
        if matches(out, meta):
            continue
        if out.exists():
            raise FileExistsError(out)
        if shutil.disk_usage(folder).free < meta["bytes"] + 3 * 1024**3:
            raise OSError("Insufficient spare disk")
        url = (
            f"https://huggingface.co/{info['model']}/resolve/{info['revision']}/{name}"
        )
        partial = out.with_suffix(out.suffix + ".partial")
        for trial in range(3):
            try:
                with (
                    urllib.request.urlopen(url, timeout=90) as r,
                    partial.open("wb") as f,
                ):
                    shutil.copyfileobj(r, f, length=2**20)
                if not matches(partial, meta):
                    raise ValueError("Weight digest mismatch")
                partial.rename(out)
                print(model, name, meta["bytes"], flush=True)
                break
            except OSError:
                if trial == 2:
                    raise
                time.sleep(3)
    return folder


if __name__ == "__main__":
    stage(sys.argv[1], Path(sys.argv[2]))
