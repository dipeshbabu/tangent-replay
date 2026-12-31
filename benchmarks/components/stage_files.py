import json
import os
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path as P

sys.path.insert(0, os.getcwd())
from weights import matches

root = P.cwd()
assert os.environ["CONTAINER_ID"] == os.environ["TR_INSTANCE"]
assert root.name in {"components", "tr_causal_" + os.environ["TR_INSTANCE"]}
assert not any(P("records").glob("*.log"))
assert not (root / "records").exists()
assert not subprocess.check_output(
    ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]
).strip()
data = json.loads(P("models.json").read_bytes())


def fetch(info, folder, name, spec):
    f = folder / name
    if matches(f, spec):
        print("ok existing", f)
        return
    assert not f.exists()
    url = f"https://huggingface.co/{info['model']}/resolve/{info['revision']}/{name}"
    size = spec["bytes"]
    part = f.with_name(name + ".segments")
    part.mkdir(exist_ok=True)

    def seg(i):
        start = i * 2**26
        end = min(size, start + 2**26) - 1
        tgt = part / str(i)
        if tgt.exists() and tgt.stat().st_size == end - start + 1:
            return
        for j in range(5):
            try:
                req = urllib.request.Request(
                    url + "?download=true",
                    headers={
                        "Range": f"bytes={start}-{end}",
                        "Accept-Encoding": "identity",
                    },
                )
                with urllib.request.urlopen(req, timeout=50) as stream:
                    if size > 2**26 and (
                        stream.status != 206
                        or stream.getheader("Content-Range")
                        != f"bytes {start}-{end}/{size}"
                    ):
                        raise ValueError(
                            (stream.status, stream.getheader("Content-Range"))
                        )
                    raw = stream.read(end - start + 2)
                if len(raw) != end - start + 1:
                    raise ValueError("short chunk " + str(len(raw)))
                tgt.write_bytes(raw)
                return
            except Exception as ex:
                print("transfer", i, j, type(ex).__name__, str(ex)[:85], flush=True)
                if j == 4:
                    raise
                time.sleep(2 + j)

    count = (size + 2**26 - 1) // 2**26
    with ThreadPoolExecutor(max_workers=8) as ex:
        for i, _ in enumerate(ex.map(seg, range(count))):
            if i % 8 == 0:
                print(name, i + 1, "of", count, time.time(), flush=True)
    new = f.with_name(name + ".assembled")
    with new.open("wb") as fd:
        for i in range(count):
            fd.write((part / str(i)).read_bytes())
    assert matches(new, spec), name
    os.replace(new, f)
    print("verified", f, size, time.time(), flush=True)


for k, m in data.items():
    folder = root / "weights" / k
    folder.mkdir(exist_ok=True, parents=True)
    for name, s in m["files"].items():
        fetch(m, folder, name, s)
print("All verified", time.time(), flush=True)
