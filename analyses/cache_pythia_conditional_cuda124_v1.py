"""Cache official CUDA 12.4 headers/device runtime without installing or loading.

Only metadata, bounded archives, selected headers and cudadevrt are written to
a private workspace cache. This module never imports Torch or CUDA binaries.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import stat
import urllib.parse
import urllib.request
import zipfile


ROOT = Path(__file__).resolve().parents[1]
REDIST_URL = "https://developer.download.nvidia.com/compute/cuda/redist/redistrib_12.4.1.json"
BASE_URL = "https://developer.download.nvidia.com/compute/cuda/redist/"
CAP = 64 * 1024**2
CACHE = ROOT / ".tmp/conditional_graph_cuda124_v1"
RECEIPT = ROOT / "artifacts/pythia_conditional_graph_smoke_v1/dependencies_v1.json"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    partial.replace(path)


def bounded_download(url, path, *, cap=CAP, expected_size=None, expected_sha256=None):
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or parsed.hostname not in ("developer.download.nvidia.com", "pypi.org", "files.pythonhosted.org"):
        raise ValueError("Only official HTTPS redistribution or PyPI component URLs are permitted.")
    if expected_size is not None and not 0 < expected_size <= cap:
        raise ValueError("The official component exceeds its fixed download bound.")
    if expected_sha256 is not None and re.fullmatch(r"[0-9a-f]{64}", expected_sha256) is None:
        raise ValueError("An official component requires a valid SHA-256 identity.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if (expected_size is not None and path.stat().st_size != expected_size
                or expected_sha256 is not None and digest(path) != expected_sha256):
            raise ValueError("Preserve the changed cached component rather than overwriting it.")
        return
    partial = path.with_suffix(path.suffix + ".partial")
    count = 0
    with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as stream:
        final = urllib.parse.urlparse(response.geturl())
        if final.scheme != "https" or final.hostname != parsed.hostname:
            raise ValueError("The official download redirected to an undeclared host.")
        advertised = response.headers.get("Content-Length")
        if advertised is not None and int(advertised) > cap:
            raise ValueError("The response exceeds the fixed download bound.")
        while True:
            chunk = response.read(min(1024**2, cap - count + 1))
            if not chunk:
                break
            count += len(chunk)
            if count > cap:
                raise ValueError("The download exceeded its fixed byte cap.")
            stream.write(chunk)
    if expected_size is not None and count != expected_size:
        raise ValueError("The component length differs from official metadata.")
    if expected_sha256 is not None and digest(partial) != expected_sha256:
        raise ValueError("The component digest differs from official metadata.")
    partial.replace(path)


def member_path(name):
    if "\\" in name or ":" in name:
        raise ValueError("An archive member contains an ambiguous Windows path.")
    relative = PurePosixPath(name)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ValueError("An archive member escapes the private extraction root.")
    reserved = {"con", "prn", "aux", "nul", *["com" + str(index) for index in range(1, 10)],
                *["lpt" + str(index) for index in range(1, 10)]}
    if any(part.endswith((".", " ")) or part.split(".")[0].casefold() in reserved for part in relative.parts):
        raise ValueError("An archive member has an ambiguous or reserved Windows name.")
    return relative


def selected_member(name):
    relative = member_path(name)
    return "include" in relative.parts and relative.suffix.lower() in (".h", ".hpp", ".cuh", ".inl") or relative.name == "cudadevrt.lib"


def extract_selected(archive, destination, *, expanded_cap=CAP):
    destination = Path(destination).resolve()
    records, total = [], 0
    with zipfile.ZipFile(archive) as source:
        names = set()
        selected = []
        for info in source.infolist():
            relative = member_path(info.filename)
            mode = info.external_attr >> 16
            if stat.S_ISLNK(mode) or info.flag_bits & 1:
                raise ValueError("Symlinks and encrypted archive entries are not permitted.")
            normalized = str(relative).casefold()
            if normalized in names:
                raise ValueError("Duplicate archive paths are not permitted.")
            names.add(normalized)
            if info.is_dir() or not selected_member(info.filename):
                continue
            total += info.file_size
            if total > expanded_cap:
                raise ValueError("Selected development files exceed the extraction cap.")
            selected.append((info, relative))
        for info, relative in selected:
            target = (destination / Path(*relative.parts)).resolve()
            if not target.is_relative_to(destination):
                raise ValueError("An extracted path escaped the private component root.")
            data = source.read(info)
            if len(data) != info.file_size:
                raise ValueError("An extracted member differs from its archive length.")
            target.parent.mkdir(parents=True, exist_ok=True)
            expected = hashlib.sha256(data).hexdigest()
            if target.exists() and digest(target) != expected:
                raise ValueError("A completed development file changed; do not overwrite it.")
            if not target.exists():
                target.write_bytes(data)
            records.append({"path": str(target.relative_to(ROOT)), "bytes": len(data), "sha256": expected})
    return {"files": records, "selected_expanded_bytes": total, "expanded_cap_bytes": expanded_cap,
            "traversal_symlinks_encryption_duplicates_rejected": True}


def cache_component(metadata, component):
    record = metadata[component]
    if not record["version"].startswith("12.4."):
        raise ValueError("Only the declared CUDA 12.4 component family is permitted.")
    selected = record["windows-x86_64"]
    size = int(selected["size"])
    if size > CAP:
        raise ValueError("The official component exceeds the 64 MiB cap.")
    relative = member_path(selected["relative_path"])
    url = BASE_URL + str(relative)
    archive = CACHE / "downloads" / relative.name
    bounded_download(url, archive, expected_size=size, expected_sha256=selected["sha256"])
    extracted = extract_selected(archive, CACHE / "components" / component)
    return {"component": component, "version": record["version"], "official_url": url,
            "archive": str(archive.relative_to(ROOT)), "archive_bytes": size, "archive_sha256": selected["sha256"],
            "download_cap_bytes": CAP, **extracted}


def cache_nvcc_headers():
    """Use NVIDIA's smaller official wheel; extract headers, never compiler DLLs."""
    url = "https://pypi.org/pypi/nvidia-cuda-nvcc-cu12/12.4.131/json"
    metadata_path = CACHE / "nvidia-cuda-nvcc-cu12-12.4.131-pypi.json"
    bounded_download(url, metadata_path, cap=2 * 1024**2)
    metadata = json.loads(metadata_path.read_bytes())
    if metadata["info"]["name"] != "nvidia-cuda-nvcc-cu12" or metadata["info"]["version"] != "12.4.131":
        raise ValueError("The official NVIDIA header distribution identity differs.")
    selected = [row for row in metadata["urls"] if row["filename"] == "nvidia_cuda_nvcc_cu12-12.4.131-py3-none-win_amd64.whl" and not row.get("yanked")]
    if len(selected) != 1:
        raise ValueError("The pinned Windows NVIDIA header wheel is absent or ambiguous.")
    row = selected[0]
    archive = CACHE / "downloads" / row["filename"]
    bounded_download(row["url"], archive, expected_size=int(row["size"]), expected_sha256=row["digests"]["sha256"])
    extracted = extract_selected(archive, CACHE / "components/cuda_nvcc")
    return {"component": "cuda_nvcc", "version": "12.4.131", "official_url": row["url"],
            "official_metadata": {"url": url, "path": str(metadata_path.relative_to(ROOT)), "sha256": digest(metadata_path)},
            "archive": str(archive.relative_to(ROOT)), "archive_bytes": row["size"], "archive_sha256": row["digests"]["sha256"],
            "download_cap_bytes": CAP, **extracted}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--components", default="cuda_cudart")
    args = parser.parse_args(argv)
    components = tuple(args.components.split(","))
    if not components or set(components) - {"cuda_cudart", "cuda_nvcc"}:
        parser.error("Only cuda_cudart and, if necessary, cuda_nvcc are allowed.")
    metadata_path = CACHE / "redistrib_12.4.1.json"
    bounded_download(REDIST_URL, metadata_path, cap=2 * 1024**2)
    metadata = json.loads(metadata_path.read_bytes())
    if metadata["release_label"] != "12.4.1":
        raise ValueError("The official redistribution metadata names another release.")
    values = [cache_nvcc_headers() if component == "cuda_nvcc" else cache_component(metadata, component) for component in components]
    receipt = {"schema": "pythia_conditional_cuda124_development_inputs_v1",
               "created_utc": datetime.now(timezone.utc).isoformat(),
               "official_metadata": {"url": REDIST_URL, "path": str(metadata_path.relative_to(ROOT)), "sha256": digest(metadata_path)},
               "components": values, "environment_changes": 0, "binary_imports": 0,
               "scope": "Private selected development inputs only; no installation or CUDA initialization."}
    if RECEIPT.exists():
        previous = json.loads(RECEIPT.read_bytes())
        previous_components = {row["component"]: row for row in previous["components"]}
        for row in values:
            if row["component"] in previous_components and previous_components[row["component"]] != row:
                raise ValueError("A completed component receipt changed.")
            previous_components[row["component"]] = row
        receipt["components"] = list(previous_components.values())
        receipt["created_utc"] = previous["created_utc"]
        if receipt != previous:
            save(RECEIPT, receipt)
    else:
        save(RECEIPT, receipt)
    print(json.dumps({"receipt": str(RECEIPT.relative_to(ROOT)), "components": [{"component": row["component"],
                      "downloaded_bytes": row["archive_bytes"], "selected_files": len(row["files"])} for row in values]}))


if __name__ == "__main__":
    main()
