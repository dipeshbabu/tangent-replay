"""Pinned official Pythia checkpoint loading for the local resident study."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parents[2]
LOCAL_KEYS = ("70m", "160m", "410m")


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_model(key):
    """Return the original CUDA FP32 model, tokenizer and loading metadata."""
    normalized = str(key).lower().rsplit("/", 1)[-1].removeprefix("pythia-")
    if normalized not in LOCAL_KEYS:
        raise ValueError("The local study loader supports Pythia 70M, 160M and 410M.")
    study = json.loads((ROOT / "configs/finite_change/pythia_scaling_v1.json").read_bytes())
    repository = "EleutherAI/pythia-" + normalized
    selected = next(row for row in study["models"] if row["repository"] == repository)
    receipt_path = ROOT / "artifacts/pythia_compiler_study_v1" / (normalized + "_checkpoint_cache_v1.json")
    receipt = json.loads(receipt_path.read_bytes())
    revision = selected["immutable_revision"]
    expected_folder = (ROOT / "models" / ("pythia-" + normalized) / revision).resolve()
    folder = (ROOT / receipt["local_directory"]).resolve()
    if (receipt["repository"] != repository or receipt["revision"] != revision
            or folder != expected_folder or not receipt["official_weight_etag_matches_sha256"]):
        raise ValueError("The acquisition record differs from the selected official checkpoint.")
    required = {"config.json", "tokenizer.json", "tokenizer_config.json",
                "special_tokens_map.json", "model.safetensors"}
    if {row["file"] for row in receipt["files"]} != required:
        raise ValueError("The checkpoint acquisition record has an unexpected file set.")
    verification_started = time.perf_counter()
    for record in receipt["files"]:
        path = folder / record["file"]
        if path.stat().st_size != record["bytes"] or file_sha256(path) != record["sha256"]:
            raise ValueError("Cached checkpoint identity failure at " + record["file"])
    verification_seconds = time.perf_counter() - verification_started

    import torch
    import transformers
    from transformers import AutoTokenizer, GPTNeoXConfig, GPTNeoXForCausalLM

    if transformers.__version__ != "4.46.3":
        raise RuntimeError("This study loader targets the pinned Transformers 4.46.3 implementation.")
    if not torch.cuda.is_available():
        raise RuntimeError("The local resident study requires an available CUDA device.")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    config = GPTNeoXConfig.from_json_file(str(folder / "config.json"))
    config._attn_implementation = "eager"
    if config.model_type != "gpt_neox" or not config.use_parallel_residual:
        raise ValueError("The selected checkpoint must use the declared parallel residual architecture.")
    loading_started = time.perf_counter()
    model = GPTNeoXForCausalLM.from_pretrained(
        str(folder), config=config, torch_dtype=torch.float32,
        device_map={"": "cuda:0"}, low_cpu_mem_usage=True, local_files_only=True,
    ).eval().requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(str(folder), local_files_only=True)
    if any(parameter.device.type != "cuda" or parameter.dtype != torch.float32
           for parameter in model.parameters()):
        raise RuntimeError("Every model parameter must reside on CUDA in FP32.")
    torch.cuda.synchronize()
    native_source = Path(transformers.__file__).parent / "models/gpt_neox/modeling_gpt_neox.py"
    metadata = {
        "key": normalized, "repository": repository, "revision": revision,
        "local_directory": str(folder.relative_to(ROOT)),
        "checkpoint_sha256": next(row["sha256"] for row in receipt["files"] if row["file"] == "model.safetensors"),
        "verified_cache_files": receipt["files"], "all_parameters_cuda": True,
        "precision": "FP32", "tf32": False, "attention_kernel": "eager",
        "torch": torch.__version__, "transformers": transformers.__version__,
        "native_implementation_sha256": file_sha256(native_source),
        "gpu": torch.cuda.get_device_name(), "gpu_total_bytes": torch.cuda.get_device_properties(0).total_memory,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "parameter_bytes": sum(parameter.numel() * parameter.element_size() for parameter in model.parameters()),
        "allocated_bytes_after_loading": torch.cuda.memory_allocated(),
        "checkpoint_verification_seconds": verification_seconds,
        "model_loading_seconds": time.perf_counter() - loading_started,
    }
    return model, tokenizer, metadata
