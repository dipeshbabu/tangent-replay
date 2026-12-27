"""Prepare the Phi-2 prefix and packing banks, or derive matched length controls."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.phi2_arc_protocol import MODEL_REVISION, TOKENIZER_SHA256
from experiments.phi2_budget_study import group_seed, native_values
from experiments.phi_compiler_study import (
    ParallelPhi,
    audit_reference,
    contrast,
    finish_request,
    make_context,
    numpy,
    save_json,
)
from experiments.pythia_compiler_study.inputs import digest, make_bank
from experiments.pythia_compiler_study.ranking import rank_nodes

# These are the four development groups chosen by common-prefix fraction.
IOI_GROUPS = (11, 17, 6, 1)


def load_model(model_path):
    if digest(model_path / "tokenizer.json") != TOKENIZER_SHA256:
        raise ValueError("Expected the registered Phi-2 tokenizer.")
    if torch.__version__ != "2.6.0+cu124" or torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 3090":
        raise RuntimeError("This diagnostic requires PyTorch 2.6.0+cu124 on an RTX 3090.")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    native = (
        AutoModelForCausalLM.from_pretrained(
            str(model_path),
            local_files_only=True,
            torch_dtype=torch.float32,
            attn_implementation="eager",
            trust_remote_code=False,
        )
        .eval()
        .to("cuda")
    )
    return ParallelPhi(native)


def prepare_bank(inputs, output, *, references=None, model_path=None):
    """Use the first 512 masks and native scores from each 60-second IOI group."""
    payload = json.loads(inputs.read_bytes())
    # Accept both the original budget assignment and the combined public exclusion file.
    previous = payload.get("ioi_budget", payload)
    if previous["revision"] != MODEL_REVISION or previous["tokenizer_sha256"] != TOKENIZER_SHA256:
        raise ValueError("The budget assignment is for a different model or tokenizer.")
    groups = {g["group"]: g for g in previous["groups"]["confirmation"]}
    if len(groups) != 18 or any(len(groups[i]["discovery"]) != 2 for i in IOI_GROUPS):
        raise ValueError("Expected the original 18-group IOI assignment.")
    if (references is None) == (model_path is None):
        raise ValueError("Supply either the saved native references or a local model.")
    output.mkdir(parents=True, exist_ok=False)
    model = load_model(model_path) if model_path is not None else None
    prompts, data = [], {}
    for index in IOI_GROUPS:
        group = groups[index]
        if references is not None:
            with np.load(references / f"group-{index:02d}-reference.npz", allow_pickle=False) as ref:
                masks = ref["masks"][:512]
                scores = ref["canonical"][:, :512]
        else:
            ranks = rank_nodes(model, group["discovery"])
            masks = make_bank(len(ranks), 0.20, 4096, group_seed(group, "confirmation"), ranks)[:512]
            with torch.no_grad():
                scores, _ = native_values(model, group, masks)
        if masks.shape != (512, 1056) or scores.shape != (2, 512) or not np.isfinite(scores).all():
            raise ValueError(f"Missing or invalid budget reference for group {index}")
        if masks.dtype != np.bool_ or not (masks.sum(axis=1) == round(1056 * 0.20)).all():
            raise ValueError(f"Wrong mask type or retained fraction in group {index}")
        data[f"masks_{index}"] = masks
        data[f"canonical_{index}"] = scores
        for j, row in enumerate(group["discovery"]):
            prompt = {
                key: row[key]
                for key in ("input_ids", "donor_input_ids", "labels", "first_difference", "sequence_length")
            }
            prompts.append(dict(prompt, group=index, prompt_index=j, template=group["template"]))
    arrays = output / "inputs.npz"
    np.savez_compressed(arrays, **data)
    save_json(
        output / "design.json",
        {
            "schema": "phi2_prefix_packing_pilot_v1",
            "scope": "exposed_inputs_development_diagnostic",
            "model_revision": MODEL_REVISION,
            "prior_assignment_sha256": digest(inputs),
            # Base revision of the budget scorer used to construct these banks.
            "source_commit": "fe754898b624baa8bff1bc0bac9478ddac9344c7",
            "candidate_count": 512,
            "repetitions": 2,
            "prompts": prompts,
            "arrays_sha256": digest(arrays),
            "factors": {"shared_prefix_rows": ["recompute", "skip"], "mlp_row_packing": ["off", "on"]},
            "fixed": {
                "sharing": True,
                "readout_packing": True,
                "attention_routing": True,
                "late_row_pruning": True,
                "dtype": "float32",
                "candidate_slab": 128,
                "reference_absolute_tolerance": 1e-4,
                "restoration_bytes_limit": 16 * 1024**2,
            },
            "timing": "One fixed-bank request with donor preparation, graph capture, scoring, and cleanup. Frozen reference evaluation outside the timed request.",
        },
    )


def extended_pairs(prompt, length, padding, alternate):
    size = length - len(prompt["input_ids"])
    assert size > 1
    prefix = (padding * ((size + len(padding) - 1) // len(padding)))[:size]
    for early in (False, True):
        donor_prefix = prefix.copy()
        if early:
            donor_prefix[0] = alternate
        recipient = prefix + prompt["input_ids"]
        donor = donor_prefix + prompt["donor_input_ids"]
        first = next(i for i, (x, y) in enumerate(zip(recipient, donor)) if x != y)
        assert first == (0 if early else size + prompt["first_difference"])
        yield {
            "input_ids": recipient,
            "donor_input_ids": donor,
            "labels": prompt["labels"],
            "first_difference": first,
            "sequence_length": length,
            "divergence": "early" if early else "late",
        }


def prepare_length(model_path, previous, output):
    design = json.loads((previous / "design.json").read_text(encoding="utf-8"))
    assert digest(previous / "inputs.npz") == design["arrays_sha256"]
    if design["scope"] != "exposed_inputs_development_diagnostic":
        raise ValueError("Length controls must start from the IOI bank.")
    output.mkdir(parents=True, exist_ok=False)
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path), local_files_only=True, trust_remote_code=False
    )
    padding = tokenizer.encode(
        "Background note: the record contains ordinary information. ", add_special_tokens=False
    )
    alternate = tokenizer.encode("Second", add_special_tokens=False)[0]
    assert padding and alternate != padding[0]
    adapter = load_model(model_path)
    chosen = [design["prompts"][0], design["prompts"][-1]]
    assert chosen[0]["group"] != chosen[1]["group"]
    rows = []
    recorded = {}
    for source in chosen:
        with np.load(previous / "inputs.npz", allow_pickle=False) as archive:
            masks = archive[f"masks_{source['group']}"][:64].copy()
        assert masks.shape == (64, 1056)
        for length in (64, 128):
            for prompt in extended_pairs(source, length, padding, alternate):
                index = len(rows)
                torch.cuda.synchronize()
                before = torch.cuda.memory_allocated()
                start = time.perf_counter()
                with torch.inference_mode():
                    context = make_context(adapter, prompt)
                    reference = numpy(contrast(audit_reference(context, masks), context.labels)).copy()
                del context
                seconds, delta = finish_request(start, before)
                assert reference.shape == (64,) and np.isfinite(reference).all()
                assert delta <= 16 * 1024**2, delta
                rows.append(
                    {
                        **prompt,
                        "group": index,
                        "prompt_index": 0,
                        "seed_group": source["group"],
                        "reference_seconds": seconds,
                        "reference_restoration_delta_bytes": delta,
                    }
                )
                recorded[f"masks_{index}"] = masks
                recorded[f"canonical_{index}"] = reference[None, :]
                save_json(output / "reference_progress.json", rows)
                print(
                    f"Qualified native reference {index + 1}/8, length {length}, {prompt['divergence']} divergence.",
                    flush=True,
                )
    arrays = output / "inputs.npz"
    np.savez_compressed(arrays, **recorded)
    save_json(
        output / "design.json",
        {
            **{k: design[k] for k in ("source_commit", "model_revision", "fixed", "factors", "timing")},
            "schema": "phi2_prefix_packing_length_sweep_v1",
            "scope": "synthetic_operating_range_diagnostic",
            "candidate_count": 64,
            "repetitions": 1,
            "prompts": rows,
            "arrays_sha256": hashlib.sha256(arrays.read_bytes()).hexdigest(),
            "synthetic_inputs_note": "Token-level synthetic prefixes over the same exposed prompt suffixes. This stage measures execution at matched lengths and divergence positions.",
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    bank = commands.add_parser("bank", help="Prepare fixed banks from the 60-second IOI assignment")
    bank.add_argument("--inputs", type=Path, required=True)
    bank.add_argument("--output", type=Path, required=True)
    source = bank.add_mutually_exclusive_group(required=True)
    source.add_argument("--references", type=Path, help="Original budget result directory")
    source.add_argument("--model", type=Path, help="Recompute the banks and native references on GPU")
    length = commands.add_parser(
        "length", help="Construct synthetic controls and evaluate native references"
    )
    length.add_argument("--model", type=Path, required=True)
    length.add_argument("--previous", type=Path, required=True, help="Bundle produced by bank")
    length.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled.")
    if args.mode == "bank":
        prepare_bank(args.inputs, args.output, references=args.references, model_path=args.model)
    else:
        prepare_length(args.model, args.previous, args.output)


if __name__ == "__main__":
    main()
