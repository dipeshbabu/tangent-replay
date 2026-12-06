"""Run the original FP32 resident Pythia compiler workflows at the two larger sizes.

Each invocation owns one GPU in a fresh process. Preparation/preflight uses CPU only.
Data and configuration live in a fresh namespace; the earlier registrations stay sealed.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from experiments.pythia_compiler_study.inputs import ROOT, HOME as OLD_P1, digest, make_bank, seed_for

HOME = ROOT / "artifacts/pythia_large_resident_suite_v1"
OUT = ROOT / "outputs/pythia_large_resident_suite_v1"
WEIGHTS = ROOT / "artifacts/pythia_large_ranking_v1/weights"
OLD_P2 = ROOT / "artifacts/pythia_induction_compiler_confirmation_v1"
MODELS = {"1b": {"layers": 16, "heads": 8}, "1.4b": {"layers": 24, "heads": 16}}
FRAME = HOME / "frame.json"


def read(path):
    return json.loads(path.read_bytes())


def immutable(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Preserved record differs: {path}")
        return
    temp = path.with_suffix(".partial.json")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8")
    temp.replace(path)


def plan():
    src = {Path(__file__).resolve(), *list((ROOT/"experiments/pythia_compiler_study").glob("*.py")),
           ROOT/"experiments/compiler_scale/protocol.py",
           *list((ROOT/"src/routing_aware_atos").glob("pythia*.py")),
           *list((ROOT/"analyses").glob("pythia_induction*.py"))}
    src.update(ROOT/"analyses"/n for n in (
        "run_pythia_induction_confirmation_v1.py","run_pythia_induction_workflows_v1.py",
        "prepare_pythia_induction_confirmation_v1.py","summarize_pythia_induction_confirmation_v1.py",
        "qualify_pythia_cuda_reference_v1.py","qualify_pythia_packed_compiler_v1.py","qualify_pythia_graph_packed_v1.py",
        "finalize_pythia_development_v1.py","audit_pythia_local_study_v1.py"))
    src.update([OLD_P1/"inputs.json", OLD_P1/"registration_v1.json", OLD_P1/"development_finalization_v1.json",
                OLD_P2/"groups.json", OLD_P2/"design.json", ROOT/"configs/finite_change/pythia_scaling_v1.json"])
    p1 = read(OLD_P1/"inputs.json")
    original = read(OLD_P1/"registration_v1.json")
    p2 = read(OLD_P2/"design.json")
    shapes = {}
    pools = {"native": set(), "compiled": set(), "shared": set()}
    for entries in read(OLD_P1/"development_finalization_v1.json")["profiles"].values():
        for e in entries:
            pools[e["role"]].add((e["mode"], int(e["batch"])))
    pools["native"].add(("dense",1))
    for key, geometry in MODELS.items():
        wt = WEIGHTS/(key+".json")
        proof = WEIGHTS/(key+"_official_fp32.json")
        meta, verified = read(wt), read(proof)
        if verified["compact_receipt_sha256"] != digest(wt) or not all(
                s["official_lfs_sha256"] == s["identical_reconstructed_sha256"] for s in verified["identical_official_fp32_shards"]):
            raise ValueError("Weight authentication differs.")
        src.update((wt, proof))
        ignored = set(verified["legacy_original_buffer_keys_absent_from_official_safetensors"])
        elements = sum(math.prod(t["shape"]) for k,t in meta["tensors"].items() if k not in ignored)
        token = next(f for f in meta["files"] if f["file"] == "tokenizer.json")
        if token["sha256"] != p1["tokenizers"]["410m"]["sha256"]:
            raise ValueError("The fixed prompt tokenization is incompatible.")
        p1["tokenizers"][key] = {"repository":meta["repository"],"revision":meta["revision"],
                                "sha256":token["sha256"],"file":"tokenizer.json"}
        shapes[key] = {"parameter_bytes_fp32": 4*elements, "persistent_runtime_attention_mask_bytes":
                       geometry["layers"] * 2048**2,
                       "induction_native_readout_bytes": 64*50304*4,
                       "scope": "Lower bound; omits donor activations, graph allocations, CUDA context, workspaces and allocator overhead."}
    for role in pools:
        pools[role] = [list(x) for x in sorted(pools[role])]
    immutable(HOME/"p1/inputs.json",p1)
    immutable(HOME/"p2/groups.json",read(OLD_P2/"groups.json"))
    p2 = {k:v for k,v in p2.items() if k not in ("DEV_competence","models","status","pending_TEST_seal")}
    p2.update(models=list(MODELS), DEV_competence="Require at least 6 of 8 DEV recipient/donor pairs both task-correct at each new size.")
    immutable(HOME/"p2/design.json",p2)
    src.update((HOME/"p1/inputs.json",HOME/"p2/groups.json",HOME/"p2/design.json"))
    value = {"schema":"large_original_resident_study_v1","models":MODELS,"sources_and_inputs":
             {p.relative_to(ROOT).as_posix():digest(p) for p in sorted(src)}, "resident_bounds":shapes,
             "p1_methods":pools, "p1_limits":original["design"]["fixed_budget"],
             "p1_per_model":{"groups":16,"two_arm_bank_requests":512,"shared_bank_requests":64,
                 "complete_searches":128,"capacity_attempts":48,"exposed_ablation_cells":32,"density_selections":64},
             "p2_per_model":{"groups":8,"fixed_bank_requests":64,"complete_searches":64,
                 "capacity_attempts":16,"dev_profiles":4,"dev_calibration_configurations":12},
             "p1_dev_selection":"All original final candidate profiles, same exposed 256-mask ranking-free screen, two complete clocks per profile. Numerical admission on the four original DEV contexts then lowest mean complete clock in each role. Test remains outside profile selection.",
             "p1_independent_profile":"Unpacked native CUDA graph, qualified against original eager single-mask forwards. Classic numerical failures remain recorded.",
             "hardware":"Parameter/buffer residency, native eager attention and all operation arithmetic FP32, TF32 disabled. A different GPU yields separate hardware-specific time/capacity comparisons."}
    immutable(FRAME,value)
    return value


def load(key, folder):
    import torch
    import transformers
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
    receipt = read(WEIGHTS/(key+".json"))
    folder = folder or Path(receipt["local_directory"])
    for f in [receipt["converted_safetensors"],*(r for r in receipt["files"] if not r["file"].endswith(".bin"))]:
        path = folder/f["file"]
        if path.stat().st_size != f["bytes"] or digest(path) != f["sha256"]:
            raise ValueError("Checkpoint source differs: "+str(path))
    if transformers.__version__ != "4.46.3" or torch.__version__.split("+")[0] != "2.6.0":
        raise ValueError("Original resident study uses Transformers 4.46.3 and torch 2.6.0.")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    cfg = GPTNeoXConfig.from_json_file(str(folder/"config.json"))
    cfg._attn_implementation = "eager"
    if not cfg.use_parallel_residual or cfg.max_position_embeddings != 2048:
        raise ValueError("Unexpected native model configuration.")
    model = GPTNeoXForCausalLM.from_pretrained(str(folder), config=cfg, torch_dtype=torch.float32,
                device_map={"":"cuda:0"}, low_cpu_mem_usage=True, local_files_only=True).eval().requires_grad_(False)
    if any(p.dtype != torch.float32 or p.device.type != "cuda" for p in model.parameters()):
        raise ValueError("Resident FP32 benchmark requires all parameters on CUDA.")
    driver = subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,driver_version",
                                      "--format=csv,noheader"],text=True).strip()
    env = {"repository":receipt["repository"],"revision":receipt["revision"],
        "checkpoint_sha256":receipt["converted_safetensors"]["sha256"],"torch":torch.__version__,
        "transformers":transformers.__version__,"gpu":torch.cuda.get_device_name(),
        "gpu_total_bytes":torch.cuda.get_device_properties(0).total_memory,"cuda_runtime":torch.version.cuda,
        "device_capability":list(torch.cuda.get_device_capability()),"driver_device_frame":driver,
        "native_implementation_sha256":digest(Path(transformers.__file__).parent/"models/gpt_neox/modeling_gpt_neox.py"),
        "tf32":False, "precision":"FP32", "frame":digest(FRAME)}
    immutable(OUT/key/"environment.json",env)
    return model,env


def extension_dev(model,key,inputs,frame,run,ops):
    """Qualify every selected-profile candidate and time it twice on the exposed bank."""
    import torch
    dev = OUT/"p1"/key/"development"
    qual = OUT/"p1"/key/"qualification"
    dev.mkdir(parents=True,exist_ok=True)
    record = inputs["tasks"]["ioi"]["development"][0]["discovery"][0]
    n = MODELS[key]["layers"]*(MODELS[key]["heads"]+1)
    bank = make_bank(n,.10,256,seed_for("development",key))
    native,_ = ops.literal_bank(model,record,bank,dev/"canonical")
    choices = {}
    admitted = set()
    for role,pool in frame["p1_methods"].items():
        candidates = []
        for mode,batch in pool:
            prefix = f"{mode}_b{batch}"
            check = dev/(prefix+"_gate.json")
            if not check.exists():
                rows = []
                for task in ("ioi","colors"):
                    for grp in inputs["tasks"][task]["development"]:
                        raw_path = qual/f"{task}_{grp['group']}.npz"
                        if digest(raw_path) != read(raw_path.with_suffix(".json"))["arrays_sha256"]:
                            raise ValueError("Classical qualification reference changed.")
                        with np.load(raw_path,allow_pickle=False) as q:
                            masks, canonical, reference = q["masks"], q["reference_logits"], q["reference_contrasts"]
                        ctx = None
                        torch.cuda.synchronize()
                        init, memory = ops.state_identity(model), torch.cuda.memory_allocated()
                        details = {"task":task,"group":grp["group"]}
                        try:
                            ctx = ops.prepare_context(model,grp["discovery"][0],mode)
                            res = ops.evaluate(ctx,masks,mode,batch,return_logits=True)
                            logit = res["logits"].numpy()
                            delta = logit-canonical
                            details.update(absolute=float(np.max(np.abs(np.asarray(res["contrasts"])-reference))),
                                scaled_inf=float(np.max(np.abs(delta))/max(1.,np.max(np.abs(canonical)))),
                                scaled_l2=float(np.linalg.norm(delta)/max(1.,np.linalg.norm(canonical))),
                                winners_equal=bool(np.array_equal(logit.argmax(1),canonical.argmax(1))))
                            ops.save_arrays(dev/f"{prefix}_{task}_{grp['group']}.npz", logits=logit,
                                            contrasts=np.asarray(res["contrasts"]),masks=masks)
                            del res
                        except torch.cuda.OutOfMemoryError as e:
                            details["error"]=str(e)
                        finally:
                            if ctx is not None:
                                ops.close_context(ctx)
                            del ctx
                            gc.collect()
                            torch.cuda.synchronize()
                        details["restored"] = (ops.state_identity(model)==init and
                            torch.cuda.memory_allocated() <= memory+ops.RESTORATION_ALLOWANCE)
                        details["passed"] = bool(details["restored"] and not details.get("error")
                            and details["winners_equal"] and all(details[k]<=1e-4 for k in ("absolute","scaled_inf","scaled_l2")))
                        rows.append(details)
                immutable(check,{"rows":rows,"passed":all(row["passed"] for row in rows)})
            if not read(check)["passed"]:
                continue
            admitted.add(mode)
            times = []
            for rep in range(2):
                p = dev/f"{prefix}_rep{rep}.json"
                row = read(p) if p.exists() and not read(p).get("completed") else ops.measured_cell(
                    model,record,bank,mode,batch,native,p,{"model":key,"stage":"large_DEV","rep":rep})
                times.append(row)
            if all(r["qualified"] for r in times):
                seconds = float(np.mean([r["seconds"] for r in times]))
                immutable(dev/(prefix+".json"),{**times[0],"seconds":seconds, "repetitions":2})
                candidates.append({"mode":mode,"batch":batch,"development_seconds":seconds,
                                   "qualification_receipt":digest(check)})
        if candidates:
            choices[role] = min(candidates,key=lambda r:r["development_seconds"])
    if set(choices) != {"native","compiled","shared"} or "native_graph" not in admitted:
        raise ValueError("No qualified comparator for at least one role, or independent native graph not qualified.")
    immutable(dev/"choice.json",choices)


def run_p1(stage,key,model,frame):
    from experiments.pythia_compiler_study import run, ablations, execution as ops, budget
    # This is an isolated process. Reuse the unmodified implementations with
    # explicitly scoped outputs and registrations, never historical output paths.
    for module in (run,ablations,budget,ops):
        module.OUT = OUT/"p1"
        module.MODEL_GEOMETRY = MODELS
        module.HOME = HOME/"p1"/key
    inputs = read(HOME/"p1/inputs.json")
    immutable(ops.HOME/"inputs.json",inputs)
    if stage=="p1-qualification":
        run.qualification(model,key,inputs)
    elif stage=="p1-ablations":
        ablations.run_ablations(model,key,inputs)
    elif stage=="p1-dev":
        extension_dev(model,key,inputs,frame,run,ops)
    elif stage=="p1-smoke":
        run.pipeline_smoke(model,key,inputs)
    else:
        choice_path = run.OUT/key/"development/choice.json"
        smoke = run.OUT/key/"pipeline_smoke_extensions"/digest(choice_path)[:16]/"summary.json"
        if not read(smoke)["passed"]:
            raise RuntimeError("Large-checkpoint development smoke did not qualify.")
        registration = {"schema":"large_p1_resident_confirmation_v1","frame":digest(FRAME),
                        "inputs_sha256":digest(ops.HOME/"inputs.json"),"sources":ops.source_manifest(),
                        "development_choices":{key:read(choice_path)},"smoke_sha256":digest(smoke),
                        "design":{"fixed_budget":frame["p1_limits"]},"canonical_audit_profile":"native_graph"}
        immutable(ops.HOME/"registration_v1.json",registration)
        run.freeze = budget.freeze = lambda: read(ops.HOME/"registration_v1.json")
        if stage=="p1-confirm":
            run.confirmation(model,key,inputs)
        else:
            budget.run_budget(model,key,inputs)


def run_p2(stage,key,model,env,frame):
    from analyses import run_pythia_induction_workflows_v1 as wf
    from experiments.pythia_compiler_study import budget
    budget.MODEL_GEOMETRY = MODELS
    wf.rules.MODELS = tuple(MODELS)
    wf.rules.MODEL_GEOMETRY = MODELS
    wf.HOME = wf.staged.HOME = HOME/"p2"
    wf.OUTPUT = wf.staged.OUTPUT = OUT/"p2"
    wf.oracle.HOME = OUT/"p2_reference"
    wf.freeze = lambda: (FRAME,frame)
    if stage=="p2-seal":
        return wf.seal_test()
    groups = read(wf.HOME/"groups.json")["DEV"]
    gate = wf.OUTPUT/key/"DEV/competence.json"
    if stage=="p2-dev":
        import torch
        if not gate.exists():
            rows = []
            for g in groups:
                for r in g["discovery"]+g["heldout"]:
                    with torch.inference_mode():
                        predictions = [int(model(torch.tensor([r[name]],device="cuda"),use_cache=False)
                            .logits[0,-1].argmax().item()) for name in ("input_ids","donor_input_ids")]
                    rows.append({"id":r["identity"],"pred":predictions,"labels":r["labels"],
                                 "correct_pair":predictions==r["labels"]})
            immutable(gate,{"rows":rows,"passed":len(rows)==8 and sum(r["correct_pair"] for r in rows)>=6})
        if not read(gate)["passed"]:
            raise ValueError("Original 6/8 induction competence gate failed.")
        return wf.run_dev(model,env,key,FRAME)
    return wf.run_confirmation(model,env,key,FRAME)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("prepare","p1-qualification","p1-ablations","p1-dev","p1-smoke","p1-confirm",
                                     "p1-budget","p2-dev","p2-seal","p2-confirm"))
    p.add_argument("--model",choices=MODELS)
    p.add_argument("--weights",type=Path)
    args = p.parse_args()
    frame = plan()
    if args.stage=="prepare":
        print(json.dumps({k:frame[k] for k in ("resident_bounds","p1_per_model","p2_per_model","p1_methods")},indent=2))
    else:
        sys.path.insert(0,str(ROOT/"src"))
        if args.stage=="p2-seal":
            run_p2(args.stage,None,None,None,frame)
        elif not args.model:
            p.error("--model required for this stage")
        else:
            model,env = load(args.model,args.weights)
            if args.stage.startswith("p1-"):
                run_p1(args.stage,args.model,model,frame)
            else:
                run_p2(args.stage,args.model,model,env,frame)
