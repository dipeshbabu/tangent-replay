"""Run the individually registered Pythia-2.8B resident extension."""
import argparse
import json
import math
from pathlib import Path
import sys

from analyses import pythia_large_resident_suite as runner


def prepare(weights):
    key = "2.8b"
    source_frame = runner.ROOT/"artifacts/pythia_large_resident_suite_v1/frame.json"
    frame = runner.read(source_frame)
    weights_path = runner.WEIGHTS/(key+".json")
    receipt = runner.read(weights_path)
    canonical = receipt["official_native_safetensors"]
    if (receipt["repository"] != "EleutherAI/pythia-2.8b"
            or receipt["revision"] != "dbe7ae300a54abcdc475a33907b3dff81d25709f"
            or canonical != receipt["converted_safetensors"] or receipt["header_dtypes"] != ["F16"]):
        raise ValueError("The original native 2.8B safetensors release is required.")
    folder = weights or Path(receipt["local_directory"])
    with (folder/canonical["file"]).open("rb") as f:
        header = json.loads(f.read(int.from_bytes(f.read(8),"little")))
    elements = sum(math.prod(v["shape"]) for n,v in header.items()
                   if n != "__metadata__" and n.endswith((".weight", ".bias")) and not n.endswith(".attention.bias"))
    inputs = runner.read(runner.OLD_P1/"inputs.json")
    t = next(x for x in receipt["files"] if x["file"]=="tokenizer.json")
    if t["sha256"] != inputs["tokenizers"]["410m"]["sha256"]:
        raise ValueError("The registered token IDs require a common tokenizer.")
    inputs["tokenizers"][key] = {k:receipt[k] for k in ("repository","revision")} | {"sha256":t["sha256"],"file":"tokenizer.json"}
    runner.immutable(runner.HOME/"p1/inputs.json",inputs)
    parent_p2 = source_frame.parent/"p2"
    runner.immutable(runner.HOME/"p2/groups.json",runner.read(parent_p2/"groups.json"))
    runner.immutable(runner.HOME/"p2/design.json",runner.read(parent_p2/"design.json")|{"models":[key]})
    sources = {k:v for k,v in frame["sources_and_inputs"].items()
               if not k.startswith(("artifacts/pythia_large_ranking_v1/weights/",
                                    "artifacts/pythia_large_resident_suite_v1/"))}
    for p in (source_frame, weights_path, Path(__file__).resolve(), runner.HOME/"p1/inputs.json",
              runner.HOME/"p2/groups.json", runner.HOME/"p2/design.json"):
        sources[p.relative_to(runner.ROOT).as_posix()] = runner.digest(p)
    if any(runner.digest(runner.ROOT/p) != value for p,value in sources.items()):
        raise ValueError("A bound resident workflow source changed.")
    frame.update(schema="pythia_28b_original_resident_study_v1", models=runner.MODELS,
                 sources_and_inputs=sources, resident_bounds={key: {
                     "parameter_bytes_fp32":4*elements,"persistent_runtime_attention_mask_bytes":32*2048**2,
                     "induction_native_readout_bytes":64*50304*4}})
    runner.immutable(runner.FRAME,frame)
    return frame


def configure():
    runner.MODELS = {"2.8b":{"layers":32,"heads":32}}
    runner.HOME = runner.ROOT / "artifacts/pythia_28b_resident_suite_v1"
    runner.OUT = runner.ROOT / "outputs/pythia_28b_resident_suite_v1"
    runner.FRAME = runner.HOME/"frame.json"


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare","p1-qualification","p1-dev","p1-ablations","p1-smoke","p1-confirm",
                                     "p1-budget","p2-dev","p2-seal","p2-confirm"))
    p.add_argument("--weights", type=Path)
    args = p.parse_args()
    configure()
    # The original builder binds the full resident workflow sources. This
    # separate receipt binds the additional geometry/namespace entry point.
    frame = prepare(args.weights)
    runner.immutable(runner.HOME/"entrypoint.json",{
        "source":runner.digest(Path(__file__)), "frame":runner.digest(runner.FRAME),
        "prior_suite":"Independent 2.8B extension. No 1B/1.4B record reused as its observation."})
    if args.stage=="prepare":
        print(runner.FRAME)
    else:
        sys.path.insert(0,str(runner.ROOT/"src"))
        if args.stage=="p2-seal":
            runner.run_p2(args.stage,None,None,None,frame)
        else:
            model,env=runner.load("2.8b",args.weights)
            if args.stage.startswith("p1-"):
                runner.run_p1(args.stage,"2.8b",model,frame)
            else:
                runner.run_p2(args.stage,"2.8b",model,env,frame)
