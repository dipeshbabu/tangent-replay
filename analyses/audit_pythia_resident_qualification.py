"""Independently recompute first-stage P1 qualification from complete native vocabulary arrays."""
import argparse
from pathlib import Path
import numpy as np

from analyses.pythia_large_resident_suite import ROOT, digest, immutable, read


def test(actual, expected, actual_margin, ref_margin):
    if (actual.dtype!=np.float32 or expected.dtype!=np.float32 or
        actual.shape!=expected.shape or actual.shape!=(14,50304) or
        actual_margin.shape!=ref_margin.shape or ref_margin.shape!=(14,)):
        raise ValueError("Qualification packet changed dimensions or precision.")
    first = np.asarray(actual_margin,float)
    second = np.asarray(ref_margin,float)
    gap = first-second
    err = float(np.max(np.abs(gap)))
    margin_l2 = float(np.linalg.norm(gap))/max(1.,float(np.linalg.norm(second)))
    residual=actual.astype(float)-expected.astype(float)
    inf=float(np.max(np.abs(residual)))/max(1.,float(np.max(np.abs(expected))))
    vector_l2=float(np.linalg.norm(residual))/max(1.,float(np.linalg.norm(expected.astype(float))))
    finite=all(np.isfinite(x).all() for x in (actual,expected,first,second))
    winners=bool(np.array_equal(actual.argmax(-1),expected.argmax(-1)))
    return {"passed":bool(finite and winners and max(err,margin_l2,inf,vector_l2)<=1e-4),
        "margin_absolute":err,"margin_scaled_l2":margin_l2,"vocabulary_scaled_infinity":inf,
        "vocabulary_scaled_l2":vector_l2,"all_argmax_equal":winners}


def audit(key):
    suite="pythia_28b_resident_suite_v1" if key=="2.8b" else "pythia_large_resident_suite_v1"
    base=ROOT/"outputs"/suite/"p1"/key/"qualification"
    doc=read(base/"summary.json")
    n={"1b":144,"1.4b":408,"2.8b":1056}[key]
    cells=[]
    for task in ("ioi","colors"):
        for g in (0,1):
            p=base/f"{task}_{g}.npz"
            h=read(p.with_suffix(".json"))
            if h not in doc["cases"] or digest(p)!=h["arrays_sha256"]:
                raise ValueError("Source record or raw data changed.")
            with np.load(p,allow_pickle=False) as z:
                masks=z["masks"]
                if masks.shape!=(14,n) or not masks[0].all() or masks[1].any():
                    raise ValueError("Invalid qualification mask geometry.")
                ref=z["reference_logits"]
                target=z["reference_contrasts"]
                modes=set()
                for r in h["comparisons"]:
                    name=f"{r['mode']}_b{r['batch']}"
                    if name in modes:
                        raise ValueError("Duplicated profile.")
                    modes.add(name)
                    result=test(z[name+"_logits"],ref,z[name+"_contrasts"],target)
                    if r["passed"]!=result["passed"]:
                        raise ValueError("Independent replay differs from recorded numerical gate.")
                    cells.append({"task":task,"group":g,"profile":name,**result,
                        "state_and_memory_restored":h["state_restored"] and h["temporary_restoration_passed"]})
            if len(modes)!=22:
                raise ValueError("Incomplete numerical qualification.")
    passed=sum(c["passed"] and c["state_and_memory_restored"] for c in cells)
    evidence={"model":key,"source_summary":digest(base/"summary.json"),"auditor":digest(Path(__file__)),
              "context_profile_cells":len(cells),"passed":passed,"rows":cells,
              "scope":"Four exposed contexts per checkpoint, 22 profile/batch choices per context, 14 whole-head/MLP masks. "
                      "Native restoration and resource measurements from original worker; independent CPU numerical replay."}
    p=ROOT/"artifacts"/suite/"independent_qualification"/(key+".json")
    immutable(p,evidence)
    print(key,passed,"/",len(cells))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("models",nargs="+",choices=("1b","1.4b","2.8b"))
    for key in p.parse_args().models:
        audit(key)
