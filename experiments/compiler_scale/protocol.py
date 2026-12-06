"""Metadata-only registration and finite allocation for compiler extensions."""
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
HOME=ROOT/'artifacts/compiler_scale'
OUT=ROOT/'outputs/compiler_scale'
SEED=6271030
FRACTIONS=(.05,.10,.20,.50)
BANKS=(256,1024)
PRIMARY=dict(model='qwen',bank=1024,fraction=.10,
    outcome='compiled minus development-selected native complete request seconds')
LIMITS=dict(worker_wall_hours=12,gpu_wall_hours=72,minimum_available_ram_mib=512,
    bank_request_seconds=600,workflow_seconds=7200,
    mapped_page_advice_floor_mib=1536,maximum_cuda_allocated_mib=3072,
    transfer_chunk_mib=16,
    maximum_cuda_reserved_mib=3584,restoration_allowance_mib=16,
    fp32_scaled_infinity=1e-4,fp32_scaled_l2=1e-4,contrast_absolute_tolerance=1e-4,
    workflow_groups=8,discovery_per_workflow=4,evaluation_per_workflow=4,
    development_workflows=2,repetitions=2,ig_steps=5)
MODELS={
 'qwen':dict(id='Qwen/Qwen2.5-1.5B',revision='8faed761d45a263340a0528343f099c05c9a4323',
     snapshot=ROOT/'artifacts/model_cache/qwen_scaling_20261027/qwen25_15b/8faed761d45a263340a0528343f099c05c9a4323',
     interface='whole attention heads and whole MLPs'),
 'control':dict(id='Qwen/Qwen2.5-0.5B',revision='060db6499f32faf8b98477b0a26969ef7d8b9987',
     snapshot=Path('D:/hf_cache/hub/models--Qwen--Qwen2.5-0.5B/snapshots/060db6499f32faf8b98477b0a26969ef7d8b9987'),
     interface='whole attention heads and whole MLPs; descriptive offloading control'),
 'hybrid':dict(id='Qwen/Qwen3.5-2B-Base',revision='b1485b2fa6dfa1287294f269f5fb618e03d52d7c',
     snapshot=ROOT/'artifacts/model_cache/qwen_scaling_20261027/qwen35_2b/b1485b2fa6dfa1287294f269f5fb618e03d52d7c',
     interface='whole token mixers and whole MLPs; separately qualified extension')}


def candidate_bank(scores,fraction,count,seed):
    import numpy as np
    scores=np.asarray(scores,float);n=len(scores);keep=max(1,int(n*fraction))
    if scores.ndim!=1 or not np.isfinite(scores).all():raise ValueError('Finite native node scores required.')
    order=np.argsort(-np.abs(scores),kind='stable');rng=np.random.default_rng(seed)
    result=[];seen=set()
    for trial in range(100000):
        if trial==0:indices=order[:keep]
        elif trial%4==0:indices=rng.choice(n,keep,replace=False)
        else:
            indices=order[:keep].copy();swaps=min(n-keep,max(1,int(np.ceil(keep*.25))))
            indices[rng.choice(keep,swaps,replace=False)]=rng.choice(order[keep:],swaps,replace=False)
        mask=np.zeros(n,bool);mask[indices]=True;key=np.packbits(mask).tobytes()
        if key not in seen:seen.add(key);result.append(mask)
        if len(result)==count:return np.asarray(result)
    raise ValueError('Never pad a bank with duplicate circuits.')
