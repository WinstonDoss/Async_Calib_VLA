"""Verify and encode the pinned v2 corpus one episode at a time on the training host."""
import collections
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import hashlib
import io
import json
import os
from pathlib import Path
import threading
import time

import numpy as np
import requests
import torch
from lerobot_metaworld_delay.estimator_training import visual_encoder
from lerobot_metaworld_delay.estimator_data import records, MAX_DELAY

REPO="pmishra3/async-calib-vla-delay"
REV="21c0fb475bcb5938b0b0400373022d6fbf027315"
API=f"https://huggingface.co/api/datasets/{REPO}/tree/{REV}"
HUB=f"https://huggingface.co/datasets/{REPO}/resolve/{REV}"
ROOT=Path("cache")
BUTTON="button-press-topdown-v3"
FAUCET="faucet-open-v3"
POSITIONS={"train":range(12),"dev":range(12,16),"test":range(16,20)}
tls=threading.local()


def get(url):
    if not hasattr(tls,"http"):
        tls.http=requests.Session()
    for attempt in range(12):
        try:
            r=tls.http.get(url,timeout=(15,90))
            if r.ok:
                return r
            if r.status_code==429:
                time.sleep(max(5,int(r.headers.get("retry-after",30))))
            r.raise_for_status()
        except requests.RequestException:
            if attempt==11:
                raise
            time.sleep(min(45,2**attempt))


def catalog():
    if Path("manifest.json").exists():
        return json.loads(Path("manifest.json").read_text())
    tasks=[x["path"].split("/")[-1] for x in get(API+"/train").json()]
    assert len(tasks)==34
    tasks.sort(key=lambda t:(t!=BUTTON,t!=FAUCET,t))
    groups=[(s,t) for t in tasks for s in POSITIONS]
    def get_group(group):
        split,task=group
        listing=get(f"{API}/{split}/{task}?limit=1000").json()
        expected={f"{split}/{task}/pos{p:02d}_k{k}_b{b}.npz" for p in POSITIONS[split] for k in (16,24,32) for b in (0,50,100,150,200)}
        assert {f["path"] for f in listing}==expected
        return [dict(path=x["path"],sha=x["lfs"]["oid"],size=x["size"]) for x in listing]
    with ThreadPoolExecutor(10) as pool:
        items=sum(pool.map(get_group,groups),[])
    Path("manifest.json").write_text(json.dumps(items))
    return items


def read_episode(item):
    path=item["path"]
    s,task,name=path.split("/")
    local=Path("../button-source-comparison/v2")/s/name if s!="test" else Path("../v2-button-test")/name
    if task==BUTTON and local.exists():
        payload=local.read_bytes()
    else:
        payload=get(f"{HUB}/{path}").content
    assert len(payload)==item["size"] and hashlib.sha256(payload).hexdigest()==item["sha"],path
    with np.load(io.BytesIO(payload)) as d:
        state,action,age=d["state"],d["action"],d["age"]
        k,p,b=map(int,(d["k"],d["position"],d["baseline_ms"]))
        assert p in POSITIONS[s] and name==f"pos{p:02d}_k{k}_b{b}.npz" and str(d["task"])==task and int(d["seed"])==20000+p
        t=np.arange(len(state))
        arrivals=(t%3==0)&~np.isin(t,d["dropped_arrivals"])
        idx=arrivals.cumsum()-1
        captured=t[arrivals][idx]-int(d["baseline_steps"])
        assert np.array_equal(age,np.minimum(24,t-captured))
        images=d["image"]
        assert images.shape==(len(t),128,128,3) and state.shape==action.shape==(len(t),4)
        assert np.isfinite(state).all() and np.isfinite(action).all()
        unique=images[arrivals]
        assert np.array_equal(unique[idx],images)
        return item,unique,dict(rows=records(state,action[:-1]),age=age.astype(np.uint8),
                                ix=idx.astype(np.int16), success=bool(d["success"]),k=k,position=p,baseline=b)


def cache():
    torch.set_num_threads(2)
    from v2_siglip import V2SigLIP
    encoder=V2SigLIP().cuda().eval()
    items=catalog()
    todo=[x for x in items if not (ROOT/x["path"]).exists()]
    print("episodes",len(items),"remaining",len(todo),"download GB",round(sum(x["size"] for x in todo)/1e9,1),flush=True)
    # Bound the number of decoded episodes waiting for the GPU.
    workers=int(os.environ.get("CACHE_WORKERS",14))
    with ThreadPoolExecutor(workers) as pool, torch.inference_mode():
        queue=collections.deque()
        it=iter(todo)
        def schedule():
            item=next(it,None)
            if item is not None:
                queue.append(pool.submit(read_episode,item))
        for _ in range(workers*2):
            schedule()
        done=0
        while queue:
            item,images,data=queue.popleft().result()
            schedule()
            rgb=torch.from_numpy(images)
            feat=torch.cat([encoder(part).half().cpu() for part in rgb.split(32)]).numpy()
            path=ROOT/item["path"]
            path.parent.mkdir(exist_ok=True,parents=True)
            with path.with_suffix(".tmp").open("wb") as f:
                np.savez(f,feat=feat,**data)
            path.with_suffix(".tmp").replace(path)
            done+=1
            if done%20==0:
                print(done,item["path"],flush=True)
    print("cache complete",len(items),flush=True)


if __name__=="__main__":
    cache()
