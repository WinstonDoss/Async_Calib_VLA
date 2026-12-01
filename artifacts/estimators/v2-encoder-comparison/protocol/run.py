"""Train matched-budget delay heads, then evaluate their locked checkpoints."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from cache import BUTTON, FAUCET, ROOT
from lerobot_metaworld_delay.estimator_data import HISTORY, MAX_DELAY
from lerobot_metaworld_delay.estimator_models import DelayMatcher

SEEDS=(1729,1730,1731)
ARMS=("button","all","without-faucet")
STEPS,BATCH,INTERVAL=1920,128,320
OUT=Path("scores")
MS=12.5


def allowed(task,arm):
    return arm=="all" or (arm=="button" and task==BUTTON) or (arm=="without-faucet" and task!=FAUCET)


class Data:
    def __init__(self,split,items):
        paths=[r["path"] for r in items if r["path"].startswith(split+"/")]
        assert paths and all((ROOT/p).is_file() for p in paths)
        sizes=[]
        for p in paths:
            with np.load(ROOT/p) as d:
                sizes.append((len(d["age"]),int(d["ix"][-1])+1))
        n,f=np.sum(sizes,axis=0)
        self.feats=torch.empty((int(f),12288),dtype=torch.float16)
        rows=np.empty((n,12),np.float32)
        ix=np.empty(n,np.int64)
        ages=np.empty(n,np.int64)
        vstarts=[]
        self.meta=[]
        self.mom=[]
        self.query_ep=[]
        self.query_t=[]
        self.step_ep=[]
        self.step_t=[]
        self.valid_train=[]
        self.valid_prefix=[]
        offset=ft=0
        for ep,(p,(length,frames)) in enumerate(zip(paths,sizes)):
            with np.load(ROOT/p) as d:
                sl=slice(offset,offset+length)
                age=d["age"].astype(np.int64)
                t=np.arange(length)
                eligible=t[age<=t]
                self.valid_train.append(eligible)
                # If a recorded episode ends before its initial capture, no supervised
                # match can reference a recorded state in that episode.
                self.meta.append(dict(task=p.split("/")[1],episode=Path(p).stem,position=int(d["position"]),
                                      k=int(d["k"]),baseline=int(d["baseline"]),success=int(d["success"]),
                                      length=length,eligible_training_steps=len(eligible)))
                vstarts.append(offset)
                ep_rows=d["rows"]
                self.mom.append((ep_rows.mean(0),np.square(ep_rows).mean(0)))
                rows[sl]=ep_rows
                ix[sl]=d["ix"].astype(np.int64)+ft
                ages[sl]=age
                self.feats[ft:ft+frames].copy_(torch.from_numpy(d["feat"]))
                ft+=frames
                offset+=length
                times=t[t>=MAX_DELAY]
                queries=times[times%int(d["k"])==0]
                for seq,epout,tout in ((times,self.step_ep,self.step_t),(queries,self.query_ep,self.query_t)):
                    epout.append(np.full(len(seq),ep,np.int64))
                    tout.append(seq)
        self.offset=np.array(vstarts)
        self.starts=torch.from_numpy(self.offset).cuda()
        self.rows=torch.from_numpy(rows).cuda()
        self.ages=torch.from_numpy(ages).cuda()
        self.ix=ix
        self.mom=np.asarray(self.mom)
        self.query_ep,self.query_t,self.step_ep,self.step_t=map(np.concatenate,(self.query_ep,self.query_t,self.step_ep,self.step_t))
        self.lengths=np.array([len(v) for v in self.valid_train])
        self.pool=np.concatenate(self.valid_train)
        self.poolstart=np.cumsum(self.lengths)-self.lengths
        self.lags=torch.arange(1-HISTORY,1,device="cuda")
        self.delay_axis=torch.arange(MAX_DELAY+1,device="cuda")
        print("loaded",split,len(paths),"episodes",int(n),"frames",flush=True)

    def batch(self,ep,t,mean,std):
        ep=np.asarray(ep)
        t=np.asarray(t)
        frames=self.ix[self.offset[ep]+t]
        features=self.feats[torch.from_numpy(frames)].cuda().float()
        ep=torch.from_numpy(ep).cuda()
        t=torch.from_numpy(t).cuda()
        start=self.starts[ep]
        now=start+t
        age=self.ages[now]
        h=t[:,None]+self.lags
        hist=(self.rows[start[:,None]+h.clamp_min(0)]-mean)/std
        hist.masked_fill_((h<0)[:,:,None],0)
        return features,hist,t[:,None]>=self.delay_axis,age,(self.rows[now-torch.minimum(age,t),:3]-mean[:3])/std[:3]


@torch.inference_mode()
def predict(data,model,mean,std,ep,t):
    pred=[]
    labels=[]
    for at in range(0,len(ep),512):
        x,h,mask,age,_=data.batch(ep[at:at+512],t[at:at+512],mean,std)
        scores,_=model(x,h,mask)
        pred.append(scores.argmax(1).cpu().numpy())
        labels.append(age.cpu().numpy())
    return np.concatenate(pred),np.concatenate(labels)


def dev_score(data,model,mean,std,selected):
    ep,t=data.query_ep,data.query_t
    keep=selected[ep]
    ep,t=ep[keep],t[keep]
    pred,age=predict(data,model,mean,std,ep,t)
    n=np.bincount(ep,minlength=len(selected))
    sums=np.bincount(ep,weights=np.abs(pred-age)*MS,minlength=len(selected))
    by_task={}
    for i in np.flatnonzero(n):
        by_task.setdefault(data.meta[i]["task"],[]).append(sums[i]/n[i])
    return float(np.mean([np.mean(v) for v in by_task.values()]))


def train(data,dev,arm,seed):
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    model=DelayMatcher(feature_size=12288).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4)
    group=np.array([allowed(m["task"],arm) for m in data.meta])
    ids=np.flatnonzero(group & (data.lengths>0))
    weights=data.mom[ids].mean(0)
    mean=torch.tensor(weights[0],device="cuda")
    std=torch.tensor(np.sqrt(np.maximum(weights[1]-weights[0]**2,1e-10)),device="cuda")
    # Random permutation cycles guarantee coverage of every eligible training episode.
    draws=np.concatenate([rng.permutation(ids) for _ in range((STEPS*BATCH+len(ids)-1)//len(ids))])[:STEPS*BATCH].reshape(STEPS,BATCH)
    assert np.array_equal(np.unique(draws),ids)
    selection=np.array([allowed(m["task"],arm) for m in dev.meta])
    best=float("inf")
    log=[]
    for step,ep in enumerate(draws,1):
        t=data.pool[data.poolstart[ep]+rng.integers(data.lengths[ep])]
        x,h,mask,age,xyz=data.batch(ep,t,mean,std)
        logits,pose=model(x,h,mask)
        loss=F.cross_entropy(logits,age)+0.1*F.smooth_l1_loss(pose,xyz)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step%INTERVAL==0:
            model.eval()
            val=dev_score(dev,model,mean,std,selection)
            log.append(dict(step=step,dev_mae_ms=val))
            if val<best:
                best=val
                path=OUT/f"{arm}-{seed}.pt"
                torch.save(dict(model=model.state_dict(),mean=mean,std=std,arm=arm,seed=seed,step=step,dev_mae_ms=best),path.with_suffix(".tmp"))
                path.with_suffix(".tmp").replace(path)
            model.train()
    info=dict(arm=arm,seed=seed,examples=int(draws.size),train_episodes=len(ids),eligible_of=int(group.sum()),
              dev_episodes=int(selection.sum()),history=log)
    (OUT/f"{arm}-{seed}.json").write_text(json.dumps(info,indent=2))
    print("trained",arm,seed,"episodes",len(ids),"best dev",round(best,2),flush=True)


def evaluate(test,arm,seed):
    ck=torch.load(OUT/f"{arm}-{seed}.pt",weights_only=True)
    model=DelayMatcher(feature_size=12288).cuda().eval()
    model.load_state_dict(ck["model"])
    ep=np.repeat(np.arange(len(test.meta)),[m["length"] for m in test.meta])
    t=np.arange(len(ep))-test.offset[ep]
    pred,age=predict(test,model,ck["mean"],ck["std"],ep,t)
    error=np.abs(pred-age)
    cadence=np.array([m["k"] for m in test.meta])[ep]
    q=(t%cadence==0)
    counts={}
    post=t>=MAX_DELAY
    for prefix,select in (("steps",post),("queries",q & post),("all_steps",np.ones(len(ep),bool)),("all_queries",q)):
        for key,values in (("count",None),("abs_steps",error),("exact",error==0)):
            counts[f"{prefix}_{key}"]=np.bincount(ep[select],weights=None if values is None else values[select],minlength=len(test.meta)).astype(np.int64)
    path=OUT/f"test-{arm}-{seed}.csv"
    with path.with_suffix(".tmp").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["arm","training_seed",*test.meta[0],*counts])
        writer.writeheader()
        for i,meta in enumerate(test.meta):
            writer.writerow(dict(arm=arm,training_seed=seed,**meta,**{k:v[i] for k,v in counts.items()}))
    path.with_suffix(".tmp").replace(path)
    # Keep the diagnostic input/outputs for independent exact online replay.
    keys=[(BUTTON,"pos16_k16_b100",48),(FAUCET,"pos17_k24_b200",48),("assembly-v3","pos18_k32_b150",64)]
    audit={}
    for task,name,target in keys:
        i=next(i for i,m in enumerate(test.meta) if m["task"]==task and m["episode"]==name)
        step=min(target,test.meta[i]["length"]-1)
        j=np.flatnonzero((ep==i)&(t==step))
        if len(j):
            audit[f"{task}/{name}"]=[int(step),int(pred[j[0]])]
    (OUT/f"audit-{arm}-{seed}.json").write_text(json.dumps(audit))
    print("tested",arm,seed,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["train","test"])
    parser.add_argument("arms",nargs="+",choices=ARMS)
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    items=json.loads(Path("manifest.json").read_text())
    if args.mode=="train":
        items=[r for r in items if any(allowed(r["path"].split("/")[1],arm) for arm in args.arms)]
        trainset=Data("train",items)
        dev=Data("dev",items)
        for arm in args.arms:
            for seed in SEEDS:
                if not (OUT/f"{arm}-{seed}.json").exists():
                    train(trainset,dev,arm,seed)
    else:
        test=Data("test",items)
        for arm in args.arms:
            for seed in SEEDS:
                evaluate(test,arm,seed)


if __name__=="__main__":
    main()
