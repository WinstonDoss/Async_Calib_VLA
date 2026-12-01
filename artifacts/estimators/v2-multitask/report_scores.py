"""Summarize paired, post-startup tests without mixing task sizes or rollout lengths."""
import csv
import json
import hashlib
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from run import ARMS, BUTTON, FAUCET, MS, OUT, SEEDS

def summarize(rows,metric):
    episode=defaultdict(list)
    total=defaultdict(lambda:[0,0])
    hits=defaultdict(int)
    sizes=defaultdict(int)
    for r in rows:
        n=r[metric+"_count"]
        if n==0:
            continue
        a,s,t=r["arm"],r["training_seed"],r["task"]
        episode[a,s,t].append(MS*r[metric+"_abs_steps"]/n)
        total[a,s][0]+=r[metric+"_abs_steps"]*MS
        total[a,s][1]+=n
        hits[a,s]+=r[metric+"_exact"]
        sizes[a,s]+=1
    by_arm={}
    for a in ARMS:
        by_seed=[]
        for s in SEEDS:
            per_task=[mean(v) for (arm,seed,_),v in episode.items() if (arm,seed)==(a,s)]
            by_seed.append(mean(per_task))
        by_arm[a]=dict(mae_ms=mean(by_seed),seed_mae_ms=by_seed,
                       pooled_mae_ms=mean(total[a,s][0]/total[a,s][1] for s in SEEDS),
                       pooled_exact_pct=mean(100*hits[a,s]/total[a,s][1] for s in SEEDS))
    return dict(eligible_tasks=len({t for _,_,t in episode}),eligible_episodes=sizes[ARMS[0],SEEDS[0]],
                count=total[ARMS[0],SEEDS[0]][1],arms=by_arm)


def main():
    rows=[]
    signatures={}
    ref=None
    for a in ARMS:
        for s in SEEDS:
            p=OUT/f"test-{a}-{s}.csv"
            with p.open() as f:
                entries=list(csv.DictReader(f))
            for r in entries:
                for k in r.keys()-{"arm","episode","task"}:
                    r[k]=int(r[k])
            assert len(entries)==2040 and all(r["arm"]==a and r["training_seed"]==s for r in entries)
            keys=[(r["task"],r["episode"],r["length"],r["queries_count"],r["steps_count"]) for r in entries]
            assert len(set((x[0],x[1]) for x in keys))==2040
            if ref is None:
                ref=keys
            assert keys==ref
            rows.extend(entries)
            signatures[f"{a}-{s}"]=hashlib.sha256((OUT/f"{a}-{s}.pt").read_bytes()).hexdigest()
    tasks=sorted({r["task"] for r in rows})
    assert len(tasks)==34
    groups={"all_tasks":rows,"button":[r for r in rows if r["task"]==BUTTON],
            "faucet":[r for r in rows if r["task"]==FAUCET],
            "button_k16":[r for r in rows if r["task"]==BUTTON and r["k"]==16]}
    result={name:{m:summarize(sub,m) for m in ("queries","steps","all_queries","all_steps")} for name,sub in groups.items()}
    task_rows=[]
    for task in tasks:
        subset=[r for r in rows if r["task"]==task]
        summary=summarize(subset,"all_queries")
        post=summarize(subset,"queries") if any(r["queries_count"] for r in subset) else None
        task_rows.append(dict(task=task,eligible_test_episodes=summary["eligible_episodes"],
                              queries=summary["count"],post_queries=post["count"] if post else 0,
                              **{a:summary["arms"][a]["mae_ms"] for a in ARMS},
                              **{f"post_{a}":post["arms"][a]["mae_ms"] if post else None for a in ARMS}))
    result["all_beats_specialist_tasks"]=sum(r["all"]<r["button"] for r in task_rows)
    (OUT/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    (OUT/"checkpoint-hashes.json").write_text(json.dumps(signatures,indent=2)+"\n")
    with (OUT/"tasks.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(task_rows[0]))
        w.writeheader()
        w.writerows(task_rows)
    for group in groups:
        v=result[group]["queries"]
        print(group,v["eligible_episodes"],v["count"],{a:round(x["mae_ms"],2) for a,x in v["arms"].items()})

if __name__=="__main__":
    main()
