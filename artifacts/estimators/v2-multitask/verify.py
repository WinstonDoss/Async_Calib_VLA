"""Independently replay selected raw frames through the original single-query estimator."""
import json
from pathlib import Path
import numpy as np
import torch
from cache import read_episode, BUTTON, FAUCET
from run import SEEDS,ARMS,OUT
from lerobot_metaworld_delay.estimator_models import DelayMatcher
from lerobot_metaworld_delay.estimator_training import OnlineEstimator,visual_encoder

def main():
    manifest={r["path"]:r for r in json.loads(Path("manifest.json").read_text())}
    encoder=visual_encoder()
    raw={}
    total=0
    for arm in ARMS:
        for seed in SEEDS:
            ck=torch.load(OUT/f"{arm}-{seed}.pt",weights_only=True)
            info=json.loads((OUT/f"{arm}-{seed}.json").read_text())
            assert min(info["history"],key=lambda x:x["dev_mae_ms"])["step"]==ck["step"]
            assert info["examples"]==245760
            model=DelayMatcher().cuda().eval()
            model.load_state_dict(ck["model"])
            estimator=OnlineEstimator(encoder,model,dict(**ck,name="matcher",temperature=1.0))
            audit=json.loads((OUT/f"audit-{arm}-{seed}.json").read_text())
            for key,(step,pred) in audit.items():
                if key not in raw:
                    item=manifest["test/"+key+".npz"]
                    _,image,data=read_episode(item)
                    raw[key]=image,data
                images,d=raw[key]
                rgb=images[d["ix"][step]]
                # State and previous action are the original causal values in records().
                value,_=estimator(rgb,d["rows"][:step+1,:4],d["rows"][1:step+1,8:12])
                assert value==pred,(arm,seed,key,value,pred)
                total+=1
    assert total>=len(ARMS)*len(SEEDS)*2
    print("Verified",total,"original online predictions and 9 validation selections.")
if __name__=="__main__":
    main()
