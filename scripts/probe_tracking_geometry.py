"""Test geometry and motion association on external Yangon development clips."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from benchmark_tracking import identity, iou, ratio, score_input, write
from tune_bytetrack_yangon import read_sequences


def replay(sequence, minimum_iou, center_gate, directed):
    _, frames, reference = sequence
    state, output = {}, []
    next_id = 0
    for time, rows in enumerate(frames):
        state = {k:v for k,v in state.items() if time-v[2]<=10}
        keys = list(state)
        known = np.asarray([state[k][0]+state[k][1]*(time-state[k][2]) for k in keys]).reshape(-1,4)
        observed = np.asarray([b["xyxy"] for b in rows]).reshape(-1,4)
        scores = iou([{"xyxy":b} for b in known], rows)
        valid = scores >= minimum_iou
        if center_gate is not None and len(known) and len(observed):
            source_center = (known[:,:2]+known[:,2:])/2
            target_center = (observed[:,:2]+observed[:,2:])/2
            distances = np.linalg.norm(source_center[:,None]-target_center[None,:],axis=2)
            height = np.maximum(1,known[:,3]-known[:,1])
            distance = distances/height[:,None]
            valid &= distance <= center_gate
            scores -= .10*distance
            if directed:
                past=np.asarray([state[k][0] for k in keys])
                vectors=(target_center[None,:]-(past[:,:2]+past[:,2:])[:,None]/2)
                velocity=np.asarray([(state[k][1][:2]+state[k][1][2:])/2 for k in keys])
                scale=np.linalg.norm(vectors,axis=2)*np.linalg.norm(velocity,axis=1)[:,None]
                cosine=np.divide((vectors*velocity[:,None]).sum(axis=2),scale,out=np.zeros_like(scale),where=scale>0)
                scores += .10*cosine
        a,b=linear_sum_assignment(np.where(valid,scores+min(scores.shape)+1,0),maximize=True)
        assigned={j:keys[i] for i,j in zip(a,b) if valid[i,j]}
        tracked=[]
        for j,box in enumerate(rows):
            identity_id=assigned.get(j)
            velocity=np.zeros(4)
            if identity_id is None:
                identity_id=next_id
                next_id+=1
            else:
                last,_,when=state[identity_id]
                velocity=(observed[j]-last)/(time-when)
            state[identity_id]=(observed[j],velocity,time)
            tracked.append(dict(box,track_id=identity_id))
        output.append(tracked)
    return identity(score_input(reference,output)[0])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache",type=Path)
    parser.add_argument("dataset",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    sequences=read_sequences(args.cache,args.dataset)
    default=(.3,None,False)
    dev=("Yangon_II_12","Yangon_II_23")
    holdout="Yangon_II_34"
    trials=[]
    for threshold,gate in product((.1,.3,.5),(None,.4,.8)):
        for direction in ((False,) if gate is None else (False,True)):
            config=(threshold,gate,direction)
            counts=sum((Counter(replay(sequences[name],*config)) for name in dev),Counter())
            trials.append(dict(config=config,**counts,**ratio(counts)))
    base=next(row for row in trials if row["config"]==default)
    best=max(trials,key=lambda row:(row["IDF1"],row is base))
    winner=best if best["IDF1"]-base["IDF1"]>=.005 else base
    write(args.output,dict(dev=dev,holdout=holdout,trials=trials,selected=winner,
                           holdout_baseline=ratio(replay(sequences[holdout],*default)),
                           holdout_selected=ratio(replay(sequences[holdout],*winner["config"]))))


if __name__=="__main__":
    main()

