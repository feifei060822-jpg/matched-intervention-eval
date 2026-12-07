"""Evaluate a public historical demand trace in an offline fluid routing model."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timedelta
import heapq
import json
from pathlib import Path
import re
import tarfile

import numpy as np
from threadpoolctl import threadpool_limits

from run_real import HERE, sha, write_json

FILE='directed-abilene-zhang-5min-over-6months-ALL-native.tgz'
ARCHIVE_SHA='2f311130d77e40db88da1aa6db8055b6fce8d077bf4bae87398563e1b84e70ce'
WEEKS=('20040301','20040308','20040828','20040904')
BLOCK=144
CUT=72
TIMESTAMP=re.compile(r'demandMatrix-abilene-zhang-5min-(\d{8}-\d{4})\.txt')
DEMAND=re.compile(r'^\s*(\S+)\s+\(\s*(\S+)\s+(\S+)\s*\)\s+\S+\s+([\d.eE+\-]+)\s+\S+\s*$')


def graph_inputs():
    g=json.loads((HERE/'abilene_graph.json').read_text(encoding='utf8'))
    costs={(a,b):int(w) for x,y,w in g['undirected_costs'] for a,b in ((x,y),(y,x))}
    assert len(costs)==30 and all(w>0 for w in costs.values())
    nodes=sorted(set(a for a,b in costs))
    assert len(nodes)==12
    return costs,nodes


def incidence(costs,nodes,origin_destinations,excluded=()):
    keys=sorted(costs)
    indexed={edge:i for i,edge in enumerate(keys)}
    adjacency=defaultdict(list)
    for (a,b),w in costs.items():
        if set((a,b))!=set(excluded):
            adjacency[a].append((b,w))
    route=defaultdict(dict)
    for origin in nodes:
        heap=[(0,(origin,))]
        while heap:
            distance,path=heapq.heappop(heap)
            z=path[-1]
            if z in route[origin]:
                continue
            route[origin][z]=path
            for d,w in adjacency[z]:
                if d not in route[origin]:
                    heapq.heappush(heap,(distance+w,path+(d,)))
        if set(route[origin])!=set(nodes):
            return None
    x=np.zeros((len(origin_destinations),len(costs)))
    for i,(a,b) in enumerate(origin_destinations):
        path=route[a][b]
        for edge in zip(path,path[1:]):
            assert set(edge)!=set(excluded)
            x[i,indexed[edge]]=1.
        z=x[i]>0
        assert z.sum()==len(path)-1
    return x


def timestamps():
    return [[(datetime.strptime(day,'%Y%m%d')+timedelta(minutes=5*i)).strftime('%Y%m%d-%H%M')
             for i in range(2016)] for day in WEEKS]


def input_matrices(path,pairs):
    expected=timestamps()
    required=set(y for days in expected for y in days)
    results={}
    ordered={x:i for i,x in enumerate(pairs)}
    with tarfile.open(path,'r|gz') as archive:
        for member in archive:
            m=TIMESTAMP.fullmatch(Path(member.name).name)
            if not m or m[1] not in required:
                continue
            identifier=m[1]
            if not member.isfile() or member.size>100000 or identifier in results:
                raise ValueError(f'Unexpected matrix type, size or duplicate: {identifier}')
            text=archive.extractfile(member).read().decode('ascii')
            if f'time  = {identifier}' not in text or 'unit  = MBITPERSEC' not in text:
                raise ValueError(f'Unexpected matrix metadata: {identifier}')
            mode=False
            row=np.zeros(len(pairs))
            seen=set()
            for line in text.splitlines():
                content=line.strip()
                if not content or content.startswith('#'):
                    continue
                if content=='DEMANDS (':
                    mode=True
                    continue
                if mode and content==')':
                    mode=False
                    break
                if not mode:
                    continue
                f=DEMAND.fullmatch(content)
                if not f:
                    raise ValueError(f'Invalid SNDlib demand row: {identifier}')
                _,origin,goal,demand=f.groups()
                pair=(origin,goal)
                if pair not in ordered or pair in seen:
                    raise ValueError(f'Invalid or repeated OD pair: {identifier}')
                seen.add(pair)
                row[ordered[pair]]=float(demand)/1000
            if mode or not seen or not np.isfinite(row).all() or row.min() < 0:
                raise ValueError(f'Inconsistent matrix values: {identifier}')
            results[identifier]=row
            if len(results)==len(required):
                break
    missing=sorted(required-set(results))
    if missing:
        raise ValueError(f'Missing {len(missing)} planned five-minute records; first {missing[:5]}')
    return np.asarray([[results[key] for key in days] for days in expected])


def regress(x,y):
    return np.linalg.lstsq(x.reshape(-1,4),y.ravel(),rcond=None)[0]


def design(x,ids):
    ids=np.asarray(ids)
    v=x[...,ids[:,None]-np.asarray([4,3,2])]
    return np.concatenate([np.ones((*v.shape[:-1],1)),v],axis=-1)


def error(pred,target):
    return np.mean((pred-target)**2,axis=(0,2))


def scenario(design0,design1,calibration,testing,edges,failed):
    base_cal=calibration @ design0
    cut_cal=calibration @ design1
    diverted=(cut_cal-base_cal).mean(axis=(0,1))
    candidates=[i for i,name in enumerate(edges) if set(name)!=set(failed) and diverted[i]>1e-10]
    if not candidates:
        return None
    j=min(candidates,key=lambda i:(-diverted[i],edges[i]))
    normal_train=base_cal[...,j]; cut_train=cut_cal[...,j]
    target_ids=np.arange(4,normal_train.shape[-1])
    normal_x=design(normal_train,target_ids)
    cut_x=design(cut_train,target_ids)
    ar0=regress(normal_x,normal_train[...,target_ids])
    ar_blind_alt=regress(normal_x,cut_train[...,target_ids])
    ar1=regress(cut_x,cut_train[...,target_ids])
    normal=(testing @ design0)[...,j].reshape(-1,BLOCK)
    alternative=(testing @ design1)[...,j].reshape(-1,BLOCK)
    paths=np.stack([normal,np.where(np.arange(BLOCK)<CUT,normal,alternative)])
    pre=np.arange(CUT,CUT+2)
    post=np.arange(CUT+2,CUT+32)
    fpre=design(paths,pre); fpost=design(paths,post)
    np.testing.assert_array_equal(fpre[0],fpre[1])
    ypre=paths[...,pre]
    ypost=paths[...,post]
    blind=(ypre[1]-ypre[0])**2*.25
    risk0={
        'shared_floor':blind.mean(axis=-1),
        'last_value':error(fpre[...,-1],ypre),
        'intact_ar3':error(fpre@ar0,ypre),
        'route_mixture':error(fpre@((ar0+ar_blind_alt)/2),ypre),
        'flag_ar3':error(np.stack([fpre[0]@ar0,fpre[1]@ar_blind_alt]),ypre),
    }
    for name in ('last_value','intact_ar3','route_mixture'):
        if np.min(risk0[name]-risk0['shared_floor']) < -1e-12:
            raise ValueError(f'History-only predictor goes below pairwise floor in {name}.')
    risk1={
        'last_value':error(fpost[...,-1],ypost),
        'intact_ar3':error(fpost@ar0,ypost),
        'flag_ar3':error(np.stack([fpost[0]@ar0,fpost[1]@ar1]),ypost),
    }
    first=fpost[1,:,0,-1]
    assert np.array_equal(first,alternative[:,CUT])
    return {'failed':failed,'monitor':edges[j],'offline_mean_extra_Gbps':float(diverted[j]),
            'prospective_rmse':{k:float(v.mean()**.5) for k,v in risk0.items()},
            'observed_rmse':{k:float(v.mean()**.5) for k,v in risk1.items()},
            'prospective_block_mse':{k:v.tolist() for k,v in risk0.items()},
            'observed_block_mse':{k:v.tolist() for k,v in risk1.items()}}


def main(path):
    if sha(path)!=ARCHIVE_SHA:
        raise ValueError('The SNDlib file does not match the retained source download.')
    costs,nodes=graph_inputs()
    pairs=[(a,b) for a in nodes for b in nodes if a!=b]
    raw=input_matrices(path,pairs)
    edges=sorted(costs)
    intact=incidence(costs,nodes,pairs)
    edge_cuts=sorted(set(tuple(sorted(e)) for e in edges))
    records=[]
    excluded=[]
    for removed in edge_cuts:
        cut=incidence(costs,nodes,pairs,removed)
        if cut is None:
            excluded.append({'edge':removed,'reason':'disconnects at least one ordered pair'})
            continue
        r=scenario(intact,cut,raw[:2],raw[2:],edges,removed)
        if r is None:
            excluded.append({'edge':removed,'reason':'no training-positive surviving monitored edge'})
        else:
            records.append(r)
    if not records:
        raise ValueError('No eligible historical topology scenario.')
    labels=[(r['prospective_rmse'],r['observed_rmse']) for r in records]
    early,late=[{m:float(np.median([s[i][m] for s in labels])) for m in labels[0][i]} for i in (0,1)]
    flags_better=sum(r['flag_ar3']<r['route_mixture'] for r,l in labels)
    last_better=sum(l['last_value']<l['intact_ar3'] for r,l in labels)
    pass_floor=sum(r['flag_ar3']<r['shared_floor'] for r,l in labels)
    out={'counts':{'eligible':len(records),'excluded':len(excluded),'blocks':int(raw.shape[1])//BLOCK*2,
                  'early_flag_beats_mixture':flags_better,'early_flag_beats_shared_floor':pass_floor,
                  'late_last_beats_intact_ar3':last_better,
                  'both_changes':sum(r['flag_ar3']<r['route_mixture'] and l['last_value']<l['intact_ar3'] for r,l in labels)},
         'prospective_median_rmse':early,'observed_median_rmse':late,'episodes':records,'excluded':excluded,
         'provenance':{'archive_sha256':ARCHIVE_SHA,'first_days':WEEKS,'n_od_entries':len(pairs),
                       'protocol_sha256':sha(HERE/'traffic_trace_protocol.md'),'script_sha256':sha(Path(__file__)),
                       'graph_sha256':sha(HERE/'abilene_graph.json')}}
    write_json(HERE/'results/summaries/traffic_trace.json',out)
    print(json.dumps({k:out[k] for k in ('counts','prospective_median_rmse','observed_median_rmse')},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,default=HERE/'inputs/abilene'/FILE)
    with threadpool_limits(limits=1):
        main(p.parse_args().archive)
