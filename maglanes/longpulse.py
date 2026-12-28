"""Durable, restartable 20 nm disk pulse runs. One manifest per timestep.

The physical stage lengths are in ps. Keys identify independent preparations,
not dt arms. No population inference is performed by the integrator.
"""
from pathlib import Path
from datetime import datetime
import hashlib
import json
import os
import time
import numpy as np
from .plan import Trajectory

DT = (5000, 2500, 1250, 625)
TRACE = ('mz','mean_mz2','negative_fraction')


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _save(path, content):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(content,indent=2,allow_nan=False),encoding='utf8')
    os.replace(temp,path)


def _require(ok,msg):
    if not ok:
        raise ValueError(msg)


def validate_plan(plan):
    _require(set(plan)=={'study','n','dt_as','fine_as','durations_ps','rows','interval_ps'},'plan fields')
    n=plan['n']
    dt,fine=plan['dt_as'],plan['fine_as']
    lengths=plan['durations_ps']
    _require(all(type(x) is int and x>0 for x in (n,dt,fine,plan['interval_ps'],*lengths)),'integer clock')
    _require(n in (16,32) and dt in DT and fine in DT and dt>=fine and len(lengths)==3,
             'unsupported protocol')
    ids=set()
    for d,j,trial in plan['rows']:
        _require(type(j) is int and -1000<=j<=1000 and type(d) is int and 0<=d<=5,
                 'expected D in mJ/m² and signed J in 10^9 A/m²')
        _require(type(trial) is int and 0<=trial<65536,'repeat')
        _require((d,j,trial) not in ids,'duplicate trajectory')
        ids.add((d,j,trial))
    _require(0<len(ids)<=2048,'invalid width')
    keys(plan,0)
    return plan


def keys(plan,stage):
    """Stable (grid,D,signed J) condition, replicate, stage. Identical across dt."""
    _require(type(stage) is int and 0<=stage<3,'stage')
    end=plan['durations_ps'][stage]*10**6
    return [Trajectory((plan['n']*8+d)*2048+(j+1000),rep,stage,plan['dt_as'],end,(end,)).key(plan['study'])
            for d,j,rep in plan['rows']]


def _segments(plan):
    absolute=0
    for stage,count in enumerate(plan['durations_ps']):
        for start in range(0,count,plan['interval_ps']):
            end=min(start+plan['interval_ps'],count)
            yield stage,start,end,absolute+end
        absolute+=count


def _metadata(plan,segment):
    s,lo,hi,t=segment
    return dict(stage=s,start_ps=lo,stop_ps=hi,time_ps=t,
        accepted=hi*10**6//plan['dt_as'],thermal_index=hi*10**6//plan['fine_as'],
        keys=[hex(k) for k in keys(plan,s)],trace_columns=list(TRACE))


def _state_and_trace(state,trace,plan,seg):
    n=plan['n']
    b=len(plan['rows'])
    g=np.arange(n)-(n-1)/2
    mask=g[:,None]**2+g[None,:]**2<=(n/2)**2
    _require(state.shape==(b,3,n,n) and state.dtype==np.float32 and np.isfinite(state).all()
             and not state[:,:,~mask].any(),'invalid magnetization or support')
    m=state.astype(np.float64)
    e=float(abs(np.linalg.norm(m,axis=1)[:,mask]-1).max())
    _require(e<=2.e-6,'bad spin norm')
    _require(trace.shape==(seg[2]-seg[1],b,len(TRACE)) and trace.dtype==np.float64
             and np.isfinite(trace).all() and np.max(abs(trace))<=1.000005,'invalid trace')
    z=m[:,2,mask]
    last=np.stack([z.mean(1),(z**2).mean(1),(z<0).mean(1)],axis=1)
    _require(np.allclose(last,trace[-1],rtol=0,atol=2.e-13),'last trace does not describe checkpoint')
    return e


def read_chain(folder,*,complete=True,collect=False):
    """Validate the receipt chain and recover only accepted steps. Pure NumPy."""
    folder=Path(folder)
    manifest=folder/'plan.json'
    record=json.loads(manifest.read_text())
    plan=validate_plan(record['plan'])
    digest=_sha(manifest)
    segments=list(_segments(plan))
    receipts=[]
    state=None
    frames={}
    values=[]
    for num,seg in enumerate(segments):
        token=folder/f'seg{num:04d}.json'
        blob=token.with_suffix('.npz')
        if not token.exists():
            if complete:raise ValueError('missing checkpoint receipt')
            break
        r=json.loads(token.read_text())
        _require(r['metadata']==_metadata(plan,seg) and r['previous']==digest and r['number']==num,
                 'checkpoint clock or identity mismatch')
        _require(_sha(blob)==r['payload'],'changed checkpoint')
        with np.load(blob,allow_pickle=False) as src:
            state=src['m']
            value=src['trace']
            _state_and_trace(state,value,plan,seg)
        receipts.append(r)
        if collect:
            frames[seg[3]]=state
            values.append(value)
        digest=_sha(token)
    _require(len(list(folder.glob('seg*.json')))==len(receipts),'noncontiguous checkpoints')
    final=folder/'complete.json'
    if complete or final.exists():
        _require(final.exists() and len(receipts)==len(segments),'incomplete simulation')
        done=json.loads(final.read_text())
        _require(done['last']==digest and done['spec']==_sha(manifest) and done['segments']==len(receipts),
                 'invalid completion receipt')
    else:done=None
    return dict(record=record,plan=plan,receipts=receipts,last=digest,state=state,done=done,
                frames=frames,trace=np.concatenate(values) if values else None)


def _runtime():
    import torch, triton
    from . import physics
    from .physics import philox_triton,params,demag,spectral,fields
    from . import pulse,_disk_step,common,disk,plan
    modules=[pulse,_disk_step,common,disk,plan,philox_triton,params,demag,spectral,fields,physics]
    return dict(sources={**{x.__name__:_sha(x.__file__) for x in modules},
                         'maglanes.longpulse':_sha(__file__)},
        backend=physics.ID,torch=str(torch.__version__),
        cuda=str(torch.version.cuda),triton=triton.__version__,gpu=torch.cuda.get_device_name(),
        device=list(torch.cuda.get_device_capability()),numpy=np.__version__)


def _measure(h,count):
    import torch
    log=torch.empty(count,h.width,len(TRACE),dtype=torch.float64,device='cuda')
    steps=10**6//h.dt_as
    for j in range(count):
        h.advance(steps)
        z=h.m[:,2].double()
        log[j,:,0].copy_(z.sum((1,2))/h.sites)
        log[j,:,1].copy_(z.square().sum((1,2))/h.sites)
        log[j,:,2].copy_((z<0).sum((1,2)).double()/h.sites)
    h.validate()
    return h.m.cpu().numpy(),log.cpu().numpy()


def simulate(plan,folder,*,pause_after=None,progress=print):
    """Resume the exact protocol in folder. Never skip or replace a trajectory.

    A controlled pause_after counts additional segments. Readers require the
    final receipt unless explicitly asked to verify a resumable prefix.
    """
    import torch
    from .pulse import DiskPulse
    validate_plan(plan)
    if pause_after is not None:
        _require(type(pause_after) is int and pause_after>0,'pause_after')
    started=time.perf_counter()
    folder=Path(folder)
    manifest=folder/'plan.json'
    env=_runtime()
    if not manifest.exists():
        folder.mkdir(parents=True,exist_ok=False)
        _save(manifest,dict(plan=plan,runtime=env,started=datetime.now().astimezone().isoformat()))
    old=read_chain(folder,complete=False)
    _require(old['plan']==plan and env==old['record']['runtime'],'protocol or runtime changed')
    if old['done'] is not None:
        return old['done']
    state=old['state']
    digest=old['last']
    consumed=len(old['receipts'])
    segments=list(_segments(plan))
    attempts=sorted(folder.glob('attempt*.json'))
    token=folder/f'attempt{len(attempts):04d}.json'
    info=dict(status='started',seen=consumed,started=datetime.now().astimezone().isoformat())
    _save(token,info)
    try:
        n,dt,fine=plan['n'],plan['dt_as'],plan['fine_as']
        h=DiskPulse(n,len(plan['rows']),dt,fine)
        torch.cuda.reset_peak_memory_stats()
        s_last=None
        if state is None:state=h.initial()
        else:state=torch.from_numpy(state)
        for num in range(consumed,len(segments)):
            seg=segments[num]
            s,lo,hi,t=seg
            if s!=s_last:
                if s_last is not None:state=h.m
                h.bind(state,keys(plan,s),[v[0] for v in plan['rows']],
                       [v[1]*1.e9 if s==1 else 0. for v in plan['rows']],completed=lo*10**6//dt)
                if h.graph is None:h.capture()
                s_last=s
            _require(h.completed==lo*10**6//dt,'start cursor mismatch')
            torch.cuda.synchronize()
            start=time.perf_counter()
            m,log=_measure(h,hi-lo)
            wall=time.perf_counter()-start
            _require(h.completed==hi*10**6//dt,'end cursor mismatch')
            norm=_state_and_trace(m,log,plan,seg)
            archive=folder/f'seg{num:04d}.npz'
            temp=archive.with_suffix('.tmp')
            with temp.open('wb') as stream:
                np.savez(stream,m=m,trace=log)
            with np.load(temp,allow_pickle=False) as data:
                _require(np.array_equal(data['m'],m) and np.array_equal(data['trace'],log),'failed checkpoint write')
            os.replace(temp,archive)
            rec=archive.with_suffix('.json')
            _save(rec,dict(previous=digest,number=num,payload=_sha(archive),metadata=_metadata(plan,seg),
                    wall_s=wall,norm=norm,attempt=token.name,finished=datetime.now().astimezone().isoformat()))
            digest=_sha(rec)
            progress(f'{folder.name} {num+1}/{len(segments)} t={t}ps dt={dt}as width={h.width} {wall:.3f}s')
            if pause_after and num+1-consumed==pause_after and num+1<len(segments):
                _save(token,dict(**{**info,'status':'paused'},wall_s=time.perf_counter()-started))
                return None
        out=dict(segments=len(segments),last=digest,spec=_sha(manifest),
                 ended=datetime.now().astimezone().isoformat(),peak_gpu_bytes=int(torch.cuda.max_memory_allocated()),
                 wall_last_attempt_s=time.perf_counter()-started,attempts=len(attempts)+1)
        _save(token,{**info,'status':'done','wall_s':out['wall_last_attempt_s']})
        _save(folder/'complete.json',out)
        return out
    except Exception as exc:
        _save(token,{**info,'status':'failed','wall_s':time.perf_counter()-started,'error':repr(exc)})
        raise
