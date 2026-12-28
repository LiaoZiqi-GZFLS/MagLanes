"""Execute a static GPU experiment and save every requested stage endpoint."""
import hashlib
import json
from pathlib import Path
from time import perf_counter

from .batches import load_experiment, check_experiment, outline, spans
from .plan import _unique


def _digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _save(p, data):
    tmp=p.with_suffix('.part')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf8')
    tmp.replace(p)


def _cell(spec):
    side=2e-9 if spec['geometry']=='film' else 20e-9/spec['n']
    return side,side,1e-9


def _keys(spec):
    return {(t.condition,t.repeat,t.stage):t.key(spec['study']) for t in check_experiment(spec)}


def _key(keys,row,j):
    return keys[row['condition'],row['repeat'],j]


def execute(manifest,target,width=1,*,order='sorted',graph=True,warmup=0,chunk=40):
    """Run without implicit retries. Only a completed receipt is accepted by inspect()."""
    manifest=Path(manifest)
    spec=load_experiment(manifest.read_text(encoding='utf-8-sig'))
    plan=outline(spec,width,order)
    if (type(chunk) is not int or not 1<=chunk<=256 or type(warmup) is not int or
            not 0<=warmup<=100000 or warmup%chunk):
        raise ValueError("invalid graph size or warmup count")
    try:
        import torch
        import numpy as np
        from .pulse import FilmPulse,DiskPulse
        from .longpulse import _runtime
        from .ovf import read_m,write_m
    except ImportError as exc:
        raise RuntimeError("ensemble requires the CUDA extra, GPU PyTorch and Triton") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device required by ensemble")
    n=spec['n']
    keys=_keys(spec)
    rows=spec['rows']
    cell=_cell(spec)
    target=Path(target)
    target.mkdir(exist_ok=False)
    _save(target/'experiment.json',spec)
    runtime=_runtime()
    runtime['sources'].update({f.name:_digest(f) for f in
        (Path(__file__),Path(__file__).with_name('batches.py'),Path(__file__).with_name('ovf.py'))})
    data=dict(schedule=plan,manifest=_digest(target/'experiment.json'),graph=graph,chunk=chunk,
              warmup=warmup,device=runtime,inputs={},outputs={},stages=[])
    cls=FilmPulse if spec['geometry']=='film' else DiskPulse
    torch.cuda.reset_peak_memory_stats()
    machines={}
    t0=perf_counter()

    def advance(h,steps):
        k=steps//chunk*chunk if graph else 0
        if k:
            h.advance(k)
        if k<steps:
            h.advance_eager(steps-k)

    with torch.no_grad():
        for shape in plan['shapes']:
            b,dt,fine=shape
            h=cls(n,b,dt,fine,temperature=spec['temperature_K'],chunk=chunk)
            machines[shape]=h
            # No production key or physical state is consumed during compilation.
            h.bind(h.initial(),[2**63-1-k for k in range(b)],[0.]*b,[0.]*b)
            if graph:
                h.capture()
            if warmup:
                advance(h,warmup)
            h.validate()
        torch.cuda.synchronize()
        t1=perf_counter()
        steps_done=0
        for batch in plan['batches']:
            states={}
            for i in batch:
                r=rows[i]
                start=r['initial']
                if type(start) is str:
                    path=manifest.parent/start
                    arr=read_m(path,(n,n),cell)
                    data['inputs'][str(i)]=dict(name=start,sha256=_digest(path))
                    states[i]=torch.from_numpy(arr).to('cuda')
                else:
                    base=machines[len(batch),r['dt_as'],r['fine_as']]
                    states[i]=torch.tensor(start,device='cuda',dtype=torch.float32)[:,None,None]*base.support
            for j,begin,end,live,done in spans(rows,batch):
                r=rows[live[0]]
                h=machines[len(live),r['dt_as'],r['fine_as']]
                stream=[_key(keys,rows[i],j) for i in live]
                drive=len(r['steps'])==1 or j==1
                h.bind(torch.stack([states[i] for i in live]),stream,
                       [rows[i]['d_mJ_m2'] for i in live],
                       [rows[i]['j_A_m2'] if drive else 0. for i in live],completed=begin)
                advance(h,end-begin)
                err=h.validate()
                if h.completed!=end:
                    raise RuntimeError("stage clock mismatch")
                steps_done+=(end-begin)*len(live)
                data['stages'].append(dict(stage=j,begin=begin,end=end,live=live,done=done,error=err))
                for pos,i in enumerate(live):
                    states[i]=h.m[pos].clone()
                    if i in done:
                        filepath=target/f'r{i}s{j}.ovf'
                        t_as=sum(rows[i]['steps'][:j+1])*r['dt_as']
                        write_m(filepath,states[i].cpu().numpy(),cell,t_as*1e-18)
                        data['outputs'][filepath.name]=dict(key=f'0x{stream[pos]:016x}',end_as=t_as,
                            bytes=filepath.stat().st_size,sha256=_digest(filepath))
        torch.cuda.synchronize()
        t2=perf_counter()
    if steps_done!=plan['trajectory_steps'] or len(data['outputs'])!=plan['stages']:
        raise RuntimeError("incomplete workload")
    data.update(prepare_s=t1-t0,hot_s=t2-t1,trajectory_steps=steps_done,
                peak_torch_bytes=torch.cuda.max_memory_allocated())
    _save(target/'complete.json',data)
    return data


def inspect(folder):
    """Recheck identity, schedule, timing, every file and magnetic support on CPU."""
    import numpy as np
    from .ovf import read_m
    folder=Path(folder)
    manifest=folder/'experiment.json'
    spec=load_experiment(manifest.read_text(encoding='utf-8-sig'))
    rec=json.loads((folder/'complete.json').read_text(encoding='utf8'),object_pairs_hook=_unique)
    plan=rec['schedule']
    if rec['manifest']!=_digest(manifest) or rec['trajectory_steps']!=plan['trajectory_steps'] or (
            json.loads(json.dumps(outline(spec,plan['width'],plan['order'])))!=plan):
        raise ValueError("manifest or schedule mismatch")
    schedule=[(j,a,b,live,done) for ids in plan['batches']
              for j,a,b,live,done in spans(spec['rows'],ids)]
    recorded=[(r['stage'],r['begin'],r['end'],r['live'],r['done']) for r in rec['stages']]
    if schedule!=recorded:
        raise ValueError("inconsistent segment clock")
    keys=_keys(spec)
    n=spec['n']
    x=np.arange(n)+.5-n/2
    disk=spec['geometry']=='disk'
    readout=x[:,None]**2+x[None,:]**2<=(n/2 if disk else 20)**2
    valid=readout if disk else np.ones_like(readout)
    result=[]
    names=set()
    for i,r in enumerate(spec['rows']):
        row=dict(condition=r['condition'],repeat=r['repeat'],dt_as=r['dt_as'])
        for j in range(len(r['steps'])):
            path=folder/f'r{i}s{j}.ovf'
            names.add(path.name)
            key=_key(keys,r,j)
            t=sum(r['steps'][:j+1])*r['dt_as']
            if rec['outputs'].get(path.name)!=dict(key=f'0x{key:016x}',end_as=t,
                     bytes=path.stat().st_size,sha256=_digest(path)):
                raise ValueError(f"invalid output record for {path.name}")
            m=read_m(path,(n,n),_cell(spec),expected_time_s=t*1e-18).astype('f8')
            if m[:,~valid].any() or abs(np.linalg.norm(m[:,valid],axis=0)-1).max()>2e-6:
                raise ValueError(f"magnetic support or norm error in {path.name}")
            row[f'stage{j}_mz']=float(m[2,readout].mean())
            row[f'stage{j}_key']=f'0x{key:016x}'
        if disk and len(r['steps'])==3:
            row['final_success']=row['stage2_mz']<-.7
            row['back_switch']=row['stage1_mz']<-.7 and row['stage2_mz']>.7
        result.append(row)
    if set(rec['outputs'])!=names or {p.name for p in folder.glob('*.ovf')}!=names:
        raise ValueError("unexpected endpoint file")
    return result
