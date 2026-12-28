"""Static grouping of single-layer GPU experiments. Pure standard library."""
from collections import defaultdict
import json
import math
from pathlib import PurePosixPath, PureWindowsPath
from .plan import Trajectory, validate, _unique


def _real(x):
    return type(x) in (float,int) and math.isfinite(x)


def load_experiment(text):
    spec = json.loads(text,object_pairs_hook=_unique)
    check_experiment(spec)
    return spec


def check_experiment(spec):
    required = {'schema','study','geometry','n','temperature_K','rows'}
    if not isinstance(spec,dict) or set(spec)!=required or spec['schema']!='maglanes/ensemble-v1':
        raise ValueError("expected maglanes/ensemble-v1")
    grids = {'film':(64,128,256),'disk':(16,32)}
    n = spec['n']
    if type(n) is not int or spec['geometry'] not in grids or n not in grids[spec['geometry']]:
        raise ValueError("unsupported geometry or grid")
    temp = spec['temperature_K']
    if not _real(temp) or not 0<=temp<=2000:
        raise ValueError("expected a finite temperature in [0, 2000] K")
    if type(spec['rows']) is not list or not spec['rows']:
        raise ValueError("empty experiment")
    tasks, conditions = [], {}
    for i,row in enumerate(spec['rows']):
        if not isinstance(row,dict) or set(row)!={'condition','repeat','d_mJ_m2','j_A_m2',
                                                  'dt_as','fine_as','steps','initial'}:
            raise ValueError(f"row {i}: unexpected fields")
        durations = row['steps']
        if (type(durations) is not list or len(durations) not in (1,3) or
                any(type(t) is not int or not 1<=t<2**55 for t in durations)):
            raise ValueError(f"row {i}: expected one or three positive segment lengths in steps")
        dt, fine = row['dt_as'], row['fine_as']
        if (type(dt) is not int or type(fine) is not int or not 0<fine<=dt<=5000 or
                dt%fine or dt//fine not in (1,2,4,8)):
            raise ValueError(f"row {i}: invalid step coupling")
        d,j = row['d_mJ_m2'], row['j_A_m2']
        if not _real(d) or abs(d)>10 or not _real(j) or abs(j)>1e13:
            raise ValueError(f"row {i}: invalid current or DMI")
        start = row['initial']
        if type(start) is str:
            if (not start.endswith('.ovf') or PurePosixPath(start).name!=start or
                    PureWindowsPath(start).name!=start or ':' in start):
                raise ValueError("initial OVF must be a sibling file")
        elif (type(start) is not list or len(start)!=3 or not all(_real(v) for v in start)
              or abs(math.hypot(*start)-1)>2e-6):
            raise ValueError(f"row {i}: supply an accepted unit direction or OVF")
        for stage,steps in enumerate(durations):
            t = steps*dt
            tasks.append(Trajectory(row['condition'],row['repeat'],stage,dt,t,(t,)))
        signature = (d,j,dt,fine,tuple(durations))
        if conditions.setdefault(row['condition'],signature)!=signature:
            raise ValueError(f"row {i}: one condition cannot describe two protocols")
    return validate(tasks,spec['study'])


def grouping(spec,width,order='sorted'):
    """Group by grid, integration clocks and protocol. Return original indices."""
    check_experiment(spec)
    if type(width) is not int or not 1<=width<=2048 or order not in ('sorted','input','bucket'):
        raise ValueError("invalid maximum width or grouping order")
    rows = spec['rows']
    groups = defaultdict(list)
    for i,r in enumerate(rows):
        group = r['dt_as'],r['fine_as'],len(r['steps'])
        if order=='bucket':
            group += tuple(r['steps'])
        groups[group].append(i)
    result=[]
    for key,ids in sorted(groups.items()):
        if order=='sorted':
            ids.sort(key=lambda i:(-sum(rows[i]['steps']),tuple(-s for s in rows[i]['steps']),
                                   rows[i]['condition'],rows[i]['repeat']))
        for start in range(0,len(ids),width):
            result.append(ids[start:start+width])
    return result


def spans(rows, batch):
    """Yield (stage, local start, local stop, live rows, finishing rows)."""
    for stage in range(len(rows[batch[0]]['steps'])):
        start=0
        stops={i:rows[i]['steps'][stage] for i in batch}
        for stop in sorted(set(stops.values())):
            live=[i for i in batch if stops[i]>=stop]
            done=[i for i in live if stops[i]==stop]
            yield stage,start,stop,live,done
            start=stop


def outline(spec,width,order='sorted'):
    groups=grouping(spec,width,order)
    rows=spec['rows']
    shapes=set()
    rounds=work=segments=0
    for batch in groups:
        for _,a,b,active,done in spans(rows,batch):
            r=rows[active[0]]
            shapes.add((len(active),r['dt_as'],r['fine_as']))
            rounds+=b-a
            work+=len(active)*(b-a)
            segments+=len(done)
    return dict(trajectories=len(rows),stages=segments,trajectory_steps=work,batch_steps=rounds,
                order=order,width=width,batches=groups,shapes=sorted(shapes))
