"""Endpoint and sampled-event accounting for validated pulse checkpoints."""
from .film import classify


def sampled(trace, heat, drive, relax):
    """trace starts at 1 ps. All indices in the returned timing columns are absolute ps.

    Returns None for an event that did not occur. Endpoints use strict
    inequalities. Sampling every ps cannot exclude an event between samples.
    """
    import numpy as np
    z=np.asarray(trace)
    leave=heat+drive
    end=leave+relax
    if (any(type(k) is not int or k<=0 for k in (heat,drive,relax))
            or z.shape!=(end,) or not np.isfinite(z).all() or np.max(np.abs(z))>1+2e-6):
        raise ValueError("invalid 1 ps trace or stage lengths")
    sw=z < -.7
    idx=np.flatnonzero(sw[heat:])
    hi=np.flatnonzero(z[leave:]>.7)
    loss=np.flatnonzero(~sw[leave:])
    notdown=np.flatnonzero(~sw[heat:])
    a=float(z[leave-1])
    b=float(z[-1])
    status=classify(a,b)
    hit=heat+1+int(idx[0]) if len(idx) else None
    first_held=(heat+2+int(notdown[-1]) if len(notdown) else heat+1) if sw[-1] else None
    w=min(relax,100)
    final_avg=float(z[-w:].mean())
    w100=bool(sw[-w:].all())
    boundaries=np.r_[heat-1,notdown+heat,end]
    longest=int(np.diff(boundaries).max()-1)
    status.update(prep_mz=float(z[heat-1]),withdraw_mz=a,final_mz=b,
        withdraw_state='negative' if a<-.7 else 'positive' if a>.7 else 'intermediate',
        first_down_ps=hit,sustained_down_from_ps=first_held,
        drive_hit=bool(sw[heat:leave].any()),down_in_heat=bool(sw[:heat].any()),
        first_lost_after_ps=(leave+1+int(loss[0]) if len(loss) and a<-.7 else None),
        first_back_ps=(leave+1+int(hi[0]) if len(hi) and a<-.7 else None),
        any_back=bool(a<-.7 and len(hi)),any_loss=bool(a<-.7 and len(loss)),
        any_cross_then_positive=bool(len(hi) and sw[heat:leave].any()),
        intermediate=bool(-.7<=b<=.7),late_from_positive=bool(a>.7 and b<-.7),
        final_negative_sign=bool(b<0.),final_below_half=bool(b<-.5),
        back_by_sign=bool(a<0. and b>0.),back_by_half=bool(a<-.5 and b>.5),
        window_ps=w,window_mz=final_avg,window_success=final_avg<-.7,
        always_below_window=w100,never_held_window=longest<w,longest_run_ps=longest)
    return status


def observations(folder):
    """Yield one record per independent row of a completed batch."""
    from .longpulse import read_chain,keys
    data=read_chain(folder,collect=True)
    plan=data['plan']
    heat,drive,relax=plan['durations_ps']
    times=(heat-1,heat+drive-1,heat+drive+relax-1)
    streams=list(zip(*(keys(plan,s) for s in range(3))))
    for index,(d,j,r) in enumerate(plan['rows']):
        z=data['trace'][:,index]
        row=dict(study=plan['study'],n=plan['n'],D_mJ=d,J_e9=j,rep=r,dt_as=plan['dt_as'],
                 fine_as=plan['fine_as'],prep_ps=heat,drive_ps=drive,relax_ps=relax,row=index,
                 prep_key=hex(streams[index][0]),drive_key=hex(streams[index][1]),
                 relax_key=hex(streams[index][2]))
        row.update(sampled(z[:,0],heat,drive,relax))
        for name,t in zip(('prep','withdraw','final'),times):
            row[name+'_fraction_negative']=float(z[t,2])
            row[name+'_spatial_sd']=float(max(0.,z[t,1]-z[t,0]**2)**.5)
        yield row
