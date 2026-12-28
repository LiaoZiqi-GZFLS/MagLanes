"""Single-segment OOMMF OVF 2.0 rectangular Binary 4 magnetization I/O.

Interchange order is y,x,component (x varies fastest), internal order is
component,x,y. Only one z plane, dimensionless vectors and SI cells.
"""
import math
from pathlib import Path
import struct
import numpy as np

_SENTINEL = struct.pack('<f', 1234567.)
_MARKER = b'# Begin: Data Binary 4'


def read_m(path, size, cell, *, expected_time_s=None):
    """Read a complete FP32 vector field without normalizing or resampling."""
    nx, ny = size
    raw = Path(path).read_bytes()
    header, marker, data = raw.partition(_MARKER)
    if not marker or not data.startswith((b'\r\n',b'\n')) or len(header)>65536:
        raise ValueError("expected OVF 2.0 Binary 4")
    fields = {}
    lines = header.decode('utf8').splitlines()
    if not lines or lines[0].strip()!='# OOMMF OVF 2.0':
        raise ValueError("wrong OVF version")
    if expected_time_s is not None:
        tag = '# Desc: Total simulation time:'
        clocks = [s[len(tag):].split() for s in lines if s.startswith(tag)]
        if (len(clocks)!=1 or len(clocks[0])!=2 or clocks[0][1]!='s' or
                not math.isfinite(expected_time_s) or expected_time_s<0 or
                not math.isclose(float(clocks[0][0]),expected_time_s,rel_tol=1e-12)):
            raise ValueError("OVF endpoint clock mismatch")
    for line in lines[1:]:
        key,sep,v = line.lstrip('# ').partition(':')
        if not sep or key.lower() in ('desc','begin','end'):
            continue
        key = key.lower()
        if key in fields:
            raise ValueError("repeated OVF field "+key)
        fields[key] = v.strip()
    required = dict(meshtype='rectangular',meshunit='m',valuedim='3',xnodes=str(nx),
                    ynodes=str(ny),znodes='1')
    required['segment count'] = '1'
    if (any(fields.get(k)!=v for k,v in required.items()) or
            fields.get('valueunits','').split()!=['1','1','1']):
        raise ValueError("expected one rectangular dimensionless magnetization")
    if len(cell)!=3 or any(not math.isclose(float(fields.get(a+'stepsize','nan')),s,rel_tol=1e-12)
                            for a,s in zip('xyz',cell)):
        raise ValueError("OVF cell size mismatch")
    data = data[2:] if data.startswith(b'\r') else data[1:]
    stop = 4+nx*ny*3*4
    if (not data.startswith(_SENTINEL) or
            data[stop:].replace(b'\r\n',b'\n').strip()!=b'# End: Data Binary 4\n# End: Segment'):
        raise ValueError("truncated or incompatible OVF")
    values = np.frombuffer(data,dtype='<f4',offset=4,count=nx*ny*3)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite OVF value")
    return np.ascontiguousarray(values.reshape(ny,nx,3).transpose(2,1,0))


def write_m(path, m, cell, time_s):
    """Create one new file. The bytes after the sentinel are little-endian FP32."""
    if (m.ndim!=3 or m.shape[0]!=3 or m.dtype!=np.float32 or not np.isfinite(m).all() or
            min(m.shape)<1 or len(cell)!=3 or not all(math.isfinite(x) and x>0 for x in cell) or
            not math.isfinite(time_s) or time_s<0):
        raise ValueError("expected a finite FP32 magnetization and SI grid")
    lines = ['# OOMMF OVF 2.0','# Segment count: 1','# Begin: Segment','# Begin: Header',
             '# Title: m','# meshtype: rectangular','# meshunit: m','# valuedim: 3',
             '# valuelabels: m_x m_y m_z','# valueunits: 1 1 1',
             f'# Desc: Total simulation time: {time_s:.17g} s']
    for a,n,h in zip('xyz',(*m.shape[1:],1),cell):
        lines.extend([f'# {a}min: 0',f'# {a}max: {n*h:.17g}',f'# {a}base: {h/2:.17g}',
                      f'# {a}nodes: {n}',f'# {a}stepsize: {h:.17g}'])
    lines.append('# End: Header')
    with Path(path).open('xb') as out:
        out.write(('\n'.join(lines)+'\n').encode('ascii')+_MARKER+b'\n'+_SENTINEL)
        out.write(m.transpose(2,1,0).astype('<f4',copy=False).tobytes())
        out.write(b'# End: Data Binary 4\n# End: Segment\n')
