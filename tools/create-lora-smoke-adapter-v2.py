#!/usr/bin/env python3
"""Create a deterministic, untrained F32 LoRA smoke-test adapter from GGUF headers."""
import argparse
import random
import struct
import re
from pathlib import Path
from array import array
import sys

SIZES = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
def header(path):
    with path.open('rb') as f:
        def read(n):
            b=f.read(n)
            if len(b)!=n: raise ValueError('Truncated GGUF header')
            return b
        def u32(): return struct.unpack('<I',read(4))[0]
        def u64(): return struct.unpack('<Q',read(8))[0]
        def string():
            n=u64()
            if n>64*1024*1024: raise ValueError('String too large')
            return read(n).decode('utf-8')
        def skip(t):
            if t==8: f.seek(u64(),1)
            elif t==9:
                et,n=u32(),u64()
                if et in SIZES: f.seek(n*SIZES[et],1)
                elif et==8:
                    for _ in range(n): skip(8)
                else: raise ValueError('Unsupported array type')
            elif t in SIZES: f.seek(SIZES[t],1)
            else: raise ValueError('Unsupported metadata type')
        if read(4)!=b'GGUF' or u32()!=3: raise ValueError('Expected GGUF v3')
        nt,nk=u64(),u64(); arch=None
        for _ in range(nk):
            k,t=string(),u32()
            if k=='general.architecture' and t==8: arch=string()
            else: skip(t)
        tensors=[]
        for _ in range(nt):
            name=string(); nd=u32()
            if not 1<=nd<=4: raise ValueError('Invalid tensor rank')
            dims=[u64() for _ in range(nd)]; typ=u32(); u64()
            tensors.append((name,dims,typ))
        return arch,tensors

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('base',type=Path); p.add_argument('output',type=Path)
    p.add_argument('--tensor'); p.add_argument('--stddev',type=float,default=0.01)
    a=p.parse_args()
    if not 0<a.stddev<=0.1: p.error('stddev must be in (0, 0.1]')
    match=re.fullmatch(r'(.*)-00001-of-(\d{5})\.gguf',a.base.name)
    shards=[a.base] if not match else [a.base.with_name(f'{match[1]}-{i:05d}-of-{match[2]}.gguf') for i in range(1,int(match[2])+1)]
    arch=None; candidates=[]; tensors=[]
    for shard in shards:
        ar,ts=header(shard)
        if ar:
            if arch and ar!=arch: raise ValueError('Architecture mismatch across shards')
            arch=ar
        tensors.extend(ts)
    if not arch: raise ValueError('Missing model architecture')
    mixed=any(t in (18,21,22,42) for n,d,t in tensors)
    stems=('attn_q','attn_output','attn_k','attn_v','ssm_out','attn_qkv','ffn_gate_shexp','ffn_up_shexp','ffn_down_shexp')
    for n,d,t in tensors:
        m=re.fullmatch(r'blk\.\d+\.([a-z_]+)\.weight',n)
        if m and m[1] in stems and len(d)==2 and min(d)>=4 and d[0]%32==0 and (t in (0,8) or (mixed and t in (1,2,12,13,14,20,23,30))):
            candidates.append((n,d,t))
    candidates.sort(key=lambda x: (stems.index(x[0].split('.')[2]), x[1][0]*x[1][1], x[0]))
    print(f'Architecture: {arch}; mixed IQ model: {mixed}; eligible targets: {len(candidates)}')
    if a.tensor: candidates=[x for x in candidates if x[0]==a.tensor]
    if not candidates:
        for n,d,t in tensors:
            if n.startswith('blk.') and len(d)==2 and n.endswith('.weight'):
                print(f'{n}: {d}, GGML type {t}')
        raise ValueError('No supported target found; see tensor list above')
    name,(ni,no),typ=candidates[0]; rank=4
    if max(ni,no)>1000000: raise ValueError('Unexpected tensor dimensions')
    rng=random.Random(42)
    def floats(n):
        v=array('f',(rng.gauss(0,a.stddev) for _ in range(n)))
        if sys.byteorder!='little': v.byteswap()
        return v.tobytes()
    def s(x):
        b=x.encode(); return struct.pack('<Q',len(b))+b
    meta=[('general.architecture',arch),('general.type','adapter'),('adapter.type','lora'),('adapter.name','synthetic-smoke-test-not-trained')]
    h=b'GGUF'+struct.pack('<IQQ',3,2,len(meta)+1)
    for k,v in meta: h+=s(k)+struct.pack('<I',8)+s(v)
    h+=s('adapter.lora.alpha')+struct.pack('<If',6,4.0)
    payloads=[floats(ni*rank),floats(rank*no)]; off=0
    for suffix,dims,raw in zip(('lora_a','lora_b'),((ni,rank),(rank,no)),payloads):
        h+=s(name+'.'+suffix)+struct.pack('<IQQIQ',2,*dims,0,off)
        off+=(len(raw)+31)//32*32
    with a.output.open('xb') as f:
        f.write(h); f.write(b'\0'*((-len(h))%32))
        for raw in payloads: f.write(raw); f.write(b'\0'*((-len(raw))%32))
    print(f'Architecture: {arch}\nTarget: {name} {ni} x {no}, GGML type {typ}\nRank: 4; alpha: 4; stddev: {a.stddev}\nCreated: {a.output}\nUntrained smoke-test adapter, not for quality evaluation.')
if __name__=='__main__': main()
