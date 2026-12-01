"""All device math is expressed through actual NineToothed, never handwritten Triton.

The block schedule metadata adapter is inherited from the validated V2 experiment.
It is an internal API contract, pinned to a63477cd, NOT a claim of gfx936 support.
"""
from dataclasses import replace
from functools import partial
import ninetoothed as nt
import ninetoothed.language as ntl

NT_SHA = 'a63477cdbfbf6dec532a29f75109efac8bc42458'


def arrangement(q0,q1,qt,k0,k1,kt,cos,sin,pos,oq0,oq1,oqt,ok0,ok1,okt,*,tokens=1,heads=8):
    tile=(tokens,heads,64)
    values=tuple(x.tile(tile) for x in (q0,q1,qt,k0,k1,kt))
    values+= (cos.tile((tokens,64)),sin.tile((tokens,64)),pos.tile((tokens,)))
    return values+tuple(x.tile(tile) for x in (oq0,oq1,oqt,ok0,ok1,okt))


def arrangement_one_token(q0,q1,qt,k0,k1,kt,cos,sin,pos,oq0,oq1,oqt,ok0,ok1,okt,*,heads=8):
    def tile(tensor, shape):
        tensor = tensor.tile(shape)
        tensor.dtype = tensor.dtype.squeeze(0)
        return tensor
    data = (1, heads, 64)
    return tuple(tile(t, data) for t in (q0,q1,qt,k0,k1,kt)) + (
        tile(cos,(1,64)),tile(sin,(1,64)),pos.tile((1,)),
    ) + tuple(tile(t, data) for t in (oq0,oq1,oqt,ok0,ok1,okt))


def mrope_one_token(q0,q1,qt,k0,k1,kt,cos,sin,pos,oq0,oq1,oqt,ok0,ok1,okt):
    n=q0.offsets(0); h=q0.offsets(1); p=q0.offsets(2)
    raw=pos.source[n]
    row=ntl.where((raw>=0)&(raw<cos.source.shape[0]),raw,0)
    c=ntl.cast(cos.source[row,p],ntl.float32)
    s=ntl.cast(sin.source[row,p],ntl.float32)
    a=ntl.cast(q0,ntl.float32); b=ntl.cast(q1,ntl.float32)
    u=ntl.cast(k0.source[n,h[:,None],p[None,:]],ntl.float32)
    v=ntl.cast(k1.source[n,h[:,None],p[None,:]],ntl.float32)
    oq0=a*c[None,:]-b*s[None,:]
    oq1=b*c[None,:]+a*s[None,:]
    oqt=qt
    ok0.source[n,h[:,None],p[None,:]]=u*c[None,:]-v*s[None,:]
    ok1.source[n,h[:,None],p[None,:]]=v*c[None,:]+u*s[None,:]
    okt.source[n,h[:,None],p[None,:]]=kt.source[n,h[:,None],p[None,:]]


def mrope(q0,q1,qt,k0,k1,kt,cos,sin,pos,oq0,oq1,oqt,ok0,ok1,okt):
    n=q0.offsets(0);h=q0.offsets(1);p=q0.offsets(2)
    raw=pos.source[n]
    row=ntl.where((raw>=0)&(raw<cos.source.shape[0]),raw,0)
    c=ntl.cast(cos.source[row[:,None],p[None,:]],ntl.float32)
    s=ntl.cast(sin.source[row[:,None],p[None,:]],ntl.float32)
    a=ntl.cast(q0,ntl.float32);b=ntl.cast(q1,ntl.float32)
    u=ntl.cast(k0.source[n[:,None,None],h[None,:,None],p[None,None,:]],ntl.float32)
    v=ntl.cast(k1.source[n[:,None,None],h[None,:,None],p[None,None,:]],ntl.float32)
    oq0=a*c[:,None,:]-b*s[:,None,:]
    oq1=b*c[:,None,:]+a*s[:,None,:]
    oqt=qt
    ok0.source[n[:,None,None],h[None,:,None],p[None,None,:]]=u*c[:,None,:]-v*s[:,None,:]
    ok1.source[n[:,None,None],h[None,:,None],p[None,None,:]]=v*c[:,None,:]+u*s[:,None,:]
    okt.source[n[:,None,None],h[None,:,None],p[None,None,:]]=kt.source[n[:,None,None],h[None,:,None],p[None,None,:]]


def block_schedule():
    from ninetoothed.backends.core import Target
    from ninetoothed.compiler.passes import Pass,LANGUAGE_SPECIFIC,create_default_registry,default_spec,PipelineSpec,build
    class PointwiseBlock(Pass):
        name='ssa.finals.pointwise_block';category=LANGUAGE_SPECIFIC;phase='optimization'
        supported_backends=(Target.TRITON,)
        def run(self,program,context):
            if len(program.blocks)!=1 or any(op.regions for op in program.blocks[0].operations):
                raise ValueError('straight-line pointwise application required')
            if any(op.opcode.startswith('reduce.') for op in program.blocks[0].operations):
                raise ValueError('no reduction in this scheduling adapter')
            schedule=dict(program.metadata.get('schedule',{}))
            schedule['block_reductions']={'enabled':True,'reason':'inherited V2 pointwise block emitter adapter'}
            return replace(program,metadata=dict(program.metadata)|{'schedule':schedule})
    registry=create_default_registry();registry.register(PointwiseBlock,default_enabled=False)
    names=default_spec('triton',registry=registry).passes
    return build(PipelineSpec(passes=(*names[:-1],PointwiseBlock.name,names[-1]),mode='custom',
                 reason='audited pointwise schedule'),backend='triton',registry=registry)


def mrope_request(dtype='bfloat16',tokens=1,heads=8,warps=4,block=True,arch='gfx936'):
    from ninetoothed.compiler import CompileRequest
    if tokens not in (1,2,4,8) or heads not in (1,2,4,8) or warps not in (1,2,4,8):raise ValueError('invalid tile')
    dt=getattr(nt,dtype)
    def data(c):return nt.Tensor(shape=(None,None,c),dtype=dt)
    ts=tuple(data(c) for c in (48,48,32,48,48,32))
    ts+=(nt.Tensor(shape=(None,48),dtype=dt),nt.Tensor(shape=(None,48),dtype=dt),nt.Tensor(shape=(None,),dtype=nt.int64))
    ts+=tuple(data(c) for c in (48,48,32,48,48,32))
    if block and tokens!=1:raise ValueError('multitoken geometry uses the flat emitter')
    schedule = partial(arrangement_one_token,heads=heads) if block else partial(arrangement,tokens=tokens,heads=heads)
    return CompileRequest(arrangement=schedule,application=mrope_one_token if block else mrope,tensors=ts,
        backend='triton',platform='generic',compute_arch=arch,caller='cuda',num_warps=warps,num_stages=1,
        kernel_name=f'mrope_v3_{dtype}_t{tokens}_h{heads}_w{warps}_{"block" if block else "flat"}',
        pipeline=block_schedule() if block else None)


def indexed_arrangement(x,mod,idx,out,*,tile=256):
    def row(t):
        t=t.tile((1,tile));t.dtype=t.dtype.squeeze(0);return t
    return row(x),mod.tile((1,tile)),idx.tile((1,)),row(out)


def indexed_adaln(x,mod,idx,out):
    n=x.offsets(0);d=x.offsets(1);width=x.source.shape[1]
    row=idx.source[n]
    scale=ntl.cast(mod.source[row,d+width],ntl.float32)
    shift=ntl.cast(mod.source[row,d],ntl.float32)
    product=ntl.cast(ntl.cast(x,ntl.float32)*scale,x.dtype)
    added=ntl.cast(ntl.cast(x,ntl.float32)+ntl.cast(product,ntl.float32),x.dtype)
    out=ntl.cast(added,ntl.float32)+shift


def residual_arrangement(res,x,mod,idx,out,*,tile=256):
    def row(t):
        t=t.tile((1,tile));t.dtype=t.dtype.squeeze(0);return t
    return row(res),row(x),mod.tile((1,tile)),idx.tile((1,)),row(out)


def indexed_residual(res,x,mod,idx,out):
    n=x.offsets(0);d=x.offsets(1)
    row=idx.source[n]
    gate=ntl.cast(mod.source[row,d],ntl.float32)
    product=ntl.cast(ntl.cast(x,ntl.float32)*gate,x.dtype)
    out=ntl.cast(res,ntl.float32)+ntl.cast(product,ntl.float32)


def indexed_request(kind='adaln',dtype='bfloat16',hidden=5376,tile=256,warps=4,arch='gfx936'):
    from ninetoothed.compiler import CompileRequest
    if kind not in ('adaln','residual') or hidden<1 or tile not in (128,256,512,1024):raise ValueError('bad indexed request')
    dt=getattr(nt,dtype)
    def data():return nt.Tensor(shape=(None,hidden),dtype=dt)
    mod=nt.Tensor(shape=(None,(2 if kind=='adaln' else 1)*hidden),dtype=dt);idx=nt.Tensor(shape=(None,),dtype=nt.int64)
    ts=(data(),mod,idx,data()) if kind=='adaln' else (data(),data(),mod,idx,data())
    return CompileRequest(arrangement=partial(indexed_arrangement if kind=='adaln' else residual_arrangement,tile=tile),
        application=indexed_adaln if kind=='adaln' else indexed_residual,tensors=ts,
        backend='triton',platform='generic',compute_arch=arch,caller='cuda',num_warps=warps,num_stages=1,
        kernel_name=f'h3_indexed_{kind}_{dtype}_d{hidden}_b{tile}')


def specialize(request,values):
    constants={};contract={}
    for tensor,(name,v) in zip(request.tensors,values.items()):
        contract[name]={'shape':list(v.shape),'stride':list(v.stride()),'dtype':str(v.dtype)}
        for d,size in enumerate(v.shape):
            constants[str(tensor.size_string(d))]=int(size)
            constants[str(tensor.stride_string(d))]=int(v.stride(d))
    return replace(request,specialization_values=constants),contract
