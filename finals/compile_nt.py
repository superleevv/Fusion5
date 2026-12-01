"""Real NT codegen/offline backend, separate from the target's vendor Torch runtime."""
import argparse
from dataclasses import asdict,is_dataclass,dataclass
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import traceback


def plain(x):
    if hasattr(x,'_asdict'):return plain(x._asdict())
    if is_dataclass(x):return {k:plain(v) for k,v in asdict(x).items()}
    if isinstance(x,dict):return {str(k):plain(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [plain(v) for v in x]
    if isinstance(x,(str,int,float,bool)) or x is None:return x
    return str(x)


@dataclass
class View:
    shape:tuple
    strides:tuple
    dtype:str
    def stride(self,d=None):return self.strides if d is None else self.strides[d]


def descriptors(kind,n,h,dtype='bfloat16',hidden=5376,row_stride=96,mod_rows=3):
    dt='torch.'+dtype
    if kind=='mrope':
        v={name:View((n,h,c),(h*128,128,1),dt) for name,c in zip(('q0','q1','qt','k0','k1','kt'),(48,48,32,48,48,32))}
        v.update(cos=View((n,48),(row_stride,1),dt),sin=View((n,48),(row_stride,1),dt),pos=View((n,),(1,),'torch.int64'))
        v.update({'o'+name:v[name] for name in ('q0','q1','qt','k0','k1','kt')})
        return v
    x=View((n,hidden),(hidden,1),dt);m=View((mod_rows,(2 if kind=='adaln' else 1)*hidden),(6*hidden,1),dt);i=View((n,),(1,),'torch.int64')
    return dict(x=x,mod=m,idx=i,out=x) if kind=='adaln' else dict(res=x,x=x,mod=m,idx=i,out=x)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--nt-source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--kind',choices=['mrope','adaln','residual'],default='mrope')
    p.add_argument('--arch',default='gfx936');p.add_argument('--tokens',type=int,default=1)
    p.add_argument('--head-tile',type=int,default=8);p.add_argument('--warps',type=int,default=4)
    p.add_argument('--n',type=int,default=32);p.add_argument('--heads',type=int,default=7)
    p.add_argument('--hidden',type=int,default=5376);p.add_argument('--dtype',default='bfloat16')
    p.add_argument('--cache-stride',type=int,choices=[48,96],default=96)
    p.add_argument('--mod-rows', type=int, choices=[3,6], default=3)
    p.add_argument('--verify-offline-source', action='store_true',
                   help='verify shipped pinned package content when Git subprocesses are unavailable')
    p.add_argument('--flat',action='store_true');p.add_argument('--dynamic',action='store_true')
    p.add_argument('--codegen-only',action='store_true')
    a=p.parse_args()
    if not (1<=a.n<=262144 and 1<=a.heads<=256 and a.dtype in ('bfloat16','float16','float32')):
        p.error('shape/dtype outside supported range')
    os.environ.update(CUDA_VISIBLE_DEVICES='-1',HIP_VISIBLE_DEVICES='-1',ROCR_VISIBLE_DEVICES='-1')
    a.out.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(a.nt_source.resolve()/'src'))
    os.environ['NINETOOTHED_CACHE_DIR']=str((a.out/'nt-cache').resolve())
    os.environ['TRITON_CACHE_DIR']=str((a.out/'triton-cache').resolve())
    result={'status':'FAILED','stage':'source','device_executed':False,'args':plain(vars(a))}
    try:
        if a.verify_offline_source:
            from late.deep.source_lock import verify
            sha=verify(a.nt_source)
        else:
            sha=subprocess.check_output(['git','-C',str(a.nt_source),'rev-parse','HEAD'],text=True).strip()
            dirty=subprocess.check_output(['git','-C',str(a.nt_source),'status','--porcelain','--untracked-files=no'],text=True)
            if dirty.strip():raise ValueError('tracked NineToothed source is modified')
        from nt_candidates import NT_SHA,mrope_request,indexed_request,specialize
        if sha!=NT_SHA:raise ValueError('NineToothed source version drift')
        result['ninetoothed_sha']=sha
        import triton
        from ninetoothed.compiler import DEFAULT_COMPILER
        req=mrope_request(a.dtype,a.tokens,a.head_tile,a.warps,not a.flat,a.arch) if a.kind=='mrope' else indexed_request(a.kind,a.dtype,a.hidden,warps=a.warps,arch=a.arch)
        vals=descriptors(a.kind,a.n,a.heads,a.dtype,a.hidden,a.cache_stride,a.mod_rows)
        if not a.dynamic:req,contract=specialize(req,vals)
        else:contract=None
        result['stage']='ninetoothed_codegen'
        comp=DEFAULT_COMPILER.compile(req)
        comp.artifact.write_to(a.out/'generated')
        result.update(triton_version=triton.__version__,triton_path=triton.__file__,contract=contract,
                      launch_abi=plain(comp.launch_abi),pass_trace=plain(comp.pass_trace))
        if a.codegen_only:
            result.update(status='NINETOOTHED_CODEGEN_PASS_DEVICE_UNVERIFIED',stage=None);return 0
        result['stage']='triton_backend'
        generated=a.out/'generated'/comp.artifact.primary_source_name
        spec=importlib.util.spec_from_file_location('finals_generated',generated)
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        kernel=getattr(mod,comp.artifact.kernel_name+'_kernel')
        from ninetoothed.backends.materializers.triton import _compile_signature
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource
        signature={};constants={}
        encoded=_compile_signature(comp).split(',')
        if len(encoded)!=len(kernel.arg_names):raise ValueError('signature arity mismatch')
        for name,raw in zip(kernel.arg_names,encoded):
            try:constants[name]=int(raw.strip());signature[name]='constexpr'
            except ValueError:signature[name]=raw.strip()
        target=GPUTarget('cuda',80,32) if a.arch=='sm80' else GPUTarget('hip',a.arch,64)
        obj=triton.compile(ASTSource(fn=kernel,signature=signature,constexprs=constants),target=target,
            options={'num_warps':a.warps,'num_stages':1,'enable_fp_fusion':False})
        for suffix,value in obj.asm.items():
            (a.out/('device.'+suffix)).write_bytes(value if isinstance(value,bytes) else value.encode())
        result['metadata']=plain(obj.metadata)
        if a.arch.startswith('gfx') and not a.dynamic:
            result['stage']='object_abi'
            from object_abi import contract as object_contract
            bindings=comp.launch_abi.kernel_args
            if any(b.kind!='tensor' for b in bindings):raise ValueError('pointer-only specialization required')
            if any(getattr(obj.metadata,x,None) for x in ('global_scratch_size','profile_scratch_size','shared')):
                raise ValueError('compiler requires extra allocation')
            block=a.warps*64
            obj_contract=object_contract(obj.asm['hsaco'],obj.asm['amdgcn'],a.arch,obj.metadata.name,len(bindings),block)
            if a.kind=='mrope':
                count=math.ceil(a.n/a.tokens)*math.ceil(a.heads/a.head_tile)
                if a.flat:count=math.ceil(count*a.tokens*a.head_tile*64/constants['BLOCK'])
            else:
                count=math.ceil(a.n*math.ceil(a.hidden/256)*256/constants['BLOCK'])
            result.update(object=obj_contract,launch={'grid':count,'block':block,'tensor_order':[b.source for b in bindings]})
        result.update(status='OFFLINE_COMPILE_PASS_DEVICE_UNVERIFIED',stage=None)
        return 0
    except BaseException as e:
        result.update(error=str(e),error_type=type(e).__name__,traceback=traceback.format_exc());return 1
    finally:
        if 'torch' in sys.modules:result['compiler_imported_torch']=True
        (a.out/'result.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
        print(json.dumps({k:result.get(k) for k in ('status','stage','error')},ensure_ascii=False))


if __name__=='__main__':raise SystemExit(main())
