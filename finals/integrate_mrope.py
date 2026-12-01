"""Materialize the C2 Host adapter for a verified H=7 gfx936 object in a private Projects clone."""
import argparse
import json
from pathlib import Path
import re
import subprocess

from compile_nt import descriptors
from object_abi import contract

HERE=Path(__file__).resolve().parent
BASE='9ca365dc1e99159675e70ac25ee6f12b05a429b5'
REL='InfiniCore/src/infiniop/ops/mrope'


def read_object(folder):
    record=json.loads((folder/'result.json').read_text(encoding='utf-8'))
    if record['status']!='OFFLINE_COMPILE_PASS_DEVICE_UNVERIFIED' or record.get('device_executed') is not False:
        raise ValueError('requires offline compiled object with validated ABI')
    obj=record['object']
    if obj['arch']!='gfx936':raise ValueError('integration requires an actual gfx936 object')
    code=(folder/'device.hsaco').read_bytes()
    launch=record['launch']
    check=contract(code,(folder/'device.amdgcn').read_text(encoding='utf-8'),'gfx936',obj['symbol'],
                   len(launch['tensor_order']),launch['block'])
    if check!=obj:raise ValueError('object contract drift')
    args=record['args']
    values=descriptors('mrope',args['n'],7,row_stride=96)
    expected={k:dict(shape=list(v.shape),stride=list(v.strides),dtype=v.dtype) for k,v in values.items()}
    if args['kind']!='mrope' or expected!=record['contract'] or set(values)!=set(launch['tensor_order']) or len(launch['tensor_order'])!=15:
        raise ValueError('requires exact BF16/TP8 H=7 MRoPE, stride96 pointer-only object')
    return record,code


def abi_header(record):
    launch=record['launch']
    order=('q0','q1','qt','k0','k1','kt','cos','sin','pos','oq0','oq1','oqt','ok0','ok1','okt')
    indices=', '.join('{0, '+str(order.index(name))+', -1}' for name in launch['tensor_order'])
    return f'''#pragma once
#include <cstddef>
namespace op::mrope::ninetoothed_v3::generated {{
struct Binding {{ int kind; unsigned source_index; int dim; }};
inline constexpr std::size_t kKernelArgCount = 15;
inline constexpr std::size_t kHiddenScratchArgs = 2;
inline constexpr Binding kKernelArgs[] = {{{indices}}};
inline constexpr unsigned kGridX = {launch['grid']};
inline constexpr unsigned kBlockX = {launch['block']};
inline constexpr unsigned kTokens = {record['args']['n']};
}}
'''


def c2_adapter(name):
    src=(HERE/'vendor/c2'/name).read_text(encoding='utf-8').replace('ninetoothed_v2s','ninetoothed_v3').replace('mrope_v2s','mrope_v3').replace('MRoPE V2-S','MRoPE V3').replace('MROPE_V2S','MROPE_V3').replace('v2Eligible','v3Eligible').replace('useV2','useV3').replace('"v2s"','"v3"')
    src=src.replace('const unsigned grid = static_cast<unsigned>(info.num_tokens * ((info.num_q_heads + generated::kHeadTile - 1) / generated::kHeadTile));','const unsigned grid = generated::kGridX;')
    src=src.replace('(i.num_tokens == 1 || i.num_tokens == 32 || i.num_tokens == 256 || i.num_tokens == 2048)','i.num_tokens == generated::kTokens')
    src=src.replace('== 56','== 7').replace('56*128','7*128')
    src=src.replace('if (v3Eligible(infoValue)) {','const char *enable = std::getenv("INFINIOP_MROPE_V3_ENABLE");\n    if (enable && std::strcmp(enable, "1") == 0 && v3Eligible(infoValue)) {')
    if name.endswith('.cc'):
        src=src.replace('#include <algorithm>', '#include <algorithm>\n#include <atomic>')
        src=src.replace('    if (trace && std::strcmp(trace, "1") == 0)',
                        '    static std::atomic<unsigned> traceCount{0};\n'
                        '    if (trace && std::strcmp(trace, "1") == 0 && traceCount.fetch_add(1, std::memory_order_relaxed) < 32)')
    return src


def dispatcher(src):
    for method in ('CREATE','GET','CALCULATE','DESTROY'):
        seam=f'    {method}(INFINI_DEVICE_HYGON, nvidia);'
        if src.count(seam)!=1:raise ValueError('dispatcher seam changed: '+seam)
        src=src.replace(seam,f'#ifdef ENABLE_MROPE_V3\n    {method}(INFINI_DEVICE_HYGON, ninetoothed_v3);\n#else\n{seam}\n#endif')
    return '#if defined(ENABLE_HYGON_API) && defined(ENABLE_MROPE_V3)\n#include "finals_v3/mrope_v3.h"\n#endif\n'+src


def materialize(projects,record,code):
    p=projects/REL
    target=p/'finals_v3'
    if target.exists():raise ValueError('candidate already staged; build from new private source')
    op=dispatcher((p/'operator.cc').read_text(encoding='utf-8'))
    xmake=projects/'InfiniCore/xmake.lua'
    old=xmake.read_text(encoding='utf-8')
    seam='    add_files("src/infiniop/devices/handle.cc")'
    if old.count(seam)!=1:raise ValueError('xmake target seam drift')
    build='''    if has_config("hygon-dcu") then
        add_defines("ENABLE_MROPE_V3", "__HIP_PLATFORM_AMD__")
        add_files("src/infiniop/ops/mrope/finals_v3/mrope_v3.cc")
        add_includedirs(assert(os.getenv("FINALS_HIP_INCLUDE"), "set FINALS_HIP_INCLUDE"))
        add_syslinks("dl")
    end
'''
    obj=record['object']
    if not re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*',obj['symbol']):raise ValueError('invalid symbol')
    target.mkdir()
    (p/'operator.cc').write_text(op,encoding='utf-8')
    xmake.write_text(old.replace(seam,build+seam),encoding='utf-8')
    for source,dest in [('mrope_v2s.cc','mrope_v3.cc'),('mrope_v2s.h','mrope_v3.h'),('launch_arguments.h','launch_arguments.h')]:
        (target/dest).write_text(c2_adapter(source),encoding='utf-8')
    (target/'mrope_v3_abi.hpp').write_text(abi_header(record),encoding='utf-8')
    (target/'ninetoothed.h').write_text('#pragma once\n#include <cstdint>\nstruct NineToothedTensor { void *data; uint64_t *shape; int64_t *strides; };\n',encoding='utf-8')
    byte_lines=['    '+','.join(str(b) for b in code[i:i+32])+',' for i in range(0,len(code),32)]
    (target/'mrope_v3_object.hpp').write_text(
        '#pragma once\nnamespace op::mrope::ninetoothed_v3::generated {\n'+
        f'inline constexpr char kKernelSymbol[]="{obj["symbol"]}";\ninline constexpr char kHsacoSha256[]="{obj["sha256"]}";\n'+
        'alignas(16) inline constexpr unsigned char kHsaco[]={\n'+'\n'.join(byte_lines)+'\n};\n}\n',encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--projects',type=Path,required=True);p.add_argument('--object',type=Path,required=True)
    p.add_argument(
        '--release-source',
        action='store_true',
        help='integrate into a clean GitHub release checkout'
    )
    a=p.parse_args()
    if a.release_source:
        root = subprocess.check_output(
            ['git', '-C', str(a.projects),
             'rev-parse', '--show-toplevel'],
            text=True
        ).strip()
        if Path(root).resolve() != a.projects.resolve():
            p.error('projects must be the Git repository root')
    elif not (a.projects/'.finals-private-source').is_file():
        p.error('use the private clone created by sprint.py')
    revision = 'HEAD' if a.release_source else BASE
    if a.release_source or (a.projects/'.git').exists():
        for name in (REL+'/operator.cc','InfiniCore/xmake.lua'):
            expected=subprocess.check_output(['git','-C',str(a.projects),'show',revision+':'+name])
            if (a.projects/name).read_bytes().replace(b'\r\n',b'\n')!=expected.replace(b'\r\n',b'\n'):
                p.error('selected Git revision source drift: '+name)
    materialize(a.projects,*read_object(a.object))


if __name__=='__main__':main()
