"""Strict pointer-only HIP launch contract, verified from compiler object and assembly."""
import hashlib
import re
import struct


def contract(elf, assembly, arch, name, pointers, block):
    if len(elf)<64 or elf[:6]!=b'\x7fELF\x02\x01' or elf[7]!=64 or struct.unpack_from('<HH',elf,16)!=(3,224):
        raise ValueError('expected AMDGPU HSA ET_DYN ELF64')
    if elf[8]!=3:
        raise ValueError(f'HSA ELF ABI {elf[8]} requires a separate adapter; expected v5')
    match=re.search(r'^\s*\.amdgcn_target\s+"amdgcn-amd-amdhsa--([^":]+)(?::[^"]*)?"',assembly,re.M)
    if not match or match.group(1)!=arch:
        raise ValueError('target assembly does not name requested architecture')
    meta=assembly.split('.amdgpu_metadata',1)[-1].split('.end_amdgpu_metadata',1)[0]
    kinds=re.findall(r'^\s*\.value_kind:\s*(\w+)\s*$',meta,re.M)
    count=len(kinds)
    offsets=[int(n) for n in re.findall(r'^\s*\.offset:\s*(\d+)\s*$',meta,re.M)]
    sizes=[int(n) for n in re.findall(r'^\s*\.size:\s*(\d+)\s*$',meta,re.M)]
    if count!=pointers+2 or kinds!=['global_buffer']*count or offsets!=list(range(0,count*8,8)) or sizes!=[8]*count:
        raise ValueError('unknown kernarg layout; requires explicit pointers followed by two verified scratch cells')
    if not re.search(r'^\s*\.name:\s*'+re.escape(name)+r'\s*$',meta,re.M):
        raise ValueError('kernel name disagrees with HSA metadata')
    def number(key):
        match=re.search(r'^\s*\.'+re.escape(key)+r':\s*(\d+)\s*$',meta,re.M)
        if not match:raise ValueError('missing HSA '+key)
        return int(match.group(1))
    result={key:number(key) for key in ('kernarg_segment_size','kernarg_segment_align','wavefront_size','max_flat_workgroup_size',
            'group_segment_fixed_size','private_segment_fixed_size','sgpr_count','vgpr_count','sgpr_spill_count','vgpr_spill_count')}
    if result['kernarg_segment_size']!=count*8 or result['kernarg_segment_align']!=8 or result['wavefront_size']!=64:
        raise ValueError('unexpected kernarg or wave layout')
    if result['group_segment_fixed_size'] or result['max_flat_workgroup_size']<block:
        raise ValueError('unsupported group memory or workgroup size')
    return dict(result,arch=arch,symbol=name,sha256=hashlib.sha256(elf).hexdigest(),hidden_zero_scratch=2,
                elf_flags=struct.unpack_from('<I',elf,48)[0],code_object_version=5)
