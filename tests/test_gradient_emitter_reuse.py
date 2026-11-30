"""Capture actual Python emitters using real window headers and BO bindings."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'xdna_train/_designs'))
import parameter_pack
import state_rows
import bf16_gradient
from field_gradient import FieldGradient
from state_rows import StateRows
from raw_gradient import RawRows
from gradient_norm import RawNormGather
from test_raw_gradient_rows import root_descriptor


class Memory:
    def __init__(self,name,data=b''):
        self.name=name
        self.data=bytearray(data)


def trace(spec, actual, gradient):
    """Run the emitter descriptor against the actual window's bound headers.

    Only hardware boundaries are replaced. Header transfers are executed into
    scratch so the trace also captures the actual runtime control bytes.
    """
    events=[]
    source=Memory('source')
    headers=Memory('headers',actual.headers())
    output=Memory('output')
    scratch=Memory('scratch',bytes(33*parameter_pack.INPUT_WORDS*2))
    def copy(program,dma,src,dst,length,source_offset=0,target_offset=0):
        events.append(('copy',src.name,dst.name,length,source_offset,target_offset))
        if src is headers and dst is scratch:
            assert source_offset+length<=len(headers.data)
            assert target_offset+length<=len(scratch.data)
            scratch.data[target_offset:target_offset+length]=headers.data[source_offset:source_offset+length]
    def spans(program,dma,items):
        # Emitters batch their byte copies; record each span as one copy.
        for src,dst,length,source_offset,target_offset in items:
            copy(program,dma,src,dst,length,source_offset,target_offset)
    def run(program,dma,out,tmp,desc):
        events.append(('dispatch',desc.output_bytes,desc.objects))
    def complete(): events.append(('complete',))
    with patch.object(parameter_pack,'copy_bytes',copy), patch.object(parameter_pack,'copy_spans',spans), \
         patch.object(parameter_pack,'run_parameter_frames',run), \
         patch.object(bf16_gradient,'copy_spans',spans), patch.object(bf16_gradient,'run_parameter_frames',run):
        if gradient:
            bf16_gradient.emit_gradient_gather(None,None,source,headers,output,scratch,spec,complete)
        else:
            state_rows.emit_state_rows(None,None,source,headers,output,scratch,spec)
    return events,bytes(scratch.data),actual.source_view.offset,actual.target_view.offset


def field(spec,phase):
    return replace(spec,gradient_field_phase=phase,gradient_field_window=0)


class GradientEmitterReuse(unittest.TestCase):
    def test_field_windows_phases_and_runtime_offsets(self):
        first=FieldGradient(16384,0,first=0,count=32)
        later=FieldGradient(32768,1,first=32,count=32)
        self.assertNotEqual(first.key,later.key)
        for phase in ('init','gather','finish'):
            representative=field(first,phase); actual=field(later,phase)
            expected=trace(actual,actual,True)
            reused=trace(representative,actual,True)
            self.assertEqual(reused,expected,phase)
            self.assertNotEqual(representative.target_view.offset,actual.target_view.offset)
            if phase=='gather':
                self.assertNotEqual(representative.source_view.offset,actual.source_view.offset)
                self.assertEqual(len([e for e in reused[0] if e[0]=='copy']),512)
        self.assertEqual(trace(field(first,'init'),field(first,'init'),True)[1][10240:10240+576],first.headers()[:576])

    def test_init_tail_and_rows_geometry_use_actual_headers(self):
        tail_a=FieldGradient(8193,0,first=32,count=1)
        tail_b=FieldGradient(16385,1,first=64,count=1)
        for phase in ('init','gather','finish'):
            rep=field(tail_a,phase); actual=field(tail_b,phase)
            self.assertEqual(trace(rep,actual,True),trace(actual,actual,True),phase)
        full=field(FieldGradient(16385,0,first=0,count=32),'init')
        tail=field(FieldGradient(16385,0,first=64,count=1),'init')
        self.assertNotEqual(full.headers(),tail.headers())
        self.assertEqual(trace(full,tail,True),trace(tail,tail,True))
        self.assertEqual(trace(full,tail,True)[1][10240:10240+576],tail.headers()[:576])
        a=StateRows(1,64,32,32,1156,0,first=0,count=32)
        b=StateRows(1,64,16,64,1188,1,first=32,count=32)
        self.assertNotEqual(a.headers(),b.headers())
        for phase in ('init','finish'):
            rep=replace(a,row_phase=phase); actual=replace(b,row_phase=phase)
            self.assertEqual(trace(rep,actual,False),trace(actual,actual,False))

    def test_raw_rows_and_raw_norm_emitters(self):
        root=root_descriptor((0,64,64,0,0,0))
        rows0=RawRows(root,64,64,3,3,1600,first=0,count=32)
        rows1=RawRows(root,64,64,3,3,1600,first=32,count=32)
        norm0=RawNormGather(root,first=0,count=32)
        norm1=RawNormGather(root,first=32,count=32)
        for phase in ('init','finish'):
            rep=replace(rows0,raw_row_phase=phase); actual=replace(rows1,raw_row_phase=phase)
            self.assertEqual(trace(rep,actual,False),trace(actual,actual,False))
            rep=replace(norm0,norm_raw_phase=phase); actual=replace(norm1,norm_raw_phase=phase)
            self.assertEqual(trace(rep,actual,True),trace(actual,actual,True))

    def test_finish_field_roles_and_tail_counts_are_not_equivalent(self):
        a=field(FieldGradient(16385,0,first=0,count=32,gradient_field_destination=0),'finish')
        other=field(FieldGradient(16385,0,first=0,count=32,gradient_field_destination=1),'finish')
        tail=field(FieldGradient(16385,0,first=64,count=1,gradient_field_destination=0),'finish')
        self.assertNotEqual(trace(a,a,True)[0],trace(other,other,True)[0])
        self.assertNotEqual(trace(a,a,True)[0],trace(tail,tail,True)[0])


if __name__=='__main__': unittest.main()
