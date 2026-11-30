"""Adam pack transport must preserve the ordered row transfers on each shim."""
import ast
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from test_adam_layout import compiler_geometry
from test_dma_program import DmaProgramTest


class AdamPackReplayTest(unittest.TestCase):
    def test_pack_addresses_and_descriptor_bound(self):
        fixture = DmaProgramTest()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        from aie.dialects.aie import DMAChannelDir as D
        from split_transfers import frame

        root = Path(__file__).resolve().parents[1]
        geometry = compiler_geometry(root)
        tree = ast.parse((root/'xdna_train/_designs/weight_update.py').read_text())
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name=='adam_sequence')
        plan = SimpleNamespace(stage=lambda _: None)
        ns = {**geometry, 'adam_layout':SimpleNamespace(**geometry), 'frame':frame, 'MAX_ITER':64,
              'output_depth':lambda *_:None, 'start_dispatch':lambda *_:None,
              'CORE_PLAN':plan, 'MEMORY_PLAN':plan,
              'core_transfers':lambda *a,**k:[], 'memory_transfers':lambda *a,**k:[]}
        exec(compile(ast.Module([node],[]),'adam_sequence','exec'),ns)
        ports = ('s','p','o','f','d')

        class Recorder:
            def __init__(self):
                self.trace = defaultdict(list)
                self.live = defaultdict(int)
                self.pack = False
            def configure(self,t,d,ch,frames,**kw):
                self.live[t] += len(frames)
                assert self.live[t]<=16
                return [t,d,tuple(frames)]
            def start(self,*tasks):
                if self.pack:
                    for t,d,fs in tasks:
                        self.trace[t,d].extend(fs)
            def retire_drained(self,tasks,drains):
                self.free_synced(tasks)
                self.pack = True
            def free_synced(self,tasks):
                for t,d,fs in tasks:
                    self.live[t] -= len(fs)
            def sync_shim_token(self,task):
                pass
            def replay_shim_chain(self,task,patches):
                task[2] = tuple(f if p is None else replace(f,data=ports[p[0]],offset=p[1]//(2 if p[0]<3 else 1))
                                for f,p in zip(task[2],patches,strict=True))
                self.start(task)

        for cin,cout,fs,ds in ((128,128,0,0),(128,256,0,0),(256,128,0,0),(256,256,0,0),
                               (256,512,0,0),(512,512,0,0),(128,256,1,1),(256,512,1,1)):
            with self.subTest(cin=cin,cout=cout,f_s2=fs,d_s2=ds):
                chunk,in_obj,half,obj = (geometry[k] for k in ('CHUNK','IN_OBJ','HALF','OBJ'))
                scratch = 4*in_obj
                packs = geometry['pack_rows'](cin,cout,512,512,10,fs,ds)
                expected = defaultdict(list)
                for direction,target in (('fwd','f'),('dx','d')):
                    for i,g in enumerate(packs[direction]):
                        for h in range(2):
                            for j in range(g['nt']):
                                for b,addr in g['rows']:
                                    start = 0 if b is None else (b+g['offs'][h][j])*in_obj
                                    expected[i%8,D.MM2S].append(frame('s',5*chunk,start+2*chunk,dims=((5,in_obj),(chunk,1))))
                                    expected[i%8,D.S2MM].append(frame('p',half//2,scratch) if b is None
                                                               else frame(target,half,addr+h*half+j*obj))
                recorder = Recorder()
                arr = SimpleNamespace(shims=range(8),memory=range(8),cores=range(8))
                # The scalar prefix and update rounds are outside the pack.
                # Record only after their retirement, even with two rounds blocks.
                with patch.dict(ns, {'MAX_ITER':256}):
                    ns['adam_sequence'](arr,recorder,*ports,chunks=geometry['state_chunks'](cin,cout),
                        cin=cin,cout=cout,f_obs=512,d_obs=512,d_slot=10,f_s2=fs,d_s2=ds,
                        s_elems=0,p_elems=0,scratch=scratch)
                self.assertEqual(recorder.trace,expected)
                self.assertTrue(all(n==0 for n in recorder.live.values()))
