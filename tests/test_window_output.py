"""The output controller must not consume saved inputs or publish raw-ready for exports."""
from pathlib import Path
import ctypes
import os
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'xdna_train/_designs'))
from window_output import TileOutputs


class WindowOutputTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler=shutil.which(os.environ.get('CXX','c++'))
        if compiler is None:raise unittest.SkipTest('C++ compiler is unavailable')
        cls.folder=tempfile.TemporaryDirectory()
        library=Path(cls.folder.name)/'control.so'
        subprocess.run([compiler,'-std=c++17','-O2','-shared','-fPIC',
                        '-I',str(ROOT/'xdna_train/_native'),
                        str(ROOT/'xdna_train/_designs/window_output_control.cc'),'-o',str(library)],check=True)
        cls.library=ctypes.CDLL(str(library))
        cls.library.window_output_control.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_int32)]

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def fixture(self,tag,*,attached=1,dot=0,legacy=True,saved=0,preserve=False):
        events=[];packet=(ctypes.c_uint32*2304)();packet[775]=tag;packet[776]=2;packet[782]=saved
        control=[99]*5
        class Port:
            def __init__(self,name):self.name=name;self.arena=name+'-arena';self.placement=name+'-frame';self.frame=0
            def acquire(self,count):events.append((self.name,'acquire',count));return packet if self.name=='objects' else self.name
            def release(self,count):events.append((self.name,'release',count));self.frame+=count
            def wait(self):events.append((self.name,'wait'))
            def current(self):return ('view',self.name,self.frame) if preserve else ('view',self.name)
        ports=SimpleNamespace(windows=Port('saved'),objects=Port('objects'),tiles=Port('tile'),rtp='rtp',
                              field=lambda name:{'EPI':attached,'EPID':dot}[name])
        def decode(parameters,destination):
            events.append(('decode',))
            words=(ctypes.c_int32*5)(*destination)
            self.library.window_output_control(parameters,words)
            destination[:]=words
        def export(tile,window,parameters,part,rtp,index,output,ordinal):
            events.append(('export',index,output,ordinal,window))
            self.assertEqual(tile,'tile');self.assertEqual(rtp,'rtp')
        old=SimpleNamespace(_halves=lambda saved,parameters,tile,phase:events.append(('legacy',saved,phase)),
                            drain=lambda count:events.append(('drain',count))) if legacy else None
        stats=SimpleNamespace(apply=lambda tile:events.append(('stats',tile)))
        def preserve_input(window,parameters):
            self.assertIs(parameters,packet)
            events.append(('preserve',window))
        wrapper=TileOutputs(ports,Port('part'),decode,export,control,
                            lambda count:events.append(('recycle',count)),old,stats,
                            preserve_input if preserve else None)
        return wrapper,control,events

    def run_controller(self,wrapper):
        modules={
            'aie.dialects.arith':SimpleNamespace(index_cast=lambda kind,value:value,subi=lambda a,b:a-b,shrui=lambda a,b:a>>b),
            'aie.extras.dialects.arith':SimpleNamespace(constant=lambda value:value),
            'aie.ir':SimpleNamespace(IntegerType=SimpleNamespace(get_signless=lambda bits:bits)),
            'aie.iron.controlflow':SimpleNamespace(range_=range),
        }
        with patch.dict(sys.modules,modules):
            wrapper.initialize();wrapper.acquire(1);wrapper.release(1);wrapper.drain_epilogue(1)
            for method in (wrapper.acquire,wrapper.release):
                with self.assertRaises(ValueError):method(2)

    def test_exports_do_not_acquire_saved_or_publish_raw_tile(self):
        for legacy in (True,False):
            wrapper,control,events=self.fixture(7,dot=1,legacy=legacy)
            self.run_controller(wrapper)
            self.assertNotIn(('saved','acquire',1),events)
            self.assertNotIn(('saved','wait'),events)
            self.assertNotIn(('saved','release',1),events)
            self.assertNotIn(('tile','release',1),events)
            self.assertNotIn(('drain',1),events)
            self.assertEqual([e for e in events if e[0]=='export'],
                             [('export',0,output,ordinal,('view','saved')) for output in range(2) for ordinal in range(16)])
            self.assertEqual(events.count(('recycle',1)),1)
            self.assertEqual(events.count(('part','acquire',1)),32)
            self.assertEqual(events.count(('part','release',1)),32)
            self.assertLess(events.index(('recycle',1)),events.index(('objects','release',1)))
            self.assertEqual(control,[0,1,2,1,0])

    def test_backward_exports_read_one_saved_window_after_the_packet(self):
        wrapper,control,events=self.fixture(7,saved=1,legacy=False)
        self.run_controller(wrapper)
        self.assertLess(events.index(('decode',)),events.index(('saved','wait')))
        self.assertEqual(events.count(('saved','wait')),1)
        self.assertEqual(events.count(('saved','release',1)),1)
        exports=[e for e in events if e[0]=='export']
        self.assertEqual(exports,[('export',0,output,ordinal,('view','saved')) for output in range(2) for ordinal in range(16)])
        self.assertLess(events.index(('saved','wait')),events.index(exports[0]))
        self.assertLess(events.index(exports[-1]),events.index(('saved','release',1)))
        self.assertNotIn(('tile','release',1),events)
        self.assertEqual(control,[0,1,2,1,1])

    def test_two_saved_windows_release_input_before_buffer_and_keep_packet_lease(self):
        wrapper,control,events=self.fixture(7,saved=2,legacy=False,preserve=True)
        self.run_controller(wrapper)
        ordered=[e for e in events if e[0] in ('decode','saved','preserve','export','recycle','objects')]
        self.assertEqual(ordered[:5],[('objects','acquire',1),('decode',),('saved','wait'),
                                      ('preserve',('view','saved',0)),('saved','release',1)])
        self.assertEqual(ordered[5],('saved','wait'))
        exports=[e for e in ordered if e[0]=='export']
        self.assertEqual(exports,[('export',0,output,ordinal,('view','saved',1))
                                  for output in range(2) for ordinal in range(16)])
        self.assertEqual(ordered[-3:],[('saved','release',1),('recycle',1),('objects','release',1)])
        self.assertEqual(control,[0,1,2,1,2])
        for saved in (0,1):
            wrapper,_,events=self.fixture(7,saved=saved,legacy=False,preserve=True)
            self.run_controller(wrapper)
            self.assertFalse(any(e[0]=='preserve' for e in events))
            self.assertEqual(events.count(('saved','wait')),saved)
            self.assertEqual(events.count(('saved','release',1)),saved)

    def test_legacy_decodes_before_saved_and_keeps_dot_and_drain(self):
        for dot in (0,1):
            wrapper,control,events=self.fixture(0,dot=dot)
            self.run_controller(wrapper)
            self.assertLess(events.index(('objects','acquire',1)),events.index(('decode',)))
            self.assertLess(events.index(('decode',)),events.index(('saved','acquire',1)))
            self.assertEqual([e for e in events if e[0]=='legacy'],[('legacy','saved',p) for p in range(dot+1)])
            self.assertEqual(events.count(('saved','release',1)),dot+1)
            self.assertEqual(events.count(('tile','release',1)),1)
            self.assertEqual(events[-1],('drain',1))
            self.assertFalse(any(e[0] in ('part','export','recycle') for e in events))
            self.assertEqual(control,[1,0,0,1,0])

    def test_no_attachment_does_not_consume_parameters(self):
        wrapper,control,events=self.fixture(7,attached=0)
        self.run_controller(wrapper)
        self.assertEqual(events,[('tile','acquire',1),('stats','tile'),('tile','release',1)])
        self.assertEqual(control,[0,0,0,1,0])

    def test_decoder_keeps_tile_counter_across_kind_changes(self):
        packet=(ctypes.c_uint32*2304)();control=(ctypes.c_int32*5)(99,99,99,123,99)
        for tag in (7,0,7):
            packet[775]=tag;packet[776]=2;packet[782]=1
            self.library.window_output_control(packet,control)
            # A legacy packet never asks for an export's saved window.
            self.assertEqual(list(control),[int(tag==0),int(tag==7),2 if tag==7 else 0,123,int(tag==7)])


if __name__=='__main__':unittest.main()
