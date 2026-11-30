"""Host tests for external kernel reuse; no IRON or backend import."""
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xdna_tools.kernel_object_cache import KernelObjectCache


@dataclass
class Kernel:
    _source_file: str
    object_file_name: str = 'worker.o'
    _compile_flags: tuple = ('-O2', '-DTEST')
    _include_dirs: tuple = ()


def compile_fake(kernel, work, target):
    source = Path(kernel._source_file)
    with source.with_name('calls').open('a') as calls:
        calls.write(target + '\n')
    (Path(work) / kernel.object_file_name).write_bytes(b'object:' + source.with_name('leaf.h').read_bytes())


def stage_child(cache, kernel, work, barrier):
    barrier.wait(timeout=10)
    cache.stage(kernel, work, 'aie2p', compile_fake)


class KernelObjectCacheTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        src, header, leaf = (self.root / n for n in ('worker.cc', 'root.h', 'leaf.h'))
        src.write_text('#include "root.h"\n')
        header.write_text('#include "leaf.h"\n')
        leaf.write_text('original')
        self.kernel = Kernel(str(src))
        with patch('xdna_tools.kernel_object_cache.design_sources', return_value=(src, header, leaf)):
            self.cache = KernelObjectCache(self.root / 'cache', self.root, 'pinned-toolchain')

    def work(self, name):
        path = self.root / name
        path.mkdir()
        return path

    def stage(self, name, compiler=compile_fake):
        work = self.work(name)
        self.cache.stage(self.kernel, work, 'aie2p', compiler)
        return (work / self.kernel.object_file_name).read_bytes()

    def calls(self):
        return len((self.root / 'calls').read_text().splitlines())

    def test_two_images_and_stack_retry_share_one_compile(self):
        self.assertEqual(self.stage('image-a-stack64'), b'object:original')
        (self.root / 'image-a-stack64' / self.kernel.object_file_name).write_bytes(b'workspace modified')
        self.assertEqual(self.stage('image-b-stack64'), b'object:original')
        self.assertEqual(self.stage('image-a-stack3200'), b'object:original')
        self.assertEqual(self.calls(), 1)

    def test_transitive_header_and_ordered_flags_invalidate(self):
        self.stage('image-a')
        (self.root / 'leaf.h').write_text('changed')
        self.assertEqual(self.stage('image-b'), b'object:changed')
        self.kernel._compile_flags = tuple(reversed(self.kernel._compile_flags))
        self.assertEqual(self.stage('image-c'), b'object:changed')
        self.assertEqual(self.calls(), 3)

    def test_target_and_toolchain_have_separate_objects(self):
        self.stage('image-a')
        self.cache.stage(self.kernel, self.work('image-b'), 'aie2', compile_fake)
        self.cache.compiler_id = 'different-pinned-toolchain'
        self.stage('image-c')
        self.assertEqual(self.calls(), 3)

    def test_concurrent_processes_compile_once(self):
        ctx = get_context('spawn')
        barrier = ctx.Barrier(2)
        works = [self.work(f'process-{i}') for i in range(2)]
        jobs = [ctx.Process(target=stage_child, args=(self.cache, self.kernel, work, barrier)) for work in works]
        for job in jobs:
            job.start()
        try:
            for job in jobs:
                job.join(15)
                self.assertEqual(job.exitcode, 0)
        finally:
            for job in jobs:
                if job.is_alive():
                    job.terminate()
                    job.join(5)
        self.assertEqual(self.calls(), 1)
        self.assertEqual([(w / self.kernel.object_file_name).read_bytes() for w in works], [b'object:original'] * 2)

    def test_truncated_corrupt_and_failed_compiles_do_not_seed_reuse(self):
        def compiler_failure(kernel, work, target):
            (Path(work) / kernel.object_file_name).write_bytes(b'partial')
            raise RuntimeError('compiler failed')

        with self.assertRaisesRegex(RuntimeError, 'compiler failed'):
            self.stage('failed', compiler_failure)
        self.assertFalse(any(p.suffix != '.lock' for p in self.cache.root.iterdir()))
        self.assertEqual(self.stage('success'), b'object:original')
        entry, = (p for p in self.cache.root.iterdir() if p.suffix != '.lock')
        blob = entry.read_bytes()
        for index, broken in enumerate((blob[:-1], blob[:-1] + b'!')):
            entry.write_bytes(broken)
            self.assertEqual(self.stage(f'repair-{index}'), b'object:original')
        self.assertEqual(self.calls(), 3)


if __name__ == '__main__':
    unittest.main()
