#!/usr/bin/env python3
"""Host structural cost (default: emitted runtime IR; --legacy: planner baseline).

Use the existing mlir-aie Python environment under a 6G RAM / 1G swap scope
and timeout -k 30. Encoded bytes require matching cached image facts and
use instruction-only lowering (--no-compile --no-link); no backend package,
image or device is built or run.
"""
import argparse
from collections import Counter
import json
from math import gcd, prod
from pathlib import Path
import os
import shlex
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'tests/check_structural_cost.cpp'

# These are generic tensor dimensions, not model-specific dispatch choices.
CASES = [
    ('vgg-input', (8, 3, 128, 128)),
    ('unet-input', (8, 3, 96, 96)),
    ('resnet-input', (32, 3, 64, 64)),
    ('style-input', (40, 3, 36, 36)),
    ('autoencoder-input', (16, 3, 128, 128)),
    ('odd-48', (8, 48, 7, 7)),
    ('odd-96', (8, 96, 33, 33)),
    ('odd-200', (16, 200, 7, 97)),
    ('odd-1000', (64, 1000, 1, 1)),
    ('vgg-linear', (8, 512, 7, 7)),
    ('linear-4096', (8, 64, 8, 8)),
    ('adaptive-64', (8, 64, 7, 7)),
    ('bf16-mse-odd-width', (8, 3, 6, 98)),
    ('ce-rows', (8, 96, 1, 1)),
    ('pool-tiled', (8, 128, 32, 64)),
]
MODES = ('conv-bias', 'bf16-mse', 'float-mse', 'float-elementwise',
         'float-ce', 'adaptive', 'adaptive-float', 'norm', 'pool',
         'pool-backward', 'dw', 'linear-fwd', 'linear-dx', 'linear-dw')


def legacy(binary, only_bias=False):
        print('LEGACY planner baseline (entries/tiles, not emitted actions)')
        print('executor | case | shape -> shape (4x elements) | entries/tiles | classification')
        print('--- | --- | --- | --- | ---')
        violations = 0
        rejections = 0
        for mode in (('conv-bias', 'conv-bias-frozen', 'conv-bias-linear') if only_bias else MODES):
            if mode == 'conv-bias-linear':
                cases = [('linear-odd-output', (7, 513, 3, 1))]
            else:
                cases = CASES + [('odd-129', (5, 129, 7, 9))] if mode.startswith('conv-bias') else CASES
            for case, shape in cases:
                # Spatial growth exposes width/column tile loops; elsewhere vary batch.
                if mode in ('pool', 'pool-backward', 'linear-fwd', 'linear-dx', 'linear-dw'):
                    large = (shape[0], shape[1], shape[2] * 2, shape[3] * 2)
                else:
                    large = (shape[0] * 4, *shape[1:])
                if mode in ('pool', 'pool-backward') and (shape[2] < 2 or shape[3] < 2):
                    continue  # A 2x2 pooling kernel is not a valid operation on this input.
                results = []
                for dims in (shape, large):
                    try:
                        p = subprocess.run([str(binary), mode, *map(str, dims)],
                                           capture_output=True, text=True, timeout=30)
                        results.append((int(p.stdout.strip()), '', False) if p.returncode == 0
                                       else (None, p.stderr.strip() or f'exit {p.returncode}', p.returncode == 3))
                    except subprocess.TimeoutExpired:
                        results.append((None, 'host probe timed out', False))
                (a, ea, _), (b, eb, _) = results
                if a is None or b is None:
                    status = '; '.join(
                        f'{"REJECTED — coverage gap" if rejected else "HOST PROBE FAILED"} {dims}: {err}'
                        for dims, (_, err, rejected) in zip((shape, large), results) if err)
                    rejections += sum(bool(err) for _, err, _ in results)
                elif mode.startswith('linear-'):
                    status = ('VIOLATION (tile count grows; other actions host-unplannable)'
                              if b > a else 'host-unplannable: tile count alone is not all actions')
                    violations += b > a
                elif mode in ('dw', 'pool', 'pool-backward'):
                    status = ('VIOLATION (tile/pass count grows)' if b > a
                              else 'host-unplannable: tile/pass count excludes runtime actions')
                    violations += b > a
                elif b > a:
                    status = 'VIOLATION (stream entries grow with elements)'
                    violations += 1
                elif b == a:
                    status = 'constant (stream entries only)'
                else:
                    status = 'decreases (stream entries only)'
                print(f'{mode} | {case} | {shape} -> {large} | '
                      f'{a if a is not None else "?"} -> {b if b is not None else "?"} | {status}', flush=True)
        scalar = subprocess.run([str(binary), 'scalar-fold', '1', '1', '1', '1'],
                                capture_output=True, text=True, check=True).stdout.strip()
        print(f'scalar-fold | scalar | rank-zero (no 4x scalar shape) | {scalar} | constant scalar operation')
        print('No observed growth is attributed to DMA splitting. Shim BD inner wrap limit: 1023 bytes '
              '(image_linear_execution.inc:92). Other hardware split limits are not inferred from these probes.')
        print('Instruction bytes and submissions: host-unplannable; measure via executor_cost_stats() in hardware receipts.')
        print('Image Linear gather/stitch and raw norm gathers: host-unplannable; measure via executor_cost_stats() in hardware receipts.')
        print(f'Violations: {violations}; rejected probes: {rejections}')
        return int(violations != 0 or rejections != 0)


# Each pair increases one dimension by 4x, including awkward non-zoo sizes.
# The large pairs deliberately expose current BD/task/iteration field splits.
EMITTED = {
    'conv-dw': ('conv-dw', (16,128,64,64), 0),
    'window-pool-batch': ('window-pool', (64,64,64,64), 0),
    'window-pool-k128-batch': ('window-pool-k128', (64,128,64,64), 0),
    'window-pool-k128': ('window-pool-k128', (16,128,64,64), 0),
    # No stride-two split-max fixture: step_planner.inc's max_pool branch
    # selects stripe/tiled or explicitly declines before Kind::Pool.
    'threshold-wide': ('threshold-wide', (8,64,128,128), 0),
    **{f'pool-stripe-{label}-{direction}': (f'pool-stripe-{direction}', shape, axis)
       for label, shape, axis in (('vgg64', (8,64,128,128),0), ('vgg512', (8,512,16,16),0),
                                   ('index-stride', (8,512,128,128),0), ('dimension', (1,4224,256,2),2))
       for direction in ('fwd','bwd')},
    'window-epilogue-k2': ('window-epilogue-k2', (16,128,64,64), 0),
    'window-epilogue-k3': ('window-epilogue-k3', (16,192,64,64), 0),
    'window-epilogue-k4': ('window-epilogue-k4', (16,256,64,64), 0),
    'window-epilogue-k8': ('window-epilogue-k8', (16,512,64,64), 0),
    'window-epilogue-narrow': ('window-epilogue-narrow', (16,64,64,64), 0),
    **{'window-'+mode: ('window-'+mode, (16,64,64,64), 0)
       for mode in ('fwd','dx','sum','prologue','epilogue','stats','coef','pool')},
    'conv-bias-c3': ('conv-bias', (8, 3, 128, 128), 0),
    'conv-bias-odd': ('conv-bias', (8, 129, 7, 9), 0),
    'conv-bias-co128': ('conv-bias-co128', (8, 129, 128, 128), 0),
    'conv-bias-frozen': ('conv-bias-frozen', (3, 3, 7, 9), 0),
    'conv-bias-compact': ('conv-bias-compact', (4, 3, 7, 9), 0),
    'conv-bias-linear': ('dense-dw', (7, 513, 3, 1), 0),
    'dense-fwd-k': ('dense-fwd', (7, 513, 259, 1), 1),
    'dense-fwd-batch': ('dense-fwd', (1025, 257, 385, 1), 0),
    'dense-fwd-panel': ('dense-fwd', (4097, 128, 256, 1), 0),
    'dense-fwd-wide': ('dense-fwd', (3, 6272, 4096, 1), 1),
    'dense-fwd-odd-ring': ('dense-fwd', (3, 128, 128, 1), 0),
    'dense-fwd-dimension': ('dense-fwd', (3, 16384, 128, 1), 1),
    'dense-dx': ('dense-dx', (5, 769, 1001, 1), 2),
    'dense-dw': ('dense-dw', (7, 513, 259, 1), 1),
    'dense-fold': ('fold', (17, 17, 5, 7), 0),
    'dense-fold-inverse': ('fold-inverse', (17, 17, 5, 7), 0),
    'dense-fold-stride': ('fold-stride', (2, 17, 5, 7), 0),
    'dense-cold-state': ('state-ingress', (3, 513, 259, 1), 1),
    'mean': ('mean', (8193, 1, 1, 1), 0),
    'bf16-add': ('bf16-add', (8193, 1, 1, 1), 0),
    'ce': ('ce', (33, 1001, 1, 1), 0),
    'zoo-relu': ('zoo-relu', (8, 4096, 1, 1), 0),
    'float-mse': ('float-mse', (8, 3, 128, 128), 0),
    'adaptive-wide': ('adaptive-wide', (1, 64, 5, 73), 3),
    'adaptive-float-wide': ('adaptive-float-wide', (1, 1, 1, 4101), 3),
    'float-elementwise': ('float-elementwise', (8, 3, 128, 128), 0),
    'bf16-mse': ('bf16-mse', (8, 3, 6, 98), 0),
    'bf16-mse-odd': ('bf16-mse', (7, 48, 7, 7), 0),
    'bf16-mse-blocked': ('bf16-mse', (1, 128, 7, 7), 1),
    'bf16-mse-stride': ('bf16-mse-stride', (1, 1024, 4, 8), 1),
    'bf16-mse-planar-stride': ('bf16-mse', (1, 3, 512, 1024), 2),
    'float-ce': ('float-ce', (4097, 1001, 1, 1), 0),
    'float-ce-wide': ('float-ce', (16, 32768, 1, 1), 0),
    'adaptive': ('adaptive', (8, 64, 7, 7), 0),
    'adaptive-multiplane': ('adaptive', (2, 128, 7, 7), 1),
    'adaptive-float': ('adaptive-float', (8, 64, 7, 7), 0),
    'norm': ('norm', (8192, 1, 1, 1), 0),
    'copy': ('copy', (1025, 127, 1, 1), 0),
    'copy-irregular': ('copy-irregular', (7, 127, 1, 1), 0),
    'copy-narrow': ('copy-narrow', (8, 1, 1, 1), 0),
    'copy-strided': ('copy-strided', (8, 1, 1, 1), 0),
    'copy-raster': ('copy-raster', (1, 1, 1, 1), 0),
    'copy-cat-plane': ('copy-cat-plane', (1, 1, 1, 1), 0),
    'copy-cat': ('copy-cat', (8, 1, 1, 1), 0),
    'copy-permute': ('copy-permute', (8, 1, 1, 1), 0),
    'copy-separated': ('copy-separated', (8, 1, 1, 1), 0),
    'copy-nchw': ('copy-nchw', (2, 13, 5, 8), 0),
    'copy-nchw-spatial': ('copy-nchw', (8, 3, 64, 64), 2),
    'copy-nchw-channels': ('copy-nchw', (2, 33, 32, 32), 1),
    'copy-rank5': ('copy-rank5', (8, 1, 1, 1), 0),
    'copy-odd-cat': ('copy-odd-cat', (8, 1, 1, 1), 0),
    'copy-virtual-odd-cat': ('copy-virtual-odd-cat', (8, 1, 1, 1), 0),
}


def sample(binary, mode, dims, *, encode_unlinked=False):
    from _structural_dma_cost import emit

    sample = {'shape': dims, 'actions': 0, 'operations': {}, 'shim_commands': {},
              'instruction_bytes': None, 'issues': [], 'stages': []}
    try:
        p = subprocess.run([str(binary), f'emit-{mode}', *map(str, dims)],
                           capture_output=True, text=True, timeout=30)
    except subprocess.TimeoutExpired:
        sample['issues'].append('native recipe timed out')
        return sample
    if p.returncode or not p.stdout.strip():
        sample['issues'].append(f'native recipe rejected/failed ({p.returncode}): {p.stderr.strip()}')
        return sample
    totals, shim_totals = Counter(), Counter()
    families = []
    for line in p.stdout.splitlines():
        parts = line.split('\t')
        if len(parts) != 3:
            sample['issues'].append(f'malformed native recipe: {line!r}')
            continue
        family, key, args = parts
        families.append(family)
        try:
            resident_cost = Counter() if encode_unlinked and (mode.startswith(('window-', 'zoo-', 'dense-', 'vgg-')) or mode in ('conv-dw','state-ingress','fold','fold-inverse','fold-stride','copy-lab-flat-cat',
            'adaptive','adaptive-multiplane','adaptive-float','adaptive-wide','adaptive-float-wide',
            'bf16-mse','bf16-mse-odd','bf16-mse-blocked','bf16-mse-stride','bf16-mse-planar-stride',
            'float-mse','float-elementwise','mean','bf16-add','norm')) else None
            counts, shim, traffic, issues, elapsed, size, missing_bytes, source, fixed_size = emit(
                family, key, args, encode_unlinked=encode_unlinked, resident_cost=resident_cost)
        except Exception as error:
            sample['issues'].append(f'{family}/{key}: {type(error).__name__}: {error}')
            continue
        if counts:
            sample['actions'] += 1
        else:
            issues.append('empty emitted runtime sequence')
        sample['issues'].extend(f'{family}/{key}: {issue}' for issue in issues)
        sample['stages'].append({'family': family, 'key': key, 'operations': dict(counts),
                                 'shim_commands': dict(shim),
                                 'shim_elements': {f'{p}:{d}': n for (p, d), n in traffic.items()},
                                 'host_emit_wall_s': elapsed, 'source_identity': source,
                                 'resident_cost': dict(resident_cost or {}),
                                 'instruction_bytes': size, 'fixed_instruction_bytes': fixed_size, 'instruction_bytes_unmeasured_reason': missing_bytes})
        totals.update(counts)
        shim_totals.update(shim)
    # Report dropped stages, even if both sides drop the same stage and
    # would otherwise appear constant. Extra actions still count above.
    required = {
        'dense-fwd': ['adam', *(['conv3x3w'] * 3)], 'dense-dx': ['adam', *(['conv3x3w'] * 3)],
        'dense-dw': ['conv3x3w_dw'], 'fold': ['conv3x3w'], 'fold-inverse': ['conv3x3w'], 'fold-stride': ['conv3x3w'], 'mean': ['float_mean'],
        'float-mse': ['float_reduce'], 'bf16-mse': ['float_reduce'], 'bf16-mse-stride': ['float_reduce'], 'float-elementwise': ['float_reduce'],
        'float-ce': ['float_ce_log'], 'adaptive': ['adaptive_sweep'], 'adaptive-float': ['adaptive_sweep'],
        'adaptive-wide': ['adaptive_sweep'], 'adaptive-float-wide': ['adaptive_sweep'],
        'conv-dw': ['conv3x3w_dw'], 'conv-bias': ['conv3x3w_dw'], 'conv-bias-control': ['conv3x3w_dw'],
        'conv-bias-co128': ['conv3x3w_dw'], 'conv-bias-co128-control': ['conv3x3w_dw'], 'conv-bias-frozen': ['float_loss'], 'conv-bias-compact': ['float_loss'],
        'state-ingress': ['adam'],
        'norm': ['float_reduce'], 'bf16-add': ['float_loss'], 'ce': ['float_ce_log'],
        'copy': ['copy'], 'copy-irregular': ['halfword_copy'],
        'copy-narrow': ['halfword_copy'], 'copy-strided': ['halfword_copy'],
        'copy-raster': ['halfword_copy'], 'copy-cat-plane': ['halfword_copy'],
        'copy-cat': ['copy'], 'copy-permute': ['copy'], 'copy-separated': ['halfword_copy'],
        'copy-nchw': ['halfword_copy'], 'copy-rank5': ['halfword_copy'],
        'copy-odd-cat': ['halfword_copy']*5, 'copy-virtual-odd-cat': ['halfword_copy']*5,
    }.get(mode, ['conv3x3w'] if mode.startswith('window-') else [])
    for family, n in (Counter(required) - Counter(families)).items():
        sample['issues'].append(f'missing {n} {family} action(s) in native recipe')
    sample['operations'] = dict(totals)
    sample['shim_commands'] = dict(shim_totals)
    if not sample['issues'] and all(s['instruction_bytes'] is not None for s in sample['stages']):
        sample['instruction_bytes'] = sum(s['instruction_bytes'] for s in sample['stages'])
    return sample


def growth(small, large):
    delta = {}
    if large.get('actions',0) > small.get('actions',0):
        delta['actions'] = large['actions'] - small['actions']
    a, b = small.get('instruction_bytes'), large.get('instruction_bytes')
    if a is not None and b is not None and b > a:
        delta['instruction_bytes'] = b - a
    for metric in ('operations', 'shim_commands'):
        delta.update({f'{metric}/{key}': count for key, count in
                      (Counter(large[metric]) - Counter(small[metric])).items()})
    return delta


# Reasons are evidence/diagnostic context, not allowances. The report does
# not treat the existing implementation's wave choices as hardware mandates.
SPLIT_CONTEXT = {
    'dense-fwd-k': 'dense_sample_stream.py: compact ingress/egress waves split the row/channel geometry at the frame and DMA limits',
    'dense-fwd-batch': 'Check contraction group iteration separately from the sample transport.',
    'dense-fwd-wide': 'Check the contraction input-ring queue separately from weight pack and sample transport.',
    'dense-dx': 'dense_weight_pack.py: transpose transport splits tasks at the shim 64-iteration / 20-bit word stride bounds; dense_sample_stream.py also splits compact transport',
    'dense-cold-state': 'dense_state_ingress.py: cold parameter transport waves are bounded by the ingress worker frame and DMA access geometry',
    'dense-dw': 'dw_flat_output.py: separate first ci pass for bias, then dY replays over remaining ci passes; MapSchedule bounds iteration by the input ring queue and each column feeds only its remaining passes',
    'dense-fold': 'dense_sample_fold.py: 64 shim iterations per wave; sample padding uses separate zero-fill waves',
    'copy-narrow': 'Up to two single-word edge passes plus ceil(aligned_lanes/2044) bulk passes; each admits 64 row iterations per BD. The worker merges each edge with the stamped predecessor, without a temporary plane.',
    'copy-strided': 'One strided transport phase per 1023-word wrap segment or partial edge word, with ceil(rows/64) epochs per phase and word stride below 2^20.',
    'copy-raster': 'For F complete 32-row frames, ceil(F/256) payload epochs (255 task repeats), plus at most one short frame and separately zeroed padding epochs.',
    'copy-cat': 'An aligned N-band compact cat uses ceil(N/8) argument-region groups (signed 32-bit offsets, 256 MiB regions) and ceil(rows/floor(256MiB/pitch)) windows per group. The paired mover chains legal ND taps within each group.',
    'copy-permute': 'A common contiguous BF16 word axis permits one ND tap per operand inside 1023 words per dimension, a word stride below 2^20 and the 128 KiB memory frame. Non-word-preserving permutations are not measured here.',
    'copy-odd-cat': 'With an even output pitch, at most two bulk parity streams per input plus at most one seam stream per adjacent pair. Each word at a seam reads two input BOs, not the output. Per-stream epochs obey the halfword ND limits.',
    'copy-nchw': 'One stream per 128-channel plane; disjoint interior, odd-channel pad, channel holes, four borders, and tail. Each affine parity box uses 1–3 shim BDs and one payload await plus one barrier await per column. Box limits: 1023/axis, 64 shim iterations, 20-bit word stride, 4×256 tile-frame queue capacity.',
    'copy-rank5': 'Four parity/fixed-axis boxes per ceil(B/64): batch occupies the shim iteration axis and each batch iteration uses 3*2 internal frames. Per-box limit is min(64, floor(1024/6)) batches; 64 is binding.',
    'copy-virtual-odd-cat': 'An odd row pitch uses two destination parity classes; each class has at most one bulk descriptor and one seam descriptor per input band, plus one optional final spare-halfword descriptor. A seam may join adjacent rows and different BOs.',
    'copy-separated': 'ceil(destination_words_per_row/1023) times the sum of ceil(rows_per_source_parity/64) epochs. Each epoch has two MM2S aligned source BDs and one S2MM payload BD, plus worker barrier.',
    'copy-cat-plane': 'Runs split on lane-owner changes, so each box reads at most two BOs. Full samples are one affine batch axis per run, with explicit leading/trailing sample clips and halo/tail spans; the 1023 dimension, 64 iteration and 1024 frame caps bound each resident box.',
    'copy-irregular': 'One sparse-MM2S, predecessor-MM2S and payload-S2MM per envelope wave. Frame rows ≤ floor(slot_bytes/(4*pitch)), at most 64 shim iterations; one optional short tail wave.',
}


def ce_sweep_cost(rows, row_bytes, frame_bytes, repeat):
    from math import ceil

    slots, columns, cores_per_column = 2, 8, 4
    cores = columns*cores_per_column
    slab = max(1,slots*repeat*frame_bytes//row_bytes)
    counts = Counter()
    for first in range(0,rows,slab):
        n=min(slab,rows-first)
        full,tail=divmod(n*row_bytes,frame_bytes)
        standing=full>slots*repeat
        pairs,odd=divmod(full,slots)
        rest=odd+bool(tail)
        waves=ceil(pairs/repeat) if standing else 1
        for phase in range(3):
            feeds=phase!=0
            payload=phase==2
            # All workers complete every dispatch, even those that only
            # consume broadcast credits. Each column gathers four markers.
            core_tasks=cores
            mem_tasks=cores+columns
            shim_in=waves+bool(standing and rest)
            shim_out=columns+(shim_in if payload else 1)
            bds=3*cores  # worker marker core, memory ingress, memory gather
            locks=6*cores
            writes=columns+cores+2*cores_per_column+2+cores
            awaits=columns+(shim_in if payload else 1+(shim_in if standing else 0))

            # Six payload/status routes (2 core, 4 memory), plus the
            # independent stats broadcast (one route per core, two in memory).
            def finite(nslots):
                p,t=divmod(nslots,slots)
                return bool(p)+bool(t), slots*bool(p)+t
            wire_chains,wire_bds=finite(full) if not standing and not tail else (bool(pairs)+bool(rest), slots*bool(pairs)+rest)
            stat_chains,stat_bds=finite(n)
            if payload:
                core_tasks+=2*wire_chains
                mem_tasks+=4*wire_chains
                bds+=6*wire_bds
                locks+=12*wire_bds
            else:
                core_tasks+=wire_chains+stat_chains
                mem_tasks+=2*(wire_chains+stat_chains)
                bds+=3*(wire_bds+stat_bds)
                locks+=6*(wire_bds+stat_bds)
            if feeds:
                core_tasks+=cores*stat_chains
                mem_tasks+=2*stat_chains
                bds+=(cores+2)*stat_bds
                locks+=2*(cores+2)*stat_bds
                shim_in+=1
                writes+=cores-1
            tasks=core_tasks+mem_tasks+shim_in+shim_out
            bds+=shim_in+shim_out
            # Standing local rings are queue writes, including the core
            # queues; they are not counted as finite task starts.
            rings=(6 if payload else 3) if standing else 0
            counts.update({f'operations/{key}': value for key,value in (
                ('aiex.npu.write32',writes+mem_tasks+rings*waves-rings//3*2),
                ('aiex.npu.rtp_write',cores*(1+23)),
                ('aiex.dma_configure_task',tasks), ('aie.dma_bd',bds),
                ('aie.use_lock',locks), ('aie.next_bd',bds-tasks), ('aie.end',tasks),
                ('aiex.dma_start_task',core_tasks+shim_in+shim_out-rings//3),
                ('aiex.dma_await_task',awaits), ('aiex.dma_free_task',tasks))})
            counts.update({f'shim_commands/{key}':value for key,value in (
                ('MM2S_bds',shim_in), ('MM2S_starts',shim_in),
                ('S2MM_bds',shim_out), ('S2MM_starts',shim_out))})
    return counts


def blocked_mse_cost(shape, block_stride, shim_stride, shim_bds, feed_slots):
    b,c,h,w=shape
    blocks=(c+127)//128
    plane=h*w
    slots=b*((plane+1)//2)*blocks
    paired=(slots-1)//2*2
    tail=slots-paired
    budget=shim_bds-1  # reduction output stays live

    def descriptors(first,count):
        lhs=rhs=0
        while count:
            pair,block=divmod(first,blocks)
            pixel=2*(pair%((plane+1)//2))
            contiguous=pixel%w+1<w or pixel+1==plane
            n=min(count,blocks-block) if contiguous and block_stride<shim_stride else 1
            lhs+=1 if contiguous else 2  # halo between rows
            for k in range(block,block+n):
                live=min(128,c-128*k)
                planar=live if plane*(1+plane%2)>=shim_stride else min(live,1+plane%2)
                rhs+=2*(planar+(live<128))  # two pixels, optional masked pad
            first+=n
            count-=n
        return lhs,rhs

    first=waves=bds=0
    while first<paired:
        n=2
        while n+2<=min(feed_slots,paired-first) and sum(descriptors(first,n+2))<=budget:
            n+=2
        bds+=sum(descriptors(first,n))
        first+=n
        waves+=1
    # The tail slots are configured separately, with no cross-slot coalescing.
    bds+=sum(sum(descriptors(i,1)) for i in range(paired,slots))
    reads=2*(waves+1)
    return Counter({'operations/aiex.npu.write32':4*waves,
                    'operations/aiex.dma_configure_task':reads, 'operations/aie.dma_bd':bds+6*tail,
                    'operations/aie.use_lock':12*tail, 'operations/aie.next_bd':bds-reads+6*(tail-1),
                    'operations/aie.end':reads, 'operations/aiex.dma_start_task':reads,
                    'operations/aiex.dma_free_task':reads, 'operations/aiex.dma_await_task':2*waves,
                    'shim_commands/MM2S_bds':bds, 'shim_commands/MM2S_starts':reads})


def counted_ring_cost(shape, mode):
    """Variable command counts only; worker-marker and descriptor templates are fixed."""
    from math import prod

    def ceil(n,d): return (n+d-1)//d
    b,c,h,w = shape
    queue_repeat, queue_entries, shim_iterations = 256, 4, 64
    l1_bytes = 64 * 1024
    adaptive = mode in ('adaptive','adaptive-float','adaptive-wide','adaptive-float-wide')
    planar = mode in ('adaptive-float','adaptive-float-wide')
    lanes = 1 if planar else 64 if c<=64 else 128
    if adaptive and mode in ('adaptive','adaptive-float') and h*w<=queue_entries*queue_repeat and (planar or c<=lanes):
        hw=h*w
        planes=b*c if planar else b
        wave=queue_entries*queue_repeat//hw
        if not planar:
            wave=min(wave,shim_iterations)
        groups=[min(wave,planes-i) for i in range(0,planes,wave)]
        templates=len(set(groups));replays=len(groups)-templates
        ring_writes=3*sum(ceil(n*hw,256)+ceil(n,256) for n in groups)
        # One template per distinct wave geometry, replayed with an address
        # patch plus a queue push only; a sync fences each wave, no awaits.
        return Counter({'operations/aiex.npu.write32':ring_writes+2*replays,
                        'operations/aiex.npu.sync':len(groups),
                        'operations/aiex.npu.address_patch':2*replays,
                        'operations/aiex.dma_configure_task':2*templates,'operations/aie.dma_bd':2*templates,
                        'operations/aie.end':2*templates,'operations/aiex.dma_start_task':2*templates,
                        'operations/aiex.dma_free_task':2*templates,
                        'shim_commands/MM2S_bds':templates,'shim_commands/S2MM_bds':templates,
                        'shim_commands/MM2S_starts':len(groups),'shim_commands/S2MM_starts':len(groups)})
    elif adaptive:
        # Half of L1 is budgeted for carry (three FP32 rows with power-of-two
        # capacity); the other half is available for transport and control.
        carry_values=1 << ((l1_bytes//2//(3*4)).bit_length()-1)
        # The first output slice waits for all H rows; later slices only drain.
        dw=ceil(w,2) if mode.endswith('-wide') else 1
        strip=carry_values//lanes
        channel_planes=ceil(c,lanes)
        planes=b*channel_planes
        sample_cap=min(shim_iterations,queue_entries*queue_repeat//(channel_planes*max(h*w,dw)))
        if (dw<=strip and not planar and c>lanes and c%lanes==0 and sample_cap and
                max(channel_planes,h,max(w,dw)*lanes//2)<=1023):
            batches=[min(sample_cap,b-i) for i in range(0,b,sample_cap)]
            templates=len(set(batches));replays=len(batches)-templates
            grants=3*sum(ceil(n*channel_planes*h*w,queue_repeat)+ceil(n*channel_planes*dw,queue_repeat) for n in batches)
            return Counter({'operations/aiex.npu.write32':grants+2*replays,
                            'operations/aiex.npu.sync':len(batches),
                            'operations/aiex.npu.address_patch':2*replays,
                            'operations/aiex.dma_configure_task':2*templates,'operations/aie.dma_bd':2*templates,
                            'operations/aie.end':2*templates,'operations/aiex.dma_start_task':2*templates,
                            'operations/aiex.dma_free_task':2*templates,
                            'shim_commands/MM2S_bds':templates,'shim_commands/S2MM_bds':templates,
                            'shim_commands/MM2S_starts':len(batches),'shim_commands/S2MM_starts':len(batches)})
        if dw<=strip and max(h*w,dw)<=queue_repeat and (w+2)*lanes*2<4*(1<<20):
            cap=min(16//2,queue_entries*queue_repeat//max(h*w,dw))
            groups=[min(cap,planes-i) for i in range(0,planes,cap)]
            templates=len(set(groups))
            replays=len(groups)-templates
            grants=3*sum(ceil(n*h*w,queue_repeat)+ceil(n*dw,queue_repeat) for n in groups)
            bds=sum(set(groups))
            return Counter({'operations/aiex.npu.write32':grants+2*replays,
                            'operations/aiex.npu.sync':len(groups),
                            'operations/aiex.npu.address_patch':2*cap*replays,
                            'operations/aiex.dma_configure_task':2*templates,'operations/aie.dma_bd':2*bds,
                            'operations/aie.next_bd':2*(bds-templates),
                            'operations/aie.end':2*templates,'operations/aiex.dma_start_task':2*templates,
                            'operations/aiex.dma_free_task':2*templates,
                            'shim_commands/MM2S_bds':bds,'shim_commands/S2MM_bds':bds,
                            'shim_commands/MM2S_starts':len(groups),'shim_commands/S2MM_starts':len(groups)})
        read_shapes,write_shapes=[],[]
        for x0 in range(0,dw,strip):
            width=min(strip,dw-x0)
            source_w=ceil((x0+width)*w,dw)-x0*w//dw
            for first in range(0,h*source_w,queue_repeat):
                n=min(queue_repeat,h*source_w-first)
                head=min(n,source_w-first%source_w) if first%source_w else 0
                rows,tail=divmod(n-head,source_w)
                body=(rows,source_w) if rows and not (planar and source_w==w) else rows*source_w
                read_shapes.append(tuple(x for x in (head,body,tail) if x))
            write_shapes.extend((min(queue_repeat,width-i),) for i in range(0,width,queue_repeat))
        from itertools import groupby
        counts=Counter()
        for direction,shapes in (('MM2S',read_shapes),('S2MM',write_shapes)):
            waves=planes*len(shapes)
            groups=[(signature,len(list(group))) for signature,group in groupby(shapes*planes)]
            templates=len(groups)
            bds=sum(len(signature) for signature,_ in groups)
            patches=sum(len(signature)*(n-1) for signature,n in groups)
            counts.update({'operations/aiex.npu.write32':3*waves+waves-templates,
                           'operations/aiex.npu.sync':waves,'operations/aiex.npu.address_patch':patches,
                           'operations/aiex.dma_configure_task':templates,'operations/aie.dma_bd':bds,
                           'operations/aie.next_bd':bds-templates,'operations/aie.end':templates,
                           'operations/aiex.dma_start_task':templates,'operations/aiex.dma_free_task':templates,
                           f'shim_commands/{direction}_bds':bds,f'shim_commands/{direction}_starts':waves})
        return counts
    elif mode=='float-ce':
        # Budget half of L1 for three ping-pong payloads. The remaining
        # half accommodates other stage storage, worker state and stack.
        frame_bytes=1 << ((l1_bytes//2//(3*2)).bit_length()-1)
        per=frame_bytes//(4*c)
        if not per:
            return ce_sweep_cost(b*h*w,4*c,frame_bytes,queue_repeat)
        full,tail=divmod(b*h*w,per)
        pairs,odd=divmod(full,2)
        tail_slots=odd+int(bool(tail))
        standing=pairs>256
        runs=ceil(pairs,1024)+int(bool(tail_slots)) if standing else 1
        finite=int(bool(tail_slots))+int(bool(pairs) and not standing)
        configs=int(bool(pairs))+int(bool(tail_slots))
        local_bds=9*(2*int(bool(pairs))+tail_slots)
        tasks=7*configs+3*runs
        ring_writes=(7*ceil(pairs,256) if standing else 0)+5*finite
        return Counter({'operations/aiex.npu.write32':ring_writes,
                        'operations/aiex.dma_configure_task':tasks, 'operations/aie.dma_bd':local_bds+3*runs,
                        'operations/aie.use_lock':2*local_bds, 'operations/aie.next_bd':local_bds-7*configs,
                        'operations/aie.end':tasks, 'operations/aiex.dma_start_task':2*finite+3*runs,
                        'operations/aiex.dma_free_task':tasks, 'operations/aiex.dma_await_task':runs,
                        'shim_commands/MM2S_bds':2*runs, 'shim_commands/MM2S_starts':2*runs,
                        'shim_commands/S2MM_bds':runs, 'shim_commands/S2MM_starts':runs})
    elif mode in ('bf16-mse','bf16-mse-stride'):
        # One shim template replayed per feed (address patch plus queue
        # push only); distinct feed geometries take their own template.
        # Same-geometry waves replay; the kernel still loops rows in
        # hardware (RTP counts unchanged). Growth is replay-only plus new
        # template geometries, never per-feed unrolling.
        from _zoo_rows import reduce_replay_cost
        return reduce_replay_cost(mode, shape)
    elif mode == 'float-mse':
        # Same replayed-feed structure as the rows path (FloatMean kind).
        from _zoo_rows import reduce_replay_cost
        return reduce_replay_cost(mode, shape)
    elif mode == 'float-elementwise':
        # Abs map path keeps fixed launches; only the standing rings
        # re-queue per feed. Unchanged by the non-map replay fold.
        full,_=divmod(prod(shape)-1,256)
        paired=full//2*2
        groups=[]
        while paired:
            todo=min(2048,paired);groups.append(todo);paired-=todo
        ring_writes=6*sum(ceil(n,512) for n in groups)
        writes=len(groups)
        reads=len(groups)
        waits=writes
    else:return None
    tasks=reads+writes
    return Counter({'operations/aiex.npu.write32':ring_writes,
                    'operations/aiex.dma_configure_task':tasks, 'operations/aie.dma_bd':tasks,
                    'operations/aie.end':tasks, 'operations/aiex.dma_start_task':tasks,
                    'operations/aiex.dma_free_task':tasks, 'operations/aiex.dma_await_task':waits,
                    'shim_commands/MM2S_bds':reads, 'shim_commands/MM2S_starts':reads,
                    'shim_commands/S2MM_bds':writes, 'shim_commands/S2MM_starts':writes})


# Match *all* positive growth, not merely the shim subset. Any additional
# kind, image byte growth without independent evidence, or action fails.
COUNTED_LIMITS={
    'bf16-mse': 'one shim template replayed per feed (address patch plus queue push); ≤256 paired traversals',
    'bf16-mse-odd': 'one shim template replayed per feed; aligned planar parity groups',
    'bf16-mse-blocked': 'one shim template replayed per feed; whole-block-pair feeds share one template',
    'bf16-mse-stride': '20-bit block stride exceeded: one raster template replayed per feed',
    'bf16-mse-planar-stride': '20-bit planar stride exceeded: one raster template replayed per feed',
    'float-ce': 'L1-budgeted row frames; 2 slots × 256 repeats × 4 queue entries',
    'float-ce-wide': 'Three sweeps of whole-row slabs sized by two L1-budgeted frames × 256 repeats',
    'float-mse': 'one shim template replayed per feed (address patch plus queue push); 2 slots × 256 repeats',
    'float-elementwise': '2 slots × 256 repeats × 4 queue entries',
    'adaptive-wide': '2048 carry values / lanes; 256-pixel affine slices',
    'adaptive-float-wide': '2048 carry values / lanes; 256-pixel affine slices',
    'adaptive': '256 pixels × 4 queue entries; 64 shim iterations',
    'adaptive-multiplane': 'L1-budgeted carry strip per C128 plane; 256 pixels per queue entry',
    'adaptive-float': '256 pixels × 4 queue entries',
}


def dense_limit_evidence(probe):
    """Check absolute shim counts, rather than accepting a convenient delta."""
    import re
    from _dense_pack_cost import expected_pack, FORMULA
    from _dense_adam_fused_cost import expected_fused_shim, FORMULA as FUSED_FORMULA
    from _dense_sample_cost import compact_sample_cost

    def full_evidence(stage, counts, formula):
        observed = {f'{group}/{op}': n for group in ('operations','shim_commands')
                    for op,n in stage[group].items() if n}
        return {'key':stage['key'],'formula':formula,'expected':dict(counts),'observed':observed,
                'result':'bounded: '+formula if observed==counts else 'VIOLATION: formula mismatch',
                'full_command_model':True}

    evidence=[]
    for stage in probe['stages']:
        key=stage['key']
        dense=re.fullmatch(r'dense_b(\d+)_k(\d+)_n(\d+)_j([01])',key)
        fused = expected_fused_shim(key)
        if fused is not None:
            observed = {k:v for k,v in stage['shim_commands'].items() if v}
            evidence.append({'key':key,'formula':FUSED_FORMULA,'expected':fused,'observed':observed,
                             'result':'bounded: '+FUSED_FORMULA if observed==fused else 'VIOLATION: formula mismatch'})
            continue
        pack = expected_pack(key)
        if pack is not None:
            evidence.append(full_evidence(stage,pack,FORMULA))
            continue
        mover = compact_sample_cost(key)
        if mover is not None:
            evidence.append(full_evidence(stage,mover,
                'compact sample: ≤1023 rows per parity BD, word-aligned bridges, '
                '16 KiB shared slot; one BD bank per exact shape, raw data-drain syncs and ≤256 ring repeats per entry'))
            continue
        if dense:
            batch,k,blocks,bias=map(int,dense.groups())
            group = 32*4*8
            max_panel = ((1 << 20)-1)//(group*64)
            groups=(batch+group-1)//group
            # One of four queue entries can still own the lagging tail.
            # Three new entries × 256 passes × two MAC frames/pass.
            per_feed=((4-1)*256*2)//(k+bias)
            if k+bias>1023:
                intervals=[min(64,blocks-i) for i in range(0,blocks,64)] if groups==1 else [1]*(groups*blocks)
                sink_frames=intervals
                feeds_per_tile=[min(2*256,k+bias-i) for i in range(0,k+bias,2*256)]
                x_frames=[max(0,min(n,k-i*2*256)) for i,n in enumerate(feeds_per_tile)]*groups*blocks
                b_frames=feeds_per_tile*groups*blocks
                formula='counted reduction exceeds 1023; two 256-pass input credits per segment, with separate lag and tail entries'
            elif groups == 1:
                intervals=[min(64,blocks-i) for i in range(0,blocks,64)]
                sinks=len(intervals)
                feed_frames=[min(per_feed,n-i) for n in intervals for i in range(0,n,per_feed)]
                sink_frames=intervals
                feeds=len(feed_frames)
                formula='Σ over ≤64-block sinks ceil(blocks/floor(((4−1) × 256 × 2)/(K+bias)))'
            else:
                panel=min(max_panel,groups)
                per_sink=min(64,per_feed)
                sink_frames=[min(per_sink,min(panel,groups-i)-j) for i in range(0,groups,panel)
                             for j in range(0,min(panel,groups-i),per_sink)] * blocks
                feed_frames=sink_frames
                sinks=feeds=len(sink_frames)
                formula='blocks × Σ over physical group panels ceil(groups/min(64,floor(((4−1) × 256 × 2)/(K+bias))))'
            if k+bias<=1023:
                x_frames=[k*n for n in feed_frames]
                b_frames=[(k+bias)*n for n in feed_frames]
            sinks=len(sink_frames)
            reads=8*sum(n>0 for n in x_frames)+len(b_frames)
            # Only nonterminal feeds get MM2S tokens. Equal successive
            # nonterminal shapes reuse the bank. A short final feed (even
            # with the same length) is configured without those tokens.
            refill_feeds=syncs=patches=0
            cursor=0
            for tiles in sink_frames:
                length=(k+bias+511)//512 if k+bias>1023 else (tiles+per_feed-1)//per_feed
                pairs=list(zip(x_frames[cursor:cursor+length],b_frames[cursor:cursor+length]))
                previous=None
                for x_count,b_count in pairs[:-1]:
                    ports=9 if x_count else 1
                    syncs+=ports
                    if previous==(x_count,b_count):
                        refill_feeds+=ports
                        # Block-only repeats retain X; split K advances X.
                        patches+=ports if k+bias>1023 else 1
                    previous=x_count,b_count
                cursor+=length
            read_bds=reads-refill_feeds
            writes=8*(sinks+1)  # C plus fixed worker markers
            formula=f'{formula}; MM2S = 8 × X feeds + B feeds; S2MM = 8 × (sink intervals + 1)'
            if dense:
                # Full depth-two A/B slot rings; C has depth one. Their
                # queue grants count cumulative passes (including an odd
                # frame carried into the next feed), in entries of ≤256.
                def grants(frames, depth):
                    limit,tail=divmod(sum(frames),depth)
                    total = entries = previous = 0
                    for size in frames:
                        total+=size
                        needed=min(limit,(total+depth-1)//depth)
                        entries+=(needed-previous+255)//256
                        previous=needed
                    return entries+int(bool(tail))

                nx,nb=sum(x_frames),sum(b_frames)
                tasks=80+48*(bool(nx//2)+bool(nx%2))+34*(bool(nb//2)+bool(nb%2))+72+read_bds+8*sinks
                bds=104+72*(2*bool(nx//2)+nx%2)+34*(2*bool(nb//2)+nb%2)+128+read_bds+8*sinks
                cost=Counter({
                    'operations/aiex.npu.write32':249+48*grants(x_frames,2)
                        +34*grants(b_frames,2)+72*grants(sink_frames,1)+refill_feeds,
                    'operations/aiex.npu.address_patch':patches,
                    'operations/aiex.npu.sync':syncs,
                    'operations/aiex.npu.rtp_write':224,
                    'operations/aiex.dma_configure_task':tasks,
                    'operations/aie.dma_bd':bds,
                    'operations/aie.end':tasks,
                    'operations/aie.use_lock':448+144*(2*bool(nx//2)+nx%2)+68*(2*bool(nb//2)+nb%2),
                    'operations/aie.next_bd':bds-tasks,
                    'operations/aiex.dma_start_task':40+read_bds+8*sinks,
                    'operations/aiex.dma_await_task':writes,
                    'operations/aiex.dma_free_task':tasks,
                    'shim_commands/MM2S_bds':read_bds,'shim_commands/MM2S_starts':reads,
                    'shim_commands/S2MM_bds':writes,'shim_commands/S2MM_starts':writes})
                evidence.append(full_evidence(stage,+cost,formula+'; nonterminal feeds raw-sync and replay matching BD shapes'))
                continue
        elif key.startswith('fold_worker_'):
            from dense_sample_order import GROUP, panel_groups
            fields=tuple(map(int,key.removeprefix('fold_worker_').split('_')))
            (batch,_,_,_,_,_,sample_stride,_,_,_,_,inverse,_,) = fields[:13]
            groups=(batch+GROUP-1)//GROUP
            panel=panel_groups(groups)
            # Whole-panel waves of at most 64 shim iterations, or single
            # iterations when the sample stride exceeds the 20-bit word field.
            limit=64 if sample_stride < (1<<21) else 1
            waves=[]
            for g in range(0,groups,panel):
                valid=min(panel*GROUP,batch-g*GROUP)
                r=0
                while r<valid:
                    n=min(limit,valid-r)
                    waves.append((n,False));r+=n
                if not inverse:
                    r=valid
                    while r<panel*GROUP:
                        n=min(64,panel*GROUP-r)
                        waves.append((n,True));r+=n
            # One template per distinct (count, zero) geometry; same-count
            # waves replay with an address patch plus a queue push only.
            phases={}
            for count,zero in waves:
                phases.setdefault((count,zero),0)
                phases[(count,zero)]+=1
            tasks=bd=locks=starts=mem_pushes=replays=patches=syncs=mm2s_waves=0
            live=0
            for (count,zero),n in phases.items():
                t=8 if not zero else 4
                tasks+=t;bd+=t;locks+=12 if not zero else 6;starts+=4 if not zero else 2
                mem_pushes+=4 if not zero else 2  # first-launch memtile queues
                replays+=n-1;patches+=(2 if not zero else 1)*(n-1);syncs+=n
                mem_pushes+=t*(n-1)  # every replay pushes every task
                if not zero:
                    live+=1;mm2s_waves+=n
            np=len(phases)
            total_waves=sum(phases.values())
            cost=Counter({k: v for k, v in {
                'operations/aiex.npu.write32':40+97*np+mem_pushes+40*np,
                'operations/aiex.npu.rtp_write':32+41*np,
                'operations/aiex.npu.sync':syncs,
                'operations/aiex.npu.address_patch':patches,
                'operations/aiex.dma_configure_task':tasks+80*np,
                'operations/aie.dma_bd':bd+104*np,
                'operations/aie.end':tasks+80*np,
                'operations/aie.use_lock':locks+192*np,
                'operations/aiex.dma_start_task':starts+40*np,
                'operations/aiex.dma_await_task':8*np,
                'operations/aiex.dma_free_task':tasks+80*np,
                'operations/aie.next_bd':24*np,
                'shim_commands/MM2S_bds':live,
                'shim_commands/MM2S_starts':mm2s_waves,
                'shim_commands/S2MM_bds':np+8*np,
                'shim_commands/S2MM_starts':total_waves+8*np}.items() if v})
            evidence.append(full_evidence(stage,cost,'per panel: whole-panel waves of at most 64 shim iterations (or 1 past the 20-bit stride); one template per (count, zero) geometry replayed with address patch + push; nine S2MM BDs (drain + completion) and one MM2S BD per live phase'))
            continue
        else:
            continue
    return evidence


def window_command_model(mode, dims):
    """Absolute shim and fence counts for the fixtures."""
    b, c, h, w = dims
    assert w == h == 64
    div = lambda x, y: (x + y - 1) // y
    pixels = b * (h + 2) * (w + 2)
    g = div(pixels, 2048)
    if mode == 'conv-dw':
        # Twelve source tasks per wave; 16 two-slot repeats per group,
        # 256 repeats per entry, four entries initially and three thereafter.
        assert c == 128
        reads = 12 * (1 + div(max(0, g - 64), 48))
        writes, awaits, bds, out_bds, syncs = 14, 14, reads, 14, reads
        formula = '12 × (1 + ceil(max(0,G−64)/48)) source BDs/starts/raw syncs; 14 terminal drains/awaits'
    else:
        def templates(n, prefix=False):
            # Adjacent full waves share their BD shapes; a singleton tail
            # changes the iteration geometry. A one-time B preload rides its
            # own resident wave, so it no longer splits the first wave's bank.
            full, tail = divmod(n, 64)
            return int(bool(full)) + int(bool(tail)) + int(prefix and full > 1)

        awaits = 8  # only the stage completion markers use compiler awaits
        assert c == {'window-pool-k128': 128, 'window-epilogue-k2': 128,
                     'window-epilogue-k3': 192, 'window-epilogue-k4': 256,
                     'window-epilogue-k8': 512}.get(mode, 64)
        if mode == 'window-sum':
            g = div(pixels, 4096)
            waves = div(g, 64)
            reads, bds = 16*waves, 16*templates(g)
            syncs = 8*waves
            writes, out_bds = syncs + 8, 8*(templates(g) + 1)
            formula = 'ceil(G/64) waves (six-bit shim iteration and 4×256 core ring repeats at 16 repeats/group); sixteen sources, eight drains per wave; eight completion markers'
        elif mode in ('window-pool', 'window-pool-k128'):
            compact = b * (h//2+2) * (w//2+2)
            suffix = max(1, div(div(compact,4096)*4096 + 198 - compact, 2048))
            chunks = c//64
            waves = chunks*(div(h//2+2, 32)*div(b,64) + div(suffix,64))
            # Every channel plane has separate top/bottom bands and a zero
            # suffix. The one-time B per K64 plane rides its own resident
            # wave, so all sample chunks of one band share one bank and only
            # band-length geometries (full 32-row bands plus a short last
            # band) and the suffix configure.
            bank = chunks*((1 + int((h//2+2) % 32 > 0))*templates(b) + templates(suffix))
            # Every K64 plane still starts its B read, but only one resident
            # B template exists: later planes replay it with an address patch.
            reads, bds = 8*waves + chunks, 8*bank + 1
            syncs = 8*waves
            writes, out_bds = syncs + 8, 8*(bank + 1)
            formula = '32-row compact bands × ceil(B/64) plus ceil(device-zero suffix groups/64); eight slab reads and eight compact drains per wave; one B per K64 plane and eight completion drains'
        elif mode == 'window-coef':
            reads, bds, writes, out_bds, syncs = 9, 33, 16, 22, 8
            formula = '8 four-BD inputs + one B; eight coefficient drains with six extra BDs; eight worker markers'
        elif mode in ('window-fwd', 'window-dx', 'window-prologue', 'window-stats'):
            waves = div(g, 64)
            stats = mode == 'window-stats'
            # Stats keeps its one-time geometry B inside the first numerical
            # wave: dx-class stats streams saturate the col0 MM2S ch1
            # four-entry queue, so the B-bearing first wave is one constant
            # extra template, bounded and fixed across shapes.
            bank = templates(g, prefix=stats)
            reads, bds = 9*waves + stats, 9*bank + stats
            syncs = 8*(waves + int(stats and g % 64 == 0))
            writes, out_bds = 8*(waves + 1 + stats), 8*(bank + 1 + stats)
            formula = 'ceil(G/64) waves: six-bit shim iteration and 4×256 core ring repeats at 16 repeats/group; nine inputs and eight outputs per wave; stats prefix/suffix and eight completion markers'
        else:
            assert mode.startswith('window-epilogue')
            if mode == 'window-epilogue-narrow':
                g = div(g, 2)
            waves = div(g, 64)
            bank = templates(g)
            reads, bds = 1 + 16*waves, 1 + 16*bank
            writes, out_bds = 8*(waves + 2), 8*(bank + 2)
            syncs = 8*(waves + int(g % 64 == 0))
            formula = '64-group shim/core-ring bound; one resident B preload wave, sixteen A/Xe reads and eight C drains per wave; eight side drains and eight completion markers'
            if mode in ('window-epilogue-k4', 'window-epilogue-k8'):
                phases = div(c//64, 2)
                reads = phases + 8*(2*phases-1)*waves
                roles = min(phases, 3)
                bank = templates(g)
                bds = roles + (8 + 24 + 16*int(roles==3))*bank
                writes, out_bds = 8*(phases*waves + 2), 8*(roles*bank + 2)
                syncs = phases + 8*(phases*waves + 1)
                formula = ('P=ceil(K/2), W=ceil(G/64); P+8(2P−1)W MM2S starts, the final '
                           'carry/Xe chain uses two BDs, 8(PW+2) S2MM pushes; '
                           'one preload sync per phase and one raw sync per numerical/side drain; '
                           '2 × 524288 × G × (P−1) private carry bytes. Each phase uses 64-channel K chunks; '
                           'three chunks in a carry-reload phase need 149760 X + 248832 B + 65536 prior C '
                           '+ 65536 output C = 529664 bytes, above 512 KiB even without Xe')
            if mode == 'window-epilogue-k3':
                bank = templates(g)
                reads, bds = 16*waves, 17*bank
                out_bds = 8*(bank + 2)
                formula = ('ceil(G/64) waves; sixteen A/Xe starts, seventeen source BDs per wave '
                           '(eight independent column X ports on MM2S0, eight distinct Xe ports on MM2S1; '
                           'column 0 chains invariant B to Xe on the same start). Neither input shares '
                           'the other input’s shim channel or column route. Read G × 258048 B bytes, no C carry')
        formula += '; only full/tail BD geometries configure, one-time preloads ride their own resident wave, and same-geometry waves replay with address patches and queue pushes; eight worker marker awaits'
    return formula, {'shim_commands': {'MM2S_bds': bds, 'MM2S_starts': reads,
                                      'S2MM_bds': out_bds, 'S2MM_starts': writes},
                     'operations': {'aiex.dma_await_task': awaits, 'aiex.npu.sync': syncs}}


def window_conv_growth(mode, small, large):
    """Difference of command counts. Static worker setup and lock BDs cancel."""
    def counts(dims):
        b, _, h, w = dims
        sum_mode = mode == 'window-sum'
        dw = mode == 'conv-dw'
        epi = mode.startswith('window-epilogue')
        narrow = mode == 'window-epilogue-narrow'
        group = 4096 if sum_mode else 2048
        g = (b * (h+2) * (w+2) + group - 1) // group
        stats = int(mode == 'window-stats')
        if narrow:
            g = (g+1)//2
        per_group_b = {'window-dx': 1, 'window-prologue': 10, 'window-epilogue': 10,
                       'window-epilogue-k2': 19, 'window-epilogue-narrow': 19,
                       'window-epilogue-k3': 28}.get(mode, 9)
        b_current, total_b = 0, g * per_group_b + stats
        writes = 0
        first = 0
        while first < g:
            end = min(first + (48 if dw and first else 64), g)
            if dw:
                # Per column: four core input rings and three memtile
                # input/forward rings; 16 two-step repeats per group.
                writes += 6 * 7 * ((end-first+15)//16)
                first = end
                continue
            b_next = min((end*per_group_b + stats + 1)//2, total_b//2)
            b_entries = (b_next-b_current+255)//256 + int(end == g and total_b % 2)
            b_current = b_next
            # A: 2 memory tile + 4 core endpoints per column; C: 5 memory
            # tile endpoints per column, then 4 core part rings per column.
            nc = (end-first) + int(end == g)*(stats or epi)
            writes += (56 if sum_mode or epi else 48) + 40 + 32*((nc+15)//16)
            if epi:
                writes += 1 + 32*b_entries  # resident B sender plus the core receivers
            elif not sum_mode:
                writes += 34*b_entries
            first = end
        _, model = window_command_model(mode, dims)
        total = Counter({f'{k}/{op}': n for k, ops in model.items() for op,n in ops.items()})
        bds = total['shim_commands/MM2S_bds'] + total['shim_commands/S2MM_bds']
        full, tail = divmod(g, 64)
        tasks = bds - (int(bool(full)) + int(bool(tail)) if mode == 'window-epilogue-k3' else 0)
        for op in ('aiex.dma_configure_task','aie.end','aiex.dma_start_task','aiex.dma_free_task'):
            total[f'operations/{op}'] = tasks
        total['operations/aie.dma_bd'] = bds
        total['operations/aie.next_bd'] = bds-tasks
        # Each repeated full geometry after its first launch uses raw queue
        # pushes; its one-time B preload rides a separate resident wave, so
        # the first numerical wave shares the full bank. The stationary B
        # address in plain conv is never patched.
        full_refills = max(0, g//64 - 1)
        if mode in ('window-fwd', 'window-dx', 'window-prologue'):
            writes += 17*full_refills
            total['operations/aiex.npu.address_patch'] = 16*full_refills
        elif mode in ('window-epilogue', 'window-epilogue-k2', 'window-epilogue-k3',
                       'window-epilogue-narrow'):
            writes += 24*full_refills
            total['operations/aiex.npu.address_patch'] = 24*full_refills
        total['operations/aiex.npu.write32'] = writes
        if narrow and total_b % 2:
            # Odd B-object count needs a single-object tail on each core.
            for op in ('aiex.dma_configure_task','aie.dma_bd','aie.end','aiex.dma_free_task'):
                total[f'operations/{op}'] += 32
            total['operations/aie.use_lock'] += 64
        # Encoded instruction bytes from the same op counts, using the pinned
        # NPU2 serialized-transaction record sizes: 24 B per register/queue
        # write, 48 B per address patch, 16 B per completion sync. A
        # configured shim task (configure+BD+end+start+free records) costs
        # 120 B, or 148 B when its start issues a completion token; each
        # chained extra BD with its next_bd link adds 96 B inside the task;
        # a queue-pushed core parity-receive ring (configure+locked BD+end+
        # free) costs 68 B. Shape-constant setup bytes cancel in the pair.
        chains = total['operations/aie.next_bd']
        if dw:
            # Every dW shim task (sources and drains) issues a token per wave.
            task_bytes = 148*bds
        else:
            task_bytes = (120*(total['shim_commands/MM2S_bds'] - chains)
                         + 148*total['shim_commands/S2MM_bds'] + 96*chains)
        total['instruction_bytes'] = (24*total['operations/aiex.npu.write32']
            + 48*total.get('operations/aiex.npu.address_patch', 0)
            + 16*total['operations/aiex.npu.sync'] + task_bytes
            + 68*32*int(bool(narrow and total_b % 2)))
        return total
    return dict(counts(large) - counts(small))


def split_max_model(mode, dims):
    """Absolute variable parts of the split and max actions, for aligned fixtures."""
    b,c,h,w=dims
    block=min(128,max(64,c))
    div=lambda n,d:(n+d-1)//d
    per_batch=(h//2)*(w//2)*block//256
    # Four parity columns; 512 x 256-element frames per ring wave, and at
    # most eight whole batches at two BDs (input/output) per batch in the
    # 16-BD shim bank. These fixtures have no partial batch fragments.
    assert max(512,per_batch)%min(512,per_batch)==0
    span=min(512,8*per_batch)
    parity_waves=div(b*per_batch,span)
    tasks=4*parity_waves
    bds=4*max(b,div(b*per_batch,512))
    # Four chained A descriptors and a C per column plus B on column zero.
    # Column zero uses 6 of 16 BDs/group, hence two groups per terminal wave.
    g=div(b*(h//2+2)*(w//2+2),2048)
    waves=div(g,2)

    def command_model(reads,writes,rb,wb,awaits):
        return dict(MM2S_starts=reads,S2MM_starts=writes,MM2S_bds=rb,S2MM_bds=wb), awaits

    split=command_model(tasks,tasks+8,bds,bds+8,tasks+8)
    maxp=command_model(9*g,8*g+8,33*g,8*g+8,8*(waves+1))
    def variable(shim,awaits,ring_writes):
        # Constant standing-ring descriptors, startup, markers and RTPs
        # cancel in the pair; only tasks and wave queue writes grow.
        dmas=shim['MM2S_starts']+shim['S2MM_starts']
        bds=shim['MM2S_bds']+shim['S2MM_bds']
        return Counter({'operations/'+k:v for k,v in {
            'aiex.npu.write32':ring_writes, 'aiex.dma_configure_task':dmas,
            'aie.dma_bd':bds, 'aie.next_bd':bds-dmas, 'aie.end':dmas,
            'aiex.dma_start_task':dmas,'aiex.dma_free_task':dmas,
            'aiex.dma_await_task':awaits}.items()}) | Counter({'shim_commands/'+k:v for k,v in shim.items()})
    blocks,planes=div(c,block),c//64
    counts=Counter()
    for _ in range(blocks):
        counts.update(variable(*split,8*parity_waves))
    # The 3x3 variant has an odd B-object count per group. A final
    # half-full B ring needs a one-BD tail at 32 core and 2 memtile ends.
    b_tail=34 if mode=='split-max3' and g%2 else 0
    for _ in range(planes):
        counts.update(variable(*maxp,154*waves))
        for op in ('aiex.npu.write32','aiex.dma_configure_task','aie.dma_bd','aie.end','aiex.dma_free_task'):
            counts['operations/'+op]+=b_tail
        counts['operations/aie.use_lock']+=2*b_tail
    return [split]*blocks+[maxp]*planes,counts


def window_pool_counts(mode, dims):
    b, c, h, w = dims
    compact = b*(h//2+2)*(w//2+2)
    suffix = max(1, ((((compact+4095)//4096)*4096+198-compact)+2047)//2048)
    waves = ([min(64,b-lo) for lo in range(0,b,64)]*((h//2+33)//32)
             + [min(64,suffix-lo) for lo in range(0,suffix,64)])*(c//64)
    _, model = window_command_model(mode, dims)
    counts = Counter({f'{name}/{op}': n for name, cols in model.items() for op,n in cols.items()})
    # A slab receiver, four packet relays and 4/8 C relays per column;
    # each descriptor takes two locks. The three memtile tasks start by
    # queue writes, not by dma_start_task. Standing worker setup cancels.
    bank = (model['shim_commands']['S2MM_bds']-8)//8
    mem_bds = 8*(1+4+c//16)*bank
    mem_tasks = 24*bank
    shim_tasks = sum(model['shim_commands'][op] for op in ('MM2S_bds','S2MM_bds'))
    for op in ('aiex.dma_configure_task','aiex.dma_free_task','aie.end'):
        counts['operations/'+op] = shim_tasks+mem_tasks
    counts['operations/aie.dma_bd'] = shim_tasks+mem_bds
    counts['operations/aie.next_bd'] = mem_bds-mem_tasks
    counts['operations/aie.use_lock'] = 2*mem_bds
    counts['operations/aiex.dma_start_task'] = shim_tasks
    # Batch band replays change both the slab source and compact output;
    # the one-time B per K64 plane rides its own resident wave, so every
    # band's first sample chunk shares the band bank with its replays.
    # Zero-suffix replays keep the slab address invariant.
    band_replays = 2*max(0, b//64-1)*(c//64)
    suffix_replays = max(0, suffix//64-1)*(c//64)
    counts['operations/aiex.npu.write32'] = (sum(88+32*((n+15)//16) for n in waves)
        + 16*(band_replays+suffix_replays))
    counts['operations/aiex.npu.address_patch'] = 16*band_replays + 8*suffix_replays
    # Encoded bytes from the same op counts and the pinned transaction
    # record sizes. The band/suffix/B banks are identical across batch
    # at fixed band geometry (verified: fixed bytes are pair-equal), so
    # the configured shim and memtile template bytes cancel here and the
    # growth is exactly the route-minimum replay records.
    counts['instruction_bytes'] = (24*counts['operations/aiex.npu.write32']
        + 48*counts['operations/aiex.npu.address_patch']
        + 16*counts['operations/aiex.npu.sync']
        + 120*model['shim_commands']['MM2S_bds']
        + 148*model['shim_commands']['S2MM_bds'])
    return counts


def window_carry_growth(mode, small, large):
    def counts(shape):
        b, c, h, w = shape
        groups = (b*(h+2)*(w+2)+2047)//2048
        phases = (c//64+1)//2
        starts = (groups+63)//64
        _, model = window_command_model(mode, shape)
        total = Counter({f'{name}/{op}': n for name, ops in model.items() for op,n in ops.items()})
        full, tail = divmod(groups, 64)
        chains = 8*(int(bool(full)) + int(bool(tail)))
        bds = total['shim_commands/MM2S_bds'] + total['shim_commands/S2MM_bds']
        tasks = bds-chains
        for op in ('dma_configure_task', 'dma_start_task', 'dma_free_task'):
            total[f'operations/aiex.{op}'] = tasks
        total['operations/aie.end'] = tasks
        total['operations/aie.dma_bd'] = bds
        total['operations/aie.next_bd'] = chains
        for phase in range(phases):
            final = phase == phases-1
            objects = 18+int(final)
            for g in range(0, groups, 64):
                n = min(64, groups-g)
                end = min(((g+n)*objects+1)//2, groups*objects//2)
                before = (g*objects+1)//2
                b_runs = (end-before+255)//256 + int(g+n == groups and groups*objects % 2)
                # A input/relay rings, C memory rings, core C, B relay and core B.
                total['operations/aiex.npu.write32'] += ((48 if phase==0 else 56)+40+1
                    +32*((n+15)//16 if final else 1)+32*b_runs)
        # First/final and repeated middle each keep a full and tail bank.
        # At a phase boundary carry/C addresses cycle back to group zero;
        # if only one wave uses a variant, only its X address changes.
        full, tail = divmod(groups, 64)
        variants = [n for n in (full, int(bool(tail))) if n]
        middle = phases-2
        refill_pushes = 40*sum(n-1 for n in variants)
        patches = 48*sum(n-1 for n in variants)
        if middle:
            refill_pushes += middle-1 + 24*sum(middle*n-1 for n in variants)
            patches += middle-1 + sum((8 if n==1 else 24)*(middle*n-1) for n in variants)
        total['operations/aiex.npu.write32'] += refill_pushes
        total['operations/aiex.npu.address_patch'] = patches
        # Encoded bytes from the same op counts and the pinned transaction
        # record sizes (24 B write, 48 B patch, 16 B sync, 120 B per
        # tokenless shim task, 148 B per token task, 96 B per chained BD
        # and link). The standing phase-source templates and the fixed
        # setup cancel in the pair difference.
        total['instruction_bytes'] = (24*total['operations/aiex.npu.write32']
            + 48*total['operations/aiex.npu.address_patch']
            + 16*total['operations/aiex.npu.sync']
            + 120*(total['shim_commands/MM2S_bds'] - chains)
            + 148*total['shim_commands/S2MM_bds'] + 96*chains)
        return total
    return dict(counts(large)-counts(small))


def emitted(binary, cases, output):
    report = {'measurement': 'host runtime IR and per-action encoded bytes when image facts match (not hardware)',
              'hardware_submissions': None, 'pairs': {}}
    failed = False
    for name in cases:
        mode, dims, axis = EMITTED[name]
        large_dims = ((dims[0],dims[1],2*dims[2],2*dims[3]) if name=='copy-nchw-spatial' else
                      tuple(x * (4 if i == axis else 1) for i, x in enumerate(dims)))
        if mode=='threshold-wide':
            import _structural_dma_cost
            from _structural_pool_stripe import threshold_absolute
            a,b=map(threshold_absolute,(dims,large_dims))
            failed |= bool(a['issues'] or b['issues'])
            report['pairs'][name]={'small':a,'large':b}
            continue
        if mode.startswith('pool-stripe-'):
            import _structural_dma_cost  # adds design paths without importing xdna_train
            from _structural_pool_stripe import check_stripe
            a, b = (check_stripe(mode, shape) for shape in (dims, large_dims))
            failed |= bool(a['issues'] or b['issues'])
            report['pairs'][name] = {'result':'VIOLATION: stripe formula mismatch' if a['issues'] or b['issues']
                                      else 'bounded: placed L1/memtile slots and shim DMA fields', 'small':a,'large':b}
            continue
        a, b = (sample(binary, mode, shape) for shape in (dims, large_dims))
        identities = {s['source_identity'] for probe in (a, b) for s in probe['stages']}
        if len(identities) > 1:
            b['issues'].append(f'program source identity changed during pair: {sorted(identities)}')
        window_evidence = {}
        if mode.startswith('window-') or mode == 'conv-dw':
            for probe, shape, label in ((a, dims, 'small'), (b, large_dims, 'large')):
                description, counts = window_command_model(mode, shape)
                observed = {metric: {k: probe[metric].get(k, 0) for k in expected}
                            for metric, expected in counts.items()}
                if observed != counts:
                    probe['issues'].append(f'{mode}: absolute shim/await formula mismatch')
                window_evidence[label] = {'formula': description, 'expected': counts, 'observed': observed}
        split_models=[]
        if mode.startswith('split-max'):
            for probe, shape, label in ((a,dims,'small'),(b,large_dims,'large')):
                stages,counts=split_max_model(mode,shape)
                split_models.append(counts)
                observed=[(s['shim_commands'],s['operations'].get('aiex.dma_await_task')) for s in probe['stages']]
                if observed!=stages:
                    probe['issues'].append(f'{mode}: absolute split/max shim/await model mismatch')
                window_evidence[label]={'expected':stages,'observed':observed}
        increases = growth(a, b) if not (a['issues'] or b['issues']) else None
        inherited = None
        if mode in ('conv-bias','conv-bias-co128') and increases is not None:
            # Compare the *marginal* attached cost against the exact same
            # dW without dbias. Do not exempt growth in the dW executor's
            # own test or hide the measured full-pipeline counts here.
            controls = [sample(binary, mode+'-control', shape) for shape in (dims, large_dims)]
            if any(control['issues'] for control in controls):
                b['issues'].extend(issue for control in controls for issue in control['issues'])
                increases = None
            else:
                inherited = growth(*controls)
                increases = {key: n - inherited.get(key, 0) for key, n in increases.items()
                             if n > inherited.get(key, 0)}
        dense_evidence = ({'small':dense_limit_evidence(a),'large':dense_limit_evidence(b)}
                          if name.startswith('dense-') else {})
        for probe, label in ((a, 'small'), (b, 'large')):
            for check in dense_evidence.get(label, ()):
                if check['observed'] != check['expected']:
                    probe['issues'].append(f"{check['key']}: absolute DMA formula mismatch")
        expected = None
        formula = COUNTED_LIMITS.get(name)
        if mode == 'copy-nchw':
            costs=[]
            for probe in (a,b):
                cost=Counter(actions=len(probe['stages']))
                for stage in probe['stages']:
                    cost.update(check_nchw_absolute(stage,probe['issues']))
                costs.append(cost)
            expected=dict(costs[1]-costs[0])
            formula = 'L1 raster tiles with ≤1023 word wraps, ≤64 shim iterations, 20-bit word strides, and 4×256 resident ring passes'
        if name in COUNTED_LIMITS:
            x,y=(counted_ring_cost(s,mode) for s in (dims,large_dims))
            if x is not None and y is not None:
                expected=dict(y-x)
        if mode in ('window-fwd', 'window-dx', 'window-prologue', 'window-stats', 'window-sum', 'window-epilogue', 'window-epilogue-k2', 'window-epilogue-k3', 'window-epilogue-narrow', 'conv-dw'):
            expected = window_conv_growth(mode, dims, large_dims)
            formula = window_evidence['large']['formula']
        elif mode in ('window-epilogue-k4', 'window-epilogue-k8'):
            expected = window_carry_growth(mode, dims, large_dims)
            formula = window_evidence['large']['formula']
        elif mode in ('window-pool', 'window-pool-k128'):
            expected = dict(window_pool_counts(mode, large_dims) - window_pool_counts(mode, dims))
            formula = window_evidence['large']['formula'] + '; 32 core part rings × ceil(samples/16) entries per wave'
        if split_models:
            expected=dict(split_models[1]-split_models[0])
            formula=('split: four parity streams per C block, 512 frames or eight aligned sample BDs per bank; '
                     'max: one action per 64 channels, 2048-row groups, two groups per 16-BD shim wave')
        residual = increases
        if increases is not None and dense_evidence and not (a['issues'] or b['issues']):
            # Take residual growth stage-by-stage: neither a flat aggregate
            # nor a decrease in a modeled stage can hide another's growth.
            residual = {key:n for key,n in increases.items() if key in ('actions','instruction_bytes')}
            models=[{check['key']:check for check in dense_evidence[label] if check.get('full_command_model')}
                    for label in ('small','large')]
            formulas=[]
            if len(a['stages'])==len(b['stages']):
                for s,t in zip(a['stages'],b['stages'],strict=True):
                    left,right=models[0].get(s['key']),models[1].get(t['key'])
                    if left and right and s['family']==t['family']:
                        if growth(s,t): formulas.append(right['formula'])
                        continue
                    for key,n in growth(s,t).items():
                        if key not in ('actions','instruction_bytes'):
                            residual[key]=residual.get(key,0)+n
                if not residual and formulas:
                    formula='; '.join(dict.fromkeys(formulas))
            else:
                residual=increases
        bounded=bool(formula and ((increases and expected==increases) or (residual=={} and (increases or dense_evidence))))
        result=('incomplete' if increases is None else
                'VIOLATION: absolute DMA formula mismatch' if a['issues'] or b['issues'] else
                'bounded: '+formula if bounded else
                'no growth observed' if not (increases or residual) else 'VIOLATION: unexplained growth')
        report['pairs'][name] = {'result': result, 'small': a, 'large': b, 'growth': increases,
                                 'expected_limit_growth':expected,
                                 'growth_after_verified_limits':residual,
                                 'split_context': SPLIT_CONTEXT.get(name) if increases else None}
        if window_evidence:
            report['pairs'][name]['window_command_evidence'] = window_evidence
        if name.startswith('dense-'):
            # Partial shim evidence must not waive unexplained growth in
            # another stream, runtime operations, or total encoded bytes.
            report['pairs'][name]['dense_limit_evidence']=dense_evidence
        if inherited is not None:
            report['pairs'][name]['inherited_dw_growth'] = inherited
            if mode == 'conv-bias-co128' or name == 'conv-bias-c3':
                report['pairs'][name]['inherited_dw_bound'] = (
                    'Direct affine group stride must fit the 20-bit word field. The shim BD has 64 iterations. '
                    'Each group uses 16 two-slot ring repeats, so 256 repeats/entry × four entries gives 64 groups '
                    'initially, then 48 while the previous wave can hold one entry. Twelve shim MM2S starts per wave per co pass.')
        failed |= bool(a['issues'] or b['issues'] or ((increases or residual) and not bounded))
    text = json.dumps(report, indent=2) + '\n'
    if output:
        output.write_text(text)
    else:
        print(text, end='')
    return int(failed)


def check_nchw_absolute(stage, issues):
    from affine_word_copy import NchwRaster
    spec=NchwRaster(stage['key'].removeprefix('halfword_copy_').replace('_', ','))
    tiles=tuple(spec.tiles())
    halo=tuple(spec.boxes(halo_only=bool(tiles)))
    from math import prod
    phases=Counter(('tile',tile[:5]) for tile in tiles)
    phases.update(('box',lanes,shape) for lanes,_,shape in halo)
    def desc(key):
        if key[0]=='tile':
            b,h,x,*_=key[1]
            return 1,b*h*x
        _,lanes,shape=key
        return sum(i>=0 for i in lanes),prod(n for n,*_ in shape[:-1])
    waves=[desc(k) for k in phases]
    boxes=len(waves)
    reads=sum(n for n,_ in waves)
    extra_reads=sum(desc(k)[0]*(v-1) for k,v in phases.items())
    refills=sum(v-1 for v in phases.values())
    tile_phases=sum(k[0]=='tile' for k in phases)
    extra_ops={'aiex.npu.address_patch':extra_reads+refills,'aiex.npu.sync':refills}
    live=sum(n>0 for n,_ in waves)
    dual=sum(n==2 for n,_ in waves)
    grants=sum((3+n+2*(n>0))*((f+255)//256)*v for k,v in phases.items() for n,f in (desc(k),))
    wave_bytes=sum((v-1)*((n+1)*(48+24)+16+(3+n+2*(n>0))*((f+255)//256)*24)
                   for k,v in phases.items() for n,f in (desc(k),))
    fixed=stage.get('fixed_instruction_bytes')
    if fixed is not None and stage['instruction_bytes']!=fixed+wave_bytes:
        issues.append(f"{stage['key']}: encoded {stage['instruction_bytes']} bytes, expected {fixed}+{wave_bytes}")
    tasks=80+4*(boxes-1)+4*boxes+2*reads+2*live
    bds=tasks+24+2*dual
    expected={'MM2S_bds':reads,'MM2S_starts':reads+extra_reads,'S2MM_bds':2*boxes+7,'S2MM_starts':2*boxes+7+refills}
    ops={'aiex.npu.write32':176+3*boxes-1+grants+extra_reads+refills,'aiex.npu.rtp_write':32+6*boxes+tile_phases,
         'aiex.dma_configure_task':tasks,'aie.dma_bd':bds,'aie.end':tasks,'aie.next_bd':bds-tasks,
         'aie.use_lock':192+6*(boxes-1)+6*boxes+6*reads,
         'aiex.dma_start_task':40+2*(boxes-1)+boxes+reads,'aiex.dma_await_task':2*boxes+7,'aiex.dma_free_task':tasks}
    ops.update({k:v for k,v in extra_ops.items() if v})
    if {k:stage['shim_commands'].get(k,0) for k in expected} != expected or stage['operations'] != ops:
        issues.append(f"{stage['key']}: absolute NCHW command model mismatch: expected {expected}, {ops}")
    return Counter({**{f'shim_commands/{k}':v for k,v in expected.items()},
                    **{f'operations/{k}':v for k,v in ops.items()}})


def check_dense_window_zoo(stage, issues):
    _, batch, chunks, blocks, bias = stage['key'].split('_')
    batch,chunks,blocks,bias=(int(v[1:]) for v in (batch,chunks,blocks,bias))
    objects=chunks+bias
    if not (0<batch<=1024 and 0<objects<=1023):
        issues.append(f"{stage['key']}: outside single-group zoo DenseWindow geometry")
        return
    # One lagging ring entry leaves three fresh 256-pass entries. Each
    # A/B pass consumes two frames; the C sink iterates up to 64 blocks.
    feed=3*256*2//objects
    commands=Counter()
    consumed_x=consumed_b=0
    def grants(before,n,total):
        lo=min(total//2,(before+1)//2)
        hi=min(total//2,(before+n+1)//2)
        return (hi-lo+255)//256+int(total%2 and before+n==total)
    for start in range(0,blocks,64):
        sink=min(64,blocks-start)
        commands['ring_pushes']+=72*((sink+255)//256)
        for first in range(0,sink,feed):
            n=min(sink-first,feed)
            nx,nb=n*chunks,n*objects
            # Eight columns × (four core + two memtile) X queues;
            # 32 core B queues plus two on the coefficient memtile.
            commands['ring_pushes']+=48*grants(consumed_x,nx,chunks*blocks)
            commands['ring_pushes']+=34*grants(consumed_b,nb,objects*blocks)
            consumed_x+=nx
            consumed_b+=nb
            commands['waves']+=1
            if first and first+n<sink:
                # Identical nonterminal feed geometry: X stays, only B moves.
                commands['refills']+=1
                commands['patches']+=1
                commands['task_pushes']+=9
                commands['refill_syncs']+=9
            else:
                commands['templates']+=1
    observed=Counter(stage['resident_cost'])
    fixed=stage['fixed_instruction_bytes']
    variable=24*(commands['ring_pushes']+commands['task_pushes'])+48*commands['patches']+16*commands['refill_syncs']
    if (fixed is None or stage['instruction_bytes']!=fixed+variable or
            any(observed[k]!=commands[k] for k in ('waves','templates','refills','patches','task_pushes','refill_syncs','ring_pushes'))):
        issues.append(f"{stage['key']}: DenseWindow resident byte/model mismatch: expected {dict(commands)} and {fixed}+{variable} B")


def check_mapped_dw_refills(stage, shape, issues):
    batch,k,o,_=shape
    m=Counter(stage['resident_cost'])
    fixed,size=stage['fixed_instruction_bytes'],stage['instruction_bytes']
    if batch>1024 or fixed is None or size is None or not m['waves']:
        issues.append(f"{stage['key']}: missing resident mapped-dW evidence")
        return
    ci,co=(k+63)//64,(o+127)//128
    ci=(ci+1)//2*2  # the weight owner pads K to 128
    first=min(ci,6)
    tail=ci-first
    # 64 input frames per coefficient slab, two slots per pass, with
    # four entries of 256 passes each: at most 32 slabs per port.
    span=4*256*2//(1024//16)
    ports=4 if 0<tail<=4*span and tail%4==0 else 6
    panel=int(stage['key'].rsplit('_p',1)[1])//128 if '_p' in stage['key'] else co
    # One coefficient block's bias wave, then queue-limited CI stripes.
    stripes=[(True,0,6,first)] if first else []
    stripes += [(False,start,ports,min(ci-start,ports*span)) for start in range(first,ci,ports*span)]
    previous={}
    cost=Counter()
    for out in range(co):
        width=min(panel,co-out//panel*panel)
        for bias,start,pitch,count in stripes:
            widths=tuple(max(0,(count+pitch-1-c)//pitch) for c in range(pitch))
            key=bias,pitch,widths,width
            cost['waves']+=1
            for n in widths:
                if n:
                    # Four core ingress, three memtile ingress (depth 2);
                    # four core egress and five memtile egress (depth 1).
                    cost['ring_pushes']+=7*((n*(1024//16)//2+255)//256)+9*((n+255)//256)
            if key in previous:
                old_out,old_start=previous[key]
                cost['refills']+=1
                for c,n in enumerate(widths):
                    if not n:continue
                    cost['task_pushes']+=3
                    cost['refill_syncs']+=1
                    cost['patches']+=int(old_start!=start)+int(old_out!=out)
                    cost['patches']+=(8 if bias and c==0 else 1) if (old_out,old_start)!=(out,start) else 0
            else:
                cost['templates']+=1
            previous[key]=out,start
    if any(m[k]!=cost[k] for k in ('waves','templates','refills','patches','task_pushes','ring_pushes','refill_syncs')):
        issues.append(f"{stage['key']}: mapped-dW expected {dict(cost)}, got {dict(m)}")
    refill=48*cost['patches']+24*(cost['task_pushes']+cost['ring_pushes'])+16*cost['refill_syncs']
    if fixed+refill!=size:
        issues.append(f"{stage['key']}: encoded {size} bytes, expected {fixed}+{refill}")


def _declared_window_schedule(opts, selection):
    import conv3x3w as cw
    options = {name[2:].replace('-', '_'): int(value) if value.isdecimal() else value
               for name, value in opts.items()}
    if 'max' in options:
        options['maxp'] = options.pop('max')
    engines, fragments = selection
    return cw.stream_schedule(**options, engines='+'.join(engines),
                              program='+'.join(fragments) or 'none', shared_transport=True)


def _staged_window_bound(opts, selection):
    """Count descriptor geometries in the declared staged route."""
    if not selection or '--block-replay' in opts or '--epi-phases' in opts:
        return None
    if any(flag in opts for flag in ('--merge', '--split', '--fold', '--unfold')):
        return None
    import conv3x3w as cw
    from dma_resources import DmaChannel, DmaDirection

    schedule = _declared_window_schedule(opts, selection)
    if not any(op.kind == 'fill' and op.wait for op in schedule.ops):
        return None
    # Count from the schedule's declared tap geometries, not from emitted
    # counters. Offsets and BO identities are patched and do not make a new
    # template. Concurrent identical tasks need distinct multiplicities.
    ends = {'A': ('MM2S', 0), 'A1': ('MM2S', 1), 'B': ('MM2S', 1),
            'BPRE': ('MM2S', 1), 'XE': ('MM2S', 1), 'CR': ('MM2S', 1),
            'PA': ('MM2S', 0), 'C': ('S2MM', 0), 'PC': ('S2MM', 0),
            'M_IN': ('MM2S', 1), 'M_OUT': ('S2MM', 1)}
    epi_loop = bool(schedule.epi_resident_objects and int(opts['--chunks']) == 3)
    pending, banks = {}, (set(), set())
    for op in schedule.ops:
        if op.kind == 'group':
            pending[op.group] = []
        elif op.kind == 'finish':
            ops = pending.pop(op.group)
            side = bool(ops) and all(x.kind == 'drain' and x._rt_data == 's' for x in ops)
            multiplicity = Counter()
            for item in ops:
                kind, column = item.fifo
                if item.chain is None:
                    taps = (item.tap,)
                    repeat = max(item.tap.sizes[0] - 1, 0)
                    lengths = tuple(prod(t.sizes[1:]) for t in taps)
                else:
                    taps = ([tap for _, tap in item.chain.parts] if item.chain.parts is not None
                            else item.chain.taps)
                    repeat = item.tap.sizes[0] - 1 if (epi_loop and kind == 'XE') or kind in ('PA', 'CR') else 0
                    lengths = tuple(prod(t.sizes[-3:]) for t in taps)
                shape = ((column, *ends[kind]), repeat,
                         tuple((length, tuple(zip(t.sizes, t.strides))) for length, t in zip(lengths, taps, strict=True)))
                banks[side].add((shape, multiplicity[shape]))
                multiplicity[shape] += 1
        else:
            pending[op.group].append(op)
    if pending:
        raise ValueError('unfinished staged window task group')
    # The two banks retire separately, and each resident uses a physical BD.
    shim_bds = len(DmaChannel(0, 0, DmaDirection.MM2S, 0).descriptor_bank)
    return sum(map(len, banks)), 2 * cw.COLS * shim_bds


def _uniform_window_bound(opts, selection):
    """Admit only equal complete-group geometries with bounded ring demand."""
    allowed = {'--groups', '--wp', '--chunks', '--in-cin', '--srcs', '--classes',
               '--prologue', '--narrow', '--kernel', '--out-rs', '--epilogue', '--epi-dot', '--max', '--stats'}
    if not selection or not set(opts) <= allowed:
        return None
    from window_stage import OBJECT_RECORDS, TILE_ELEMENTS, WINDOW_ELEMENTS

    schedule = _declared_window_schedule(opts, selection)
    if schedule.epi_resident_objects:
        return None
    if schedule.pool_slabs:
        # With pool excluded above, slabs are the wide-pair route: its A and
        # C iteration dimensions walk at most 64 groups per full wave.
        return 2
    groups, pending = [], {}
    for op in schedule.ops:
        if op.kind == 'group':
            pending[op.group] = []
        elif op.kind == 'finish':
            groups.append(pending.pop(op.group))
        else:
            pending[op.group].append(op)
    if pending or not groups:
        return None
    geometries, without_b, side = [], [], False
    for index, group in enumerate(groups):
        if group and all(op.kind == 'drain' and op._rt_data == 's' for op in group):
            if side or index != len(groups) - 1 or not ({'--epilogue', '--stats'} & set(opts)):
                return None
            side = True
            continue
        shapes, demand, queue, bds = [], Counter(), Counter(), Counter()
        if not any(op.kind == 'drain' for op in group):
            return None
        for op in group:
            kind, column = op.fifo
            if op.kind not in ('fill', 'drain') or (op.kind == 'fill' and op.wait) or kind not in ('A', 'B', 'C'):
                return None
            taps = ([tap for _, tap in op.chain.parts] if op.chain and op.chain.parts is not None
                    else op.chain.taps if op.chain else (op.tap,))
            transferred = sum(prod(t.sizes) for t in taps)
            unit = {'A': WINDOW_ELEMENTS, 'B': OBJECT_RECORDS, 'C': TILE_ELEMENTS}[kind]
            if transferred % unit:
                return None
            # Core output uses four part-ring passes per completed C object.
            demand[kind, column] += transferred // unit * (4 if kind == 'C' else 1)
            queue[op.fifo] += 1
            bds[column] += len(taps)
            shapes.append((op.kind, op.fifo, bool(op.chain),
                           tuple((tuple(t.sizes), tuple(t.strides)) for t in taps)))
        # Four endpoint queue entries and sixteen shared shim BDs bound how
        # many identical groups can coexist in a wave. Their ring demand must
        # fit one 256-pass entry, including four output-part passes per C.
        wave_groups = min(4, *(4 // n for n in queue.values()), *(16 // n for n in bds.values()))
        if not wave_groups or max(demand.values(), default=0) * wave_groups > 256:
            return None
        geometries.append(tuple(shapes))
        without_b.append(tuple(shape for shape in shapes if shape[1][0] != 'B'))
    # Equal numerical groups yield a full and a short final wave. A separate
    # epilogue side drain adds at most one more descriptor geometry.
    if geometries and len(set(geometries)) == 1:
        return 2 + int(side)
    # Stats adds its B prelude only to the first numerical group. Its non-B
    # geometry and all subsequent groups must still be identical; the initial,
    # body, and final (short/side) waves are the only three roles.
    if ('--stats' in opts and len(geometries) >= 2 and len(set(geometries[1:])) == 1
            and len(set(without_b)) == 1):
        first_b = sum(shape[1][0] == 'B' for shape in geometries[0])
        body_b = sum(shape[1][0] == 'B' for shape in geometries[1])
        if first_b <= body_b + 1:
            return 3
    return None


def check_window_refill_bytes(stage, issues):
    """Check the encoded refill delta separately from template admission."""
    m = Counter(stage['resident_cost'])
    fixed, emitted = stage['fixed_instruction_bytes'], stage['instruction_bytes']
    if not m['waves'] or fixed is None or emitted is None:
        issues.append(f"{stage['key']}: no encoded resident window wave evidence")
        return
    refill = 48*m['patches'] + 24*(m['task_pushes']+m['ring_pushes']) + 16*m['refill_syncs']
    if fixed+refill != emitted:
        issues.append(f"{stage['key']}: encoded {emitted} bytes, expected fixed {fixed} + refill {refill}")
    # Merge/split strips have full and tail banks plus at most one geometry
    # for each row residue in a 256-element ring object. When these geometries
    # cannot coexist in the 16-BD shim bank, only the idle-fenced boundary
    # bank is reconfigured, at most once per crossed image boundary.
    words = shlex.split(stage.get('arguments', ''))
    opts = dict(zip(words[::2], words[1::2]))
    if (stage.get('family') == 'conv3x3w_dw' and
            set(opts) == {'--groups', '--wp', '--chunks', '--cochunks', '--ci-pass', '--co-pass', '--x-rs', '--d-rs'}):
        # dw_sequence uses a first 64-iteration wave, then waves of at most
        # 48 groups while one of the four 256-pass ring entries remains live.
        # A shorter final wave is the only third geometry. If the 20-bit
        # stride cannot encode grouped BDs, every wave is the same singleton.
        if m['templates'] > 3:
            issues.append(f"{stage['key']}: dW exceeds its first/body/tail shim-iteration and ring-queue bound")
    elif '--phase' in opts and '--block-replay' not in opts:
        from conv3x3w import COLS
        from dma_resources import DmaChannel, DmaDirection
        shim_bds = len(DmaChannel(0, 0, DmaDirection.MM2S, 0).descriptor_bank)
        if m['templates'] > 2:
            issues.append(f"{stage['key']}: phase needs more than its B-prefill and numerical resident banks")
        if m['patches'] > m['refills'] * COLS * shim_bds:
            issues.append(f"{stage['key']}: phase address patches exceed one per resident shim BD per refill")
    elif (set(opts) <= {'--groups', '--wp', '--chunks', '--srcs', '--prologue', '--add', '--combine', '--out-rs'}
          and opts.get('--add') == '2' and opts.get('--prologue') == '1'
          and opts.get('--chunks') in ('1', '2') and '--srcs' in opts
          and [int(source.split(':')[0]) for source in opts['--srcs'].split(',')]
              == [int(opts['--chunks'])] * 2):
        # Each group has the same two input legs and output; the four-entry
        # endpoint queue permits one full wave and one final short wave.
        if m['templates'] > 2:
            issues.append(f"{stage['key']}: two-source sum exceeds its full/tail four-entry queue bound")
    elif (set(opts) == {'--groups', '--wp', '--chunks', '--in-cin', '--prologue', '--narrow', '--stats'}
          and opts['--chunks'] == '1' and opts['--in-cin'] == '64'
          and opts['--prologue'] == opts['--narrow'] == opts['--stats'] == '1'):
        # Direct narrow K64 stats has an initial B-bearing wave, a repeated
        # body, and a final wave carrying the side drain. Those are the only
        # three task/BD geometries regardless of the number of groups.
        if m['templates'] > 3:
            issues.append(f"{stage['key']}: direct narrow stats exceeds its initial/body/side template bound")
    elif ('--epilogue' in opts and stage.get('selection')
          and not ({'--epi-phases', '--block-replay', '--merge', '--split',
                    '--fold', '--unfold', '--pool', '--coef', '--add', '--phase'} & set(opts))
          and _staged_window_bound(opts, stage.get('selection')) is None
          and _declared_window_schedule(opts, stage.get('selection')).epi_resident_objects):
        # The one-time BPRE preload rides its own resident wave, so the
        # numerical waves keep at most one full bank and one short tail bank;
        # the K3 route chains B into the column-0 Xe start instead and has no
        # preload bank. Narrow odd-B parity tails are queue-pushed rings,
        # not resident templates. Staged ingress routes keep their own bank
        # count through _staged_window_bound below.
        bound = 2 + int(int(opts.get('--chunks', '1')) != 3)
        if m['templates'] > bound:
            issues.append(f"{stage['key']}: epilogue exceeds its preload/full/tail resident bank bound {bound}")
    elif '--epi-phases' in opts:
        # Each carry phase preloads its B through its own resident bank and
        # keeps one full and one short tail data bank; the final phase adds
        # one carry/Xe chain bank. Measured: K4 needs 7, K8 needs 10.
        bound = 3*((int(opts['--chunks']) + 1)//2) + 1
        if m['templates'] > bound:
            issues.append(f"{stage['key']}: carry epilogue exceeds its per-phase preload/full/tail bank bound {bound}")
    elif '--merge' in opts or '--split' in opts:
        from conv3x3w import K_STEP, MERGE_OBJ
        groups = int(opts['--groups'])
        blocks = int(opts.get('--block-replay', '1'))
        row = ((int(opts['--wp']) - 2) // 2) * int(opts['--chunks']) * K_STEP
        period = MERGE_OBJ // gcd(MERGE_OBJ, row)
        boundaries = m['copy_boundary_waves']
        reconfigs = m['copy_boundary_reconfigs']
        if boundaries > blocks * max(0, groups - 1) or reconfigs > max(0, boundaries - 1):
            issues.append(f"{stage['key']}: copy boundary reconfiguration exceeds the image-boundary/16-BD bound")
        # One fenced boundary bank is reconfigured at most once per image
        # boundary, including when the next block uses logical BO ports.
        bound = 2 + int(boundaries > 0) + reconfigs
        if m['templates'] > bound:
            issues.append(f"{stage['key']}: {m['templates']} copy descriptor epochs exceed the 256-element alignment and 16-BD boundary bound {bound}")
        height = int(opts.get('--merge', opts.get('--split'))) // 2
        # Reserve a prior partial entry and a final-tail entry unless every
        # row is already an integral number of depth-two ring passes.
        entries = (2 if blocks > 1 else 4 if row % (2 * MERGE_OBJ) == 0 else
                   3 if row % MERGE_OBJ == 0 and 2 * 2 * 256 * MERGE_OBJ < row <= 2 * 3 * 256 * MERGE_OBJ else 2)
        aligned = 2 * MERGE_OBJ // gcd(2 * MERGE_OBJ, row)
        quantum = aligned if aligned * row <= 2 * (2 if blocks > 1 else 4) * 256 * MERGE_OBJ else period
        strip_rows = min(1023, (2 * entries * 256 * MERGE_OBJ) // row) // quantum * quantum
        # Oversized block rows use the stable two-entry budget; otherwise an
        # odd-frame row larger than three credits uses a three-entry stripe.
        split_row = (row % MERGE_OBJ == 0 and row <= 2 * 4 * 256 * MERGE_OBJ and
                     (blocks > 1 and row > 2 * 2 * 256 * MERGE_OBJ or
                      row // MERGE_OBJ % 2 == 1 and row > 2 * 3 * 256 * MERGE_OBJ))
        if split_row:
            if m['waves'] > 2 * blocks * groups * height:
                issues.append(f"{stage['key']}: copy waves exceed the resident row-stripe queue bound")
        elif not strip_rows:
            issues.append(f"{stage['key']}: one aligned source row exceeds the 4x256 local DMA queue bound")
        elif m['waves'] > blocks * groups * ((height + strip_rows - 1) // strip_rows):
            issues.append(f"{stage['key']}: copy waves exceed the row-strip 4x256 local DMA queue bound")
    else:
        staged = (_staged_window_bound(opts, stage.get('selection'))
                  if stage.get('family') == 'conv3x3w' else None)
        if staged is not None:
            expected, capacity = staged
            if m['templates'] != expected:
                issues.append(f"{stage['key']}: staged resident geometries {m['templates']} != route count {expected}")
            if m['templates'] > capacity:
                issues.append(f"{stage['key']}: staged resident banks exceed the two-phase 16-BD-per-shim bound {capacity}")
        else:
            uniform = (_uniform_window_bound(opts, stage.get('selection'))
                       if stage.get('family') == 'conv3x3w' else None)
            if uniform is not None:
                if m['templates'] > uniform:
                    issues.append(f"{stage['key']}: uniform window groups exceed the four-entry full/tail bound {uniform}")
            # Other routes still require an independently derived bound.
            elif m['templates'] > 1:
                issues.append(f"{stage['key']}: {m['templates']} descriptor epochs still need an independent template bound")


def zoo_window_absolute(cases, report):
    from _structural_dma_cost import emit
    from _zoo_window import rows, mode_for, matches

    requested = {EMITTED[name][0] for name in cases}
    cache = {}
    for model,index,phase,family,key,args,engines,fragments in rows():
        actual = mode_for(phase,family,args,engines)
        if not any(matches(mode,actual,args) for mode in requested):
            continue
        identity = family,key,args,tuple(engines or ()),tuple(fragments or ())
        if identity not in cache:
            cost = Counter()
            issues = []
            stage = {'key':key,'family':family,'arguments':args,'selection':(engines,fragments)}
            try:
                ops, shim, _, issues, _, size, reason, source, fixed = emit(
                    family,key,args,encode_unlinked=True,resident_cost=cost,selection=(engines,fragments))
                stage.update(operations=dict(ops),shim_commands=dict(shim),instruction_bytes=size,
                             fixed_instruction_bytes=fixed,source_identity=source,
                             instruction_bytes_unmeasured_reason=reason,resident_cost=dict(cost))
                check_window_refill_bytes(stage, issues)
            except Exception as exc:
                issues.append(f'{key}: {type(exc).__name__}: {exc}')
            cache[identity] = stage, issues
        stage, issues = cache[identity]
        report[f'{actual}/{model}/{index:03}'] = {
            'archive':'verified_channel_layout_a/fp_<model>.json: lowered[-1]',
            'phase':phase,'actions':1,'stages':[stage],
            'instruction_bytes':stage.get('instruction_bytes'),'issues':issues,
            'fixed_over_budget': ([{'key':key,'bytes':stage['fixed_instruction_bytes']}]
                                  if (stage.get('fixed_instruction_bytes') or 0)>16384 else []),
        }


def _check_ingress_flatness(report):
    """Hard issue if dense-ingress fixed bytes grow across large-K fixtures.

    Groups adam_dense_ingress stages by route (O/channels/pixels/moments).
    Within each route, fixtures with a single template (all 8 columns active
    in every launch) must share identical fixed bytes: the template is reused
    by replay, so fixed cost cannot grow with K. Multi-template shapes (edge
    phases, partial-column tails) are bounded separately by templates <= 2
    per phase in _dense_resident_cost.check_ingress_bound and are exempt here."""
    import re
    by_route = {}
    for probe_key, probe in report.items():
        for stage in probe.get('stages', []):
            key = stage.get('key', '')
            m = re.fullmatch(r'adam_dense_ingress_k(\d+)_o(\d+)_c(\d+)_p(\d+)_m([01])', key)
            if not m:
                continue
            k, route = int(m.group(1)), m.groups()[1:]
            fixed = stage.get('fixed_instruction_bytes')
            rc = stage.get('resident_cost') or {}
            templates = rc.get('templates')
            if fixed is None or templates is None:
                continue
            # Only single-template (fully saturated) fixtures assert flatness.
            if templates != 1:
                continue
            by_route.setdefault(route, []).append((k, fixed, key, probe_key))
    for route, rows in by_route.items():
        if len(rows) < 2:
            continue
        flats = sorted(set(f for _, f, _, _ in rows))
        if len(flats) > 1:
            detail = ', '.join(f"K={k}:{f}B({key})" for k, f, key, _ in sorted(rows))
            # Attach the hard issue to every probe on this route.
            seen = set()
            for _, _, _, probe_key in rows:
                if probe_key in seen:
                    continue
                seen.add(probe_key)
                report[probe_key]['issues'].append(
                    f"dense-ingress fixed bytes not flat on route O/C/P/M={route}: {detail}")


def zoo_absolute(binary, cases, output):
    from _zoo_dense_copy import fixtures as dense_copy_fixtures
    from _dense_resident_cost import check as check_dense_state, model as dense_state_model
    from _structural_pool_stripe import zoo_pool_absolute
    from _zoo_rows import fixtures as row_fixtures

    report = {}
    probes = {}
    zoo_window_absolute([name for name in cases if not EMITTED[name][0].startswith('split-max')], report)
    for name in cases:
        mode = EMITTED[name][0]
        if zoo_pool_absolute(binary,name,mode,report):
            continue
        if mode.startswith('window-') or mode == 'conv-dw':
            continue
        fixtures=row_fixtures(name)
        if fixtures is None:
            fixtures=dense_copy_fixtures(name,mode)
        if fixtures is None:
            fixtures=((model,mode,shape) for model,shape in CASES)
        for model, mode, shape in fixtures:
            key=mode,shape
            if key not in probes:
                probes[key]=sample(binary, mode, shape, encode_unlinked=True)
            base=probes[key]
            probe={**base,'issues':list(base['issues'])}
            models = dense_limit_evidence(probe) if name.startswith('dense-') else []
            for stage in probe['stages']:
                size = stage['instruction_bytes']
                if size is None:
                    probe['issues'].append(f"{stage['key']}: missing encoded bytes: {stage['instruction_bytes_unmeasured_reason'] or ''}")
                fixed=stage.get('fixed_instruction_bytes')
                if fixed is not None and fixed>16*1024:
                    probe.setdefault('fixed_over_budget', []).append({'key': stage['key'], 'bytes': fixed})
                window = mode.startswith('window-') or mode == 'conv-dw'
                rows_adaptive = mode.startswith('zoo-adaptive-')
                fitted_rows = mode in ('zoo-log','zoo-log-back','zoo-nll','zoo-nll-back','zoo-relu')
                sweep_strips = mode in ('adaptive-float','adaptive-wide','adaptive-float-wide')
                mse_rows = mode in ('bf16-mse','bf16-mse-stride')
                reduce_fixed = mode in ('float-elementwise',)
                reduce_waves = mode in ('float-mse','norm')
                mean_waves = mode == 'mean'
                add_waves = mode == 'bf16-add'
                mapped_dw = mode in ('dense-dw','vgg-dense-dw')
                flat_cat=mode=='copy-lab-flat-cat'
                if stage['key'].startswith('dense_b'):
                    check_dense_window_zoo(stage,probe['issues'])
                    continue
                if (dense_state := dense_state_model(stage['key'])) is not None:
                    check_dense_state(stage,dense_state,probe['issues'])
                    continue
                if mode!='copy-nchw' and not window and not rows_adaptive and not fitted_rows and not mapped_dw and not flat_cat and not sweep_strips and not mse_rows and not reduce_fixed and not reduce_waves and not mean_waves and not add_waves:
                    probe['issues'].append(f"{stage['key']}: no resident-refill byte model")
                matching = next((m for m in models if m['key']==stage['key']), None)
                if matching:
                    if matching['expected'] != matching['observed']:
                        probe['issues'].append(f"{stage['key']}: absolute command model mismatch")
                elif mode == 'copy-nchw':
                    check_nchw_absolute(stage, probe['issues'])
                elif window:
                    check_window_refill_bytes(stage, probe['issues'])
                elif mapped_dw:
                    check_mapped_dw_refills(stage,shape,probe['issues'])
                elif flat_cat:
                    m=stage['resident_cost']
                    # Ten full memtile slots, two stride signatures; each
                    # additional wave pushes two shim and two memory queues.
                    waves=sum(2*w//(128*1024) for w in shape[1:])
                    templates=len(set(shape[1:]))
                    refills=waves-templates
                    if (m.get('waves'),m.get('templates'),m.get('refills'))!=(waves,templates,refills) or size != (fixed or 0)+refills*(2*48+4*24+16):
                        probe['issues'].append(f"{stage['key']}: flat cat resident byte/model mismatch")
                elif rows_adaptive:
                    from _zoo_rows import check_adaptive
                    check_adaptive(stage, mode, shape, probe['issues'])
                elif fitted_rows:
                    from _zoo_rows import check_fitted
                    check_fitted(stage, mode, shape, probe['issues'])
                elif sweep_strips:
                    from _zoo_rows import check_adaptive_strips
                    check_adaptive_strips(stage, mode, shape, probe['issues'])
                elif mse_rows:
                    from _zoo_rows import check_bf16_mse_rows
                    check_bf16_mse_rows(stage, mode, shape, probe['issues'])
                elif reduce_fixed:
                    from _zoo_rows import check_float_reduce_fixed
                    check_float_reduce_fixed(stage, mode, shape, probe['issues'])
                elif reduce_waves:
                    from _zoo_rows import check_float_reduce_waves
                    check_float_reduce_waves(stage, mode, shape, probe['issues'])
                elif mean_waves:
                    from _zoo_rows import check_float_mean_waves
                    check_float_mean_waves(stage, mode, shape, probe['issues'])
                elif add_waves:
                    from _zoo_rows import check_bf16_add_waves
                    check_bf16_add_waves(stage, mode, shape, probe['issues'])
                else:
                    probe['issues'].append(f"{stage['key']}: no zoo absolute command model")
            report[f'{name}/{model}'] = probe
        # Dense-ingress constant bound: fixed bytes must stay flat across
        # large-K fixtures on the same route (same O/channels/pixels/moments
        # with all 8 columns active). The 8-column shim array is the named
        # bound; fixed = floor + per-column template x min(cols, 8). Growth
        # beyond saturation is a hard issue, not just fixed_over_budget.
        _check_ingress_flatness(report)
        if output:
            temp=output.with_suffix(output.suffix+'.tmp')
            temp.write_text(json.dumps(report, indent=2)+'\n')
            temp.replace(output)
    text=json.dumps(report, indent=2)+'\n'
    if output:
        output.write_text(text)
    else:
        print(text,end='')
    return int(any(p['issues'] for p in report.values()))


def dense_pack_overflow():
    from _dense_resident_cost import check
    from _structural_dma_cost import emit

    stages=[]
    for o in (1024,2048):
        key=f'adam_dense_pack_k29184_o{o}_t0_j0_p896'
        args=f'--dense-pack-k 29184 --dense-pack-o {o} --dense-pack-transpose 0 --dense-pack-bias 0 --dense-pack-panel 896'
        cost=Counter()
        _,_,_,issues,_,size,reason,_,fixed=emit('adam',key,args,encode_unlinked=True,resident_cost=cost)
        from _dense_resident_cost import model
        stage={'key':key,'instruction_bytes':size,'fixed_instruction_bytes':fixed,'resident_cost':cost}
        check(stage,model(key),issues)
        if reason:
            issues.append(reason)
        stages.append((stage,issues))
    if stages[0][0]['fixed_instruction_bytes'] != stages[1][0]['fixed_instruction_bytes']:
        stages[1][1].append('overflow resident template bytes grew')
    print(json.dumps(stages,indent=2))
    return int(any(issues for _,issues in stages))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--legacy', action='store_true', help='run the old planner-entry baseline only')
    parser.add_argument('--conv-bias', action='store_true', help='focus the conv/dense bias routes, including frozen weights')
    parser.add_argument('--case', action='append', choices=(*EMITTED,'dense-pack-overflow'), help='focus emitted check (repeatable)')
    parser.add_argument('--zoo-absolute', action='store_true', help='encode and check each selected family at all CASES shapes')
    parser.add_argument('--json', type=Path, help='write the emitted report here instead of stdout')
    args = parser.parse_args()
    if args.legacy and (args.case or args.json or args.zoo_absolute):
        parser.error('--legacy cannot be combined with emitted-check options')
    if args.case == ['dense-pack-overflow']:
        return dense_pack_overflow()
    if args.case and 'dense-pack-overflow' in args.case:
        parser.error('dense-pack-overflow must be run alone')
    with tempfile.TemporaryDirectory(prefix='structural-cost-') as directory:
        binary = Path(directory) / 'probe'
        subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-O1',
                        '-Wno-deprecated-declarations', '-I', str(ROOT / 'xdna_train/_native'),
                        str(SOURCE), '-o', str(binary)], check=True)
        cases = args.case or ([name for name in EMITTED if name.startswith('conv-bias-')] if args.conv_bias else EMITTED)
        if args.zoo_absolute:
            return zoo_absolute(binary, cases, args.json)
        return legacy(binary, args.conv_bias) if args.legacy else emitted(binary, cases, args.json)


if __name__ == '__main__':
    raise SystemExit(main())
