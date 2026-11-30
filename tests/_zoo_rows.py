"""Rows recipes at layer shapes, not the cross-product diagnostic grid."""

import math
import sys
from pathlib import Path

# Design specs live outside the tests package; mirror the probe path setup.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / 'xdna_train/_designs') not in sys.path:
    sys.path.insert(0, str(_ROOT / 'xdna_train/_designs'))


def fixtures(name):
    if name in ('ce', 'float-ce'):
        # benchmarks/model_zoo.py::_vgg11_128/_resnet18: 100 classes,
        # all modules and floating inputs run in BF16. VGG B4 records all four ops.
        return tuple((f'{model}/{op}', 'zoo-'+op, (batch,100,1,1))
                     for model,batch in (('vgg11_128',8),('resnet18',32))
                     for op in ('log','log-back','nll','nll-back'))
    if name in ('adaptive','adaptive-multiplane'):
        # VGG: five /2 pools take 128 to 4; torchvision uses a 7x7 classifier
        # input. ResNet: stem/pool and three downsamples take 64 to 2.
        return tuple((f'{model}/{direction}', mode+suffix, shape)
                     for model,mode,shape in (('vgg11_128','zoo-adaptive-vgg',(8,512,4,4)),
                                              ('resnet18','zoo-adaptive-resnet',(32,512,2,2)))
                     for direction,suffix in (('forward',''),('backward','-back')))
    if name=='zoo-relu':
        # VGG classifier's two hidden dense layers, both 4096 lanes.
        return (('vgg11_128/classifier-hidden','zoo-relu',(8,4096,1,1)),)
    if name in ('adaptive-float',):
        # benchmarks/model_zoo.py: resnet18 features (32,512,2,2) feed
        # AdaptiveAvgPool2d((1,1)) (_resnet18); mobilenet_v3_small features
        # (32,576,3,3) feed AdaptiveAvgPool2d(1) (_mobilenet_v3). The native
        # probe pools to 1x1, so both shapes run their exact zoo output
        # geometry through the lanes=1 float sweep. C512/C576 plane coverage.
        # Mode stays 'adaptive-float': the native probe only implements
        # emit-adaptive-float (no per-variant binary modes exist).
        return [
            ('resnet18/adaptive-f32', 'adaptive-float', (32,512,2,2)),
            ('mobilenet_v3/adaptive-f32', 'adaptive-float', (32,576,3,3)),
        ]
    if name in ('adaptive-wide',):
        # Synthetic wide-output sweep: no zoo model pools to a wide output,
        # so this stays an edge case for the slice-walker route.
        return [('edge/wide64', 'adaptive-wide', (1,64,5,73))]
    if name in ('adaptive-float-wide',):
        # Synthetic 4101-wide float sweep for the slice-walker route.
        return [('edge/wide1', 'adaptive-float-wide', (1,1,1,4101))]
    if name == 'bf16-mse':
        # benchmarks/model_zoo.py::_conv_autoencoder: F.mse_loss over
        # (16,3,128,128) in/out tensors. c=3 selects the plain rows route.
        # resnet18/vgg11_128 features-shape BF16 tensors at c=512 select the
        # blocked route (channels exceed the 128 row stride). Mode stays
        # 'bf16-mse': geometry variants are selected inside the same rows
        # emitter (no per-variant binary modes exist).
        return [
            ('conv_autoencoder/mse16', 'bf16-mse', (16,3,128,128)),
            ('resnet18/blocked512', 'bf16-mse', (32,512,2,2)),
            ('vgg11_128/blocked512', 'bf16-mse', (8,512,4,4)),
        ]
    if name == 'bf16-mse-odd':
        # Synthetic odd-width rows for the word tail path.
        return [('edge/odd-width', 'bf16-mse', (7,48,7,7))]
    if name == 'bf16-mse-blocked':
        # Same blocked route as the bf16-mse C512 fixtures, kept under this
        # case name so the emitted blocked geometry stays covered.
        return [
            ('resnet18/blocked512', 'bf16-mse', (32,512,2,2)),
            ('vgg11_128/blocked512', 'bf16-mse', (8,512,4,4)),
        ]
    if name == 'bf16-mse-stride':
        # Exact 20-bit word-stride boundary (structural; the probe forces
        # block_stride to 1<<21). No zoo tensor sits on this boundary.
        return [('edge/stride-20bit', 'bf16-mse-stride', (1,1024,4,8))]
    if name == 'bf16-mse-planar-stride':
        # Tall single-batch rows at 1.5M values: at c=3 the rows route is
        # selected (word-planar needs a planar output the probe never sets).
        # Proves the rows route stays a single fixed program at scale.
        # 20-bit-stride bound: at plane >= 2^21 halfwords with C>1 the sy
        # taps fall back to flat per-channel BDs (channel stride exceeds
        # the BD stride field), so each 2-frame feed needs 2 sx ND BDs +
        # 6 sy flat BDs (8 total, half the 16-BD bank). A wave carries
        # 2 frames = 768 values at C=3 (2*128 cols*3ch). Waves grow as
        # ceil(frames/2)+tail; the 4-D/channel-outer repack would need a
        # kernel change, so the flat sy stands. Payload: 768 values/wave
        # (pln-large) vs ~21K values/wave below the stride threshold.
        return [('edge/planar-tall', 'bf16-mse', (1,3,512,1024)),
                ('edge/planar-tall-wide', 'bf16-mse', (1,3,2048,1024))]
    if name in ('float-mse',):
        # benchmarks/model_zoo.py::_conv_autoencoder: F.mse_loss on
        # (16,3,128,128) (line with `F.mse_loss`, batch of 16 128px RGB).
        return [('conv_autoencoder/mse16', 'float-mse', (16,3,128,128))]
    if name in ('float-elementwise',):
        # benchmarks/model_zoo.py: style_net F.l1_loss = mean(abs(...)) over
        # (40,3,36,36) generator tensors (_style_net); unet BCE-with-logits
        # sigmoids over (8,1,96,96) decoder outputs (_unet). Both lower
        # through pointwise float kernels (Abs/sigmoid).
        return [
            ('style_net/abs40', 'float-elementwise', (40,3,36,36)),
            ('unet/sigmoid8', 'float-elementwise', (8,1,96,96)),
        ]
    if name in ('mean',):
        # Whole-tensor mean reductions at real zoo element counts:
        # conv_autoencoder MSE-mean over 16*3*128*128, unet BCE-mean over
        # 8*1*96*96, style_net L1-mean over 40*3*36*36. Plus the synthetic
        # 2^20+1 multi-wave tail probe.
        return [
            ('conv_autoencoder/mean', 'mean', (786432,1,1,1)),
            ('unet/mean', 'mean', (73728,1,1,1)),
            ('style_net/mean', 'mean', (155520,1,1,1)),
            ('edge/mean1m', 'mean', (1048577,1,1,1)),
        ]
    if name in ('bf16-add',):
        # Bf16AddStream counts come from the optimizer's tiled dense-Adam
        # state (optimizer_execution.h gradient_add_stream), not from forward
        # tensors, so no model_zoo line can cite them: synthetic tail and
        # multi-wave probes only.
        return [
            ('edge/add8k', 'bf16-add', (8193,1,1,1)),
            ('edge/add1m', 'bf16-add', (1048577,1,1,1)),
        ]
    if name in ('norm',):
        # Gradient-norm counts are optimizer-state-derived like the adds;
        # synthetic probes, including 1M values to prove the norm route stays
        # a single fixed program at scale.
        return [
            ('edge/norm8k', 'norm', (8192,1,1,1)),
            ('edge/norm32k', 'norm', (32768,1,1,1)),
            ('edge/norm1m', 'norm', (1048577,1,1,1)),
        ]
    return None


def _replay_cost(rc):
    return (24*rc.get('task_pushes',0)+24*rc.get('ring_pushes',0)+16*rc.get('refill_syncs',0)
            +48*rc.get('patches',0)+16*rc.get('field_writes',0)+16*rc.get('link_writes',0))


def _fixed_breakdown(stage):
    return {k.removeprefix('fixed_bytes/'):v for k,v in stage['resident_cost'].items()
            if k.startswith('fixed_bytes/')}


def _record_model(stage, waves, refill):
    stage['row_byte_model'] = {'fixed_bytes':stage['fixed_instruction_bytes'],'waves':waves,
                               'refill_bytes':refill,
                               'fixed_breakdown':_fixed_breakdown(stage)}


def check_adaptive(stage, mode, shape, issues):
    b,c,h,w = shape
    lanes = 128  # blocked raster contract
    pooled = 7 if 'vgg' in mode else 1
    assert pooled<=2048//lanes and c%lanes==0
    planes=c//lanes
    src,dst=planes*h*w,planes*pooled*pooled
    cap=min(64,4*256//max(src,dst))
    counts=[min(cap,b-i) for i in range(0,b,cap)]
    waves=len(counts)
    # At most two geometries: full ND iterations and a shorter tail.
    templates=len(set(counts))
    replay=waves-templates
    grants=3*sum((n*src+255)//256+(n*dst+255)//256 for n in counts)
    expected = {'waves':waves,'templates':templates,'refills':replay,'patches':2*replay,
                'task_pushes':2*replay,'refill_syncs':replay,'ring_pushes':grants}
    observed = {k:stage['resident_cost'].get(k,0) for k in expected}
    fixed = stage['fixed_instruction_bytes']
    refill = replay*(2*(48+24)+16) + grants*24
    _record_model(stage, waves, refill)
    if observed!=expected or fixed is None or stage['instruction_bytes']!=fixed+refill:
        issues.append(f'{stage["key"]}: absolute resident model mismatch: {expected}, {observed}; {fixed}+{refill}')


def _sweep_fields(stage, shape, issues):
    """Parse the native sweep descriptor; fail the fixture on any drift."""
    key = stage['key']
    if not key.startswith('adaptive_sweep_s'):
        issues.append(f'{key}: not an adaptive sweep stage')
        return None
    try:
        fields = tuple(int(v) for v in key.removeprefix('adaptive_sweep_s').split('x'))
    except ValueError:
        issues.append(f'{key}: unparsable sweep descriptor')
        return None
    if len(fields) != 16:
        issues.append(f'{key}: sweep descriptor has {len(fields)} fields, want 16')
        return None
    n,c,ih,iw,oh,ow,fmode,lanes,sb,sp,ss,so,db,dp,ds,do = fields
    if (n,c,ih,iw) != tuple(shape):
        issues.append(f'{key}: descriptor source {(n,c,ih,iw)} != fixture shape {tuple(shape)}')
        return None
    if (fmode & 2 and lanes != 1) or (not fmode & 2 and lanes not in (64,128)):
        issues.append(f'{key}: lanes {lanes} do not match float flag in mode {fmode}')
        return None
    return fields


def _planar_prediction(fields):
    """Fast planar route: total=n*c samples in whole-sample queue waves."""
    n,c,ih,iw,oh,ow,fmode,lanes,sb,sp,ss,so,db,dp,ds,do = fields
    pixel = lanes*(4 if fmode & 2 else 2)
    sh,sw,dh,dw = (oh,ow,ih,iw) if fmode & 1 else (ih,iw,oh,ow)
    # NCHW-contiguous strides the probe builds; planarity is exact, not assumed.
    assert (sp,ss,so,dp,ds,do) == (sw*pixel,c*sh*sw*pixel,sh*sw*pixel,
                                  dw*pixel,c*dh*dw*pixel,dh*dw*pixel)
    total = n*c
    wave = (4*256)//max(sh*sw,dh*dw)  # 4x256 queue passes per hardware wave
    counts = [min(wave,total-s) for s in range(0,total,wave)]
    waves = len(counts)
    templates = len(set(counts))
    refills = waves-templates
    ring = sum(3*((t*sh*sw+255)//256)+3*((t*dh*dw+255)//256) for t in counts)
    return {'waves':waves,'templates':templates,'refills':refills,'patches':2*refills,
            'task_pushes':2*refills,'refill_syncs':refills,'ring_pushes':ring,
            'field_writes':0,'link_writes':0}


def _rect_frames(base, pitch, step, height, width, first, count):
    """Mirror Rect.frames: one length/offset/dims entry per shim BD."""
    if not 0 <= first < first+count <= height*width:
        raise ValueError('slice exceeds its rectangle')
    y,x = divmod(first,width)
    out = []
    if x:
        head = min(count,width-x)
        out.append((head*step,base+y*pitch+x*step,None))
        count -= head
        y += 1
    rows,tail = divmod(count,width)
    if rows:
        if pitch == width*step:
            out.append((rows*pitch,base+y*pitch,None))
        elif pitch//4 < 1<<20:
            # One ND BD: separate pixels so the inner word trip stays bounded.
            out.append((rows*width*step,base+y*pitch,('nd',rows,pitch,width,step)))
        else:
            raise ValueError('linear-bank slice needs its own template family')
    if tail:
        out.append((tail*step,base+(y+rows)*pitch,None))
    return out


def _slice_prediction(fields):
    """Slice-walker route: per-strip drain slices with per-slice write and
    per-feed-chunk read launches on two ResidentDmaWave objects sharing one
    cost model. ceil(batch*planes*dst-width/strip-width) strips."""
    n,c,ih,iw,oh,ow,fmode,lanes,sb,sp,ss,so,db,dp,ds,do = fields
    pixel = lanes*(4 if fmode & 2 else 2)
    sh,sw,dh,dw = (oh,ow,ih,iw) if fmode & 1 else (ih,iw,oh,ow)
    strip_width = 2048//lanes  # L1 carry capacity bounds strip width
    if sp//4 >= 1<<20 or dp//4 >= 1<<20:
        raise ValueError('linear-bank pitches need their own template family')
    seen = {}
    waves = templates = refills = patches = pushes = syncs = ring = 0
    def launch(obj, frames):
        nonlocal waves,templates,refills,patches,pushes,syncs
        waves += 1
        sig = (obj,tuple((length,dims) for length,_,dims in frames))
        if sig in seen:
            refills += 1
            prev = seen[sig]
            patches += sum(off != poff for (_,off,_),poff in zip(frames,prev))
            pushes += 1  # one shim task per slice launch
            syncs += 1  # one terminal fence per slice launch
        else:
            templates += 1
        seen[sig] = [off for _,off,_ in frames]
    planes = (c+lanes-1)//lanes
    for b in range(n):
        for p in range(planes):
            for x0 in range(0,dw,strip_width):
                width = min(strip_width,dw-x0)
                sx0 = x0*sw//dw
                sx1 = ((x0+width)*sw+dw-1)//dw
                src = (sb+b*ss+p*so+sx0*pixel,sp,pixel,sh,sx1-sx0)
                dst = (db+b*ds+p*do+x0*pixel,dp,pixel,dh,width)
                # blocks(): ceil(dst-pixels / 256 drain limit) drain slices.
                src_off = 0
                for first in range(0,dst[3]*dst[4],256):
                    nseg = min(256,dst[3]*dst[4]-first)
                    y_end = (first+nseg-1)//dst[4]+1
                    row_end = (y_end*src[3]+dst[3]-1)//dst[3]
                    src_end = row_end*src[4]
                    launch('w',_rect_frames(dst[0],dst[1],dst[2],dst[3],dst[4],first,nseg))
                    ring += 3*((nseg+255)//256)
                    for at in range(src_off,src_end,256):
                        cnt = min(256,src_end-at)
                        launch('r',_rect_frames(src[0],src[1],src[2],src[3],src[4],at,cnt))
                        ring += 3*((cnt+255)//256)
                    src_off = src_end
    return {'waves':waves,'templates':templates,'refills':refills,'patches':patches,
            'task_pushes':pushes,'refill_syncs':syncs,'ring_pushes':ring,
            'field_writes':0,'link_writes':0}


def check_adaptive_strips(stage, mode, shape, issues):
    """Byte model for the lanes=1 float sweeps and the wide slice-walker
    sweeps. Route selection mirrors emit_sweep: counted/batch, planar or
    one-plane fast routes, chained rectangles, then the slice walker. Only
    the planar and slice routes have fixtures; anything else fails closed."""
    fields = _sweep_fields(stage, shape, issues)
    if fields is None:
        return
    n,c,ih,iw,oh,ow,fmode,lanes,sb,sp,ss,so,db,dp,ds,do = fields
    key = stage['key']
    if mode in ('adaptive-float','adaptive-float-wide'):
        if oh != 1 or ow != (1 if mode == 'adaptive-float' else (shape[3]+1)//2):
            issues.append(f'{key}: probe pools to {oh}x{ow}, fixture assumes 1x{(shape[3]+1)//2}')
            return
    pixel = lanes*(4 if fmode & 2 else 2)
    sh,sw,dh,dw = (oh,ow,ih,iw) if fmode & 1 else (ih,iw,oh,ow)
    planes = (c+lanes-1)//lanes
    strip_width = 2048//lanes
    planar = bool(fmode & 2) and (sp,ss,so,dp,ds,do) == (sw*pixel,c*sh*sw*pixel,sh*sw*pixel,
                                                        dw*pixel,c*dh*dw*pixel,dh*dw*pixel)
    one_plane = c <= lanes and max(ss,ds) < 4*(1<<20) and max(sh,sw,dh,dw) <= 1023
    counted = (not planar and c > lanes and c % lanes == 0 and max(planes,sh,dh,sw*pixel//4,dw*pixel//4) <= 1023
               and max(ss,ds,so,do,sp,dp) < 4*(1<<20))
    sample_wave = min(64,(4*256)//(planes*max(sh*sw,dh*dw)))
    try:
        if dw <= strip_width and counted and sample_wave:
            raise ValueError('counted batch route has no fixtures yet')
        wave = (4*256)//max(sh*sw,dh*dw)
        if dw <= strip_width and wave and (planar or one_plane):
            if not planar:
                raise ValueError('one-plane non-planar route has no fixtures yet')
            expected = _planar_prediction(fields)
        elif dw <= strip_width and max(sh*sw,dh*dw) <= 256 and max(sp,dp) < 4*(1<<20):
            raise ValueError('chained rectangle route has no fixtures yet')
        else:
            expected = _slice_prediction(fields)
    except ValueError as exc:
        issues.append(f'{key}: {exc}')
        return
    observed = {k:stage['resident_cost'].get(k,0) for k in expected}
    fixed = stage['fixed_instruction_bytes']
    refill = _replay_cost(expected)
    _record_model(stage, expected['waves'], refill)
    breakdown = _fixed_breakdown(stage)
    if (observed != expected or fixed is None or stage['instruction_bytes'] != fixed+refill
            or sum(breakdown.values()) != fixed):
        issues.append(f'{key}: absolute resident model mismatch: {expected}, {observed}; {fixed}+{refill}')


def _reduce_spec(key, shape, issues):
    """Build the loss-reduce spec from the stage key; fail closed on map
    (planar publish / seeded) routes, which keep fixed launches."""
    from loss_reduce_stream import Bf16BlockedRows, Bf16OddPlanar, Bf16RowMean, LossReduce
    body = key.removeprefix('float_reduce_')
    try:
        if body.startswith('reduce_blocked_'):
            fields = tuple(int(v) for v in body.removeprefix('reduce_blocked_').split('_'))
            if len(fields) != 7 or tuple(fields[:4]) != tuple(int(v) for v in shape):
                raise ValueError('blocked geometry does not match fixture shape')
            spec = Bf16BlockedRows(*fields)
            # The probe forces block_stride to 1<<21, the exact 20-bit
            # word stride boundary, for the stride case only.
            route = 'stride' if fields[4] == 1 << 21 else 'blocked'
        elif body.startswith('reduce_rows_'):
            import re
            m = re.fullmatch(r'reduce_rows_b(\d+)_c(\d+)_h(\d+)_w(\d+)_s\d+(?:_d\d+)?(?:_planar)?(?:_rev)?', body)
            if not m:
                raise ValueError('unparsable rows key')
            b, c, h, w = (int(v) for v in m.groups())
            if (b, c, h, w) != tuple(int(v) for v in shape):
                raise ValueError('rows geometry does not match fixture shape')
            if c > 128:
                raise ValueError('rows route at c>128 (channels past 128 must block)')
            # Probe rows() layout: stride 64 below c=65, 128 above.
            stride = 64 if c <= 64 else 128
            spec = Bf16RowMean(b, c, h, w, stride, w + 2)
            route = 'rows'
        elif body.startswith('reduce_n'):
            count, kind, field = body.removeprefix('reduce_n').split('_')
            spec = LossReduce(int(count), int(kind.removeprefix('m')), int(field.removeprefix('f')))
            route = 'counted'
        elif body.startswith('reduce_odd_planar_') or body.startswith('float_loss_bias'):
            raise ValueError('planar/column routes keep fixed launches; no wave model')
        else:
            raise ValueError('unknown loss-reduce route')
    except (ValueError, TypeError) as exc:
        issues.append(f'{key}: {exc}')
        return None, None
    if spec.map:
        # Planar publish and seeded backward routes keep their fixed
        # launches; only Abs elementwise fixtures reach this path.
        return spec, 'map'
    return spec, route


def _simulate_reduce(spec):
    """Mirror emit_loss_reduce's non-map feed/tail loop: one shim launch
    per feed plus tail groups, each split into 16-BD pieces, replayed
    through one ResidentDmaWave. Returns predicted counts and the
    template-geometry key for the constancy registry."""
    full, tail = spec.parts
    paired, odd = divmod(full, 2)
    width = spec.lengths(spec.step)
    tail_bytes = spec.lengths(tail)
    nrings = 3 + (1 if spec.rhs else 0)
    launches = []  # (sig, [(arg, offset, length)]) in emission order
    ring = 0
    def pieces(sx, sy, dst, reserved=1):
        room = 16 - reserved - len(sx) - len(dst)
        if sy and room < 1:
            raise ValueError('no shim descriptor remains for the loss RHS')
        out = [(sx, sy[:room], dst)]
        rest = sy[room:]
        while rest:
            out.append(([], rest[:room], []))
            rest = rest[room:]
        return out
    def push(sx, sy, dst):
        for psx, psy, pdst in pieces(sx, sy, dst):
            specs = []
            if psx:
                specs.append(('sx', tuple((f.length, f.packet, tuple(tuple(d) for d in f.dimensions) if f.dimensions else None) for f in psx)))
            if psy:
                specs.append(('sy', tuple((f.length, f.packet, tuple(tuple(d) for d in f.dimensions) if f.dimensions else None) for f in psy)))
            if pdst:
                specs.append(('sd', tuple((f.length, f.packet, tuple(tuple(d) for d in f.dimensions) if f.dimensions else None) for f in pdst)))
            frames = []
            for tag, fl in zip(('x', 'y', 't'), (psx, psy, pdst)):
                frames.extend((tag, f.offset, f.length) for f in fl)
            launches.append((tuple(s[1] for s in specs), frames))
    first = 0
    while first < 2 * paired:
        n = spec.feed_count(first, 2 * paired - first)
        if n < 2:
            raise ValueError('loss source does not fit one paired ring pass')
        # Non-map, non-planar: one tap group per feed.
        sx = spec.taps(None, first, n, width[0])
        sy = spec.taps(None, first, n, width[1], True) if spec.rhs else []
        push(sx, sy, [])
        ring += nrings * ((n // 2 + 255) // 256)
        first += n
    frames = ((full - odd, width), (full, tail_bytes)) if odd else ((full, tail_bytes),)
    sx, sy = [], []
    for i, lengths in frames:
        sx.extend(spec.taps(None, i, 1, lengths[0]))
        if spec.rhs:
            sy.extend(spec.taps(None, i, 1, lengths[1], True))
    push(sx, sy, [])
    waves = templates = refills = patches = pushes = syncs = 0
    current = None
    last = {}
    transitions = []  # (specs, BDs) per template-configure, in order
    launch_specs = []  # specs per launch, in order (for fence/start accounting)
    for sig, frames in launches:
        waves += 1
        launch_specs.append(len(sig))
        if sig == current:
            refills += 1
            prev = last[sig]
            patches += sum(off != poff for (_, off, _), (_, poff, _) in zip(frames, prev))
            pushes += len(sig)
            syncs += len(sig)
        else:
            templates += 1
            current = sig
            transitions.append((len(sig), len(frames)))
        last[sig] = [(a, o, l) for a, o, l in frames]
    # Template geometry key for the constancy registry: identical launch
    # signatures configure identical bytes at any tensor size.
    tkey = (width, tail_bytes, odd, tuple(sorted({s for s, _ in launches})))
    detail = {'transition_specs': sum(s for s, _ in transitions),
              'transition_bds': sum(b for _, b in transitions),
              'launch_specs': sum(launch_specs)}
    return {'waves': waves, 'templates': templates, 'refills': refills, 'patches': patches,
            'task_pushes': pushes, 'refill_syncs': syncs, 'ring_pushes': ring,
            'field_writes': 0, 'link_writes': 0}, tkey, detail


_FIXED_REGISTRY = {}


def _probe_reduce_spec(mode, shape):
    """Mirror the C++ probe's emit-bf16-mse/stride/mse geometry: rows()
    layouts (stride 64 below c=65, 128 above), blocked iff channels exceed
    the stride, forced 20-bit stride for the stride probe."""
    from loss_reduce_stream import Bf16BlockedRows, Bf16RowMean, LossReduce
    b, c, h, w = (int(v) for v in shape)
    if mode == 'float-mse':
        return LossReduce(b * c * h * w, 2, 0)
    if mode == 'bf16-mse-stride':
        return Bf16BlockedRows(b, c, h, w, 1 << 21, 0, 0)
    stride = 64 if c <= 64 else 128
    if c > stride:
        wp = w + 2
        n = b * (h + 2) * wp
        return Bf16BlockedRows(b, c, h, w, (n + wp + 1) * stride, 0, 0)
    return Bf16RowMean(b, c, h, w, stride, w + 2)


def reduce_replay_cost(mode, shape):
    """Absolute variable-part op counts for the folded rows/blocked/
    counted paths: one shim template replayed per feed. Feed rings queue
    per feed; template configures happen once per distinct launch template;
    replays emit address patch + queue push + fence each. Local tail pipes
    and the scalar drain are fixed per shape (their BDs scale with the odd
    tail, not the size). Floor (RTP/completion/engine setup) cancels in
    small-vs-large growth. Returns None for map (planar publish/seed)
    routes, which keep fixed launches."""
    spec = _probe_reduce_spec(mode, shape)
    if spec.map:
        return None
    from collections import Counter
    exp, _, detail = _simulate_reduce(spec)
    # Local tail pipes: 3+rhs tasks (S2MM4, S2MM5?, MM2S0, S2MM0), each with
    # one BD per lengths entry (1 if odd==0 else [width, tail]); MM2S/S2MM
    # tasks carry 2 BDs per length when rhs (separate x/y payloads).
    # Each BD has acquire+release => 2 use_lock ops; templates are lockless.
    # Only the local pipe BD count varies with shape (odd flip); rings,
    # output drain, and floor cancel in small-vs-large growth.
    odd = spec.parts[0] % 2
    local_lengths = 1 + odd
    local_tasks = 3 + (1 if spec.rhs else 0)
    # BDs per lengths entry: S2MM4(1) + S2MM5(rhs?1:0) + MM2S0(1+rhs) + S2MM0(1+rhs).
    local_bds_per_length = 1 + (1 if spec.rhs else 0) + 2 * (1 + (1 if spec.rhs else 0))
    local_bds = local_lengths * local_bds_per_length
    return Counter({
        'operations/aiex.npu.write32': exp['ring_pushes'] + exp['task_pushes'],
        'operations/aiex.npu.address_patch': exp['patches'],
        'operations/aiex.npu.sync': detail['launch_specs'],
        'shim_commands/MM2S_starts': detail['launch_specs'],
        'shim_commands/MM2S_bds': detail['transition_bds'],
        'operations/aiex.dma_configure_task': detail['transition_specs'],
        'operations/aie.end': detail['transition_specs'],
        'operations/aiex.dma_start_task': detail['transition_specs'],
        'operations/aiex.dma_free_task': detail['transition_specs'],
        'operations/aie.dma_bd': detail['transition_bds'] + local_bds,
        'operations/aie.next_bd': (detail['transition_bds'] - detail['transition_specs']) + (local_bds - local_tasks),
        'operations/aie.use_lock': 2 * local_bds,
    })


def _assert_reduce_model(stage, spec, mode, route, issues):
    key = stage['key']
    try:
        expected, tkey, _ = _simulate_reduce(spec)
    except ValueError as exc:
        issues.append(f'{key}: feed simulation failed: {exc}')
        return
    observed = {k: stage['resident_cost'].get(k, 0) for k in expected}
    fixed = stage['fixed_instruction_bytes']
    refill = _replay_cost(expected)
    _record_model(stage, expected['waves'], refill)
    breakdown = _fixed_breakdown(stage)
    if (observed != expected or fixed is None or stage['instruction_bytes'] != fixed + refill
            or sum(breakdown.values()) != fixed):
        issues.append(f'{key}: absolute resident model mismatch: {expected}, {observed}; {fixed}+{refill}')
        return
    # Fixed must be constant for identical template geometry: the same
    # replayed templates configure the same bytes at any tensor size.
    tkey = (mode, route, tkey)
    if tkey in _FIXED_REGISTRY and _FIXED_REGISTRY[tkey] != fixed:
        issues.append(f'{key}: fixed bytes {fixed} != {_FIXED_REGISTRY[tkey]} for identical template geometry')
    _FIXED_REGISTRY[tkey] = fixed


def check_bf16_mse_rows(stage, mode, shape, issues):
    """BF16 rows/blocked/stride routes replay one shim template per feed
    (address patch plus queue push only); distinct feed geometries take
    their own template. The route follows the probe rows() layout: stride
    64 below c=65, 128 above; blocked iff the channel count exceeds the
    stride (loss_reduce_stream.h Rows). The probe forces block_stride to
    1<<21 for the stride case, the exact 20-bit word stride boundary.
    Blocked bound: idle-fenced reconfiguration happens only at row-end /
    block-boundary feeds (A=all-interior merged ND, B=row-end split flat,
    C=tail); all other feeds replay. Template count is therefore bounded
    by 2 per channel block plus one tail (2*ceil(C/128)+1), independent of
    batch and spatial size, and execution order is preserved bit-exact."""
    import math
    key = stage['key']
    spec, route = _reduce_spec(key, shape, issues)
    if spec is None:
        return
    if route == 'map':
        issues.append(f'{key}: planar publish keeps fixed launches; no wave model')
        return
    if route == 'blocked' and int(shape[1]) <= 128:
        issues.append(f'{key}: blocked route at c={shape[1]} (needs channels past the 128 row stride)')
        return
    if (mode == 'bf16-mse-stride') != (route == 'stride'):
        issues.append(f'{key}: stride probe/route mismatch for mode {mode}')
        return
    if route == 'blocked':
        try:
            exp, _, _ = _simulate_reduce(spec)
        except ValueError as exc:
            issues.append(f'{key}: feed simulation failed: {exc}')
            return
        bound = 2 * math.ceil(int(shape[1]) / 128) + 1
        if exp['templates'] > bound:
            issues.append(f'{key}: {exp["templates"]} template transitions exceed blocked bound {bound} (2*ceil(C/128)+1)')
            return
    _assert_reduce_model(stage, spec, mode, route, issues)


def check_float_reduce_waves(stage, mode, shape, issues):
    """Counted FloatMean/Norm reductions replay one shim template per
    feed like the rows path. The key pins the engine kind
    (loss_reduce_stream.h Kind: FloatMean=2, Norm=3) and count."""
    want = {'float-mse': 2, 'norm': 3}[mode]
    key = stage['key']
    spec, route = _reduce_spec(key, shape, issues)
    if spec is None:
        return
    if route == 'map':
        issues.append(f'{key}: planar publish keeps fixed launches; no wave model')
        return
    if route != 'counted' or spec.reduce_kind != want:
        issues.append(f'{key}: not the counted kind-{want} route')
        return
    total = 1
    for v in shape:
        total *= int(v)
    if spec.reduce_values != total:
        issues.append(f'{key}: reduction covers {spec.reduce_values}, fixture has {total}')
        return
    _assert_reduce_model(stage, spec, mode, route, issues)


def check_float_reduce_fixed(stage, mode, shape, issues):
    """Abs elementwise (map) keeps fixed launches; only the standing rings
    re-queue per feed. The key pins Kind::Abs=12 (loss_reduce_stream.h).
    FloatMean/Norm take the replayed non-map path and need the wave model."""
    if mode != 'float-elementwise':
        issues.append(f'{stage["key"]}: {mode} is not the map Abs route; needs a wave model')
        return
    key = stage['key']
    spec, route = _reduce_spec(key, shape, issues)
    if spec is None:
        return
    if route != 'map' or spec.reduce_kind != 12:
        issues.append(f'{key}: not the fixed Abs map route')
        return
    total = 1
    for v in shape:
        total *= int(v)
    if spec.reduce_values != total:
        issues.append(f'{key}: reduction covers {spec.reduce_values}, fixture has {total}')
        return
    # Standing rings (plus map output pipes) re-queue per feed; launches
    # stay fixed.
    full, _ = spec.parts
    paired, _ = divmod(full, 2)
    nrings = 3 + (1 if spec.rhs else 0) + 3
    ring, first = 0, 0
    while first < 2 * paired:
        n = spec.feed_count(first, 2 * paired - first)
        ring += nrings * ((n // 2 + 255) // 256)
        first += n
    expected = {'waves': None, 'templates': None, 'refills': None, 'patches': 0,
                'task_pushes': 0, 'refill_syncs': 0, 'ring_pushes': ring,
                'field_writes': 0, 'link_writes': 0}
    observed = {k: stage['resident_cost'].get(k, None if expected[k] is None else 0) for k in expected}
    fixed = stage['fixed_instruction_bytes']
    refill = _replay_cost(expected)
    _record_model(stage, 0, refill)
    breakdown = _fixed_breakdown(stage)
    if (observed != expected or fixed is None or stage['instruction_bytes'] != fixed + refill
            or sum(breakdown.values()) != fixed):
        issues.append(f'{key}: absolute resident model mismatch: {expected}, {observed}; {fixed}+{refill}')


def check_float_mean_waves(stage, mode, shape, issues):
    """Mean over N values: full 1024-value L1 frames pair up, and past 256
    pairs the standing ring replays one template per 256-pair wave; a final
    short wave takes its own template (float_loss.py INPUT_BYTES, pairs loop,
    ResidentDmaWave). Three pipes queue one run per wave."""
    n = int(shape[0])
    if tuple(shape[1:]) != (1,1,1):
        issues.append(f'{stage["key"]}: mean shape must be (N,1,1,1), got {tuple(shape)}')
        return
    if stage['key'] != f'float_mean_mean{n}':
        issues.append(f'{stage["key"]}: mean key does not match count {n}')
        return
    full,tail = divmod(n-1,1024)  # INPUT_BYTES//4 values per L1 frame
    pairs,_ = divmod(full,2)
    if pairs <= 256:
        # One finite bulk plus tail; repeat_count covers the pairs, no ring.
        expected = {'waves':None,'templates':None,'refills':None,'patches':0,
                    'task_pushes':0,'refill_syncs':0,'ring_pushes':0,
                    'field_writes':0,'link_writes':0}
    else:
        counts = [min(256,pairs-s) for s in range(0,pairs,256)]  # 256 task-queue repeats per wave
        waves = len(counts)
        templates = len(set(counts))
        refills = waves-templates
        expected = {'waves':waves,'templates':templates,'refills':refills,'patches':refills,
                    'task_pushes':refills,'refill_syncs':refills,'ring_pushes':3*waves,
                    'field_writes':0,'link_writes':0}
    observed = {k:stage['resident_cost'].get(k,None if expected[k] is None else 0) for k in expected}
    fixed = stage['fixed_instruction_bytes']
    refill = _replay_cost(expected)
    _record_model(stage, expected['waves'] or 0, refill)
    breakdown = _fixed_breakdown(stage)
    if (observed != expected or fixed is None or stage['instruction_bytes'] != fixed+refill
            or sum(breakdown.values()) != fixed):
        issues.append(f'{stage["key"]}: absolute resident model mismatch: {expected}, {observed}; {fixed}+{refill}')


def check_bf16_add_waves(stage, mode, shape, issues):
    """BF16 add over N values: 512 values (ADD_VALUES = CORE_OUTPUT_BYTES//2)
    per slot pair, ceil(pairs/1024) hardware waves of 4x256 queue passes;
    a tail takes its own template. Seven standing rings queue each wave."""
    n = int(shape[0])
    if tuple(shape[1:]) != (1,1,1):
        issues.append(f'{stage["key"]}: add shape must be (N,1,1,1), got {tuple(shape)}')
        return
    if stage['key'] != f'float_loss_bf16add{n}':
        issues.append(f'{stage["key"]}: add key does not match count {n}')
        return
    full,tail = divmod(n,512)
    pairs,_ = divmod(full,2)
    counts = [min(1024,pairs-s) for s in range(0,pairs,1024)]
    rest = ([1024] if full % 2 else []) + ([((tail+1)//2)*4] if tail else [])
    launches = [2*t*1024 for t in counts]
    if 0 < pairs <= 256 and rest:
        launches[0] += sum(rest)
        rest = []
    if rest:
        launches.append(sum(rest))
    waves = len(launches)
    templates = len(set(launches))
    refills = waves-templates
    ring = 7*sum((t+255)//256 for t in counts) if pairs > 256 else 0
    expected = {'waves':waves,'templates':templates,'refills':refills,'patches':3*refills,
                'task_pushes':3*refills,'refill_syncs':refills,'ring_pushes':ring,
                'field_writes':0,'link_writes':0}
    observed = {k:stage['resident_cost'].get(k,0) for k in expected}
    fixed = stage['fixed_instruction_bytes']
    refill = _replay_cost(expected)
    _record_model(stage, waves, refill)
    breakdown = _fixed_breakdown(stage)
    if (observed != expected or fixed is None or stage['instruction_bytes'] != fixed+refill
            or sum(breakdown.values()) != fixed):
        issues.append(f'{stage["key"]}: absolute resident model mismatch: {expected}, {observed}; {fixed}+{refill}')


def fixed_breakdown(stage):
    return {k.removeprefix('fixed_bytes/'):v for k,v in stage['resident_cost'].items()
            if k.startswith('fixed_bytes/')}


def check_fitted(stage, mode, shape, issues):
    b,c,h,w=shape
    # The pinned compiler emits different fixed descriptor templates for a
    # single tail and a full-slot-plus-tail chain. These are measured
    # template sizes, not a cost per tensor element or per row.
    if mode=='zoo-relu':
        slot_bytes=1024  # one core slice of the L1-budgeted 4096-byte frame
        full,tail=divmod(2*b*c*h*w-2,slot_bytes)
        assert full//2<=256 and full%2==1 and tail+2==slot_bytes
        assert (b,c,h,w)==(8,4096,1,1)
        expected=46336
        payload=(3,2,3,2)  # bulk and a separate two-slot terminal chain
        # float_reduce standing rings are modelled separately (one 24-byte
        # npu_write32 per queued ring entry). The total stays exactly the
        # measured template; only its split between fixed and rings is pinned.
        rings=6
    else:
        frame=1 << ((64*1024//2//(3*2)).bit_length()-1)
        full,tail=divmod(b,frame//(2*c))
        assert c==100 and b in (8,32) and h==w==1
        assert full<=1 and tail  # no repeated slot pair or refill
        if mode.startswith('zoo-log'):
            expected=31728+full*660
            payload=(2,2,1,1)
        elif mode=='zoo-nll':
            expected=31920+full*440
            payload=(2,2,3,1)
        else:
            expected=32496+full*440
            payload=(3,2,4,1)
    if mode!='zoo-relu':
        rings=0
    observed=tuple(stage['shim_commands'].get(k,0) for k in
                   ('MM2S_bds','MM2S_starts','S2MM_bds','S2MM_starts'))
    # worker_completion adds one shim drain per column, separate from data.
    markers=8
    expected_commands=(payload[0],payload[1],payload[2]+markers,payload[3]+markers)
    fixed=stage['fixed_instruction_bytes']
    breakdown=fixed_breakdown(stage)
    ring_bytes=24*rings
    stage['row_byte_model']={'fixed_bytes':expected-ring_bytes,'waves':0,'refill_bytes':ring_bytes,
                             'fixed_breakdown':breakdown,'shim_commands':expected_commands}
    if (expected-ring_bytes!=fixed or expected!=stage['instruction_bytes'] or sum(breakdown.values())!=fixed
            or (stage.get('resident_cost') or {}).get('ring_pushes',0)!=rings
            or observed!=expected_commands):
        issues.append(f'{stage["key"]}: fixed template mismatch: expected {expected} B and {expected_commands}, '
                      f'observed {fixed} B and {observed}')
