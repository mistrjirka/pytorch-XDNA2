"""Run matched A/B/B/A fixtures inside a supervised serial NPU scope."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from abba_timing import (competing_cpu, cpu_list, observed_process, performance_profile, power_state,
                         require_recent_precheck, summarize_window)
from zoo_fallbacks import expected_affine_packs, fallback_violations


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('config',type=Path,help='pinned A/B native, design and CPU reference identities')
    parser.add_argument('--unmatched',action='append',default=[],help='model with a known missing A cache asset')
    parser.add_argument('--cpu-precheck',type=Path,help='recent competing-CPU receipt from the serial arm supervisor')
    selection=parser.add_mutually_exclusive_group()
    selection.add_argument('--b-only',action='store_true',help='capture one B arm against the saved references')
    selection.add_argument('--single-arm',choices=('A1','B1','B2','A2'),help='run one named arm from its own pinned configuration')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    config=json.loads(args.config.read_text())
    timing=config['timing']
    cpus=cpu_list(timing['cpus'])
    warmup=timing.get('warmup_steps', 5)
    steady=timing.get('steady_steps', 12)
    if type(warmup) is not int or type(steady) is not int or warmup < 5 or steady < 12:
        parser.error('timing requires at least five warmup and twelve steady steps')
    total=warmup+steady
    if args.cpu_precheck is not None and not args.single_arm:
        parser.error('--cpu-precheck requires --single-arm')
    if any(v['check_step'] > warmup for v in config['models'].values()):
        parser.error('numerical checkpoints must precede the steady window')
    with performance_profile(cpus,args.output/'power.json') as power:
        run_batch(args,config,cpus,range(warmup+1,total+1),total,power)


def run_batch(args,config,cpus,steady,total,power):
    tests=Path(__file__).resolve().parent
    py=sys.executable
    summary={}
    parity={}
    unmatched={m:'known missing A cache asset' for m in args.unmatched}
    def save():
        (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        (args.output/'unmatched.json').write_text(json.dumps(unmatched,indent=2)+'\n')
        (args.output/'parity.json').write_text(json.dumps(parity,indent=2)+'\n')
    def model_checks(path,check_step,expected_host):
        checked={}
        for step in (1,check_step):
            values=json.loads((path/f'checks-{step}.json').read_text())
            checked[str(step)]={key:value for key,value in values.items() if not value[0]}
        receipt = path / 'fallback-checks.json'
        if not receipt.is_file():
            raise RuntimeError(f'cannot accept {path}: strict fallback receipt missing')
        checked['fallbacks'] = fallback_violations(json.loads(receipt.read_text()), total, expected_host=expected_host)
        return checked
    def median_row(timings):
        if set(timings)!=set(range(1,total+1)) or any(not timings[i]['dispatches'] or timings[i]['compiler'] for i in steady):
            raise RuntimeError('missing or compiling steady steps; do not compare this timing window')
        return summarize_window(timings, steady)
    arms=(args.single_arm,) if args.single_arm else ('B1',) if args.b_only else ('A1','B1','B2','A2')
    for arm in arms:
        if args.cpu_precheck is None:
            competing_cpu(cpus,args.output/f'{arm}-cpu-precheck.json')
        else:
            require_recent_precheck(args.cpu_precheck)
        baseline=arm.startswith('A')
        build=config[arm[0]]
        summary[arm]={}
        parity[arm]={}
        for model,reference in config['models'].items():
            if baseline and model in unmatched: continue
            expect_affine = build.get('expect_affine_packs', False)
            expected_host = expected_affine_packs(model) if expect_affine else None
            out=args.output/arm/model
            library=Path(build['native']).expanduser().resolve(strict=True)
            identity=dict(native=library.stem,design=build['design'])
            controls=dict(cpus=cpus,power=power,steady_steps=list(steady))
            if (out/'timings.json').is_file():
                assert json.loads((out/'identity.json').read_text())==identity
                timings={int(i):data for i,data in json.loads((out/'timings.json').read_text()).items()}
                assert json.loads((out/'timing-controls.json').read_text()) == json.loads(json.dumps(controls))
                summary[arm][model]=median_row(timings)
                parity[arm][model]=model_checks(out,reference['check_step'],expected_host)
                save()
                print('BATCH_REUSE',arm,model,flush=True)
                continue
            out.mkdir(parents=True)
            if power_state(cpus)!=power:
                raise RuntimeError(f'{arm} {model}: power profile or CPU governor changed')
            (out/'timing-controls.json').write_text(json.dumps(controls,indent=2)+'\n')
            print('BATCH_ARM',arm,model,flush=True)
            env=dict(os.environ, XDNA_LAZY_GRAPH_DEBUG='1', TORCH_DEVICE_BACKEND_AUTOLOAD='0',
                     MAIN7_NATIVE_LIBRARY=str(library),EXPECTED_NATIVE=library.stem)
            if 'pythonpath' in build:
                # Pinned-identity arm with its own source tree (e.g. pre-fusion
                # snapshot): honest native fingerprint, no comparison override.
                env['PYTHONPATH']=build['pythonpath']
            else:
                env['MAIN7_COMPARISON_SOURCE_NATIVE']=Path(config['B']['native']).stem
            step=reference['check_step']
            if model=='vgg11_128': env['XDNA_STREAMING_LINEAR']='1'
            command=['taskset','--cpu-list',','.join(map(str,cpus)),py,str(tests/'_main7_cached_native.py'),str(tests/'run_style_direct_abba.py'),
                     str(out),str(Path(reference['directory']).expanduser()),'--model',model,'--check-step',str(step),
                     '--steps',str(total),'--direct', '--record-fallbacks-only' if baseline else '--strict-fallbacks']
            if expect_affine:
                command+=['--expect-affine-packs']
            cache_only=baseline and not (args.single_arm and 'pythonpath' in build)
            if cache_only:
                command+=['--pinned-design',build['design']]
            else:
                command+=['--expected-design',build['design']]
            pending=[]
            compiler=False
            timings={}
            with (out/'run.log').open('w') as log, observed_process(command,out/'cpu-during.json',env=env,
                    stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as child:
                for line in child.stdout:
                    log.write(line)
                    print(line,end='',flush=True)
                    if cache_only and (out/'unexpected-compiler-request').exists():
                        child.terminate()
                        break
                    if line.startswith('STYLE_BEGIN '):
                        pending=[]
                        compiler=False
                    elif 'torch-xdna2: compiling ' in line or 'torch-xdna2: native extension compiled' in line:
                        compiler=True
                    elif line.startswith('lazy dispatch '):
                        pending.append(float(line.split()[3]))
                    elif line.startswith('STYLE_END '):
                        _,index,wall,loss,cpu=line.split()
                        wall_ms, dispatch_ms=float(wall)*1000,sum(pending)
                        timings[int(index)]=dict(wall_ms=wall_ms,cpu_ms=float(cpu)*1000,
                            dispatch_ms=dispatch_ms,host_ms=wall_ms-dispatch_ms,dispatches=len(pending),compiler=compiler,
                            loss=float(loss) if math.isfinite(float(loss)) else str(loss))
                rc=child.wait()
            if cache_only and (out/'unexpected-compiler-request').exists():
                unmatched[model]=f'missing A cache asset: {out}/run.log'
                save()
                print('BATCH_UNMATCHED',model,unmatched[model],flush=True)
                continue
            if rc and not (rc==1 and set(timings)==set(range(1,total+1)) and
                           all((out/f'checks-{i}.json').is_file() for i in (1,step)) and
                           (out/'fallback-checks.json').is_file()):
                raise RuntimeError(f'{arm} {model} failed before capture completed: {out}/run.log')
            actual=json.loads((out/'identity.json').read_text())
            assert actual==identity,(arm,model,actual)
            if power_state(cpus)!=power:
                raise RuntimeError(f'{arm} {model}: power profile or CPU governor changed during fixture')
            (out/'raw-timings.json').write_text(json.dumps(timings,indent=2)+'\n')
            summary[arm][model]=median_row(timings)
            (out/'timings.json').write_text(json.dumps(timings,indent=2)+'\n')
            parity[arm][model]=model_checks(out,step,expected_host)
            nonfinite=[i for i,data in timings.items() if isinstance(data['loss'],str)]
            if nonfinite: parity[arm][model]['nonfinite_steps']=nonfinite
            save()
            if rc and not any(v for k,v in parity[arm][model].items() if not (baseline and k=='fallbacks')):
                raise RuntimeError(f'{arm} {model} exited {rc} with no recorded parity failure: {out}/run.log')
    for model in config['models']:
        print('BATCH_MEDIANS',model,'unmatched' if model in unmatched else 'matched',
              {a:summary[a][model] for a in summary if model in summary[a]},flush=True)
    if any(value for arm, models in parity.items() for checks in models.values()
           for key, value in checks.items() if not (arm.startswith('A') and key=='fallbacks')):
        raise SystemExit(1)


if __name__=='__main__':
    main()
