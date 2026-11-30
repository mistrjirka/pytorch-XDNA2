"""Per-action window stream recipes from the final observed zoo step."""
import json
from pathlib import Path
import shlex


def rows():
    data = json.loads(Path(__file__).with_name('zoo_window_stages.json').read_text())
    for model, stages in data['models'].items():
        for index, (phase, family, key, arguments, engines, fragments) in enumerate(stages):
            if family == 'conv3x3w_dw' and key.startswith('dw:'):
                key = 'dw_' + key.removeprefix('dw:')
            yield model, index, phase, family, key, arguments, engines, fragments


def mode_for(phase, family, args, engines):
    if family == 'conv3x3w_dw':
        return 'conv-dw'
    words = shlex.split(args)
    flags = dict(zip(words[::2], words[1::2], strict=True))
    if '--split' in flags or '--max' in flags or '--pool' in flags:
        return 'window-pool'
    if '--coef' in flags:
        return 'window-coef'
    if '--add' in flags:
        return 'window-sum'
    if '--epilogue' in flags:
        return 'window-epilogue'
    if '--stats' in flags:
        return 'window-stats'
    if '--prologue' in flags and phase in ('npu_chain.fwd', 'npu_chain.phase'):
        return 'window-prologue'
    return 'window-dx' if phase == 'npu_chain.bwd' else 'window-fwd'


def matches(mode, actual, args):
    if mode.startswith('split-max'):
        return actual == 'window-pool' and '--pool ' not in args
    if mode.startswith('window-epilogue-'):
        if actual != 'window-epilogue':
            return False
        if mode.endswith('-narrow'):
            return '--narrow ' in args
        return f'--chunks {mode.rsplit("-k",1)[-1]} ' in args
    if mode == 'window-pool-k128':
        return actual == 'window-pool' and '--pool ' in args and '--chunks 2 ' in args
    return mode == actual
