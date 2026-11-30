#!/usr/bin/env python3
"""Verify BN counter identity, zero-launch bookkeeping and cumulative reads."""
import json
import os
from pathlib import Path
import sys

os.environ.update(TORCH_DEVICE_BACKEND_AUTOLOAD='0', XDNA_LAZY_GRAPH='1', XDNA_PROFILE_MAPPED_CPU='2')

import torch
from zoo_fallbacks import fallback_violations


class CounterProbe(torch.nn.BatchNorm2d):
    def forward(self, other):
        self.num_batches_tracked.add_(1)
        if other is not None:
            other.add_(1)
        if self.momentum is None:
            return self.num_batches_tracked.item()
        return None


def main(output, only):
    import xdna_train
    from xdna_train.device import _C

    xdna_train.register_xdna_device()
    xdna_train.set_npu_mode(2)
    increment = 'aten::add_ scalar bookkeeping: BatchNorm increment (no D2H)'
    cumulative = 'aten::_local_scalar_dense scalar bookkeeping: BatchNorm cumulative read'
    unknown = 'aten::add_ host: unrecognized int64 scalar increment'
    receipt = {}
    for name, momentum, with_other in (('fixed', .1, False), ('cumulative', None, False), ('unrelated', .1, True)):
        if only and name not in only:
            continue
        probe = CounterProbe(1, momentum=momentum).to('xdna')
        counter = probe.num_batches_tracked
        assert counter.device.type == 'xdna' and counter.dtype == torch.long
        assert probe.state_dict()['num_batches_tracked'].device.type == 'xdna'
        other = torch.zeros((), dtype=torch.long).to('xdna') if with_other else None
        xdna_train.synchronize()  # setup copies do not belong to the forward receipt
        _C.reset_fallback_stats()
        _C.mapped_cpu_timeline()
        _C.record_program_streams(True)
        observed = probe(other)
        xdna_train.synchronize()
        streams = _C.record_program_streams(False)
        spans = _C.mapped_cpu_timeline()
        events = {'cpu': dict(_C.fallback_stats()), 'host': dict(_C.host_placement_stats())}
        receipt[name] = dict(events=events, streams=streams, spans=spans)
        output.write_text(json.dumps(receipt, indent=2) + '\n')
        assert not streams, streams
        assert not any(op == 'bo.tensor_readback' for _, op, _, _ in spans), spans
        assert events['host'][increment] == 1, events
        assert events['host'].get(cumulative, 0) == int(momentum is None), events
        assert observed == (1 if momentum is None else None), observed
        assert probe.cpu().num_batches_tracked.item() == 1
        violations = fallback_violations({'1': events}, 1)
        if with_other:
            assert events['host'][unknown] == 1, events
            assert violations and other.cpu().item() == 1
        else:
            assert not violations and not events['cpu'], events
    print('BatchNorm counter identity, zero D2H, no dispatch, cumulative read and negative route PASS')


if __name__ == '__main__':
    main(Path(sys.argv[1]), sys.argv[2:])
