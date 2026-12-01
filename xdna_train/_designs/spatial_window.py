"""Bounded direct spatial-window engine. Descriptors are affine across a wave."""
from dataclasses import dataclass

NAME = 'spatial_window'
BIAS_NAME = 'spatial_window_bias'
TILE_ROWS = 16
WINDOW_ROWS = 288


def spatial_window_bias_engine():
    return spatial_window_engine(with_bias=True)


def spatial_window_engine(*,with_bias=False):
    import numpy as np
    from ml_dtypes import bfloat16
    from aie.dialects.aiex import v8bfp16ebs8
    import conv3x3w as cw
    from kernel_declarations import KernelSpec, declare_kernels
    from shared_program import ImageEngine, PreparedEngine
    from window_stage import BoundWindowCore, PARAMETERS, window_storage

    name=BIAS_NAME if with_bias else NAME
    core, memory, _ = window_storage(tile_rows=TILE_ROWS, window_rows=WINDOW_ROWS, stage_name=name)
    def prepare():
        flags = ('-O2', '-I{include}', '-DDIM_M={rows}', '-DDIM_K=64', '-DDIM_N=64', '-DWIN_R={window}')
        mac='spatial_window_bias_mac' if with_bias else 'spatial_window_mac'
        zero='zero_spatial_bias_tile' if with_bias else 'zero_spatial_tile'
        mac_flags=flags+('-DSPATIAL_WINDOW_ONLY',)+(('-DSPATIAL_BIAS',f'-Dspatial_window_mac={mac}') if with_bias else ())
        specs=(KernelSpec(zero, ('c',),flags+('-DZERO_ONLY',f'-Dzero_kernel_bf16={zero}')),
               KernelSpec(mac, ('a','b','c','i32','rtp','i32'),mac_flags))
        if with_bias: specs+=(KernelSpec('spatial_window_bias',('a','b','c','rtp'),mac_flags),)
        kernels = declare_kernels(cw.KERNEL_SRC, {
            'a': np.ndarray[(WINDOW_ROWS, cw.K_STEP), np.dtype[bfloat16]],
            'b': np.ndarray[(cw.K_STEP, cw.N//8), np.dtype[v8bfp16ebs8]],
            'c': np.ndarray[(TILE_ROWS, cw.N), np.dtype[bfloat16]],
            'rtp': np.ndarray[(PARAMETERS+1,), np.dtype[np.int32]], 'i32': np.int32,
        }, {'include': cw.default_aie_kernels(), 'rows': TILE_ROWS, 'window': WINDOW_ROWS}, specs, kept=())
        for kernel in kernels.values():
            kernel.resolve()
        from window_stage import EnteredDispatch
        def bind(binding, placement, column, row, done):
            worker=BoundWindowCore(binding, placement.core.stage(name), kernels, None, None, None, None, done)
            return lambda: worker.emit(EnteredDispatch())
        return PreparedEngine(tuple(kernels.values()), bind)
    return ImageEngine(name, 'resident-bands', core, memory, 32+4*(PARAMETERS+1), PARAMETERS, 1, prepare)


@dataclass(frozen=True)
class SpatialStream:
    batch: int
    height: int
    width: int
    kernel: int
    stride: int
    padding: int
    in_stride: int
    cin: int
    cout: int
    advance: int
    bands: str
    dilation: int = 1

    def describe(self,*,with_bias=False):
        from mapped_weight_pack import compact_key
        import numpy as np
        from ml_dtypes import bfloat16
        from aie.dialects.aiex import v8bfp16ebs8
        import conv3x3w as cw
        from window_stream import create_window_stream
        span = (self.kernel-1)*self.dilation+1
        if (min(self.batch,self.height,self.width,self.kernel,self.stride,self.cin,self.cout) < 1 or
                self.kernel > 4 or self.dilation not in (1,2,4) or not 0 <= self.padding < span or
                self.in_stride not in (64,128) or self.cin > 64 or self.cout > 128 or
                self.advance < 0 or self.advance*self.in_stride//2 >= 1<<20):
            raise ValueError('invalid direct spatial window geometry')
        oh=(self.height+2*self.padding-span)//self.stride+1
        ow=(self.width+2*self.padding-span)//self.stride+1
        if min(oh,ow)<1:
            raise ValueError('empty spatial convolution result')
        step=cw.ROWS*cw.COLS*TILE_ROWS
        groups=(self.batch*(oh+2)*(ow+2)+step-1)//step
        fields=self.bands.split(',')
        if not 1<=len(fields)<=4:
            raise ValueError('spatial window supports at most four resident waves')
        waves=[]
        read=0
        for field in fields:
            parts=field.split(':')
            if len(parts)!=1+cw.COLS or any(not part.isdecimal() or len(part)>7 or str(int(part))!=part for part in parts):
                raise ValueError('invalid spatial wave envelope')
            count,*bases=map(int,parts)
            if not 1<=count<=64:
                raise ValueError('invalid spatial hardware repeat count')
            read=max(read,max(bases)+(count-1)*self.advance+cw.ROWS-1+WINDOW_ROWS)
            waves.append((count,bases))
        if sum(n for n,_ in waves)!=groups or read*self.in_stride*2>=1<<28:
            raise ValueError('spatial wave table differs from the raster extent')
        x_elements=read*self.in_stride
        c_elements=groups*step*cw.N
        taps=self.kernel*self.kernel+int(with_bias)
        b_elements=taps*cw.K_STEP*cw.N//8
        param=[]
        for row in range(cw.ROWS):
            for col in range(cw.COLS):
                words={0:groups,21:self.advance,cw.RTP_BDROP:0}
                words.update(enumerate((self.height,self.width,oh,ow,self.kernel,self.stride,self.padding,
                                        (col*cw.ROWS+row)*TILE_ROWS,self.dilation,0,0,self.batch,
                                        ((self.cin+31)//32)*4,((self.cout+15)//16)*2),start=6))
                end=0
                for i,(count,bases) in enumerate(waves):
                    end+=count
                    words[54+2*i]=end
                    words[55+2*i]=bases[col]+row
                param.append(list(words.items()))
        rec=cw.ScheduleRecorder()
        first=0
        for count,bases in waves:
            group=rec.task_group()
            rec.fill(('B',0),'b',cw.TensorAccessPattern((b_elements,),0,[count,1,1,b_elements],[0,0,0,1]),group)
            for col,base in enumerate(bases):
                at=cw.TensorAccessPattern((x_elements,),base*self.in_stride,[count,cw.ROWS,WINDOW_ROWS,cw.K_STEP],
                                           [self.advance*self.in_stride,self.in_stride,self.in_stride,1])
                ct=cw.TensorAccessPattern((c_elements,),(first*step+col*cw.ROWS*TILE_ROWS)*cw.N,
                                           [count,1,cw.ROWS*TILE_ROWS,cw.N],[step*cw.N,0,cw.N,1])
                rec.fill(('A',col),'x',at,group)
                rec.drain(('C',col),'c',ct,group,wait=True)
            rec.finish_task_group(group)
            first+=count
        bf=lambda n: np.ndarray[(n,),np.dtype[bfloat16]]
        b_type=np.ndarray[(b_elements,),np.dtype[v8bfp16ebs8]]
        schedule=cw.StreamSchedule(bf(x_elements),b_type,bf(c_elements),bf(1),bf(1),(),None,param,rec.ops,
                                   interleave_c=True)
        opts=dict(schedule=schedule,stage_name=BIAS_NAME if with_bias else NAME,tile_rows=TILE_ROWS,window_rows=WINDOW_ROWS,
                  groups=groups,wp=ow+2,chunks=1,in_cin=self.in_stride,slots=1)
        # Shared interval tables are safe to reuse only for identical wave and tensor geometry.
        prefix='_'.join(str(getattr(self,k)) for k in ('batch','height','width','kernel','stride','padding','in_stride','cin','cout','advance'))
        if self.dilation != 1:
            prefix += f'_d{self.dilation}'
        return prefix+'_'+compact_key(self.bands),opts
