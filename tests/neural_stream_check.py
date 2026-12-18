"""Compare the two CPU storage paths exactly on local deterministic tensors."""
from pathlib import Path
import os
import sys
import tempfile
from unittest.mock import patch

import torch
from safetensors.torch import save_file
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools/neural'))
from sd15_torch import Layers, StreamWeights


def main(tmp):
    path = tmp/'fixture.safetensors'
    rng = torch.Generator().manual_seed(841)
    tensors = {
        'a.weight':torch.randn((5,4,3,3),generator=rng,dtype=torch.float16),
        'a.bias':torch.randn(5,generator=rng),
        'b.weight':torch.randn((8,5),generator=rng,dtype=torch.float16),
        'n.weight':torch.randn(8,generator=rng),
        'n.bias':torch.randn(8,generator=rng)
    }
    save_file(tensors,str(path))
    x = torch.randn((2,4,7,8),generator=rng)
    def run(mode):
        with patch.dict(os.environ,{'NEX_CPU_WEIGHTS':mode}):
            model = Layers(path,'cpu')
            if mode=='stream':
                assert isinstance(model.w,StreamWeights)
                assert model.w.source['a.weight'].dtype==torch.float16
                first = model.w['a.weight']
                assert first.dtype==torch.float32
                assert first.is_contiguous(memory_format=torch.channels_last)
                assert first.data_ptr()!=model.w['a.weight'].data_ptr()
            y = model.conv(x,'a')
            z = model.linear(y.permute(0,2,3,1),'b')
            return y,z,model.norm(z,'n')
    for a,b in zip(run('eager'),run('stream')):
        assert torch.equal(a,b)
    for mode,device in [('typo','cpu'),('stream','cuda')]:
        try:
            with patch.dict(os.environ,{'NEX_CPU_WEIGHTS':mode}):
                Layers(path,device)
        except ValueError:
            continue
        raise AssertionError('invalid weights mode')
    print('PASS bitwise eager/stream convolution, bias-free linear and layer norm, bad mode and backend')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    with tempfile.TemporaryDirectory() as folder:
        main(Path(folder))
