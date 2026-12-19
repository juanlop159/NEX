"""Offline fit. Only the generated Iris shot is an input. No subject photographs."""
import argparse
import json
from pathlib import Path
import numpy as np

from depth_keys import load_key,read_spec,validate_prefix,lineage
from depth_take import Sequence
from latent_mix import candidates
from parallax import plan
from render import HERE,digest
from worker import require


def sequence(folder,nex):
    data = json.loads((folder/'keys.json').read_bytes())
    ident = data['identity']
    spec = ident['job']
    clock = plan(nex,spec)
    validate_prefix(folder,data,lineage(spec,nex,ident['backend'],ident['tokenization'],clock),True)
    return Sequence(spec,clock,{r['tick']:load_key(folder,r)[0] for r in data['records'][1:]})


def examples(seq):
    step = seq.spec['stride']
    for a,b in [(1,1),(1,3),(3,1)]:
        for i in range(a,len(seq.keys)-b):
            k = i*step
            x,z = candidates(seq,k,k-a*step,k+b*step)
            yield x,z,seq.residuals[k]


def fit(args):
    import torch
    from torch import nn
    torch.set_num_threads(1)
    torch.manual_seed(1547)
    seq = sequence(args.keys,args.nex)
    require(seq.spec==read_spec(HERE/'shots/iris.json'),'training split must be Iris')
    x,z,y = (np.stack(v) for v in zip(*examples(seq)))
    inputs = torch.from_numpy(x.reshape(-1,10))
    def tiles(a):
        return torch.from_numpy(a.reshape(-1,32,2,32,2,*a.shape[3:]).swapaxes(2,3)
                                .reshape(-1,4,*a.shape[3:]))
    opts,target = tiles(z),tiles(y)
    net = nn.Sequential(nn.Linear(10,12),nn.ReLU(),nn.Linear(12,3),nn.Softmax(dim=-1))
    optimizer = torch.optim.Adam(net.parameters(),lr=.012)
    for _ in range(650):
        idx = torch.randint(len(inputs),(1024,))
        weights = net(inputs[idx])
        error = (weights[:,None,:,None]*opts[idx]).sum(2)-target[idx]
        loss = (100*error).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with args.out.open('x') as f:
        json.dump([p.detach().flatten().tolist() for p in net.parameters()],f,separators=(',',':'))
        f.write('\n')
    print(json.dumps(dict(split='iris',seed=1547,torch=torch.__version__,windows=len(x),
          tiles=len(inputs),steps=650,params=sum(p.numel() for p in net.parameters()),
          keys_sha256=digest(args.keys/'keys.json'),model_sha256=digest(args.out)),indent=2))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('keys','nex','out'):
        p.add_argument('--'+k,type=Path,required=True)
    fit(p.parse_args())
