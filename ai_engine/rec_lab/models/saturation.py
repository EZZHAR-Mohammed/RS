"""Causal window recomputation with current past-only profile; all elapsed times in seconds."""
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class AHSA(nn.Module):
    def __init__(self,cat,cfg,variant:str):
        super().__init__()
        self.cat,self.cfg,self.variant=cat,cfg,variant
        d,n=cfg['d'],len(cat.names)
        self.global_log=nn.Parameter(torch.tensor(math.log(cfg['tau'])))
        self.user=nn.Linear(d,1,bias=False)
        self.profile=nn.Linear(d,8,bias=False)
        self.node=nn.Embedding(n,8,padding_idx=0)
        self.delta=nn.Embedding(n,1,padding_idx=0)
        nn.init.zeros_(self.delta.weight)
        nn.init.normal_(self.node.weight,std=0.03)
        self.head=nn.Sequential(nn.Linear(2*d,d),nn.SiLU(),nn.Linear(d,3))
        nn.init.constant_(self.head[-1].bias,-1.5)

    def shrink(self) -> Tensor:
        weights=(1+self.cat.support[1:]).rsqrt()
        return (self.delta.weight[1:,0].square()*weights).mean()

    def taus(self,z:Tensor) -> Tensor:
        cfg,c=self.cfg,self.cat
        if self.variant in ('E4','E5'):
            return z.new_full((len(z),len(c.names)),cfg['tau'])
        effect=self.delta.weight[:,0]
        if self.variant!='E6':
            effect=effect[c.parents].sum(-1)
        logits=self.global_log+self.user(z)+effect+self.profile(z)@self.node.weight.T
        return logits.clamp(math.log(cfg['tau_min']),math.log(cfg['tau_max'])).exp().clamp(cfg['tau_min'],cfg['tau_max'])

    def forward(self,s,ids,z,e,logits):
        c=self.cat
        k=self.cfg['short']
        past=s['hist'][:,-k:]
        tau=self.taus(z)
        nodes=c.nodes[past].flatten(1)
        elapsed=s['elapsed'][:,-k:,None,None]
        weight=c.weights[past]
        decay=torch.exp(-elapsed/tau.gather(1,nodes).view_as(weight))
        counts=torch.zeros_like(tau).scatter_add(1,nodes,(decay*weight).flatten(1))
        bounded=-torch.expm1(-counts)
        idx=c.nodes[ids]
        weights=c.weights[ids]
        pre=(bounded.gather(1,idx.flatten(1)).view_as(weights)*weights).sum(-1)
        times=(tau.gather(1,idx.flatten(1)).view_as(weights)*weights).sum(-1)
        if self.variant=='E4':
            pre=pre*pre.new_tensor([1,0,0])
        sens=F.softplus(self.head(torch.cat([z[:,None].expand_as(e),e],-1))).clamp_max(5)
        contrib=pre*sens
        estimate=(logits-contrib.sum(-1)).sigmoid()
        penalty=(logits.sigmoid()-estimate).clamp(0,1)
        return estimate,penalty,pre,times,sens,contrib


def diversity(cat,s,ids,p0):
    """Max Jaccard similarity on known roots. Unknown candidates receive no diversity bonus."""
    x=cat.roots[ids]
    h=cat.roots[s['hist'][:,-20:]]
    shared=x@h.transpose(1,2)
    union=x.sum(-1,keepdim=True)+h.sum(-1)[:,None,:]-shared
    return p0*(1-(shared/union.clamp_min(1)).amax(-1))*(x.sum(-1)>0)
