import torch
import torch.nn.functional as F
from torch import Tensor, nn


class Interest(nn.Module):
    """ID-free semantic projection, long pooling, masked 2-layer GRU and watch head."""
    def __init__(self,cat,cfg):
        super().__init__()
        d=cfg['d']
        self.cat,self.cfg=cat,cfg
        self.categories=nn.Embedding(len(cat.names),8,padding_idx=0)
        self.project=nn.Sequential(nn.Linear(cat.text.shape[1]+25,d),nn.SiLU(),nn.Linear(d,d),nn.LayerNorm(d))
        self.context=nn.Linear(3,d)
        self.gru=nn.GRU(d,d,2,batch_first=True)
        self.cold=nn.Parameter(torch.zeros(d))
        self.fuse=nn.Linear(2*d+1,d)
        self.budget=nn.Linear(1,d)
        self.watch=nn.Sequential(nn.Linear(2*d,d),nn.SiLU(),nn.Linear(d,1))

    def items(self,ids:Tensor) -> Tensor:
        c=self.cat
        if not self.training and hasattr(self,'cache'):
            return self.cache[ids]
        unique,back=torch.unique(ids,return_inverse=True)
        groups=(self.categories(c.nodes[unique])*c.weights[unique,...,None]).sum(-2).flatten(1)
        e=self.project(torch.cat([c.text[unique],groups,c.duration[unique,None]/5],-1))
        return e[back]

    @torch.no_grad()
    def freeze(self):
        self.eval().requires_grad_(False)
        self.cache=torch.cat([self.items(ids) for ids in torch.arange(len(self.cat.items)+1).split(512)])

    def state(self,s:dict) -> tuple[Tensor,Tensor]:
        h=s['hist']
        mask=h!=0
        lengths=mask.sum(-1)
        pos=mask.cumsum(1).float()/self.cfg['long']
        context=torch.stack([s['feedback'],s['elapsed'].log1p()/10,pos],-1)
        tokens=(self.items(h)+self.context(context))*mask[...,None]
        w=mask*torch.exp(-s['elapsed']/1800)
        long=(tokens*w[...,None]).sum(1)/w.sum(-1,keepdim=True).clamp_min(1e-8)
        k=self.cfg['short']
        lens=lengths.clamp_max(k)
        shifts=(torch.arange(k)+k-lens[:,None])%k
        # Right align -> left align. Read only through the last valid token.
        x=tokens[:,-k:].gather(1,shifts[...,None].expand(-1,-1,tokens.shape[2]))
        gru,_=self.gru(x)
        short=gru[torch.arange(len(h)),(lens-1).clamp_min(0)]
        budget=1-s['step'][:,None]/self.cfg['horizon']
        gate=self.fuse(torch.cat([short,long,budget],-1)).sigmoid()
        z=torch.where((lens==0)[:,None],self.cold,gate*short+(1-gate)*long)
        return z+self.budget(budget),gate.mean(-1)

    def forward(self,s:dict,ids:Tensor) -> tuple:
        z,g=self.state(s)
        e=self.items(ids)
        features=torch.cat([z[:,None,:].expand_as(e),e],-1)
        logits=self.watch(features).squeeze(-1)
        rank=(e*z[:,None,:]).sum(-1)/z.size(-1)**0.5
        return z,e,g,logits,rank


class ContextJudge(nn.Module):
    """Separate, non-AHSA watch regression using fixed text and recent logs."""
    def __init__(self,cat):
        super().__init__()
        self.cat=cat
        n=cat.text.size(-1)
        self.net=nn.Sequential(nn.Linear(2*n+4,32),nn.SiLU(),nn.Linear(32,1))

    def forward(self,s,ids):
        c=self.cat
        hist=s['hist'][:,-20:]
        w=(hist!=0)*torch.exp(-s['elapsed'][:,-20:]/120)
        w=w/w.sum(-1,keepdim=True).clamp_min(1)
        profile=(c.text[hist]*w[...,None]).sum(1)
        avg=(s['feedback'][:,-20:]*w).sum(-1)
        x=c.text[ids]
        stats=torch.stack([c.duration[ids]/5,avg[:,None].expand_as(ids),s['step'][:,None].expand_as(ids)/20,
            F.cosine_similarity(x,profile[:,None,:],dim=2)],-1)
        return self.net(torch.cat([x,profile[:,None,:].expand_as(x),stats],-1)).squeeze(-1).sigmoid()
