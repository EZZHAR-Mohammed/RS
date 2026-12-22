
import numpy as np
import pytest
import torch

from ai_engine.rec_lab.bridge import decide, state
from ai_engine.rec_lab.common import config, folder, read, root
from ai_engine.rec_lab.data.batches import Catalogue, Transitions, candidates
from ai_engine.rec_lab.data.verify import verify
from ai_engine.rec_lab.evaluation.metrics import ci, session
from ai_engine.rec_lab.models.cql import loss
from ai_engine.rec_lab.models.encoder import Interest
from ai_engine.rec_lab.models.saturation import AHSA, diversity
from ai_engine.rec_lab.reward import shaped
from ai_engine.rec_lab.training.engine import load, setup, train


@pytest.fixture(scope='module')
def lab():
    setup(42)
    base=root(False)
    cfg=config('data')|config('baseline')|config('smoke')
    cat=Catalogue(base)
    return base,cfg,cat,Transitions(base,'train',cfg,10000)


def test_fixture_clean(lab):
    base,cfg,cat,ds=lab
    assert verify(False)["partitions"]["train"]=={"transitions":768,"errors":0}
    m=read(base/'audit.json')
    t=m['tables']['big']
    assert (t['duplicates'],t['invalid_duration'],t['missing_time'],t['ambiguous'],t['kept'])==(1,2,1,2,959)
    assert m['mode']=='fixture'
    assert cat.nodes[24].sum()==0 and cat.weights[1,0].sum()==1
    split=read(base/'split_manifest.json')['split']
    assert split['train']['last_ts']<split['val']['first_ts']<=split['val']['last_ts']<split['test']['first_ts']
    assert cat.pop.sum()==ds.n==768
    assert cat.meta['global_q95']==pytest.approx(np.quantile(ds.x[:,8].numpy(),.95))
    assert (ds.x[ds.x[:,5]==19,7]==1).all()
    s=ds.state(torch.arange(ds.n))
    assert (s['hist'][ds.x[:,2]==ds.x[:,6]]==0).all()
    assert s['terminal'][-1]


def test_state_current_feedback_cannot_leak(lab):
    _,cfg,cat,ds=lab
    enc=Interest(cat,cfg)
    ix=torch.tensor([0,8])
    s=ds.state(ix)
    z,g=enc.state(s)
    s['y'].fill_(1.23)
    s['action'].zero_()
    assert torch.equal(enc.state(s)[0],z)
    assert z.shape==(2,cfg['d']) and torch.isfinite(z).all()
    assert ((g>=0)&(g<=1)).all()
    s['feedback'][s['hist']==0]=100.
    assert torch.equal(enc.state(s)[0],z)


def test_causal_exposure_tau_and_gradients(lab):
    _,cfg,cat,_=lab
    ahsa=AHSA(cat,cfg,'E7')
    enc=Interest(cat,cfg)
    ids=torch.tensor([[1,24]])
    empty=state([])
    z,e,_,h,_=enc(empty,ids)
    assert ahsa(empty,ids,z,e,h)[2].sum()==0
    def run(t):
        s=state([dict(video_id=0,normalized=.4,elapsed_seconds=t)])
        return ahsa(s,ids,z,e,h)
    pred,pen,exposure,tau,_,_=run(15)
    assert (exposure[0,0]>run(300)[2][0,0]).all()
    assert exposure[0,1].sum()==0
    assert (tau[0,0]>=15).all() and (tau<=3600).all()
    assert (pred<=h.sigmoid()).all() and (pen>=0).all() and (pen<=1).all()
    pred.sum().backward()
    assert ahsa.delta.weight.grad[cat.nodes[1,0,0]].abs()>0
    assert ahsa.profile.weight.grad.abs().sum()>0
    assert ahsa.shrink()>=0
    d=diversity(cat,empty,ids,h.sigmoid())
    assert (d>=0).all() and (d<=1).all() and d[0,1]==0
    assert torch.equal(shaped(pred,d,pen,'E2',cfg),pred)


def test_manual_double_q_mask_and_detach():
    q=torch.tensor([[1.,2.,500.],[1.,2.,4.]],requires_grad=True)
    mask=torch.tensor([[True,True,False],[True,False,False]])
    online=torch.tensor([[3.,5.,6.],[3.,4.,5.]],requires_grad=True)
    future=torch.tensor([[10.,4.,99.],[8.,9.,10.]],requires_grad=True)
    total,td,cql=loss(q,torch.zeros(2,dtype=torch.long),mask,torch.ones(2),torch.tensor([False,True]),online,future,mask,.5,.3)
    assert td.item()==pytest.approx(.75)
    assert cql.item()==pytest.approx(np.log1p(np.exp(1))/2)
    total.backward()
    assert future.grad is None and online.grad is None and q.grad[0,2]==0
    assert torch.isfinite(total)
    _,zero,_=loss(q,torch.tensor([0,0]),mask,torch.ones(2),torch.tensor([False,False]),online,future,~torch.ones_like(mask),.9,0)
    assert zero==0
    with pytest.raises(ValueError):
        loss(q,torch.tensor([2,0]),mask,torch.ones(2),mask[:,0],online,future,mask,.9,0)


def test_sampling(lab):
    _,cfg,cat,ds=lab
    a=ds.x[:25,1].long()
    panel=candidates(cat.available,a,12,torch.Generator().manual_seed(2))
    assert (panel[:,0]==a).all() and all(len(x.unique())==12 for x in panel)
    assert ci([1.,1.,1.],42,100)==(1.,1.,1.)
    with pytest.raises(ValueError):
        folder('../escape')


def test_train_reload_replay(lab,tmp_path,monkeypatch):
    from ai_engine.rec_lab import common
    monkeypatch.setattr(common,'ART',tmp_path)
    train(False,'E7',42,'unit')
    net,m=load('unit',lab[2],False)
    assert not net.training and not any(p.requires_grad for p in net.parameters())
    a=decide(False,'unit',0,[],42,'replay')
    b=decide(False,'unit',0,[],42,'replay')
    assert a['video_id']==b['video_id'] and a['q']==b['q'] and a['source']=='observed'
    assert a['saturation']==0 and a['candidates']==23
    nxt=decide(False,'unit',0,[a],42,'replay')
    assert nxt['video_id']!=a['video_id'] and nxt['candidates']==22
    assert session([a,nxt])['watch_raw']==(a['watch_ratio']+nxt['watch_ratio'])/2
    assert decide(False,'unit',0,[a]*20,42,'replay') is None
    weights=tmp_path/'runs'/'unit'/'checkpoint_best.pt'
    assert weights.is_file()
    weights.write_bytes(b'bad checkpoint')
    with pytest.raises(ValueError):
        load('unit',lab[2],False)
