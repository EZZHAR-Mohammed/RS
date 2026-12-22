def shaped(observed,diversity,penalty,model,cfg):
    bonus=cfg['lambda'] if model not in ('E1','E2') else 0.
    cost=cfg['beta'] if model in ('E4','E5','E6','E7') else 0.
    return observed+bonus*diversity-cost*penalty
