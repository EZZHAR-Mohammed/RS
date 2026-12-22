"""Synthetic data for contract tests only. No scientific use."""
import csv

from .acquire import RAW


def fixture() -> None:
    path=RAW.parent/'fixture'
    path.mkdir(exist_ok=True,parents=True)
    for small in (False,True):
        with (path/('small_matrix.csv' if small else 'big_matrix.csv')).open('w',newline='',encoding='utf8') as f:
            w=csv.writer(f)
            w.writerow(['user_id','video_id','play_duration','video_duration','time','date','timestamp','watch_ratio'])
            for u in range(8):
                for t in range(23 if small else 120):
                    item=(t+u)%24 if small else (7*t+u)%24
                    dur=5000+item*800
                    secs=1600000000+u+18*t+3600*(t//30)+int(small)*30000
                    play=(t*5113+u*975)%int(dur*1.6)
                    w.writerow([u,item,play,dur,None,None,secs,play/dur])
            if not small:
                w.writerows([[0,0,0,5000,None,None,1600000000,0],[0,2,-1,5,None,None,1600000005,-.2],
                    [0,1,0,0,None,None,1600000006,0],[0,3,1,5,None,None,None,.2],
                    [0,4,0,100,None,None,1600000018,0]])
