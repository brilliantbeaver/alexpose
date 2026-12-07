"""Decode the five pairs of annotated intervals nominated during manual review."""
from pathlib import Path
import hashlib
import csv
import cv2
import numpy as np
from PIL import Image,ImageDraw
import pandas as pd

EXP=Path(__file__).resolve().parents[4]
BASE=EXP/'docs/draft04/evidence'
WORK=EXP/'artifacts/draft04/independent_review'
ROOT=EXP.parents[1]
NOMINATED=[(1841,1972),(1843,1975),(1844,1976),(1880,2049),(1882,2052)]
key=pd.read_csv(BASE/'cohort/full_additional_review_key.csv').set_index('review_id')
interval=pd.read_csv(BASE/'cohort/sequences.csv').set_index('sequence_id')
cv2.setNumThreads(1)

def frames(k):
    r=interval.loc[key.loc[k].sequence_id]; v=cv2.VideoCapture(str(ROOT/r.video_path))
    images=[]
    for i in np.rint(np.linspace(r.first_frame-1,r.last_frame-1,7)).astype(int):
        v.set(cv2.CAP_PROP_POS_FRAMES,int(i)); ok,f=v.read();assert ok
        images.append((int(i),cv2.resize(f,(320,200),interpolation=cv2.INTER_AREA)))
    v.release();return images

panel=Image.new('RGB',(980,205*len(NOMINATED)),'white');draw=ImageDraw.Draw(panel)
for j,(a,b) in enumerate(NOMINATED):
    for h,n in enumerate((a,b)):
        frame=frames(n); y=205*j+h*99
        draw.text((3,y),f'{n}  {key.loc[n].source_id}  {key.loc[n].sequence_id}',fill='black')
        for t,(ix,f) in enumerate(frame):
            im=Image.fromarray(cv2.cvtColor(f,cv2.COLOR_BGR2RGB)).resize((139,82)); panel.paste(im,(140*t,y+15))
panel.save(WORK/'manual_nominations.jpg',quality=93)
print(WORK/'manual_nominations.jpg')
