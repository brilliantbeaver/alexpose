"""Screen every catalog interval with sufficient clock support for cross-upload matches."""
import json
import time
import hashlib
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from PIL import Image,ImageDraw

EXP=Path(__file__).resolve().parents[4]
ROOT=EXP.parents[1]
OUT=EXP/'artifacts/draft04/independent_review'
PUBLIC=EXP/'docs/draft04/evidence/review'
cv2.setNumThreads(1)


def phash(x):
    z=cv2.resize(cv2.cvtColor(x,cv2.COLOR_BGR2GRAY),(32,32),interpolation=cv2.INTER_AREA)
    d=cv2.dct(z.astype(np.float32))[:8,:8].ravel()[1:]
    return d>np.median(d)


def run():
    started=time.monotonic()
    schedule=EXP/'docs/draft04/evidence/cohort/full_schedule.csv'
    rolespath=EXP/'docs/draft04/evidence/detection/catalog_roles.csv'
    roles=pd.read_csv(rolespath).set_index('source_id')
    rows=pd.read_csv(schedule,keep_default_na=False).query("pre_pose_status=='candidate'")
    records=[]; signatures=[]; mirrors=[]; thumbs=[]
    for source,group in rows.groupby('source_id'):
        cap=cv2.VideoCapture(str(ROOT/group.iloc[0].video_path))
        try:
            for row in group.sort_values('first_frame').itertuples():
                panel=[]
                frames=np.rint(np.linspace(row.first_frame-1,row.last_frame-1,5)[1:4]).astype(int)
                for number in frames:
                    cap.set(cv2.CAP_PROP_POS_FRAMES,int(number))
                    ok,im=cap.read()
                    if not ok:break
                    panel.append(cv2.resize(im,(120,72),interpolation=cv2.INTER_AREA))
                if len(panel)!=3:continue
                signatures.append([phash(v) for v in panel]);mirrors.append([phash(v[:,::-1]) for v in panel])
                records.append((source,row.sequence_id,frames.tolist()))
                thumbs.append(np.concatenate(panel,axis=1))
        finally:cap.release()
    a=np.array(signatures)
    ids=np.array([row[0] for row in records]);n=len(a)
    nearest={}
    for mode,b in [('direct',a),('mirrored',np.array(mirrors))]:
        for i in range(0,n,65):
            blk=a[i:i+65]
            d=cdist(blk.reshape(-1,63),b.reshape(-1,63),'hamming').reshape(len(blk),3,n,3)
            f=np.median(d.min(axis=3),axis=1)
            r=np.median(d.min(axis=1),axis=2)
            dist=np.rint(np.maximum(f,r)*63)
            accept=(dist<=11) & (ids[i:i+len(blk),None]<ids[None,:])
            for x,y in zip(*np.where(accept)):
                if roles.loc[ids[i+x],'cluster_id']==roles.loc[ids[y],'cluster_id']:continue
                key=(ids[i+x],ids[y]); v=(dist[x,y],i+x,y,mode)
                if key not in nearest or v<nearest[key]:nearest[key]=v
    pairs=sorted(nearest.values())
    tab=[]
    for j,(score,x,y,mode) in enumerate(pairs):
        tab.append(dict(match_id=j+1,dist=int(score),mode=mode,source_a=records[x][0],sequence_a=records[x][1],frames_a=json.dumps(records[x][2]),source_b=records[y][0],sequence_b=records[y][1],frames_b=json.dumps(records[y][2])))
    pd.DataFrame(tab).to_csv(PUBLIC/'range_candidates.csv',index=False)
    for j in range(0,len(pairs),12):
        part=pairs[j:j+12]; sheet=Image.new('RGB',(730,95*len(part)),(255,255,255));draw=ImageDraw.Draw(sheet)
        for t,(_,x,y,mode) in enumerate(part):
            for c,v in enumerate([x,y]):
                draw.text((365*c,95*t),f'{1+j+t}. {records[v][0]} ({mode})',fill='black')
                sheet.paste(Image.fromarray(cv2.cvtColor(thumbs[v],cv2.COLOR_BGR2RGB)),(365*c,95*t+17))
        sheet.save(OUT/f'range_pairs_{j//12:02d}.jpg',quality=87)
    result=dict(scheduled=len(rows),decoded=n,uploads=len(set(ids)),unclustered_candidate_pairs=len(pairs),threshold=11,seconds=time.monotonic()-started,sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),schedule,rolespath]})
    (PUBLIC/'range_screen.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
if __name__=='__main__':run()
