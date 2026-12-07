"""Look for related recordings without inspecting labels, role assignments or scores first."""
from pathlib import Path
import json
import hashlib
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.spatial.distance import cdist

EXP = Path(__file__).resolve().parents[4]
ROOT = EXP.parents[1]
DEST = EXP/'artifacts/draft04/independent_review'
DEST.mkdir(exist_ok=True, parents=True)
EVIDENCE = EXP/'docs/draft04/evidence'
cv2.setNumThreads(1)
rows=pd.read_csv(EVIDENCE/'cohort/full_schedule.csv',keep_default_na=False)
rows=rows[(rows.pre_pose_status=='candidate') & rows.video_path.ne('')]
rows=rows.sort_values(['source_id','first_frame','sequence_id']).groupby('source_id',sort=True).first().reset_index()
thumbs=[]; records=[]; hashes=[]
for row in rows.itertuples():
    cap=cv2.VideoCapture(str(ROOT/row.video_path))
    try:
        panel=[]; ph=[]; timestamps=[]
        for frame in np.rint(np.linspace(row.first_frame-1,row.last_frame-1,3)).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(frame))
            ok,img=cap.read()
            if not ok:break
            img=cv2.resize(img,(144,94),interpolation=cv2.INTER_AREA)
            gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
            dct=cv2.dct(cv2.resize(gray,(32,32)).astype(np.float32))[:8,:8].ravel()[1:]
            ph.append(dct > np.median(dct))
            panel.append(cv2.cvtColor(img,cv2.COLOR_BGR2RGB))
            timestamps.append(int(frame))
        if len(ph)==3:
            hashes.append(ph)
            records.append(dict(source_id=row.source_id,sequence_id=row.sequence_id,frames=timestamps))
            thumbs.append(np.concatenate(panel,axis=1))
    finally:
        cap.release()
bits=np.asarray(hashes);N=len(bits)
# Nearest of three matches per query frame, followed by the worse-direction median.
d=np.rint(cdist(bits.reshape(-1,63), bits.reshape(-1,63),'hamming')*63).astype(int).reshape(N,3,N,3)
d_forward=np.median(d.min(axis=3),axis=1)
distance=np.maximum(d_forward,d_forward.T)
pair_mask=np.triu(np.ones_like(distance,bool),k=1)
candidates=sorted(((distance[i,j],i,j) for i,j in zip(*np.where(pair_mask & (distance<=10)))),key=lambda a:a[0])
roles=pd.read_csv(EVIDENCE/'detection/catalog_roles.csv').set_index('source_id')
pairs=[]
for idx,(dist,i,j) in enumerate(candidates):
    a,b=records[i]['source_id'],records[j]['source_id']
    pairs.append(dict(match_id=idx+1,source_a=a,source_b=b,median_distance=dist,cluster_a=roles.loc[a,'cluster_id'],cluster_b=roles.loc[b,'cluster_id'],outer_a=int(roles.loc[a,'outer_fold']),outer_b=int(roles.loc[b,'outer_fold'])))
for first in range(0,len(candidates),14):
    part=candidates[first:first+14]
    img=Image.new('RGB',(870,116*len(part)),(255,255,255));draw=ImageDraw.Draw(img)
    for k,(dist,i,j) in enumerate(part):
        y=k*116
        for col,z in enumerate((i,j)):
            draw.text((col*435+2,y+2),f"{first+k+1}: {records[z]['source_id']}   d={dist:g}",fill='black')
            img.paste(Image.fromarray(thumbs[z]),(col*435,y+20))
    img.save(DEST/f'candidate_pairs_{first//14:02d}.jpg',quality=89)
out=EVIDENCE/'review'
pd.DataFrame(pairs).to_csv(out/'perceptual_candidates.csv',index=False)
(DEST/'perceptual_frames.json').write_text(json.dumps(records))
print({'candidate_recordings':len(rows),'decoded':N,'pairs':N*(N-1)//2,'flagged':len(candidates),'pages':(len(candidates)+13)//14})
