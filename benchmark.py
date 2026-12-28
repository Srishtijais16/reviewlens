"""Object-disjoint calibration and testing on photographed COIL-20 objects."""
import json
from io import BytesIO
from PIL import Image, ImageEnhance
from pathlib import Path
import numpy as np
from vision import describe, sample, compare

ROOT = Path(__file__).resolve().parent
VIEWS = [3,6,12,18,24,36]  # 15, 30, 60, 90, 120, 180 degrees

def pairs(ids):
    refs = {i:describe(sample(i,0)) for i in ids}
    rows = []
    for i in ids:
        for view in VIEWS:
            query = describe(sample(i,view))
            for j, ref in refs.items():
                cosine, dhash = compare(ref, query)
                rows.append((i==j, view, cosine, dhash))
    return np.asarray(rows)

def edited_pairs(ids):
    """A single fixed crop, exposure adjustment and JPEG re-encode per reference."""
    refs = {i:describe(sample(i,0)) for i in ids}
    rows=[]
    for i in ids:
        with Image.open(BytesIO(sample(i,0))) as image:
            crop=image.crop((6,6,image.width-6,image.height-6))
            out=BytesIO()
            ImageEnhance.Brightness(crop).enhance(1.15).save(out,"JPEG",quality=72)
        query=describe(out.getvalue())
        for j,ref in refs.items():
            rows.append((i==j,0,*compare(ref,query)))
    return np.asarray(rows)

def metrics(data, col, threshold):
    same = data[:,0].astype(bool)
    accept = data[:,col]>=threshold
    return dict(tp=int(sum(same & accept)), fp=int(sum(~same & accept)),
                tn=int(sum(~same & ~accept)), fn=int(sum(same & ~accept)))

def measure(train,test,col):
    thresholds = sorted(set(train[:,col]) | {1.000001})
    candidates = []
    for t in thresholds:
        m=metrics(train,col,t)
        if m['fp']/(m['fp']+m['tn'])<=.01:
            candidates.append((m['tp'],-m['fp'],t))
    t=float(max(candidates)[2])
    return dict(threshold=t,calibration=metrics(train,col,t),test=metrics(test,col,t),
                by_angle={str(v*5):metrics(test[test[:,1]==v],col,t) for v in VIEWS})

if __name__=="__main__":
    train=pairs(range(1,11))
    test=pairs(range(11,21))
    results={"calibration_ids":[1,10],"test_ids":[11,20],"angles":[v*5 for v in VIEWS],
             "dinov2":measure(train,test,2),"dhash":measure(train,test,3)}
    edits=edited_pairs(range(11,21))
    for col,name in [(2,'dinov2'),(3,'dhash')]:
        results[name]['edited']=metrics(edits,col,results[name]['threshold'])
    (ROOT/"research/results.json").write_text(json.dumps(results,indent=2)+"\n",encoding="utf8")
    print(json.dumps(results))
