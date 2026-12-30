import os
for k in ('OMP_NUM_THREADS','OMP_THREAD_LIMIT','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import cv2,numpy as np
from PIL import Image
import time
cv2.setNumThreads(1)
ROOT=Path(__file__).resolve().parent.parent
MODELS=ROOT/'scanmodels'
CACHE=ROOT/'newcache'
def tess():
    import tesserocr
    return tesserocr.PyTessBaseAPI(path=str(MODELS),lang='kor+eng',psm=tesserocr.PSM.AUTO)
def rapid():
    from rapidocr import RapidOCR,LangRec,OCRVersion
    return RapidOCR(params={'Det.model_path':str(MODELS/'det.onnx'),'Rec.model_path':str(MODELS/'kor.onnx'),
        'Det.ocr_version':OCRVersion.PPOCRV5,'Rec.ocr_version':OCRVersion.PPOCRV5,'Rec.lang_type':LangRec.KOREAN,
        'Global.use_cls':False,'Global.log_level':'error','EngineConfig.onnxruntime.intra_op_num_threads':1,
        'EngineConfig.onnxruntime.inter_op_num_threads':1})
def do_tess(t,a,psm=3):
    t.ClearAdaptiveClassifier()
    t.SetPageSegMode(psm)
    t.SetImage(Image.fromarray(a))
    t.SetSourceResolution(180)
    return t.GetUTF8Text().removesuffix('\n')
import numpy as np
def reflow(o):
    if not o.txts:return ''
    parts=[]
    for t,b in zip(o.txts,o.boxes):
        h=np.mean([np.linalg.norm(b[3]-b[0]),np.linalg.norm(b[2]-b[1])])
        parts.append((float(np.mean(b[:,1])),float(min(b[:,0])),float(h),' '.join(t.split())))
    rows=[]
    for y,x,h,t in sorted(parts):
        if not rows or y-np.median([p[0] for p in rows[-1]])>.48*min(h,np.median([p[2] for p in rows[-1]])):rows.append([])
        rows[-1].append((y,x,h,t))
    return '\n'.join(' '.join(p[-1] for p in sorted(line,key=lambda p:p[1]) if p[-1]) for line in rows)


class Tess:
    def __init__(self):self.t=tess()
    def page(self,gray):
        return '\n'.join(' '.join(x.split()) for x in do_tess(self.t,gray).splitlines() if x.strip())
class PP:
    def __init__(self):self.r=rapid()
    def page(self,gray):
        return reflow(self.r(cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)))

