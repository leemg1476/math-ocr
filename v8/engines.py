import os
for k in ('OMP_NUM_THREADS','OMP_THREAD_LIMIT','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import cv2,numpy as np
from PIL import Image
import fast, time
cv2.setNumThreads(1)
ROOT=Path(__file__).resolve().parent.parent
CACHE=ROOT/'newcache'
def read(path):
    return cv2.imdecode(np.fromfile(path,dtype=np.uint8),cv2.IMREAD_GRAYSCALE)
