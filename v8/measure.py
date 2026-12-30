"""Recognition process. Only read images, optical index and optional character counts."""
from adaptive import *
from seven import Seven
from calibrate import Plus
from region import Region
from competitors import Tess,PP
import sys,gc,hashlib
RESULT=ROOT/'v8res'
def bench(phase,loops=3,ids=None):
    specs=json.loads((ROOT/'v8'/('holdout.json' if phase=='new' else 'final.json')).read_text(encoding='utf-8-sig'))
    pagepaths={}
    for rec in specs:
        n=rec['id']
        if ids and n not in ids:continue
        p=ROOT/f'scanpages/{n}.png'
        assert hashlib.sha256(p.read_bytes()).hexdigest()==rec['sha256_png'],n
        pagepaths[n]=p
    RESULT.mkdir(exist_ok=True)
    cfg={}
    methods=[('v72',Region),('tess',Tess),('pp',PP)]
    if phase in ('v8','new'):
        from gridocr import Grid
        if phase=='v8':methods=[]
        methods.append(('v8',Grid))
    elif phase!='base':raise ValueError(phase)
    for key,f in methods:
        t=time.perf_counter()
        cfg[key]=f()
        print(key,'init',round(time.perf_counter()-t,3),flush=True)
    # separate non-benchmark warm up
    from PIL import ImageDraw,ImageFont
    im=Image.new('L',(508,76),255)
    ImageDraw.Draw(im).text((8,12),'테스트 123 Sample',font=ImageFont.truetype('malgun.ttf',31),fill=0)
    for e in cfg.values():e.page(np.asarray(im))
    for j in range(loops):
        for i,(n,p) in enumerate(pagepaths.items()):
            names=list(cfg)
            k=(i+j)%len(cfg)
            for key in names[k:]+names[:k]:
                gc.collect()
                engine=cfg[key]
                t=time.perf_counter();u=time.process_time()
                s=engine.page(read(p))
                wall_ms=(time.perf_counter()-t)*1000
                cpu_ms=(time.process_time()-u)*1000
                d=dict(profile=getattr(engine,"info",{}),method=key,id=n,trial=j+1,text=s,wall_ms=round(wall_ms,3),cpu_ms=round(cpu_ms,3))
                (RESULT/f'{key}_{n}_{j+1}.json').write_text(json.dumps(d,ensure_ascii=False),encoding='utf-8')
                print(j+1,key,n,len(s),round(wall_ms,1),flush=True)
if __name__=='__main__':
    bench(sys.argv[1],int(sys.argv[2]),sys.argv[3:])
