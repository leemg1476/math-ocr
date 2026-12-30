"""Read a 180ppi scan locally. Optionally export page-specific glyph estimates."""
from adaptive import *
from seven import Seven
from calibrate import Plus
from region import Region
from gridocr import Grid
def gallery(target,samples):
    from PIL import ImageDraw, ImageFont
    # Entries are first-pass estimates. Low-support labels can be wrong.
    a=sorted(samples,key=lambda t:(-t[2],t[0]))
    if not a:raise ValueError("이 입력에는 복원할 한글 표본이 충분하지 않습니다.")
    ncols=min(10,len(a))
    rows=(len(a)+ncols-1)//ncols
    img=Image.new('RGB',(ncols*104+24,rows*120+66),'#EDF2F5')
    dr=ImageDraw.Draw(img)
    f=ImageFont.truetype(str(fast.base.FONTS/'malgun.ttf'),16)
    title=ImageFont.truetype(str(fast.base.FONTS/'malgunbd.ttf'),18)
    dr.text((16,12),'페이지별 글자 추정치  ·  인식 후보와 관측 횟수',font=title,fill='#183747')
    for i,(label,data,count) in enumerate(a):
        x=13+i%ncols*104;y=52+i//ncols*120
        dr.rectangle((x,y,x+98,y+114),fill='white')
        q=Image.fromarray(np.rint(np.clip((1-data)*255,0,255)).astype('uint8'))
        img.paste(q.resize((72,72),Image.Resampling.BILINEAR),(x+15,y+8))
        dr.text((x+49,y+95),f'{label}   ×{count}',font=f,anchor='mm',fill='#006958' if count>1 else '#5D6D79')
    img.save(target,format='PNG')
def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--profile',type=Path,help='페이지 인쇄 특성 JSON')
    parser.add_argument('--atlas',type=Path,help='중간 템플릿과 후보별 표본 수 PNG')
    parser.add_argument('--mode',choices=['v8','v8-optical','v7.2','v7.2-optical','v7.1','v7.1-optical','v7','v7-optical','v6','v6-optical'],default='v8')
    args=parser.parse_args()
    if not args.input.is_file():parser.error('입력 파일을 찾지 못했습니다.')
    paths=[f.resolve() for f in (args.input,args.output,args.atlas,args.profile) if f]
    if len(set(paths))!=len(paths):parser.error('입력과 모든 출력은 서로 다른 경로여야 합니다.')
    if args.atlas and not args.mode.startswith('v6'):parser.error('템플릿은 v6에서만 지원합니다.')
    view=read(args.input)
    if view is None:parser.error('이미지를 해석하지 못했습니다.')
    prior='optical' not in args.mode
    rec=Grid(prior=prior) if args.mode.startswith('v8') else Region(prior=prior) if args.mode.startswith('v7.2') else Plus(prior=prior) if args.mode.startswith('v7.1') else Seven(prior=prior) if args.mode.startswith('v7') else Adaptive(prior=prior,export=bool(args.atlas))
    text=rec.page(view)
    if args.output:args.output.write_text(text,encoding='utf-8')
    else:print(text)
    if args.profile:args.profile.write_text(json.dumps(rec.info,indent=2),encoding='utf-8')
    if args.atlas:
        if rec.samples:gallery(args.atlas,rec.samples)
        else:
            import sys
            print('인식 완료. 표본 부족으로 템플릿을 내보내지 않았습니다.',file=sys.stderr)
if __name__=='__main__':main()

