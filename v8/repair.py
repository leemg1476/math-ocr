"""회색조 픽셀과 추정된 글꼴만으로 국소 문자 경계를 재검사한다."""
import numpy as np


UPPER = "\"'‘’“”′″"
MULTI = '"“”″'
DOTS = '.,·ㆍ'
PENALTY = .018

def make_piece(g, left, right, top, bottom, api):
    # 원본에서 직접 자르므로 조각 사이의 회색 픽셀도 보존된다.
    section=g['_page'].crop((left,top,right,bottom))
    bounds=section.point(api.TABLE).getbbox()
    if not bounds:return None
    x,y,r,b=bounds
    img=section.crop(bounds)
    return dict(g,box=(left+x,top+y,left+r,top+b),g=img,w=r-x,h=b-y,
                d=float(np.asarray(img).mean()/255))

def known_label(g,engine):
    c,e=g.get('prediction',engine.memo[g['key']])
    px=g['px64']/64
    top=(g['box'][1]-g['y'])/px
    # 점의 모양이 같은 글꼴에서는 세로 위치가 결정적이다.
    if g['h']<.32*px and g['w']<.26*px and not (top<.37 and c in UPPER):
        c=',' if g['h']>=1.55*g['w'] else '·' if top<.57 else '.'
    return c,e

def part_cost(g):
    return g['prediction'][1]+PENALTY

def choose_symbol(api,book,g,chars):
    sz=g['px64']
    a=np.asarray(g['g'],dtype='f')
    choices=[(api.loss(book.face,sz,a,c),c) for c in chars
             if api.face_at(book.face,sz).get_char_index(ord(c))]
    if not choices:return '?',1.
    loss,c=min(choices)
    return c,loss

def combine(api,engine,found,parts):
    g=parts[0]
    px=g['px64']/64
    x=g['box'][0];r=parts[-1]['box'][2]
    if r-x>1.13*px:return
    y=min(p['box'][1] for p in parts)
    b=max(p['box'][3] for p in parts)
    if max(q['box'][0]-p['box'][2] for p,q in zip(parts,parts[1:]))>.37*px:return
    small=b-y<.47*px
    if small:
        if max(p['w'] for p in parts)>.29*px:return
        if max(p['box'][1] for p in parts)-y>.13*px:return
        if max(p['box'][3] for p in parts)-min(p['box'][3] for p in parts)>.14*px:return
        if y-g['y']<.32*px and len(parts)==2 and r-x<.54*px:
            candidates=MULTI
        elif y-g['y']>.28*px and len(parts)==3:
            candidates='…'
        else:return
    else:
        if b-y<.48*px or min(p['w'] for p in parts)>.57*px:return
        if max(p['prediction'][1] for p in parts)<.06:return
        candidates=None
    big=max(parts,key=lambda p:p['w']*p['h'])
    joint=make_piece(big,x,r,y,b,api)
    if joint is None:return
    book=engine.full[found[big['group']][0].face]
    if candidates:
        c,d=choose_symbol(api,book,joint,candidates)
    else:
        c,d=next(api.read_batch([joint],book))
    # 작은 오차 차이만으로 별개의 구두점을 합치지 않는다.
    if d>(.075 if small else .13):return
    if small and d>np.mean([p['prediction'][1] for p in parts])+.012:return
    joint.update(prediction=(c,d),action='merge',parts=[p['box'] for p in parts])
    return joint

def cuts(g):
    """글자의 양 끝을 피하면서 수직 잉크량이 가장 작은 경계를 찾는다."""
    a=np.asarray(g['g'],dtype='f')
    h,w=a.shape
    col=a.sum(0)
    q=np.minimum(col[1:],col[:-1])+.25*np.maximum(col[1:],col[:-1])
    q+=np.minimum(a[:,1:],a[:,:-1]).sum(0)
    bound=max(2,round(.08*g['px64']/64))
    gaps=np.flatnonzero(np.diff(np.r_[0,(a.max(0)<62),0])).reshape(-1,2)
    candidates=[int((i+j)//2) for i,j in gaps if i>=bound and j<=w-bound]
    if candidates:return candidates
    for j in np.argsort(q):
        j=int(j)+1
        if not bound<=j<=w-bound:continue
        if all(abs(k-j)>1 for k in candidates):candidates.append(j)
        if len(candidates)>=6:break
    # 비대칭 글자 폭 및 한 픽셀의 겹침도 고려한다.
    return sorted(set(candidates+[w//2]))

def divide(api,engine,found,g):
    if g['prediction'][1]<.125:return
    g=dict(g,px64=g['_em'])
    px=g['px64']/64
    if g['h']<.45*px or g['w']<.34*px:return
    x,y,r,b=g['box']
    book=engine.full[found[g['group']][0].face]
    edges=[x]+[x+u for u in cuts(g)]+[r]
    choices={}
    for i,l in enumerate(edges[:-1]):
        for j in range(i+1,len(edges)):
            rr=edges[j]
            if not .07*px<=rr-l<=1.10*px or (l==x and rr==r):continue
            p=make_piece(g,l,rr,y,b,api)
            if p is None or p['h']<.38*px:continue
            choices[i,j]=p
    if not choices:return
    pieces=list(choices.values())
    for p,pred in zip(pieces,api.read_batch(pieces,book)):
        p.update(prediction=pred,action='split',parts=[g['box']])
    best={0:(0.,[])}
    for (i,j),p in choices.items():
        if i not in best or p['prediction'][1]>.125:continue
        before,path=best[i]
        cost=before+part_cost(p)
        if j not in best or cost<best[j][0]:best[j]=(cost,path+[p])
    result=best.get(len(edges)-1)
    if result and result[0]+.015<part_cost(g):return result[1]

def revise(api,engine,found,line):
    """동적 계획법으로 원래 경계, 합치기, 분할 중 전체 오차가 가장 작은 경로를 선택한다."""
    for g in line:
        c,d=known_label(g,engine)
        px=g['px64']/64
        if g['h']<.47*px and g['w']<.51*px and g['box'][1]-g['y']<.33*px:
            book=engine.full[found[g['group']][0].face]
            symbol,e=choose_symbol(api,book,g,UPPER)
            if e<.12 and e<=d+.001:c,d=symbol,e
        g['prediction']=(c,d)
    n=len(line)
    dp=[float('inf')]*(n+1)
    path=[None]*(n+1)
    dp[0]=0.
    def offer(start,end,proposal):
        cost=dp[start]+sum(part_cost(p) for p in proposal)
        if cost+1e-8<dp[end]:
            dp[end]=cost
            path[end]=(start,proposal)
    for i,g in enumerate(line):
        offer(i,i+1,[g])
        separate=divide(api,engine,found,g)
        if separate:offer(i,i+1,separate)
        # 잘못된 이전 경계가 두 연속 글자에 걸친 경우 창 전체를 다시 나눈다.
        if i+1<n and g['prediction'][1]>.15 and line[i+1]['prediction'][1]>.15:
            right=line[i+1]
            x,y,r,b=g['box']
            l,t,s,v=right['box']
            if g['group']==right['group'] and 1.05*g['line']<s-x<2.5*g['line'] and l-r<.32*g['line']:
                window=make_piece(g,x,s,min(y,t),max(b,v),api)
                if window is not None:
                    trial=divide(api,engine,found,window)
                    if trial:
                        for p in trial:
                            p.update(action='resegment',parts=[g['box'],right['box']])
                        offer(i,i+2,trial)
        for j in range(i+2,min(i+3,n)+1):
            if line[j-1]['box'][2]-g['box'][0]>1.13*g['px64']/64:break
            combined=combine(api,engine,found,line[i:j])
            if combined:offer(i,j,[combined])
    result=[]
    while n:
        n,step=path[n]
        result.extend(reversed(step))
    return result[::-1]
