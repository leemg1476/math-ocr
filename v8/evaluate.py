"""Score only after recognizing images. Ground truth never enters a reader."""
from score_scan import *
from collections import Counter
DIR=ROOT/'v8res'
METHODS=['v72','v8','tess','pp']
GROUPS={'test':'T1 T2 T3 T4 T5 T6','former_blind':'S1 S2','v7added':'N1 N2 N3 N4 N5 R1 R2 R3 S1 S2',
        'upscaled':'X1','old':' '.join(c['id'] for c in CASES if c['id'][0]!='U' and c['id']!='X1'),
        'old25':' '.join(c['id']for c in CASES if c['id'][0]!='U'),
        'new':'U1 U2 U3 U4 U5 U6 U7','academic':'U1 U2 U3','spaceflight':'U4 U7','water':'U5 U6'}
# Legacy rule is preserved exactly for v7 comparisons.
legacy=re.compile(r'[-+]?[0-9]+(?:[.,:/~\-][0-9]+)*(?:%)?')
# Sign and leading decimal are part of a value. For an uncertainty, require a single
# exact expression including its visible spaces. A separated signed cell e.g.
# "1985 ±1.2" stays two fields.
mag=r'(?:[0-9]+(?:[.,:/~\-][0-9]+)*|\.[0-9]+)'
expr=re.compile(r'[+±−∓-]?'+mag+r'(?:[ ]?[±∓][ ]'+mag+r'|[±∓]'+mag+r')?%?')
kinds=('fields','legacy','decimal','comma','sign','pm','clock','negative','positive')
def types(s):
    yield 'fields'
    if '.'in s:yield 'decimal'
    if ','in s:yield 'comma'
    if s[0]in '+−-' or '±'in s or '∓' in s:yield 'sign'
    if '±'in s or '∓'in s:yield 'pm'
    if ':'in s:yield 'clock'
    if s[0] in '-−':yield 'negative'
    if s[0]=='+':yield 'positive'
def exact(r,h,store=None):
    z={k+'_'+t:0 for k in kinds for t in ('ref','out','match')}
    equal=[o for o in L.opcodes(r,h)if o.tag=='equal']
    for pat in [expr,legacy]:
        targets={m.span():m.group()for m in pat.finditer(h)}
        for t in targets.values():
            for k in (types(t)if pat==expr else ['legacy']):z[k+'_out']+=1
        for m in pat.finditer(r):
            i,j=m.span()
            ok=False
            for block in equal:
                if block.src_start<=i and j<=block.src_end:
                    delta=block.dest_start-block.src_start
                    ok=(i+delta,j+delta)in targets
                    break
            for k in (types(m[0])if pat==expr else ['legacy']):
                z[k+'_ref']+=1;z[k+'_match']+=int(ok)
            if store is not None and pat==expr:
                store.append(dict(row=1+r[:i].count('\n'),offset=i,length=j-i,exact=int(ok),classes=' '.join(list(types(m[0]))[1:])))
    return z
def share(a,b):
    return round(100*a/b,4) if b else None
def summary(d):
    z=add(dict(d))
    for k in list(kinds)+['latin','digit','ko']:
        z[k+'_recall']=share(z[k+'_match'],z[k+'_ref'])
        z[k+'_precision']=share(z[k+'_match'],z[k+'_out'])
        z[k+'_f1']=share(2*z[k+'_match'],z[k+'_ref']+z[k+'_out'])
    z['avg_ms']=round(z['wall_ms']/z['inputs'],3)
    z['avg_cpu_ms']=round(z['cpu_ms']/z['inputs'],3)
    return z
def save(name,rows):
    with (DIR/f'{name}.csv').open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def evaluate(number=3,oldonly=0):
    scores={};trials=[];checks=[];edits=[];tables=[]
    for rec in CASES:
        n=rec['id']
        if oldonly and n.startswith('U'):continue
        r=reference(n)
        assert hashlib.sha256(r.encode()).hexdigest()==rec['sha256_reference']
        for method in METHODS:
            runs=[]
            for t in range(1,number+1):
                a=json.loads((DIR/f'{method}_{n}_{t}.json').read_text(encoding='utf8'))
                assert a['method']==method and a['id']==n
                runs.append(a)
                trials.append(dict(id=n,method=method,trial=t,wall_ms=a['wall_ms'],cpu_ms=a['cpu_ms'],sha256=hashlib.sha256(a['text'].encode()).hexdigest()))
            assert len(set(q['text'] for q in runs))==1,(method,n)
            h=norm(runs[0]['text'])
            s=metric(r,h)
            fields=[];s.update(exact(r,h,fields));s['inputs']=1
            checks.extend(dict(id=n,method=method,**info)for info in fields)
            if method=='v8':
                info=runs[0].get('profile')or {}
                tables.append(dict(id=n,**{k:info.get(k)for k in ['grid_rows','lines','alternatives','changed','angle','pitch']}))
            for key in ['wall_ms','cpu_ms']:s[key]=round(st.median(q[key]for q in runs),3)
            scores[n,method]=s
            for op in L.editops(r,h):
                edits.append(dict(id=n,method=method,type=op.tag,ref_idx=op.src_pos,hyp_idx=op.dest_pos,
                ref_class=category(r[op.src_pos])if op.tag!='insert'else'',pred_class=category(h[op.dest_pos])if op.tag!='delete'else''))
    rows=[]
    for group,ids in GROUPS.items():
        if oldonly and 'U'in ids:continue
        for m in METHODS:
            agg=Counter()
            for n in ids.split():agg.update(scores[n,m])
            row=dict(group=group,method=m,**summary(agg))
            rows.append(row)
            if group in ('old','new','former_blind','test'):
                print(group,m,*[row[k]for k in ('n','err','strict','fields_match','fields_ref','fields_recall','fields_f1','legacy_recall','digit_f1','space_f1','LF_f1','avg_ms')])
    save('groups',rows)
    save('per_input',[dict(id=n,method=m,**summary(s))for (n,m),s in scores.items()])
    save('trials',trials);save('field_alignment',checks);save('edits',edits);save('layout',tables)
    print('trials',len(trials),'fields',len(checks))
if __name__=='__main__':evaluate(*map(int,sys.argv[1:]))

