import json, glob, math, numpy as np, collections
R=[r for f in sorted(glob.glob('res_*.json')) for r in json.load(open(f))]
T={'fracture':0.4713,'brain':0.5943,'kidney':0.2893}
CL={'fracture':['Fractured','Not Fractured'],'brain':['Glioma','Meningioma','No Tumor','Pituitary'],'kidney':['Cyst','Normal','Stone','Tumor']}
def softmax(z,t=1.0):
    z=np.array(z)/t; z=z-z.max(); e=np.exp(z); return e/e.sum()
def wilson(k,n,z=1.96):
    if n==0: return (float('nan'),)*2
    p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d; return (c-h,c+h)
def auc(pos,neg):
    pos=np.array(pos); neg=np.array(neg)
    if len(pos)==0 or len(neg)==0: return float('nan')
    allv=np.concatenate([pos,neg]); ranks=allv.argsort().argsort()+1
    return (ranks[:len(pos)].sum()-len(pos)*(len(pos)+1)/2)/(len(pos)*len(neg))
def ece(conf,correct,bins=10):
    conf=np.array(conf); correct=np.array(correct); e=0
    for i in range(bins):
        m=(conf>i/bins)&(conf<=(i+1)/bins)
        if m.any(): e+=m.mean()*abs(correct[m].mean()-conf[m].mean())
    return e
def fmt(k,n): lo,hi=wilson(k,n); return f"{k/n*100:.1f}% ({k}/{n}, 95% CI {lo*100:.1f}–{hi*100:.1f})"
out=[]
P=lambda s: out.append(s)
by=collections.defaultdict(list)
for r in R: by[r['ds']].append(r)
P(f"Total images evaluated: {len(R)}\n")
for ds,rows in by.items():
    m=rows[0]['model']; cls=CL[m]
    P(f"## {ds}  (model: {m}, n={len(rows)})")
    rej=[r for r in rows if r['colour_reject'] or r['scan']=='rejected']
    P(f"- Input check rejected {len(rej)} ({len(rej)/len(rows)*100:.1f}%); warned {sum(r['scan']=='warned' for r in rows)}")
    for subset_name,sub in [('all images (model alone)',rows),('images that pass the input check',[r for r in rows if r not in rej])]:
        P(f"### {subset_name}: n={len(sub)}")
        if m=='brain' and ds=='brain_external_navoneel':
            tp=sum(r['label']!='No Tumor' and r['pred']!='No Tumor' for r in sub); P_=sum(r['label']!='No Tumor' for r in sub)
            tn=sum(r['label']=='No Tumor' and r['pred']=='No Tumor' for r in sub); N_=sum(r['label']=='No Tumor' for r in sub)
            P(f"- Binary tumour vs no tumour: accuracy {fmt(tp+tn,P_+N_)}")
            P(f"- Sensitivity (tumour found) {fmt(tp,P_)}; specificity {fmt(tn,N_)}")
            pos=[1-softmax(r['logits'])[2] for r in sub if r['label']!='No Tumor']; neg=[1-softmax(r['logits'])[2] for r in sub if r['label']=='No Tumor']
            P(f"- AUC (tumour score = 1 − P(No Tumor)): {auc(pos,neg):.3f}")
        elif m=='kidney':
            for lab in ['Stone','Normal']:
                s=[r for r in sub if r['label']==lab]
                c=collections.Counter(r['pred'] for r in s)
                P(f"- True {lab} (n={len(s)}): predicted {dict(c)}")
            st=[r for r in sub if r['label']=='Stone']; no=[r for r in sub if r['label']=='Normal']
            P(f"- Stone sensitivity (predicted Stone) {fmt(sum(r['pred']=='Stone' for r in st),len(st))}")
            P(f"- Normal specificity (predicted Normal) {fmt(sum(r['pred']=='Normal' for r in no),len(no))}")
            P(f"- Stone-vs-normal accuracy (only Stone/Normal counted as right) {fmt(sum(r['pred']==r['label'] for r in st+no),len(st+no))}")
            pos=[softmax(r['logits'])[2] for r in st]; neg=[softmax(r['logits'])[2] for r in no]
            P(f"- AUC (P(Stone)): {auc(pos,neg):.3f}")
        else:
            k=sum(r['pred']==r['label'] for r in sub); P(f"- Accuracy {fmt(k,len(sub))}")
            if m=='fracture':
                fr=[r for r in sub if r['label']=='Fractured']; nf=[r for r in sub if r['label']=='Not Fractured']
                P(f"- Sensitivity (fracture found) {fmt(sum(r['pred']=='Fractured' for r in fr),len(fr))}")
                P(f"- Specificity {fmt(sum(r['pred']=='Not Fractured' for r in nf),len(nf))}")
                bal=(sum(r['pred']=='Fractured' for r in fr)/max(1,len(fr))+sum(r['pred']=='Not Fractured' for r in nf)/max(1,len(nf)))/2
                P(f"- Balanced accuracy {bal*100:.1f}%")
                P(f"- AUC (P(Fractured)): {auc([softmax(r['logits'])[0] for r in fr],[softmax(r['logits'])[0] for r in nf]):.3f}")
            else:
                for i,c in enumerate(cls):
                    s=[r for r in sub if r['label']==c]; o=[r for r in sub if r['label']!=c]
                    if s: P(f"- {c}: sensitivity {fmt(sum(r['pred']==c for r in s),len(s))}, specificity {sum(r['pred']!=c for r in o)/len(o)*100:.1f}%, AUC {auc([softmax(r['logits'])[i] for r in s],[softmax(r['logits'])[i] for r in o]):.3f}")
                cm=[[sum(r['label']==a and r['pred']==b for r in sub) for b in cls] for a in cls]
                P(f"- Confusion matrix (rows = true {cls}, cols = predicted): {cm}")
            if m=='fracture':
                cm=[[sum(r['label']==a and r['pred']==b for r in sub) for b in cls] for a in cls]
                P(f"- Confusion matrix (rows = true {cls}): {cm}")
        # calibration (top-class conf vs correct), only where labels match classes
        lab_ok=[r for r in sub if r['label'] in cls]
        if lab_ok:
            for name,t in [('T=1 (deployed)',1.0),(f'learned T={T[m]}',T[m])]:
                conf=[softmax(r['logits'],t).max() for r in lab_ok]; corr=[r['pred']==r['label'] for r in lab_ok]
                P(f"- ECE {name}: {ece(conf,corr):.3f}; mean confidence {np.mean(conf)*100:.1f}% vs accuracy {np.mean(corr)*100:.1f}%")
    P("")
open('eval_results.md','w').write("\n".join(out)); print("\n".join(out))
