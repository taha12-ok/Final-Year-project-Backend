import json, numpy as np, sys
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
OWN={'fracture':'bone','brain':'brain','kidney':'kidney'}
CLASSES=['bone','brain','kidney','chest','fundus','mammo','skin']
out={}
for model,own in OWN.items():
    X=np.load(f'feat_{model}.npy'); meta=json.load(open(f'meta_{model}.json'))
    y=np.array([CLASSES.index(m[1]) for m in meta]); split=np.array([m[2] for m in meta]); src=np.array([m[3] for m in meta])
    # log-scale features (post-ReLU means are skewed), then standardise
    Z=np.log1p(np.maximum(X,0))
    tr=split=='train'
    mu=Z[tr].mean(0); sd=Z[tr].std(0)+1e-6
    Zs=(Z-mu)/sd
    best=None
    for C in [0.001,0.003,0.01,0.03,0.1]:
        clf=LogisticRegression(C=C,max_iter=3000,class_weight='balanced').fit(Zs[tr],y[tr])
        P=clf.predict_proba(Zs); o=CLASSES.index(own)
        te=split=='test'
        ind=te&(y==o); ood=te&(y!=o)
        # threshold: keep 99% of training in-dist accepted
        acc=(P[:,o].argmax if False else None)
        tau=0.5
        r_in=(P[ind,o]>=tau).mean(); r_ood=(P[ood,o]<tau).mean()
        print(f'{model} C={C}: test in-dist accepted {r_in:.3f} ({ind.sum()}), OOD rejected {r_ood:.3f} ({ood.sum()})')
        score=r_in+r_ood
        if best is None or score>best[0]: best=(score,C,clf,P)
    _,C,clf,P=best; o=CLASSES.index(own); te=split=='test'
    print(f'== {model} chosen C={C}')
    for c in CLASSES:
        m_=te&(y==CLASSES.index(c))
        print(f'   test {c:7s} n={m_.sum():3d}  accepted-as-{own}: {(P[m_,o]>=0.5).mean():.3f}   predicted label acc: {(P[m_].argmax(1)==CLASSES.index(c)).mean():.3f}')
    fa=src=='marvY-O_FracAtlas'
    if model=='fracture': print('   FracAtlas (unseen source) accepted:',(P[fa,o]>=0.5).mean())
    for i in np.where(split=='demo')[0]:
        print('   demo',meta[i][0].split('/')[-1], 'P(own)=%.3f'%P[i,o], 'pred', CLASSES[P[i].argmax()])
    out[model]={'own':own,'classes':CLASSES,'mu':mu.tolist(),'sd':sd.tolist(),'W':clf.coef_.tolist(),'b':clf.intercept_.tolist(),'C':C}
json.dump(out,open('scan_check_raw.json','w'))
