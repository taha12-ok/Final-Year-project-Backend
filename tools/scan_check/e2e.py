import json,os,sys,time,numpy as np
sys.path.insert(0,'/root/repos/be'); os.environ.setdefault('PRELOAD_MODELS','0')
from PIL import Image
import onnx_engine as oe, scan_check as sc, gate
meta=json.load(open('meta_fracture.json'))
test=[m for m in meta if m[2] in('test','demo')]
CL=['bone','brain','kidney','chest','fundus','mammo','skin']
own={'fracture':'bone','brain':'brain','kidney':'kidney'}
res={}
t0=time.time()
for model in own:
    for path,c,split,src,_ in test:
        im=Image.open(path).convert('RGB')
        g=gate.run_gate(im,None,'',use_cnn=False)
        if g['status']=='rejected': st='rejected(colour)'
        else:
            pre=oe.forward_with_features(model,im); r=sc.check(model,pre['pooled'],model); st=r['status']
        key=(model,'own' if c==own[model] else c)
        res.setdefault(key,[]).append(st)
        if split=='demo': print(model,os.path.basename(path),st)
print('secs',time.time()-t0)
for (m,c),v in sorted(res.items()):
    n=len(v); print(f'{m:8s} {c:7s} n={n:3d} passed={v.count("passed")/n:.3f} warned={v.count("warned")/n:.3f} rejected={(n-v.count("passed")-v.count("warned"))/n:.3f}')
