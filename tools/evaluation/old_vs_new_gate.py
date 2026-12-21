import json,os,sys
sys.path.insert(0,'/root/repos/be')
from PIL import Image
import gate
meta=json.load(open('meta_fracture.json'))
test=[m for m in meta if m[2]=='test']
own={'fracture':('bone','xray','X-ray'),'brain':('brain','mri','Brain MRI'),'kidney':('kidney','ct','CT Scan')}
res={}
for path,c,split,src,_ in test:
    im=Image.open(path).convert('RGB')
    for m,(o,mod,name) in own.items():
        st=gate.run_gate(im,mod,name,use_cnn=True)['status']
        res.setdefault((m,'own' if c==o else c),[]).append(st)
for (m,c),v in sorted(res.items()):
    n=len(v); print(f'{m:8s} {c:7s} n={n:3d} old_shown={(n-v.count("rejected"))/n:.3f} (warned {v.count("warned")/n:.3f})')
