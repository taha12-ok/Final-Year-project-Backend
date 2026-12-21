import os, sys, json, glob, numpy as np
sys.path.insert(0, '/root/repos/be'); os.environ['ORT_THREADS']='1'
from PIL import Image
import onnx_engine as oe, scan_check as sc, gate
G='/root/gatedata'
def files(d, sub):
    return sorted(f for f in glob.glob(f'{G}/{d}/{sub}/*') if f.lower().endswith(('.png','.jpg','.jpeg')))
SETS=[]
P='prateek-kalwar-95_Bone-Fracture-Multi-Region-X-ray/Bone_Fracture_Binary_Classification/test'
SETS+= [('fracture','frac_internal',f,'Fractured') for f in files('',P+'/fractured')]
SETS+= [('fracture','frac_internal',f,'Not Fractured') for f in files('',P+'/not fractured')]
SETS+= [('fracture','frac_external_FracAtlas',f,'Fractured') for f in files('marvY-O_FracAtlas','images/Fractured')]
SETS+= [('fracture','frac_external_FracAtlas',f,'Not Fractured') for f in files('marvY-O_FracAtlas','images/Non_fractured')]
S='SartajBhuvaji_Brain-Tumor-Classification-DataSet/Testing'
for sub,lab in [('glioma_tumor','Glioma'),('meningioma_tumor','Meningioma'),('no_tumor','No Tumor'),('pituitary_tumor','Pituitary')]:
    SETS+= [('brain','brain_sartaj_testing',f,lab) for f in files('',S+'/'+sub)]
SETS+= [('brain','brain_external_navoneel',f,'Tumor(any)') for f in files('MohamedAliHabib_Brain-Tumor-Detection','yes')]
SETS+= [('brain','brain_external_navoneel',f,'No Tumor') for f in files('MohamedAliHabib_Brain-Tumor-Detection','no')]
K='yildirimozal_Kidney_stone_detection/Dataset'
for split in ['Train','Test']:
    SETS+= [('kidney','kidney_external_yildirim',f,'Stone') for f in files('',f'{K}/{split}/Kidney_stone')]
    SETS+= [('kidney','kidney_external_yildirim',f,'Normal') for f in files('',f'{K}/{split}/Normal')]
shard,n=int(sys.argv[1]),int(sys.argv[2])
rows=SETS[shard::n]
out=[]
for i,(m,ds,f,lab) in enumerate(rows):
    try:
        im=Image.open(f); im.load(); im=im.convert('RGB')
    except Exception as e:
        continue
    g=gate.run_gate(im,None,'',use_cnn=False)
    pre=oe.forward_with_features(m,im)
    chk=sc.check(m,pre['pooled'],m)
    pred,conf,heat,logits=oe.run_inference(m,im,1.0,pre=pre)
    out.append(dict(model=m,ds=ds,file=f.replace(G+'/',''),label=lab,colour_reject=g['status']=='rejected',
                    scan=chk['status'],p_own=chk['p_own'],looks=chk['looks_like'],
                    logits=[float(x) for x in logits],pred=oe.MODELS[m]['classes'][pred]))
    if i%100==0: print(shard,i,len(rows),flush=True)
json.dump(out,open(f'res_{shard}.json','w'))
print('done',shard,len(out))
