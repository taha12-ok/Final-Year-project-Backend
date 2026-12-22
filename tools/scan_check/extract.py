import json, os, random, sys, numpy as np
sys.path.insert(0, os.path.expanduser('~/repos/be'))
os.environ['ORT_THREADS']='1'
from PIL import Image
import onnx, onnxruntime as ort
import onnx_engine as oe
G=os.path.expanduser('~/gatedata')
sel=json.load(open(f'{G}/sel.json'))
cls_of={'fr':'bone','fa':'bone','br':'brain','kd':'kidney','ch':'chest','fu':'fundus','mm':'mammo','sk':'skin'}
rows=[]; rnd=random.Random(1)
for d,items in sel.items():
    for p,tag in items:
        pre=tag.split('_')[0]; c=cls_of[pre]
        if tag.endswith('_tr'): split='train'
        elif tag.endswith('_te'): split='test'
        else: split='train' if rnd.random()<0.67 else 'test'
        rows.append((f'{G}/{d}/{p}',c,split,d))
P='/home/user/final-year-project-frontend/public/'
for n,c in [('fracture','bone'),('brain','brain'),('kidney','kidney'),('chest','chest'),('eye','fundus'),('skin','skin'),('breast','mammo')]:
    rows.append((P+f'test-{n}.png',c,'demo','demo'))
model=sys.argv[1]
so=ort.SessionOptions(); so.intra_op_num_threads=1; so.inter_op_num_threads=1
am=oe._build_am_graph(model)
sess=ort.InferenceSession(am,so,providers=['CPUExecutionProvider'])
iname=sess.get_inputs()[0].name
X=[];keep=[]
for i,(path,c,split,src) in enumerate(rows):
    try:
        im=Image.open(path); im.load(); im=im.convert('RGB')
    except Exception as e:
        print('skip',path,e); continue
    outs=sess.run(None,{iname:oe.preprocess(im,oe.input_size(model))})
    f=outs[-1][0]
    X.append(f.mean(axis=(1,2)).astype(np.float32)); keep.append((path,c,split,src,outs[0][0].tolist()))
    if i%200==0: print(model,i,len(rows),flush=True)
np.save(f'feat_{model}.npy',np.stack(X)); json.dump(keep,open(f'meta_{model}.json','w'))
print('done',model,len(X))
