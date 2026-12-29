"""Size and CPU latency of the FP32 and INT8 models. The FP32 model uses random weights: they do not affect either figure."""
import torch,time,statistics as st,io,warnings
import torch.nn as nn, torch.ao.quantization as tq
warnings.filterwarnings('ignore')
class M(nn.Module):
    def __init__(s,q):
        super().__init__(); s.q=q
        if q: s.quant=tq.QuantStub(); s.dequant=tq.DeQuantStub()
        L=[]; c=3
        for o in (32,64,128,256): L+=[nn.Conv2d(c,o,3,padding=1),nn.ReLU(),nn.MaxPool2d(2)]; c=o
        s.features=nn.Sequential(*L)
        r=[nn.Flatten(),nn.Linear(9216,1024),nn.ReLU(),nn.Linear(1024,256),nn.ReLU(),nn.Linear(256,136)]
        s.regressor=nn.Sequential(*r,*([] if q else [nn.Sigmoid()]))
    def forward(s,x):
        if s.q: return torch.sigmoid(s.dequant(s.regressor(s.features(s.quant(x)))))
        return s.regressor(s.features(x))
torch.backends.quantized.engine='fbgemm'
f=M(False).eval()
q=M(True); q.train()
tq.fuse_modules_qat(q,[[f'features.{i}',f'features.{i+1}'] for i in (0,3,6,9)]+[['regressor.1','regressor.2'],['regressor.3','regressor.4']],inplace=True)
q.qconfig=tq.get_default_qat_qconfig('fbgemm'); tq.prepare_qat(q,inplace=True); q(torch.rand(2,3,96,96)); q=tq.convert(q.eval())
print(q.load_state_dict(torch.load('models/quantized_qat_cnn.pth',map_location='cpu',weights_only=True)))
for n,m in(('fp32',f),('int8',q)):
    b=io.BytesIO(); torch.save(m.state_dict(),b); print(n,'MB',b.tell()/1e6)
for t in (1,4):
    torch.set_num_threads(t)
    for bs in (1,64):
        x=torch.rand(bs,3,96,96)
        for rep in range(2):
          for n,m in(('fp32',f),('int8',q)):
            with torch.no_grad():
                for _ in range(5): m(x)
                T=[]
                for _ in range(200 if bs==1 else 8): a=time.perf_counter(); m(x); T.append(time.perf_counter()-a)
            print(t,bs,n,round(st.median(T)*1e3,2),'ms')
print(torch.__version__)
