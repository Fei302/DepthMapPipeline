# Minimal RRDBNet (as in BasicSR / Real-ESRGAN, BSD-3) for ONNX export.
import torch, torch.nn as nn, torch.nn.functional as F
class RDB(nn.Module):
    def __init__(s, nf=64, gc=32):
        super().__init__()
        s.conv1=nn.Conv2d(nf,gc,3,1,1); s.conv2=nn.Conv2d(nf+gc,gc,3,1,1); s.conv3=nn.Conv2d(nf+2*gc,gc,3,1,1)
        s.conv4=nn.Conv2d(nf+3*gc,gc,3,1,1); s.conv5=nn.Conv2d(nf+4*gc,nf,3,1,1); s.lrelu=nn.LeakyReLU(0.2,True)
    def forward(s,x):
        x1=s.lrelu(s.conv1(x)); x2=s.lrelu(s.conv2(torch.cat((x,x1),1))); x3=s.lrelu(s.conv3(torch.cat((x,x1,x2),1)))
        x4=s.lrelu(s.conv4(torch.cat((x,x1,x2,x3),1))); x5=s.conv5(torch.cat((x,x1,x2,x3,x4),1)); return x5*0.2+x
class RRDB(nn.Module):
    def __init__(s,nf,gc):
        super().__init__(); s.rdb1=RDB(nf,gc); s.rdb2=RDB(nf,gc); s.rdb3=RDB(nf,gc)
    def forward(s,x): return s.rdb3(s.rdb2(s.rdb1(x)))*0.2+x
class RRDBNet(nn.Module):
    def __init__(s,nb=6,nf=64,gc=32):
        super().__init__()
        s.conv_first=nn.Conv2d(3,nf,3,1,1); s.body=nn.Sequential(*[RRDB(nf,gc) for _ in range(nb)]); s.conv_body=nn.Conv2d(nf,nf,3,1,1)
        s.conv_up1=nn.Conv2d(nf,nf,3,1,1); s.conv_up2=nn.Conv2d(nf,nf,3,1,1); s.conv_hr=nn.Conv2d(nf,nf,3,1,1); s.conv_last=nn.Conv2d(nf,3,3,1,1)
        s.lrelu=nn.LeakyReLU(0.2,True)
    def forward(s,x):
        f=s.conv_first(x); f=f+s.conv_body(s.body(f))
        f=s.lrelu(s.conv_up1(F.interpolate(f,scale_factor=2,mode='nearest')))
        f=s.lrelu(s.conv_up2(F.interpolate(f,scale_factor=2,mode='nearest')))
        return s.conv_last(s.lrelu(s.conv_hr(f)))
m=RRDBNet(); m.load_state_dict(torch.load('anime6b.pth',map_location='cpu',weights_only=True)['params_ema'],strict=True); m.eval()
x=torch.rand(1,3,64,64)
torch.onnx.export(m,x,'realesrgan_x4plus_anime_6b.onnx',input_names=['image'],output_names=['upscaled'],
  dynamic_axes={'image':{0:'b',2:'h',3:'w'},'upscaled':{0:'b',2:'h4',3:'w4'}},opset_version=17,dynamo=False)
import onnxruntime as ort, numpy as np
s=ort.InferenceSession('realesrgan_x4plus_anime_6b.onnx',providers=['CPUExecutionProvider'])
x=np.random.rand(1,3,40,56).astype(np.float32)
o=s.run(None,{'image':x})[0]; t=m(torch.from_numpy(x)).detach().numpy()
print(o.shape, float(np.abs(o-t).max()))
