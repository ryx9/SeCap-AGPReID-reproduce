#!/usr/bin/env python3
"""Local SeCap app: gallery retrieval, annotated video, and live cameras."""
import argparse, io, json, re, secrets, shutil, subprocess, sys, threading, time, traceback
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT=Path(__file__).resolve().parents[1]; DEMO=Path(__file__).resolve().parent
STATIC=DEMO/'web'; OUT=DEMO/'outputs'; EXT={'.jpg','.jpeg','.png','.webp','.bmp'}

class ReID:
 def __init__(self,cfg,ck): self.cfg_path,self.ck,self.model,self.lock=cfg,ck,None,threading.Lock()
 def load(self):
  if self.model:return
  if not self.cfg_path.is_file() or not self.ck.is_file(): raise RuntimeError('Missing model artifacts. Run `uv run python demo/setup_artifacts.py`.')
  if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
  import numpy as np,torch
  from PIL import Image
  from fastreid.config import get_cfg
  from fastreid.modeling import build_model
  from fastreid.utils.checkpoint import Checkpointer
  cfg=get_cfg();cfg.merge_from_file(str(self.cfg_path));cfg.defrost();cfg.MODEL.BACKBONE.PRETRAIN=False;cfg.MODEL.DEVICE='cuda' if torch.cuda.is_available() else 'cpu';cfg.freeze()
  self.np,self.torch,self.Image,self.cfg=np,torch,Image,cfg;self.model=build_model(cfg).eval();Checkpointer(self.model).load(str(self.ck))
 def embed(self,images):
  with self.lock:
   self.load(); xs=[]
   for im in images:
    im=im[:,:,::-1];im=self.np.asarray(self.Image.fromarray(im).resize((self.cfg.INPUT.SIZE_TEST[1],self.cfg.INPUT.SIZE_TEST[0]),self.Image.Resampling.BICUBIC),dtype='float32');xs.append(self.torch.from_numpy(im.transpose(2,0,1).copy()))
   with self.torch.inference_mode(): f=self.model({'images':self.torch.stack(xs).to(next(self.model.parameters()).device)})
   return self.torch.nn.functional.normalize(f,dim=1).cpu()
 def paths(self,paths):
  import cv2
  out=[]
  for n in range(0,len(paths),24):
   good=[(p,cv2.imread(str(p))) for p in paths[n:n+24]];good=[x for x in good if x[1] is not None]
   if good: out+=list(zip([x[0] for x in good],self.embed([x[1] for x in good])))
  return out

class Gallery:
 def __init__(self,reid):self.reid,self.cache,self.lock=reid,{},threading.Lock()
 def get(self,raw,limit=2000):
  root=Path(raw).expanduser().resolve()
  if not root.exists():raise ValueError(f'Gallery does not exist: {root}')
  files=[root] if root.is_file() else sorted(x for x in root.rglob('*') if x.suffix.lower() in EXT)[:limit]
  if not files:raise ValueError('Gallery contains no supported images.')
  key=(str(root),len(files),max(x.stat().st_mtime_ns for x in files))
  with self.lock:
   if key not in self.cache:
    pairs=self.reid.paths(files);self.cache={key:([x[0] for x in pairs],self.reid.torch.stack([x[1] for x in pairs]))}
   return self.cache[key]

class Detector:
 def __init__(self,w):self.w,self.model,self.lock=w,None,threading.Lock()
 def run(self,frame):
  with self.lock:
   if self.model is None:
    from ultralytics import YOLO
    self.model=YOLO(self.w)
   r=self.model(frame,classes=[0],conf=.25,verbose=False)[0]
  return [] if r.boxes is None else [(tuple(map(int,b)),float(c)) for b,c in zip(r.boxes.xyxy.cpu().numpy(),r.boxes.conf.cpu().numpy())]

JOBS={};JLOCK=threading.Lock()
def new_job(**d):
 ident=secrets.token_urlsafe(8);d.update(status='queued',stop=threading.Event())
 with JLOCK:JOBS[ident]=d
 return ident
def job(i):
 with JLOCK:return JOBS.get(i)
def images(raw,limit=100):
 p=Path(raw).expanduser().resolve()
 if not p.exists():raise ValueError(f'Path does not exist: {p}')
 return [p] if p.is_file() else sorted(x for x in p.rglob('*') if x.suffix.lower() in EXT)[:limit]
def fields(body,ctype):
 m=re.search(r'boundary=(?:"([^"]+)"|([^;\s]+))',ctype or '')
 if not m:raise ValueError('Expected a form submission.')
 ans,files={},{}
 b=(m.group(1) or m.group(2)).encode()
 for part in body.split(b'--'+b):
  part=part.lstrip(b'\r\n')
  if not part or part.startswith(b'--'):continue
  h,sep,v=part.partition(b'\r\n\r\n')
  if not sep:continue
  if v.endswith(b'\r\n'):v=v[:-2]
  n=re.search(rb'name="([^"]+)"',h)
  if not n:continue
  key=n.group(1).decode('utf-8','replace')
  fn=re.search(rb'filename="([^"]*)"',h)
  if fn:
   name=fn.group(1).decode('utf-8','replace')
   if name:files.setdefault(key,[]).append((name,v))
  else:ans[key]=v
 return ans,files
def save_uploads(items,dest,limit=None):
 dest.mkdir(parents=True,exist_ok=True);saved,names=[],{}
 for idx,(raw_name,data) in enumerate(items):
  clean=Path(raw_name.replace('\\','/')).name
  if not clean or Path(clean).suffix.lower() not in EXT:continue
  target=(dest/f'{idx:04d}_{clean}').resolve();target.write_bytes(data);saved.append(target);names[target]=raw_name
  if limit and len(saved)>=limit:break
 return saved,names

def recognize(frame,gallery,model):
 import cv2
 reid=MODELS[model];files,feat=GALLERIES[model].get(gallery);boxes=DETECTOR.run(frame);crops=[];keep=[];h,w=frame.shape[:2]
 for (x1,y1,x2,y2),conf in boxes:
  x1,y1,x2,y2=max(0,x1),max(0,y1),min(w,x2),min(h,y2);crop=frame[y1:y2,x1:x2]
  if crop.size:crops.append(crop);keep.append(((x1,y1,x2,y2),conf))
 if not crops:return []
 out=[]
 for (box,conf),emb in zip(keep,reid.embed(crops)):
  scores=(emb.unsqueeze(0)@feat.T).squeeze();i=int(reid.torch.argmax(scores));out.append((box,files[i],float(scores[i])))
 return out
def _box_iou(a,b):
 ix1,iy1,ix2,iy2=max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])
 inter=max(0,ix2-ix1)*max(0,iy2-iy1)
 if inter<=0:return 0.0
 ua=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
 return inter/ua if ua>0 else 0.0
def footage_reid(frame,model,state):
 """Assign persistent local identities from this footage; no gallery required."""
 reid=MODELS[model];boxes=DETECTOR.run(frame);crops=[];keep=[];h,w=frame.shape[:2]
 for (x1,y1,x2,y2),conf in boxes:
  x1,y1,x2,y2=max(0,x1),max(0,y1),min(w,x2),min(h,y2)
  if x2-x1<24 or y2-y1<24:continue
  crop=frame[y1:y2,x1:x2]
  if crop.size:crops.append(crop);keep.append((x1,y1,x2,y2))
 if not crops:return []
 embs=reid.embed(crops);refs=state['refs'];candidates=[];assigned_det={};assigned_trk=set()
 for di,(box,emb) in enumerate(zip(keep,embs)):
  for ti,trk in enumerate(refs):
   sim=max(float(trk['ema']@emb),*(float(v@emb) for v in trk['views']))
   iou=_box_iou(box,trk['box'])
   if sim>=.38 or (iou>=.30 and sim>=.25):candidates.append((sim+.15*iou,sim,di,ti))
 for _,sim,di,ti in sorted(candidates,reverse=True):
  if di in assigned_det or ti in assigned_trk:continue
  assigned_det[di]=(ti,sim);assigned_trk.add(ti)
  trk=refs[ti];trk['box']=keep[di];emb=embs[di]
  if sim>=.42:
   trk['ema']=reid.torch.nn.functional.normalize(.85*trk['ema']+.15*emb,dim=0)
   if max(float(v@emb) for v in trk['views'])<.88:
    trk['views']=trk['views'][:1]+trk['views'][1:][-4:]+[emb]
 output=[]
 for di,(box,emb) in enumerate(zip(keep,embs)):
  if di in assigned_det:ti,score=assigned_det[di]
  else:refs.append({'ema':emb,'views':[emb],'box':box});ti,score=len(refs)-1,1.0
  output.append((box,f'Person {ti+1}',score))
 return output
def draw(frame,hits,start,n):
 import cv2
 for (x1,y1,x2,y2),p,s in hits:
  col=(0,210,0) if s>=.38 else (0,165,255);cv2.rectangle(frame,(x1,y1),(x2,y2),col,2);cv2.putText(frame,f'{p} | ReID {s:.2f}',(x1,max(18,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,.5,col,2)
 cv2.rectangle(frame,(8,8),(520,67),(0,0,0),-1);cv2.putText(frame,f'SeCap ReID | people {len(hits)} | FPS {n/max(time.time()-start,.001):.1f}',(18,35),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),2);cv2.putText(frame,'label = best gallery identity / cosine similarity',(18,58),cv2.FONT_HERSHEY_SIMPLEX,.43,(220,220,220),1)
def process(i,live=False):
 import cv2
 j=job(i);j['status']='running';src=int(j['source']) if live and j['source'].isdigit() else j['source'];cap=cv2.VideoCapture(src)
 if not cap.isOpened():j.update(status='failed',error=f'Cannot open source: {src}');j['stop'].set();return
 fps=cap.get(cv2.CAP_PROP_FPS) or 25;w,h=int(cap.get(3)),int(cap.get(4));total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));writer=None;raw_target=target=None
 if not live:
  target=OUT/'videos'/f'{i}.mp4';raw_target=OUT/'videos'/f'{i}.raw.mp4';target.parent.mkdir(parents=True,exist_ok=True);writer=cv2.VideoWriter(str(raw_target),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
 start=time.time();n=0
 try:
  while not j['stop'].is_set():
   ok,frame=cap.read()
   if not ok:break
   # Publish a frame before the first detector/model load so the browser never
   # appears stuck while CUDA weights initialize.
   if live and n == 0:
    preview=frame.copy();cv2.putText(preview,'Initializing detector and SeCap ReID…',(18,35),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,255,255),2)
    ok,buf=cv2.imencode('.jpg',preview,[cv2.IMWRITE_JPEG_QUALITY,85]);j['jpeg']=buf.tobytes() if ok else None;j['progress']='initializing model'
   hit=footage_reid(frame,j['model'],j['tracks']);draw(frame,hit,start,n+1);n+=1;j['progress']=f'{n}/{total or "?"} frames'
   if live:
    ok,buf=cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,85]);j['jpeg']=buf.tobytes() if ok else None
   else:writer.write(frame)
  if writer:writer.release();writer=None
  if not live and raw_target and raw_target.is_file():
   ffmpeg=shutil.which('ffmpeg')
   if ffmpeg:
    j['progress']='encoding H.264'
    subprocess.run([ffmpeg,'-y','-i',str(raw_target),'-vf','pad=ceil(iw/2)*2:ceil(ih/2)*2','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(target)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    raw_target.unlink(missing_ok=True)
   else:raw_target.replace(target)
   j['output']=str(target)
  j['status']='stopped' if j['stop'].is_set() else 'complete'
 except Exception as e:
  traceback.print_exc();j.update(status='failed',error=str(e));j['stop'].set()
 finally:
  cap.release()
  if writer:writer.release()

class App(SimpleHTTPRequestHandler):
 def __init__(self,*a,**kw):super().__init__(*a,directory=str(STATIC),**kw)
 def reply(self,status,data):
  raw=json.dumps(data).encode();self.send_response(status);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
 def form(self):
  n=int(self.headers.get('Content-Length','0'))
  if not 0<n<=512*1024*1024:raise ValueError('Upload must be below 512 MB.')
  return fields(self.rfile.read(n),self.headers.get('Content-Type'))
 def do_GET(self):
  u=urlparse(self.path);q=parse_qs(u.query)
  if u.path=='/api/health':return self.reply(200,{'models':{k:{'checkpoint':str(v.ck),'loaded':bool(v.model)} for k,v in MODELS.items()}})
  if u.path=='/api/cameras':
   import cv2
   found=[]
   for index in range(8):
    cap=cv2.VideoCapture(index)
    if cap.isOpened():
     ok,_=cap.read()
     if ok:found.append({'source':str(index),'name':f'Local webcam {index}'})
    cap.release()
   return self.reply(200,{'cameras':found,'note':'Attached webcams are detected automatically. Add RTSP URLs manually.'})
  if u.path=='/api/job':
   j=job(q.get('id',[''])[0]);return self.reply(200,{k:v for k,v in j.items() if k not in ('stop','jpeg','tracks')} if j else {'error':'Unknown job'})
  if u.path.startswith('/api/download/'):
   j=job(u.path.rsplit('/',1)[-1]);p=Path(j.get('output','')) if j else None
   if not p or not p.is_file():return self.reply(404,{'error':'Output is not ready.'})
   self.send_response(200);self.send_header('Content-Type','video/mp4');self.send_header('Content-Length',str(p.stat().st_size));self.end_headers();shutil.copyfileobj(p.open('rb'),self.wfile);return
  if u.path.startswith('/api/live/'):
   j=job(u.path.split('/')[3]);
   if not j:return self.reply(404,{'error':'Unknown camera.'})
   self.send_response(200);self.send_header('Content-Type','multipart/x-mixed-replace; boundary=f');self.end_headers()
   while not j['stop'].is_set() and j.get('status') in ('queued','running'):
    if j.get('jpeg'):
     self.wfile.write(b'--f\r\nContent-Type: image/jpeg\r\n\r\n'+j['jpeg']+b'\r\n');self.wfile.flush()
    time.sleep(.08)
   return
  if u.path=='/':self.path='/index.html'
  return super().do_GET()
 def do_POST(self):
  try:
   f,uploads=self.form()
   if self.path=='/api/search':
    name=f.get('model',b'cargo').decode().lower();reid=MODELS.get(name)
    if not reid:raise ValueError('Choose CARGO or LAGPeR.')
    max_g=int(f.get('max_gallery',b'2000'));run_dir=OUT/'uploads'/secrets.token_urlsafe(8);names={}
    q_up,g_up=uploads.get('query_files',[]),uploads.get('gallery_files',[])
    if q_up:
     qs,q_names=save_uploads(q_up,run_dir/'query',limit=100);names.update(q_names)
     if not qs:raise ValueError('Query contains no supported images.')
    elif f.get('query_path'):qs=images(f.get('query_path',b'').decode())
    else:raise ValueError('Select at least one query image.')
    if g_up:
     gs,g_names=save_uploads(g_up,run_dir/'gallery',limit=max_g);names.update(g_names)
     if not gs:raise ValueError('Gallery contains no supported images.')
     files,feat=GALLERIES[name].get(str(run_dir/'gallery'),max_g)
    elif f.get('gallery_path'):files,feat=GALLERIES[name].get(f.get('gallery_path',b'').decode(),max_g)
    else:raise ValueError('Select at least one gallery image.')
    r=[]
    for p,e in reid.paths(qs):
     s=(e@feat.T).squeeze(0);idx=reid.torch.argsort(s,descending=True)[:10].tolist();r.append({'query':names.get(p.resolve(),str(p)),'matches':[{'path':names.get(files[x].resolve(),str(files[x])),'score':round(float(s[x]),4)} for x in idx]})
    return self.reply(200,{'gallery_images':len(files),'results':r})
   if self.path in ('/api/video','/api/live'):
    model=f.get('model',b'cargo').decode().lower()
    if model not in MODELS:raise ValueError('Choose CARGO or LAGPeR.')
    v_up=uploads.get('video_file',[])
    if v_up and not self.path.endswith('live'):
     up_dir=OUT/'uploads';up_dir.mkdir(parents=True,exist_ok=True);sources=[]
     for fn,data in v_up:
      target=(up_dir/f'{secrets.token_urlsafe(6)}_{Path(fn).name}').resolve();target.write_bytes(data);sources.append(str(target))
    else:sources=[x.strip() for x in f.get('sources',f.get('source',b'')).decode().splitlines() if x.strip()]
    if not sources:raise ValueError('Provide one camera source per line.' if self.path.endswith('live') else 'Select a video file.')
    ids=[]
    for src in sources:
     i=new_job(source=src,model=model,tracks={'refs':[]},kind='live' if self.path.endswith('live') else 'video');ids.append(i);threading.Thread(target=process,args=(i,self.path.endswith('live')),daemon=True).start()
    return self.reply(202,{'ids':ids})
   if self.path=='/api/stop':
    j=job(f.get('id',b'').decode());j['stop'].set() if j else None;return self.reply(200,{'stopped':bool(j)})
   self.reply(404,{'error':'Unknown endpoint.'})
  except Exception as e:traceback.print_exc();self.reply(400,{'error':str(e)})
 def log_message(self,fmt,*a):print('[web] '+fmt%a)

def main():
 p=argparse.ArgumentParser();p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=8000);p.add_argument('--cargo-config',type=Path,default=DEMO/'artifacts/cargo/config.yaml');p.add_argument('--cargo-checkpoint',type=Path,default=DEMO/'artifacts/cargo/model_best.pth');p.add_argument('--lagper-config',type=Path,default=DEMO/'artifacts/lagper/config.yaml');p.add_argument('--lagper-checkpoint',type=Path,default=DEMO/'artifacts/lagper/model_best.pth');p.add_argument('--detector',default='yolo11n.pt');a=p.parse_args()
 global MODELS,DETECTOR,GALLERIES;MODELS={'cargo':ReID(a.cargo_config,a.cargo_checkpoint),'lagper':ReID(a.lagper_config,a.lagper_checkpoint)};DETECTOR=Detector(a.detector);GALLERIES={k:Gallery(v) for k,v in MODELS.items()};OUT.mkdir(exist_ok=True);print(f'http://{a.host}:{a.port}');ThreadingHTTPServer((a.host,a.port),App).serve_forever()
if __name__=='__main__':main()
