# ── 0. IMPORTS ──────────────────────────────────────────────────────────────
import os, re, torch, math, time, json, cv2, gc, glob, textwrap
import threading, queue
import numpy as np
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, List
from datetime import datetime
from PIL import Image as PILImage
import base64, io


from ultralytics import YOLO
import supervision as sv

# ── NGROK CONFIG ─────────────────────────────────────────────────────────────

# --- 1. USER CONFIG ---
CFG = dict(
    LITTER_MODEL_PT     = "",  # path to your custom trained YOLO weights
    PERSON_MODEL_PT     = "yolo11n.pt",
    CONFIRMED_DIR       = "incidents/confirmed",
    VISION_MODEL_7B     = "Qwen/Qwen2.5-VL-7B-Instruct",
    VISION_MODEL_3B     = "Qwen/Qwen2.5-VL-3B-Instruct",
    VISION_FRAMES_N     = 3,
    VISION_4BIT         = True,
    VISION_FLASH_ATTN   = True,
    LITTER_CONF         = 0.30,
    PERSON_CONF         = 0.40,
    PERSISTENCE_FRAMES  = 2,
    MIN_LITTER_AREA     = 200,
    MAX_LITTER_AREA     = 15000,
    MAX_ASPECT_RATIO    = 4.0,
    SEED_SECONDS        = 2,
    BUFFER_SECONDS      = 5,
    ALERT_SECONDS_AFTER = 2,
    PROXIMITY_MULT      = 7,
    MIN_ZONE_RADIUS_F   = 0.23,
    CONF_HIGH           = 0.45,
    CONF_LOW            = 0.07,
    BODY_OVERLAP_THRESH = 0.40,
    GROUND_CUTOFF       = 0.45,
    MSE_THRESHOLD       = 40,
    ZONE_IOU_THRESH     = 0.25,
    ZONE_EXPIRY_FRAMES  = 300,
    SUSPECT_COOLDOWN    = 400,
    FRAME_SKIP          = 4,
    VIDEO_FPS           = 30,
    FRAME_SIZE          = 640,
    MAX_FRAMES          = None,
    READER_QUEUE_SIZE   = 32,
    MAX_CLEAR_WAIT_S    = 10,
    YOLO_DEVICE         = "cuda:0" if torch.cuda.is_available() else "cpu",
    VLM_MAX_MEMORY      = {0: "12GiB", 1: "14GiB"},
    ZOOM_PAD_FACTOR     = 2.5,
)

DEFAULT_FLOOR_POLYGON = np.array([
    [40,  620],
    [600, 620],
    [520, 250],
    [120, 250],
], np.int32)


# --- 2. GEOMETRY / FILTERS ---
def centroid(b):   return (b[0]+b[2])/2, (b[1]+b[3])/2
def feet_pos(b):   return (b[0]+b[2])/2, b[3]
def bbox_area(b):  return max(0,b[2]-b[0])*max(0,b[3]-b[1])
def bbox_aspect(b):
    w,h=max(b[2]-b[0],1),max(b[3]-b[1],1); return max(w,h)/min(w,h)

def _iou(a,b):
    ix=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return 0. if not ix else ix/(bbox_area(a)+bbox_area(b)-ix)

def in_zone(pb,lb):
    px,py=feet_pos(pb); lx,ly=centroid(lb)
    r=max((lb[2]-lb[0])*CFG["PROXIMITY_MULT"],
          CFG["FRAME_SIZE"]*CFG["MIN_ZONE_RADIUS_F"])
    return math.hypot(px-lx,py-ly)<=r

def is_overlapping(lb,ptracks):
    cx,cy=(lb[0]+lb[2])/2,(lb[1]+lb[3])/2
    for p in ptracks:
        px1,py1,px2,py2=p["bbox"]
        if (abs((px1+px2)/2-cx)<=(px2-px1)/2+30 and
                abs(py2-cy)<=(py2-py1)/2+30):
            return True
    return False

def is_body_fp(lb,raw_p):
    la=max(bbox_area(lb),1)
    for p in raw_p:
        px1,py1,px2,py2=p["bbox"]
        ix=(max(0,min(lb[2],px2)-max(lb[0],px1))*
            max(0,min(lb[3],py2)-max(lb[1],py1)))
        if ix/la>=CFG["BODY_OVERLAP_THRESH"]: return True
    return False

def is_ground_fallback(lb,ptracks):
    cy=(lb[1]+lb[3])/2
    if ptracks:
        avg_feet=sum(p["bbox"][3] for p in ptracks)/len(ptracks)
        return cy>avg_feet*0.55
    return cy>CFG["FRAME_SIZE"]*CFG["GROUND_CUTOFF"]

def is_in_roi(bbox, polygon):
    if polygon is None:
        return True
    cx  = float((bbox[0]+bbox[2])/2)
    bot = float(bbox[3])
    return cv2.pointPolygonTest(polygon, (cx, bot), False) >= 0

def pixel_delta_ok(buf_snap, litter_bbox, post_frames):
    if not buf_snap or not post_frames:
        return True
    before_frame = buf_snap[max(0, len(buf_snap)//4)].frame
    after_frame  = post_frames[-1]
    x1,y1,x2,y2 = [int(c) for c in litter_bbox]
    H,W = before_frame.shape[:2]
    pad = 15
    rx1,ry1 = max(0,x1-pad), max(0,y1-pad)
    rx2,ry2 = min(W,x2+pad), min(H,y2+pad)
    if rx2<=rx1 or ry2<=ry1:
        return True
    after_rs = cv2.resize(after_frame, (W,H))
    bc = before_frame[ry1:ry2, rx1:rx2].astype(np.float32)
    ac = after_rs[ry1:ry2, rx1:rx2].astype(np.float32)
    if bc.size == 0:
        return True
    mse = float(np.mean((bc-ac)**2))
    return mse >= CFG["MSE_THRESHOLD"]

def frame_ok(f):
    return cv2.cvtColor(f,cv2.COLOR_BGR2GRAY).mean()>25

def suspect_has_cleared(inc, current_p_tracks):
    if inc.suspect_id is None:
        return True
    for p in current_p_tracks:
        if p["track_id"] == inc.suspect_id and in_zone(p["bbox"], inc.litter_bbox):
            return False
    return True

def filter_litter(raw_l, raw_p, ptracks, polygon):
    out=[]
    for d in raw_l:
        b=d["bbox"]
        if bbox_area(b)<CFG["MIN_LITTER_AREA"]:   continue
        if bbox_area(b)>CFG["MAX_LITTER_AREA"]:   continue
        if bbox_aspect(b)>CFG["MAX_ASPECT_RATIO"]: continue
        if is_body_fp(b,raw_p):                    continue
        if polygon is not None:
            if not is_in_roi(b, polygon): continue
        else:
            if not is_ground_fallback(b,ptracks): continue
        out.append(d)
    return out

def parse_polygon(poly_str):
    try:
        pairs = poly_str.strip().split()
        pts   = [tuple(int(v) for v in p.split(",")) for p in pairs]
        if len(pts) >= 3:
            return np.array(pts, np.int32)
    except Exception:
        pass
    return None


# --- 3. DATA STRUCTURES ---
@dataclass
class FrameRec:
    idx:int; frame:np.ndarray
    litter:list=field(default_factory=list)
    persons:list=field(default_factory=list)

class FrameBuffer:
    def __init__(self,fps):
        eff=fps/max(CFG["FRAME_SKIP"],1)
        self.buf=deque(maxlen=int(CFG["BUFFER_SECONDS"]*eff))
    def push(self,idx,f,l,p): self.buf.append(FrameRec(idx,f.copy(),l,p))
    def all(self): return list(self.buf)
    def key_frames(self,n=5):
        recs=list(self.buf)
        if not recs: return []
        idx=np.linspace(0,len(recs)-1,min(n,len(recs)),dtype=int)
        return [recs[i].frame for i in idx]

@dataclass
class Incident:
    timestamp:float; timestamp_str:str; frame_idx:int
    litter_track_id:int; litter_bbox:list; litter_class:str
    confidence:float; band:str
    suspect_id:Optional[int]; suspect_bbox:Optional[list]
    person_scores:dict
    buf_snap:list
    key_frames:list
    grid_bgr:Optional[np.ndarray]=None


# --- 4. INCIDENT DETECTOR ---
class IncidentDetector:
    def __init__(self,buf):
        self.buf=buf; self.reported=set(); self.age={}
        self._seeding=True; self._seed_end=None
        self.zones=[]; self.suspect_last={}

    def tick(self,idx,fps):
        if self._seed_end is None:
            self._seed_end=idx+int(
                CFG["SEED_SECONDS"]*fps/max(CFG["FRAME_SKIP"],1))
        if self._seeding and idx>=self._seed_end:
            self._seeding=False

    def process(self,idx,l_tracks,p_tracks,fps):
        self.tick(idx,fps)
        self.zones=[(b,e) for b,e in self.zones if e>idx]
        incidents=[]
        for lt in l_tracks:
            tid=lt["track_id"]; self.age[tid]=self.age.get(tid,0)+1
            if tid in self.reported: continue
            if self._seeding: self.reported.add(tid); continue
            if any(_iou(lt["bbox"],zb)>CFG["ZONE_IOU_THRESH"]
                   for zb,_ in self.zones):
                self.reported.add(tid); continue
            if (self.age[tid]>=CFG["PERSISTENCE_FRAMES"] and
                    not is_overlapping(lt["bbox"],p_tracks)):
                self.reported.add(tid)
                inc=self._score(idx,lt)
                if inc:
                    if (inc.suspect_id is not None and
                            idx-self.suspect_last.get(inc.suspect_id,-9999)
                            <CFG["SUSPECT_COOLDOWN"]): continue
                    self.suspect_last[inc.suspect_id]=idx
                    self.zones.append((lt["bbox"],idx+CFG["ZONE_EXPIRY_FRAMES"]))
                    incidents.append(inc)
        return incidents

    def _score(self,idx,lt):
        recs=self.buf.all()
        if not recs: return None
        lx,ly=centroid(lt["bbox"])
        vis={}; zone={}; dist={}; last={}
        for rec in recs:
            seen=set()
            for p in rec.persons:
                pid=p["track_id"]
                if pid not in seen: vis[pid]=vis.get(pid,0)+1; seen.add(pid)
                if in_zone(p["bbox"],lt["bbox"]):
                    zone[pid]=zone.get(pid,0)+1; last[pid]=p["bbox"]
                    fx,fy=feet_pos(p["bbox"]); d=math.hypot(fx-lx,fy-ly)
                    if pid not in dist or d<dist[pid]: dist[pid]=d
        fh=recs[:max(len(recs)//2,1)]
        early={p["track_id"] for r in fh for p in r.persons
               if in_zone(p["bbox"],lt["bbox"])}
        zone={k:v for k,v in zone.items() if k in early}
        if not zone: return None
        def sc(pid):
            b=max(zone[pid]/max(vis.get(pid,1),1),min(zone[pid]/2.,1.))
            return b*(0.5+0.5/(1.+(dist.get(pid,999)/100.)))
        best=max(zone,key=sc); conf=min(sc(best),1.)
        if conf<CFG["CONF_LOW"]: return None
        ts=time.time()
        return Incident(
            timestamp=ts,
            timestamp_str=datetime.fromtimestamp(ts).strftime("%H:%M:%S"),
            frame_idx=idx,
            litter_track_id=lt["track_id"], litter_bbox=lt["bbox"],
            litter_class=lt["class_name"], confidence=round(conf,4),
            band="HIGH" if conf>=CFG["CONF_HIGH"] else "MEDIUM",
            suspect_id=best, suspect_bbox=last.get(best),
            person_scores={str(k):round(sc(k),3) for k in zone},
            buf_snap=recs,
            key_frames=self.buf.key_frames(CFG["VISION_FRAMES_N"]),
        )


# --- 5. YOLO HELPERS ---
def load_yolo(model_path):
    m = YOLO(model_path)
    return m

def run_tracker(tracker,raw):
    if not raw: return []
    sv_d=sv.Detections(
        xyxy=np.array([d["bbox"] for d in raw],dtype=float),
        confidence=np.array([d["confidence"] for d in raw],dtype=float),
        class_id=np.array([d["class_id"] for d in raw],dtype=int))
    tracked=tracker.update_with_detections(sv_d); out=[]
    for i in range(len(tracked)):
        tb=tracked.xyxy[i].astype(int).tolist()
        bn,bi,bs=raw[0]["class_name"],raw[0]["class_id"],-1.
        for rd in raw:
            s=_iou(tb,rd["bbox"])
            if s>bs: bs,bn,bi=s,rd["class_name"],rd["class_id"]
        out.append({"bbox":tb,"confidence":float(tracked.confidence[i]),
                    "class_id":bi,"class_name":bn,
                    "track_id":int(tracked.tracker_id[i])})
    return out

def detect(model,frame,conf,classes=None):
    kw=dict(source=frame,conf=conf,verbose=False,
            imgsz=CFG["FRAME_SIZE"],device=CFG["YOLO_DEVICE"])
    if classes is not None: kw["classes"]=classes
    res=model.predict(**kw)[0]; dets=[]
    if res.boxes:
        for box in res.boxes:
            x1,y1,x2,y2=box.xyxy[0].cpu().numpy().astype(int).tolist()
            cid=int(box.cls[0])
            name=(model.names.get(cid,str(cid)) if classes is None else "person")
            dets.append({"bbox":[x1,y1,x2,y2],
                         "confidence":round(float(box.conf[0]),4),
                         "class_id":cid,"class_name":name})
    return dets


# --- 6. EVIDENCE BUILDER ---
def _label(img,text,col=(255,255,255)):
    p=img.copy()
    cv2.rectangle(p,(0,0),(p.shape[1]-1,30),(20,20,20),-1)
    cv2.putText(p,text,(8,22),cv2.FONT_HERSHEY_SIMPLEX,.70,col,2)
    return p

def build_grid_bgr(snap,trigger_ann,post_frames,lb):
    S=CFG["FRAME_SIZE"]
    before=snap[max(0,len(snap)//4)].frame if snap else trigger_ann
    after =post_frames[0] if post_frames else trigger_ann
    pa=_label(cv2.resize(before,(S,S)),"BEFORE")
    pb=_label(cv2.resize(trigger_ann,(S,S)),"DURING",(0,128,255))
    pc=_label(cv2.resize(after,(S,S)),"AFTER")
    x1,y1,x2,y2=lb; pad=int(max(x2-x1,y2-y1)*CFG["ZOOM_PAD_FACTOR"])
    H,W=trigger_ann.shape[:2]
    zx1,zy1=max(x1-pad,0),max(y1-pad,0)
    zx2,zy2=min(x2+pad,W-1),min(y2+pad,H-1)
    crop=trigger_ann[zy1:zy2,zx1:zx2]
    if crop.size==0: crop=trigger_ann
    cv_=crop.copy(); cv2.rectangle(cv_,(x1-zx1,y1-zy1),(x2-zx1,y2-zy1),(0,0,255),2)
    pd=_label(cv2.resize(cv_,(S,S)),"LITTER ZOOM",(0,0,255))
    return np.vstack([np.hstack([pa,pb]),np.hstack([pc,pd])])

def save_confirmed(incident,folder):
    os.makedirs(folder,exist_ok=True)
    if incident.grid_bgr is not None:
        cv2.imwrite(os.path.join(folder,"grid_2x2.jpg"),incident.grid_bgr)
    fps_out=max(1,int(CFG["VIDEO_FPS"]/max(CFG["FRAME_SKIP"],1)))
    h=w=CFG["FRAME_SIZE"]
    writer=cv2.VideoWriter(os.path.join(folder,"clip.mp4"),
                           cv2.VideoWriter_fourcc(*"mp4v"),fps_out,(w,h))
    for rec in incident.buf_snap: writer.write(rec.frame)
    writer.release()
    meta={k:v for k,v in incident.__dict__.items()
          if k not in ("buf_snap","key_frames","grid_bgr")}
    with open(os.path.join(folder,"metadata.json"),"w") as f:
        json.dump(meta,f,indent=2,default=str)


# --- 7. QWEN2.5-VL VISION JUDGE ---
JUDGE_SYSTEM=(
    "You are an expert CCTV security analyst specialised in litter/waste "
    "enforcement. You are precise and only confirm what you directly observe."
)
JUDGE_PROMPT="""You are reviewing CCTV frames in CHRONOLOGICAL ORDER for a possible littering incident.

Answer all 5 questions. Be specific. Start line 1 with YES or NO only.

1) VERDICT: Did a person deliberately drop, throw, or abandon waste? YES or NO.
2) SUSPECT: Clothing colours/type, estimated age, height/build, hair, accessories.
3) ACTION: Exactly what did the suspect do?
4) LITTER: Colour, shape, approximate size of the item.
5) CONFIDENCE: HIGH / MEDIUM / LOW — and one sentence why."""

class VisionJudge:
    def __init__(self, use_3b=False, log_fn=print):
        self.log = log_fn
        self.model = None
        self.processor = None
        self._load(use_3b)

    def _load(self, use_3b):
        from transformers import (Qwen2_5_VLForConditionalGeneration,
                                   AutoProcessor, BitsAndBytesConfig)
        model_order = (
            [CFG["VISION_MODEL_3B"], CFG["VISION_MODEL_7B"]] if use_3b
            else [CFG["VISION_MODEL_7B"], CFG["VISION_MODEL_3B"]]
        )
        combos = []
        if CFG["VISION_4BIT"]:
            combos += [(True, True), (True, False)]
        combos    += [(False, True), (False, False)]

        for mid in model_order:
            for use_4bit, use_flash in combos:
                label = f"{'4-bit' if use_4bit else 'bf16'}" \
                        f"{'+flash' if use_flash else ''}"
                try:
                    self.log(f"[VLM] Loading {mid.split('/')[-1]} ({label}) ...")
                    self.processor = AutoProcessor.from_pretrained(
                        mid, min_pixels=128*28*28, max_pixels=480*28*28)
                    load_kw = dict(device_map="auto",
                                   max_memory=CFG["VLM_MAX_MEMORY"])
                    if use_4bit:
                        load_kw["quantization_config"] = BitsAndBytesConfig(
                            load_in_4bit=True,
                            bnb_4bit_compute_dtype=torch.bfloat16)
                    else:
                        load_kw["torch_dtype"] = torch.bfloat16
                    if use_flash:
                        load_kw["attn_implementation"] = "flash_attention_2"
                    self.model = Qwen2_5_VLForConditionalGeneration \
                        .from_pretrained(mid, **load_kw).eval()
                    self.log(f"[VLM] {mid.split('/')[-1]} ({label}) ready")
                    return
                except Exception as e:
                    self.log(f"[VLM] WARN {mid} ({label}): {e}")
                    self.model = self.processor = None
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
        raise RuntimeError("No vision model could be loaded.")

    def ask(self,bgr_frames):
        from qwen_vl_utils import process_vision_info
        pils=[PILImage.fromarray(cv2.cvtColor(f,cv2.COLOR_BGR2RGB))
              for f in bgr_frames]
        msgs=[{"role":"system","content":JUDGE_SYSTEM},
              {"role":"user","content":[
                  {"type":"video","video":pils,"fps":1},
                  {"type":"text","text":JUDGE_PROMPT}]}]
        txt=self.processor.apply_chat_template(
            msgs,tokenize=False,add_generation_prompt=True)
        img_in,vid_in=process_vision_info(msgs)
        inp=self.processor(text=[txt],images=img_in,videos=vid_in,
                           padding=True,return_tensors="pt")
        inp={k:v.to("cuda") if isinstance(v,torch.Tensor) else v
             for k,v in inp.items()}
        with torch.no_grad():
            out=self.model.generate(**inp,do_sample=False,
                                    max_new_tokens=100,
                                    temperature=None,top_p=None)
        gen=out[:,inp["input_ids"].shape[1]:]
        return self.processor.decode(gen[0],skip_special_tokens=True).strip()

    @staticmethod
    def parse(reply):
        lines=[re.sub(r'^[1-9\)\.:\s]+','',l).strip()
               for l in reply.splitlines() if l.strip()]
        verdict=bool(re.match(r'^yes\b',lines[0],re.I)) if lines else False
        desc=" | ".join(l for l in lines[1:5] if l)
        return dict(verdict=verdict,description=desc,raw=reply)


# --- 8. FRAME READER ---
_SENTINEL = None

def frame_reader(video_path,q):
    cap=cv2.VideoCapture(video_path); idx=0
    while True:
        ret,frame=cap.read()
        if not ret or (CFG["MAX_FRAMES"] and idx>CFG["MAX_FRAMES"]): break
        idx+=1; q.put((idx,frame))
    q.put(_SENTINEL); cap.release()


# --- 9. STAGE 1 — YOLO WATCHDOG ---
def run_stage1(video_path, litter_model, person_model, polygon, progress_cb=None):
    CONFIRMED_DIR       = "incidents/confirmed",
    cap_probe=cv2.VideoCapture(video_path)
    fps=cap_probe.get(cv2.CAP_PROP_FPS) or CFG["VIDEO_FPS"]
    total=int(cap_probe.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    cap_probe.release(); CFG["VIDEO_FPS"]=fps
    litter_tracker=sv.ByteTrack(frame_rate=int(fps))
    person_tracker=sv.ByteTrack(frame_rate=int(fps))
    buf=FrameBuffer(fps); det=IncidentDetector(buf)
    fq=queue.Queue(maxsize=CFG["READER_QUEUE_SIZE"])
    threading.Thread(target=frame_reader,args=(video_path,fq),daemon=True).start()
    pending=[]; collected=[]
    proc_count=inc_count=0
    eff_fps=fps/max(CFG["FRAME_SKIP"],1)
    post_needed   = int(CFG["ALERT_SECONDS_AFTER"] * eff_fps)
    max_extra     = int(CFG["MAX_CLEAR_WAIT_S"]    * eff_fps)
    t0=time.time()
    last_p_tracks = []

    while True:
        item=fq.get()
        if item is _SENTINEL: break
        frame_idx,frame=item
        for e in pending: e[2].append(frame.copy())
        ready = [
            e for e in pending
            if len(e[2]) >= post_needed and (
                suspect_has_cleared(e[0], last_p_tracks)
                or len(e[2]) >= post_needed + max_extra
            )
        ]
        for e in ready:
            inc,trigger,post_frs=e[0],e[1],e[2]
            if not pixel_delta_ok(inc.buf_snap, inc.litter_bbox, post_frs):
                print(f"  [MSE] Rejected {inc.timestamp_str} — shadow/flicker")
                pending.remove(e)
                continue
            ann=trigger.copy()
            x1,y1,x2,y2=inc.litter_bbox
            cv2.rectangle(ann,(x1,y1),(x2,y2),(0,0,220),2)
            cv2.putText(ann,
                f"{inc.litter_class}#{inc.litter_track_id}",
                (x1,max(y1-6,14)),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,220),2)
            if inc.suspect_bbox:
                sx1,sy1,sx2,sy2=inc.suspect_bbox
                cv2.rectangle(ann,(sx1,sy1),(sx2,sy2),(0,128,255),3)
                cv2.putText(ann,
                    f"SUSPECT#{inc.suspect_id}({inc.confidence:.2f})",
                    (sx1,max(sy1-6,14)),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,128,255),2)
            inc.grid_bgr=build_grid_bgr(inc.buf_snap,ann,post_frs,inc.litter_bbox)
            inc_count+=1
            print(f"Candidate #{inc_count} [{inc.timestamp_str}] "
                  f"{inc.litter_class} | P#{inc.suspect_id} "
                  f"conf={inc.confidence:.2f} [{inc.band}]")
            collected.append(inc)
            pending.remove(e)
        if frame_idx%CFG["FRAME_SKIP"]!=0: continue
        if not frame_ok(frame): continue
        proc_count+=1
        resized=cv2.resize(frame,(CFG["FRAME_SIZE"],CFG["FRAME_SIZE"]))
        raw_l=detect(litter_model,resized,CFG["LITTER_CONF"])
        raw_p=detect(person_model,resized,CFG["PERSON_CONF"],[0])
        p_tracks=run_tracker(person_tracker,raw_p)
        last_p_tracks = p_tracks
        l_tracks=run_tracker(litter_tracker,
                             filter_litter(raw_l,raw_p,p_tracks,polygon))
        buf.push(frame_idx,resized,l_tracks,p_tracks)
        for inc in det.process(frame_idx,l_tracks,p_tracks,fps):
            pending.append([inc,resized.copy(),[]])
            disp=resized.copy()
            for p in p_tracks:
                x1,y1,x2,y2=p["bbox"]
                cv2.rectangle(disp,(x1,y1),(x2,y2),(0,200,0),2)
                cv2.putText(disp,f"P#{p['track_id']}",(x1,max(y1-4,12)),
                            cv2.FONT_HERSHEY_SIMPLEX,.45,(0,200,0),1)
            for lt in l_tracks:
                x1,y1,x2,y2=lt["bbox"]
                cv2.rectangle(disp,(x1,y1),(x2,y2),(0,0,220),2)
            if polygon is not None:
                cv2.polylines(disp,[polygon],True,(0,255,255),1,cv2.LINE_AA)
            stats=dict(frames=frame_idx,total=total,proc=proc_count,
                       candidates=len(collected),elapsed=time.time()-t0,
                       fps=proc_count/max(time.time()-t0,0.001))
            if progress_cb: progress_cb(frame_idx,total)
            yield frame_idx,total,disp,list(collected),stats

    for e in pending:
        inc,trigger,post_frs=e[0],e[1],e[2]
        if not pixel_delta_ok(inc.buf_snap,inc.litter_bbox,post_frs):
            continue
        ann=trigger.copy()
        x1,y1,x2,y2=inc.litter_bbox
        cv2.rectangle(ann,(x1,y1),(x2,y2),(0,0,220),2)
        inc.grid_bgr=build_grid_bgr(inc.buf_snap,ann,post_frs,inc.litter_bbox)
        inc_count+=1
        collected.append(inc)

    elapsed=time.time()-t0
    print(f"\n[Stage 1] {len(collected)} candidate(s) in {elapsed:.1f}s "
          f"({proc_count/max(elapsed,0.001):.1f} fps processed)")
    stats=dict(frames=total,total=total,proc=proc_count,
               candidates=len(collected),elapsed=elapsed,
               fps=proc_count/max(elapsed,0.001))
    yield total,total,None,collected,stats


# --- 10. STAGE 2 — VISION JUDGE ---
def run_stage2(incidents, judge, log_fn=print):
    if not incidents:
        return
    for inc in incidents:
        log_fn(f"  [VLM] Reviewing @ {inc.timestamp_str} ...")
        try:
            reply  = judge.ask(inc.key_frames)
            parsed = VisionJudge.parse(reply)
        except Exception as ex:
            log_fn(f"  [VLM ERR] {ex} — rejecting")
            parsed = dict(verdict=False, description=f"VLM error: {ex}", raw="")
        log_fn(f"  {'YES' if parsed['verdict'] else 'NO'} "
               f"| {parsed['description'][:120]}")
        if parsed["verdict"]:
            folder=os.path.join(CFG["CONFIRMED_DIR"],
                                inc.timestamp_str.replace(":","_"))
            save_confirmed(inc,folder)
        yield inc, parsed["verdict"], parsed["description"]


# --- 10b. GLOBAL MODEL CACHE ---
_MODEL_CACHE: dict = {}

def ensure_models_loaded(use_3b: bool = False):
    global _MODEL_CACHE
    if "litter" not in _MODEL_CACHE:
        print("[INIT] Loading YOLO litter model ...")
        _MODEL_CACHE["litter"] = load_yolo(CFG["LITTER_MODEL_PT"])
        print("[INIT] Loading YOLO11n person model ...")
        _MODEL_CACHE["person"] = load_yolo(CFG["PERSON_MODEL_PT"])
        print("[INIT] YOLO models ready")
    judge_key = "judge_3b" if use_3b else "judge_7b"
    if judge_key not in _MODEL_CACHE:
        print(f"[INIT] Loading VisionJudge ({'3B' if use_3b else '7B'}) ...")
        _MODEL_CACHE[judge_key] = VisionJudge(use_3b=use_3b)
        print(f"[INIT] VisionJudge ready")
    return (
        _MODEL_CACHE["litter"],
        _MODEL_CACHE["person"],
        _MODEL_CACHE[judge_key],
    )


# --- 11. HELPERS ---
def bgr_to_pil(bgr):
    return PILImage.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))

def stats_text(s, stage):
    fps_str  = f"{s.get('fps', 0):.1f}"
    elapsed  = f"{s.get('elapsed', 0):.0f}s"
    frames   = f"{s.get('frames', 0)}/{s.get('total', '?')}"
    cands    = s.get('candidates', 0)
    return (f"Stage: {stage}   |   Frames: {frames}   |   "
            f"Speed: {fps_str} fps   |   Candidates: {cands}   |   "
            f"Elapsed: {elapsed}")

def incident_log_html(verdicts):
    if not verdicts:
        return (
            "<div class='lw-empty'>No incidents processed yet.</div>"
        )

    rows = ""
    for inc, v, desc in reversed(verdicts):
        status_cls = "confirmed" if v else "rejected"
        status_txt = "Confirmed" if v else "Rejected"
        rows += f"""
        <div class="lw-incident {status_cls}">
            <div class="lw-incident-header">
                <span class="lw-time">{inc.timestamp_str}</span>
                <span class="lw-status {status_cls}">{status_txt}</span>
            </div>
            <div class="lw-incident-meta">
                {inc.litter_class} &nbsp;&middot;&nbsp;
                conf {inc.confidence:.2f} &nbsp;&middot;&nbsp;
                Suspect P#{inc.suspect_id} &nbsp;&middot;&nbsp;
                {inc.band}
            </div>
            <div class="lw-incident-analysis">{desc}</div>
        </div>"""

    return f"<div class='lw-feed'>{rows}</div>"



# --- 12. MAIN PIPELINE FUNCTION ---
def process_video_cli(video_file, mse_threshold=40, polygon_str=""):
    if video_file is None:
        print("Please provide a video to begin.")
        return

    CFG["MSE_THRESHOLD"] = int(mse_threshold)
    polygon = parse_polygon(polygon_str) if polygon_str.strip() else DEFAULT_FLOOR_POLYGON
    if polygon is None:
        polygon = DEFAULT_FLOOR_POLYGON
        print("[WARN] Invalid polygon - using default.")

    print("Initialising models...")
    try:
        litter_model, person_model, judge = ensure_models_loaded(use_3b=False)
    except Exception as e:
        print(f"Model load failed: {e}")
        return

    print("Stage 1 - Scanning footage...")
    stage1_gen = run_stage1(video_file, litter_model, person_model, polygon)
    incidents  = []
    stats = {}

    for fi, total, disp, cands, s in stage1_gen:
        incidents = cands
        stats = s

    if not incidents:
        print("Analysis complete - no littering events detected.")
        return

    print(f"Stage 2 - Reviewing {len(incidents)} flagged event(s)...")

    n_conf = n_rej = 0
    def _log(msg): print(msg)

    for i, (inc, verdict, desc) in enumerate(
            run_stage2(incidents, judge, log_fn=_log)):
        if verdict:
            n_conf += 1
        else:
            n_rej += 1

    print(f"\nAnalysis complete.")
    print(f"Flagged by YOLO: {len(incidents)}   |   Confirmed: {n_conf}   |   Rejected: {n_rej}")
    print(f"Time: {stats.get('elapsed', 0):.1f}s   |   Saved to: {CFG['CONFIRMED_DIR']}/")

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python litterlens.py <video_file>")
        sys.exit(1)
        
    video_path = sys.argv[1]

    print("=" * 60)
    print(" Pre-loading models (runs once per session)...")
    print("=" * 60)
    try:
        ensure_models_loaded(use_3b=False)
    except Exception as e:
        print(f"[WARN] Pre-load failed: {e}")
        
    process_video_cli(video_path)
