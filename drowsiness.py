
import os, json, math
from collections import deque
from datetime import datetime
import cv2
import numpy as np
import mediapipe as mp

# MediaPipe Face Mesh landmark groups (468-point topology)
LEFT_EYE=(33,160,158,133,153,144)
RIGHT_EYE=(362,385,387,263,373,380)
MOUTH=(61,81,13,311,291,178,14,402)
# Six facial points used for approximate head-pose estimation.
POSE_IDS=(1,152,33,263,61,291)
MODEL_POINTS=np.array([
    (0.0,0.0,0.0),(0.0,-330.0,-65.0),(-225.0,170.0,-135.0),
    (225.0,170.0,-135.0),(-150.0,-150.0,-125.0),(150.0,-150.0,-125.0)
],dtype=np.float64)

def _dist(a,b): return float(np.linalg.norm(np.asarray(a)-np.asarray(b)))
def calc_ear(lm, ids, w, h):
    p=[(lm[i].x*w,lm[i].y*h) for i in ids]
    return (_dist(p[1],p[5])+_dist(p[2],p[4]))/(2.0*max(_dist(p[0],p[3]),1e-6))
def calc_mar(lm,w,h):
    p=[(lm[i].x*w,lm[i].y*h) for i in MOUTH]
    vertical=(_dist(p[1],p[5])+_dist(p[2],p[4])+_dist(p[6],p[7]))/3
    horizontal=max(_dist(p[0],p[4]),1e-6)
    return vertical/horizontal

def estimate_head_pose(lm,w,h):
    image_points=np.array([(lm[i].x*w,lm[i].y*h) for i in POSE_IDS],dtype=np.float64)
    focal=float(w)
    camera=np.array([[focal,0,w/2],[0,focal,h/2],[0,0,1]],dtype=np.float64)
    dist=np.zeros((4,1),dtype=np.float64)
    ok,rvec,tvec=cv2.solvePnP(MODEL_POINTS,image_points,camera,dist,flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok: return 0.0,0.0,0.0,None,None
    rot,_=cv2.Rodrigues(rvec)
    angles=cv2.RQDecomp3x3(rot)[0]
    nose,_=cv2.projectPoints(np.array([(0.,0.,1000.)]),rvec,tvec,camera,dist)
    return float(angles[0]),float(angles[1]),float(angles[2]),rvec,tvec

class DrowsinessMonitor:
    def __init__(self,fps=25,config=None):
        self.cfg=config or {}
        self.fps=fps
        self.ear_threshold=float(self.cfg.get("ear_threshold",0.21))
        self.mar_threshold=float(self.cfg.get("mar_threshold",0.48))
        self.perclos_threshold=float(self.cfg.get("perclos_threshold",35.0))
        self.microsleep_seconds=float(self.cfg.get("microsleep_seconds",1.5))
        self.yawn_seconds=float(self.cfg.get("yawn_seconds",1.0))
        self.history=deque(maxlen=max(1,int(fps*3)))
        self.ear_history=deque(maxlen=120); self.mar_history=deque(maxlen=120)
        self.closed_frames=0; self.max_closed=0.0; self.yawn_count=0
        self.in_yawn=False; self.yawn_start=0.0; self.closed_start=None
        self.events=[]
        self.events_path=self.cfg.get("events_path","output/drowsiness_events.json")
        self.mesh=mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1,refine_landmarks=True,
            min_detection_confidence=float(self.cfg.get("min_detection_confidence",0.5)),
            min_tracking_confidence=float(self.cfg.get("min_tracking_confidence",0.5)))
    def _event(self,kind,sec,details):
        self.events.append({"time_seconds":round(sec,3),"timestamp":datetime.now().isoformat(timespec="seconds"),
                            "event":kind,"details":details})
    def process(self,frame,sec):
        h,w=frame.shape[:2]
        rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        res=self.mesh.process(rgb)
        data={"ear":0.0,"mar":0.0,"perclos":0.0,"pitch":0.0,"yaw":0.0,
              "roll":0.0,"closed_seconds":0.0,"microsleep_count":0,
              "yawn_count":self.yawn_count,"status":"NO FACE","face_landmarks":None,
              "alert":False}
        if not res.multi_face_landmarks:
            self.history.append(0)
            data["perclos"]=100*sum(self.history)/len(self.history) if self.history else 0
            return data
        lm=res.multi_face_landmarks[0].landmark
        ear=(calc_ear(lm,LEFT_EYE,w,h)+calc_ear(lm,RIGHT_EYE,w,h))/2
        mar=calc_mar(lm,w,h)
        pitch,yaw,roll,_,_=estimate_head_pose(lm,w,h)
        closed=ear<self.ear_threshold
        self.history.append(1 if closed else 0)
        self.ear_history.append(ear); self.mar_history.append(mar)
        perclos=100*sum(self.history)/len(self.history)
        if closed:
            self.closed_frames+=1
            duration=self.closed_frames/self.fps
            if self.closed_start is None: self.closed_start=sec
            self.max_closed=max(self.max_closed,duration)
        else:
            duration=0.0
            if self.closed_frames and self.closed_frames/self.fps>=self.microsleep_seconds:
                self._event("MICROSLEEP",sec,{"duration_seconds":round(self.closed_frames/self.fps,2)})
            self.closed_frames=0; self.closed_start=None
        if mar>self.mar_threshold:
            if not self.in_yawn: self.in_yawn=True; self.yawn_start=sec
        elif self.in_yawn:
            if sec-self.yawn_start>=self.yawn_seconds:
                self.yawn_count+=1
                self._event("YAWN",sec,{"duration_seconds":round(sec-self.yawn_start,2)})
            self.in_yawn=False
        microsleep=duration>=self.microsleep_seconds
        alert=microsleep or perclos>=self.perclos_threshold
        status="DROWSINESS ALERT" if alert else ("FATIGUE WARNING" if closed or mar>self.mar_threshold else "NORMAL")
        data.update(ear=ear,mar=mar,perclos=perclos,pitch=pitch,yaw=yaw,roll=roll,
                    closed_seconds=duration,microsleep_count=sum(1 for e in self.events if e["event"]=="MICROSLEEP"),
                    yawn_count=self.yawn_count,status=status,face_landmarks=lm,alert=alert)
        return data
    def close(self):
        os.makedirs(os.path.dirname(self.events_path) or ".",exist_ok=True)
        with open(self.events_path,"w",encoding="utf-8") as f: json.dump(self.events,f,indent=2)
        self.mesh.close()
