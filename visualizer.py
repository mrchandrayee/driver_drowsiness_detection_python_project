
import cv2, numpy as np
from drowsiness import LEFT_EYE,RIGHT_EYE,MOUTH

COLOR_RED=(30,40,240); COLOR_GREEN=(50,220,70); COLOR_YELLOW=(0,210,255)
COLOR_CYAN=(255,220,0); COLOR_WHITE=(245,245,245); COLOR_PANEL=(25,25,25)

def draw_dashboard(frame,data,fps,frame_no):
    img=frame.copy(); h,w=img.shape[:2]
    lm=data.get("face_landmarks")
    if lm:
        for group,color in ((LEFT_EYE,COLOR_YELLOW),(RIGHT_EYE,COLOR_YELLOW),(MOUTH,COLOR_CYAN)):
            pts=np.array([(int(lm[i].x*w),int(lm[i].y*h)) for i in group],np.int32)
            cv2.polylines(img,[pts],True,color,2,cv2.LINE_AA)
        # Nose-centred head orientation guide
        nose=lm[1]; cx,cy=int(nose.x*w),int(nose.y*h)
        cv2.line(img,(cx,cy),(cx,cy-90), (40,255,80),2,cv2.LINE_AA)
        cv2.line(img,(cx,cy),(cx+90,cy+12), COLOR_RED,2,cv2.LINE_AA)
        cv2.line(img,(cx,cy),(cx-55,cy+10), COLOR_CYAN,2,cv2.LINE_AA)
    status=data["status"]
    banner=COLOR_RED if data["alert"] else (COLOR_YELLOW if status=="FATIGUE WARNING" else COLOR_GREEN)
    cv2.rectangle(img,(0,0),(w,38),(15,15,15),-1)
    cv2.putText(img,"AI DRIVER MONITORING SYSTEM",(10,25),cv2.FONT_HERSHEY_SIMPLEX,.55,COLOR_WHITE,1,cv2.LINE_AA)
    cv2.rectangle(img,(int(w*.15),43),(int(w*.85),72),banner,-1)
    cv2.putText(img,status,(int(w*.18),63),cv2.FONT_HERSHEY_SIMPLEX,.55,(15,15,15),2,cv2.LINE_AA)
    # Bottom telemetry cards
    panel_h=min(145,max(105,int(h*.24))); y0=h-panel_h
    overlay=img.copy(); cv2.rectangle(overlay,(0,y0),(w,h),COLOR_PANEL,-1)
    cv2.addWeighted(overlay,.86,img,.14,0,img)
    lines=[
        f"BIOMETRIC TELEMETRY",
        f"EAR (Eye Ratio): {data['ear']:.3f}",
        f"MAR (Mouth Ratio): {data['mar']:.3f}",
        f"PERCLOS Index: {data['perclos']:.1f}%",
        f"Head Pitch: {data['pitch']:+.1f} | Yaw: {data['yaw']:+.1f}",
        f"Closed Timer: {data['closed_seconds']:.2f}s   Yawns: {data['yawn_count']}"
    ]
    scale=max(.35,min(.52,w/700))
    for i,line in enumerate(lines):
        color=COLOR_YELLOW if i==0 else (COLOR_RED if data["alert"] and i in (3,5) else COLOR_WHITE)
        cv2.putText(img,line,(10,y0+19+i*21),cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)
    cv2.putText(img,f"FPS: {fps:.1f}  FRAME: {frame_no}",(w-165,y0+18),
                cv2.FONT_HERSHEY_SIMPLEX,.38,COLOR_CYAN,1,cv2.LINE_AA)
    return img
