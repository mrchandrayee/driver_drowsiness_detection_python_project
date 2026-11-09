
import argparse, os, json, time
from pathlib import Path
import cv2
from drowsiness import DrowsinessMonitor
from visualizer import draw_dashboard

def main():
    ap=argparse.ArgumentParser(description="Driver Drowsiness Detection and Alert System")
    ap.add_argument("--source",default="0",help="Camera index or video file")
    ap.add_argument("--output",default=None)
    ap.add_argument("--config",default="config/settings.json")
    ap.add_argument("--no-display",action="store_true")
    args=ap.parse_args()
    cfg=json.load(open(args.config,encoding="utf-8")) if Path(args.config).exists() else {}
    source=int(args.source) if args.source.isdigit() else args.source
    cap=cv2.VideoCapture(source)
    if not cap.isOpened(): raise SystemExit(f"Cannot open source: {source}")
    fps=cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps<1 or fps>120: fps=25.0
    w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    out_path=args.output or cfg.get("output","output/drowsiness_result.mp4")
    no_display=args.no_display or not cfg.get("display",True)
    writer=None
    if not no_display or cfg.get("save_output",True):
        os.makedirs(os.path.dirname(out_path) or ".",exist_ok=True)
        writer=cv2.VideoWriter(out_path,cv2.VideoWriter_fourcc(*"mp4v"),fps,(w,h))
    monitor=DrowsinessMonitor(fps=fps, config=cfg)
    frame_no=0; t0=time.time(); fps_now=0
    try:
        while True:
            ok,frame=cap.read()
            if not ok: break
            frame_no+=1
            result=monitor.process(frame,frame_no/fps)
            annotated=draw_dashboard(frame,result,fps_now,frame_no)
            if writer: writer.write(annotated)
            if not no_display:
                cv2.imshow("AI Driver Monitoring System",annotated)
                if cv2.waitKey(1)&0xff in (ord("q"),27): break
            if frame_no%30==0:
                fps_now=frame_no/max(time.time()-t0,1e-6)
    finally:
        cap.release()
        if writer: writer.release()
        cv2.destroyAllWindows()
        monitor.close()
    print(f"Processed {frame_no} frames. Output: {out_path}")
    print(f"Events log: {monitor.events_path}")

if __name__=="__main__": main()
