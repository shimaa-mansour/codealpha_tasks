"""Web UI for YOLOv8 detection + SORT tracking. Run: python app.py"""
import shutil
import subprocess
import tempfile
import threading
import uuid
from pathlib import Path

import cv2
from flask import Flask, abort, jsonify, render_template_string, request, send_file
from ultralytics import YOLO

from main import draw
from sort import KalmanBoxTracker, Sort

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 300 * 1024 * 1024
model = YOLO("yolov8n.pt")
WORK = Path(tempfile.mkdtemp(prefix="trackvision_"))
GROUPS = {"all": None, "people": [0], "vehicles": [1, 2, 3, 5, 7], "street": [0, 1, 2, 3, 5, 7]}
jobs = {}
busy = threading.Lock()


def process(job_id, src, conf, classes, seconds):
    job = jobs[job_id]
    cap = writer = None
    try:
        cap = cv2.VideoCapture(str(src))
        ok, frame = cap.read()
        if not ok:
            raise ValueError("Could not read this video.")
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if 1 <= fps <= 120 else 30
        limit = int(fps * seconds)
        available = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        total = min(limit, available) if available > 0 else limit
        h, w = frame.shape[:2]
        out = WORK / f"{job_id}.mp4"
        # H.264 through ffmpeg so the browser can play the result
        writer = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
            stdin=subprocess.PIPE)
        KalmanBoxTracker._next_id = 1
        tracker = Sort(max_age=15, min_hits=3, iou_threshold=0.3)
        trails, seen, count = {}, {}, 0
        while ok and count < limit:
            result = model.predict(frame, conf=conf, classes=classes, verbose=False)[0]
            detections = [(*b.xyxy[0].tolist(), float(b.conf[0]), model.names[int(b.cls[0])])
                          for b in result.boxes]
            tracks = tracker.update(detections)
            for t in tracks:
                seen[int(t[4])] = t[5]
            draw(frame, tracks, trails)
            writer.stdin.write(frame.tobytes())
            count += 1
            counts = {}
            for label in seen.values():
                counts[label] = counts.get(label, 0) + 1
            job.update(progress=min(99, int(100 * count / max(total, 1))), frames=count,
                       now=len(tracks), unique=len(seen), counts=counts)
            ok, frame = cap.read()
        writer.stdin.close()
        if writer.wait() != 0:
            raise ValueError("ffmpeg could not save the video.")
        job.update(progress=100, done=True)
    except Exception as e:
        job.update(error=str(e), done=True)
    finally:
        if cap:
            cap.release()
        if writer and writer.poll() is None:
            writer.kill()
        busy.release()


@app.route("/")
def index():
    return render_template_string(PAGE)


@app.route("/process", methods=["POST"])
def start():
    video = request.files.get("video")
    if not video or not video.filename:
        return jsonify(error="Choose a video first."), 400
    if not shutil.which("ffmpeg"):
        return jsonify(error="ffmpeg was not found."), 500
    conf = min(max(request.form.get("conf", 0.4, type=float), 0.05), 0.95)
    seconds = min(max(request.form.get("seconds", 15, type=int), 3), 60)
    classes = GROUPS.get(request.form.get("group"), None)
    if not busy.acquire(blocking=False):
        return jsonify(error="Another video is still processing."), 409
    job_id = uuid.uuid4().hex
    src = WORK / f"{job_id}_input"
    video.save(src)
    jobs[job_id] = {"progress": 0, "done": False, "frames": 0, "now": 0, "unique": 0, "counts": {}}
    threading.Thread(target=process, args=(job_id, src, conf, classes, seconds), daemon=True).start()
    return jsonify(id=job_id)


@app.route("/status/<job_id>")
def status(job_id):
    if job_id not in jobs:
        abort(404)
    return jsonify(jobs[job_id])


@app.route("/video/<job_id>")
def video_file(job_id):
    if job_id not in jobs:
        abort(404)
    return send_file(WORK / f"{job_id}.mp4", mimetype="video/mp4", conditional=True)


PAGE = """
<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Track Vision</title>
<style>
 *{box-sizing:border-box;margin:0;padding:0}
 body{font-family:Inter,"Segoe UI",Arial,sans-serif;color:#e9fff5;min-height:100vh;padding:20px 28px;
   background:#06100d;background-image:linear-gradient(#34f5a40a 1px,transparent 1px),linear-gradient(90deg,#34f5a40a 1px,transparent 1px);background-size:36px 36px}
 header{display:flex;justify-content:space-between;align-items:end;max-width:1200px;margin:0 auto 16px}
 h1{font-size:32px;font-weight:300;letter-spacing:5px}h1 b{font-weight:800;color:#34f5a4}
 .tag{font-size:11px;letter-spacing:3px;color:#c7f36b}
 main{max-width:1200px;margin:auto;display:flex;flex-direction:column;gap:14px}
 .panel{background:#0d1d18;border:1px solid #1f4438;border-radius:14px}
 form{display:grid;grid-template-columns:1.6fr 1fr 1fr 1fr auto;gap:16px;align-items:end;padding:16px}
 label{display:block;font-size:12px;color:#8fb8a8;margin-bottom:7px}label span{color:#34f5a4;font-weight:700}
 input[type=file],select{width:100%;background:#081511;color:#e9fff5;border:1px solid #28584a;border-radius:8px;padding:8px;height:40px}
 input[type=range]{width:100%;accent-color:#34f5a4;height:40px}
 button,.dl{height:40px;border:0;border-radius:8px;background:#34f5a4;color:#04120c;font-weight:800;padding:0 26px;cursor:pointer;text-decoration:none;display:inline-flex;align-items:center;justify-content:center}
 button:disabled{opacity:.4;cursor:wait}
 .bar{height:6px;background:#12281f;border-radius:9px;overflow:hidden}.bar i{display:block;height:100%;width:0;background:linear-gradient(90deg,#34f5a4,#c7f36b);transition:width .3s}
 #msg{font-size:13px;color:#8fb8a8;min-height:18px}
 .grid{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}
 .stat{padding:14px 18px}.stat strong{display:block;font-size:34px;color:#c7f36b}.stat small{color:#8fb8a8}
 .stage{height:46vh;display:flex;align-items:center;justify-content:center;padding:10px;color:#5f8a79}
 video{max-width:100%;max-height:100%;border-radius:8px}
 #counts{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
 .chip{border:1px solid #34f5a4;border-radius:20px;padding:6px 14px;font-size:13px}
 .dl{margin-left:auto;display:none}
 footer{text-align:center;font-size:11px;color:#5f8a79}
 @media(max-width:850px){form{grid-template-columns:1fr}header{display:block}}
</style></head><body>
<header><div><div class="tag">CODEALPHA AI INTERNSHIP</div><h1>TRACK <b>VISION</b></h1></div>
 <div class="tag">YOLOv8 DETECTION + SORT TRACKING</div></header>
<main>
 <form class="panel" id="f">
  <div><label>Video</label><input type="file" name="video" accept="video/*" required></div>
  <div><label>Look for</label><select name="group"><option value="all">Everything</option><option value="people">People</option><option value="vehicles">Vehicles</option><option value="street">People and vehicles</option></select></div>
  <div><label>Confidence <span id="cv">0.40</span></label><input type="range" name="conf" min="0.1" max="0.9" step="0.05" value="0.4" oninput="cv.textContent=(+this.value).toFixed(2)"></div>
  <div><label>Seconds <span id="sv">15</span></label><input type="range" name="seconds" min="3" max="60" value="15" oninput="sv.textContent=this.value"></div>
  <button id="go">Start tracking</button>
 </form>
 <div class="bar"><i id="p"></i></div><div id="msg">Choose a video to begin.</div>
 <div class="grid">
  <div class="panel stat"><strong id="unique">0</strong><small>unique objects</small></div>
  <div class="panel stat"><strong id="now">0</strong><small>in current frame</small></div>
  <div class="panel stat"><strong id="frames">0</strong><small>frames processed</small></div>
 </div>
 <div class="panel stage" id="stage">The tracked video appears here.</div>
 <div style="display:flex;gap:12px;align-items:center"><div id="counts"></div><a class="dl" id="dl" download="tracked.mp4">Download video</a></div>
 <footer>Built by Shimaa Mansour</footer>
</main>
<script>
const $=id=>document.getElementById(id), sleep=ms=>new Promise(r=>setTimeout(r,ms));
$('f').addEventListener('submit',async e=>{
 e.preventDefault(); const data=new FormData($('f'));
 $('go').disabled=true; $('dl').style.display='none'; $('counts').innerHTML=''; $('p').style.width='0';
 for(const k of ['unique','now','frames']) $(k).textContent=0;
 $('stage').textContent='Tracking in progress...'; $('msg').textContent='Uploading...';
 try{
  const r=await fetch('/process',{method:'POST',body:data}), j=await r.json();
  if(!r.ok) throw new Error(j.error);
  let s;
  do{
   await sleep(500); s=await (await fetch('/status/'+j.id)).json();
   for(const k of ['unique','now','frames']) $(k).textContent=s[k];
   $('p').style.width=s.progress+'%'; $('msg').textContent='Processing '+s.progress+'%';
   $('counts').replaceChildren(...Object.entries(s.counts).map(([n,c])=>{const d=document.createElement('div');d.className='chip';d.textContent=n+': '+c;return d;}));
  }while(!s.done);
  if(s.error) throw new Error(s.error);
  const v=document.createElement('video'); v.src='/video/'+j.id; v.controls=true; v.autoplay=true; v.muted=true; v.loop=true;
  $('stage').replaceChildren(v); $('dl').href=v.src; $('dl').style.display='inline-flex'; $('msg').textContent='Done.';
 }catch(err){ $('msg').textContent=err.message; $('stage').textContent='Something went wrong.'; }
 $('go').disabled=false;
});
</script></body></html>
"""

if __name__ == "__main__":
    app.run(port=5000)
