# backend/app.py

from flask import Flask, render_template_string, request, jsonify, send_file
from ultralytics import YOLO
import numpy as np
import cv2
from gtts import gTTS
import os
import uuid

app = Flask(__name__)

# 🔥 LOAD YOLO MODEL
model = YOLO("yolov8n.pt")  # Make sure this file is in backend/

# 🧾 80 OBJECTS → TAMIL
tamil_map = {
    "person":"மனிதர்","bicycle":"மிதிவண்டி","car":"கார்","motorcycle":"மோட்டார் சைக்கிள்",
    "airplane":"விமானம்","bus":"பேருந்து","train":"ரயில்","truck":"லாரி","boat":"படகு",
    "traffic light":"சிக்னல்","fire hydrant":"தண்ணீர் குழாய்","stop sign":"நிறுத்து பலகை",
    "parking meter":"பார்க்கிங் மீட்டர்","bench":"நாற்காலி","bird":"பறவை","cat":"பூனை",
    "dog":"நாய்","horse":"குதிரை","sheep":"செம்மறியாடு","cow":"மாடு","elephant":"யானை",
    "bear":"கரடி","zebra":"வரிக்குதிரை","giraffe":"ஒட்டகச்சிவிங்கி","backpack":"பை",
    "umbrella":"குடை","handbag":"கைப்பை","tie":"டை","suitcase":"சூட் கேஸ்","frisbee":"வட்டு",
    "skis":"ஸ்கீஸ்","snowboard":"ஸ்னோபோர்ட்","sports ball":"பந்து","kite":"கைட்",
    "baseball bat":"பேட்","baseball glove":"கையுறை","skateboard":"ஸ்கேட்போர்ட்",
    "surfboard":"சர்ஃப் போர்டு","tennis racket":"ராக்கெட்","bottle":"பாட்டில்",
    "wine glass":"கண்ணாடி","cup":"கப்","fork":"முள் கரண்டி","knife":"கத்தி",
    "spoon":"கரண்டி","bowl":"கிண்ணம்","banana":"வாழைப்பழம்","apple":"ஆப்பிள்",
    "sandwich":"சாண்ட்விச்","orange":"ஆரஞ்சு","broccoli":"ப்ரோக்கோலி","carrot":"கேரட்",
    "hot dog":"ஹாட் டாக்","pizza":"பீட்சா","donut":"டோனட்","cake":"கேக்",
    "chair":"நாற்காலி","couch":"சோபா","potted plant":"செடி","bed":"படுக்கை",
    "dining table":"மேசை","toilet":"கழிப்பறை","tv":"டிவி","laptop":"மடிக்கணினி",
    "mouse":"மவுஸ்","remote":"ரிமோட்","keyboard":"விசைப்பலகை","cell phone":"தொலைபேசி",
    "microwave":"மைக்ரோவேவ்","oven":"அவன்","toaster":"டோஸ்டர்","sink":"சிங்க்",
    "refrigerator":"பிரிட்ஜ்","book":"புத்தகம்","clock":"கடிகாரம்","vase":"பூத்தொட்டி",
    "scissors":"கத்தரி","teddy bear":"டெடி கரடி","hair drier":"ஹேர் ட்ரையர்",
    "toothbrush":"பல் துலக்கி"
}

# 🌐 FRONTEND
HTML_PAGE = """
<!DOCTYPE html>
<html>
<body style="text-align:center;font-family:sans-serif">

<h2>🔥 Iyal AI Tamil</h2>

<video id="video" width="320" autoplay playsinline></video><br><br>
<button onclick="start()">Start Camera</button>

<p id="output">Waiting...</p>

<audio id="audio" autoplay></audio>

<script>
const video = document.getElementById("video");
const output = document.getElementById("output");
const audio = document.getElementById("audio");

async function start() {
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { facingMode: { exact: "environment" } }
  });
  video.srcObject = stream;

  setInterval(capture, 3000);
}

function capture() {
  if (!video.videoWidth) return;

  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;

  const ctx = canvas.getContext("2d");
  ctx.drawImage(video, 0, 0);

  canvas.toBlob(async (blob) => {
    if (!blob) return;

    let formData = new FormData();
    formData.append("frame", blob, "frame.jpg");

    const res = await fetch("/detect", {
      method: "POST",
      body: formData
    });

    const data = await res.json();

    output.innerText = data.objects.join(", ");

    if (data.objects.length > 0) {
      audio.src = "/speak?text=" + encodeURIComponent(data.objects.join(", "));
      audio.play();
    }

  }, "image/jpeg");
}
</script>

</body>
</html>
"""

@app.route("/")
def home():
    return render_template_string(HTML_PAGE)

# 🔍 DETECT
@app.route("/detect", methods=["POST"])
def detect():
    file = request.files.get("frame")
    if not file:
        return jsonify({"objects": []})
    img_bytes = file.read()
    if len(img_bytes) == 0:
        return jsonify({"objects": []})
    nparr = np.frombuffer(img_bytes, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"objects": []})

    results = model(frame)
    objects = []

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            eng = model.names[cls]
            tamil = tamil_map.get(eng, eng)
            if tamil not in objects:
                objects.append(tamil)

    return jsonify({"objects": objects})

# 🔊 TAMIL VOICE
@app.route("/speak")
def speak():
    text = request.args.get("text", "")
    filename = f"{uuid.uuid4().hex}.mp3"
    tts = gTTS(text=text, lang="ta")
    tts.save(filename)
    return send_file(filename, mimetype="audio/mpeg")

# 🟢 KEEP-ALIVE / PING
@app.route("/ping")
def ping():
    return "Iyal AI is alive! 🔥"

# 🚀 RUN APP
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)