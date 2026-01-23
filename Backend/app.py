from flask import Flask, Response, jsonify, send_from_directory
import cv2
import time

from utils.face_detector import process_frame
from analytics.emotion_store import get_analytics, export_csv

app = Flask(__name__)

# ---------------- CAMERA ----------------
camera = cv2.VideoCapture(0)
prev_time = time.time()

# ---------------- VIDEO STREAM ----------------
def generate_frames():
    global prev_time
    while True:
        success, frame = camera.read()
        if not success:
            break

        frame, prev_time = process_frame(frame, prev_time)

        ret, buffer = cv2.imencode(".jpg", frame)
        frame = buffer.tobytes()

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
        )

# ---------------- ROUTES ----------------
@app.route("/health")
def health():
    return {"status": "ok"}

@app.route("/")
def home():
    return "🔥 Face Emotion Recognition API (Production Ready)"

@app.route("/video")
def video():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )

@app.route("/analytics")
def analytics():
    return jsonify(get_analytics())

@app.route("/export")
def export():
    export_csv()
    return jsonify({"status": "CSV exported successfully"})

@app.route("/ui")
def ui():
    return send_from_directory("../Frontend", "index.html")

@app.route("/ui/<path:path>")
def ui_files(path):
    return send_from_directory("../Frontend", path)

# ---------------- MAIN ----------------
if __name__ == "__main__":
    app.run(debug=True)
