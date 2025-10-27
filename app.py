from flask import Flask, Response, jsonify
from flask_cors import CORS
import cv2
import threading
import os
from detector import process_frame

app = Flask(__name__)
CORS(app)

camera = cv2.VideoCapture(0)

# Variabel global dengan lock agar thread aman
current_count = 0
lock = threading.Lock()

max_count = 10

def generate_frames():
    global current_count
    while True:
        success, frame = camera.read()
        if not success:
            break
        frame, count = process_frame(frame)

        # Simpan count ke variabel global dengan lock
        with lock:
            current_count = count

        _, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/count')
def count():
    global current_count
    with lock:
        count_value = current_count
    status = "✅ Lolos!" if count_value >= max_count else "Menunggu..."
    return jsonify({
        "count": count_value,
        "max_count": max_count,
        "status": status
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, threaded=True)
