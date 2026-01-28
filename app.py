import os
import cv2
import numpy as np
import base64
from flask import Flask, render_template, request, jsonify
from mtcnn import MTCNN
from PIL import Image
from transformers import pipeline
import io

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max upload

# --- 1. LOAD THE STRONGEST MODEL ---
print("Loading Advanced Synthetic Detector...")
# umm-maybe/AI-image-detector is currently top-tier for synthetic portraits
detector_pipe = pipeline("image-classification", model="umm-maybe/AI-image-detector")

# Face detector for the first stage check
face_tracker = MTCNN()

def deep_scan(input_img_bytes):
    # Convert bytes to numpy array
    nparr = np.frombuffer(input_img_bytes, np.uint8)
    input_img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if input_img is None:
        return "⚠️ Error: Invalid image data.", None
    
    # RGB version for PIL and processing
    img_rgb = cv2.cvtColor(input_img, cv2.COLOR_BGR2RGB)
    
    # --- STAGE 1: HUMAN FACE CHECK ---
    faces = face_tracker.detect_faces(img_rgb)
    
    if len(faces) == 0:
        return "❌ NOT A HUMAN FACE: The system did not find a face in this image.", None
    
    # --- STAGE 2: AI GENERATION ANALYSIS ---
    # Convert to PIL for the transformer model
    pil_img = Image.fromarray(img_rgb)
    
    # Run the model
    results = detector_pipe(pil_img)
    
    # The model outputs: [{'label': 'artificial', 'score': 0.99}, {'label': 'human', 'score': 0.01}]
    score_map = {res['label']: res['score'] for res in results}
    
    # Get scores (Handles variations in label names)
    ai_prob = score_map.get('artificial', 0) + score_map.get('fake', 0)
    human_prob = score_map.get('human', 0) + score_map.get('real', 0)
    
    # --- STAGE 3: RESULT DETERMINATION ---
    if ai_prob > 0.60:
        outcome = "🚨 AI GENERATED (FAKE)"
        confidence = ai_prob * 100
        color = (0, 0, 255) # BGR: Red for box
    else:
        outcome = "✅ REAL HUMAN (GENUINE)"
        confidence = human_prob * 100
        color = (0, 255, 0) # BGR: Green for box

    # Create the report text
    final_report = (
        f"ANALYSIS COMPLETE\n"
        f"------------------\n"
        f"RESULT: {outcome}\n"
        f"CONFIDENCE: {confidence:.2f}%\n\n"
        f"AI Pattern Match: {ai_prob*100:.1f}%\n"
        f"Human Pattern Match: {human_prob*100:.1f}%\n\n"
        f"Technical Note: This scan looks for synthetic pixel \n"
        f"distributions common in Midjourney and Flux."
    )

    # Draw face box on display image
    x, y, w, h = faces[0]['box']
    cv2.rectangle(input_img, (x, y), (x+w, y+h), color, 4)
    
    # Encode processed image to base64
    _, buffer = cv2.imencode('.jpg', input_img)
    img_base64 = base64.b64encode(buffer).decode('utf-8')
    img_uri = f"data:image/jpeg;base64,{img_base64}"

    return final_report, img_uri

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/detect', methods=['POST'])
def detect():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    if file:
        img_bytes = file.read()
        report, img_uri = deep_scan(img_bytes)
        
        return jsonify({
            'report': report,
            'image': img_uri
        })

if __name__ == '__main__':
    # Ensure upload folder exists
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    app.run(debug=True, port=5000)