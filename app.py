from flask import Flask, render_template, request, send_from_directory
from deepface import DeepFace
from diffusers import StableDiffusionPipeline
import torch
import os
import threading
import hashlib

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
DB_FOLDER = "database"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(DB_FOLDER, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------
# 🧠 Load Stable Diffusion model in background
# ---------------------------
pipe = None
def load_model():
    global pipe
    print("🧠 Loading Stable Diffusion model... please wait...")
    pipe = StableDiffusionPipeline.from_pretrained("runwayml/stable-diffusion-v1-5")
    pipe = pipe.to(device)
    print("✅ Model loaded and ready!")

threading.Thread(target=load_model).start()

# ---------------------------
# 🎨 Generate sketch from text
# ---------------------------
def generate_sketch_from_text(prompt):
    filename = hashlib.md5(prompt.encode()).hexdigest() + ".png"
    path = os.path.join(UPLOAD_FOLDER, filename)

    if os.path.exists(path):
        print(f"⚡ Using cached sketch for: {prompt}")
        return path  

    print(f"🎨 Generating new sketch for: {prompt}")
    image = pipe(prompt + " realistic face sketch, pencil drawing, black and white, investigation sketch style").images[0]
    image.save(path)
    print(f"✅ New sketch saved at: {path}")
    return path

# ---------------------------
# 🌐 Routes
# ---------------------------
@app.route('/')
def index():
    return render_template("index.html")

@app.route('/generate', methods=['POST'])
def generate():
    text = request.form.get('description', '')
    file = request.files.get('sketch_upload')
    best_match = None
    best_score = 9999

    # Option 1: If user uploaded a sketch
    if file and file.filename != "":
        filename = file.filename
        path = os.path.join(UPLOAD_FOLDER, filename)
        file.save(path)
        sketch_path = path
        print(f"📸 Uploaded sketch received: {filename}")

    # Option 2: If user entered text
    elif text.strip() != "":
        print(f"Generating sketch for: {text}")
        sketch_path = generate_sketch_from_text(text)

    else:
        return "❌ Please provide either a text description or upload a sketch image."

    # Matching process
    print("🔍 Comparing with database images...")
    for img in os.listdir(DB_FOLDER):
        db_path = os.path.join(DB_FOLDER, img)
        try:
            result = DeepFace.verify(
                img1_path=sketch_path,
                img2_path=db_path,
                detector_backend='opencv',
                enforce_detection=False
            )
            distance = result["distance"]
            if distance < best_score:
                best_score = distance
                best_match = img
        except Exception as e:
            print("⚠️ Error comparing:", e)

    print(f"✅ Match found: {best_match} (Score: {best_score})")
    return render_template(
        "result.html",
        text=text,
        sketch=os.path.basename(sketch_path),
        match=best_match,
    )

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)

@app.route('/database/<filename>')
def database_file(filename):
    return send_from_directory(DB_FOLDER, filename)

if __name__ == '__main__':
    app.run(debug=False)