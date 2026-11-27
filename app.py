import os
import io
import time
import joblib
import numpy as np
from PIL import Image
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf

app = FastAPI(
    title="CIFAR-10 Vision AI - CNN Image Classifier",
    description="Deep Learning Convolutional Neural Network (CNN) powered image recognition system.",
    version="1.0.0"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
MODEL_PATH = os.path.join(BASE_DIR, "cnn_cifar10.keras")
CLASSES_PATH = os.path.join(BASE_DIR, "class_names.pkl")

# Mount static folder
os.makedirs(STATIC_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

CLASS_METADATA = {
    "airplane": {"emoji": "✈️", "category": "Vehicle", "desc": "Aircraft / Jet / Propeller Plane"},
    "automobile": {"emoji": "🚗", "category": "Vehicle", "desc": "Passenger Car / Sedan / Hatchback"},
    "bird": {"emoji": "🐦", "category": "Animal", "desc": "Avian species / Flying bird"},
    "cat": {"emoji": "🐱", "category": "Animal", "desc": "Feline companion / Domestic cat"},
    "deer": {"emoji": "🦌", "category": "Animal", "desc": "Wild herbivore / Forest deer"},
    "dog": {"emoji": "🐶", "category": "Animal", "desc": "Canine companion / Domestic dog"},
    "frog": {"emoji": "🐸", "category": "Animal", "desc": "Amphibian / Tree frog / Toad"},
    "horse": {"emoji": "🐴", "category": "Animal", "desc": "Equine / Riding horse / Stallion"},
    "ship": {"emoji": "🚢", "category": "Vehicle", "desc": "Ocean vessel / Cargo ship / Boat"},
    "truck": {"emoji": "🚚", "category": "Vehicle", "desc": "Heavy cargo truck / Transport vehicle"}
}

DEFAULT_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

cnn_model = None
class_names = DEFAULT_CLASSES


def load_model_and_classes():
    global cnn_model, class_names
    if os.path.exists(CLASSES_PATH):
        try:
            class_names = joblib.load(CLASSES_PATH)
            print(f"Loaded class names: {class_names}")
        except Exception as e:
            print(f"Warning: Failed to load class_names.pkl: {e}. Using defaults.")

    if cnn_model is None and os.path.exists(MODEL_PATH):
        try:
            cnn_model = tf.keras.models.load_model(MODEL_PATH)
            print("CNN CIFAR-10 model loaded successfully.")
        except Exception as e:
            print(f"Error loading model from {MODEL_PATH}: {e}")

    return cnn_model, class_names


# Load on startup
load_model_and_classes()


@app.get("/", response_class=FileResponse)
async def serve_home():
    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return HTMLResponse("<h2>Frontend error: static/index.html not found</h2>", status_code=404)


@app.get("/health")
async def health_check():
    model, classes = load_model_and_classes()
    return {
        "status": "online",
        "service": "CIFAR-10 CNN Vision AI",
        "model_loaded": model is not None,
        "classes_count": len(classes),
        "classes": classes,
        "input_resolution": "32x32 RGB",
        "architecture": "Conv2D(32) -> MaxPool -> Conv2D(64) -> MaxPool -> Flatten -> Dense(128, Dropout=0.5) -> Dense(10, Softmax)"
    }


@app.get("/classes")
async def get_classes():
    _, classes = load_model_and_classes()
    result = []
    for idx, cname in enumerate(classes):
        meta = CLASS_METADATA.get(cname.lower(), {"emoji": "🏷️", "category": "General", "desc": cname})
        result.append({
            "id": idx,
            "name": cname,
            "emoji": meta["emoji"],
            "category": meta["category"],
            "description": meta["desc"]
        })
    return {"total": len(result), "classes": result}


@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    start_time = time.time()
    model, classes = load_model_and_classes()

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="CNN model is not loaded. Ensure cnn_cifar10.keras exists."
        )

    # Validate content type
    valid_types = ["image/jpeg", "image/png", "image/webp", "image/bmp", "image/gif"]
    if file.content_type and file.content_type.lower() not in valid_types:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{file.content_type}'. Please upload JPEG, PNG, WEBP, or BMP."
        )

    try:
        contents = await file.read()
        if len(contents) == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        # Open image using Pillow
        image = Image.open(io.BytesIO(contents))
        original_width, original_height = image.size
        original_mode = image.mode

        # Convert to RGB (handles RGBA, Grayscale, etc.)
        if image.mode != "RGB":
            image = image.convert("RGB")

        # Resize to CIFAR-10 dimensions (32, 32) using high-quality resampling
        image_resized = image.resize((32, 32), Image.Resampling.BILINEAR)

        # Convert to numpy array & normalize float32 in [0, 1]
        img_array = np.array(image_resized, dtype=np.float32) / 255.0

        # Reshape to batch dimension: (1, 32, 32, 3)
        input_tensor = np.expand_dims(img_array, axis=0)

        # Inference
        predictions = model.predict(input_tensor, verbose=0)[0]

        # Top prediction
        top_idx = int(np.argmax(predictions))
        top_confidence = float(predictions[top_idx]) * 100.0
        predicted_class = classes[top_idx]
        predicted_meta = CLASS_METADATA.get(predicted_class.lower(), {"emoji": "🎯", "category": "Object", "desc": predicted_class})

        # All class probabilities sorted descending
        breakdown = []
        for idx, prob in enumerate(predictions):
            cname = classes[idx]
            meta = CLASS_METADATA.get(cname.lower(), {"emoji": "🏷️", "category": "Object", "desc": cname})
            pct = round(float(prob) * 100.0, 2)
            breakdown.append({
                "class_id": idx,
                "class_name": cname,
                "emoji": meta["emoji"],
                "category": meta["category"],
                "probability": float(prob),
                "confidence_percent": pct
            })

        breakdown.sort(key=lambda x: x["confidence_percent"], reverse=True)

        elapsed_ms = round((time.time() - start_time) * 1000, 1)

        # Generate smart AI diagnosis note
        if top_confidence >= 80.0:
            certainty = "High Confidence"
            insight = f"The CNN strongly detects key spatial feature maps matching a '{predicted_class.capitalize()}' with {top_confidence:.1f}% certainty."
        elif top_confidence >= 50.0:
            certainty = "Moderate Confidence"
            runner_up = breakdown[1]['class_name']
            insight = f"The network identifies dominant patterns of '{predicted_class.capitalize()}', with secondary resemblance to '{runner_up}'."
        else:
            certainty = "Low Confidence / Ambiguous"
            runner_up = breakdown[1]['class_name']
            insight = f"Feature ambiguity observed. Predictions are split between '{predicted_class}' ({top_confidence:.1f}%) and '{runner_up}' ({breakdown[1]['confidence_percent']}%)."

        return {
            "success": True,
            "prediction": {
                "class_name": predicted_class,
                "class_id": top_idx,
                "emoji": predicted_meta["emoji"],
                "category": predicted_meta["category"],
                "description": predicted_meta["desc"],
                "confidence_percent": round(top_confidence, 2),
                "certainty_level": certainty,
                "insight": insight
            },
            "all_classes": breakdown,
            "metadata": {
                "original_resolution": f"{original_width}x{original_height}",
                "original_mode": original_mode,
                "processed_shape": "32x32x3",
                "inference_time_ms": elapsed_ms,
                "file_name": file.filename
            }
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")
