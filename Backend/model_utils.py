import numpy as np
import json
import os
from PIL import Image
import io
import tensorflow as tf

IMG_SIZE = (64, 64)

# Load model once at startup
_model = None
_categories = None
_class_indices = None
_eval_results = None

def load_all():
    global _model, _categories, _class_indices, _eval_results
    
    base_dir = os.path.dirname(__file__)
    model_path = os.path.join(base_dir, 'model', 'model.h5')
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    _model = tf.keras.models.load_model(model_path)
    print(f"✅ Model loaded from {model_path}")
    
    cat_path = os.path.join(base_dir, 'categories.json')
    if not os.path.exists(cat_path):
        raise FileNotFoundError(f"Categories file not found: {cat_path}")
    with open(cat_path, 'r', encoding='utf-8') as f:
        _categories = json.load(f)
    
    idx_path = os.path.join(base_dir, 'model', 'class_indices.json')
    _class_indices = {}
    if os.path.exists(idx_path):
        with open(idx_path, 'r') as f:
            _class_indices = json.load(f)
            _class_indices = {v: k for k, v in _class_indices.items()}  # invert
    
    eval_path = os.path.join(base_dir, 'model', 'eval_results.json')
    if os.path.exists(eval_path):
        with open(eval_path, 'r') as f:
            _eval_results = json.load(f)

def preprocess_image(image_bytes: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    img = img.resize(IMG_SIZE)
    arr = np.array(img) / 255.0
    return np.expand_dims(arr, axis=0)

def predict(image_bytes: bytes) -> dict:
    arr = preprocess_image(image_bytes)
    preds = _model.predict(arr, verbose=0)[0]
    
    top3_indices = np.argsort(preds)[::-1][:3]
    
    best_idx = int(top3_indices[0])
    confidence = float(preds[best_idx])
    
    # Map index to class label
    if _class_indices:
        class_label = _class_indices.get(best_idx, str(best_idx))
    else:
        class_label = str(best_idx)
    
    category = _categories.get(class_label, {
        "nom": f"Panneau #{class_label}",
        "signification": "Panneau non identifié",
        "action": "Soyez prudent",
        "couleur": "#6366f1",
        "type": "info"
    })
    
    top3 = []
    for idx in top3_indices:
        lbl = _class_indices.get(int(idx), str(idx)) if _class_indices else str(idx)
        cat = _categories.get(lbl, {"nom": f"Panneau #{lbl}"})
        top3.append({
            "class_id": lbl,
            "nom": cat.get("nom", f"Classe {lbl}"),
            "confidence": float(preds[idx])
        })
    
    return {
        "class_id": class_label,
        "confidence": confidence,
        "nom": category["nom"],
        "signification": category["signification"],
        "action": category["action"],
        "couleur": category["couleur"],
        "type": category["type"],
        "top3": top3,
        "low_confidence": confidence < 0.5
    }

def get_eval_results():
    return _eval_results

def get_categories():
    return _categories