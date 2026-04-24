from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn
from pathlib import Path
from model_utils import load_all, predict, get_eval_results, get_categories
import detect_and_classify

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DETECTOR_WEIGHTS = BASE_DIR / 'detector_output' / 'sign_detector' / 'weights' / 'best.pt'
DEFAULT_CLASSIFIER_MODEL = BASE_DIR / 'model' / 'model.h5'
DEFAULT_CLASS_INDICES = BASE_DIR / 'model' / 'class_indices.json'

app = FastAPI(
    title="Traffic Sign Detector API",
    description="API de reconnaissance de panneaux de signalisation routière",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
async def startup_event():
    load_all()
    print("🚦 Traffic Sign Detector API is ready!")

@app.get("/")
async def root():
    return {"message": "Traffic Sign Detector API", "status": "running"}

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.post("/predict")
async def predict_sign(file: UploadFile = File(...)):
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    image_bytes = await file.read()
    
    if len(image_bytes) == 0:
        raise HTTPException(status_code=400, detail="Empty file")
    
    try:
        result = predict(image_bytes)
        return JSONResponse(content=result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.post("/detect_classify")
async def detect_and_classify_endpoint(
    file: UploadFile = File(...),
    detector_weights: str | None = None,
):
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")

    image_bytes = await file.read()
    if len(image_bytes) == 0:
        raise HTTPException(status_code=400, detail="Empty file")

    weights_path = Path(detector_weights) if detector_weights else DEFAULT_DETECTOR_WEIGHTS
    if not weights_path.exists():
        raise HTTPException(
            status_code=500,
            detail=(
                f"Detector weights not found: {weights_path}. "
                "Train the detector with detect_and_classify.py or provide --detector_weights."
            )
        )

    tmp_image = BASE_DIR / 'temp_detect_image.jpg'
    try:
        classifier, class_map = detect_and_classify.load_classifier(DEFAULT_CLASSIFIER_MODEL, DEFAULT_CLASS_INDICES)
        tmp_image.write_bytes(image_bytes)
        detections = detect_and_classify.detect_and_classify_image(
            tmp_image,
            weights_path,
            classifier,
            class_map,
            conf_threshold=0.25,
            iou_threshold=0.45,
        )
        return JSONResponse(content={'detections': detections})
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Detect+classify error: {str(e)}")
    finally:
        tmp_image.unlink(missing_ok=True)

@app.get("/categories")
async def categories():
    return get_categories()

@app.get("/eval")
async def eval_metrics():
    results = get_eval_results()
    if not results:
        return {"message": "No evaluation results found"}
    return results

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)