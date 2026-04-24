import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent

MODEL_DIR = ROOT_DIR / 'model'
DEFAULT_CLASSIFIER_PATH = MODEL_DIR / 'model.h5'
DEFAULT_CLASS_INDICES_PATH = MODEL_DIR / 'class_indices.json'
DEFAULT_DETECTOR_OUTPUT = ROOT_DIR / 'detector_output'
CLASSIFIER_IMG_SIZE = (64, 64)
YOLO_IMG_SIZE = 640


def import_yolo():
    try:
        from ultralytics import YOLO
        return YOLO
    except ImportError as exc:
        raise ImportError(
            "The ultralytics package is required for detector training and inference. "
            "Install it with `pip install ultralytics opencv-python` or `pip install -r Backend/requirements.txt`."
        ) from exc


def load_classifier(classifier_path: Path, class_indices_path: Path):
    if not classifier_path.exists():
        raise FileNotFoundError(f"Classifier file not found: {classifier_path}")
    if not class_indices_path.exists():
        raise FileNotFoundError(f"Class indices file not found: {class_indices_path}")

    classifier = tf.keras.models.load_model(str(classifier_path))

    with open(class_indices_path, 'r', encoding='utf-8') as f:
        raw_indices = json.load(f)

    class_map = {}
    for key, value in raw_indices.items():
        try:
            index = int(value)
        except Exception:
            index = value
        class_map[index] = str(key)

    return classifier, class_map


def _tensor_to_numpy(value):
    if value is None:
        return None
    try:
        return value.cpu().numpy()
    except Exception:
        try:
            return np.asarray(value)
        except Exception:
            return np.array(value)


def _to_scalar(value, default=0.0):
    arr = _tensor_to_numpy(value)
    if arr is None:
        return default
    arr = np.asarray(arr).flatten()
    if arr.size == 0:
        return default
    return float(arr[0])


def yolo_label_from_row(row, image_width, image_height):
    x1 = float(row['x1'])
    y1 = float(row['y1'])
    x2 = float(row['x2'])
    y2 = float(row['y2'])

    x1 = max(0.0, min(x1, image_width))
    x2 = max(0.0, min(x2, image_width))
    y1 = max(0.0, min(y1, image_height))
    y2 = max(0.0, min(y2, image_height))

    width = x2 - x1
    height = y2 - y1
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid bbox: {x1},{y1},{x2},{y2}")

    cx = x1 + width / 2.0
    cy = y1 + height / 2.0

    return cx / image_width, cy / image_height, width / image_width, height / image_height


def prepare_yolo_dataset(csv_path: Path, images_dir: Path, output_dir: Path, val_ratio: float = 0.2, random_state: int = 42):
    csv_path = Path(csv_path)
    images_dir = Path(images_dir)
    output_dir = Path(output_dir)

    if not csv_path.exists():
        raise FileNotFoundError(f"Annotation CSV not found: {csv_path}")
    if not images_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {images_dir}")

    df = pd.read_csv(csv_path)
    required_cols = {'file_name', 'width', 'height', 'x1', 'y1', 'x2', 'y2', 'category'}
    if not required_cols.issubset(set(df.columns)):
        raise ValueError(f"CSV must contain columns: {sorted(required_cols)}")

    image_map = {}
    for path in images_dir.rglob('*'):
        if path.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp'}:
            image_map[path.name] = path

    if not image_map:
        raise ValueError(f"No images found under {images_dir}")

    output_images_train = output_dir / 'images' / 'train'
    output_images_val = output_dir / 'images' / 'val'
    output_labels_train = output_dir / 'labels' / 'train'
    output_labels_val = output_dir / 'labels' / 'val'

    for path in [output_images_train, output_images_val, output_labels_train, output_labels_val]:
        path.mkdir(parents=True, exist_ok=True)

    grouped = df.groupby('file_name')
    image_names = sorted(grouped.groups.keys())

    from sklearn.model_selection import train_test_split
    train_names, val_names = train_test_split(image_names, test_size=val_ratio, random_state=random_state)

    def write_split(names, target_image_dir, target_label_dir):
        for image_name in names:
            rows = grouped.get_group(image_name)
            src_image = image_map.get(image_name)
            if src_image is None:
                print(f"Warning: image file not found for {image_name}")
                continue

            dst_image = target_image_dir / image_name
            if not dst_image.exists():
                shutil.copy2(src_image, dst_image)

            with Image.open(src_image) as img:
                img_width, img_height = img.size

            label_lines = []
            for _, row in rows.iterrows():
                try:
                    x_center, y_center, w_norm, h_norm = yolo_label_from_row(row, img_width, img_height)
                except ValueError as exc:
                    print(f"Skipping invalid bbox for {image_name}: {exc}")
                    continue
                original_class_id = int(row['category'])
                yolo_class_id = class_id_to_yolo_id[original_class_id]
                label_lines.append(f"{yolo_class_id} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}")

            if not label_lines:
                continue

            label_path = target_label_dir / f"{Path(image_name).stem}.txt"
            label_path.write_text('\n'.join(label_lines), encoding='utf-8')

    write_split(train_names, output_images_train, output_labels_train)
    write_split(val_names, output_images_val, output_labels_val)

    raw_class_ids = sorted(df['category'].astype(int).unique().tolist())
    class_id_to_yolo_id = {orig_id: idx for idx, orig_id in enumerate(raw_class_ids)}
    names = {yolo_id: str(orig_id) for orig_id, yolo_id in class_id_to_yolo_id.items()}

    data_yaml = output_dir / 'data.yaml'
    yaml_text = (
        f"train: {str(output_images_train).replace('\\', '/')}\n"
        f"val: {str(output_images_val).replace('\\', '/')}\n"
        f"nc: {len(names)}\n"
        "names:\n"
    )
    for class_id, class_name in names.items():
        yaml_text += f"  {class_id}: '{class_name}'\n"

    data_yaml.write_text(yaml_text, encoding='utf-8')

    print(f"YOLO dataset prepared at: {output_dir}")
    print(f"Train images: {len(train_names)}, Val images: {len(val_names)}")
    print(f"Classes: {len(names)}")
    print(f"Data config: {data_yaml}")
    return data_yaml


def train_detector(data_yaml: Path, weights: str = 'yolov8n.pt', epochs: int = 30, batch_size: int = 16, imgsz: int = YOLO_IMG_SIZE, project: Path = DEFAULT_DETECTOR_OUTPUT, name: str = 'sign_detector'):
    data_yaml = Path(data_yaml)
    if not data_yaml.exists():
        raise FileNotFoundError(f"YOLO data yaml not found: {data_yaml}")

    YOLO = import_yolo()
    model = YOLO(weights)
    print(f"Training detector with data={data_yaml}, epochs={epochs}, batch_size={batch_size}, imgsz={imgsz}")

    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch_size,
        project=str(project),
        name=name,
        exist_ok=True
    )

    best_model = project / name / 'weights' / 'best.pt'
    if not best_model.exists():
        raise FileNotFoundError(f"Expected detector weights not found after training: {best_model}")

    print(f"Detector training completed: {best_model}")
    return best_model


def preprocess_classifier_crop(crop: Image.Image) -> np.ndarray:
    crop = crop.convert('RGB').resize(CLASSIFIER_IMG_SIZE, Image.BILINEAR)
    arr = np.asarray(crop, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def classify_crop(classifier, class_map, crop: Image.Image):
    arr = preprocess_classifier_crop(crop)
    preds = classifier.predict(arr, verbose=0)[0]
    label_idx = int(np.argmax(preds))
    confidence = float(preds[label_idx])
    class_label = class_map.get(label_idx, str(label_idx))
    return class_label, confidence, preds.tolist()


def detect_and_classify_image(image_path: Path, detector_weights: Path, classifier, class_map, conf_threshold: float = 0.25, iou_threshold: float = 0.45):
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not detector_weights.exists():
        raise FileNotFoundError(f"Detector weights not found: {detector_weights}")

    YOLO = import_yolo()
    detector = YOLO(str(detector_weights))
    results = detector.predict(source=str(image_path), conf=conf_threshold, iou=iou_threshold, max_det=50)
    if not results:
        return []

    result = results[0]
    image = Image.open(image_path).convert('RGB')
    image_width, image_height = image.size

    detections = []
    for box in result.boxes:
        coords = _tensor_to_numpy(getattr(box, 'xyxy', None))
        if coords is None:
            continue
        coords = np.asarray(coords).flatten()
        if coords.size < 4:
            continue

        x1 = int(max(0, min(float(coords[0]), image_width - 1)))
        y1 = int(max(0, min(float(coords[1]), image_height - 1)))
        x2 = int(max(0, min(float(coords[2]), image_width - 1)))
        y2 = int(max(0, min(float(coords[3]), image_height - 1)))

        if x2 <= x1 or y2 <= y1:
            continue

        conf = _to_scalar(getattr(box, 'conf', None), default=0.0)
        det_class_idx = int(_to_scalar(getattr(box, 'cls', None), default=0.0))

        crop = image.crop((x1, y1, x2, y2))
        class_label, class_conf, class_probs = classify_crop(classifier, class_map, crop)

        detections.append({
            'bbox': [x1, y1, x2, y2],
            'detector_confidence': conf,
            'detector_class_id': det_class_idx,
            'classifier_class_id': class_label,
            'classifier_confidence': class_conf,
            'classifier_probabilities': class_probs
        })

    return detections


def draw_detections(image_path: Path, detections, output_path: Path = None):
    try:
        import cv2
    except ImportError as exc:
        raise ImportError(
            "OpenCV is required for drawing annotated images. "
            "Install it with `pip install opencv-python` or `pip install -r Backend/requirements.txt`."
        ) from exc

    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Unable to open image for drawing: {image_path}")

    for item in detections:
        x1, y1, x2, y2 = item['bbox']
        label = f"{item['classifier_class_id']} ({item['classifier_confidence']:.2f})"
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(image, label, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    if output_path is not None:
        cv2.imwrite(str(output_path), image)
        print(f"Annotated image saved to: {output_path}")

    return image


def main():
    parser = argparse.ArgumentParser(description='YOLO Detector + Sign Classifier Pipeline')
    parser.add_argument('--prepare-data', action='store_true', help='Convert CSV annotations to YOLO dataset structure')
    parser.add_argument('--train-detector', action='store_true', help='Train the YOLO detector')
    parser.add_argument('--infer', action='store_true', help='Run detector + classifier on an image')
    parser.add_argument('--csv', type=str, help='Path to annotation CSV file')
    parser.add_argument('--images-dir', type=str, help='Path to directory containing raw images')
    parser.add_argument('--output-dir', type=str, default=str(ROOT_DIR / 'objdet_dataset'), help='Output directory for YOLO dataset or training results')
    parser.add_argument('--data-yaml', type=str, help='Path to YOLO data.yaml file')
    parser.add_argument('--weights', type=str, default='yolov8n.pt', help='Pretrained YOLO backbone or weights file')
    parser.add_argument('--detector-weights', type=str, help='Path to trained YOLO detector weights for inference')
    parser.add_argument('--classifier-model', type=str, default=str(DEFAULT_CLASSIFIER_PATH), help='Path to classifier model.h5')
    parser.add_argument('--class-indices', type=str, default=str(DEFAULT_CLASS_INDICES_PATH), help='Path to class_indices.json')
    parser.add_argument('--image', type=str, help='Path to image for inference')
    parser.add_argument('--epochs', type=int, default=30, help='Detector training epochs')
    parser.add_argument('--batch-size', type=int, default=16, help='Detector training batch size')
    parser.add_argument('--imgsz', type=int, default=YOLO_IMG_SIZE, help='YOLO training image size')
    parser.add_argument('--conf-thres', type=float, default=0.25, help='Detector confidence threshold for inference')
    parser.add_argument('--iou-thres', type=float, default=0.45, help='Detector IOU threshold for inference')
    parser.add_argument('--save-annotated', type=str, help='Path to save annotated inference image')
    args = parser.parse_args()

    if args.prepare_data:
        if not args.csv or not args.images_dir:
            raise ValueError('prepare-data requires --csv and --images-dir')
        prepare_yolo_dataset(Path(args.csv), Path(args.images_dir), Path(args.output_dir))
        return

    if args.train_detector:
        if not args.data_yaml:
            raise ValueError('train-detector requires --data-yaml')
        train_detector(Path(args.data_yaml), weights=args.weights, epochs=args.epochs, batch_size=args.batch_size, imgsz=args.imgsz, project=Path(args.output_dir))
        return

    if args.infer:
        if not args.image or not args.detector_weights:
            raise ValueError('infer requires --image and --detector-weights')

        classifier, class_map = load_classifier(Path(args.classifier_model), Path(args.class_indices))
        detections = detect_and_classify_image(Path(args.image), Path(args.detector_weights), classifier, class_map, conf_threshold=args.conf_thres, iou_threshold=args.iou_thres)

        print(json.dumps({'image': str(args.image), 'detections': detections}, indent=2, ensure_ascii=False))

        if args.save_annotated:
            draw_detections(Path(args.image), detections, Path(args.save_annotated))
        return

    parser.print_help()


if __name__ == '__main__':
    main()
