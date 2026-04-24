import os
import json
import shutil
import warnings
import zipfile
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

warnings.filterwarnings('ignore')
np.random.seed(42)
tf.random.set_seed(42)

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
MODEL_DIR = SCRIPT_DIR / 'model'
RESULTS_DIR = PROJECT_ROOT / 'results'
OUTPUT_DIR = PROJECT_ROOT / 'dataset_organized'

# Configuration
class Config:
    IMG_SIZE = (64, 64)
    BATCH_SIZE = 32
    EPOCHS_PHASE1 = 20
    EPOCHS_PHASE2 = 15
    LABEL_COL = 'category'  # Adjust based on your excel file
    FILENAME_COL = 'file_name'  # Adjust based on your excel file
    BASE_OUTPUT = OUTPUT_DIR
    MODEL_PATH = MODEL_DIR / 'model.h5'
    CLASS_INDICES_PATH = MODEL_DIR / 'class_indices.json'
    TRAINING_CURVES_PATH = RESULTS_DIR / 'training_curves.png'
    CONFUSION_MATRIX_PATH = RESULTS_DIR / 'confusion_matrix.png'
    EVAL_RESULTS_PATH = MODEL_DIR / 'eval_results.json'

def setup_directories():
    """Create necessary directories"""
    os.makedirs(Config.BASE_OUTPUT, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)


def resolve_path(path_str, search_dirs=None):
    candidate = Path(path_str)
    if candidate.is_absolute():
        return candidate

    if search_dirs is None:
        search_dirs = [SCRIPT_DIR, PROJECT_ROOT]

    for directory in search_dirs:
        resolved = directory / candidate
        if resolved.exists():
            return resolved

    return (Path(path_str)).resolve()


def load_annotation_file(file_path):
    """Load annotation file (Excel or CSV)"""
    file_path = Path(file_path)
    if file_path.suffix.lower() in ('.xlsx', '.xls'):
        df = pd.read_excel(file_path)
    elif file_path.suffix.lower() == '.csv':
        df = pd.read_csv(file_path)
    else:
        raise ValueError("Unsupported file format. Use .xlsx, .xls, or .csv")
    
    print(f"Loaded annotation file: {file_path}")
    print(f"Columns: {df.columns.tolist()}")
    print(f"First 5 rows:\n{df.head()}")
    print(f"Total samples: {len(df)}")
    
    return df

def find_image_folder(data_path):
    """Find the folder containing images"""
    for root, dirs, files in os.walk(data_path):
        for file in files:
            if file.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp')):
                return root
    return None

def organize_dataset(df, image_folder, output_folder):
    """Organize images into class folders"""
    success = 0
    errors = 0
    class_counts = {}

    required_bbox_cols = ['x1', 'y1', 'x2', 'y2']
    if not all(col in df.columns for col in required_bbox_cols):
        raise ValueError(f"Annotation file must contain bbox columns: {required_bbox_cols}")

    image_folder = Path(image_folder)
    output_folder = Path(output_folder)

    # Build lookup once to avoid scanning the image folder for every row.
    image_map = {}
    for path in image_folder.rglob('*'):
        if path.is_file() and path.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp'}:
            name = path.name
            if name not in image_map:
                image_map[name] = path

    if len(image_map) == 0:
        raise ValueError(f"No image files found in {image_folder}")

    for idx, row in df.iterrows():
        try:
            label = str(row[Config.LABEL_COL])
            fname = str(row[Config.FILENAME_COL])
            x1 = int(round(row['x1']))
            y1 = int(round(row['y1']))
            x2 = int(round(row['x2']))
            y2 = int(round(row['y2']))

            src = image_map.get(fname)
            if not src or not src.exists():
                errors += 1
                if errors <= 10:
                    print(f"Warning: Image not found - {fname}")
                continue

            with Image.open(src) as img:
                width, height = img.size
                x1 = max(0, min(x1, width - 1))
                y1 = max(0, min(y1, height - 1))
                x2 = max(0, min(x2, width))
                y2 = max(0, min(y2, height))
                if x2 <= x1 or y2 <= y1:
                    raise ValueError(f"Invalid bbox for {fname}: {(x1, y1, x2, y2)}")

                crop = img.crop((x1, y1, x2, y2)).convert('RGB')

                class_dir = output_folder / label
                class_dir.mkdir(parents=True, exist_ok=True)

                dst_name = f"{Path(fname).stem}_{idx}{Path(fname).suffix}"
                dst = class_dir / dst_name
                crop.save(dst)

            success += 1
            class_counts[label] = class_counts.get(label, 0) + 1

        except Exception as e:
            errors += 1
            if errors <= 10:
                print(f"Error processing row {idx} ({fname}): {e}")

    print(f"✅ Successfully organized: {success} cropped samples")
    print(f"❌ Errors: {errors}")

    return class_counts

def create_data_generators():
    """Create train and validation data generators"""
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.2,
        horizontal_flip=False,
        brightness_range=[0.8, 1.2],
        validation_split=0.2
    )
    
    val_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2
    )
    
    train_gen = train_datagen.flow_from_directory(
        Config.BASE_OUTPUT,
        target_size=Config.IMG_SIZE,
        batch_size=Config.BATCH_SIZE,
        class_mode='categorical',
        subset='training',
        shuffle=True,
        seed=42
    )
    
    val_gen = val_datagen.flow_from_directory(
        Config.BASE_OUTPUT,
        target_size=Config.IMG_SIZE,
        batch_size=Config.BATCH_SIZE,
        class_mode='categorical',
        subset='validation',
        shuffle=False,
        seed=42
    )
    
    print(f"Training samples: {train_gen.samples}")
    print(f"Validation samples: {val_gen.samples}")
    print(f"Number of classes: {train_gen.num_classes}")
    
    # Save class indices
    with open(Config.CLASS_INDICES_PATH, 'w') as f:
        json.dump(train_gen.class_indices, f, indent=4)
    
    return train_gen, val_gen

def build_model(num_classes):
    """Build a complete CNN model from scratch."""
    model = models.Sequential([
        layers.Input(shape=(Config.IMG_SIZE[0], Config.IMG_SIZE[1], 3)),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.35),

        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.4),

        layers.Flatten(),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0008),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model, None

def train_model(model, train_gen, val_gen):
    """Train the model in two phases"""
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-7, verbose=1),
        ModelCheckpoint(Config.MODEL_PATH, monitor='val_accuracy', save_best_only=True, verbose=1)
    ]
    
    print("="*50)
    print("Phase 1: Training with frozen base model...")
    print("="*50)
    history1 = model.fit(
        train_gen,
        epochs=Config.EPOCHS_PHASE1,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1
    )
    
    return history1

def fine_tune_model(model, base_model, train_gen, val_gen):
    """Continue training the model with a lower learning rate."""
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-7, verbose=1),
        ModelCheckpoint(Config.MODEL_PATH, monitor='val_accuracy', save_best_only=True, verbose=1)
    ]
    
    print("="*50)
    print("Phase 2: Continued training with a lower learning rate...")
    print("="*50)
    history2 = model.fit(
        train_gen,
        epochs=Config.EPOCHS_PHASE2,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1
    )
    
    return history2

def plot_training_history(history1, history2):
    """Plot and save training history"""
    # Combine histories
    combined_history = {}
    for key in history1.history:
        combined_history[key] = history1.history[key] + history2.history[key]
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Training Curves - Traffic Sign Detector', fontsize=14, fontweight='bold')
    
    epochs_total = len(combined_history['accuracy'])
    x = range(1, epochs_total + 1)
    phase2_start = len(history1.history['accuracy'])
    
    # Accuracy plot
    axes[0].plot(x, combined_history['accuracy'], 'b-', label='Train Accuracy', linewidth=2)
    axes[0].plot(x, combined_history['val_accuracy'], 'r-', label='Val Accuracy', linewidth=2)
    axes[0].axvline(x=phase2_start, color='gray', linestyle='--', alpha=0.7, label='Fine-tuning start')
    axes[0].set_title('Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim([0, 1])
    
    # Loss plot
    axes[1].plot(x, combined_history['loss'], 'b-', label='Train Loss', linewidth=2)
    axes[1].plot(x, combined_history['val_loss'], 'r-', label='Val Loss', linewidth=2)
    axes[1].axvline(x=phase2_start, color='gray', linestyle='--', alpha=0.7, label='Fine-tuning start')
    axes[1].set_title('Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(Config.TRAINING_CURVES_PATH, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Training curves saved to: {Config.TRAINING_CURVES_PATH}")

def evaluate_model(model, val_gen):
    """Evaluate model and generate metrics"""
    print("\n" + "="*50)
    print("FINAL MODEL EVALUATION")
    print("="*50)
    
    # Evaluate
    val_loss, val_acc = model.evaluate(val_gen, verbose=1)
    print(f"\n✅ Validation Accuracy: {val_acc*100:.2f}%")
    print(f"📉 Validation Loss: {val_loss:.4f}")
    
    # Predictions
    val_gen.reset()
    y_pred_probs = model.predict(val_gen, verbose=1)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = val_gen.classes
    
    # Classification Report
    labels = list(range(val_gen.num_classes))
    class_names = [str(i) for i in labels]
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )
    report_df = pd.DataFrame(report).transpose()
    
    print("\nClassification Report (first 15 classes):")
    print(report_df.head(15).to_string())
    
    # Save full report
    report_df.to_csv(RESULTS_DIR / 'classification_report.csv', index=True)
    print(f"\nFull classification report saved to: {RESULTS_DIR / 'classification_report.csv'}")
    
    # Overall metrics
    weighted_f1 = float(report['weighted avg']['f1-score'])
    macro_f1 = float(report['macro avg']['f1-score'])
    print(f"\n{'='*50}")
    print(f"Weighted F1-Score: {weighted_f1:.4f}")
    print(f"Macro F1-Score: {macro_f1:.4f}")
    print(f"{'='*50}")
    
    metrics = {
        'val_loss': float(val_loss),
        'val_accuracy': float(val_acc),
        'weighted_f1': weighted_f1,
        'macro_f1': macro_f1,
        'num_classes': val_gen.num_classes,
        'total_params': int(model.count_params())
    }
    save_eval_results(metrics)
    return y_true, y_pred

def plot_confusion_matrix(y_true, y_pred, num_classes):
    """Plot and save confusion matrix"""
    fig, ax = plt.subplots(figsize=(16, 14))
    cm = confusion_matrix(y_true, y_pred)
    with np.errstate(divide='ignore', invalid='ignore'):
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    cm_normalized = np.nan_to_num(cm_normalized)

    sns.heatmap(
        cm_normalized,
        annot=False,
        fmt='.2f',
        cmap='Blues',
        ax=ax,
        xticklabels=range(num_classes),
        yticklabels=range(num_classes)
    )
    ax.set_title('Normalized Confusion Matrix', fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('Predicted Class', fontsize=12)
    ax.set_ylabel('True Class', fontsize=12)

    plt.tight_layout()
    plt.savefig(Config.CONFUSION_MATRIX_PATH, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Confusion matrix saved to: {Config.CONFUSION_MATRIX_PATH}")

def save_eval_results(metrics):
    """Save evaluation metrics to the model directory for the API."""
    with open(Config.EVAL_RESULTS_PATH, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=4)
    print(f"Evaluation results saved to: {Config.EVAL_RESULTS_PATH}")

def main(data_path, annotation_file):
    """Main execution function"""
    print("TensorFlow version:", tf.__version__)
    print("GPU Available:", tf.config.list_physical_devices('GPU'))
    
    # Setup
    setup_directories()

    data_path = resolve_path(data_path, search_dirs=[SCRIPT_DIR, PROJECT_ROOT])
    if not data_path.exists():
        raise FileNotFoundError(f"Data path not found: {data_path}")

    annotation_path = resolve_path(annotation_file, search_dirs=[data_path, SCRIPT_DIR, PROJECT_ROOT])
    if not annotation_path.exists():
        raise FileNotFoundError(f"Annotation file not found: {annotation_path}")

    df = load_annotation_file(annotation_path)
    
    # Find image folder
    image_folder = find_image_folder(data_path)
    if not image_folder:
        raise ValueError(f"No images found in the specified data path: {data_path}")

    print(f"\nImages found in: {image_folder}")
    
    # Organize dataset
    class_counts = organize_dataset(df, image_folder, Config.BASE_OUTPUT)
    
    if len(class_counts) == 0:
        raise ValueError("No images were organized. Please check your column names and file paths.")
    
    print(f"\nTotal classes: {len(class_counts)}")
    print(f"Min images per class: {min(class_counts.values())}")
    print(f"Max images per class: {max(class_counts.values())}")
    print(f"Avg images per class: {np.mean(list(class_counts.values())):.1f}")
    
    # Create data generators
    train_gen, val_gen = create_data_generators()
    
    # Build model
    model, base_model = build_model(train_gen.num_classes)
    model.summary()
    print(f"\nTotal parameters: {model.count_params():,}")
    
    # Train model
    history1 = train_model(model, train_gen, val_gen)
    history2 = fine_tune_model(model, base_model, train_gen, val_gen)
    
    # Plot results
    plot_training_history(history1, history2)
    
    # Load best model and evaluate
    best_model = tf.keras.models.load_model(Config.MODEL_PATH)
    y_true, y_pred = evaluate_model(best_model, val_gen)
    
    # Plot confusion matrix
    plot_confusion_matrix(y_true, y_pred, train_gen.num_classes)
    
    print("\n✨ Training completed successfully! ✨")
    print(f"Best model saved to: {Config.MODEL_PATH}")
    print(f"Class indices saved to: {Config.CLASS_INDICES_PATH}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train Traffic Sign Detector CNN Model')
    parser.add_argument('--data_path', type=str, default=str(SCRIPT_DIR / 'data'),
                        help='Path to directory containing images and annotation file')
    parser.add_argument('--annotation_file', type=str, default=str(SCRIPT_DIR / 'data' / 'annotations.csv'),
                        help='Name or relative path of the annotation file (Excel or CSV)')
    parser.add_argument('--label_col', type=str, default='category',
                        help='Column name for labels in annotation file')
    parser.add_argument('--filename_col', type=str, default='file_name',
                        help='Column name for filenames in annotation file')
    parser.add_argument('--img_size', type=int, nargs=2, default=[64, 64],
                        help='Image size (height width)')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for training')
    
    args = parser.parse_args()
    
    # Update configuration
    Config.LABEL_COL = args.label_col
    Config.FILENAME_COL = args.filename_col
    Config.IMG_SIZE = tuple(args.img_size)
    Config.BATCH_SIZE = args.batch_size
    
    main(args.data_path, args.annotation_file)
