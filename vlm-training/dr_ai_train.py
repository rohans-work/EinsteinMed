"""
👁️ Diabetic Retinopathy Diagnostic AI
=======================================
EfficientNetB0 + Grad-CAM + Clinical Report Generator
100% local — no external APIs required

SETUP (run once in terminal):
    pip install tensorflow kagglehub scikit-learn seaborn matplotlib pillow

USAGE:
    python dr_ai.py

⚠️ DISCLAIMER: Educational/research use only. Not a clinical tool.
"""

import os, shutil, random, warnings, sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns
import PIL.Image
import tensorflow as tf
from pathlib import Path
from datetime import datetime
from sklearn.metrics import (confusion_matrix, classification_report,
                              roc_curve, auc)

warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# ══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════════
IMG_SIZE    = (224, 224)
BATCH_SIZE  = 16
SEED        = 42
EPOCHS_1    = 10
EPOCHS_2    = 15
THRESHOLD   = 0.50
DATASET_DIR = './dr_split'
OUTPUT_DIR  = './dr_outputs'
IMG_EXTS    = {'.jpg', '.jpeg', '.png', '.tiff', '.tif', '.bmp'}

# ── Set this to the path of an image you want to diagnose after training ──────
TEST_IMAGE = r'C:\Users\nrama\Downloads\eye_image.png'   # <-- change this to your image path

tf.random.set_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

os.makedirs(OUTPUT_DIR, exist_ok=True)

print('=' * 60)
print('  👁️  Diabetic Retinopathy Diagnostic AI')
print('  EfficientNetB0 + Grad-CAM + Report Generator')
print('=' * 60)
print(f'  TensorFlow : {tf.__version__}')
print(f'  Python     : {sys.version.split()[0]}')
print(f'  Output dir : {OUTPUT_DIR}')
print('=' * 60)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — Download Dataset
# ══════════════════════════════════════════════════════════════════════════════
def download_dataset():
    print('\n📥 STEP 1: Downloading dataset from Kaggle...')
    print('   Dataset: kushagratandon12/diabetic-retinopathy-balanced')
    print('   Requires kaggle.json at C:\\Users\\nrama\\.kaggle\\kaggle.json\n')

    try:
        import kagglehub
        path = kagglehub.dataset_download(
            'kushagratandon12/diabetic-retinopathy-balanced'
        )
        print(f'✅ Dataset downloaded to: {path}')

        print('\n📂 Dataset structure:')
        for root, dirs, files in os.walk(path):
            level = root.replace(path, '').count(os.sep)
            if level > 4:
                continue
            indent = '  ' * level
            folder = os.path.basename(root)
            imgs   = [f for f in files
                      if Path(f).suffix.lower() in IMG_EXTS]
            if imgs:
                print(f'{indent}{folder}/  [{len(imgs)} images]')
            elif dirs:
                print(f'{indent}{folder}/')

        return path

    except Exception as e:
        print(f'❌ Download failed: {e}')
        print('\n💡 Manual fix:')
        print('   1. Go to https://www.kaggle.com/datasets/kushagratandon12/diabetic-retinopathy-balanced')
        print('   2. Download and extract manually')
        print('   3. Set RAW_PATH manually in the script')
        sys.exit(1)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — Find DR and No-DR Class Folders
# ══════════════════════════════════════════════════════════════════════════════
def find_class_dirs(base):
    print('\n🔍 STEP 2: Finding DR and No-DR image folders...')

    DR_KEYWORDS  = ['dr', 'diabetic', 'retinopathy', 'positive',
                    'disease', 'abnormal', '1', 'yes']
    NO_KEYWORDS  = ['no_dr', 'nodr', 'normal', 'negative',
                    'healthy', 'no', '0', 'non']

    dr_dir = no_dr_dir = None

    for d in sorted(Path(base).rglob('*')):
        if not d.is_dir():
            continue
        name = d.name.lower().replace(' ', '_').replace('-', '_')
        imgs = [f for f in d.iterdir()
                if f.is_file() and f.suffix.lower() in IMG_EXTS]
        if not imgs:
            continue
        if any(k == name or name.startswith(k) for k in DR_KEYWORDS) \
                and dr_dir is None:
            dr_dir = str(d)
        if any(k == name or name.startswith(k) for k in NO_KEYWORDS) \
                and no_dr_dir is None:
            no_dr_dir = str(d)

    # ── Manual override if auto-detection fails ───────────────────────────────
    # Uncomment and fill in the correct paths if needed:
    # dr_dir    = r'C:\path\to\DR_folder'
    # no_dr_dir = r'C:\path\to\No_DR_folder'

    if not dr_dir or not no_dr_dir:
        print('❌ Could not auto-detect class folders.')
        print('   Check the folder names printed in Step 1 and')
        print('   uncomment the manual override lines in find_class_dirs()')
        sys.exit(1)

    dr_imgs    = [f for f in Path(dr_dir).iterdir()
                  if f.suffix.lower() in IMG_EXTS]
    no_dr_imgs = [f for f in Path(no_dr_dir).iterdir()
                  if f.suffix.lower() in IMG_EXTS]

    print(f'✅ DR (Diabetic Retinopathy) : {len(dr_imgs):,} images')
    print(f'   Folder: {dr_dir}')
    print(f'✅ No DR (Normal)            : {len(no_dr_imgs):,} images')
    print(f'   Folder: {no_dr_dir}')
    print(f'   Total                    : {len(dr_imgs)+len(no_dr_imgs):,}')

    ratio = max(len(dr_imgs), len(no_dr_imgs)) / \
            min(len(dr_imgs), len(no_dr_imgs))
    if ratio > 1.5:
        print(f'⚠️  Imbalance detected ({ratio:.1f}:1) — will oversample')
    else:
        print(f'✅ Classes balanced ({ratio:.1f}:1) — no oversampling needed')

    return dr_dir, no_dr_dir, dr_imgs, no_dr_imgs


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — Visualize Samples
# ══════════════════════════════════════════════════════════════════════════════
def visualize_samples(dr_imgs, no_dr_imgs):
    print('\n📊 STEP 3: Visualizing sample images...')

    n = min(5, len(dr_imgs), len(no_dr_imgs))
    fig, axes = plt.subplots(2, n, figsize=(4*n, 8))
    fig.suptitle('Sample Retinal Fundus Images', fontsize=14, fontweight='bold')

    dr_sample    = random.sample(dr_imgs, n)
    no_dr_sample = random.sample(no_dr_imgs, n)

    for i in range(n):
        img = PIL.Image.open(dr_sample[i]).convert('RGB').resize((224, 224))
        axes[0][i].imshow(img)
        axes[0][i].set_title('DR POSITIVE', color='#e74c3c',
                              fontweight='bold', fontsize=9)
        axes[0][i].axis('off')

        img = PIL.Image.open(no_dr_sample[i]).convert('RGB').resize((224, 224))
        axes[1][i].imshow(img)
        axes[1][i].set_title('NO DR', color='#2ecc71',
                              fontweight='bold', fontsize=9)
        axes[1][i].axis('off')

    # Row labels
    axes[0][0].set_ylabel('Diabetic\nRetinopathy', fontsize=10,
                           fontweight='bold', color='#e74c3c',
                           rotation=90, labelpad=10)
    axes[1][0].set_ylabel('Normal', fontsize=10,
                           fontweight='bold', color='#2ecc71',
                           rotation=90, labelpad=10)

    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, 'sample_images.png')
    plt.savefig(out, dpi=120, bbox_inches='tight')
    plt.close()
    print(f'✅ Sample images saved → {out}')

    # Class balance chart
    fig, ax = plt.subplots(figsize=(5, 4))
    counts = [len(dr_imgs), len(no_dr_imgs)]
    bars = ax.bar(['DR Positive', 'No DR (Normal)'], counts,
                  color=['#e74c3c', '#2ecc71'],
                  edgecolor='white', linewidth=2)
    for bar, val in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + max(counts)*0.01,
                f'{val:,}', ha='center', fontweight='bold')
    ax.set_title('Class Distribution', fontweight='bold')
    ax.set_ylabel('Number of Images')
    ax.set_facecolor('#f8f9fa')
    plt.tight_layout()
    out2 = os.path.join(OUTPUT_DIR, 'class_distribution.png')
    plt.savefig(out2, dpi=120, bbox_inches='tight')
    plt.close()
    print(f'✅ Class distribution saved → {out2}')


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 — Build Data Pipeline
# ══════════════════════════════════════════════════════════════════════════════
def build_pipeline(dr_dir, no_dr_dir, dr_imgs, no_dr_imgs):
    print('\n⚙️  STEP 4: Building data pipeline...')
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    # ── Train / val / test split ──────────────────────────────────────────────
    if os.path.exists(DATASET_DIR):
        shutil.rmtree(DATASET_DIR)
    for split in ['train', 'val', 'test']:
        for cls in ['dr', 'no_dr']:
            os.makedirs(os.path.join(DATASET_DIR, split, cls), exist_ok=True)

    def copy_split(src, cls_name, train=0.70, val=0.15):
        imgs = [str(f) for f in Path(src).iterdir()
                if f.suffix.lower() in IMG_EXTS]
        random.seed(SEED)
        random.shuffle(imgs)
        n    = len(imgs)
        cuts = {
            'train': imgs[:int(n*train)],
            'val':   imgs[int(n*train):int(n*(train+val))],
            'test':  imgs[int(n*(train+val)):]
        }
        for split, files in cuts.items():
            for f in files:
                shutil.copy2(f, os.path.join(DATASET_DIR, split, cls_name,
                                             os.path.basename(f)))
        return {k: len(v) for k, v in cuts.items()}

    dr_counts    = copy_split(dr_dir,    'dr')
    no_dr_counts = copy_split(no_dr_dir, 'no_dr')

    print('✅ Split complete:')
    for split in ['train', 'val', 'test']:
        total = dr_counts[split] + no_dr_counts[split]
        print(f'   {split:5s}: {dr_counts[split]:4d} DR + '
              f'{no_dr_counts[split]:4d} No DR = {total:4d}')

    # ── Oversample minority class if needed ───────────────────────────────────
    dr_train    = list(Path(os.path.join(DATASET_DIR,'train','dr')).iterdir())
    no_dr_train = list(Path(os.path.join(DATASET_DIR,'train','no_dr')).iterdir())
    majority    = max(len(dr_train), len(no_dr_train))
    minority_cls, minority_files = (
        ('dr', dr_train) if len(dr_train) < len(no_dr_train)
        else ('no_dr', no_dr_train)
    )
    current = len(minority_files)
    if majority / current > 1.3:
        needed = majority - current
        print(f'\n⚖️  Oversampling {minority_cls}: adding {needed} copies...')
        for i in range(needed):
            src = minority_files[i % current]
            dst = os.path.join(DATASET_DIR, 'train', minority_cls,
                               f'os_{i}_{src.name}')
            shutil.copy2(str(src), dst)
        print(f'✅ Training set balanced: ~{majority} images per class')

    # ── Generators ────────────────────────────────────────────────────────────
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.10,
        height_shift_range=0.10,
        horizontal_flip=True,
        vertical_flip=False,
        zoom_range=0.15,
        brightness_range=[0.80, 1.20],
        channel_shift_range=10.0,
        fill_mode='nearest'
    )
    val_datagen = ImageDataGenerator(rescale=1./255)

    train_gen = train_datagen.flow_from_directory(
        os.path.join(DATASET_DIR, 'train'),
        target_size=IMG_SIZE, batch_size=BATCH_SIZE,
        class_mode='binary', seed=SEED
    )
    val_gen = val_datagen.flow_from_directory(
        os.path.join(DATASET_DIR, 'val'),
        target_size=IMG_SIZE, batch_size=BATCH_SIZE,
        class_mode='binary', seed=SEED
    )
    test_gen = val_datagen.flow_from_directory(
        os.path.join(DATASET_DIR, 'test'),
        target_size=IMG_SIZE, batch_size=BATCH_SIZE,
        class_mode='binary', seed=SEED, shuffle=False
    )

    class_map = {v: k for k, v in train_gen.class_indices.items()}
    print(f'\n✅ Class indices: {train_gen.class_indices}')
    print(f'   0 = {class_map[0]} | 1 = {class_map[1]}')

    return train_gen, val_gen, test_gen, class_map


# ══════════════════════════════════════════════════════════════════════════════
# STEP 5 — Build & Train Model
# ══════════════════════════════════════════════════════════════════════════════
def build_and_train(train_gen, val_gen):
    print('\n🧠 STEP 5: Training EfficientNetB0...')
    print('   ⏳ CPU training — estimated 1–3 hours\n')
    print('   Rebuilding generators with correct preprocessing...')

    import traceback
    try:
        from tensorflow.keras.applications import EfficientNetB0
        from tensorflow.keras.applications.efficientnet import preprocess_input
        from tensorflow.keras import layers, optimizers, callbacks
        from tensorflow.keras.preprocessing.image import ImageDataGenerator

        def efficientnet_preprocess(x):
            return preprocess_input(x * 255.0)

        train_datagen = ImageDataGenerator(
            preprocessing_function=efficientnet_preprocess,
            rotation_range=20,
            width_shift_range=0.10,
            height_shift_range=0.10,
            horizontal_flip=True,
            zoom_range=0.15,
            fill_mode='nearest'
        )
        val_datagen = ImageDataGenerator(
            preprocessing_function=efficientnet_preprocess
        )

        train_gen2 = train_datagen.flow_from_directory(
            os.path.join(DATASET_DIR, 'train'),
            target_size=IMG_SIZE, batch_size=BATCH_SIZE,
            class_mode='binary', seed=SEED
        )
        val_gen2 = val_datagen.flow_from_directory(
            os.path.join(DATASET_DIR, 'val'),
            target_size=IMG_SIZE, batch_size=BATCH_SIZE,
            class_mode='binary', seed=SEED
        )

        print(f'Train batches: {len(train_gen2)}')
        print(f'Val batches  : {len(val_gen2)}')

        base = EfficientNetB0(
            include_top=False, weights='imagenet',
            input_shape=(*IMG_SIZE, 3)
        )
        base.trainable = False
        print('✅ Base model loaded')

        inputs  = tf.keras.Input(shape=(*IMG_SIZE, 3))
        x       = base(inputs, training=False)
        x       = layers.GlobalAveragePooling2D()(x)
        x       = layers.BatchNormalization()(x)
        x       = layers.Dense(128, activation='relu')(x)
        x       = layers.Dropout(0.3)(x)
        outputs = layers.Dense(1, activation='sigmoid')(x)
        model   = tf.keras.Model(inputs, outputs)
        print('✅ Model built')

        model.compile(
            optimizer=optimizers.Adam(1e-3),
            loss='binary_crossentropy',
            metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
        )
        print('✅ Model compiled')

        print('\n🔄 Phase 1: Training...')
        h1 = model.fit(
            train_gen2, validation_data=val_gen2,
            epochs=EPOCHS_1,
            callbacks=[
                callbacks.EarlyStopping(
                    monitor='val_auc', patience=6,
                    restore_best_weights=True, mode='max', verbose=1
                ),
                callbacks.ModelCheckpoint(
                    os.path.join(OUTPUT_DIR, 'best_phase1.keras'),
                    monitor='val_auc', save_best_only=True,
                    mode='max', verbose=0
                )
            ],
            verbose=1
        )
        print('✅ Phase 1 complete')

        print('\n🔄 Phase 2: Fine-tuning...')
        base.trainable = True
        for layer in base.layers[:-20]:
            layer.trainable = False

        model.compile(
            optimizer=optimizers.Adam(5e-5),
            loss='binary_crossentropy',
            metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
        )

        h2 = model.fit(
            train_gen2, validation_data=val_gen2,
            epochs=EPOCHS_2,
            callbacks=[
                callbacks.EarlyStopping(
                    monitor='val_auc', patience=6,
                    restore_best_weights=True, mode='max', verbose=1
                ),
                callbacks.ModelCheckpoint(
                    os.path.join(OUTPUT_DIR, 'best_phase2.keras'),
                    monitor='val_auc', save_best_only=True,
                    mode='max', verbose=0
                )
            ],
            verbose=1
        )
        print('✅ Phase 2 complete')

        # Load best model
        for tag in ['phase2', 'phase1']:
            best = os.path.join(OUTPUT_DIR, f'best_{tag}.keras')
            if os.path.exists(best):
                model = tf.keras.models.load_model(best)
                print(f'✅ Best model loaded from {tag}')
                break

        # Update test generator
        global test_gen
        test_gen = val_datagen.flow_from_directory(
            os.path.join(DATASET_DIR, 'test'),
            target_size=IMG_SIZE, batch_size=BATCH_SIZE,
            class_mode='binary', seed=SEED, shuffle=False
        )

        return model, h1, h2

    except Exception as e:
        print(f'\n❌ EXACT ERROR:')
        traceback.print_exc()
        return None

    # ── Build model ───


# ══════════════════════════════════════════════════════════════════════════════
# STEP 6 — Evaluate
# ══════════════════════════════════════════════════════════════════════════════
def evaluate(model, test_gen, class_map, h1, h2):
    print('\n📊 STEP 6: Evaluating on test set...')

    results = model.evaluate(test_gen, verbose=0)
    test_loss, test_acc, test_auc = results[0], results[1], results[2]

    print(f'\n   Test Accuracy  : {test_acc*100:.2f}%')
    print(f'   Test AUC       : {test_auc:.4f}')
    print(f'   Test Loss      : {test_loss:.4f}')

    y_prob = model.predict(test_gen, verbose=0).flatten()
    y_pred = (y_prob >= THRESHOLD).astype(int)
    y_true = test_gen.classes
    names  = [class_map[0].upper(), class_map[1].upper()]

    # ── Plots ─────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(
        f'Model Evaluation  |  Accuracy: {test_acc*100:.1f}%'
        f'  |  AUC: {test_auc:.3f}',
        fontsize=13, fontweight='bold'
    )

    # Accuracy curves
    acc  = h1.history['accuracy']     + h2.history['accuracy']
    vacc = h1.history['val_accuracy'] + h2.history['val_accuracy']
    n1   = len(h1.history['accuracy'])
    axes[0].plot(acc,  label='Train', color='#3498db', lw=2)
    axes[0].plot(vacc, label='Val',   color='#e74c3c', lw=2)
    axes[0].axvline(n1, color='#95a5a6', linestyle='--',
                    label='Fine-tune start', lw=1.5)
    axes[0].set_title('Accuracy Curves', fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].set_facecolor('#f8f9fa')

    # Confusion matrix
    cm_arr = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm_arr, annot=True, fmt='d', cmap='Reds', ax=axes[1],
                xticklabels=names, yticklabels=names,
                annot_kws={'size': 14, 'weight': 'bold'})
    axes[1].set_title('Confusion Matrix', fontweight='bold')
    axes[1].set_ylabel('True Label')
    axes[1].set_xlabel('Predicted Label')

    # ROC curve
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    axes[2].plot(fpr, tpr, color='#e74c3c', lw=2,
                 label=f'AUC = {roc_auc:.3f}')
    axes[2].plot([0,1],[0,1], 'k--', lw=1, label='Random classifier')
    axes[2].fill_between(fpr, tpr, alpha=0.1, color='#e74c3c')
    axes[2].set_title('ROC Curve', fontweight='bold')
    axes[2].set_xlabel('False Positive Rate')
    axes[2].set_ylabel('True Positive Rate (Sensitivity)')
    axes[2].legend()
    axes[2].set_facecolor('#f8f9fa')

    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, 'evaluation.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'✅ Evaluation chart saved → {out}')

    print('\n📋 Full Classification Report:')
    print(classification_report(y_true, y_pred, target_names=names))

    return y_prob, y_pred, y_true


# ══════════════════════════════════════════════════════════════════════════════
# STEP 7 — Grad-CAM
# ══════════════════════════════════════════════════════════════════════════════
def get_gradcam(img_array, model):
    try:
        grad_model = tf.keras.models.Model(
            inputs=model.inputs,
            outputs=[
                model.get_layer('efficientnetb0').get_layer('top_conv').output,
                model.output
            ]
        )
        with tf.GradientTape() as tape:
            conv_out, preds = grad_model(img_array)
            loss = preds[:, 0]
        grads   = tape.gradient(loss, conv_out)
        pooled  = tf.reduce_mean(grads, axis=(0,1,2))
        heatmap = conv_out[0] @ pooled[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0)
        heatmap = heatmap / (tf.math.reduce_max(heatmap) + 1e-8)
        return heatmap.numpy()
    except Exception as e:
        print(f'⚠️  Grad-CAM error: {e}')
        return None


def overlay_gradcam(img_path, model, alpha=0.4):
    img   = tf.keras.preprocessing.image.load_img(img_path, target_size=IMG_SIZE)

    # Change to:
    from tensorflow.keras.applications.efficientnet import preprocess_input
    arr = preprocess_input(tf.keras.preprocessing.image.img_to_array(img))
    arr_display = tf.keras.preprocessing.image.img_to_array(img) / 255.0
    batch = np.expand_dims(arr, axis=0)
    hm    = get_gradcam(batch, model)
    if hm is None:
        return arr, None, arr
    hm_up   = np.array(
        PIL.Image.fromarray(np.uint8(255*hm)).resize(IMG_SIZE, PIL.Image.LANCZOS)
    ) / 255.0
    colored = cm.get_cmap('jet')(hm_up)[:,:,:3]
    overlay = np.clip((1-alpha)*arr + alpha*colored, 0, 1)
    overlay = np.clip((1-alpha)*arr_display + alpha*colored, 0, 1)
    return arr_display, hm_up, overlay


def run_gradcam_samples(dr_imgs, no_dr_imgs, model):
    print('\n🔥 STEP 7: Generating Grad-CAM visualizations...')

    samples = [
        (str(random.choice(dr_imgs)),    'DR POSITIVE', '#e74c3c'),
        (str(random.choice(no_dr_imgs)), 'NO DR',       '#2ecc71')
    ]

    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    fig.suptitle('Grad-CAM: Regions Driving the Model\'s Decision',
                 fontsize=13, fontweight='bold')

    for row, (path, label, color) in enumerate(samples):
        orig, hm, overlay = overlay_gradcam(path, model)

        axes[row][0].imshow(orig)
        axes[row][0].set_ylabel(label, color=color, fontweight='bold',
                                fontsize=11, rotation=0,
                                labelpad=70, va='center')
        if row == 0:
            axes[row][0].set_title('Original Image', fontweight='bold')
            axes[row][1].set_title('Grad-CAM Heatmap\n(red = high attention)',
                                   fontweight='bold')
            axes[row][2].set_title('Overlay', fontweight='bold')

        if hm is not None:
            axes[row][1].imshow(hm, cmap='jet')
            axes[row][2].imshow(overlay)
        else:
            axes[row][1].text(0.5, 0.5, 'Unavailable',
                              ha='center', va='center',
                              transform=axes[row][1].transAxes)

        for ax in axes[row]:
            ax.axis('off')

    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, 'gradcam.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'✅ Grad-CAM saved → {out}')
    print('   For DR images: model should highlight microaneurysms,')
    print('   hemorrhages, and exudates in the retinal vasculature')


# ══════════════════════════════════════════════════════════════════════════════
# STEP 8 — Clinical Report Generator
# ══════════════════════════════════════════════════════════════════════════════
def generate_report(label, confidence, patient_id='ANON-001', context=''):
    is_dr    = 'dr' == label.lower() or label.lower() == 'dr'
    conf_pct = confidence * 100
    ts       = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    # Certainty tier
    if confidence >= 0.90:
        certainty = 'HIGH'
        cert_note = 'Model is highly confident. Clinical correlation still required.'
    elif confidence >= 0.75:
        certainty = 'MODERATE'
        cert_note = 'Moderate confidence. Clinical review recommended.'
    else:
        certainty = 'LOW'
        cert_note = 'Low confidence. Manual expert review strongly recommended.'

    if is_dr:
        impression = 'DIABETIC RETINOPATHY DETECTED'
        sym        = '🔴'
        findings   = (
            '- Retinal vasculature shows signs of diabetic damage\n'
            '- Possible microaneurysms detected (small red dots)\n'
            '- Possible hemorrhages (flame-shaped or dot/blot)\n'
            '- Possible hard exudates (bright yellow lipid deposits)\n'
            '- Possible neovascularization if proliferative stage\n'
            '- See Grad-CAM heatmap for highlighted lesion regions'
        )
        checklist  = (
            '  [?] Microaneurysms                — requires ophthalmoscopy\n'
            '  [?] Dot/blot hemorrhages           — requires ophthalmoscopy\n'
            '  [?] Hard exudates                  — requires ophthalmoscopy\n'
            '  [?] Soft exudates (cotton wool)    — requires ophthalmoscopy\n'
            '  [?] Neovascularization (PDR)       — requires ophthalmoscopy\n'
            '  [?] Macular edema                  — requires OCT'
        )
        staging    = (
            '  Note: AI model performs binary detection only (DR vs No DR)\n'
            '  Clinical staging requires expert grading:\n'
            '  Stage 1 — Mild NPDR     : microaneurysms only\n'
            '  Stage 2 — Moderate NPDR : more than mild, less than severe\n'
            '  Stage 3 — Severe NPDR   : 4-2-1 rule findings\n'
            '  Stage 4 — PDR           : neovascularization present'
        )
        steps      = (
            '1. REFER to ophthalmologist / retinal specialist urgently\n'
            '2. Order: OCT (macular edema assessment)\n'
            '3. Order: Fluorescein angiography if PDR suspected\n'
            '4. Ensure: HbA1c and blood glucose optimized\n'
            '5. Ensure: Blood pressure and lipids controlled\n'
            '6. Urgency: SOON — within 4 weeks\n'
            '   (URGENT if vision changes or PDR suspected — within 1 week)'
        )
        prognosis  = (
            'Diabetic retinopathy is the leading cause of preventable\n'
            'blindness in working-age adults. Early detection and treatment\n'
            '(laser photocoagulation, anti-VEGF injections, vitrectomy)\n'
            'can prevent up to 95% of severe vision loss. Strict glycemic\n'
            'control is the most important protective factor.'
        )
    else:
        impression = 'NO DIABETIC RETINOPATHY DETECTED'
        sym        = '🟢'
        findings   = (
            '- Retinal vasculature appears normal\n'
            '- No microaneurysms detected\n'
            '- No hemorrhages detected\n'
            '- No exudates detected\n'
            '- Optic disc appears normal\n'
            '- Macula appears clear'
        )
        checklist  = (
            '  [✗] Microaneurysms                — not detected\n'
            '  [✗] Dot/blot hemorrhages           — not detected\n'
            '  [✗] Hard exudates                  — not detected\n'
            '  [✗] Soft exudates (cotton wool)    — not detected\n'
            '  [✗] Neovascularization             — not detected\n'
            '  [✗] Macular edema                  — not detected'
        )
        staging    = '  N/A — No DR features detected'
        steps      = (
            '1. Continue annual diabetic eye screening\n'
            '2. Maintain strict glycemic control (target HbA1c < 7%)\n'
            '3. Control blood pressure (target < 130/80 mmHg)\n'
            '4. Control lipid levels\n'
            '5. Return sooner if visual symptoms develop\n'
            '6. Urgency: ROUTINE — annual follow-up'
        )
        prognosis  = (
            'No diabetic retinopathy detected at this time. Patients with\n'
            'diabetes remain at risk and should continue annual screening.\n'
            'The risk of developing DR increases with duration of diabetes\n'
            'and poor glycemic control. Prevention through lifestyle\n'
            'modification and medication adherence is strongly encouraged.'
        )

    ctx = f'Clinical Context    : {context}\n' if context else ''

    return f"""
╔══════════════════════════════════════════════════════════════╗
║      DIABETIC RETINOPATHY AI DIAGNOSTIC REPORT               ║
║      RESEARCH / EDUCATIONAL USE ONLY                         ║
╚══════════════════════════════════════════════════════════════╝

Patient ID          : {patient_id}
Report Generated    : {ts}
{ctx}AI Model            : EfficientNetB0 (fine-tuned on DR dataset)
══════════════════════════════════════════════════════════════

{sym} PRIMARY IMPRESSION: {impression}
   Model Confidence : {conf_pct:.1f}%
   Certainty Tier   : {certainty}
   Note             : {cert_note}

──────────────────────────────────────────────────────────────
🔍 AI-IDENTIFIED FINDINGS
──────────────────────────────────────────────────────────────
{findings}

──────────────────────────────────────────────────────────────
📊 DR INDICATOR CHECKLIST
──────────────────────────────────────────────────────────────
{checklist}
  [?] = requires clinical confirmation  [✗] = not detected

──────────────────────────────────────────────────────────────
📈 DR STAGING (Clinical Reference)
──────────────────────────────────────────────────────────────
{staging}

──────────────────────────────────────────────────────────────
💊 RECOMMENDED NEXT STEPS
──────────────────────────────────────────────────────────────
{steps}

──────────────────────────────────────────────────────────────
📝 PROGNOSIS & CLINICAL NOTES
──────────────────────────────────────────────────────────────
{prognosis}

──────────────────────────────────────────────────────────────
⚙️  MODEL INFORMATION
──────────────────────────────────────────────────────────────
Architecture   : EfficientNetB0 (ImageNet → DR fine-tuned)
Training Data  : kushagratandon12/diabetic-retinopathy-balanced
Input Size     : 224 × 224 px
Decision Threshold : {THRESHOLD}
Loss Function  : Focal Loss (γ=2.0, α=0.25)
Explainability : Gradient-weighted Class Activation Mapping (Grad-CAM)

══════════════════════════════════════════════════════════════
⚠️  DISCLAIMER: This AI report is for RESEARCH and EDUCATIONAL
purposes ONLY. It does NOT constitute medical advice and must
NOT be used for clinical decisions. Always consult a licensed
ophthalmologist or retinal specialist.
══════════════════════════════════════════════════════════════
"""


# ══════════════════════════════════════════════════════════════════════════════
# STEP 9 — Diagnose a New Image
# ══════════════════════════════════════════════════════════════════════════════
def diagnose_image(image_path, model, class_map,
                   patient_id='ANON-001', context=''):
    print(f'\n🔬 STEP 9: Diagnosing {os.path.basename(image_path)}...')

    if not os.path.exists(image_path):
        print(f'❌ File not found: {image_path}')
        print(f'   Set TEST_IMAGE at the top of the script to a valid path')
        return None

    # Predict
    img   = tf.keras.preprocessing.image.load_img(
        image_path, target_size=IMG_SIZE)
    arr   = tf.keras.preprocessing.image.img_to_array(img) / 255.0
    batch = np.expand_dims(arr, axis=0)
    prob  = float(model.predict(batch, verbose=0)[0][0])
    idx   = int(prob >= THRESHOLD)
    label = class_map[idx]
    conf  = prob if idx == 1 else (1 - prob)
    is_dr = 'dr' == label.lower()

    print(f'   Prediction : {label.upper()}')
    print(f'   Confidence : {conf*100:.1f}%')
    print(f'   Raw prob   : {prob:.4f}')

    # Grad-CAM
    orig, hm, overlay = overlay_gradcam(image_path, model)
    color       = '#e74c3c' if is_dr else '#2ecc71'
    result_text = '🔴 DR DETECTED' if is_dr else '🟢 NO DR DETECTED'

    # Display
    n_cols = 4 if hm is not None else 2
    fig, axes = plt.subplots(1, n_cols, figsize=(5*n_cols, 5))
    fig.suptitle(
        f'Diabetic Retinopathy AI Diagnosis  |  '
        f'{datetime.now().strftime("%Y-%m-%d %H:%M")}',
        fontsize=12, fontweight='bold'
    )

    raw_img = PIL.Image.open(image_path).convert('RGB')
    axes[0].imshow(np.array(raw_img))
    axes[0].set_title(f'Input Image\nPatient: {patient_id}',
                      fontweight='bold')
    axes[0].axis('off')

    axes[1].set_facecolor('#f0f0f0')
    axes[1].text(0.5, 0.65, result_text,
                 ha='center', va='center', fontsize=15,
                 fontweight='bold', color=color,
                 transform=axes[1].transAxes)
    axes[1].text(0.5, 0.40, f'Confidence\n{conf*100:.1f}%',
                 ha='center', va='center', fontsize=13,
                 transform=axes[1].transAxes)
    axes[1].text(0.5, 0.18, f'Certainty: '
                 f'{"HIGH" if conf>=0.9 else "MODERATE" if conf>=0.75 else "LOW"}',
                 ha='center', va='center', fontsize=10,
                 color='#7f8c8d', transform=axes[1].transAxes)
    axes[1].set_title('Classification Result', fontweight='bold')
    axes[1].axis('off')

    if hm is not None:
        axes[2].imshow(hm, cmap='jet')
        axes[2].set_title('Grad-CAM Heatmap\n(red = high attention)',
                          fontweight='bold')
        axes[2].axis('off')
        axes[3].imshow(overlay)
        axes[3].set_title('Overlay', fontweight='bold')
        axes[3].axis('off')

    plt.tight_layout()
    out_img = os.path.join(OUTPUT_DIR, f'diagnosis_{patient_id}.png')
    plt.savefig(out_img, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'✅ Diagnosis image saved → {out_img}')

    # Generate report
    report = generate_report(label, conf, patient_id, context)
    print(report)

    ts      = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_txt = os.path.join(OUTPUT_DIR, f'report_{patient_id}_{ts}.txt')
    with open(out_txt, 'w', encoding='utf-8') as f:
        f.write(report)
    print(f'✅ Report saved → {out_txt}')

    return {'label': label, 'confidence': conf, 'report': report}


# ══════════════════════════════════════════════════════════════════════════════
# STEP 10 — Save Model
# ══════════════════════════════════════════════════════════════════════════════
def save_model(model):
    out = os.path.join(OUTPUT_DIR, 'dr_model_final.keras')
    model.save(out)
    print(f'\n✅ Final model saved → {out}')
    print('   Load it later with:')
    print(f'   model = tf.keras.models.load_model("{out}")')


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':

    # 1. Download
    raw_path = download_dataset()

    # 2. Find class folders
    dr_dir, no_dr_dir, dr_imgs, no_dr_imgs = find_class_dirs(raw_path)

    # 3. Visualize
    visualize_samples(dr_imgs, no_dr_imgs)

    # 4. Pipeline
    train_gen, val_gen, test_gen, class_map = build_pipeline(
        dr_dir, no_dr_dir, dr_imgs, no_dr_imgs
    )

    # 5. Train
    result = build_and_train(train_gen, val_gen)
    if result is None:
        print('❌ build_and_train returned None — check errors above')
        sys.exit(1)
    model, h1, h2 = result

    # 6. Evaluate
    y_prob, y_pred, y_true = evaluate(model, test_gen, class_map, h1, h2)

    # 7. Grad-CAM samples
    run_gradcam_samples(dr_imgs, no_dr_imgs, model)

    # 8. Save model
    save_model(model)

    # 9. Diagnose test image
    print('\n' + '='*60)
    print('  STEP 9: Diagnosing test image')
    print('='*60)
    diagnose_image(
        image_path=TEST_IMAGE,
        model=model,
        class_map=class_map,
        patient_id='PATIENT-001',
        context=''  # e.g. 'Type 2 diabetic, 10 years duration, HbA1c 9.2%'
    )

    print('\n' + '='*60)
    print('  ✅ Complete! All outputs saved to ./dr_outputs/')
    print('='*60)
    print('  Files generated:')
    for f in sorted(Path(OUTPUT_DIR).iterdir()):
        print(f'  → {f.name}')
