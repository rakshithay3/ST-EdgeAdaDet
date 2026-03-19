# ST-EdgeAdaDet — Complete Implementation
Two-layer appliance detection pipeline (no open vocabulary layer)
SSDLite + MobileNetV3-Large → Layer 3 user feedback + LoRA incremental learning

---

## File Structure

```
st_edgeadadet/
├── train.py                  # Step 1+2: Dataset prep + fine-tuning
├── export.py                 # Step 3:   INT8 TFLite export
├── calibrate.py              # Step 4:   Tau_high threshold calibration
├── incremental_update.py     # Step 6+7: LoRA adapter for new classes
├── android/
│   ├── ApplianceDetector.kt  # Step 5:   Layer 1 on-device inference
│   ├── Layer3Manager.kt      # Step 6:   User feedback + storage
│   └── ModelUpdateManager.kt # Step 8:   OTA model updates (Firebase)
└── README.md
```

---

## Mac Setup

```bash
# Python 3.10 recommended (tflite-model-maker has issues with 3.11+)
python3.10 -m venv env
source env/bin/activate

# Apple Silicon (M1/M2/M3):
pip install tensorflow-macos tensorflow-metal
pip install tflite-model-maker scikit-learn scipy

# Intel Mac:
pip install tensorflow==2.15.0
pip install tflite-model-maker scikit-learn scipy
```

---

## Step-by-step usage

### Step 1+2 — Prepare data and train

Your data must be in Pascal VOC format:
```
data/
  images/        ← .jpg files
  annotations/   ← one .xml per image
  val/
    images/
    annotations/
```

Each XML file looks like:
```xml
<annotation>
  <filename>img_001.jpg</filename>
  <size><width>640</width><height>480</height></size>
  <object>
    <n>refrigerator</n>
    <bndbox>
      <xmin>120</xmin><ymin>80</ymin>
      <xmax>380</xmax><ymax>420</ymax>
    </bndbox>
  </object>
</annotation>
```

Run training:
```bash
python train.py \
  --images_dir data/images \
  --annotations_dir data/annotations \
  --val_images_dir data/val/images \
  --val_annotations_dir data/val/annotations \
  --output_dir outputs/ \
  --epochs 50
```

Output: `outputs/saved_model/` + `outputs/label_map.json`

---

### Step 3 — Export to INT8 TFLite

```bash
python export.py \
  --saved_model_dir outputs/saved_model \
  --val_images_dir data/val/images \
  --output_path outputs/appliance_detector_int8.tflite
```

Output: `outputs/appliance_detector_int8.tflite` (~3.5 MB)

---

### Step 4 — Calibrate threshold

```bash
python calibrate.py \
  --model_path outputs/appliance_detector_int8.tflite \
  --val_images_dir data/val/images \
  --val_annotations_dir data/val/annotations \
  --label_map_path outputs/label_map.json
```

Output: `outputs/threshold_config.json` — copy the tau_high value into ApplianceDetector.kt

---

### Step 5 — Android integration

1. Copy `android/*.kt` into your Android project
2. Copy `outputs/appliance_detector_int8.tflite` into `app/src/main/assets/`
3. Add to `build.gradle`:
   ```groovy
   implementation 'org.tensorflow:tensorflow-lite:2.15.0'
   implementation 'org.tensorflow:tensorflow-lite-task-vision:0.4.4'
   implementation 'org.tensorflow:tensorflow-lite-support:0.4.4'
   implementation 'androidx.work:work-runtime-ktx:2.9.0'
   implementation 'com.google.firebase:firebase-config-ktx'
   ```
4. Use in your camera fragment:
   ```kotlin
   val detector = ApplianceDetector(context)

   lifecycleScope.launch {
       when (val result = detector.detect(cameraBitmap)) {
           is ApplianceDetector.DetectionResult.Accepted -> {
               showResult(result.label, result.score, result.box)
           }
           is ApplianceDetector.DetectionResult.Escalate -> {
               // Show user the crop, ask them to label it
               layer3Manager.saveLabeledExample(result.croppedImage, userLabel)
           }
       }
   }
   ```

---

### Step 6+7 — Add a new appliance class (incremental learning)

Collect labeled images into:
```
feedback_data/
  air_fryer/
    img_001.jpg
    img_002.jpg
    ...  (15+ images minimum)
  refrigerator/   ← replay buffer for old classes
    img_001.jpg
    ...
```

Run incremental update:
```bash
python incremental_update.py \
  --base_saved_model outputs/saved_model \
  --feedback_dir feedback_data/ \
  --new_class air_fryer \
  --label_map_path outputs/label_map.json \
  --output_path outputs/appliance_detector_updated_int8.tflite
```

Then re-run calibrate.py on the updated model and push via Firebase (Step 8).

---

### Step 8 — OTA model push

After generating an updated model, publish it:
1. Upload `appliance_detector_updated_int8.tflite` to Firebase Storage or your CDN
2. Update Firebase Remote Config with:
   - `model_download_url` → download URL
   - `model_version`      → increment by 1
   - `model_sha256`       → SHA256 of the file (run `shasum -a 256 model.tflite`)
   - `tau_high`           → updated threshold from calibrate.py (optional)

Devices will pull the update next time `ModelUpdateManager.checkAndUpdate()` is called
(typically on app launch).

---

## What's NOT included (needs your implementation)

| Item | Where | Notes |
|------|--------|-------|
| Camera integration | Android | Use CameraX — not model-specific |
| Feedback UI dialog | Android | Show cropped image, text input for label |
| Server upload endpoint | Layer3Manager.kt `uploadExamplesToServer()` | Use Retrofit/OkHttp to POST to your server |
| Firebase project setup | Firebase console | Create project, add `google-services.json` |
| CDN/GCS for model hosting | Your infrastructure | Any file host with public URL works |

---

## Tips

- Aim for 200+ images per class for initial training
- Re-run calibrate.py every time you update the model
- Keep replay buffer (5–10 images per old class) in incremental updates to prevent forgetting
- tau_high ~0.65–0.75 is typical — lower means more L3 escalations, higher means more false accepts
