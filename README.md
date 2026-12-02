# BD-ALPR — Bangla & English License Plate Recognition

A local, offline **Automatic License Plate Recognition (ALPR)** system designed for Bangladeshi BRTA number plates and standard English/Latin number plates.

The system detects vehicles and license plates, extracts plate regions, recognizes text using OCR, and converts Bangla plate numbers into structured BRTA information, including district, metropolitan area, vehicle class, and serial number.

It combines computer vision, OCR, a custom-trained Bangla CRNN recognition model, and rule-based plate validation in a shared processing pipeline.

The project supports image and video-file processing and can be integrated into real-time applications.

---

## Example Result

The screenshot below shows an example Bangla BRTA plate recognition result, including the detected plate, OCR output, confidence score, and extracted plate fields.

![Example Bangla BRTA plate recognition result](outputs/a_result.jpg)

---

## Features

### Bangla & English License Plate Recognition

- **Bangla BRTA Recognition:** Recognizes Bangladeshi number plates using a custom-trained CRNN model.
- **English / Latin Recognition:** Recognizes standard alphanumeric number plates using PP-OCR and Tesseract fallback.
- **BRTA Field Extraction:** Identifies district, metropolitan area, vehicle class, and serial number.
- **Multiple Plate Layouts:** Supports single-line and two-line plate formats.
- **Header Lexicon:** Uses a structured vocabulary of valid BRTA district and metropolitan headers to improve recognition.

### Computer Vision & Image Processing

- Vehicle detection using YOLO-based ONNX models.
- License plate localization and cropping.
- Image preprocessing, padding, and deskewing.
- Conditional FSRCNN super-resolution for small plate images.
- Separate recognition paths for Bangla and English text.
- OCR fallback mechanisms.
- Structured plate validation and confidence reporting.

### Additional Capabilities

- **Custom-Trained Model:** Includes a Bangla plate recognition model trained by the project author.
- **Offline Processing:** Uses locally stored models, fonts, and Tesseract resources after installation.
- **Shared Processing Pipeline:** The CLI and Flask web interface use the same recognition pipeline.
- **CSV Export:** Saves recognized plate information in structured CSV files.
- **Diagnostic Outputs:** Generates processed images and visual result cards.
- **Real-Time Integration:** The recognition pipeline can be integrated into applications that process incoming camera frames continuously.

---

## System Requirements

| Component | Requirement |
|---|---|
| Operating System | Linux, Windows 10/11, or macOS |
| Python | Python 3.12 |
| RAM | 8 GB or more recommended |
| CPU | Modern multi-core processor |
| GPU | Optional |
| Storage | Depends on model files and installed dependencies |

GPU acceleration is optional. The system supports CPU inference through ONNX Runtime. GPU execution requires compatible hardware, drivers, runtime packages, and configuration.

---

## Installation

### 1. Clone the Repository

```bash
git clone <repository-url>
cd bd-alpr
```

### 2. Create a Virtual Environment

```bash
python3.12 -m venv venv312
```

Activate the environment.

**Linux / macOS**

```bash
source venv312/bin/activate
```

**Windows**

```powershell
venv312\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

The requirements file includes the CPU inference runtime. Alternative inference engines and GPU packages may require separate installation.

### 4. Verify the Installation

Run the test suite:

```bash
python -m pytest tests/ -q
```

---

## Usage

### 1. Process Images

Process images from the default input directory:

```bash
python main.py
```

Process a specific image:

```bash
python main.py --source plates/b.jpg
```

Save diagnostic images and a visual result card:

```bash
python main.py \
  --source plates/b.jpg \
  --save-images \
  --save-card
```

### 2. Process Video Files

Process a video file:

```bash
python main.py --source path/to/video.mp4
```

### 3. Run the Web Interface

Start the local Flask application:

```bash
PLATE_OCR_PORT=7860 python app.py
```

Open the web interface:

**http://127.0.0.1:7860/**

The interface allows you to upload an image, inspect recognition results, view extracted plate information, and access generated result cards.

---

## Command-Line Options

| Argument | Description |
|---|---|
| `--source` | Specify an input image or supported video file |
| `--input-dir` | Set the input image directory |
| `--output-dir` | Set the output directory |
| `--config` | Specify the configuration file |
| `--roi X Y W H` | Restrict processing to a region of interest |
| `--engine` | Select the OCR inference engine |
| `--no-car-detection` | Disable vehicle detection |
| `--save-images` | Save diagnostic images |
| `--save-card` | Generate a visual result card |
| `--csv` | Specify the CSV output path |

For all available arguments:

```bash
python main.py --help
```

---

## Custom Bangla Model Training

One of the main parts of this project is its **custom-trained Bangla license plate recognition model**.

I trained the Bangla CRNN recognition model specifically for Bangladeshi BRTA number plates. Instead of relying entirely on a general-purpose OCR model, I developed a character-level recognition approach designed around the structure and typography of Bangladeshi plates.

The active model is exported as:

```text
models/plate_rec/plate_rec.onnx
```

### 1. Training Dataset Preparation

The main model was trained using real Bangladeshi plate data from LPDB-A.

The original annotations contained bounding boxes for individual characters rather than complete text transcriptions. I developed a preprocessing tool, `tools/export_text_strips.py`, to convert these annotations into line-level training images.

The preparation process involved:

1. Mapping annotation class IDs to their corresponding Bangla characters and BRTA text tokens.
2. Grouping individual character boxes into printed text lines using vertical overlap.
3. Ordering characters from left to right.
4. Reconstructing complete plate transcriptions according to BRTA formatting rules.
5. Filtering unreliable annotations and invalid plate structures.
6. Cropping each accepted text line with additional margins.
7. Splitting the dataset by plate identity to prevent different lines of the same plate from appearing in both training and validation sets.

The validation split used approximately 12% of the plate identities.

### 2. Model Architecture

The active Bangla recognition model uses a CRNN (Convolutional Recurrent Neural Network) architecture with CTC decoding.

| Component | Configuration |
|---|---|
| Architecture | CRNN |
| Convolutional layers | 5 |
| Recurrent layers | 2-layer Bidirectional LSTM |
| LSTM hidden units | 96 per direction |
| Recognition method | CTC |
| Character vocabulary | 63 symbols + blank |
| Input | Grayscale, 32 px height, up to 320 px width |
| Export format | ONNX |

The character vocabulary contains Bangla letters, vowel signs and other required characters, Bengali digits, spaces, and hyphens.

The active Bangla model has no Latin alphabet characters. English/Latin plate recognition uses a separate OCR pipeline.

### 3. Training Results

The main model was evaluated on 556 held-out real plate strips.

| Metric | Result |
|---|---:|
| Character Error Rate (CER) | 16.6% |
| Exact Match Accuracy | 59.9% |
| Evaluation samples | 556 real plate strips |

CER measures character-level recognition errors, while exact-match accuracy measures how often the entire text strip is recognized correctly.

These figures describe the Bangla recognition model on its held-out strip evaluation set. They should not be interpreted as the end-to-end accuracy of the entire ALPR system.

### 4. Training-Aware Inference Preprocessing

An important detail discovered during testing was that the model performs better when input strips are padded to a consistent width.

The training setup used right-side white padding. Applying the same preprocessing during inference was important for preserving the model's expected input distribution.

On 300 held-out strips:

| Input Preparation | CER |
|---|---:|
| Without fixed-width padding | 22.5% |
| With white padding | 14.9% |

The inference pipeline therefore pads the image to 320 pixels before normalization.

### 5. CTC Decoding and BRTA Header Lexicon

The raw recognition model does not inherently understand which district names or metropolitan headers are legally valid BRTA combinations.

To improve recognition, I implemented a constrained header-decoding mechanism using a custom `HeaderLexicon`.

It scores possible valid BRTA headers against the model's CTC output and helps resolve visually similar characters.

On 283 held-out header strips, the network's own decodes score as follows:

| Decoding (network only) | CER | Exact Match |
|---|---:|---:|
| Greedy CTC decoding | 28.2% | 31.8% |
| Lexicon decode (no fallback) | 22.5% | 46.6% |

These two rows are what the network alone produces; the pipeline that actually ships adds two more stages on top of them. With the deployed settings (`header_lexicon: true`, `header_min_confidence: 0.85`) the lexicon decode raises exact header reads from 31.8% to 58.0% and lowers CER from 28.2% to 20.9% on the same 283 strips. Below that confidence the strip is handed to Tesseract exactly as before, so the system as a whole reads 162 of the 283 headers (33.6% exact) against 113 (18.7% exact) for Tesseract alone, and the readings the lexicon model does take at that threshold are 72% exact.

This makes the final recognition process more than just a neural network prediction. It combines learned character recognition with BRTA-specific structural knowledge.

### 6. Training Artifacts and Reproducibility

The repository includes exported models, model metadata, preprocessing tools, and some training-related evaluation artifacts.

Two further recognisers were trained and are kept alongside the active model, though the pipeline does not load them by default. `models/plate_rec/kaggle/` holds a specialist trained on the Kaggle character-recognition dataset with a 35-symbol vocabulary (36 classes including the CTC blank): it scores CER 3.7% / exact 80.5% on 611 held-out clean crops from that dataset, but CER 45.6% / exact 28.6% on the real LPDB-A strips above, and that vocabulary cannot even print স, ি or ং. `bangla_plate_bundle_real/` holds a 137-symbol model (138 classes) fine-tuned on real plates and exported to OpenVINO IR at epoch 75 (validation CER 41.5%, exact 43.2% on 812 samples), with the export checked against its Torch checkpoint on 32 samples (text agreement 0.969, mean absolute log-probability difference 0.0023).

However, the original training project is maintained separately as `bangla-plate-trainer-ov`.

The complete training implementation, original training configuration, optimizer settings, learning-rate schedule, and augmentation policy are not currently included in this repository. The training datasets are also not fully bundled here.

Consequently, the training procedure is documented from the available model metadata and supporting artifacts, but a complete reproduction of the original training run requires the separate trainer project and its datasets.

---

## GPU Acceleration

The system can use compatible GPU inference providers to improve processing performance.

### NVIDIA GPU

Install the GPU-enabled ONNX Runtime package:

```bash
pip uninstall onnxruntime
pip install onnxruntime-gpu
```

Check available execution providers:

```bash
python -c "import onnxruntime as ort; print(ort.get_available_providers())"
```

A correctly configured NVIDIA installation should include:

```text
CUDAExecutionProvider
```

### Enable GPU Inference

Update the configuration file:

```yaml
use_gpu: true
```

GPU acceleration also requires compatible CUDA dependencies and the inference implementation to use the relevant execution provider.

Enabling the configuration option alone does not guarantee GPU execution.

CPU inference remains available as an alternative.

---

## Real-Time Integration

The repository does not currently include a built-in real-time CCTV monitoring system or direct RTSP camera connectivity.

However, the recognition pipeline can be used as the processing component of a real-time application.

An external camera-capture application can continuously acquire frames and pass them to the recognition pipeline for vehicle detection, plate localization, and text recognition.

### Possible Integration Workflow

1. Capture frames from a live camera using an external capture component.
2. Pass incoming frames to the recognition pipeline.
3. Detect vehicles and locate their number plates.
4. Perform OCR and extract structured plate information.
5. Collect and process the recognition results in the external application.

### Current Implementation Status

| Feature | Status |
|---|---|
| Bangla BRTA recognition | Supported |
| English/Latin recognition | Supported |
| Image processing | Supported |
| Video-file processing | Supported |
| Real-time pipeline integration | Possible |
| Built-in RTSP/CCTV connectivity | Not implemented |
| Dedicated continuous CCTV monitoring | Not implemented |

Real-time performance depends on processing speed, image resolution, hardware, and the external camera-capture implementation.

---

## Processing Pipeline

The project uses a shared processing pipeline located in:

```text
src/pipeline.py
```

Both the command-line application and Flask web interface use this pipeline.

### 1. Vehicle Detection

**Component:** `CarDetector`

Uses a YOLO-based ONNX model to detect vehicles such as:

- Cars
- Motorcycles
- Buses
- Trucks

Vehicle detection can be disabled:

```bash
python main.py --no-car-detection
```

### 2. Number Plate Detection

**Component:** `PlateLocator`

Locates license plate regions and prepares the detected areas for recognition.

The pipeline applies asymmetric padding to preserve important characters and Bangla matras around plate boundaries.

### 3. Image Preprocessing

Detected plate regions undergo preprocessing operations such as:

- Cropping and margin adjustment.
- Deskewing and alignment.
- Plate layout analysis.
- Conditional image enhancement.
- Super-resolution for sufficiently small crops.

### 4. Plate Layout Handling

The system handles both single-line and two-line number plate layouts.

The plate aspect ratio and layout information help determine the appropriate recognition path.

### 5. Text Recognition

Different OCR approaches are used for Bangla and English/Latin characters.

**Bangla Recognition:**

- Custom CRNN recognition model.
- CTC decoding.
- Header lexicon.
- Plate-format validation.
- Tesseract fallback.

**English / Latin Recognition:**

- PP-OCR-based text recognition.
- Tesseract fallback.

### 6. BRTA Structure Parsing

**Components:** `plate_structure.py` and `plate_fields.py`

Recognized Bangla text is processed to extract structured information:

- District identification.
- Metropolitan area identification.
- Vehicle class.
- Serial number.

Validation checks whether the recognized text follows the expected plate structure.

### 7. Output Generation

The final recognition results can be exported as CSV files and visual diagnostic outputs.

The output includes recognized plate text, available structured fields, and confidence information.

---

## Configuration

The primary configuration file is:

```text
config/settings.yaml
```

It contains settings for the recognition pipeline, including:

- Model paths.
- Inference options.
- Detection thresholds.
- Preprocessing parameters.
- Output configuration.

Modify the configuration according to your environment and processing requirements.

---

## Output Files

The system can generate the following outputs:

| Path | Description |
|---|---|
| `results/number_plates.csv` | Batch and single-image recognition results |
| `results/ocr_results.csv` | Recognition logs for applicable video/frame-processing workflows |
| `results/debug/` | Diagnostic images |
| `outputs/` | Result cards, one `<name>_result.jpg` per image (written by `main.py` and the web app) |
| `results/cards/` | Optional copy of each card when `--save-card` is set |

Actual outputs depend on the input source and enabled processing options.

---

## Project Structure

```text
├── app.py                  # Flask web interface
├── main.py                 # Command-line entry point
├── config/
│   └── settings.yaml       # Pipeline configuration
├── src/
│   ├── pipeline.py         # Shared recognition pipeline
│   ├── capture/            # Input and capture utilities
│   ├── tracking/           # Tracking and temporal voting
│   ├── processing/         # Detection, OCR, and preprocessing
│   └── utils/              # Output and utility functions
├── tools/
│   └── export_text_strips.py
├── models/
│   └── plate_rec/          # Bangla recognition model and metadata
├── vendor/
│   └── tess/               # Tesseract resources
├── assets/
│   └── fonts/              # Bengali and Latin fonts
├── plates/                 # Sample input images
├── samples/                # Sample street-scene images
├── results/                # Generated results
├── outputs/                # Result cards (main.py and the web app)
└── tests/                  # Automated test suite
```

---

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core development language |
| OpenCV | Image processing and computer vision |
| ONNX Runtime | Neural network inference |
| YOLO | Vehicle detection |
| PP-OCR | Text detection and recognition |
| CRNN + CTC | Custom Bangla plate recognition |
| Tesseract OCR | OCR fallback |
| FSRCNN | Image super-resolution |
| Flask | Local web interface |
| NumPy | Numerical operations |
| Pytest | Automated testing |

---

## Limitations

- Recognition accuracy depends on image quality, lighting, plate visibility, and camera angle.
- Extremely blurred or damaged plates may produce incorrect results.
- Low-resolution enhancement cannot recover information completely missing from an image.
- GPU acceleration depends on compatible hardware and inference configuration.
- The repository does not currently provide built-in RTSP connectivity or continuous CCTV monitoring.
- Real-time camera integration requires an external frame-capture component.
- The original Bangla model training code and complete training configuration are not included in this repository.

---

## Intended Use

This project is intended for educational purposes, research, experimentation, and development of computer vision and automatic license plate recognition applications.

It provides a modular foundation for Bangla and English license plate recognition, combining a custom-trained Bangla recognition model with computer vision, OCR, and BRTA-specific validation logic.
