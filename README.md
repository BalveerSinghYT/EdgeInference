# EdgeInference

Train a grayscale CNN, export FP32 and full-integer INT8 TensorFlow Lite models, and run inference on a laptop, Raspberry Pi, NVIDIA Jetson CPU, or ESP32 using Arduino IDE. The devices use the same INT8 `.tflite` file for comparison.

Repository: [BalveerSinghYT/EdgeInference](https://github.com/BalveerSinghYT/EdgeInference).

The board instructions below target a **classic ESP32 development board**, such as an ESP32-WROOM-32 DevKit. Select the board profile that matches your module. The included ESP32-S3 benchmark records are historical results; classic ESP32 performance must be measured separately.

| Architecture | Input | Parameters |
| --- | --- | ---: |
| `tiny` (default) | 64 × 64 × 1 | 25,442 |
| `nano` | 32 × 32 × 1 | 1,762 |

The repository includes a trained `tiny` portrait model, matching labels and test tensors, an Arduino model header, and saved benchmark results. **You can start with the included model without downloading a dataset or retraining.** Dataset image folders under `data/` are excluded from Git; a fresh clone does not include the circle/square demo images.

## Windows: step-by-step setup

Use **PowerShell** for the commands in this section. Run commands from the project folder unless a step says otherwise.

### Step 1: Install the required software

1. Use a Windows 10/11 PC with an x64 Python environment.
2. Install **Python 3.11 (64-bit)**. The [Python 3.11.9 release page](https://www.python.org/downloads/release/python-3119/) provides the last traditional Windows installer for the 3.11 series; an existing newer 3.11 installation is also suitable. With the traditional installer, select **Add python.exe to PATH** and include the Python launcher.
3. Install [Git for Windows](https://git-scm.com/downloads/win) if you want to clone the repository. The ZIP option in Step 2 does not require Git.
4. Install [Arduino IDE 2.x](https://www.arduino.cc/en/software) if you will use an ESP32.
5. Open a new PowerShell window and check Python:

```powershell
py -3.11 --version
```

The output should be `Python 3.11.x`. These instructions use Python 3.11 because the project pins [TensorFlow 2.15.1](https://pypi.org/project/tensorflow/2.15.1/); do not create the environment with Python 3.12 or newer. Native Windows runs this TensorFlow version on the CPU. See the [TensorFlow installation guide](https://www.tensorflow.org/install/pip) for Windows runtime requirements.

### Step 2: Download EdgeInference

With Git, run:

```powershell
cd "$HOME\Downloads"
git clone https://github.com/BalveerSinghYT/EdgeInference.git
cd EdgeInference
```

Alternatively, open the [repository](https://github.com/BalveerSinghYT/EdgeInference), select **Code > Download ZIP**, and extract it. Open the extracted folder that contains `requirements.txt` and `train_model.py`, type `powershell` in File Explorer's address bar, and press Enter. The ZIP folder may be named `EdgeInference-main` instead of `EdgeInference`.

If you already have the project, open PowerShell in your existing project folder and skip cloning. The local folder name can differ from the repository name.

### Step 3: Create and activate a Python environment

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
```

The prompt should begin with `(.venv)`, and Python should report version 3.11.x. Do not reuse a `.venv` created on another operating system or with a different Python version.

If PowerShell blocks activation with a “running scripts is disabled” message, you can use the environment without changing execution policy. Replace `python` in all remaining commands with `.\.venv\Scripts\python.exe`, for example:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Step 4: Install and check the Python packages

With the environment active, run:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
python -c "import tensorflow as tf, numpy as np, cv2, serial; print('TensorFlow:', tf.__version__); print('NumPy:', np.__version__); print('OpenCV:', cv2.__version__)"
```

The expected versions are TensorFlow `2.15.1`, NumPy `1.26.4`, and OpenCV `4.10.0`. The requirements also install pyserial, Pillow, Hugging Face Datasets, and PyArrow. Stop and resolve installation errors before continuing.

### Step 5: Verify the included model and run a laptop benchmark

```powershell
python training/verify_manifest.py
Get-Content models/labels.json
python laptop/infer.py --model models/model_fp32.tflite --benchmark --output benchmark/windows_laptop_fp32.json
python laptop/infer.py --model models/model_int8.tflite --benchmark --output benchmark/windows_laptop_int8.json
```

The manifest check should finish with `All generated files match the manifest.` The benchmarks use the included `models/test_set.npz` and write JSON summaries plus CSV results to `benchmark/`. Running a command again overwrites its previous output files.

To train your own model, follow [Optional: prepare data and retrain](#optional-prepare-data-and-retrain) before continuing to the board setup. Otherwise, keep using the included model.

### Step 6: Set up Arduino IDE for a classic ESP32

1. Open Arduino IDE and select **File > Preferences**.
2. Add this URL to **Additional Boards Manager URLs** and save:

   ```text
   https://espressif.github.io/arduino-esp32/package_esp32_index.json
   ```

3. Open **Tools > Board > Boards Manager**, search for `esp32`, and install **esp32 by Espressif Systems**. See [Espressif's installation guide](https://docs.espressif.com/projects/arduino-esp32/en/latest/installing.html).
4. Select your board under **Tools > Board > esp32**. For a generic classic ESP32 development board, select **ESP32 Dev Module**; use a more specific profile if it matches your board. See [Espressif's board-selection guide](https://docs.espressif.com/projects/arduino-esp32/en/latest/guides/tools_menu.html#board).
5. Open **Sketch > Include Library > Manage Libraries**, search for `Chirale_TensorFlowLite`, and install it. The [library is experimental](https://github.com/spaziochirale/Chirale_TensorFlowLite); compatibility depends on the board and ESP32 core version. Avoid multiple conflicting TensorFlow Lite libraries.
6. Connect the ESP32 using a **USB data cable**. Classic development boards communicate through a USB-to-UART bridge, as described in the [ESP32-DevKitC guide](https://docs.espressif.com/projects/esp-dev-kits/en/latest/esp32/esp32-devkitc/user_guide.html). Select its COM port under **Tools > Port**. You can also check **Device Manager > Ports (COM & LPT)** or run:

   ```powershell
   python -m serial.tools.list_ports
   ```

7. Match **Flash Size** to your module and keep the board profile's default flash mode and frequency unless its documentation specifies otherwise. For a board without PSRAM, leave **PSRAM Disabled** if that menu is available. Enable PSRAM only if your module has it. Classic ESP32 uses the UART connection; the [native USB CDC settings](https://docs.espressif.com/projects/arduino-esp32/en/latest/tutorials/cdc_dfu_flash.html) apply to other ESP32-family chips. USB CDC On Boot and OPI PSRAM are not settings required for this classic ESP32 setup.

The sketch already allocates its 96 KiB tensor arena dynamically, trying PSRAM first and internal RAM second. On a board without PSRAM, `PSRAM not detected.` is expected; look for `Tensor arena allocated in internal RAM.` followed by `READY`. Available internal memory and library compatibility still need to be verified on your board. The startup banner currently says `ESP32-S3 TinyML Inference`; this is a text label, while the Arduino board selection determines the build target.

### Step 7: Upload the model and firmware

1. Open `arduino/ESP32_Inference/ESP32_Inference.ino` in Arduino IDE.
2. Confirm that `model_data.h` is beside the sketch. It is included in the repository. If you changed `models/model_int8.tflite`, regenerate the header from PowerShell:

   ```powershell
   python embed_model.py
   ```

3. Click **Verify**, then **Upload**. If the board does not enter upload mode automatically, follow its BOOT/RESET procedure.
4. Open **Serial Monitor**, set the baud rate to **921600**, and reset the board. The current sketch and Python serial client both use this rate. Arduino's **Upload Speed** is a separate setting.
5. After successful initialization, look for:

   ```text
   READY <model_sha256> <arena_used_bytes>
   ```

6. Close Serial Monitor and Serial Plotter before running the Python serial commands. Only one program should use the COM port at a time.

### Step 8: Run inference on the ESP32

Replace `COM5` with the port found in Step 6:

```powershell
python esp32/serial_infer.py --port COM5 --device esp32 --benchmark --output benchmark/windows_esp32_int8.json
```

The client verifies the board's embedded model SHA256 against `models/model_int8.tflite`, performs ten warm-up requests, and prints predictions, running accuracy, MCU inference time, and round-trip time. Results are saved as JSON and CSV. `--device esp32` labels the results for your board; the script's default label is still `esp32_s3`. This option changes the result label, not the firmware or hardware configuration.

For a single image, replace the example path with an existing, approved image:

```powershell
python esp32/serial_infer.py --port COM5 --image "C:\path\to\image.jpg"
```

The host resizes the image and sends 4,096 grayscale pixel bytes for `tiny`, or 1,024 for `nano`, plus a two-byte frame marker. Quantization and CNN inference run on the ESP32. No camera module attached to the board is required. Returned logits are not calibrated confidence scores. MCU timing excludes serial transfer; round-trip timing includes the request and reply.

### Step 9: Optional webcam demos

For inference on the laptop:

```powershell
python laptop/infer.py --camera 0
```

Press **Space** to classify one center crop. Press **Q** or **Esc** to quit.

For the portrait model with inference on the ESP32:

```powershell
python esp32/webcam_infer.py --port COM5 --camera 0 --interval 0.5
```

The laptop detects and crops one face, then sends the pixels to the board. Press **Space** to start or pause requests, and **Q** or **Esc** to quit. Replace `0` with another camera index if needed. These scripts do not save frames or track identities. Use only approved examples and consenting adults; predictions reflect dataset annotations, not a person's gender identity.

### Returning to the project later

Open PowerShell in your project folder and reactivate the environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Use the direct `.\.venv\Scripts\python.exe` commands if activation is blocked. You do not need to reinstall packages or retrain each time. Run `deactivate` when finished with an activated environment.

## Linux/macOS: laptop setup

Install Git and a 64-bit Python 3.11 interpreter, then run these commands in Bash or Zsh. If you already have the project, change into its folder and skip cloning.

```bash
git clone https://github.com/BalveerSinghYT/EdgeInference.git
cd EdgeInference
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
python training/verify_manifest.py
python laptop/infer.py --model models/model_int8.tflite --benchmark --output benchmark/local_laptop_int8.json
```

For ESP32, follow Windows Steps 6–7 for the Arduino configuration and upload. On macOS, Arduino preferences are under the application menu. Find your serial port with:

```bash
python -m serial.tools.list_ports
```

Linux ports commonly look like `/dev/ttyUSB0` or `/dev/ttyACM0`; macOS ports commonly start with `/dev/cu.`. Substitute your actual port:

```bash
python esp32/serial_infer.py --port /dev/ttyUSB0 --device esp32 --benchmark --output benchmark/local_esp32_int8.json
python esp32/webcam_infer.py --port /dev/ttyUSB0 --camera 0 --interval 0.5
```

## Optional: prepare data and retrain

Skip this section to use the included model. Run the following Python commands from the project root with your environment active; they work in PowerShell, Bash, and Zsh.

**Training replaces the model files and Arduino header.** Back up `models/`, `benchmark/`, and `arduino/ESP32_Inference/model_data.h` before retraining. Keep models, labels, calibration data, and test tensors from the same training run together. After retraining, upload the regenerated header and firmware again.

### Choose and prepare a dataset

[FairFace](https://github.com/joojs/fairface) (Kärkkäinen and Joo, WACV 2021) is available under CC BY 4.0 through the [Hugging Face mirror](https://huggingface.co/datasets/HuggingFaceM4/FairFace). Review the dataset terms and obtain the approval required by your institution before using the download scripts; `--accept-dataset-terms` confirms this review. Downloads require internet access and may transfer substantially more data than the final subset.

The scripts use the `0.25` crop configuration, retain adults aged 20+, balance the two annotation classes, preserve the original training/holdout boundary, and split the holdout into validation and test sets. Exact pixel duplicates are excluded, but person-disjoint splits cannot be guaranteed. Class 0 is `Male (dataset annotation)` and class 1 is `Female (dataset annotation)`. These appearance annotations are not self-reported gender identity; do not use predictions for surveillance, access, employment, or other consequential decisions.

For the adult Indian-labelled subset, run:

```text
python download_indian_dataset.py --accept-dataset-terms
```

This creates `data/fairface_indian/` using all balanced eligible samples by default. To limit the subset instead, use:

```text
python download_indian_dataset.py --accept-dataset-terms --train-per-class 1000 --holdout-per-class 400
```

`--holdout-per-class` limits validation and test combined. The Indian label is a dataset annotation, not verified nationality. Choose only one download command; the script refuses to overwrite an existing dataset or partial download folder.

For a broader FairFace subset, use:

```text
python download_dataset.py --accept-dataset-terms
```

This creates `data/fairface/` with 2,000 training, 400 validation, and 400 test images by default. It also refuses to overwrite an existing completed dataset.

Each dataset must have this structure:

```text
data/<dataset>/
  train/class_0/    train/class_1/
  val/class_0/      val/class_1/
  test/class_0/     test/class_1/
```

The `demo` option requires your own circle/square images in this structure under `data/demo/`, with circles in `class_0` and squares in `class_1`. The repository does not include those images or a demo dataset generator.

### Train, export, and verify

For the Indian-labelled subset:

```text
python train_model.py --dataset fairface_indian --architecture tiny --epochs 50
```

For the broader subset, use `--dataset fairface`. For the smaller 32 × 32 model, use `--architecture nano`. This is an option if the `tiny` model's tensor requirements exceed your ESP32's available memory. The sketch still requests a fixed 96 KiB arena for either model; changing architectures alone does not reduce that allocation. If you have prepared the synthetic dataset, a rehearsal command is:

```text
python train_model.py --dataset demo --architecture tiny --epochs 5
```

The pipeline normalizes grayscale pixels to [0,1], trains with early stopping, calibrates INT8 using training samples only, exports TFLite, verifies file hashes, and generates the Arduino header. Outputs are:

- `models/model.keras`, `model_fp32.tflite`, and `model_int8.tflite`
- `models/labels.json`, `calibration.npy`, and `test_set.npz`
- `models/training_metrics.json` and `manifest.json`
- `arduino/ESP32_Inference/model_data.h`

Verify the model files and compare the two exports:

```text
python training/verify_manifest.py
python laptop/infer.py --model models/model_fp32.tflite --benchmark --output benchmark/retrained_laptop_fp32.json
python laptop/infer.py --model models/model_int8.tflite --benchmark --output benchmark/retrained_laptop_int8.json
```

## Raspberry Pi and Jetson CPU comparison

Copy the project and matching `models/` files to the device, and create a Python environment there. Install NumPy, OpenCV, and a compatible `ai-edge-litert`, `tflite-runtime`, or TensorFlow distribution for its OS, Python version, and architecture. The loader tries those runtimes in that order. Runtime availability depends on the device; the laptop requirements are not a universal Pi/Jetson installation recipe.

From the project folder on the relevant device, run:

```bash
python raspberry_pi/infer.py --benchmark --output benchmark/local_pi_int8.json
```

or:

```bash
python jetson/infer.py --benchmark --output benchmark/local_jetson_int8.json
```

Add `--model models/model_fp32.tflite` to compare FP32, choosing a different output filename. Both scripts also accept `--camera 0` instead of `--benchmark`; press Space for one center crop and Q or Esc to quit. The Jetson script uses TFLite on the CPU. Optional ONNX export exists in `training/export.py`, but requires additional dependencies and is skipped by `train_model.py`.

## Troubleshooting

| Problem | What to check |
| --- | --- |
| `py` or `git` is not recognized on Windows | Reopen PowerShell after installation. Install the Python launcher for `py`; install Git or use Download ZIP for `git`. |
| PowerShell blocks `Activate.ps1` | Use `.\.venv\Scripts\python.exe` in place of `python`, as shown in Windows Step 3. |
| No matching TensorFlow distribution | Check `python --version` and `python -c "import struct; print(struct.calcsize('P') * 8)"`. Use Python 3.11 and 64-bit on Windows x64, with the pinned requirements. |
| TensorFlow reports a missing DLL on Windows | Check the Microsoft Visual C++ Redistributable requirement in the [TensorFlow installation guide](https://www.tensorflow.org/install/pip), then reopen PowerShell. |
| `No images in ...` during training | Prepare the selected dataset first. Every train/val/test split needs both class folders; `data/` is not included in a fresh clone. |
| COM port missing or access denied | Check the USB data cable, Device Manager, and board-specific USB driver. Close Serial Monitor, Serial Plotter, and other serial programs; list ports again after upload. |
| Upload reports the wrong chip type | Select **ESP32 Dev Module** or the matching classic ESP32 profile, then compile and upload again. |
| `No READY response from board` | Verify the port, reset the board, inspect startup errors, and confirm both firmware and `esp32/serial_infer.py` use `921600`. If your connection cannot sustain it, change both to `115200` and re-upload. |
| Embedded model SHA256 mismatch | Keep matching model artifacts together, run `python embed_model.py`, and upload the sketch again. |
| Missing `model_data.h` | Generate it with `python embed_model.py` after confirming `models/model_int8.tflite` exists. |
| Missing TensorFlow Lite headers | Install `Chirale_TensorFlowLite`, remove conflicting libraries, and try its `hello_world` example. |
| Arena allocation or `AllocateTensors` failure | On a board without PSRAM, inspect the printed largest free internal block against the 96 KiB arena request. A lower `TENSOR_ARENA_KB` needs enough space for all tensors; confirm `AllocateTensors` succeeds. If the arena allocates but tensors do not fit, consider retraining with `--architecture nano`, or increasing the arena only if RAM permits. Unsupported operators or schema versions need a compatible exporter/library combination. |
| Linux serial permission denied | Check access to the serial device and your distribution's serial-access group, commonly `dialout`; group changes require signing out and back in. |
| Camera cannot open | Close other camera apps, check desktop-app camera permissions on Windows, and try `--camera 1`. A graphical desktop is required for the preview. |

## Included results and validation limits

`models/training_metrics.json` and the JSON/CSV files in `benchmark/` contain saved results from earlier runs. They do not guarantee the same accuracy or latency on another machine or board. Use separate output filenames to retain those records.

The current firmware and serial client are configured for **921600 baud**. The older [upgrade notes](https://github.com/BalveerSinghYT/EdgeInference/blob/9c4ecd769471f91eb7fc6fbb1b85ab410b8420d5/README.md) record a 115200-baud baseline and an unresolved timeout during the higher-speed experiment; those notes also contain older folder names and manual patches already applied in the current code. Follow this README for the current setup, and verify communication on your hardware.

The included model files pass `training/verify_manifest.py`, and the embedded header matches the INT8 model. Windows installation, classic ESP32 compilation/upload, and physical board communication have not been rerun for this documentation update. The saved ESP32-S3 records do not establish compatibility or performance on a classic ESP32.
