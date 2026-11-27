# Data & Multi-Fault Toolkit

A desktop workbench built with PyQt6 and PyQtGraph for interactive sensor signal visualization, cascading multi-fault injection, synthetic dataset synthesis, multimodal Google Gemini triage, and quantitative DSP vs. Vision vs. Hybrid fault detection evaluation.

## Features

- **Smart CSV Loader (`csv_mapper.py`)**: Auto-detects arbitrary CSV headers, ISO-8601 timestamps, relative elapsed seconds, and numeric sensor columns with an interactive preview dialog when column mapping is ambiguous.
- **Cascading Multi-Fault Injection (`fault_engine.py`)**: Stack, reorder, toggle, undo/redo, and combine `Bias`, `Gain`, `Drift`, `Stuck`, and `Custom` mathematical fault expressions over any time interval while keeping the original signal immutable.
- **Signal Transformations & Live Telemetry (`main_window.py`)**: Inspect `Original Signal`, `Residual (Injected - Base)`, `FFT Spectrum (Hz)`, `Log(|Y|)`, `Log(|X|)`, and `Derivative (dy/dx)` with crosshair readouts and zoom/invert/grid controls.
- **Fault Presets (`*.faults.json`)**: Save and apply multi-fault configurations across signals with automatic relative time-window scaling.
- **Secure Gemini AI Integration (`ai_client.py`)**:
  - Stores `GEMINI_API_KEY` in environment variables or a gitignored `.env` file (never written to source files or sample configs).
  - Curated Gemini model list with automatic model fallback, configurable **Thinking Level** slider (`Low`, `Medium`, `High`), and **Cancel Request** abort support.
  - **Plain-English Fault Builder**: Converts natural-language fault descriptions into structured fault blocks.
  - **Multimodal Signal Diagnosis & Offline DSP Fallback**: Analyzes signals via Gemini Vision + DSP summary or offline DSP (`signal_metrics.py`), highlights candidate fault intervals on the plot, and suggests useful domain transformations.
- **Batch Synthetic Dataset Generator (`widgets.py`, `main_window.py`)**: Exports balanced healthy/faulty synthetic datasets containing paired `sample_XXXX_blind.png`, `sample_XXXX_signal.csv`, and `sample_XXXX_gt.json` files.
- **Quantitative Evaluator & 3-Mode Ablation (`evaluate_dataset.py`)**: Evaluates `dsp` (Offline DSP), `vision` (Blind PNG only), and `hybrid` (DSP + PNG) detection accuracy, precision, recall, F1 score, confusion matrix, temporal IoU, and per-fault-type detection rates, or runs a 3-mode ablation comparison (`ablation_comparison.json` and `ablation_comparison.csv`).
- **Diagnosis Reports**: Exports `<stem>_report.md` alongside `<stem>_annotated.png` capturing active plot overlays and ground-truth vs. AI findings.

## Project Structure

- `main.py` - Desktop application entry point (`python main.py`)
- `main_window.py` - Main PyQt6 window, plotting, transforms, fault presets, batch synthesis, and report export
- `widgets.py` - Custom Qt widgets, `FaultBlock`, `CSVColumnMapperDialog`, and `BatchDatasetDialog`
- `fault_engine.py` - Pure-Python/NumPy cascading fault math and sandboxed expression evaluator
- `csv_mapper.py` - Flexible CSV schema inspector and DataFrame normalizer
- `signal_metrics.py` - Uniform resampling, rolling anomaly statistics, and offline DSP diagnosis
- `ai_client.py` - Environment key storage, Gemini REST client, vision-only & hybrid callers, and background `QThread` worker
- `evaluate_dataset.py` - Dataset evaluator, 3-mode ablation benchmark, and CLI runner
- `data_engine.py` - Generator script for included sample CSV telemetry files
- `styles.py` - Application light palette and Qt stylesheet
- `tests/` - `unittest` suite covering fault math, CSV mapping, Gemini client mocks, evaluator, and GUI behavior

## Installation

1. Create and activate a Python 3.10+ virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Gemini API Key Setup

Provide your Google Gemini API key using any of the following methods:

1. In the **Gemini AI** tab inside the app, paste your key and click **Save to Env** (writes `GEMINI_API_KEY` to a local gitignored `.env` file).
2. Or set the environment variable manually before launch:

```powershell
$env:GEMINI_API_KEY="your_api_key_here"
```

Do not commit `.env` or plaintext keys to version control.

## Running the Desktop App

```bash
python main.py
```

Included sample datasets in the project root:
`sine_wave_data.csv`, `temperature_sensor_data.csv`, `accelerometer_vibration_data.csv`, `battery_discharge_data.csv`, `ecg_heartbeat_data.csv`, `pwm_step_control_data.csv`, and `multi_sensor_iso_log.csv`.

## Running Quantitative Evaluation via CLI

Evaluate an exported synthetic dataset directory in offline DSP mode:

```bash
python evaluate_dataset.py --dataset path/to/dataset --mode dsp
```

Run a 3-mode ablation comparison (`dsp`, `vision`, `hybrid`) when `GEMINI_API_KEY` is configured:

```bash
python evaluate_dataset.py --dataset path/to/dataset --mode ablate --model gemini-3.0-flash --thinking low
```

Generated outputs inside `--dataset`:
- `evaluation_summary_<mode>.json` & `evaluation_details_<mode>.csv`
- `ablation_comparison.json` & `ablation_comparison.csv` (in `ablate` mode)

## Running Tests

```bash
python -m unittest discover -s tests -v
```
