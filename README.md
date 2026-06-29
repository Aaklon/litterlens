# litterlens

![litterlens banner](images/banner.jpeg)
litterlens is an automated littering detection pipeline built for CCTV footage. It employs a two-stage process:
1. **Stage 1 (Object Detection)**: Uses YOLO11 models to identify litter and persons, applying geometry and contextual filters to detect potential littering events.
2. **Stage 2 (Visual Reasoning)**: Uses Qwen2.5-VL (Vision-Language Model) to analyze the keyframes of candidate incidents and provide a final verdict to confirm or reject the event.

## Pipeline Architecture

The following diagram illustrates how the system processes video frames to detect and confirm littering events.

```mermaid
graph TD
    A[Video Input] --> B[Frame Extraction]
    B --> C{Frame Skip Filter}
    
    subgraph Stage 1: Object Detection & Tracking
        C -->|Process Frame| D[YOLO11 Person Model]
        C -->|Process Frame| E[YOLO11 Litter Model]
        D --> F[ByteTrack Person Tracking]
        E --> G[ByteTrack Litter Tracking]
        F --> H[Geometry & Context Filters]
        G --> H
    end
    
    subgraph Incident Scoring & Logic
        H --> I{Is Litter Stable?}
        I -->|Yes| J[Score Nearby Suspects]
        J --> K{High Confidence?}
        K -->|Yes| L[Wait for suspect to leave zone]
        L --> M[Capture Before/After Frames]
        M --> N[Shadow/Flicker MSE Filter]
    end
    
    subgraph Stage 2: Visual Reasoning
        N -->|Pass| O[Qwen2.5-VL Vision-Language Model]
        O --> P{VLM Verdict}
    end
    
    P -->|YES| Q[Save Confirmed Incident]
    Q --> R[Generate 2x2 Evidence Grid & Clip]
    P -->|NO| S[Discard Incident]
```

## Current Functionality
- **Accurate Detection**: Minimizes false positives by combining high-speed object detection (YOLO) with high-accuracy contextual reasoning (VLM).
- **Proximity & Tracking**: Scores suspects based on their proximity to the dropped item and how long they were present in the drop zone.
- **Shadow/Flicker Filter**: Uses pixel delta calculations (MSE) to ignore false positives caused by shifting shadows or lighting.
- **Automated Evidence Generation**: Generates a 2x2 grid (Before, During, After, Litter Zoom) and a short clip for each confirmed incident, saving them locally.

## Drawbacks
- **Hardware Intensive**: Running a VLM locally alongside multiple YOLO models requires significant GPU memory, effectively necessitating a CUDA-enabled GPU.
- **False Positives with Baggage**: Certain types of luggage or discarded clothes can occasionally bypass the filters and be falsely reported if they share features with general litter.
- **Occlusion Vulnerability**: If a suspect completely obscures the litter drop from the camera's angle, the event may be missed or wrongly attributed.

## Scope of Improvement & Future Improvements
- **Consistent Stream URL Support**: In the future, we look forward to adding consistent support for real-time RTSP stream URLs rather than just processing static video files.
- **Lightweight Models**: Integration of more lightweight vision models or quantization techniques to make the pipeline deployable on edge devices (like Jetson Nano).
- **Better Contextual Memory**: Enhancing the multi-object tracking to better distinguish between a person holding a bag versus dropping it.

## Dataset & Custom Models
The pipeline requires a YOLO model trained on litter/trash detection (`best.pt`). You can use any custom dataset that fits your specific environmental needs. 

A highly recommended starting point for training your own model is the **TACO (Trash Annotations in Context)** dataset. Special thanks and credits to the creators and maintainers of the TACO dataset (hosted on Roboflow at `mohamed-traore-2ekkp/taco-trash-annotations-in-context`) for providing a robust and diverse foundation for identifying various types of litter in the wild! You can easily download it via the Roboflow API to train your own YOLO weights.

## Setup and Installation

1. Clone this repository.
2. Ensure you have a CUDA-enabled GPU (or a fast CPU, though processing will be much slower).
3. Install required packages:
   ```bash
   # Standard installation
   pip install ultralytics supervision "transformers>=4.49.0" accelerate bitsandbytes qwen-vl-utils Pillow opencv-python-headless

   # If running on Kaggle or a notebook environment, you can use:
   # !pip install ultralytics supervision
   # !pip install "transformers>=4.49.0" accelerate bitsandbytes qwen-vl-utils
   # !pip install Pillow opencv-python-headless
   ```
4. Download the YOLO models (`best.pt` for litter and `yolo11n.pt` for persons) and adjust the paths in the configuration.

## Usage

Simply run the pipeline using your Python environment from the command line:
```bash
python litterlens.py <path_to_video.mp4>
```
The script will output progress to the console and automatically save confirmed incident evidence (grids and clips) into your configured output directory.

## Configuration

Detailed configuration options are available. See [CONFIGURATION.md](CONFIGURATION.md) for a comprehensive explanation of how to tune the pipeline parameters.

## File Overview

- `litterlens.py` - The core pipeline script executing YOLO and VLM logic.
- `LITTER DETECTION PIPELINE.md` - The quick response / initial version of the pipeline.
- `CONFIGURATION.md` - Guide for tuning the pipeline.
