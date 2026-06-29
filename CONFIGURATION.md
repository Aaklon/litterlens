# Configuration Guide (litterlens)

The litterlens pipeline provides numerous configuration parameters (contained in the `CFG` dictionary) to adapt to different camera angles, lighting conditions, and hardware capabilities. 

Below is an explanation of each parameter, what it does, and how you should offset or adjust it depending on your needs.

### Model Paths & Hardware
*   `LITTER_MODEL_PT`: Path to the fine-tuned YOLO model for litter detection (e.g., `best.pt`).
*   `PERSON_MODEL_PT`: Path to the YOLO model for person detection (default: `yolo11n.pt`).
*   `CONFIRMED_DIR`: Directory where confirmed incident clips and evidence grids are saved.
*   `VISION_MODEL_7B` / `VISION_MODEL_3B`: HuggingFace model IDs for the Qwen2.5-VL judges.
*   `VISION_4BIT` & `VISION_FLASH_ATTN`: Set to `True` for massive VRAM savings and speedups. Disable if you encounter precision issues.
*   `YOLO_DEVICE`: Automatically selects `cuda:0` if available, otherwise `cpu`.
*   `VLM_MAX_MEMORY`: Memory limits for the Vision model across GPUs (e.g., `{0: "12GiB", 1: "14GiB"}`). Adjust this to match your GPU's VRAM.

### Frame Collection & Vision Judge
*   `VISION_FRAMES_N` (Default: `2`): Number of keyframes sent to the VLM (usually Before + Trigger). 
    *   *Offset:* Increase to `3` or `4` if the VLM struggles with context, but note this significantly increases VRAM usage and generation time (prefill cost).
*   `BUFFER_SECONDS` (Default: `5`): How many seconds of rolling footage to keep *before* a litter item is confirmed.
    *   *Offset:* Increase if suspects are walking from very far away; decrease to save RAM.
*   `ALERT_SECONDS_AFTER` (Default: `2`): Extra footage collected *after* the drop is detected to ensure the item is clearly visible on the ground.

### YOLO Confidence & Geometry
*   `LITTER_CONF` (Default: `0.30`): Minimum YOLO confidence to track an item as litter.
    *   *Offset:* Increase to reduce false positives (e.g., `0.45`); decrease if real litter is being missed.
*   `PERSON_CONF` (Default: `0.40`): Minimum YOLO confidence to track people.
*   `MIN_LITTER_AREA` (Default: `200`): Minimum pixel area for litter (ignores tiny specks).
    *   *Offset:* If your camera is 4K, scale this up. If detecting small receipts, lower it slightly.
*   `MAX_LITTER_AREA` (Default: `15000`): Maximum pixel area. Ignores huge objects (like a whole floor tile).
*   `MAX_ASPECT_RATIO` (Default: `4.0`): Rejects long, thin boxes (often shadows, poles, or cables).
*   `BODY_OVERLAP_THRESH` (Default: `0.40`): If a litter bounding box overlaps a person's bounding box by >40%, it's ignored (usually a bag or clothing).

### Incident Scoring & Heuristics
*   `PERSISTENCE_FRAMES` (Default: `2`): How many frames an item must be detected before raising an alert.
*   `PROXIMITY_MULT` (Default: `7`): Scales the litter's bounding box to define a "suspect zone". A person must step inside this zone to be blamed.
    *   *Offset:* Increase if the camera is angled highly obliquely (people's feet appear further from the item).
*   `MIN_ZONE_RADIUS_F` (Default: `0.23`): Minimum zone radius as a fraction of the frame size, ensuring tiny litter still gets a reasonably sized suspect zone.
*   `CONF_HIGH` / `CONF_LOW` (Default: `0.45` / `0.07`): Thresholds for suspect scores. Above `CONF_HIGH` is highly confident. Below `CONF_LOW` the event is ignored.
*   `MSE_THRESHOLD` (Default: `40`): Mean Squared Error between the pixel patch before and after the drop.
    *   *Offset:* If false positives from flickering shadows are getting through, increase this (e.g., `50`). If real incidents in low contrast are rejected, decrease it (e.g., `20`).

### Performance & Engine Controls
*   `FRAME_SKIP` (Default: `4`): Only process every Nth frame with YOLO. Huge speedup.
    *   *Offset:* Decrease to `2` for faster-moving scenes where litter appears suddenly.
*   `VIDEO_FPS` (Default: `30`): Base assumed FPS of the video.
*   `FRAME_SIZE` (Default: `640`): YOLO inference resolution.
*   `SUSPECT_COOLDOWN` (Default: `400`): Number of frames to wait before blaming the exact same person ID for another drop (prevents duplicate spam).
