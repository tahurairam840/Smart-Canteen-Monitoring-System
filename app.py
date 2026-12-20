import streamlit as st
import cv2
import mediapipe as mp
import pandas as pd
import numpy as np
import json
import hashlib
import uuid
import threading
import av
import os
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from PIL import Image
from streamlit_drawable_canvas import st_canvas
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from streamlit_webrtc import webrtc_streamer, WebRtcMode
import imageio_ffmpeg


# ============================================================
# 1. PAGE CONFIGURATION AND PATHS
# ============================================================

st.set_page_config(
    page_title="AreaWatch AI",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "models" / "efficientdet_lite0.tflite"
DEFAULT_VIDEO = BASE_DIR / "data" / "store_video.mp4"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. PROFESSIONAL UI STYLING
# ============================================================

st.markdown("""
<style>
    .stApp {
        background: #0b1220;
        color: #e5e7eb;
    }

    [data-testid="stSidebar"] {
        background: #111c2e;
        border-right: 1px solid #263449;
    }

    [data-testid="stHeader"] {
        background: rgba(11, 18, 32, 0.9);
    }

    .main-title {
        font-size: clamp(26px, 3vw, 36px);
        font-weight: 800;
        color: #f8fafc;
        letter-spacing: -0.5px;
    }

    .sub-title {
        color: #94a3b8;
        font-size: 14px;
        margin-top: 3px;
    }

    .section-note {
        color: #94a3b8;
        font-size: 13px;
    }

    .status-pill {
        display: inline-block;
        padding: 7px 12px;
        border-radius: 20px;
        background: #123b31;
        color: #4ade80;
        font-size: 12px;
        font-weight: 700;
    }

    .info-card {
        background: #142136;
        border: 1px solid #263449;
        padding: 18px;
        border-radius: 12px;
        min-height: 115px;
    }

    .info-card h3 {
        color: #f8fafc;
        font-size: 17px;
        margin-bottom: 8px;
    }

    .info-card p {
        color: #94a3b8;
        font-size: 13px;
        margin-bottom: 0;
    }

    div[data-testid="stMetric"] {
        background: #142136;
        border: 1px solid #263449;
        padding: 16px;
        border-radius: 12px;
    }

    div[data-testid="stMetricLabel"] {
        color: #94a3b8;
    }

    div[data-testid="stMetricValue"] {
        color: #f8fafc;
    }

    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 3rem;
    }

    .stButton > button,
    .stDownloadButton > button {
        border-radius: 8px;
        font-weight: 600;
        min-height: 40px;
    }

    @media (max-width: 768px) {
        .block-container {
            padding-left: 1rem;
            padding-right: 1rem;
        }

        .main-title {
            font-size: 25px;
        }
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. SESSION STATE
# ============================================================

defaults = {
    "roi": None,
    "roi_frame_size": None,
    "canvas_drawing": None,
    "canvas_version": 0,
    "active_video_id": None,
    "analysis_done": False,
    "activity_data": None,
    "processed_video": None,
    "source_video": None,
    "json_output": None,
    "csv_output": None,
    "analysis_metrics": None,
    "current_analysis_id": None,
    "region_name": "Selected Monitoring Area",
    "confidence": 0.25,
    "frame_skip": 1,
    "generate_processed_video": True,
    "camera_saved": False,
    "camera_saved_analysis_id": None,
    "camera_saved_folder": None,
    "camera_processor_ref": None,
    "camera_was_playing": False,
    "camera_completed_snapshot": None,
    "camera_canvas_version": 0,
    "camera_stream_version": 0
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================

def load_detector(threshold):
    """Create a fresh VIDEO-mode detector for each analysis."""
    base_options = python.BaseOptions(
        model_asset_path=str(MODEL_PATH)
    )

    options = vision.ObjectDetectorOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        score_threshold=float(threshold),
        category_allowlist=["person"]
    )

    return vision.ObjectDetector.create_from_options(options)


def get_first_frame(video_path):
    cap = cv2.VideoCapture(str(video_path))
    success, frame = cap.read()
    cap.release()

    if not success:
        return None

    return frame


def draw_monitoring_area(frame, roi):
    if roi is None:
        return frame

    x1, y1, x2, y2 = roi
    overlay = frame.copy()

    cv2.rectangle(
        overlay, (x1, y1), (x2, y2),
        (0, 180, 100), -1
    )

    frame = cv2.addWeighted(
        overlay, 0.12, frame, 0.88, 0
    )

    cv2.rectangle(
        frame, (x1, y1), (x2, y2),
        (0, 220, 130), 3
    )

    return frame



def now_iso():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def json_safe_dump(data, path):
    """Write strict, readable JSON (no NaN/Infinity values)."""
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False, allow_nan=False)


def convert_to_browser_mp4(input_path, output_path):
    """
    Convert a finalized video to H.264/yuv420p MP4 with fast-start metadata.
    Returns (success, warning). The source is never overwritten in-place.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    if not input_path.exists() or input_path.stat().st_size == 0:
        return False, "Video conversion skipped: the source recording is missing or empty."
    temp_output = output_path.with_name(output_path.stem + ".finalizing.mp4")
    try:
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        command = [
            ffmpeg_exe, "-y", "-i", str(input_path),
            "-map", "0:v:0", "-map", "0:a?",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            "-c:a", "aac", "-b:a", "128k",
            str(temp_output)
        ]
        completed = subprocess.run(
            command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, check=False
        )
        if completed.returncode != 0 or not temp_output.exists() or temp_output.stat().st_size == 0:
            detail = (completed.stderr or "FFmpeg did not produce an output file.")[-1200:]
            raise RuntimeError(detail)
        os.replace(temp_output, output_path)
        return True, None
    except Exception as error:
        try:
            temp_output.unlink(missing_ok=True)
        except Exception:
            pass
        output_path.unlink(missing_ok=True)
        return False, (
            "Could not finalize this video as browser-compatible H.264 MP4. "
            f"FFmpeg detail: {error}"
        )


def copy_and_finalize_video(source_path, destination_path):
    """Copy an original input to the analysis folder and normalize its MP4."""
    source_path = Path(source_path)
    destination_path = Path(destination_path)
    suffix = source_path.suffix or ".mp4"
    temp_source = destination_path.with_name("source_input" + suffix)
    shutil.copy2(source_path, temp_source)
    ok, warning = convert_to_browser_mp4(temp_source, destination_path)
    if ok:
        temp_source.unlink(missing_ok=True)
        return destination_path, None
    # Retain the exact original bytes as a downloadable source if conversion fails.
    fallback = destination_path.with_suffix(suffix)
    if fallback.exists():
        fallback.unlink()
    os.replace(temp_source, fallback)
    return fallback, warning


def video_download_button(label, path, filename, key):
    path = Path(path) if path else None
    if path is not None and path.exists() and path.stat().st_size:
        st.download_button(
            label, data=path.read_bytes(), file_name=filename,
            mime="video/mp4" if path.suffix.lower() == ".mp4" else "application/octet-stream",
            key=key
        )
    else:
        st.caption(f"{label}: video unavailable.")


def get_analysis_folders():
    """Return saved analysis folders, newest first; one folder equals one analysis."""
    folders = [
        path for path in OUTPUT_DIR.glob("analysis_*")
        if path.is_dir() and (path / "analysis_info.json").exists()
    ]
    return sorted(folders, key=lambda p: p.name, reverse=True)


def load_analysis_info(folder):
    info_path = Path(folder) / "analysis_info.json"
    with open(info_path, "r", encoding="utf-8") as file:
        return json.load(file)


def resolve_history_video_path(analysis_folder, info, kind="source"):
    """Resolve a saved video in the analysis folder or legacy outputs layout."""
    analysis_folder = Path(analysis_folder)
    if kind == "source":
        names = [info.get("source_video_file"), info.get("source_video_filename")]
        fallback_name = "source_video.mp4"
    else:
        names = [info.get("processed_video_file"), info.get("processed_video_filename")]
        fallback_name = "processed_video.mp4"

    for name in names + [fallback_name]:
        if name:
            candidate = analysis_folder / Path(name).name
            if candidate.is_file() and candidate.stat().st_size > 0:
                return candidate
            # Older versions kept uploaded originals directly in outputs/.
            legacy_candidate = OUTPUT_DIR / Path(name).name
            if legacy_candidate.is_file() and legacy_candidate.stat().st_size > 0:
                return legacy_candidate

    if kind == "source":
        # Uploaded-video files are named source_<first 16 SHA-256 chars>.<ext>.
        digest = info.get("video_sha256")
        if digest:
            for candidate in OUTPUT_DIR.glob(f"source_{str(digest)[:16]}.*"):
                if candidate.is_file() and candidate.stat().st_size > 0:
                    return candidate
            # Exact hash verification also supports legacy metadata variations.
            for candidate in OUTPUT_DIR.glob("source_*.*"):
                try:
                    if candidate.is_file() and hashlib.sha256(candidate.read_bytes()).hexdigest() == digest:
                        return candidate
                except OSError:
                    continue
    return None


def format_analysis_label(folder):
    try:
        info = load_analysis_info(folder)
        created = info.get("analysis_datetime") or info.get("created_at", "Unknown date")
        video_name = info.get("source_video_filename") or info.get("video", folder.name)
        analysis_type = info.get("analysis_type", "Recorded video")
        return f"{created} | {analysis_type} | {video_name} | {folder.name}"
    except Exception:
        return folder.name

# ============================================================
# 4A. OUTPUT HELPERS


# ============================================================
# 5. VIDEO ANALYSIS
# ============================================================


def analyse_video(
    video_path, roi, region_name, threshold, frame_skip,
    progress_bar, status_text, preview, save_processed_video=True
):
    """Analyse a recorded video and save original, annotated, JSON and CSV outputs."""
    analysis_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
    analysis_dir = OUTPUT_DIR / f"analysis_{analysis_id}"
    analysis_dir.mkdir(parents=True, exist_ok=False)

    json_path = analysis_dir / "detection_results.json"
    csv_path = analysis_dir / "activity_log.csv"
    info_path = analysis_dir / "analysis_info.json"
    processed_path = analysis_dir / "processed_video.mp4"
    original_path = analysis_dir / "source_video.mp4"
    temp_processed = analysis_dir / "processed_video_recording.avi"

    source_saved_path, source_warning = copy_and_finalize_video(video_path, original_path)
    detector = load_detector(threshold)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        detector.close()
        raise RuntimeError("Could not open the selected video.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or not np.isfinite(fps) or fps <= 0:
        fps = 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_skip = max(1, int(frame_skip))

    writer = None
    if save_processed_video:
        writer = cv2.VideoWriter(
            str(temp_processed), cv2.VideoWriter_fourcc(*"MJPG"),
            max(1.0, fps / frame_skip), (width, height)
        )
        if not writer.isOpened():
            cap.release()
            detector.close()
            raise RuntimeError("Could not initialize the processed-video writer.")

    activity_rows, occupancy_values, all_detections = [], [], []
    frame_index = processed_count = 0
    last_timestamp_ms = -1
    total_person_detections = total_inside_detections = 0
    conversion_warning = None

    try:
        while True:
            success, source_frame = cap.read()
            if not success:
                break
            current_index = frame_index
            frame_index += 1
            if current_index % frame_skip != 0:
                continue

            rgb_frame = cv2.cvtColor(source_frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            timestamp_ms = max(int(current_index * 1000 / fps), last_timestamp_ms + 1)
            last_timestamp_ms = timestamp_ms
            result = detector.detect_for_video(mp_image, timestamp_ms)

            annotated = draw_monitoring_area(source_frame.copy(), roi)
            people_inside = total_people = 0
            frame_detections = []
            for detection in result.detections:
                if not detection.categories:
                    continue
                category = detection.categories[0]
                if category.category_name.lower() != "person":
                    continue
                total_people += 1
                box = detection.bounding_box
                x, y, w, h = int(box.origin_x), int(box.origin_y), int(box.width), int(box.height)
                center_x, bottom_y = x + w // 2, y + h
                inside = bool(roi[0] <= center_x <= roi[2] and roi[1] <= bottom_y <= roi[3])
                if inside:
                    people_inside += 1
                    color, label = (0, 220, 130), "PERSON - IN AREA"
                else:
                    color, label = (160, 160, 160), "PERSON"
                score = float(category.score)
                cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
                cv2.putText(
                    annotated, f"{label} {score:.2f}", (x, max(20, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
                )
                frame_detections.append({
                    "person_id": None, "confidence": round(score, 4),
                    "bounding_box": {"x": x, "y": y, "width": w, "height": h},
                    "inside_monitoring_area": inside
                })

            occupancy_values.append(people_inside)
            total_person_detections += total_people
            total_inside_detections += people_inside
            seconds = current_index / fps
            activity_rows.append({
                "Timestamp": round(seconds, 3),
                "People Detected": total_people,
                "People Inside Monitoring Area": people_inside,
                "People Outside Monitoring Area": total_people - people_inside,
                "Detection Information": json.dumps(frame_detections, ensure_ascii=False)
            })
            all_detections.append({
                "frame_number": current_index,
                "timestamp_seconds": round(seconds, 3),
                "people_detected": total_people,
                "people_inside_area": people_inside,
                "people_outside_area": total_people - people_inside,
                "detections": frame_detections
            })
            cv2.putText(
                annotated, f"People in area: {people_inside}", (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 220, 130), 2
            )
            if writer is not None:
                writer.write(annotated)
            processed_count += 1
            if processed_count % 5 == 0:
                preview.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), width="stretch")
            if total_frames > 0:
                progress_bar.progress(min(current_index / total_frames, 1.0))
            status_text.write(f"Analysing frame {current_index + 1} of {total_frames}...")

    finally:
        cap.release()
        if writer is not None:
            writer.release()
        detector.close()

    if processed_count == 0:
        raise RuntimeError("No video frames were processed.")

    if save_processed_video:
        ok, conversion_warning = convert_to_browser_mp4(temp_processed, processed_path)
        temp_processed.unlink(missing_ok=True)
        if not ok:
            processed_path = None

    progress_bar.progress(1.0)
    status_text.success("Video analysis completed!")
    activity_df = pd.DataFrame(activity_rows)
    activity_df.to_csv(csv_path, index=False)

    peak = int(max(occupancy_values)) if occupancy_values else 0
    average = round(float(np.mean(occupancy_values)), 2) if occupancy_values else 0.0
    metrics = {
        "frames": int(processed_count), "peak": peak, "average": average,
        "detections": int(total_inside_detections),
        "total_person_detections": int(total_person_detections)
    }
    created_at = now_iso()
    video_hash = hashlib.sha256(Path(video_path).read_bytes()).hexdigest()
    configuration = {
        "confidence_threshold": float(threshold), "frame_skip": frame_skip,
        "region_name": region_name
    }
    summary = {
        "frames_analysed": processed_count, "peak_occupancy": peak,
        "average_occupancy": average,
        "total_in_area_detections": int(total_inside_detections),
        "total_person_detections": int(total_person_detections)
    }
    frame_width, frame_height = width, height
    monitoring_area = {
        "shape": "rectangle",
        "name": region_name,
        "x1": int(roi[0]), "y1": int(roi[1]),
        "x2": int(roi[2]), "y2": int(roi[3]),
        "coordinates": list(roi),
        "frame_width": int(frame_width),
        "frame_height": int(frame_height),
        "people_inside": int(occupancy_values[-1]) if occupancy_values else 0,
        "people_outside": max(0, int(activity_rows[-1]["People Detected"] - occupancy_values[-1])) if occupancy_values else 0,
        "maximum_occupancy_inside": int(peak)
    }

    json_data = {
        "project": "AreaWatch AI", "analysis_id": analysis_id,
        "analysis_type": "Recorded video", "analysis_datetime": created_at,
        "created_at": created_at, "source_video_filename": source_saved_path.name,
        "processed_video_filename": processed_path.name if processed_path else None,
        "video": Path(video_path).name, "video_sha256": video_hash,
        "configuration": configuration, "monitoring_area": monitoring_area,
        "summary": summary, "frames": all_detections,
        "notes": [
            "Counts are detections in sampled frames, not unique people.",
            "person_id is null because persistent person tracking is not enabled.",
            "ROI membership uses the bottom-centre of each bounding box."
        ]
    }
    json_safe_dump(json_data, json_path)
    info_data = {
        "analysis_id": analysis_id, "analysis_type": "Recorded video",
        "analysis_datetime": created_at, "created_at": created_at,
        "source_video_filename": source_saved_path.name,
        "processed_video_filename": processed_path.name if processed_path else None,
        "video": Path(video_path).name, "video_sha256": video_hash,
        "monitoring_area_name": region_name, "monitoring_area": monitoring_area,
        "confidence_threshold": float(threshold),
        "total_frames_analysed": processed_count, "peak_occupancy": peak,
        "average_occupancy": average,
        "total_in_area_detections": int(total_inside_detections),
        "analysis_status": "completed",
        "analysis_folder": str(analysis_dir), "json_file": json_path.name,
        "csv_file": csv_path.name,
        "source_video_file": source_saved_path.name,
        "processed_video_file": processed_path.name if processed_path else None,
        "metrics": metrics, "configuration": configuration,
        "warnings": [w for w in [source_warning, conversion_warning] if w]
    }
    json_safe_dump(info_data, info_path)
    return {
        "analysis_id": analysis_id, "analysis_dir": analysis_dir,
        "video_path": processed_path, "source_video_path": source_saved_path,
        "json_path": json_path, "csv_path": csv_path,
        "activity_df": activity_df, "metrics": metrics,
        "warnings": info_data["warnings"]
    }

# ============================================================
# 5. VIDEO ANALYSIS


# ============================================================
# 6. LIVE CAMERA PROCESSOR
# ============================================================


class CameraProcessor:
    """Continuous CCTV detector with automatic, independently saved 5-minute segments."""

    SEGMENT_SECONDS = 300

    def __init__(self, confidence=0.25, roi=None, region_name="Selected Monitoring Area", roi_frame_size=None):
        self.confidence = float(confidence)
        self.roi = tuple(roi) if roi else None
        self.roi_frame_size = tuple(roi_frame_size) if roi_frame_size else None
        self.region_name = region_name
        # Live surveillance remains inactive until the user confirms a rectangle.
        self.monitoring_active = False
        self.zone_confirmed = False
        self.latest_preview_frame = None
        self.latest_inside_count = 0
        self.latest_outside_count = 0
        self.max_inside_count = 0
        self.lock = threading.RLock()
        self.latest_count = self.max_count = self.total_frames = self.frames_received = 0
        self.total_detections = self.total_inside_detections = 0
        self.error = None
        self.recording_error = None
        self.recording_failed = False
        self.last_timestamp_ms = -1
        self.detector = None
        self.fps = 20.0
        self.frame_size = None
        self.source_writer = self.processed_writer = None
        self.temp_source = self.temp_processed = None
        self.finalized = False
        self.session_started_at = now_iso()
        self.session_started_monotonic = time.monotonic()
        self.segment_seconds = self.SEGMENT_SECONDS
        self.segment_index = 0
        self.segment_started_monotonic = None
        self.segment_started_at = None
        self.segment_rows = []
        self.segment_frames = 0
        self.segment_person_detections = 0
        self.segment_inside_detections = 0
        self.segment_max_count = 0
        self.segment_outside_detections = 0
        self.segment_paths = []
        self.finalizer_threads = []
        self.finalized_segments = 0
        self.pending_segments = 0
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
        self.analysis_id = self.session_id
        self.analysis_dir = OUTPUT_DIR / ("analysis_" + self.session_id)

        try:
            base_options = python.BaseOptions(model_asset_path=str(MODEL_PATH))
            options = vision.ObjectDetectorOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.VIDEO,
                score_threshold=self.confidence,
                category_allowlist=["person"]
            )
            self.detector = vision.ObjectDetector.create_from_options(options)
        except Exception as error:
            self.error = str(error)

    def _prepare_frame_size(self, image):
        height, width = image.shape[:2]
        self.frame_size = (width, height)

    def get_preview_frame(self):
        """Return a safe copy of the latest camera frame for the selection UI."""
        with self.lock:
            return self.latest_preview_frame.copy() if self.latest_preview_frame is not None else None

    def activate_monitoring(self, roi, frame_size, region_name):
        """Arm recording/detection after validating the user-drawn camera rectangle."""
        with self.lock:
            if self.finalized:
                raise RuntimeError("This camera session has ended. Start a new camera session.")
            if self.monitoring_active:
                raise RuntimeError("Monitoring is already active for this camera session.")
            if self.latest_preview_frame is None:
                raise RuntimeError("No camera preview frame has arrived yet.")
            width, height = self.latest_preview_frame.shape[1], self.latest_preview_frame.shape[0]
            if tuple(frame_size) != (width, height):
                raise RuntimeError("The camera resolution changed. Please redraw the monitoring rectangle.")
            if len(roi) != 4:
                raise ValueError("A rectangle with four coordinates is required.")
            x1, y1, x2, y2 = [int(v) for v in roi]
            if not (0 <= x1 < x2 < width and 0 <= y1 < y2 < height):
                raise ValueError("The selected rectangle is outside the camera frame or too small.")
            self.roi = (x1, y1, x2, y2)
            self.roi_frame_size = (width, height)
            self.frame_size = (width, height)
            self.region_name = str(region_name or "Selected Monitoring Area")
            self.zone_confirmed = True

    def start_monitoring(self):
        with self.lock:
            if not self.zone_confirmed or self.roi is None:
                raise RuntimeError("Confirm a valid monitoring rectangle before starting surveillance.")
            if self.finalized:
                raise RuntimeError("This camera session has ended. Start a new camera session.")
            self.monitoring_active = True

    def clear_monitoring_area(self):
        with self.lock:
            if self.monitoring_active:
                raise RuntimeError("The monitoring area cannot be changed after surveillance starts.")
            self.zone_confirmed = False
            self.roi = None
            self.roi_frame_size = None

    def _start_segment(self, image):
        if self.frame_size is None:
            self._prepare_frame_size(image)

        self.segment_index += 1
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        segment_id = f"{self.session_id}_segment_{self.segment_index:03d}"
        folder = OUTPUT_DIR / f"analysis_{segment_id}"
        folder.mkdir(parents=True, exist_ok=True)

        self.current_segment_id = segment_id
        self.current_segment_dir = folder
        self.current_source_path = folder / "source_video.mp4"
        self.current_processed_path = folder / "processed_video.mp4"
        self.temp_source = folder / "source_recording.avi"
        self.temp_processed = folder / "processed_recording.avi"

        codec = cv2.VideoWriter_fourcc(*"MJPG")
        self.source_writer = cv2.VideoWriter(str(self.temp_source), codec, self.fps, self.frame_size)
        self.processed_writer = cv2.VideoWriter(str(self.temp_processed), codec, self.fps, self.frame_size)
        if not self.source_writer.isOpened() or not self.processed_writer.isOpened():
            self._release_writers()
            self.recording_error = "Could not initialize both CCTV segment video writers."
            self.recording_failed = True
            return

        self.recording_failed = False
        self.segment_started_monotonic = time.monotonic()
        self.segment_started_at = now_iso()
        self.segment_rows = []
        self.segment_frames = 0
        self.segment_person_detections = 0
        self.segment_inside_detections = 0
        self.segment_max_count = 0
        self.segment_outside_detections = 0
        self.segment_paths.append(str(folder))

    def _release_writers(self):
        for writer in (self.source_writer, self.processed_writer):
            if writer is not None:
                try:
                    writer.release()
                except Exception:
                    pass
        self.source_writer = self.processed_writer = None

    def _make_segment_snapshot(self, end_time=None):
        return {
            "analysis_id": self.current_segment_id,
            "analysis_dir": self.current_segment_dir,
            "session_id": self.session_id,
            "segment_number": self.segment_index,
            "segment_duration_seconds": round(
                time.monotonic() - self.segment_started_monotonic, 2
            ) if self.segment_started_monotonic is not None else 0,
            "segment_started_at": self.segment_started_at,
            "segment_ended_at": end_time or now_iso(),
            "latest_count": self.latest_count,
            "latest_inside_count": self.latest_inside_count,
            "latest_outside_count": self.latest_outside_count,
            "max_count": self.segment_max_count,
            "max_inside_count": self.segment_max_count,
            "total_frames": self.segment_frames,
            "frames_received": self.segment_frames,
            "total_detections": self.segment_person_detections,
            "total_inside_detections": self.segment_inside_detections,
            "total_outside_detections": self.segment_outside_detections,
            "rows": list(self.segment_rows),
            "error": self.recording_error,
            "source_video_path": self.current_source_path,
            "processed_video_path": self.current_processed_path,
            "roi": self.roi,
            "roi_frame_size": self.roi_frame_size,
            "frame_size": self.frame_size,
            "region_name": self.region_name,
            "confidence": self.confidence,
            "fps": self.fps,
            "finalized": True
        }

    def _finalize_segment_background(self, snapshot, temp_source, temp_processed):
        warnings = []
        try:
            if temp_source and Path(temp_source).exists():
                ok, warning = convert_to_browser_mp4(temp_source, snapshot["source_video_path"])
                if ok:
                    Path(temp_source).unlink(missing_ok=True)
                else:
                    if warning:
                        warnings.append(warning)
                    # Preserve the original full-frame recording if MP4 conversion fails.
                    fallback_source = Path(snapshot["source_video_path"]).with_suffix(".avi")
                    os.replace(temp_source, fallback_source)
                    snapshot["source_video_path"] = fallback_source

            if temp_processed and Path(temp_processed).exists():
                ok, warning = convert_to_browser_mp4(temp_processed, snapshot["processed_video_path"])
                if ok:
                    Path(temp_processed).unlink(missing_ok=True)
                else:
                    if warning:
                        warnings.append(warning)
                    # Keep the annotated recording available even if browser MP4
                    # finalization fails; Analysis History resolves the saved filename.
                    fallback_processed = Path(snapshot["processed_video_path"]).with_suffix(".avi")
                    os.replace(temp_processed, fallback_processed)
                    snapshot["processed_video_path"] = fallback_processed

            snapshot["error"] = "; ".join(warnings) if warnings else snapshot.get("error")
            save_camera_analysis(snapshot, self.confidence)
        except Exception as error:
            warnings.append(f"Segment metadata/finalization error: {error}")
            try:
                with open(Path(snapshot["analysis_dir"]) / "recording_error.txt", "w", encoding="utf-8") as file:
                    file.write("\n".join(warnings))
            except Exception:
                pass
        finally:
            with self.lock:
                self.pending_segments = max(0, self.pending_segments - 1)
                self.finalized_segments += 1

    def _queue_current_segment(self):
        if self.segment_frames <= 0 or not hasattr(self, "current_segment_dir"):
            self._release_writers()
            return

        self._release_writers()
        snapshot = self._make_segment_snapshot()
        temp_source, temp_processed = self.temp_source, self.temp_processed
        self.pending_segments += 1
        worker = threading.Thread(
            target=self._finalize_segment_background,
            args=(snapshot, temp_source, temp_processed),
            name=f"AreaWatchSegmentFinalizer-{self.segment_index}",
            daemon=True
        )
        self.finalizer_threads.append(worker)
        worker.start()

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")
        display = image.copy()

        with self.lock:
            if self.finalized:
                return av.VideoFrame.from_ndarray(display, format="bgr24")
            self.frames_received += 1

            if not self.monitoring_active:
                self.latest_preview_frame = image.copy()
                height, width = image.shape[:2]
                self.frame_size = (width, height)
                cv2.putText(display, "PREVIEW - DRAW AND CONFIRM MONITORING AREA",
                            (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 130), 2)
                return av.VideoFrame.from_ndarray(display, format="bgr24")

            if self.detector is None:
                self.error = "MediaPipe detector unavailable: " + str(self.error or "initialization failed")
                cv2.putText(display, "DETECTOR UNAVAILABLE", (20, 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                return av.VideoFrame.from_ndarray(display, format="bgr24")

            try:
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                timestamp_ms = max(int(time.monotonic() * 1000), self.last_timestamp_ms + 1)
                self.last_timestamp_ms = timestamp_ms
                result = self.detector.detect_for_video(mp_image, timestamp_ms)

                height, width = image.shape[:2]
                incoming_size = (width, height)
                if self.frame_size is None:
                    self._prepare_frame_size(image)
                elif incoming_size != self.frame_size:
                    # Finish the previous-resolution segment before opening a
                    # correctly-sized writer. The detector and WebRTC stay alive.
                    if self.segment_frames > 0:
                        self._queue_current_segment()
                    else:
                        self._release_writers()
                    old_w, old_h = self.frame_size
                    x1, y1, x2, y2 = self.roi
                    sx, sy = width / old_w, height / old_h
                    self.roi = (
                        max(0, min(width - 1, int(x1 * sx))),
                        max(0, min(height - 1, int(y1 * sy))),
                        max(0, min(width - 1, int(x2 * sx))),
                        max(0, min(height - 1, int(y2 * sy)))
                    )
                    self.roi_frame_size = incoming_size
                    self.frame_size = incoming_size

                if (self.source_writer is None or self.processed_writer is None) and not self.recording_failed:
                    self._start_segment(image)

                # Segment rollover happens after inference and after writing the
                # boundary frame. Detector instance and WebRTC stream stay alive.
                display = draw_monitoring_area(display, self.roi)
                count = inside_count = outside_count = 0
                detections = []
                for detection in result.detections:
                    if not detection.categories:
                        continue
                    category = detection.categories[0]
                    if category.category_name.lower() != "person":
                        continue
                    count += 1
                    box = detection.bounding_box
                    x, y, w, h = int(box.origin_x), int(box.origin_y), int(box.width), int(box.height)
                    score = float(category.score)
                    inside = bool(
                        self.roi is not None and
                        self.roi[0] <= x + w // 2 <= self.roi[2] and
                        self.roi[1] <= y + h <= self.roi[3]
                    )
                    if inside:
                        inside_count += 1
                    else:
                        outside_count += 1
                    color = (0, 220, 130) if inside else (160, 160, 160)
                    label = "PERSON - IN AREA" if inside else "PERSON"
                    cv2.rectangle(display, (x, y), (x + w, y + h), color, 2)
                    cv2.putText(display, f"{label} {score:.2f}",
                                (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
                    detections.append({
                        "person_id": None, "confidence": round(score, 4),
                        "bounding_box": {"x": x, "y": y, "width": w, "height": h},
                        "inside_monitoring_area": inside
                    })

                # Compact status banner: size itself to the text so it does not
                # cover an unnecessarily large part of the camera preview.
                status_text = (
                    f"Total: {count} | Inside: {inside_count} | "
                    f"Outside: {outside_count} | Segment {self.segment_index:03d}"
                )
                status_font = cv2.FONT_HERSHEY_SIMPLEX
                status_font_scale = 0.42
                status_thickness = 1
                (text_width, text_height), baseline = cv2.getTextSize(
                    status_text, status_font, status_font_scale, status_thickness
                )
                status_padding = 8
                status_x1, status_y1 = 10, 10
                status_x2 = min(
                    display.shape[1] - 1,
                    status_x1 + text_width + status_padding * 2
                )
                status_y2 = min(
                    display.shape[0] - 1,
                    status_y1 + text_height + baseline + status_padding * 2
                )
                cv2.rectangle(
                    display,
                    (status_x1, status_y1),
                    (status_x2, status_y2),
                    (15, 28, 45),
                    -1
                )
                cv2.putText(
                    display,
                    status_text,
                    (status_x1 + status_padding,
                     status_y1 + status_padding + text_height),
                    status_font,
                    status_font_scale,
                    (0, 220, 130),
                    status_thickness
                )

                if self.source_writer is not None and self.processed_writer is not None:
                    self.source_writer.write(image)
                    self.processed_writer.write(display)

                self.total_frames += 1
                self.latest_count = count
                self.latest_inside_count = inside_count
                self.latest_outside_count = outside_count
                self.max_inside_count = max(self.max_inside_count, inside_count)
                self.max_count = self.max_inside_count
                self.total_detections += count
                self.total_inside_detections += inside_count

                self.segment_frames += 1
                self.segment_max_count = max(self.segment_max_count, inside_count)
                self.segment_person_detections += count
                self.segment_inside_detections += inside_count
                self.segment_outside_detections += outside_count
                elapsed_segment = max(0.0, time.monotonic() - self.segment_started_monotonic) if self.segment_started_monotonic else 0.0
                self.segment_rows.append({
                    "frame": self.segment_frames,
                    "timestamp": now_iso(),
                    "timestamp_seconds": round((self.segment_frames - 1) / self.fps, 3),
                    "session_timestamp_seconds": round(time.monotonic() - self.session_started_monotonic, 3),
                    "person_count": count,
                    "people_inside_area": inside_count,
                    "people_outside_area": outside_count,
                    "detections": detections
                })

                if elapsed_segment >= self.segment_seconds:
                    self._queue_current_segment()
                    # The next incoming frame starts the next segment; detection
                    # continues on this same detector without renegotiating WebRTC.
                    self._start_segment(image)

            except Exception as error:
                self.error = f"{type(error).__name__}: {error}"
                cv2.putText(display, "DETECTION ERROR - see status below", (20, 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)

        return av.VideoFrame.from_ndarray(display, format="bgr24")

    def finalize(self):
        with self.lock:
            if self.finalized:
                return
            self.finalized = True
            self._queue_current_segment()
            if self.detector is not None:
                try:
                    self.detector.close()
                except Exception:
                    pass
                self.detector = None

    def wait_for_finalizers(self, timeout=None):
        started = time.monotonic()
        for worker in list(self.finalizer_threads):
            remaining = None if timeout is None else max(0, timeout - (time.monotonic() - started))
            worker.join(remaining)

    def live_metrics(self):
        with self.lock:
            current_duration = (
                time.monotonic() - self.segment_started_monotonic
                if self.segment_started_monotonic else 0
            )
            return {
                "latest_count": self.latest_count,
                "latest_inside_count": self.latest_inside_count,
                "latest_outside_count": self.latest_outside_count,
                "max_count": self.max_inside_count,
                "max_inside_count": self.max_inside_count,
                "monitoring_active": self.monitoring_active,
                "total_frames": self.total_frames,
                "frames_received": self.frames_received,
                "total_detections": self.total_detections,
                "segment_number": self.segment_index,
                "segment_elapsed": int(current_duration),
                "segment_seconds": self.segment_seconds,
                "finalized_segments": self.finalized_segments,
                "pending_segments": self.pending_segments,
                "error": self.error or self.recording_error
            }

    def snapshot(self):
        with self.lock:
            return {
                "analysis_id": self.session_id,
                "analysis_dir": self.analysis_dir,
                "latest_count": self.latest_count,
                "latest_inside_count": self.latest_inside_count,
                "latest_outside_count": self.latest_outside_count,
                "max_count": self.max_inside_count,
                "max_inside_count": self.max_inside_count,
                "monitoring_active": self.monitoring_active,
                "total_frames": self.total_frames,
                "frames_received": self.frames_received,
                "total_detections": self.total_detections,
                "total_inside_detections": self.total_inside_detections,
                "segment_number": self.segment_index,
                "segment_paths": list(self.segment_paths),
                "finalized_segments": self.finalized_segments,
                "pending_segments": self.pending_segments,
                "error": self.error or self.recording_error,
                "roi": self.roi,
                "region_name": self.region_name,
                "confidence": self.confidence,
                "fps": self.fps,
                "finalized": self.finalized
            }

    def __del__(self):
        try:
            self.finalize()
        except Exception:
            pass


def save_camera_analysis(snapshot, confidence):
    """Write CSV/JSON metadata for the already-recorded camera session."""
    analysis_id = snapshot["analysis_id"]
    analysis_dir = Path(snapshot["analysis_dir"])
    analysis_dir.mkdir(parents=True, exist_ok=True)

    rows = snapshot.get("rows", [])
    if not rows:
        raise RuntimeError("No camera frames were analysed. Start the camera and wait for frames before stopping.")

    activity_rows = [{
        "Video Time (seconds)": row.get("timestamp_seconds", 0),
        "Session Time (seconds)": row.get("session_timestamp_seconds", row.get("timestamp_seconds", 0)),
        "People Detected": row.get("person_count", 0),
        "People Inside Area": row.get("people_inside_area", 0),
        "People Outside Area": row.get("people_outside_area", 0)
    } for row in rows]
    csv_path = analysis_dir / "activity_log.csv"
    pd.DataFrame(activity_rows).to_csv(csv_path, index=False)

    counts = [int(row.get("person_count", 0)) for row in rows]
    inside_counts = [int(row.get("people_inside_area", 0)) for row in rows]
    peak = max(inside_counts) if inside_counts else 0
    average = round(float(np.mean(inside_counts)), 2) if inside_counts else 0.0
    metrics = {
        "frames": len(rows),
        "peak": int(peak),
        "average": average,
        "detections": int(sum(inside_counts)),
        "total_person_detections": int(sum(counts)),
        "total_outside_detections": int(sum(
            int(row.get("people_outside_area", 0)) for row in rows
        ))
    }
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    source_path = snapshot.get("source_video_path")
    processed_path = snapshot.get("processed_video_path")
    frame_width, frame_height = snapshot.get("frame_size") or (None, None)
    roi = snapshot.get("roi")
    monitoring_area = {
        "shape": "rectangle",
        "name": snapshot.get("region_name"),
        "x1": int(roi[0]) if roi else None,
        "y1": int(roi[1]) if roi else None,
        "x2": int(roi[2]) if roi else None,
        "y2": int(roi[3]) if roi else None,
        "coordinates": list(roi) if roi else None,
        "frame_width": int(frame_width) if frame_width else None,
        "frame_height": int(frame_height) if frame_height else None,
        "people_inside": int(snapshot.get("latest_inside_count", 0)),
        "people_outside": int(snapshot.get("latest_outside_count", 0)),
        "maximum_occupancy_inside": int(snapshot.get("max_count", 0))
    }

    json_data = {
        "project": "AreaWatch AI",
        "analysis_id": analysis_id,
        "created_at": created_at,
        "video": "Live webcam recording",
        "analysis_type": "Live camera",
        "session_id": snapshot.get("session_id", analysis_id),
        "segment_number": snapshot.get("segment_number", 1),
        "segment_duration_seconds": snapshot.get("segment_duration_seconds"),
        "segment_started_at": snapshot.get("segment_started_at"),
        "segment_ended_at": snapshot.get("segment_ended_at"),
        "configuration": {"confidence_threshold": float(confidence), "automatic_segment_minutes": 5},
        "monitoring_area": monitoring_area,
        "summary": {
            "frames_analysed": len(rows),
            "peak_occupancy": int(peak),
            "average_occupancy": average,
            "total_in_area_detections": int(sum(inside_counts)),
            "total_person_detections": int(sum(counts)),
            "people_outside_area_latest": int(snapshot.get("latest_outside_count", 0)),
            "total_outside_area_detections": int(metrics["total_outside_detections"]),
            "maximum_occupancy_inside": int(snapshot.get("max_count", 0))
        },
        "notes": [
            "Counts represent detections per camera frame, not unique people.",
            "Persistent person tracking is not enabled.",
            "ROI membership is estimated using the bottom-centre of each bounding box."
        ],
        "frames": rows
    }
    json_path = analysis_dir / "detection_results.json"
    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(json_data, file, indent=4, allow_nan=False)

    info = {
        "analysis_id": analysis_id,
        "created_at": created_at,
        "video": "Live webcam recording",
        "analysis_type": "Live camera",
        "session_id": snapshot.get("session_id", analysis_id),
        "segment_number": snapshot.get("segment_number", 1),
        "segment_duration_seconds": snapshot.get("segment_duration_seconds"),
        "analysis_folder": str(analysis_dir),
        "source_video_file": Path(source_path).name if source_path else None,
        "processed_video_file": Path(processed_path).name if processed_path else None,
        "json_file": json_path.name,
        "csv_file": csv_path.name,
        "metrics": metrics,
        "monitoring_area_name": snapshot.get("region_name"),
        "monitoring_area": monitoring_area,
        "people_inside": int(snapshot.get("latest_inside_count", 0)),
        "people_outside": int(snapshot.get("latest_outside_count", 0)),
        "maximum_occupancy_inside": int(snapshot.get("max_count", 0)),
        "camera_frame_width": int(frame_width) if frame_width else None,
        "camera_frame_height": int(frame_height) if frame_height else None,
        "configuration": json_data["configuration"],
        "recording_warning": snapshot.get("error")
    }
    with open(analysis_dir / "analysis_info.json", "w", encoding="utf-8") as file:
        json.dump(info, file, indent=4, allow_nan=False)

    return analysis_id, analysis_dir


# ============================================================
# 7. SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:
    st.markdown("## 📡 AreaWatch AI")
    st.caption("INTELLIGENT AREA MONITORING")
    st.divider()

    page = st.radio(
        "MAIN MENU",
        [
            "Dashboard",
            "Live Monitoring",
            "Analysis History",
            "Reports & Analytics",
            "Settings"
        ],
        label_visibility="collapsed"
    )

    st.divider()
    st.markdown("### System status")

    if MODEL_PATH.exists():
        st.success("Detection model available")
    else:
        st.error("Detection model missing")

    st.caption("AREA WATCH AI · VIDEO ANALYTICS")


# ============================================================
# 7. APPLICATION HEADER
# ============================================================

header_left, header_right = st.columns([4, 1])

with header_left:
    st.markdown(
        '<div class="main-title">AreaWatch AI</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="sub-title">'
        'Intelligent video-based area monitoring platform'
        '</div>',
        unsafe_allow_html=True
    )

with header_right:
    st.markdown(
        '<div style="text-align:right; padding-top:12px;">'
        '<span class="status-pill">● SYSTEM READY</span>'
        '</div>',
        unsafe_allow_html=True
    )

st.divider()


# ============================================================
# 8. DASHBOARD
# ============================================================

if page == "Dashboard":
    st.markdown("## Dashboard")
    st.caption("Overview of saved video analyses and monitoring activity.")

    saved_folders = get_analysis_folders()

    total_analyses = len(saved_folders)
    total_frames = 0
    total_inside_detections = 0
    latest_info = None

    for folder in saved_folders:
        try:
            info = load_analysis_info(folder)
            metrics = info.get("metrics", {})
            total_frames += int(metrics.get("frames", 0))
            total_inside_detections += int(
                metrics.get("detections", 0)
            )
            if latest_info is None:
                latest_info = info
        except Exception:
            continue

    col1, col2, col3 = st.columns(3)
    col1.metric("Saved Analyses", total_analyses)
    col2.metric("Frames Analysed", total_frames)
    col3.metric("In-Area Detections", total_inside_detections)

    st.markdown("### Recent analyses")

    if saved_folders:
        recent_rows = []

        for folder in saved_folders[:5]:
            try:
                info = load_analysis_info(folder)
                metrics = info.get("metrics", {})
                recent_rows.append({
                    "Date": info.get("created_at", "Unknown"),
                    "Type": info.get("analysis_type", "Recorded video"),
                    "Video": info.get("video", info.get("source_video_filename", "Unknown")),
                    "Peak Occupancy": metrics.get("peak", 0),
                    "Frames Analysed": metrics.get("frames", 0),
                    "Analysis ID": info.get("analysis_id", folder.name)
                })
            except Exception:
                continue

        if recent_rows:
            st.dataframe(
                pd.DataFrame(recent_rows),
                use_container_width=True,
                hide_index=True
            )
    else:
        st.info("No saved analyses yet. Open Live Monitoring to analyse a video or start the live camera.")

    st.markdown("### Platform capabilities")

    card1, card2, card3 = st.columns(3)

    with card1:
        st.markdown("""
        <div class="info-card">
            <h3>🎯 Custom monitoring areas</h3>
            <p>Draw a region of interest directly on the video frame.</p>
        </div>
        """, unsafe_allow_html=True)

    with card2:
        st.markdown("""
        <div class="info-card">
            <h3>👥 Person detection</h3>
            <p>Detect people and estimate whether they are inside the selected region.</p>
        </div>
        """, unsafe_allow_html=True)

    with card3:
        st.markdown("""
        <div class="info-card">
            <h3>📁 Saved analysis history</h3>
            <p>Keep JSON, CSV and processed video outputs for every analysis run.</p>
        </div>
        """, unsafe_allow_html=True)


# ============================================================
# 9. LIVE MONITORING
# ============================================================

elif page == "Live Monitoring":
    st.markdown("## Live Monitoring")
    st.caption("Upload a recorded video, define the monitoring region and run detection.")

    video_tab, camera_tab = st.tabs(["Recorded Video Analysis", "Live Camera Monitoring"])

    with video_tab:
        uploaded_file = st.file_uploader(
            "Choose a video file",
            type=["mp4", "avi", "mov", "mkv"],
            key="video_uploader"
        )

        if uploaded_file is not None:
            extension = Path(uploaded_file.name).suffix or ".mp4"
            video_bytes = uploaded_file.getvalue()
            video_id = hashlib.sha256(video_bytes).hexdigest()
            video_path = OUTPUT_DIR / f"source_{video_id[:16]}{extension}"

            if not video_path.exists():
                video_path.write_bytes(video_bytes)

        else:
            video_path = DEFAULT_VIDEO

            if video_path.exists():
                video_id = str(video_path.stat().st_mtime_ns)
            else:
                video_id = "no-video"

        if st.session_state.active_video_id != video_id:
            st.session_state.active_video_id = video_id
            st.session_state.roi = None
            st.session_state.roi_frame_size = None
            st.session_state.canvas_drawing = None
            st.session_state.canvas_version += 1
            st.session_state.analysis_done = False
            st.session_state.activity_data = None
            st.session_state.processed_video = None
            st.session_state.source_video = None
            st.session_state.json_output = None
            st.session_state.csv_output = None
            st.session_state.analysis_metrics = None
            st.session_state.current_analysis_id = None
            st.rerun()

        if not video_path.exists():
            st.warning(
                "No video selected. Upload a video or place your default video at data/store_video.mp4."
            )
        else:
            st.markdown("### Step 1 · Select monitoring area")

            first_frame = get_first_frame(video_path)

            if first_frame is None:
                st.error("Could not read the selected video.")
            else:
                original_height, original_width = first_frame.shape[:2]

                max_canvas_width = 760
                max_canvas_height = 460
                scale = min(
                    max_canvas_width / original_width,
                    max_canvas_height / original_height
                )

                display_width = max(1, int(original_width * scale))
                display_height = max(1, int(original_height * scale))

                resized_frame = cv2.resize(
                    first_frame, (display_width, display_height)
                )
                rgb_frame = cv2.cvtColor(
                    resized_frame, cv2.COLOR_BGR2RGB
                )
                pil_image = Image.fromarray(rgb_frame)

                st.write("Draw a rectangle around the area you want to monitor.")

                canvas_result = st_canvas(
                    fill_color="rgba(0, 220, 130, 0.15)",
                    stroke_width=3,
                    stroke_color="#00DC82",
                    background_image=pil_image,
                    update_streamlit=True,
                    height=display_height,
                    width=display_width,
                    drawing_mode="rect",
                    initial_drawing=st.session_state.canvas_drawing,
                    key=(
                        f"monitoring_canvas_{video_id[:12]}_"
                        f"{st.session_state.canvas_version}"
                    )
                )

                if canvas_result.json_data is not None:
                    st.session_state.canvas_drawing = canvas_result.json_data

                save_col, clear_col = st.columns(2)

                with save_col:
                    if st.button(
                        "Save monitoring area",
                        type="primary",
                        use_container_width=True
                    ):
                        drawing = canvas_result.json_data or {}
                        objects = drawing.get("objects", [])

                        rectangles = [
                            obj for obj in objects
                            if obj.get("type", "").lower() == "rect"
                        ]

                        if not rectangles:
                            st.warning("Please draw a rectangle first.")
                        else:
                            rect = rectangles[-1]

                            left = float(rect.get("left", 0))
                            top = float(rect.get("top", 0))
                            rect_width = (
                                float(rect.get("width", 0))
                                * float(rect.get("scaleX", 1))
                            )
                            rect_height = (
                                float(rect.get("height", 0))
                                * float(rect.get("scaleY", 1))
                            )

                            x1 = int(left * original_width / display_width)
                            y1 = int(top * original_height / display_height)
                            x2 = int(
                                (left + rect_width)
                                * original_width / display_width
                            )
                            y2 = int(
                                (top + rect_height)
                                * original_height / display_height
                            )

                            x1 = max(0, min(x1, original_width - 1))
                            y1 = max(0, min(y1, original_height - 1))
                            x2 = max(0, min(x2, original_width - 1))
                            y2 = max(0, min(y2, original_height - 1))

                            if x2 <= x1 or y2 <= y1:
                                st.warning("The rectangle is too small. Draw it again.")
                            else:
                                st.session_state.roi = (x1, y1, x2, y2)
                                st.session_state.roi_frame_size = (original_width, original_height)
                                st.session_state.analysis_done = False
                                st.session_state.activity_data = None
                                st.session_state.processed_video = None
                                st.session_state.source_video = None
                                st.session_state.json_output = None
                                st.session_state.csv_output = None
                                st.session_state.analysis_metrics = None
                                st.session_state.current_analysis_id = None
                                st.success("Monitoring area saved.")

                with clear_col:
                    if st.button(
                        "Clear monitoring area",
                        use_container_width=True
                    ):
                        st.session_state.roi = None
                        st.session_state.roi_frame_size = None
                        st.session_state.canvas_drawing = None
                        st.session_state.canvas_version += 1
                        st.session_state.analysis_done = False
                        st.session_state.activity_data = None
                        st.session_state.processed_video = None
                        st.session_state.source_video = None
                        st.session_state.json_output = None
                        st.session_state.csv_output = None
                        st.session_state.analysis_metrics = None
                        st.session_state.current_analysis_id = None
                        st.rerun()

                if st.session_state.roi is not None:
                    st.success(
                        f"Monitoring area selected: {st.session_state.region_name}"
                    )
                    st.caption(f"Coordinates: {st.session_state.roi}")

                st.divider()
                st.markdown("### Step 2 · Configure and run analysis")

                setting_col1, setting_col2, setting_col3 = st.columns(3)

                with setting_col1:
                    st.metric("Confidence threshold", f"{st.session_state.confidence:.2f}")
                with setting_col2:
                    st.metric("Frame sampling", f"Every {st.session_state.frame_skip} frame(s)")
                with setting_col3:
                    st.metric("Processed video", "Required output")

                st.caption("Change these options in Settings.")

                if st.session_state.roi is None:
                    st.info("Save a monitoring rectangle before starting analysis.")
                else:
                    if st.button(
                        "▶ Start video analysis",
                        type="primary",
                        use_container_width=True
                    ):
                        if not MODEL_PATH.exists():
                            st.error(
                                "Model file not found: models/efficientdet_lite0.tflite"
                            )
                        else:
                            progress = st.progress(0.0)
                            status = st.empty()
                            preview = st.empty()

                            try:
                                result = analyse_video(
                                    video_path=video_path,
                                    roi=st.session_state.roi,
                                    region_name=st.session_state.region_name,
                                    threshold=st.session_state.confidence,
                                    frame_skip=st.session_state.frame_skip,
                                    progress_bar=progress,
                                    status_text=status,
                                    preview=preview,
                                    save_processed_video=True
                                )

                                st.session_state.current_analysis_id = result["analysis_id"]
                                st.session_state.processed_video = (
                                    str(result["video_path"]) if result["video_path"] else None
                                )
                                st.session_state.source_video = (
                                    str(result["source_video_path"]) if result["source_video_path"] else None
                                )
                                for warning in result.get("warnings", []):
                                    st.warning(warning)
                                st.session_state.json_output = str(result["json_path"])
                                st.session_state.csv_output = str(result["csv_path"])
                                st.session_state.activity_data = result["activity_df"]
                                st.session_state.analysis_metrics = result["metrics"]
                                st.session_state.analysis_done = True

                                st.success(
                                    f"Analysis saved permanently: {result['analysis_id']}"
                                )

                            except Exception as error:
                                st.error(f"Analysis failed: {error}")

                # Results are shown from saved files/session references.
                if st.session_state.analysis_done:
                    st.divider()
                    st.markdown("### Step 3 · Analysis results")

                    metrics = st.session_state.analysis_metrics
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Peak occupancy", metrics["peak"])
                    m2.metric("Average occupancy", metrics["average"])
                    m3.metric("Frames analysed", metrics["frames"])
                    m4.metric("In-area detections", metrics["detections"])

                    st.caption(
                        f"Saved analysis ID: {st.session_state.current_analysis_id}"
                    )

                    if st.session_state.source_video and Path(st.session_state.source_video).exists():
                        st.markdown("#### Original video")
                        st.video(st.session_state.source_video)
                        video_download_button(
                            "Download original video", st.session_state.source_video,
                            "source_video" + Path(st.session_state.source_video).suffix,
                            "download_current_source_video"
                        )
                    else:
                        st.warning("Original video preview is unavailable. Check the analysis folder for the source file.")

                    if st.session_state.processed_video and Path(st.session_state.processed_video).exists():
                        st.markdown("#### Processed video")
                        st.video(st.session_state.processed_video)

                        video_download_button(
                            "Download processed video", st.session_state.processed_video,
                            "processed_video.mp4", "download_current_processed_video"
                        )
                    else:
                        st.warning("Processed video is unavailable. Review the FFmpeg warning above or the analysis folder.")

                    st.markdown("#### JSON detection output")
                    if st.session_state.json_output:
                        with open(
                            st.session_state.json_output,
                            "r",
                            encoding="utf-8"
                        ) as json_file:
                            json_bytes = json_file.read()

                        st.download_button(
                            "Download JSON results",
                            data=json_bytes,
                            file_name="detection_results.json",
                            mime="application/json"
                        )

                    if st.session_state.csv_output and Path(st.session_state.csv_output).exists():
                        st.download_button(
                            "Download CSV activity log",
                            data=Path(st.session_state.csv_output).read_bytes(),
                            file_name="activity_log.csv",
                            mime="text/csv"
                        )


    with camera_tab:
        st.markdown("### Live camera detection")
        st.caption("Preview the camera, confirm a rectangular monitoring area, then start continuous CCTV monitoring.")
        if not MODEL_PATH.exists():
            st.error("Detection model not found: models/efficientdet_lite0.tflite")
        else:
            camera_confidence = float(st.session_state.confidence)
            st.metric("Detection confidence", "{:.2f}".format(camera_confidence))
            st.info(
                "Start the camera preview first. Draw and confirm a rectangle on the live frame. "
                "Detection and automatic five-minute recording begin only after confirmation."
            )

            ctx = webrtc_streamer(
                key=f"areawatch_live_camera_{st.session_state.camera_stream_version}",
                mode=WebRtcMode.SENDRECV,
                video_processor_factory=lambda confidence=camera_confidence: CameraProcessor(
                    confidence=confidence
                ),
                media_stream_constraints={"video": True, "audio": False},
                async_processing=True
            )

            if ctx.video_processor is not None:
                processor = ctx.video_processor
                if st.session_state.camera_processor_ref is not processor:
                    st.session_state.camera_processor_ref = processor
                    st.session_state.camera_was_playing = False
                    st.session_state.camera_completed_snapshot = None
                    st.session_state.camera_canvas_version += 1

                if ctx.state.playing:
                    st.session_state.camera_was_playing = True

                @st.fragment(run_every="1s")
                def show_camera_panel():
                    live_processor = st.session_state.get("camera_processor_ref")
                    if live_processor is None:
                        st.info("Waiting for the camera processor.")
                        return

                    if not live_processor.monitoring_active:
                        if live_processor.zone_confirmed:
                            st.markdown("#### Step 2 · Start surveillance")
                            st.success(
                                f"Monitoring area confirmed: {live_processor.region_name} · "
                                f"Coordinates: {live_processor.roi}"
                            )
                            start_col, redraw_col = st.columns(2)
                            with start_col:
                                if st.button("▶ Start Surveillance", type="primary",
                                             use_container_width=True, key="start_live_surveillance"):
                                    try:
                                        live_processor.start_monitoring()
                                        st.success("Surveillance started. Detection and automatic recording are active.")
                                    except Exception as start_error:
                                        st.error(f"Could not start surveillance: {start_error}")
                            with redraw_col:
                                if st.button("Adjust / Redraw Area", use_container_width=True,
                                             key="redraw_live_surveillance_area"):
                                    live_processor.clear_monitoring_area()
                                    st.session_state.camera_canvas_version += 1
                                    st.rerun()
                            return

                        st.markdown("#### Step 1 · Select the live monitoring area")
                        preview_frame = live_processor.get_preview_frame()
                        if preview_frame is None:
                            if ctx.state.playing and live_processor.live_metrics().get("frames_received", 0) == 0:
                                st.warning("No camera frames received yet. Check browser camera permission and whether another app is using the camera.")
                            else:
                                st.info("Waiting for camera frames. Allow camera access in your browser.")
                            return

                        frame_h, frame_w = preview_frame.shape[:2]
                        max_canvas_width, max_canvas_height = 760, 460
                        scale = min(max_canvas_width / frame_w, max_canvas_height / frame_h)
                        canvas_w = max(1, int(frame_w * scale))
                        canvas_h = max(1, int(frame_h * scale))
                        resized = cv2.resize(preview_frame, (canvas_w, canvas_h))
                        preview_image = Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
                        st.caption(
                            f"Camera resolution: {frame_w} × {frame_h}. "
                            "Draw one rectangle around the area to monitor; redraw or clear it before confirming."
                        )
                        canvas_result = st_canvas(
                            fill_color="rgba(0, 220, 130, 0.15)",
                            stroke_width=3,
                            stroke_color="#00DC82",
                            background_image=preview_image,
                            update_streamlit=True,
                            height=canvas_h,
                            width=canvas_w,
                            drawing_mode="rect",
                            key=f"live_roi_canvas_{st.session_state.camera_canvas_version}"
                        )
                        button_col, clear_col = st.columns(2)
                        with button_col:
                            if st.button("Confirm Monitoring Area", type="primary", use_container_width=True,
                                         key="confirm_live_monitoring_area"):
                                objects = (canvas_result.json_data or {}).get("objects", [])
                                rectangles = [obj for obj in objects if obj.get("type", "").lower() == "rect"]
                                if not rectangles:
                                    st.warning("Draw a rectangular monitoring area before confirming.")
                                else:
                                    rect = rectangles[-1]
                                    left = float(rect.get("left", 0))
                                    top = float(rect.get("top", 0))
                                    rw = float(rect.get("width", 0)) * float(rect.get("scaleX", 1))
                                    rh = float(rect.get("height", 0)) * float(rect.get("scaleY", 1))
                                    x1 = int(round(left * frame_w / canvas_w))
                                    y1 = int(round(top * frame_h / canvas_h))
                                    x2 = int(round((left + rw) * frame_w / canvas_w))
                                    y2 = int(round((top + rh) * frame_h / canvas_h))
                                    x1, x2 = sorted((max(0, min(frame_w - 1, x1)), max(0, min(frame_w - 1, x2))))
                                    y1, y2 = sorted((max(0, min(frame_h - 1, y1)), max(0, min(frame_h - 1, y2))))
                                    try:
                                        live_processor.activate_monitoring(
                                            (x1, y1, x2, y2), (frame_w, frame_h),
                                            st.session_state.region_name
                                        )
                                        st.success(f"Monitoring area confirmed at camera resolution {frame_w} × {frame_h}.")
                                        st.rerun()
                                    except Exception as confirm_error:
                                        st.error(f"Could not confirm monitoring area: {confirm_error}")
                        with clear_col:
                            if st.button("Clear / Redraw Rectangle", use_container_width=True,
                                         key="clear_live_monitoring_area"):
                                st.session_state.camera_canvas_version += 1
                                st.rerun()
                        st.caption("Surveillance has not started yet. Confirm the rectangle, then press Start Surveillance.")
                        return

                    live = live_processor.live_metrics()
                    st.markdown("#### Step 2 · Live occupancy")
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Total people detected", live["latest_count"])
                    m2.metric("People inside area", live["latest_inside_count"])
                    m3.metric("People outside area", live["latest_outside_count"])
                    m4.metric("Maximum zone occupancy", live["max_inside_count"])
                    st.caption(
                        f"Confirmed rectangle (x1, y1, x2, y2): {live_processor.roi} · "
                        f"Camera: {live_processor.frame_size[0]} × {live_processor.frame_size[1]}"
                    )
                    if live.get("error"):
                        st.warning("Camera/recording status: " + str(live["error"]))
                    if live.get("frames_received", 0) == 0 and ctx.state.playing:
                        st.info("Camera stream is active but no frames have reached the processor. Check browser camera permission and WebRTC.")
                    elapsed = live.get("segment_elapsed", 0)
                    limit = live.get("segment_seconds", 300)
                    remaining = max(0, limit - elapsed)
                    st.progress(min(1.0, elapsed / max(1, limit)))
                    st.caption(
                        f"Current segment: {live.get('segment_number', 0):03d} · "
                        f"{elapsed // 60:02d}:{elapsed % 60:02d} elapsed · "
                        f"{remaining // 60:02d}:{remaining % 60:02d} until automatic save · "
                        f"{live.get('finalized_segments', 0)} saved segment(s) · "
                        f"{live.get('pending_segments', 0)} segment(s) finalizing in background."
                    )

                show_camera_panel()

                if st.session_state.camera_was_playing and not ctx.state.playing:
                    try:
                        processor.finalize()
                        processor.wait_for_finalizers(timeout=120)
                        st.session_state.camera_completed_snapshot = processor.snapshot()
                    except Exception as finalize_error:
                        st.error("Could not finalize the last CCTV segment: " + str(finalize_error))
                    st.session_state.camera_was_playing = False
                    st.session_state.camera_processor_ref = None
                    # A subsequent start gets a fresh processor and must select a new zone.
                    st.session_state.camera_stream_version += 1
                    st.session_state.camera_canvas_version += 1
                    st.rerun()

                if not ctx.state.playing:
                    final_snapshot = st.session_state.get("camera_completed_snapshot")
                    if final_snapshot:
                        st.success(
                            f"Surveillance stopped. {final_snapshot.get('finalized_segments', 0)} "
                            f"segment(s) saved automatically."
                        )
                        if final_snapshot.get("pending_segments", 0):
                            st.info("Some segment files are still finalizing. They will appear in Analysis History when ready.")
                        if final_snapshot.get("segment_paths"):
                            st.caption("Saved segment folders:")
                            for folder in final_snapshot["segment_paths"]:
                                st.code(str(folder), language=None)
            else:
                # Some WebRTC versions clear ctx.video_processor immediately after
                # stopping. Keep the last processor reference so its partial segment
                # is still finalized in that case.
                stopped_processor = st.session_state.get("camera_processor_ref")
                if stopped_processor is not None and st.session_state.camera_was_playing and not ctx.state.playing:
                    try:
                        stopped_processor.finalize()
                        stopped_processor.wait_for_finalizers(timeout=120)
                        st.session_state.camera_completed_snapshot = stopped_processor.snapshot()
                    except Exception as finalize_error:
                        st.error("Could not finalize the last CCTV segment: " + str(finalize_error))
                    st.session_state.camera_was_playing = False
                    st.session_state.camera_processor_ref = None
                    st.session_state.camera_stream_version += 1
                    st.session_state.camera_canvas_version += 1
                    st.rerun()
                st.caption("Start the camera preview above. Detection and recording remain inactive until you confirm a monitoring rectangle.")
                final_snapshot = st.session_state.get("camera_completed_snapshot")
                if final_snapshot:
                    st.success(
                        f"Surveillance stopped. {final_snapshot.get('finalized_segments', 0)} "
                        f"segment(s) saved automatically."
                    )
                    if final_snapshot.get("pending_segments", 0):
                        st.info("Some segment files are still finalizing. They will appear in Analysis History when ready.")

# ============================================================
# 10. ANALYSIS HISTORY
# ============================================================

elif page == "Analysis History":
    st.markdown("## Analysis History")
    st.caption("Browse analyses saved on this computer. These remain available after restarting Streamlit.")

    saved_folders = get_analysis_folders()

    if not saved_folders:
        st.info("No saved analyses found. Complete a video analysis to create your first history record.")
    else:
        history_rows = []

        for folder in saved_folders:
            try:
                info = load_analysis_info(folder)
                metrics = info.get("metrics", {})
                history_rows.append({
                    "Date": info.get("created_at", "Unknown"),
                    "Type": info.get("analysis_type", "Recorded video"),
                    "Video": info.get("video", info.get("source_video_filename", "Unknown")),
                    "Peak occupancy": metrics.get("peak", 0),
                    "Frames analysed": metrics.get("frames", 0),
                    "Analysis ID": info.get("analysis_id", folder.name)
                })
            except Exception:
                continue

        if history_rows:
            st.dataframe(
                pd.DataFrame(history_rows),
                use_container_width=True,
                hide_index=True
            )

        st.markdown("### Open a previous analysis")

        selected_folder_name = st.selectbox(
            "Select an analysis",
            options=[folder.name for folder in saved_folders],
            format_func=lambda name: format_analysis_label(
                OUTPUT_DIR / name
            )
        )

        selected_folder = OUTPUT_DIR / selected_folder_name


        try:
            info = load_analysis_info(selected_folder)
            metrics = info.get("metrics", {})
            analysis_type = info.get("analysis_type", "Recorded video")
            st.markdown(f"#### {info.get('video', 'Video analysis')}")
            st.caption(
                f"Analysis ID: {info.get('analysis_id', selected_folder.name)}"
                f" · Type: {analysis_type}"
                f" · Created: {info.get('analysis_datetime') or info.get('created_at', 'Unknown')}"
            )
            st.write("**Monitoring area:** " + str(
                info.get("monitoring_area_name") or
                info.get("monitoring_area", {}).get("name") or "Not recorded"
            ))
            area_info = info.get("monitoring_area") or {}
            if area_info:
                coords = (
                    area_info.get("coordinates") or
                    [area_info.get("x1"), area_info.get("y1"),
                     area_info.get("x2"), area_info.get("y2")]
                )
                st.caption(
                    f"Shape: {area_info.get('shape', 'rectangle')} · "
                    f"Coordinates (x1, y1, x2, y2): {coords} · "
                    f"Camera resolution: {area_info.get('frame_width', info.get('camera_frame_width', 'unknown'))} × "
                    f"{area_info.get('frame_height', info.get('camera_frame_height', 'unknown'))}"
                )
                zone_col1, zone_col2, zone_col3 = st.columns(3)
                zone_col1.metric("People inside (saved snapshot)", area_info.get("people_inside", info.get("people_inside", 0)))
                zone_col2.metric("People outside (saved snapshot)", area_info.get("people_outside", info.get("people_outside", 0)))
                zone_col3.metric("Maximum zone occupancy", area_info.get("maximum_occupancy_inside", info.get("maximum_occupancy_inside", metrics.get("peak", 0))))
            else:
                st.caption("Monitoring-zone coordinates were not recorded in this older analysis.")
            h1, h2, h3, h4 = st.columns(4)
            h1.metric("Peak occupancy", metrics.get("peak", info.get("peak_occupancy", 0)))
            h2.metric("Average occupancy", metrics.get("average", info.get("average_occupancy", 0)))
            h3.metric("Frames analysed", metrics.get("frames", info.get("total_frames_analysed", 0)))
            h4.metric("In-area detections", metrics.get("detections", info.get("total_in_area_detections", 0)))

            source_path = resolve_history_video_path(selected_folder, info, "source")
            processed_path = resolve_history_video_path(selected_folder, info, "processed")
            json_path = selected_folder / "detection_results.json"
            csv_path = selected_folder / "activity_log.csv"

            st.markdown("### Video recordings")
            preview_col1, preview_col2 = st.columns(2)
            with preview_col1:
                st.markdown("#### Original video")
                if source_path is not None and source_path.exists() and source_path.is_file():
                    st.video(str(source_path))
                    video_download_button("Download original video", source_path,
                                          "source_video" + source_path.suffix, "history_source_video")
                else:
                    st.info("Original video is unavailable for this analysis (it may be an older session).")
            with preview_col2:
                st.markdown("#### Processed video")
                if processed_path is not None and processed_path.exists() and processed_path.is_file() and processed_path.stat().st_size > 0:
                    st.video(str(processed_path))
                    video_download_button("Download processed video", processed_path,
                                          "processed_video" + processed_path.suffix, "history_processed_video")
                else:
                    st.info("Processed video is unavailable for this analysis.")

            download_col1, download_col2 = st.columns(2)
            if json_path.exists():
                download_col1.download_button(
                    "Download JSON", data=json_path.read_bytes(),
                    file_name=f"{selected_folder.name}_results.json",
                    mime="application/json", use_container_width=True
                )
                with st.expander("View detection results (JSON)"):
                    with open(json_path, "r", encoding="utf-8") as json_file:
                        st.json(json.load(json_file))
            else:
                download_col1.info("JSON file unavailable.")
            with st.expander("View analysis information (analysis_info.json)"):
                st.json(info)
            if csv_path.exists():
                download_col2.download_button(
                    "Download CSV", data=csv_path.read_bytes(),
                    file_name=f"{selected_folder.name}_activity.csv",
                    mime="text/csv", use_container_width=True
                )
                history_df = pd.read_csv(csv_path)
                st.markdown("### Activity records")
                st.dataframe(history_df, use_container_width=True, hide_index=True)
            else:
                download_col2.info("CSV file unavailable.")

        except Exception as error:
            st.error(f"Could not open this saved analysis: {error}")


# ============================================================
# 11. REPORTS AND ANALYTICS
# ============================================================

elif page == "Reports & Analytics":
    st.markdown("## Reports & Analytics")
    st.caption("Review occupancy patterns for a selected saved analysis.")

    saved_folders = get_analysis_folders()

    if not saved_folders:
        st.info("No saved analyses available. Run a video analysis first.")
    else:
        selected_folder_name = st.selectbox(
            "Choose an analysis for reporting",
            options=[folder.name for folder in saved_folders],
            format_func=lambda name: format_analysis_label(
                OUTPUT_DIR / name
            ),
            key="report_analysis_selector"
        )

        selected_folder = OUTPUT_DIR / selected_folder_name
        csv_path = selected_folder / "activity_log.csv"
        json_path = selected_folder / "detection_results.json"

        try:
            info = load_analysis_info(selected_folder)
            metrics = info.get("metrics", {})

            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Peak occupancy", metrics.get("peak", 0))
            r2.metric("Average occupancy", metrics.get("average", 0))
            r3.metric("Frames analysed", metrics.get("frames", 0))
            r4.metric("In-area detections", metrics.get("detections", 0))

            st.markdown("### Occupancy over video time")

            if csv_path.exists():
                activity_df = pd.read_csv(csv_path)

                time_column = "Video Time (seconds)" if "Video Time (seconds)" in activity_df.columns else "Timestamp"
                occupancy_column = (
                    "People Inside Area" if "People Inside Area" in activity_df.columns
                    else "People Inside Monitoring Area"
                )
                chart_data = activity_df.set_index(time_column)[[occupancy_column]]

                st.line_chart(
                    chart_data,
                    use_container_width=True
                )

                st.markdown("### Activity data")
                st.dataframe(
                    activity_df,
                    use_container_width=True,
                    hide_index=True
                )

                with open(csv_path, "rb") as file:
                    st.download_button(
                        "Download activity report (CSV)",
                        data=file.read(),
                        file_name=f"{selected_folder.name}_activity.csv",
                        mime="text/csv"
                    )

            if json_path.exists():
                with open(json_path, "rb") as file:
                    st.download_button(
                        "Download detection results (JSON)",
                        data=file.read(),
                        file_name=f"{selected_folder.name}_results.json",
                        mime="application/json"
                    )

        except Exception as error:
            st.error(f"Could not generate this report: {error}")


# ============================================================
# 12. SETTINGS
# ============================================================

elif page == "Settings":
    st.markdown("## Settings")
    st.caption("Configure detection behaviour and output preferences.")

    st.markdown("### Monitoring configuration")

    st.session_state.region_name = st.text_input(
        "Monitoring area name",
        value=st.session_state.region_name
    )

    st.session_state.confidence = st.slider(
        "Detection confidence threshold",
        min_value=0.10,
        max_value=0.90,
        value=float(st.session_state.confidence),
        step=0.05,
        help="Lower values may detect more people but can also increase false detections."
    )

    st.session_state.frame_skip = st.select_slider(
        "Frame sampling interval",
        options=[1, 2, 3, 5, 8, 10],
        value=int(st.session_state.frame_skip),
        help="1 analyses every frame. Higher values skip more frames and run faster."
    )

    st.markdown("### Output preferences")

    st.session_state.generate_processed_video = st.toggle(
        "Generate annotated processed video (required)",
        value=True,
        disabled=True,
        help="Both original and annotated videos are saved for each recorded-video analysis."
    )

    st.info(
        "JSON and CSV files are always saved. Recorded and live sessions save original and processed videos when recording/finalization succeeds."
    )

    st.markdown("### Model information")

    model_col1, model_col2 = st.columns(2)

    with model_col1:
        st.write("**Detection model**")
        st.write("EfficientDet Lite0")

    with model_col2:
        st.write("**Detection category**")
        st.write("Person")

    if MODEL_PATH.exists():
        st.success(f"Model file found: {MODEL_PATH.name}")
    else:
        st.error(f"Model file missing: {MODEL_PATH}")

    st.markdown("### Video source")

    if DEFAULT_VIDEO.exists():
        st.success(f"Default video found: {DEFAULT_VIDEO.name}")
    else:
        st.warning("Default video not found. You can upload a video in Live Monitoring.")

    st.markdown("### Storage")

    saved_count = len(get_analysis_folders())
    st.metric("Saved analysis runs", saved_count)
    st.caption(f"Analysis outputs are stored locally in: {OUTPUT_DIR}")

    st.warning(
        "Changing confidence or frame sampling affects new analyses only. "
        "Previously saved analysis results are not changed."
    )

    st.caption(
        "Recorded video analysis and live webcam detection are supported. "
        "Persistent person tracking is not enabled, so counts are per-frame detections."
    )
