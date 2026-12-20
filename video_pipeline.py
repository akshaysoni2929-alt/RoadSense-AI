"""Bounded upload staging and backend video decode/inference/output helpers."""

from __future__ import annotations

import hashlib
import math
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2


SUPPORTED_VIDEO_EXTENSIONS = frozenset({".mp4", ".avi", ".mov", ".mkv"})
MAX_VIDEO_SIZE_BYTES = 200 * 1024 * 1024
DEFAULT_VIDEO_FPS = 25.0
MAX_REASONABLE_FPS = 240.0
COPY_CHUNK_BYTES = 1024 * 1024
OUTPUT_VIDEO_EXTENSION = ".webm"
OUTPUT_VIDEO_FORMAT = "video/webm"


class VideoProcessingError(RuntimeError):
    """A readable, user-facing upload/decode/encode error."""


@dataclass(frozen=True)
class StagedVideo:
    path: str
    digest: str
    size_bytes: int
    staging_seconds: float


@dataclass(frozen=True)
class VideoProcessingReport:
    output_path: str
    fps: float
    fps_was_estimated: bool
    reported_frame_count: int | None
    processed_frames: int
    frame_width: int
    frame_height: int
    inference_seconds: float
    processing_seconds: float
    detections: tuple[dict, ...]


def uploaded_file_digest(uploaded_file) -> str:
    """Hash Streamlit's in-memory upload through a view without copying it."""
    try:
        view = uploaded_file.getbuffer()
    except (AttributeError, TypeError, ValueError) as exc:
        raise VideoProcessingError("The uploaded file could not be read.") from exc

    try:
        return hashlib.sha256(view).hexdigest()
    finally:
        view.release()


def stage_uploaded_video(uploaded_file, max_bytes=MAX_VIDEO_SIZE_BYTES):
    """Copy an accepted upload to a private temporary file in bounded chunks."""
    name = str(getattr(uploaded_file, "name", ""))
    extension = Path(name).suffix.lower()
    if extension not in SUPPORTED_VIDEO_EXTENSIONS:
        raise VideoProcessingError(
            "Unsupported video format. Use MP4, AVI, MOV, or MKV."
        )

    reported_size = getattr(uploaded_file, "size", None)
    if reported_size is not None:
        try:
            reported_size = int(reported_size)
        except (TypeError, ValueError, OverflowError) as exc:
            raise VideoProcessingError("The uploaded file size is invalid.") from exc
        if reported_size <= 0:
            raise VideoProcessingError("The uploaded video is empty.")
        if reported_size > max_bytes:
            raise VideoProcessingError(
                f"Video exceeds the {max_bytes // (1024 * 1024)} MB upload limit."
            )

    started = time.perf_counter()
    digest = hashlib.sha256()
    copied = 0
    temp_path = None
    original_position = None

    try:
        original_position = uploaded_file.tell()
        uploaded_file.seek(0)
        with tempfile.NamedTemporaryFile(
            mode="wb", suffix=extension, prefix="roadsense_upload_", delete=False
        ) as target:
            temp_path = target.name
            while True:
                chunk = uploaded_file.read(COPY_CHUNK_BYTES)
                if not chunk:
                    break
                copied += len(chunk)
                if copied > max_bytes:
                    raise VideoProcessingError(
                        f"Video exceeds the {max_bytes // (1024 * 1024)} MB upload limit."
                    )
                digest.update(chunk)
                target.write(chunk)

        if copied == 0:
            raise VideoProcessingError("The uploaded video is empty.")
        if reported_size is not None and copied != reported_size:
            raise VideoProcessingError(
                "The uploaded file was incomplete. Please upload it again."
            )

        return StagedVideo(
            path=temp_path,
            digest=digest.hexdigest(),
            size_bytes=copied,
            staging_seconds=time.perf_counter() - started,
        )
    except VideoProcessingError:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
        raise
    except (OSError, ValueError, TypeError) as exc:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
        raise VideoProcessingError(
            "The upload could not be staged on the server. Check available storage and try again."
        ) from exc
    finally:
        if original_position is not None:
            try:
                uploaded_file.seek(original_position)
            except (AttributeError, OSError, ValueError):
                pass


def validate_video_file(input_path: str):
    """Fail fast on unreadable codecs/files before initializing YOLO."""
    capture = cv2.VideoCapture(input_path)
    try:
        if not capture.isOpened():
            raise VideoProcessingError(
                "Video could not be opened. Its codec may be unsupported or the file may be damaged."
            )
        read_ok, frame = capture.read()
        if not read_ok or frame is None or frame.size == 0:
            raise VideoProcessingError(
                "The video opened, but its first frame could not be decoded. Check its codec or file integrity."
            )
        height, width = frame.shape[:2]
        if width < 1 or height < 1:
            raise VideoProcessingError(
                "The first decoded video frame has invalid dimensions."
            )
        raw_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
        raw_frame_count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frame_count = (
            int(raw_frame_count)
            if math.isfinite(raw_frame_count) and raw_frame_count > 0
            else 0
        )
        return {
            "width": int(width),
            "height": int(height),
            "fps": raw_fps if math.isfinite(raw_fps) else 0.0,
            "frame_count": frame_count,
        }
    finally:
        capture.release()


def process_video_file(
    input_path: str,
    output_path: str,
    model,
    frame_processor: Callable,
    on_frame: Callable | None = None,
    on_event: Callable | None = None,
):
    """Decode, infer, timestamp, and write an annotated browser-playable WebM."""
    capture = cv2.VideoCapture(input_path)
    writer = None
    processing_started = time.perf_counter()
    inference_seconds = 0.0
    processed_frames = 0
    events = []
    output_size = None

    try:
        if not capture.isOpened():
            raise VideoProcessingError(
                "Video could not be opened. Its codec may be unsupported or the file may be damaged."
            )

        raw_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
        fps_is_valid = (
            math.isfinite(raw_fps)
            and 0.1 <= raw_fps <= MAX_REASONABLE_FPS
        )
        fps = raw_fps if fps_is_valid else DEFAULT_VIDEO_FPS

        raw_frame_count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        reported_frame_count = (
            int(raw_frame_count)
            if math.isfinite(raw_frame_count) and raw_frame_count > 0
            else None
        )

        raw_width = float(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        raw_height = float(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if (
            not math.isfinite(raw_width)
            or not math.isfinite(raw_height)
            or raw_width < 1
            or raw_height < 1
        ):
            raise VideoProcessingError(
                "Video dimensions could not be read. The file may use an unsupported codec."
            )

        while True:
            read_ok, frame = capture.read()
            if not read_ok:
                if (
                    reported_frame_count is not None
                    and processed_frames < reported_frame_count
                ):
                    raise VideoProcessingError(
                        "Video decoding stopped before its reported final frame. The file may be truncated or damaged."
                    )
                break
            if frame is None or frame.size == 0:
                if processed_frames == 0:
                    raise VideoProcessingError(
                        "The video opened, but its first frame could not be decoded."
                    )
                break

            inference_started = time.perf_counter()
            try:
                processed_rgb, close_hazard, frame_events = frame_processor(frame, model)
            finally:
                inference_seconds += time.perf_counter() - inference_started

            if processed_rgb is None or getattr(processed_rgb, "size", 0) == 0:
                raise VideoProcessingError("YOLO returned an empty processed frame.")

            height, width = processed_rgb.shape[:2]
            if writer is None:
                output_size = (int(width), int(height))
                writer = cv2.VideoWriter(
                    output_path,
                    cv2.VideoWriter_fourcc(*"VP80"),
                    fps,
                    output_size,
                )
                if not writer.isOpened():
                    raise VideoProcessingError(
                        "The server could not create a VP8/WebM output video."
                    )

            if (width, height) != output_size:
                processed_rgb = cv2.resize(processed_rgb, output_size)
            output_bgr = cv2.cvtColor(processed_rgb, cv2.COLOR_RGB2BGR)
            writer.write(output_bgr)

            frame_index = processed_frames
            timestamp_ms = round(frame_index * 1000.0 / fps)
            processed_frames += 1

            for frame_event in frame_events or ():
                event = dict(frame_event)
                event["frame_index"] = frame_index
                event["timestamp_ms"] = timestamp_ms
                events.append(event)
                if on_event:
                    on_event(event)

            if on_frame:
                on_frame(
                    processed_rgb,
                    processed_frames,
                    timestamp_ms,
                    close_hazard,
                    frame_events or (),
                    reported_frame_count,
                )

        if processed_frames == 0:
            raise VideoProcessingError(
                "The video opened, but no frames could be decoded. Check its codec or file integrity."
            )

    except VideoProcessingError:
        raise
    except Exception as exc:
        raise VideoProcessingError(
            f"Video frame processing failed ({type(exc).__name__}). Check the video and model resources."
        ) from exc
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    if not os.path.exists(output_path) or os.path.getsize(output_path) <= 0:
        raise VideoProcessingError("The annotated video output is empty.")

    # Confirm that the generated WebM can be read back before giving it to the UI.
    check = cv2.VideoCapture(output_path)
    try:
        if not check.isOpened():
            raise VideoProcessingError(
                "The annotated WebM was created but cannot be decoded for playback."
            )
        first_ok, first_frame = check.read()
        if not first_ok or first_frame is None or first_frame.size == 0:
            raise VideoProcessingError(
                "The annotated WebM was created but has no playable frames."
            )
    finally:
        check.release()

    return VideoProcessingReport(
        output_path=output_path,
        fps=fps,
        fps_was_estimated=not fps_is_valid,
        reported_frame_count=reported_frame_count,
        processed_frames=processed_frames,
        frame_width=output_size[0],
        frame_height=output_size[1],
        inference_seconds=inference_seconds,
        processing_seconds=time.perf_counter() - processing_started,
        detections=tuple(events),
    )


def remove_temp_file(path):
    """Best-effort cleanup of an application-owned temporary file."""
    if not path:
        return
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
    except OSError:
        # The operating system will eventually clean the temporary directory.
        pass