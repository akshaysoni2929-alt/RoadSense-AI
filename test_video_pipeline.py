"""Tests for upload staging, frame iteration, timestamps, and WebM output."""

from io import BytesIO
import os
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from video_pipeline import (
    VideoProcessingError,
    process_video_file,
    stage_uploaded_video,
    uploaded_file_digest,
    validate_video_file,
)


class MemoryUpload(BytesIO):
    def __init__(self, name, data):
        super().__init__(data)
        self.name = name
        self.size = len(data)


class VideoPipelineTests(unittest.TestCase):
    def test_upload_is_staged_in_chunks_and_hashed(self):
        data = b"video data" * 400_000
        upload = MemoryUpload("road.mp4", data)
        staged = stage_uploaded_video(upload)
        try:
            self.assertEqual(staged.size_bytes, len(data))
            self.assertEqual(uploaded_file_digest(upload), staged.digest)
            self.assertGreater(os.path.getsize(staged.path), 0)
            self.assertEqual(upload.tell(), 0)
        finally:
            os.remove(staged.path)

    def test_switching_video_changes_the_content_id(self):
        first = MemoryUpload("road.mp4", b"first video bytes")
        second = MemoryUpload("road.mp4", b"second video bytes")
        self.assertNotEqual(
            uploaded_file_digest(first), uploaded_file_digest(second)
        )

    def test_unsupported_extension_and_oversize_are_rejected(self):
        with self.assertRaises(VideoProcessingError):
            stage_uploaded_video(MemoryUpload("road.txt", b"not video"))
        with self.assertRaises(VideoProcessingError):
            stage_uploaded_video(
                MemoryUpload("road.mp4", b"12345"), max_bytes=4
            )

    def test_video_is_decoded_in_order_and_written_with_frame_timestamps(self):
        with tempfile.TemporaryDirectory(
            prefix="roadsense_test_", dir=Path(__file__).resolve().parent
        ) as folder:
            source = os.path.join(folder, "source.mp4")
            output = os.path.join(folder, "annotated.webm")
            writer = cv2.VideoWriter(
                source,
                cv2.VideoWriter_fourcc(*"mp4v"),
                10.0,
                (96, 64),
            )
            self.assertTrue(writer.isOpened(), "OpenCV MP4 encoder is unavailable")
            for index in range(4):
                frame = np.full((64, 96, 3), index * 40, dtype=np.uint8)
                writer.write(frame)
            writer.release()

            calls = []

            def process_frame(frame, _model):
                index = len(calls)
                calls.append(index)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                events = (
                    [{"label": "CAR", "dist": 12.0, "distance_type": "estimated"}]
                    if index == 2 else []
                )
                return rgb, ("car" if events else None), events

            report = process_video_file(
                source,
                output,
                model=object(),
                frame_processor=process_frame,
            )
            self.assertEqual(report.processed_frames, 4)
            self.assertFalse(report.fps_was_estimated)
            self.assertEqual(report.detections[0]["timestamp_ms"], 200)
            self.assertEqual(report.detections[0]["frame_index"], 2)
            self.assertEqual(validate_video_file(output)["frame_count"], 4)

    def test_unreadable_video_fails_before_model_use(self):
        with tempfile.TemporaryDirectory(
            prefix="roadsense_test_", dir=Path(__file__).resolve().parent
        ) as folder:
            path = os.path.join(folder, "broken.mp4")
            with open(path, "wb") as output:
                output.write(b"not a video")
            with self.assertRaises(VideoProcessingError):
                validate_video_file(path)


if __name__ == "__main__":
    unittest.main()