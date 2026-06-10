"""
Eye-based rPPG Heart Rate Monitor (FIXED VERSION)
"""

import cv2
import numpy as np
import collections
import time

from webcam_capture import WebcamCapture
from eye_detector import EyeDetector
from chrom_rppg import CHROMExtractor
from bpm_estimator import BPMEstimator
from dashboard import Dashboard

# ─────────────────────────────────────────────
CAMERA_INDEX = 0
BUFFER_SECONDS = 20
MIN_BPM_SECONDS = 5
MIN_SIGNAL_VARIANCE = 1e-5
MAX_MISSING_FRAMES = 15
WINDOW_NAME = "rPPG Heart Rate Monitor"
# ─────────────────────────────────────────────


def get_eye_roi(frame, eye_pts):
    if eye_pts is None or len(eye_pts) == 0:
        return None

    x1 = max(0, int(eye_pts[:, 0].min()) - 4)
    y1 = max(0, int(eye_pts[:, 1].min()) - 4)
    x2 = min(frame.shape[1], int(eye_pts[:, 0].max()) + 4)
    y2 = min(frame.shape[0], int(eye_pts[:, 1].max()) + 4)

    if x2 <= x1 or y2 <= y1:
        return None

    return frame[y1:y2, x1:x2]


def reset_all(chrom, signal_buf):
    chrom.clear()
    signal_buf.clear()


def main():

    cam = WebcamCapture(CAMERA_INDEX)
    detector = EyeDetector()
    chrom = CHROMExtractor()
    estimator = BPMEstimator(fs=cam.fps or 30.0)
    dash = Dashboard()

    fps = float(cam.fps) if cam.fps else 30.0
    buf_size = int(BUFFER_SECONDS * fps)

    signal_buf = collections.deque(maxlen=buf_size)

    bpm = 0.0
    freq = 0.0
    fft_freqs = np.array([])
    fft_power = np.array([])

    status = "Warming up..."
    missing_frames = 0
    last_estimate = time.time()

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 1280, 720)

    print("[INFO] rPPG started")

    while True:

        ok, frame = cam.read()
        if not ok or frame is None:
            continue

        # ── DETECTION ─────────────────────────────
        all_pts, left_pts, right_pts = detector.detect(frame)

        face_found = all_pts is not None
        eyes_open = left_pts is not None and right_pts is not None

        # ── HANDLE EYES ───────────────────────────
        if not eyes_open:
            missing_frames += 1

            if missing_frames >= MAX_MISSING_FRAMES:
                reset_all(chrom, signal_buf)
                bpm, freq = 0.0, 0.0

            status = "No eyes detected"
        else:
            missing_frames = 0

            left_roi = get_eye_roi(frame, left_pts)
            right_roi = get_eye_roi(frame, right_pts)

            means = []

            for roi in [left_roi, right_roi]:
                if roi is not None and roi.size > 0:
                    means.append(roi.mean(axis=(0, 1)))

            if means:
                mean_bgr = np.mean(means, axis=0)

                pixel = np.array([[[mean_bgr[0], mean_bgr[1], mean_bgr[2]]]],
                                  dtype=np.uint8)

                chrom.update(pixel)

            status = "Eyes detected"

        # ── SIGNAL BUFFER ─────────────────────────
        raw_signal = chrom.get_signal()

        if raw_signal is not None and len(raw_signal) > 0:
            signal_buf.clear()
            for v in raw_signal[-buf_size:]:
                signal_buf.append(float(v))

        # ── BPM UPDATE ────────────────────────────
        now = time.time()

        if now - last_estimate >= 1.0:
            last_estimate = now

            sig = np.array(signal_buf)

            if eyes_open and len(sig) > int(MIN_BPM_SECONDS * fps):

                if np.var(sig) > MIN_SIGNAL_VARIANCE:
                    bpm = estimator.estimate(sig)
                    freq = estimator.freq

                    status = f"BPM: {bpm:.1f}"
                else:
                    bpm, freq = 0.0, 0.0
                    status = "Low signal quality"
            else:
                bpm, freq = 0.0, 0.0

        # ── RENDER ───────────────────────────────
        canvas = dash.render(
            cam_frame=frame,
            left_eye_pts=left_pts,
            right_eye_pts=right_pts,
            signal_buf=list(signal_buf),
            fft_freqs=fft_freqs,
            fft_power=fft_power,
            bpm=bpm,
            freq=freq,
            buffer_pct=len(signal_buf) / buf_size,
            status=status,
            eyes_open=eyes_open,
            left_ear=detector.left_ear,
            right_ear=detector.right_ear,
        )

        cv2.imshow(WINDOW_NAME, canvas)

        key = cv2.waitKey(1) & 0xFF

        if key in [ord('q'), 27]:
            break

        if key == ord('r'):
            reset_all(chrom, signal_buf)
            bpm, freq = 0.0, 0.0
            print("[INFO] Reset done")

    cam.release()
    detector.close()
    cv2.destroyAllWindows()
    print("[INFO] Closed")


if __name__ == "__main__":
    main()