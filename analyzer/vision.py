"""Watching: posture, wrists and fingers from MediaPipe pose and hand landmarks.

Angles are read from a single camera, so they are approximate. Each check only
reports when the body part was clearly visible, and says how often it was.
"""
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .media import MAX_SECONDS

MODELS = Path(__file__).parent / "models"
SAMPLE_FPS = 5
_FINGERS = [(5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)]
_HAND_LINES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 9), (9, 13), (13, 17), (0, 17)] + [
    (f[i], f[i + 1]) for f in _FINGERS for i in range(3)]
_POSE_LINES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24)]


@dataclass
class Series:
    times: list = field(default_factory=list)
    values: list = field(default_factory=list)

    def add(self, t, v):
        self.times.append(t)
        self.values.append(float(v))

    def arrays(self):
        return np.array(self.times), np.array(self.values)


@dataclass
class Watching:
    frames: int
    series: dict  # name -> Series


def _angle(a, b):
    cos = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def _detectors(video):
    from mediapipe.tasks.python import BaseOptions, vision
    mode = vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE

    def base(name):
        return BaseOptions(model_asset_path=str(MODELS / name))
    return (
        vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=base("pose_landmarker_lite.task"), running_mode=mode)),
        vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=base("hand_landmarker.task"), running_mode=mode, num_hands=2)),
    )


def _shrink(frame):
    scale = 640 / max(frame.shape[:2])
    return cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame


def _image(frame):
    import mediapipe as mp
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def _points(landmarks, shape):
    return np.array([(p.x * shape[1], p.y * shape[0]) for p in landmarks])


def _believable(body, seen, shape):
    """Shown only hands, the pose model still guesses a body. Reject those guesses."""
    core = body[[0, 11, 12]]  # nose and shoulders
    inside = np.all((core >= 0) & (core < [shape[1], shape[0]]))
    dx, dy = np.abs(body[11] - body[12])
    upright = body[0, 1] < min(body[11, 1], body[12, 1]) and dy < max(dx, 0.1 * shape[0])
    torso = np.linalg.norm(body[[11, 12]].mean(0) - body[[23, 24]].mean(0))
    big_enough = max(np.hypot(dx, dy), torso) > 0.15 * min(shape[:2])
    return bool(inside and upright and big_enough and seen[[0, 11, 12]].min() > 0.6)


def measure_frame(pose, hands, shape):
    """Landmarks for one frame to named measurements in degrees or ratios."""
    out = {}
    body = seen = None
    if pose.pose_landmarks:
        body = _points(pose.pose_landmarks[0], shape)
        seen = np.array([p.visibility or 0 for p in pose.pose_landmarks[0]])
        if not _believable(body, seen, shape):
            body = None
    if body is not None:
        width = np.linalg.norm(body[11] - body[12])
        # Side-on, the shoulder line says nothing about how level the shoulders are.
        if min(seen[11], seen[12]) > 0.7 and width > 0.12 * shape[1]:
            dx, dy = np.abs(body[11] - body[12])
            out["shoulder_tilt"] = np.degrees(np.arctan2(dy, dx))
            if min(seen[7], seen[8]) > 0.6:
                out["neck_room"] = (body[[11, 12], 1].mean() - body[[7, 8], 1].mean()) / width
    for landmarks, world in zip(hands.hand_landmarks, hands.hand_world_landmarks):
        hand = _points(landmarks, shape)
        side = None
        if body is not None:
            reach = {"left": 15, "right": 16}
            side = min(reach, key=lambda s: np.linalg.norm(body[reach[s]] - hand[0]))
            size = np.linalg.norm(hand[9] - hand[0])
            wrist, elbow = body[reach[side]], body[reach[side] - 2]
            forearm = hand[0] - elbow
            if (np.linalg.norm(wrist - hand[0]) < size and seen[reach[side] - 2] > 0.6
                    and np.linalg.norm(forearm) > 1.2 * size):
                out[f"wrist_{side}"] = _angle(forearm, hand[9] - hand[0])
            elif np.linalg.norm(wrist - hand[0]) >= 2 * size:
                side = None
        xyz = np.array([(p.x, p.y, p.z) for p in world])
        bend = np.mean([_angle(xyz[b] - xyz[a], xyz[c] - xyz[b]) for a, b, c, _ in _FINGERS])
        side = side or ("image left" if hand[0, 0] < shape[1] / 2 else "image right")
        out[f"finger_bend_{side}"] = bend
    return out


def watch(path, progress=lambda fraction: None):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if 1 < fps < 240 else 30.0
    total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    total = min(total, fps * MAX_SECONDS) if total > 0 else fps * MAX_SECONDS
    series, frames = defaultdict(Series), 0
    pose_model, hand_model = _detectors(video=True)
    next_t, index, last_ms = 0.0, 0, -1
    try:
        while cap.grab():
            stamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            t = stamp if stamp > 0 else index / fps  # phone video often has uneven frame times
            index += 1
            if t > MAX_SECONDS:
                break
            if t < next_t:
                continue
            next_t = t + 1 / SAMPLE_FPS
            ok, frame = cap.retrieve()
            ms = int(t * 1000)
            if not ok or ms <= last_ms:
                continue
            last_ms = ms
            frame = _shrink(frame)
            image = _image(frame)
            pose = pose_model.detect_for_video(image, ms)
            hands = hand_model.detect_for_video(image, ms)
            frames += 1
            for name, value in measure_frame(pose, hands, frame.shape).items():
                series[name].add(t, value)
            if frames % 10 == 0:
                progress(min(1.0, index / total))
    finally:
        cap.release()
        pose_model.close()
        hand_model.close()
    return Watching(frames, dict(series))


def snapshots(path, times):
    """RGB stills with the detected skeleton drawn on, one per requested time."""
    if not times:
        return []
    out = []
    cap = cv2.VideoCapture(path)
    pose_model, hand_model = _detectors(video=False)
    try:
        for t in times:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, frame = cap.read()
            if not ok:
                out.append(None)
                continue
            frame = _shrink(frame)
            image = _image(frame)
            sets = [(p, _POSE_LINES) for p in pose_model.detect(image).pose_landmarks
                    if _believable(_points(p, frame.shape), np.array([q.visibility or 0 for q in p]),
                                   frame.shape)]
            sets += [(h, _HAND_LINES) for h in hand_model.detect(image).hand_landmarks]
            for landmarks, lines in sets:
                pts = _points(landmarks, frame.shape).astype(int)
                for a, b in lines:
                    cv2.line(frame, tuple(map(int, pts[a])), tuple(map(int, pts[b])),
                             (255, 255, 255), 4, cv2.LINE_AA)
                    cv2.line(frame, tuple(map(int, pts[a])), tuple(map(int, pts[b])),
                             (224, 125, 37), 2, cv2.LINE_AA)
            out.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
        pose_model.close()
        hand_model.close()
    return out
