"""Geometry checks with hand-placed landmarks: no camera or model needed."""
from types import SimpleNamespace as NS

import pytest

from analyzer.vision import measure_frame

SHAPE = (480, 640, 3)


def person(**moved):
    pts = {0: (320, 100), 7: (350, 105), 8: (290, 105), 11: (400, 200), 12: (240, 200),
           13: (420, 300), 14: (220, 300), 15: (420, 400), 16: (220, 400)}
    pts.update({int(k[1:]): v for k, v in moved.items()})
    marks = [NS(x=0, y=0, z=0, visibility=0.0) for _ in range(33)]
    for i, (x, y) in pts.items():
        marks[i] = NS(x=x / 640, y=y / 480, z=0, visibility=0.95)
    return NS(pose_landmarks=[marks])


def hand_at(wrist, knuckle):
    marks = [NS(x=wrist[0] / 640, y=wrist[1] / 480, z=0) for _ in range(21)]
    marks[9] = NS(x=knuckle[0] / 640, y=knuckle[1] / 480, z=0)
    return NS(hand_landmarks=[marks], hand_world_landmarks=[[NS(x=i * .01, y=0, z=0) for i in range(21)]])


NO_HANDS = NS(hand_landmarks=[], hand_world_landmarks=[])


def test_level_shoulders():
    assert measure_frame(person(), NO_HANDS, SHAPE)["shoulder_tilt"] == pytest.approx(0)


def test_raised_shoulder_is_measured():
    assert measure_frame(person(p11=(400, 160)), NO_HANDS, SHAPE)["shoulder_tilt"] == pytest.approx(14, abs=1)


def test_invented_body_is_ignored():
    # What the pose model produced for a photo of two hands: "shoulders" stacked vertically.
    assert measure_frame(person(p11=(320, 400), p12=(310, 180)), NO_HANDS, SHAPE) == {}


def test_wrist_angle_and_side():
    straight = measure_frame(person(), hand_at((420, 400), (420, 440)), SHAPE)
    bent = measure_frame(person(), hand_at((420, 400), (460, 400)), SHAPE)
    assert straight["wrist_left"] == pytest.approx(0, abs=1)
    assert bent["wrist_left"] == pytest.approx(90, abs=1)
