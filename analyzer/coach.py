"""Choose courses, fill them with the player's own numbers, and build a week of practice."""
import json
from pathlib import Path

import numpy as np

from .audio import NAMES
from .media import SR
from .report import SKILLS, clock

COURSES = json.loads((Path(__file__).parent.parent / "data" / "courses.json").read_text("utf-8"))


def _level(score, previous):
    level = 0 if score < 45 else 1 if score < 70 else 2
    # Stuck on the same score: try the next approach instead of the same lesson again.
    if previous is not None and level < 2 and abs(score - previous) < 4:
        level += 1
    return level


def build_plan(report, minutes=20, previous=None):
    """previous is the last session's {skill: score} for this instrument."""
    previous = previous or {}
    chosen = [f.skill for f in report.findings[:3]]
    if not chosen:  # everything scored well: stretch the lowest scores
        chosen = sorted(report.scores, key=report.scores.get)[:2]
    moments = {f.skill: f.moments for f in report.findings}
    bpm = report.bpm or 80
    courses = []
    for skill in chosen:
        course, score = COURSES[skill], report.scores[skill]
        level = _level(score, previous.get(skill))
        values = {
            "slow": round(bpm * (0.6 if score < 45 else 0.75)), "bpm": round(bpm),
            "half": max(30, round(bpm / 2)),
            "key": report.key or "C major",
            "note": report.focus_note or (report.key or "A").split()[0],
            "spots": " and ".join(clock(m) for m in moments.get(skill, [])[:2])
                     or "the hardest bars",
        }
        lessons = []
        for lesson in course["lessons"]:
            steps = lesson["steps"].get(report.instrument.family, lesson["steps"]["any"])
            lessons.append({"title": lesson["title"], "steps": [s.format(**values) for s in steps]})
        courses.append({"skill": skill, "title": course["title"], "goal": course["goal"],
                        "score": score, "start": level, "lessons": lessons, "slow": values["slow"],
                        "note": values["note"]})
    return {"minutes": int(minutes), "courses": courses, "days": _week(courses, int(minutes))}


def _week(courses, minutes):
    warm = max(2, round(minutes * 0.15))
    music = max(3, round(minutes * 0.25))
    focus = minutes - warm - music
    days = []
    for d in range(6):
        main = courses[d % len(courses)]
        side = courses[(d + 1) % len(courses)] if len(courses) > 1 else None
        blocks = [(warm, "Warm up", "Easy, slow playing. Breathe and drop your shoulders.")]
        for course, share in ((main, 0.6 if side else 1), (side, 0.4)):
            if course:
                lesson = course["lessons"][min(2, course["start"] + d // 3)]
                blocks.append((round(focus * share), course["title"], lesson["title"]))
        blocks.append((music, "Your piece", "Use today's idea in real music, and enjoy it."))
        days.append({"day": f"Day {d + 1}", "blocks": blocks})
    days.append({"day": "Day 7", "blocks": [
        (warm, "Warm up", "Same as day 1."),
        (max(3, minutes // 2), "Film it again", "Same piece, same camera spot, then upload it here to "
                                                "see what changed.")]})
    return days


def next_history(history, report, when):
    entry = {"date": when, "instrument": report.instrument.name, "scores": report.scores}
    return [*(history or []), entry][-40:]


def last_scores(history, instrument):
    return next((h["scores"] for h in reversed(history or []) if h["instrument"] == instrument), None)


# ---------- practice sounds ----------

def click_track(bpm, beats_per_bar=4, seconds=60):
    y = np.zeros(int(SR * seconds), np.float32)
    t = np.arange(int(SR * 0.04)) / SR
    for i in range(int(seconds * bpm / 60)):
        at = int(i * 60 / bpm * SR)
        hz = 1600 if i % beats_per_bar == 0 else 1000
        hit = 0.6 * np.sin(2 * np.pi * hz * t) * np.exp(-t * 110)
        y[at:at + len(hit)] += hit[:len(y) - at]
    return SR, (y * 32767).astype(np.int16)


def drone(name, octave=3, seconds=60):
    hz = 440 * 2 ** ((NAMES.index(name) + 12 * (octave + 1) - 69) / 12)
    t = np.arange(int(SR * seconds)) / SR
    y = sum(np.sin(2 * np.pi * hz * k * t) / k ** 1.5 for k in range(1, 7))
    fade = np.minimum(1, np.minimum(t, t[::-1]) / 0.5)
    y = 0.35 * y / np.abs(y).max() * fade
    return SR, (y * 32767).astype(np.int16)
