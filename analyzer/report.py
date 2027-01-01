"""Turn measurements into scores and findings a player can act on."""
import logging
from dataclasses import dataclass, field

import numpy as np

from . import audio, hf, media, reference, transcribe, vision
from .instruments import INSTRUMENTS, Instrument

log = logging.getLogger(__name__)

SKILLS = {
    "timing": "Rhythm accuracy", "tempo": "Steady tempo", "intonation": "Tuning",
    "notes": "Right notes", "evenness": "Even notes", "dynamics": "Dynamic range",
    "tone": "Steady tone", "posture": "Posture", "wrists": "Wrist position",
    "fingers": "Finger shape",
}


# How much fixing each skill tends to help the others.
_WEIGHT = {"notes": 1.25, "timing": 1.2, "intonation": 1.15, "posture": 1.1, "wrists": 1.1,
           "tempo": 1.05, "tone": 1.0, "evenness": 1.0, "fingers": 0.9, "dynamics": 0.5}


@dataclass
class Finding:
    skill: str
    title: str
    detail: str
    score: float
    moments: list = field(default_factory=list)
    sure: bool = True

    @property
    def need(self):
        """What to work on first: weak, influential, and measured with confidence."""
        return (100 - self.score) * _WEIGHT[self.skill] * (1 if self.sure else 0.75)


@dataclass
class Report:
    instrument: Instrument
    detected: str
    duration: float
    bpm: float | None
    key: str | None
    scores: dict
    findings: list  # most useful to fix first
    strengths: list
    skipped: dict  # skill -> why it was not judged
    warnings: list
    timing: object = None
    tuning: object = None
    links: list = field(default_factory=list)
    focus_note: str | None = None
    video: str | None = None
    notes: list = field(default_factory=list)


def clock(t):
    return f"{int(t) // 60}:{int(t) % 60:02d}"


def scale(value, best, worst):
    return float(np.clip(100 * (worst - value) / (worst - best), 0, 100))


def _judge_sound(y, notes, inst, target_bpm, midi_path, out):
    add, skipped, warnings = out
    times = audio.onset_times(y, notes, inst.pitched)

    timing = audio.analyse_timing(y, times, target_bpm)
    if timing is None:
        skipped["timing"] = skipped["tempo"] = (
            "I couldn't find a steady pulse. Free-time playing or very few notes does this; "
            "entering your target tempo can help.")
    else:
        err = np.abs(timing.error_ms)
        typical = float(np.percentile(err, 75))
        spots = audio.worst_moments(timing.times, err)
        near = np.concatenate([timing.error_ms[np.abs(timing.times - s) < 1] for s in spots])
        lean = float(np.mean(near)) if len(near) else 0
        habit = " Around those spots you tend to land late." if lean > 10 else (
            " Around those spots you tend to land early." if lean < -10 else "")
        add("timing", "Some notes land off the beat",
            f"A quarter of your notes land more than {typical:.0f} ms away from your own pulse "
            f"(about {timing.bpm:.0f} BPM).{habit}",
            scale(typical, *inst.timing_ms), spots, sure=not inst.sustained)
        drift = timing.drift_pct
        gap = abs(timing.bpm / target_bpm - 1) * 100 if target_bpm else 0
        way = "speed up" if drift > 0 else "slow down"
        text = (f"You {way} by about {abs(drift):.0f}% from the first third to the last "
                f"({timing.local_bpm[0]:.0f} to {timing.local_bpm[-1]:.0f} BPM).")
        if gap > 4:
            text += f" Your overall tempo was {timing.bpm:.0f} BPM against a target of {target_bpm:.0f}."
        text += " If the music asks for a tempo change, ignore this one."
        add("tempo", f"You {way} as you play", text, scale(max(abs(drift), gap), 2, 20))
        if timing.pauses:
            warnings.append("Long gaps in the playing at " + ", ".join(
                clock(a) for a, _ in timing.pauses[:4]) +
                ". If those aren't written rests, practise joining the phrases on either side.")

    if len(times) >= 10:
        db = audio.note_loudness(y, times)
        bumps = audio.loudness_bumps(db)
        uneven = float(np.percentile(np.abs(bumps), 80))
        add("evenness", "Some notes jump out or disappear",
            f"Neighbouring notes often differ by {uneven:.1f} dB or more. Written accents are fine; "
            "accidental ones make a line sound bumpy.",
            scale(uneven, 2.5, 10), audio.worst_moments(times, np.abs(bumps)))
        spread = float(np.percentile(db, 95) - np.percentile(db, 5))
        add("dynamics", "Your loud and soft are close together",
            f"Your quietest and loudest notes are {spread:.0f} dB apart. Around 15 dB gives a phrase "
            "clear shape. Phones even out volume when recording, so trust your ears too.",
            scale(-spread, -15, -4), sure=False)
    else:
        skipped["evenness"] = skipped["dynamics"] = "Too few notes to compare."

    tuning = focus = None
    if not inst.intonation:
        skipped["intonation"] = ("Your instrument has no pitched notes." if not inst.pitched else
                                 "Your instrument fixes the pitch of each note, so this isn't scored.")
    else:
        tuning = audio.analyse_tuning(y, notes, inst)
        if tuning is None:
            skipped["intonation"] = "Not enough clear single notes to judge tuning."
        else:
            off = np.array([abs(n.cents) for n in tuning.notes])
            typical = float(np.median(off))
            title, text = "Some notes are out of tune", ""
            habits = sorted(((k, c) for k, (c, _) in tuning.by_name.items() if abs(c) >= 12),
                            key=lambda kc: -abs(kc[1]))[:3]
            if habits:
                focus = habits[0][0]
                title = f"Your {focus} is {'sharp' if habits[0][1] > 0 else 'flat'}"
                text = "It happens again and again: " + ", ".join(
                    f"{k} is {abs(c):.0f} cents {'sharp' if c > 0 else 'flat'}" for k, c in habits) + ". "
            text += ("Your other notes are mostly in tune. " if habits and typical < 8 else
                     f"Your typical note is {typical:.0f} cents off. ") + "100 cents is one semitone."
            # One note that is always flat matters even when the typical note is fine.
            habit_score = scale(abs(habits[0][1]), 10, 50) if habits else 100
            add("intonation", title, text, min(scale(typical, 6, 35), habit_score),
                audio.worst_moments([n.start for n in tuning.notes], off))
            if abs(tuning.offset_cents) > 15:
                warnings.append(
                    f"Everything sits about {abs(tuning.offset_cents):.0f} cents "
                    f"{'above' if tuning.offset_cents > 0 else 'below'} A=440. "
                    "Tune before you play, unless your group tunes differently.")

    if inst.sustained:
        steady = audio.tone_steadiness(y, notes)
        if len(steady) >= 3:
            waver = float(np.median([v for _, v in steady]))
            add("tone", "Long notes waver in volume",
                f"Your held notes wobble by about {waver:.1f} dB. Even air or bow speed keeps them "
                "steady; vibrato adds a little wobble too.",
                scale(waver, 0.7, 4), audio.worst_moments(*zip(*steady)), sure=False)
        else:
            skipped["tone"] = "There weren't enough long notes to judge."

    if midi_path and inst.pitched:
        try:
            match = reference.compare(notes, midi_path)
        except Exception as e:
            log.warning("MIDI comparison failed: %s", e)
            match = None
            warnings.append("I couldn't read that MIDI file, so I didn't check your notes against it.")
        if match:
            names = ", ".join(dict.fromkeys(audio.note_name(m) for _, m in match.missed[:6]))
            add("notes", "Some notes don't match the score",
                f"I heard {match.accuracy:.0f}% of the written notes and {len(match.extra)} that "
                f"aren't in the score." + (f" Check: {names}." if names else "") +
                " The transcription can mishear dense chords.",
                scale(-match.accuracy, -97, -60),
                audio.worst_moments([t for t, _ in match.missed + match.extra],
                                    np.ones(len(match.missed + match.extra))), sure=False)
    else:
        skipped["notes"] = "Add a MIDI file of the piece and I'll check your notes against it."
    return timing, tuning, focus


def _judge_sight(seen, inst, out):
    add, skipped, _ = out
    enough = max(8, 0.2 * seen.frames)

    def get(name):
        s = seen.series.get(name)
        return s.arrays() if s and len(s.values) >= enough else None

    flags = []
    tilt, neck = get("shoulder_tilt"), get("neck_room")
    results = []
    if tilt:
        t, v = tilt
        typical = float(np.median(v))
        # Holding a violin, flute or guitar makes some tilt normal.
        limits = (5, 18) if inst.family in ("keys", "voice", "drums") else (9, 25)
        results.append((scale(typical, *limits), "One shoulder sits higher than the other",
                        f"Your shoulder line is tilted about {typical:.0f}° for most of the video. "
                        "Check that the camera was level first.", audio.worst_moments(t, v)))
    if neck:
        t, v = neck
        relaxed = np.percentile(v, 85)
        creep = 1 - v / relaxed
        share = float(np.mean(creep > 0.15) * 100)
        spots = audio.worst_moments(t, creep)
        results.append((scale(share, 10, 60), "Your shoulders creep up or your head drops",
                        f"For {share:.0f}% of the video there is clearly less space between your ears and "
                        "shoulders than in your own most relaxed moments. That often means tension.", spots))
        flags += [(x, "your shoulders were raised or your head was down") for x in t[creep > 0.15]]
    if results:
        score, title, detail, spots = min(results)
        add("posture", title, detail, score, spots, sure=False)
    else:
        skipped["posture"] = "I need to see your head and both shoulders from the front."

    wrists = [(side, get(f"wrist_{side}")) for side in ("left", "right")]
    wrists = [(side, *data) for side, data in wrists if data]
    if wrists:
        side, t, v = max(wrists, key=lambda w: np.percentile(w[2], 75))
        bend = float(np.percentile(v, 75))
        add("wrists", f"Your {side} wrist is quite bent",
            f"Your {side} wrist bends {bend:.0f}° or more for a quarter of the video. Closer to straight "
            "is usually freer. The camera angle affects this number.",
            scale(bend, *inst.wrist_deg), audio.worst_moments(t, v), sure=False)
        limit = sum(inst.wrist_deg) / 2
        for side, t, v in wrists:
            flags += [(x, f"your {side} wrist was sharply bent") for x in t[v > limit]]
    else:
        skipped["wrists"] = "I need to see an elbow, wrist and hand together."

    if inst.family == "keys":
        bends = [get(k) for k in seen.series if k.startswith("finger_bend_")]
        bends = [b for b in bends if b]
        if bends:
            t, v = min(bends, key=lambda b: np.median(b[1]))
            typical = float(np.median(v))
            add("fingers", "Your fingers are playing flat",
                f"Your middle finger joints bend only about {typical:.0f}° on average. A gentle curve "
                "gives more control.", scale(-typical, -28, -5), audio.worst_moments(t, -v), sure=False)
        else:
            skipped["fingers"] = "I need a clear view of your hands."
    return flags


def analyse(path, instrument=None, target_bpm=None, midi_path=None, progress=lambda f, m: None):
    """instrument is a name from INSTRUMENTS, or None to let the model decide."""
    info = media.probe(path)
    progress(0.05, "Listening to the recording")
    y = media.load_audio(path)
    quality = audio.recording_quality(y)
    if quality["loud_db"] < -55:
        raise media.MediaError("The recording is almost silent. Move the microphone closer and try again.")
    warnings = []
    if quality["clipped_pct"] > 0.1:
        warnings.append("The recording is distorted by loud peaks. Move the phone back a little; "
                        "volume and tone scores are less reliable here.")
    if quality["loud_db"] < -38:
        warnings.append("The recording is very quiet, so some details may be missed.")

    progress(0.1, "Working out your instrument")
    if instrument:
        inst, detected = INSTRUMENTS[instrument], "chosen by you"
    else:
        hit = hf.detect_instrument(y)
        if hit is None:
            raise media.MediaError("I couldn't tell which instrument this is. Pick it from the list "
                                   "and analyse again.")
        inst, detected = hit[0], f"detected, {hit[1]:.0%} model score"

    progress(0.25, "Writing down the notes you played")
    # Louder or quieter recordings should transcribe alike.
    level = y / max(1e-4, float(np.percentile(np.abs(y), 99.9))) * 0.7
    notes = transcribe.transcribe(level, inst.fmin, inst.fmax) if inst.pitched else []

    findings, skipped = [], {}

    def add(skill, title, detail, score, moments=(), sure=True):
        findings.append(Finding(skill, title, detail, round(score), list(moments), sure))
    out = (add, skipped, warnings)

    progress(0.35, "Checking rhythm, tuning and dynamics")
    timing, tuning, focus = _judge_sound(y, notes, inst, target_bpm, midi_path, out)

    flags = []
    if info["video"]:
        try:
            seen = vision.watch(path, lambda f: progress(0.5 + 0.45 * f, "Watching your hands and posture"))
            flags = _judge_sight(seen, inst, out)
        except Exception:
            log.exception("Video analysis failed")
            for s in ("posture", "wrists"):
                skipped[s] = "The picture couldn't be read, so I only used the sound."
    else:
        for s in ("posture", "wrists"):
            skipped[s] = "This file has no picture."

    if not findings:
        raise media.MediaError("I couldn't pick out enough notes to give useful feedback. Try a closer, "
                               "quieter recording of at least 20 seconds, and check the instrument.")

    # What the hands were doing at the exact moments the sound slipped.
    links = []
    for f in findings:
        if f.skill in ("timing", "intonation", "notes") and f.score < 85:
            for m in f.moments:
                seen_then = [why for t, why in flags if abs(t - m) < 0.75]
                if len(seen_then) >= 3:
                    why = max(set(seen_then), key=seen_then.count)
                    links.append(f"At {clock(m)} your {SKILLS[f.skill].lower()} slipped while {why}.")

    findings.sort(key=lambda f: -f.need)
    return Report(
        instrument=inst, detected=detected, duration=len(y) / media.SR,
        bpm=timing.bpm if timing else None, key=audio.find_key(notes),
        scores={f.skill: f.score for f in findings},
        findings=[f for f in findings if f.score < 80],
        strengths=[SKILLS[f.skill] for f in reversed(findings) if f.score >= 80],
        skipped=skipped, warnings=warnings, timing=timing, tuning=tuning,
        links=links, focus_note=focus, video=path if info["video"] else None, notes=notes)


def facts(r, plan=None):
    """The measured results as plain text: all the coach model ever sees."""
    lines = [f"Instrument: {r.instrument.name}. Length: {clock(r.duration)}."]
    if r.bpm:
        lines.append(f"Tempo about {r.bpm:.0f} BPM.")
    if r.key:
        lines.append(f"Likely key: {r.key} (estimate).")
    for f in r.findings:
        at = f" At {', '.join(map(clock, f.moments))}." if f.moments else ""
        lines.append(f"- {SKILLS[f.skill]}: {f.score}/100, {'high' if f.sure else 'low'} confidence. "
                     f"{f.detail}{at}")
    lines.append("Strengths: " + (", ".join(r.strengths) or "none scored 80+"))
    lines += [f"- {x}" for x in r.links + r.warnings]
    lines += [f"Not judged: {SKILLS[s]}. {why}" for s, why in r.skipped.items()]
    if plan:
        lines.append("Courses chosen: " + ", ".join(c["title"] for c in plan["courses"]))
    return "\n".join(lines)
