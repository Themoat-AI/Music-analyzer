"""Play known mistakes into the analyser and check that it finds those mistakes."""
import subprocess
import wave

import numpy as np
import pytest

from analyzer import audio, coach, media, reference, report, transcribe
from analyzer.instruments import INSTRUMENTS, from_audioset

SR = media.SR
SCALE = [60, 62, 64, 65, 67, 69, 71, 72, 71, 69, 67, 65, 64, 62]


def tone(midi, seconds, decay, cents=0, wobble_db=0):
    t = np.arange(int(SR * seconds)) / SR
    hz = 440 * 2 ** ((midi + cents / 100 - 69) / 12)
    y = sum(np.sin(2 * np.pi * hz * k * t) / k ** 1.6 for k in range(1, 8))
    y *= np.exp(-t * decay) * np.minimum(1, t / 0.008) * np.minimum(1, t[::-1] / 0.02)
    return y * 10 ** (wobble_db * np.sin(2 * np.pi * 2.5 * t) / 20) * 0.2


def song(times, pitches, length=0.45, decay=4, cents=lambda m: 0, gain=lambda i: 1, wobble_db=0):
    y = np.random.default_rng(0).normal(0, 0.0005, int(SR * (times[-1] + length + 0.6)))
    for i, (t, m) in enumerate(zip(times, pitches)):
        n = tone(m, length, decay, cents(m), wobble_db) * gain(i)
        a = int(t * SR)
        y[a:a + len(n)] += n
    return y.astype(np.float32)


def pitches(n):
    return [SCALE[i % len(SCALE)] for i in range(n)]


def save(path, y):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(y, -1, 1) * 32767).astype(np.int16).tobytes())
    return str(path)


def timing_of(times, target=None):
    y = song(times, pitches(len(times)))
    notes = transcribe.transcribe(y, 27, 4200)
    return audio.analyse_timing(y, audio.onset_times(y, notes, True), target)


def test_transcription_finds_the_notes():
    times = 0.3 + np.arange(28) * 0.5
    notes = transcribe.transcribe(song(times, pitches(28)), 27, 4200)
    hits = sum(any(abs(n.start - t) < 0.06 and n.midi == m for n in notes) for t, m in zip(times, pitches(28)))
    assert hits >= 26
    assert len(notes) <= 32


def test_transcription_stays_aligned_in_long_recordings():
    times = 0.3 + np.arange(120) * 0.75
    notes = transcribe.transcribe(song(times, pitches(120)), 27, 4200)
    late = [n for n in notes if n.start > 80]
    assert late and max(np.abs(times - n.start).min() for n in late) < 0.05


def test_steady_playing_scores_better_than_uneven():
    times = 0.3 + np.arange(48) * 0.5
    jitter = np.random.default_rng(1).normal(0, 0.05, 48)
    steady, uneven = timing_of(times), timing_of(times + jitter)
    assert np.percentile(np.abs(steady.error_ms), 75) < 12
    assert np.percentile(np.abs(uneven.error_ms), 75) > 30


def test_speeding_up_is_drift_not_unevenness():
    times = 0.3 + np.cumsum(np.linspace(0.55, 0.43, 60))
    t = timing_of(times)
    assert 10 < t.drift_pct < 30
    assert np.percentile(np.abs(t.error_ms), 75) < 15


def test_tempo_and_mixed_rhythm():
    beats = np.cumsum([0] + [1, .5, .5, 1, 1, .5, .5, .5, .5, 2] * 5)
    t = timing_of(0.3 + beats * 60 / 96)
    ratio = t.bpm / 96
    assert min(abs(ratio - k) for k in (0.5, 1, 2)) < 0.03
    assert np.percentile(np.abs(t.error_ms), 75) < 15


def test_random_onsets_are_not_judged():
    gaps = np.random.default_rng(3).uniform(0.15, 1.3, 60)
    assert audio.analyse_timing(np.zeros(SR * 5, np.float32), np.cumsum(gaps)) is None


def test_tuning_names_the_flat_note():
    times = 0.3 + np.arange(28) * 0.6
    y = song(times, pitches(28), 0.55, 0.3, cents=lambda m: -30 if m % 12 == 4 else 0)
    inst = INSTRUMENTS["Violin / viola"]
    t = audio.analyse_tuning(y, transcribe.transcribe(y, inst.fmin, inst.fmax), inst)
    assert t.by_name["E"][0] == pytest.approx(-30, abs=8)
    assert abs(t.by_name["G"][0]) < 8


def test_whole_instrument_flat_is_an_offset_not_bad_notes():
    times = 0.3 + np.arange(28) * 0.6
    y = song(times, pitches(28), 0.55, 0.3, cents=lambda m: -25)
    inst = INSTRUMENTS["Flute"]
    t = audio.analyse_tuning(y, transcribe.transcribe(y, inst.fmin, inst.fmax), inst)
    assert t.offset_cents == pytest.approx(-25, abs=6)
    assert np.median([abs(n.cents) for n in t.notes]) < 8


def test_reference_midi_finds_wrong_note(tmp_path):
    import mido
    mid, track = mido.MidiFile(), mido.MidiTrack()
    mid.tracks.append(track)
    for m in pitches(20):
        track += [mido.Message("note_on", note=m, velocity=80, time=0),
                  mido.Message("note_off", note=m, velocity=0, time=480)]
    path = str(tmp_path / "piece.mid")
    mid.save(path)
    played = pitches(20)
    played[6] = 70  # B played as B flat
    notes = [transcribe.Note(i * 0.5, i * 0.5 + 0.4, m, 1) for i, m in enumerate(played)]
    c = reference.compare(notes, path)
    assert [m for _, m in c.missed] == [71]
    assert [m for _, m in c.extra] == [70]
    assert c.accuracy == pytest.approx(95)


def test_full_report_and_plan(tmp_path):
    times = 0.3 + np.arange(48) * 0.5 + np.random.default_rng(1).normal(0, 0.055, 48)
    path = save(tmp_path / "a.wav", song(times, pitches(48), gain=lambda i: 0.2 if i % 5 == 0 else 1))
    r = report.analyse(path, "Piano / keyboard")
    assert r.scores["timing"] < 60
    assert r.scores["evenness"] < 70
    assert "intonation" in r.skipped and "wrists" in r.skipped
    assert r.key == "C major"
    plan = coach.build_plan(r, 20)
    assert "timing" in [c["skill"] for c in plan["courses"]]
    for d in plan["days"][:6]:
        assert abs(sum(b[0] for b in d["blocks"]) - 20) <= 1


def test_one_always_flat_note_is_reported(tmp_path):
    times = 0.3 + np.arange(42) * 0.6
    y = song(times, pitches(42), 0.55, 0.3, cents=lambda m: -28 if m % 12 == 4 else 0)
    r = report.analyse(save(tmp_path / "v.wav", y), "Violin / viola")
    f = next(f for f in r.findings if f.skill == "intonation")
    assert "E is" in f.detail and "flat" in f.detail
    assert r.focus_note == "E"
    assert "intonation" in [c["skill"] for c in coach.build_plan(r)["courses"]]


def test_stuck_players_get_the_next_lesson():
    assert coach._level(40, None) == 0
    assert coach._level(40, 41) == 1
    assert coach._level(40, 20) == 0


@pytest.mark.parametrize("family", ["keys", "plucked", "bowed", "wind", "voice", "drums"])
def test_every_course_fills_in_for_every_family(family):
    inst = next(i for i in INSTRUMENTS.values() if i.family == family)
    for skill in report.SKILLS:
        r = report.Report(inst, "", 30, None, None, {skill: 10},
                          [report.Finding(skill, "", "", 10)], [], {}, [])
        for lesson in coach.build_plan(r)["courses"][0]["lessons"]:
            assert lesson["steps"] and not any("{" in s for s in lesson["steps"])


def test_silent_and_soundless_files_are_refused(tmp_path):
    with pytest.raises(media.MediaError, match="silent"):
        report.analyse(save(tmp_path / "s.wav", np.zeros(SR * 5)), "Flute")
    mute = str(tmp_path / "mute.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=d=4:s=160x120", mute], check=True)
    with pytest.raises(media.MediaError, match="no sound"):
        report.analyse(mute, "Flute")


def test_audioset_labels():
    assert from_audioset("Bass guitar").name == "Bass guitar"
    assert from_audioset("Violin, fiddle").name == "Violin / viola"
    assert from_audioset("Speech") is None
