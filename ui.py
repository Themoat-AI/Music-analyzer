"""How the app looks: theme, styles, and the HTML for marked-up results."""
from html import escape

import gradio as gr

from analyzer.report import SKILLS, clock

INK, SOFT, LINE, PAGE, SPRUCE, GREEN, PENCIL = (
    "#14231f", "#52645e", "#c9d4cf", "#e8eeeb", "#123f36", "#008266", "#d3381f")

HEAD = """
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@75..125,400..800&display=swap">
<script>
function playFrom(seconds) {
  const video = document.querySelector('#take video');
  if (!video) return;
  video.currentTime = Math.max(0, seconds - 1);
  video.play();
  const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
  video.scrollIntoView({block: 'center', behavior: calm ? 'auto' : 'smooth'});
}
</script>
"""

CSS = """
.gradio-container {max-width: none !important; padding: 0 !important; font-stretch: 100%}
.gradio-container .main.app {max-width: none !important; padding: 0 !important}
.gradio-container main {max-width: 1160px !important; width: 100%; margin: 0 auto !important; padding: 0 clamp(16px, 3vw, 24px) 48px !important}
.html-container {padding: 0 !important}
.gradio-container .prose p, .gradio-container .prose li {font-size: 16px; line-height: 1.5}
#top {background: #123f36; color: #fff; margin: 0 calc(50% - 50vw); padding: 30px max(clamp(16px, 3vw, 24px), calc(50vw - 556px)) 26px}
#top h1 {font-size: clamp(30px, 5vw, 46px); font-weight: 750; font-stretch: 118%; letter-spacing: -.02em; line-height: 1; margin: 0 0 10px; color: #fff}
#top p {font-size: 17px; line-height: 1.45; max-width: 52ch; margin: 0; color: #cfe0d9}
.gradio-container h2 {font-size: 26px; font-weight: 720; font-stretch: 112%; letter-spacing: -.01em; margin: 8px 0 4px; color: #14231f}
.gradio-container h3 {font-size: 19px; font-weight: 700; margin: 6px 0 2px; color: #14231f}
button[role=tab] {font-size: 16px !important; font-weight: 600 !important; padding: 14px 16px !important}
button[role=tab].selected {color: #123f36 !important}
button[role=tab].selected::after {background: #d3381f !important; height: 3px !important}
.gradio-container button.secondary.lg {border: 1.5px solid #123f36}
#go {font-size: 18px; font-weight: 700; min-height: 54px}
.gradio-container :focus-visible {outline: 3px solid #d3381f !important; outline-offset: 2px}
.pc-plain {font-size: 16px; line-height: 1.5; color: #14231f}
.pc-plain p {max-width: 64ch; margin: 0 0 8px}
.pc-frame-tips {padding: 4px 0 0; color: #52645e; font-size: 15px; line-height: 1.5; max-width: 70ch}
.pc-frame-tips b {color: #14231f}

.pc-take-name {font-size: clamp(26px, 4vw, 36px); font-weight: 750; font-stretch: 115%; letter-spacing: -.02em; line-height: 1.05; color: #14231f}
.pc-take-info {color: #52645e; font-size: 15px; margin-top: 6px}

.pc-marks {display: grid; gap: 0; margin: 4px 0 0; color: #14231f}
.pc-mark {display: grid; grid-template-columns: 8.5rem 1fr 7.5rem; gap: 14px; align-items: center; padding: 7px 0; border-bottom: 1px solid #c9d4cf; font-size: 15px}
.pc-mark .pc-rule {position: relative; height: 14px; border-bottom: 2px solid #9fb0a9}
.pc-mark .pc-rule::before {content: ""; position: absolute; left: 80%; bottom: -2px; height: 9px; border-left: 2px solid #9fb0a9}
.pc-mark .pc-rule i {position: absolute; bottom: -7px; width: 12px; height: 12px; margin-left: -6px; border-radius: 50%; background: #008266}
.pc-mark.pc-weak .pc-rule i {background: #d3381f; border-radius: 0; transform: rotate(45deg)}
.pc-mark .pc-num {font-variant-numeric: tabular-nums}
.pc-mark .pc-num b {font-weight: 700}
.pc-key {font-size: 14px; color: #52645e; margin: 8px 0 0}

.pc-score-scroll {overflow-x: auto; background: #fff; border: 1px solid #c9d4cf}
.pc-score-sheet {position: relative; padding: 14px 18px 10px; color: #14231f}
.pc-sheet {position: relative; height: 210px}
.pc-sheet .pc-staff {position: absolute; left: 0; right: 0; border-top: 1px solid #c9d4cf}
.pc-sheet .pc-note {position: absolute; height: 7px; margin-bottom: -3.5px; background: #14231f; border-radius: 4px; min-width: 4px}
.pc-sheet .pc-tick {position: absolute; bottom: 20px; height: 40px; width: 3px; background: #14231f}
.pc-time {position: relative; height: 22px; font-size: 13px; color: #52645e; border-top: 2px solid #14231f; font-variant-numeric: tabular-nums}
.pc-time span {position: absolute; top: 3px; transform: translateX(-50%)}
.pc-time span:first-child {transform: none}
.pc-lane {position: relative; height: 34px; border-top: 1px solid #c9d4cf}
.pc-pin {position: absolute; top: 3px; width: 28px; height: 28px; margin-left: -14px; border-radius: 50%; border: 2.5px solid #d3381f; background: #fff; color: #b02c16; font-weight: 750; font-size: 14px; line-height: 1; cursor: pointer; padding: 0}
.pc-pin:hover, .pc-jump:hover {background: #d3381f; color: #fff}

.pc-fixes {list-style: none; margin: 0; padding: 0; color: #14231f}
.pc-fix {display: grid; grid-template-columns: 44px 1fr; gap: 14px; padding: 18px 0; border-bottom: 1px solid #c9d4cf; margin: 0 !important}
.pc-fix .pc-n {width: 34px; height: 34px; border-radius: 50%; border: 2.5px solid #d3381f; color: #b02c16; font-weight: 750; display: grid; place-items: center; font-size: 16px}
.pc-fix h4 {font-size: 19px; font-weight: 700; line-height: 1.25; margin: 3px 0 6px; color: #14231f}
.pc-fix:first-child h4 {font-size: 27px; font-stretch: 112%; letter-spacing: -.01em; margin-top: 0}
.pc-fix p {font-size: 16px; line-height: 1.5; max-width: 66ch; margin: 0 0 10px}
.pc-fix .pc-unsure {color: #52645e; font-size: 14px; margin: 8px 0 0}
.pc-jump {border: 1.5px solid #d3381f; background: #fff; color: #b02c16; font-weight: 650; font-size: 15px; padding: 6px 12px; min-height: 36px; margin: 0 6px 6px 0; cursor: pointer; border-radius: 3px; font-variant-numeric: tabular-nums}

.steps .wrap {flex-direction: column; align-items: stretch; gap: 0}
.steps label {border: 0 !important; border-bottom: 1px solid #c9d4cf !important; background: none !important; box-shadow: none !important; padding: 11px 4px !important; font-size: 16px; line-height: 1.45; border-radius: 0 !important; align-items: flex-start !important}
.steps label:last-child {border-bottom: 0 !important}
.steps label.selected span {text-decoration: line-through; color: #52645e}

.pc-week {color: #14231f; display: grid; gap: 6px; margin-top: 6px}
.pc-day {display: grid; grid-template-columns: 62px 1fr; gap: 10px; align-items: stretch}
.pc-day > b {padding-top: 11px; font-size: 15px}
.pc-blocks {display: flex; gap: 3px}
.pc-block {flex-basis: 0; min-width: 0; padding: 10px 12px; background: #fff; font-size: 14px; line-height: 1.3; border-top: 4px solid #9fb0a9; overflow-wrap: anywhere}
.pc-block.pc-c0 {border-top-color: #123f36} .pc-block.pc-c1 {border-top-color: #d99a00} .pc-block.pc-c2 {border-top-color: #3f8fc4}
.pc-block strong {display: block; font-size: 15px}
.pc-block em {font-style: normal; color: #52645e}

@media (max-width: 1000px) {
  .pc-mark {grid-template-columns: 1fr auto; gap: 2px 12px; padding: 8px 0 12px}
  .pc-mark .pc-rule {grid-row: 2; grid-column: 1 / -1; margin: 0 6px}
}
@media (max-width: 700px) {
  .pc-fix {grid-template-columns: 36px 1fr; gap: 10px}
  .pc-fix:first-child h4 {font-size: 22px}
  .pc-day {grid-template-columns: 1fr; gap: 2px; margin-bottom: 12px}
  .pc-blocks {flex-direction: column}
  .pc-block {border-top: 0; border-left: 4px solid #9fb0a9}
  .pc-block.pc-c0 {border-left-color: #123f36} .pc-block.pc-c1 {border-left-color: #d99a00} .pc-block.pc-c2 {border-left-color: #3f8fc4}
  .pc-pin {width: 30px; height: 30px}
}
"""


def theme():
    look = gr.themes.Base(font=["Archivo", "Arial", "sans-serif"], radius_size=gr.themes.sizes.radius_sm).set(
        body_background_fill=PAGE, body_text_color=INK, body_text_color_subdued=SOFT,
        background_fill_primary="#ffffff", background_fill_secondary=PAGE,
        block_background_fill="#ffffff", block_border_color=LINE, block_border_width="1px", block_shadow="none",
        block_label_background_fill="#ffffff", block_label_text_color=SOFT, block_title_text_color=INK,
        border_color_primary=LINE, color_accent=GREEN, color_accent_soft="#dcebe5",
        input_background_fill="#ffffff", input_border_color="#8fa39b", input_border_color_focus=GREEN,
        slider_color=GREEN, link_text_color=GREEN,
        checkbox_background_color_selected=GREEN, checkbox_border_color="#6b8078",
        button_primary_background_fill=SPRUCE, button_primary_background_fill_hover=GREEN,
        button_primary_text_color="#ffffff", button_primary_border_color=SPRUCE,
        button_secondary_background_fill="#ffffff", button_secondary_background_fill_hover="#dcebe5",
        button_secondary_text_color=SPRUCE, button_secondary_border_color=SPRUCE)
    # One considered look, instead of a second half-checked one for dark mode.
    for name in [n for n in vars(look) if n.endswith("_dark")]:
        setattr(look, name, getattr(look, name[:-5], None))
    return look


TOP = ("<header id='top'><h1>Practice coach</h1><p>Film yourself playing. See which notes slipped, watch the "
       "moment it happened, and get a week of practice to fix it.</p></header>")
FRAME_TIPS = ("<div class='pc-frame-tips'><b>Get in frame:</b> head, both shoulders, both hands. <b>Play alone</b> in "
              "a quiet room, for 20 seconds to 3 minutes. <b>Keep the camera level</b> and still.</div>")
NO_RESULTS = ("<div class='pc-plain'><h2>No video yet</h2><p>Add one under Your video. Your notes will be drawn out "
              "here with the trouble spots circled.</p></div>")
NO_PLAN = ("<div class='pc-plain'><h2>No plan yet</h2><p>Your lessons and practice week are made from your own "
           "playing, so they appear after your first video.</p></div>")


def take_header(r):
    info = [clock(r.duration)]
    if r.bpm:
        info.append(f"about {r.bpm:.0f} BPM")
    if r.key:
        info.append(f"probably in {r.key}")
    return (f"<div class='pc-take-name'>{escape(r.instrument.name)}</div>"
            f"<div class='pc-take-info'>{escape(', '.join(info))}. Instrument {escape(r.detected)}.</div>")


def word(score):
    return "strong" if score >= 80 else "nearly" if score >= 60 else "work on it"


def scores(r, previous):
    rows = []
    for skill in (s for s in SKILLS if s in r.scores):
        s = r.scores[skill]
        change = s - previous[skill] if previous and skill in previous else 0
        moved = f", {'up' if change > 0 else 'down'} {abs(change)}" if abs(change) >= 3 else ""
        rows.append(f"<div class='pc-mark{'' if s >= 80 else ' pc-weak'}'><span>{SKILLS[skill]}</span>"
                    f"<span class='pc-rule' aria-hidden='true'><i style='left:{s}%'></i></span>"
                    f"<span class='pc-num'><b>{s}</b> {word(s)}{moved}</span></div>")
    return (f"<div class='pc-marks'>{''.join(rows)}</div>"
            "<p class='pc-key'>Out of 100. The small line marks 80, where a skill counts as strong.</p>")


def sheet(r):
    """The notes that were heard, over staff lines, with a lane of numbered pins per problem."""
    length = max(r.duration, 1)
    at = lambda t: f"{100 * min(t, length) / length:.2f}%"  # noqa: E731
    marked = [(i, f) for i, f in enumerate(r.findings, 1) if f.moments]
    if r.notes:
        low, high = min(n.midi for n in r.notes) - 3, max(n.midi for n in r.notes) + 3
        up = lambda m: f"{100 * (m - low) / (high - low):.1f}%"  # noqa: E731
        staff = [m for m in (43, 47, 50, 53, 57, 64, 67, 71, 74, 77) if low <= m <= high]
        body = "".join(f"<div class='pc-staff' style='bottom:{up(m)}'></div>" for m in staff)
        body += "".join(f"<div class='pc-note' style='left:{at(n.start)};bottom:{up(n.midi)};"
                        f"width:{100 * (n.end - n.start) / length:.2f}%'></div>" for n in r.notes)
    elif r.timing is not None:
        body = "".join(f"<div class='pc-tick' style='left:{at(t)}'></div>" for t in r.timing.times)
    else:
        return ""
    step = next(s for s in (1, 2, 5, 10, 15, 30) if length / s <= 12 or s == 30)
    times = "".join(f"<span style='left:{at(t)}'>{clock(t)}</span>" for t in range(0, int(length) + 1, step)
                    if t < length * 0.98)
    lanes = "".join("<div class='pc-lane'>" + "".join(
        f"<button class='pc-pin' style='left:{at(m)}' onclick='playFrom({m:.2f})' "
        f"aria-label='{escape(f.title)}, play from {clock(m)}'>{i}</button>" for m in f.moments) + "</div>"
        for i, f in marked)
    what = "The notes I heard, higher notes higher up." if r.notes else "Each hit I heard."
    how = " Numbers match the list below." + (" Press one to watch that moment." if r.video else "")
    return (f"<div class='pc-score-scroll' tabindex='0' aria-label='Your playing over time'><div class='pc-score-sheet' "
            f"style='min-width:{max(560, int(length * 15))}px'><div class='pc-sheet' aria-hidden='true'>{body}</div>"
            f"<div class='pc-time' aria-hidden='true'>{times}</div>{lanes}</div></div>"
            f"<p class='pc-key'>{what}{how if marked else ''}</p>")


def fixes(r):
    if not r.findings:
        return ("<div class='pc-plain'><p>Nothing scored below 80 this time. Your plan stretches your lowest "
                "scores instead.</p></div>")
    items = []
    for i, f in enumerate(r.findings, 1):
        if r.video:
            jumps = "".join(f"<button class='pc-jump' onclick='playFrom({m:.2f})'>Watch {clock(m)}</button>"
                            for m in f.moments)
        else:
            jumps = f"<p>Listen at {', '.join(map(clock, f.moments))}.</p>" if f.moments else ""
        unsure = ("" if f.sure else "<p class='pc-unsure'>Check this one yourself. The recording or camera angle "
                                    "can affect it.</p>")
        items.append(f"<li class='pc-fix'><span class='pc-n'>{i}</span><div><h4>{escape(f.title)}</h4>"
                     f"<p>{escape(f.detail)}</p>{jumps}{unsure}</div></li>")
    return f"<ol class='pc-fixes'>{''.join(items)}</ol>"


def week(plan):
    """Each day is a bar split by minutes, so its shape shows where the time goes."""
    color = {c["title"]: f" pc-c{i}" for i, c in enumerate(plan["courses"])}
    days = []
    for d in plan["days"]:
        blocks = "".join(
            f"<div class='pc-block{color.get(what, '')}' style='flex-grow:{mins}'><strong>{escape(what)}</strong>"
            f"{escape(how) + ', ' if what in color else ''}<em>{mins} min</em></div>"
            for mins, what, how in d["blocks"])
        days.append(f"<div class='pc-day'><b>{d['day']}</b><div class='pc-blocks'>{blocks}</div></div>")
    return f"<div class='pc-week'>{''.join(days)}</div>"
