"""Practice coach: film yourself playing, get measured feedback and a plan."""
from datetime import date

import spaces  # noqa: F401  must come before anything that imports torch

import gradio as gr
import plotly.graph_objects as go

import ui

from analyzer import coach, hf, vision
from analyzer.audio import NAMES, note_name
from analyzer.instruments import INSTRUMENTS
from analyzer.media import MediaError
from analyzer.report import SKILLS, analyse, clock, facts
from analyzer.lesson_writer import write_lessons
AUTO = "Detect it for me"


def _layout(fig, title, ytitle, end=None):
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=ui.INK, weight=700), x=0, xref="paper"),
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", height=300,
        font=dict(color=ui.SOFT, size=13, family="Archivo, Arial, sans-serif"),
        margin=dict(l=60, r=20, t=50, b=50), showlegend=False, hoverlabel=dict(bgcolor="#ffffff"))
    fig.update_yaxes(title=ytitle, gridcolor=ui.LINE, zeroline=True, zerolinecolor=ui.SOFT)
    fig.update_xaxes(showgrid=False)
    if end:
        step = next(s for s in (5, 10, 15, 30) if end / s <= 9 or s == 30)
        ticks = list(range(0, int(end) + 1, step))
        fig.update_xaxes(title="Time in video", tickvals=ticks, ticktext=[clock(t) for t in ticks],
                         range=[0, end])
    return fig


def _dots(times, values, limit, text):
    return go.Scatter(x=times, y=values, mode="markers", text=text, hovertemplate="%{text}<extra></extra>",
                      marker=dict(size=9, color=[ui.PENCIL if abs(v) > limit else ui.GREEN for v in values],
                                  symbol=["diamond" if abs(v) > limit else "circle" for v in values],
                                  line=dict(width=2, color="#ffffff")))


def timing_plot(r):
    if r.timing is None:
        return gr.update(visible=False, value=None)
    t, limit = r.timing, sum(r.instrument.timing_ms) / 2
    text = [f"{clock(a)}: {abs(e):.0f} ms {'late' if e > 0 else 'early'}" for a, e in zip(t.times, t.error_ms)]
    fig = go.Figure(_dots(t.times, t.error_ms, limit, text))
    return gr.update(visible=True, value=_layout(
        fig, "Timing: red is furthest off the beat",
        "Early (−) or late (+), ms", r.duration))


def tuning_plot(r):
    if r.tuning is None:
        return gr.update(visible=False, value=None)
    ns = r.tuning.notes
    text = [f"{clock(n.start)}: {note_name(n.midi)}, {abs(n.cents):.0f} cents "
            f"{'sharp' if n.cents > 0 else 'flat'}" for n in ns]
    fig = go.Figure(_dots([n.start for n in ns], [n.cents for n in ns], 20, text))
    fig.update_yaxes(range=[-55, 55])
    return gr.update(visible=True, value=_layout(
        fig, "Tuning: red is over 20 cents out", "Flat (−) or sharp (+), cents",
        r.duration))


def stills(r):
    wanted = [(f, m) for f in r.findings if f.skill in ("wrists", "posture", "fingers") for m in f.moments[:2]]
    if not wanted or not r.video:
        return gr.update(visible=False, value=None)
    frames = vision.snapshots(r.video, [m for _, m in wanted])
    items = [(img, f"{clock(m)}: {f.title}") for img, (f, m) in zip(frames, wanted) if img is not None]
    return gr.update(visible=bool(items), value=items)


def summary(r, plan):
    text = hf.ask_coach(facts(r, plan), "Write feedback to the student in under 130 words: one real "
                        "strength if listed, the single most useful thing to fix and where, and how "
                        "their first course will help. No headings, no lists.")
    if text:
        return text
    lead = ""
    if r.strengths:
        lead = f"What's working: {', '.join(s.lower() for s in r.strengths[:3])}. "
    first = plan["courses"][0]
    return lead + f"Start with **{first['title']}**. {first['goal']}"


def notes_md(r):
    out = [f"- {w}" for w in r.links + r.warnings]
    if r.skipped:
        out += ["", "**Not scored this time**", ""]
        out += [f"- {SKILLS[s]}: {why}" for s, why in r.skipped.items()]
    return "\n".join(out)


def history_plot(history, instrument):
    rows = [h for h in history or [] if h["instrument"] == instrument]
    if len(rows) < 2:
        return gr.update(visible=False, value=None)
    skills = [s for s in SKILLS if sum(s in h["scores"] for h in rows) >= 2]
    from plotly.subplots import make_subplots
    cols = 2
    lines = -(-len(skills) // cols)
    fig = make_subplots(lines, cols, subplot_titles=[SKILLS[s] for s in skills],
                        vertical_spacing=0.35 / max(1, lines), horizontal_spacing=0.08)
    for i, s in enumerate(skills):
        pts = [(n + 1, h["scores"][s], h["date"]) for n, h in enumerate(rows) if s in h["scores"]]
        fig.add_trace(go.Scatter(
            x=[p[0] for p in pts], y=[p[1] for p in pts], text=[p[2] for p in pts], mode="lines+markers",
            line=dict(width=2, color=ui.GREEN), marker=dict(size=8),
            hovertemplate="%{text}: %{y}<extra></extra>"), row=i // cols + 1, col=i % cols + 1)
    fig = _layout(fig, "", None)
    fig.update_yaxes(range=[-6, 106], tickvals=[0, 50, 100])
    fig.update_xaxes(dtick=1 if len(rows) < 12 else None, range=[0.5, len(rows) + 0.5])
    fig.update_layout(height=70 + 170 * lines, title=None)
    return gr.update(visible=True, value=fig)


def run(video, instrument, bpm, midi, minutes, history, progress=gr.Progress()):
    if not video:
        raise gr.Error("Add a video first: record one here or upload a file.", print_exception=False)
    try:
        r = analyse(video, None if instrument == AUTO else instrument, bpm or None, midi,
                    lambda f, m: progress(f, desc=m))
    except MediaError as e:
        raise gr.Error(str(e), print_exception=False)
    previous = coach.last_scores(history, r.instrument.name)
    plan = coach.build_plan(r, minutes, previous)
    plan["lessons"] = write_lessons(facts(r))
    progress(0.96, desc="Writing your feedback")
    history = coach.next_history(history, r, date.today().isoformat())
    first = plan["courses"][0]
    context = {"facts": facts(r, plan)}
    return (
        gr.update(visible=True), gr.update(visible=False), ui.take_header(r), summary(r, plan),
        gr.update(value=r.video, visible=bool(r.video)), ui.scores(r, previous), ui.sheet(r), ui.fixes(r), stills(r), timing_plot(r), tuning_plot(r), notes_md(r),
        plan, history, context, history_plot(history, r.instrument.name),
        first["slow"], first["note"] if first["note"] in NAMES else "A",
        gr.Tabs(selected="feedback"),
    )


def answer(question, context):
    if not question.strip():
        return ""
    if not context:
        return "Analyse a video first, so I have something to go on."
    return hf.ask_coach(context["facts"], "Answer the student's question in under 150 words.", question) or (
        "The coach model isn't answering right now. Please try again in a minute.")


with gr.Blocks(title="Practice coach", delete_cache=(1800, 3600)) as demo:
    plan_state, context_state = gr.State(), gr.State()
    history_state = gr.BrowserState([], storage_key="practice-coach-history",
                                    secret="practice-coach")  # fixed, so history survives restarts
    gr.HTML(ui.TOP)
    with gr.Tabs() as tabs:
        with gr.Tab("Your video", id="video"):
            with gr.Row():
                with gr.Column(scale=3):
                    video_in = gr.Video(label="Video of you playing", sources=["upload", "webcam"],
                                        include_audio=True, height=400)
                with gr.Column(scale=2):
                    instrument_in = gr.Dropdown([AUTO, *INSTRUMENTS], value=AUTO, label="Instrument")
                    minutes_in = gr.Slider(10, 90, 20, step=5, label="Minutes you can practise each day")
                    with gr.Accordion("Playing a specific piece?", open=False):
                        bpm_in = gr.Number(label="Target tempo (BPM)", minimum=30, maximum=240, value=None)
                        midi_in = gr.File(label="MIDI file, to check your notes", type="filepath",
                                          file_types=[".mid", ".midi"])
                    go_btn = gr.Button("Analyse my playing", variant="primary", size="lg", elem_id="go")
            gr.HTML(ui.FRAME_TIPS)
        with gr.Tab("Feedback", id="feedback"):
            no_results = gr.HTML(ui.NO_RESULTS)
            with gr.Column(visible=False) as results:
                with gr.Row():
                    with gr.Column(scale=5):
                        header_out = gr.HTML()
                        summary_out = gr.Markdown()
                        scores_out = gr.HTML()
                    with gr.Column(scale=4):
                        take_out = gr.Video(label="Your video", elem_id="take", interactive=False, height=380)
                gr.Markdown("## Your playing, marked up")
                sheet_out = gr.HTML()
                gr.Markdown("## What to fix, most useful first")
                findings_out = gr.HTML()
                stills_out = gr.Gallery(label="Moments to look at", columns=3, height="auto", visible=False)
                timing_out = gr.Plot(show_label=False, visible=False)
                tuning_out = gr.Plot(show_label=False, visible=False)
                notes_out = gr.Markdown()
                if hf.coach_available():
                    question_in = gr.Textbox(label="Ask about your results", submit_btn=True,
                                             placeholder="How do I stop rushing in the fast part?")
                    answer_out = gr.Markdown()
                    question_in.submit(answer, [question_in, context_state], answer_out)
        with gr.Tab("Courses and plan", id="plan"):
            @gr.render(inputs=plan_state)
            def show_plan(plan):
                if not plan:
                    gr.HTML(ui.NO_PLAN)
                    return
                                    for lesson in plan["lessons"] or []:
                    gr.Markdown(f"## {lesson['title']}\n{lesson['why']}")
                    gr.CheckboxGroup(lesson["steps"], show_label=False, container=False, elem_classes="steps")
                gr.Markdown("## Your courses\nPicked from this video. Tick each step as you finish it.")
                for n, c in enumerate(plan["courses"]):
                    gr.Markdown(f"### {c['title']}\n{c['goal']}")
                    for i, lesson in enumerate(c["lessons"]):
                        here = i == c["start"]
                        label = f"Lesson {i + 1}: {lesson['title']}" + (" (start here)" if here else "")
                        with gr.Accordion(label, open=here and n == 0):
                            gr.CheckboxGroup(lesson["steps"], show_label=False, container=False,
                                             elem_classes="steps")
                gr.Markdown(f"## Your week\n{plan['minutes']} minutes a day.")
                gr.HTML(ui.week(plan))
        with gr.Tab("Practice tools", id="tools"):
            with gr.Row():
                with gr.Column():
                    gr.Markdown("## Click\nSet to the slow tempo from your plan.")
                    click_bpm = gr.Slider(30, 220, 80, step=1, label="BPM")
                    click_beats = gr.Slider(1, 7, 4, step=1, label="Beats in a bar")
                    click_btn = gr.Button("Make the click")
                    click_out = gr.Audio(show_label=False, loop=True, interactive=False)
                with gr.Column():
                    gr.Markdown("## Drone\nA steady note to tune against.")
                    drone_note = gr.Dropdown(NAMES, value="A", label="Note")
                    drone_oct = gr.Slider(2, 5, 3, step=1, label="Octave")
                    drone_btn = gr.Button("Make the drone")
                    drone_out = gr.Audio(show_label=False, loop=True, interactive=False)
            click_btn.click(coach.click_track, [click_bpm, click_beats], click_out)
            drone_btn.click(coach.drone, [drone_note, drone_oct], drone_out)
        with gr.Tab("Progress", id="progress"):
            gr.Markdown("## Your scores over time\nSaved only in this browser. The chart starts with your second "
                        "video of the same instrument.")
            history_out = gr.Plot(show_label=False, visible=False)
            clear_btn = gr.Button("Delete my history", size="sm")
            clear_btn.click(lambda: ([], gr.update(visible=False, value=None)), None, [history_state, history_out])
    go_btn.click(run, [video_in, instrument_in, bpm_in, midi_in, minutes_in, history_state],
                 [results, no_results, header_out, summary_out, take_out, scores_out, sheet_out, findings_out, stills_out, timing_out, tuning_out, notes_out,
                  plan_state, history_state, context_state, history_out, click_bpm, drone_note, tabs],
                 concurrency_limit=1)
    demo.load(lambda h: history_plot(h, h[-1]["instrument"]) if h else gr.update(), history_state, history_out)

hf.warm_up()

if __name__ == "__main__":
    demo.queue(max_size=20).launch(theme=ui.theme(), css=ui.CSS, head=ui.HEAD, max_file_size="300mb")
