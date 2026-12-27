import json

from . import hf

# This is what we ask the model to do. It's plain English, so change it!
REQUEST = """
Write 3 short practice lessons for this student.
Each lesson should fix one problem from the video.
Start slow, say what part needs to be improved give details and insights before making a roadmap to fix the issue.
"""

# This tells the model how to lay out its answer, so the app can read it.
FORMAT = """
Answer with only JSON, like this:
[{"title": "Lesson name", "steps": ["First step", "Second step"]}]
"""


def write_lessons(facts):
    """Ask the model for lessons. Gives back None if it didn't work."""
    answer = hf.ask_coach(facts, REQUEST + FORMAT)
    return read_lessons(answer)


def read_lessons(answer):
    """Turn the model's text into lessons the app can show."""
    try:
        start = answer.index("[")
        end = answer.rindex("]") + 1
        lessons = json.loads(answer[start:end])
        return [{"title": str(lesson["title"]), "steps": [str(step) for step in lesson["steps"]]}
                for lesson in lessons] or None
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
