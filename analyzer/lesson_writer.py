import json

from . import hf

REQUEST =  """
Write 3 short practice lessons for this student.
Each lesson should fix one problem from the facts.
First explain what needs to improve and why, with details and insights.
Then give a roadmap of steps to fix it, starting slow.
Say which times in the video to practise.
"""


FORMAT =  """
Answer with only JSON, like this:
[{"title": "Lesson name", "why": "What needs to improve and why", "steps": ["First step", "Second step"]}]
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
        return [{"title": str(lesson["title"]), "why": str(lesson["why"]), "steps": [str(step) for step in lesson["steps"]]}
                                for lesson in lessons] or None
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
