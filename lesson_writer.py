from . import hf

def write_lessons(facts_text, skill):
    request = "  "  # TODO: what should the model write, and in what format?
    answer = hf.ask_coach(facts_text, request)
    # TODO: what if answer is None?
    # TODO: turn the text into Python data and check it
