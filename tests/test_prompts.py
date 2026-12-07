from pilot.prompts import render


def test_prompts_differ_only_in_instruction_span():
    item = {"text": "The system shall refresh the display every 60 seconds."}
    a, sa = render("promise", item, "Instruction A text.")
    b, sb = render("promise", item, "A different, longer instruction B text.")
    assert a[:sa[0]] == b[:sb[0]] and a[sa[1]:] == b[sb[1]:]
    assert a[sa[0]:sa[1]] == "Instruction A text."


def test_component_order_and_braces_safe():
    item = {"instruct_prompt": "def f(d={}):\n    return {k: 1 for k in d}\n"}
    m, _ = render("bigcodebench", item, "INSTR")
    assert m.index("def f(d={})") < m.index("INSTR") < m.index("Solve the task.") < m.index("Return only")
