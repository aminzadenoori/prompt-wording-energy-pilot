"""D1 prompt assembly. One template + serialization for both formulations and every repetition.

Order (protocol §3): task input -> task instruction (A|B) -> role instruction -> output format.
Templates live in data/templates/ and are filled with str.replace on named fields only (no
format-spec interpretation, so braces in code/specs are safe).
"""
from __future__ import annotations

from functools import lru_cache

import yaml

from pilot.common import DATA

T = DATA / "templates"


@lru_cache(maxsize=None)
def _tpl(name: str) -> str:
    return (T / name).read_text().rstrip("\n")


@lru_cache(maxsize=1)
def fixed_blocks() -> dict:
    return yaml.safe_load((T / "fixed_blocks.yaml").read_text())


def _fill(tpl: str, **kw) -> str:
    for k, v in kw.items():
        tpl = tpl.replace("{" + k + "}", v)
    return tpl


def task_input(dataset: str, item: dict) -> str:
    if dataset == "promise":
        return _fill(_tpl("promise_input.txt"), requirement=item["text"])
    if dataset == "bigcodebench":
        return _fill(_tpl("bigcodebench_input.txt"), instruct_prompt=item["instruct_prompt"].rstrip("\n"))
    if dataset == "bugsinpy":
        return _fill(_tpl("bugsinpy_input.txt"), file_path=item["file"], qualified_name=item["qualname"],
                     function_source=item["function_source"].rstrip("\n"))
    raise ValueError(dataset)


def render(dataset: str, item: dict, instruction: str) -> tuple[str, tuple[int, int]]:
    """Return (user message, (start, end) char span of the task instruction)."""
    fb = fixed_blocks()
    head = task_input(dataset, item) + "\n\n"
    tail = "\n\n" + fb["role_instruction"] + "\n\n" + fb["output_format"][dataset]
    msg = head + instruction + tail
    assert msg == _fill(_tpl("d1_user_message.txt"), task_input=task_input(dataset, item),
                        task_instruction=instruction, role_instruction=fb["role_instruction"],
                        output_format=fb["output_format"][dataset])
    return msg, (len(head), len(head) + len(instruction))
