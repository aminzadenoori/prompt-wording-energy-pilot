import ast

from pilot import evaluate as EV

ORIG = '''import os


class A:
    x = 1

    @staticmethod
    def f(a):
        """doc"""
        return a + 1

    def g(self):
        return 2
'''


def test_replace_method_reindents_and_keeps_rest():
    model = "def f(a):\n    return a + 2\n"
    new, why = EV.build_replacement(ORIG, 7, 10, "A.f", model)
    assert why == "ok"
    assert "    def f(a):\n        return a + 2\n" in new
    assert "@staticmethod" not in new            # decorators belong to the span; model gave none
    assert "    def g(self):" in new and new.startswith("import os")
    ast.parse(new)


def test_replace_keeps_model_decorator_and_picks_outermost():
    model = ("import os\n\nclass A:\n    @staticmethod\n    def f(a):\n        def f(b):\n            return b\n"
             "        return f(a) * 3\n")
    new, why = EV.build_replacement(ORIG, 7, 10, "A.f", model)
    assert why == "ok"
    assert "    @staticmethod\n    def f(a):\n        def f(b):" in new


def test_missing_function_and_syntax_error():
    assert EV.build_replacement(ORIG, 7, 10, "A.f", "def h():\n    pass\n")[0] is None
    new, why = EV.build_replacement(ORIG, 7, 10, "A.f", "def f(:\n")
    assert new is None and why.startswith("model code does not parse")


def test_plausible():
    assert EV.plausible({"status": "ok", "tests": [{"exit_code": 0}, {"exit_code": 0}]}) is True
    assert EV.plausible({"status": "ok", "tests": [{"exit_code": 0}, {"exit_code": 1}]}) is False
    assert EV.plausible({"status": "error", "tests": []}) is None
    assert EV.plausible({"status": "ok", "tests": []}) is None


def test_final_records_prefers_ok(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    lines = ['{"call_id": "c1", "attempt": 1, "status": "technical_failure"}',
             '{"call_id": "c1", "attempt": 2, "status": "ok"}',
             '{"call_id": "c2", "attempt": 1, "status": "technical_failure"}',
             '{"call_id": "c2", "attempt": 2, "status": "technical_failure"}']
    (raw / "main_calls.jsonl").write_text("\n".join(lines) + "\n")
    monkeypatch.setattr(EV, "RAW", raw)
    f = EV.final_records()
    assert f["c1"]["attempt"] == 2 and f["c1"]["status"] == "ok"
    assert f["c2"]["attempt"] == 2 and f["c2"]["status"] == "technical_failure"


def test_promise_label_lenient_rule():
    assert EV.promise_label("NF\n\nThe requirement specifies a time constraint.") == "NF"
    assert EV.promise_label("**F**\nBecause it describes behaviour.") == "F"
    assert EV.promise_label("  F.  \nexplanation") == "F"
    assert EV.promise_label("Functional requirement") is None      # not a bare label
    assert EV.promise_label("The answer is NF") is None             # label not on its own first line
    assert EV.promise_label("") is None


def test_promise_label_at_end():
    assert EV.promise_label('The requirement is: "x".\n\nIt describes behaviour.\n\nLabel: F') == "F"
    assert EV.promise_label("The provided requirement is: \"x\".\n\nIt is a constraint.\n\nTherefore, the label is: NF") == "NF"
    assert EV.promise_label("Reasoning...\nNF") == "NF"
    assert EV.promise_label("It is functional.\nThis is non-functional overall.") is None   # no inference from wording
    assert EV.promise_label("Label: maybe F") is None
