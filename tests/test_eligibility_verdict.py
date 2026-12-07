from pilot.eligibility import bugsinpy_verdict


def res(codes, out=""):
    return {"status": "ok", "tests": [{"repeat": r, "index": i, "exit_code": c, "output_tail": out}
                                      for r, row in enumerate(codes, 1) for i, c in enumerate(row)]}


def test_eligible():
    assert bugsinpy_verdict(res([[1], [1]]), res([[0], [0]]), 2)[0]


def test_fixed_fails():
    ok, why = bugsinpy_verdict(res([[1], [1]]), res([[1], [0]]), 2)
    assert not ok and "fixed" in why


def test_not_reproduced():
    assert not bugsinpy_verdict(res([[0], [0]]), res([[0], [0]]), 2)[0]


def test_flaky_buggy():
    assert not bugsinpy_verdict(res([[1, 0], [0, 1]]), res([[0, 0], [0, 0]]), 2)[0]


def test_command_not_found_never_eligible():
    ok, why = bugsinpy_verdict(res([[127], [127]], "pytest: command not found"), res([[0], [0]]), 2)
    assert not ok and "no environment" in why


def test_harness_error():
    assert not bugsinpy_verdict({"status": "error", "failed_stage": "checkout"}, res([[0], [0]]), 2)[0]
