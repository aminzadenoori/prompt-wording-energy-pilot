from pilot.bugsinpy import analyse_patch

SRC = '''import os


class K:
    @staticmethod
    def f(x):
        y = x + 1
        return y

    def g(self):
        def inner():
            return 1
        return inner()


def h():
    return 2
'''

def diff(hunks):
    return "--- a/pkg/mod.py\n+++ b/pkg/mod.py\n" + hunks


def test_single_method():
    p = diff("@@ -7,2 +7,2 @@\n-        y = x + 1\n+        y = x + 2\n         return y\n")
    r = analyse_patch(p, lambda _: SRC)
    assert r["eligible"] and r["qualname"] == "K.f" and r["start"] == 5 and r["end"] == 8


def test_two_functions_rejected():
    p = diff("@@ -7,1 +7,1 @@\n-        y = x + 1\n+        y = x + 2\n"
             "@@ -18,1 +18,1 @@\n-    return 2\n+    return 3\n")
    assert not analyse_patch(p, lambda _: SRC)["eligible"]


def test_nested_function():
    p = diff("@@ -12,1 +12,1 @@\n-            return 1\n+            return 0\n")
    r = analyse_patch(p, lambda _: SRC)
    assert r["qualname"] == "K.g.inner" and r["nested_in"] == "K.g"


def test_module_level_insertion_rejected():
    p = diff("@@ -1,1 +1,2 @@\n import os\n+import sys\n")
    assert not analyse_patch(p, lambda _: SRC)["eligible"]


def test_test_file_rejected():
    p = "--- a/tests/test_mod.py\n+++ b/tests/test_mod.py\n@@ -1,1 +1,1 @@\n-a\n+b\n"
    assert not analyse_patch(p, lambda _: SRC)["eligible"]
