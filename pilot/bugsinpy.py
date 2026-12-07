"""BugsInPy single-function candidate detection (diff hunks -> buggy-file AST spans)."""
from __future__ import annotations

import ast
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from unidiff import PatchSet

TEST_PATH = re.compile(r"(^|/)(tests?|testing)(/|$)|(^|/)test_[^/]*\.py$|_tests?\.py$|(^|/)conftest\.py$")


def read_kv(path: Path) -> dict:
    out = {}
    for line in path.read_text(errors="replace").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip('"')
    return out


def resolve_sha(github_url: str, commit: str, cache: Path) -> str:
    """BugsInPy sometimes stores abbreviated SHAs; resolve them once via the GitHub API (cached)."""
    if len(commit) == 40:
        return commit
    import json
    owner_repo = github_url.rstrip("/").removeprefix("https://github.com/").removesuffix(".git")
    f = cache / "_sha_resolution.json"
    known = json.loads(f.read_text()) if f.exists() else {}
    key = f"{owner_repo}@{commit}"
    mirror = cache.parent / f"mirror-{owner_repo.split('/')[-1]}"
    if key not in known and mirror.exists():  # local blobless mirror: no API rate limit
        import subprocess
        known[key] = subprocess.check_output(["git", "-C", str(mirror), "rev-parse", "--verify",
                                              commit + "^{commit}"], text=True).strip()
    if key not in known:
        data = json.load(urllib.request.urlopen(f"https://api.github.com/repos/{owner_repo}/commits/{commit}",
                                                timeout=30))
        known[key] = data["sha"]
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(known, indent=1, sort_keys=True))
    return known[key]


def _get(url: str, tries: int = 3) -> bytes:
    for attempt in range(tries):
        try:
            return urllib.request.urlopen(url, timeout=30).read()
        except urllib.error.HTTPError as e:
            if e.code == 404 or attempt == tries - 1:
                raise
        except Exception:
            if attempt == tries - 1:
                raise
        time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


def fetch_buggy_file(github_url: str, commit: str, relpath: str, cache: Path) -> str:
    """Fetch by the SHA as given; resolve an abbreviated SHA via the API only if raw fetch 404s."""
    dest = cache / github_url.rstrip("/").split("/")[-1] / commit / relpath
    if not dest.exists():
        owner_repo = github_url.rstrip("/").removeprefix("https://github.com/").removesuffix(".git")
        try:
            data = _get(f"https://raw.githubusercontent.com/{owner_repo}/{commit}/{relpath}")
        except urllib.error.HTTPError as e:
            if e.code != 404 or len(commit) == 40:
                raise
            full = resolve_sha(github_url, commit, cache)
            data = _get(f"https://raw.githubusercontent.com/{owner_repo}/{full}/{relpath}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    return dest.read_text(encoding="utf-8", errors="surrogateescape")


class FuncSpan:
    def __init__(self, node, qualname, parent):
        self.node, self.qualname, self.parent = node, qualname, parent
        first = min([node.lineno] + [d.lineno for d in node.decorator_list])
        self.start, self.end, self.col = first, node.end_lineno, node.col_offset

    def contains(self, line: int) -> bool:
        return self.start <= line <= self.end


def function_spans(tree: ast.AST) -> list[FuncSpan]:
    spans: list[FuncSpan] = []

    def visit(node, prefix, parent):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                q = f"{prefix}.{child.name}" if prefix else child.name
                fs = FuncSpan(child, q, parent)
                spans.append(fs)
                visit(child, q, fs)
            elif isinstance(child, ast.ClassDef):
                visit(child, f"{prefix}.{child.name}" if prefix else child.name, parent)
            else:
                visit(child, prefix, parent)

    visit(tree, "", None)
    return spans


def chain(spans, line):
    """Enclosing functions of `line`, outermost first."""
    return sorted((s for s in spans if s.contains(line)), key=lambda s: (s.start, -s.end))


def analyse_patch(patch_text: str, get_source) -> dict:
    """Return {'eligible': bool, 'reason': str, 'file', 'qualname', 'start', 'end'}."""
    try:
        ps = PatchSet(patch_text)
    except Exception as e:  # noqa: BLE001
        return {"eligible": False, "reason": f"unparseable patch ({type(e).__name__})"}
    files = [f.path for f in ps]
    if len(files) != 1:
        return {"eligible": False, "reason": f"patch touches {len(files)} files: {';'.join(files)}"}
    pf = ps[0]
    if not pf.path.endswith(".py"):
        return {"eligible": False, "reason": f"patched file is not .py: {pf.path}"}
    if TEST_PATH.search(pf.path):
        return {"eligible": False, "reason": f"patched file is a test file: {pf.path}"}
    if pf.is_added_file or pf.is_removed_file:
        return {"eligible": False, "reason": "patch adds/removes a file"}
    try:
        src = get_source(pf.path)
    except Exception as e:  # noqa: BLE001
        return {"eligible": False, "reason": f"buggy file unavailable ({type(e).__name__})"}
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return {"eligible": False, "reason": f"buggy file does not parse with Python 3.12 ast ({e.msg})"}
    spans = function_spans(tree)

    touched: list[int] = []      # old-side lines removed/modified
    inserts: list[tuple[int, list[str]]] = []  # (preceding old line, added lines)
    for h in pf:
        prev_old = h.source_start - 1
        pending: list[str] = []
        for ln in h:
            if ln.is_removed:
                touched.append(ln.source_line_no)
                prev_old = ln.source_line_no
            elif ln.is_added:
                pending.append(ln.value)
            else:  # context
                if pending:
                    inserts.append((prev_old, pending))
                    pending = []
                prev_old = ln.source_line_no
        if pending:
            inserts.append((prev_old, pending))

    chains = [chain(spans, l) for l in touched]
    for prev, added in inserts:
        c = chain(spans, prev) if prev >= 1 else []
        # an insertion right after the last line of a function belongs to it only if indented inside it
        indents = [len(a) - len(a.lstrip()) for a in added if a.strip()]
        c = [s for s in c if not indents or min(indents) > s.col]
        if not c and indents:  # insertion right before a decorator/def line? check following line
            c2 = chain(spans, prev + 1)
            c = [s for s in c2 if min(indents) > s.col and s.start <= prev + 1]
        chains.append(c)
    if not chains:
        return {"eligible": False, "reason": "patch has no changed lines"}
    common = None
    for c in chains:
        ids = [id(s) for s in c]
        common = ids if common is None else [i for i in common if i in ids]
    deepest = [s for s in spans if id(s) in (common or [])]
    if not deepest:
        return {"eligible": False, "reason": "changes not confined to a single function"}
    fn = max(deepest, key=lambda s: (s.start, -s.end))
    if fn.parent is not None:
        # repair location = the nested function; keep it but record its parent
        pass
    return {"eligible": True, "reason": "single function", "file": pf.path, "qualname": fn.qualname,
            "start": fn.start, "end": fn.end, "nested_in": fn.parent.qualname if fn.parent else "",
            "n_hunks": len(pf), "changed_old_lines": len(touched),
            "added_lines": sum(len(a) for _, a in inserts)}
