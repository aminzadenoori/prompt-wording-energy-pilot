#!/bin/bash
# BugsInPy harness, run INSIDE bugsinpy.sif:
#   apptainer exec --cleanenv -B <workspace>:/workspace -B <workspace>/BugsInPy:/home/bugsinpy \
#       containers/bugsinpy.sif bash /workspace/harness.sh PROJECT BUG VERSION RUN_ID TEST_REPEATS [REPLACEMENT REL_PATH]
#
# Steps (replicating bugsinpy-compile/-test with three documented changes):
#   1. interpreter = bug.info python_version from conda-forge (pre-created in /workspace/pythons by
#      `setup`); upstream uses the image's Python 3.12 for every bug;
#   2. per-run HOME, PYTHONPATH exported from bug.info `pythonpath` (upstream appends to a shared ~/.bashrc);
#   3. each run_test.sh command is judged by its EXIT CODE (upstream greps output for "OK"/"pass").
#   bugsinpy-checkout is used unchanged; GitHub clones are redirected to local mirrors via git insteadOf.
# Writes /workspace/runs/RUN_ID/result.json.
set -u
P=$1; B=$2; V=$3; RID=$4; REPEATS=${5:-2}; REPL=${6:-}; RELPATH=${7:-}
RUN=/workspace/runs/$RID
chmod -R u+w "$RUN" 2>/dev/null; rm -rf "$RUN"; mkdir -p "$RUN/home" "$RUN/co"
export HOME=$RUN/home
BUGDIR=/home/bugsinpy/projects/$P/bugs/$B
kv() { grep -E "^$1=" "$2" | head -1 | cut -d'"' -f2; }
PYREQ=$(kv python_version "$BUGDIR/bug.info")
PYUSED=$(cat "/workspace/pythons/resolved/$PYREQ" 2>/dev/null || echo "")
URL=$(kv github_url "/home/bugsinpy/projects/$P/project.info")
T0=$(date +%s)
status="ok"; stage=""
jesc() { python3 -c 'import json,sys; print(json.dumps(sys.stdin.read()))'; }
finish() {
  local tests_json=${1:-[]}
  cat > "$RUN/result.json" <<EOF
{"project": "$P", "bug": "$B", "version": $V, "run_id": "$RID", "status": "$status", "failed_stage": "$stage",
 "python_requested": "$PYREQ", "python_used": "$PYUSED", "replacement": "$RELPATH",
 "seconds": $(( $(date +%s) - T0 )), "tests": $tests_json,
 "checkout_log_tail": $(tail -c 1500 "$RUN/checkout.log" 2>/dev/null | jesc),
 "compile_log_tail": $(tail -c 3000 "$RUN/compile.log" 2>/dev/null | jesc)}
EOF
  exit 0
}
[ -n "$PYUSED" ] || { status="error"; stage="python ($PYREQ not provisioned)"; finish; }
export PATH=/workspace/pythons/$PYUSED/bin:$PATH

# --- checkout (unchanged BugsInPy script; clone redirected to the local mirror)
for u in "$URL" "${URL%/}" "${URL%/}/"; do git config --global url."/workspace/mirrors/$P.git".insteadOf "$u"; done
git config --global advice.detachedHead false
bugsinpy-checkout -p "$P" -i "$B" -v "$V" -w "$RUN/co" > "$RUN/checkout.log" 2>&1
WD=$RUN/co/$P
[ -f "$WD/bugsinpy_run_test.sh" ] || { status="error"; stage="checkout"; finish; }
cd "$WD"

# --- optional replacement of the repair-location file (evaluation of model patches)
if [ -n "$REPL" ]; then
  cp "$REPL" "$WD/$RELPATH" || { status="error"; stage="replacement"; finish; }
fi

# --- compile (as bugsinpy-compile: venv, pip install each requirement, setup.sh lines, requirements again)
{
  python3 -m venv env && source env/bin/activate || exit 90
  dos2unix bugsinpy_requirements.txt 2>/dev/null
  pip_fail=0
  install_reqs() { sed -e '/^\s*#.*$/d' -e '/^\s*$/d' bugsinpy_requirements.txt | while read -r req || [ -n "$req" ]; do
      # word-split the line (as `pip install -r` would): upstream xargs -I passes "-e git+URL" as ONE
      # argument, which pip rejects; editable self-installs (e.g. black) then never happen.
      pip install --disable-pip-version-check -q $req || echo "PIP_FAIL $req"; done; }
  [ -s bugsinpy_requirements.txt ] && install_reqs
  if [ -f bugsinpy_setup.sh ]; then
    sed -e 's/\r//g' bugsinpy_setup.sh | while IFS= read -r line || [ -n "$line" ]; do
      [ -n "$line" ] && { echo "SETUP: $line"; $line || echo "SETUP_FAIL $line"; }; done
  fi
  [ -s bugsinpy_requirements.txt ] && install_reqs
  python -V
} > "$RUN/compile.log" 2>&1
[ -x env/bin/python ] || { status="error"; stage="compile (venv)"; finish; }
source env/bin/activate

# --- PYTHONPATH from bug.info (relative to the checkout parent, as in bugsinpy-compile)
PPATH=$(kv pythonpath "$BUGDIR/bug.info")
if [ -n "$PPATH" ]; then
  pp=""; IFS=';' read -r -a parts <<< "$PPATH"
  for p in "${parts[@]}"; do [ -n "$p" ] && pp="$pp:$RUN/co/$p"; done
  export PYTHONPATH="${pp:1}${PYTHONPATH:+:$PYTHONPATH}"
fi

# --- tests: every run_test.sh command, REPEATS times, judged by exit code
tests="["
first=1
for rep in $(seq 1 "$REPEATS"); do
  idx=0
  while IFS= read -r cmd || [ -n "$cmd" ]; do
    cmd=$(echo "$cmd" | sed -e 's/\r//g')
    [ -z "$cmd" ] && continue
    out="$RUN/test_r${rep}_c${idx}.log"
    timeout 900 bash -c "$cmd" > "$out" 2>&1; rc=$?
    [ $first -eq 1 ] && first=0 || tests="$tests,"
    tests="$tests{\"repeat\": $rep, \"index\": $idx, \"command\": $(printf '%s' "$cmd" | jesc), \"exit_code\": $rc, \"output_tail\": $(tail -c 1200 "$out" | jesc)}"
    idx=$((idx+1))
  done < bugsinpy_run_test.sh
done
tests="$tests]"
finish "$tests"
