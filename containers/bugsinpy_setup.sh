#!/bin/bash
# Run INSIDE bugsinpy.sif (same binds as the harness), serially, before any harness run.
#   setup.sh pythons "3.8.3 3.7.0 ..."   -> conda-forge interpreters in /workspace/pythons/<version>
#   setup.sh mirrors "proj=url ..."      -> bare git mirrors in /workspace/mirrors/<proj>.git
# Version rule: exact conda-forge version if available, else nearest patch release of the same
# minor version (ties -> lower). Requested -> used mapping written to /workspace/pythons/resolved/.
set -euo pipefail
mkdir -p /workspace/pythons/resolved /workspace/mirrors
case "$1" in
pythons)
  avail=$(micromamba search -c conda-forge --override-channels --json "python>=3.6,<3.9" | \
          python3 -c 'import sys,json; print(" ".join(sorted({p["version"] for p in json.load(sys.stdin)["result"]["pkgs"]})))')
  for req in $2; do
    used=$(python3 - "$req" "$avail" <<'PY'
import sys
req, avail = sys.argv[1], sys.argv[2].split()
if req in avail: print(req); raise SystemExit
mj, mn, pt = map(int, req.split("."))
same = [v for v in avail if v.count(".") == 2 and v.split(".")[:2] == [str(mj), str(mn)] and v.split(".")[2].isdigit()]
print(sorted(same, key=lambda v: (abs(int(v.split(".")[2]) - pt), int(v.split(".")[2])))[0])
PY
)
    if [ ! -x "/workspace/pythons/$used/bin/python" ]; then
      micromamba create -y -q -p "/workspace/pythons/$used" -c conda-forge --override-channels "python=$used" pip
    fi
    echo "$used" > "/workspace/pythons/resolved/$req"
    echo "$req -> $used : $(/workspace/pythons/$used/bin/python -V 2>&1)"
  done
  micromamba list -p /workspace/pythons/$used --json > /dev/null
  for d in /workspace/pythons/*/; do [ -x "$d/bin/python" ] && micromamba list -p "$d" --json > "$d/../$(basename $d).packages.json"; done
  ;;
mirrors)
  for kv in $2; do
    p=${kv%%=*}; url=${kv#*=}
    [ -d "/workspace/mirrors/$p.git" ] || git clone -q --mirror "$url" "/workspace/mirrors/$p.git"
    echo "$p mirror: $(git -C /workspace/mirrors/$p.git rev-parse HEAD 2>/dev/null) $(du -sh /workspace/mirrors/$p.git | cut -f1)"
  done
  ;;
esac
