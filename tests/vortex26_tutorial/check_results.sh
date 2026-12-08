#!/bin/bash
# Compare test results with the reference results of the Volt v1.2 build (expected/*.csv).
#
#   ./check_results.sh                          # the newest logs/opencl_*, logs/cuda_* and logs/triton_* results
#   ./check_results.sh logs/triton_<time> ...   # given result directories (or their results.csv)
#
# The reference comes from the default ./build.sh and the default run_opencl.sh, run_cuda.sh and run_triton.sh settings, so
# compare runs made with those settings. A test fails the check when its result differs from the reference (PASS/FAIL and,
# for Triton, the verdict of the case). Instruction and cycle counts are reported too: SimX is deterministic, so the same
# build gives the same counts. The PyTorch cases (torch_*) can move by up to TOL percent (default 2) between runs. Larger
# moves, and moves of any other case, are listed. Tests that were not run are counted, not failed.
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP=$SCRIPT_DIR/expected
TOL=${TOL:-2}

if [ $# -eq 0 ]; then
  for s in opencl cuda triton; do
    d=$(ls -d "$SCRIPT_DIR"/logs/${s}_* 2>/dev/null | tail -1)
    [ -n "$d" ] && set -- "$@" "$d"
  done
fi
[ $# -gt 0 ] || { echo "No results under logs/: run run_opencl.sh, run_cuda.sh and run_triton.sh first."; exit 1; }

rc=0
for r in "$@"; do
  [ -d "$r" ] && r=$r/results.csv
  [ -f "$r" ] || { echo "missing: $r"; rc=1; continue; }
  suite=$(basename "$(dirname "$r")"); suite=${suite%%_*}
  [ -f "$EXP/$suite.csv" ] || { echo "no reference for $r (expected/$suite.csv)"; rc=1; continue; }
  awk -F, -v suite="$suite" -v run="$(basename "$(dirname "$r")")" -v tol="$TOL" '
    function col(f, name) { return ((f, name) in H) ? H[f, name] : 0 }
    function key(f, line,   a, k, i) {
      split(line, a, ","); k = ""
      for (i = 1; i <= NK; i++) k = k (i > 1 ? "," : "") a[col(f, KN[i])]
      return k
    }
    FNR == 1 {
      f++
      for (i = 1; i <= NF; i++) H[f, $i] = i
      if (f == 1)   # key columns: the reference columns that are not results or counts
        for (i = 1; i <= NF; i++)
          if ($i !~ /^(result|verdict|expect|instrs|cycles)$/) KN[++NK] = $i
      next
    }
    f == 1 { k = key(1, $0); E[k] = $0; ord[++n] = k; next }
    f == 2 { k = key(2, $0); R[k] = $0; if (!(k in E)) extra++ }
    END {
      split("result verdict", RC, " "); split("instrs cycles", CC, " ")
      for (j = 1; j <= n; j++) {
        k = ord[j]
        if (!(k in R)) { notrun++; continue }
        split(E[k], e, ","); split(R[k], v, ",")
        bad = ""
        for (c = 1; c <= 2; c++) {
          ce = col(1, RC[c]); cr = col(2, RC[c])
          if (ce && cr && e[ce] != v[cr]) bad = bad sprintf(" %s=%s (reference %s)", RC[c], v[cr], e[ce])
        }
        if (bad != "") { mism++; msg = msg sprintf("  DIFFERENT RESULT %s:%s\n", k, bad); continue }
        same++
        for (c = 1; c <= 2; c++) {
          ce = col(1, CC[c]); cr = col(2, CC[c])
          if (!ce || !cr || e[ce] == "") continue
          nc[c]++
          if (v[cr] == e[ce]) { eq[c]++; continue }
          d = (v[cr] - e[ce]) * 100 / e[ce]
          if (k ~ /^torch_/ && d <= tol && d >= -tol) { tl[c]++; tlist[c] = tlist[c] sprintf(" %s %+.2f%%", k, d); continue }
          mv[c]++; msg = msg sprintf("  %s %s: %s, reference %s (%+.2f%%)\n", CC[c], k, v[cr], e[ce], d)
        }
      }
      line = sprintf("%-7s %s: results as in the reference %d/%d", suite, run, same, n)
      if (mism)   line = line sprintf(", DIFFERENT %d", mism)
      if (notrun) line = line sprintf(", not run %d", notrun)
      if (extra)  line = line sprintf(", not in the reference %d", extra)
      for (c = 1; c <= 2; c++)
        if (nc[c]) {
          line = line sprintf("; %s same %d/%d", CC[c], eq[c], nc[c])
          if (tl[c]) line = line sprintf(", within %s%% %d (%s)", tol, tl[c], substr(tlist[c], 2))
          if (mv[c]) line = line sprintf(", moved %d", mv[c])
        }
      print line
      printf "%s", msg
      exit (mism > 0)
    }' "$EXP/$suite.csv" "$r" || rc=1
done
exit $rc
