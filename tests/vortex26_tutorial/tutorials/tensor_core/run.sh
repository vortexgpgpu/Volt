#!/bin/bash
# Tutorial 7.4: tensor-core (TCU), wgmma and DXA support in CuPBoP on Vortex 3.0
# (docs/7.4.tutorial_tensor_core.md).
#
#   ./run.sh            # all three experiments
#   ./run.sh paths      # E1: every tensor example at its default size (correctness + instruction mix)
#   ./run.sh n64        # E2: one 64x64x64 GEMM through SIMT / WMMA / wgmma, with and without DXA
#                       #     (sgemm_tcu_dxa stages its tiles with SIMT loads into __shared__: no DXA,
#                       #      despite the name; the DXA versions are sgemm_dxa and sgemm_wgmma_dxa)
#   ./run.sh lto        # E3: CUPBOP_LTO=0 vs 1 on the WMMA path
#
# Everything runs on the TCU+DXA SimX build ($VORTEX_PATH_TCU, VORTEX_CONFIGS_TCU), built on first use.
# Results: logs/<experiment>.csv, one log per run in logs/.
set -o pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common.sh"
ISA="python3 $HERE/../isa_count.py"
LOG_DIR=$HERE/logs; mkdir -p "$LOG_DIR"
EXPS=${*:-"paths n64 lto"}
FAILS=0

tut_banner "TCU + DXA SimX ($VORTEX_PATH_TCU)"
SLURM_CPUS_PER_TASK=$JOBS cupbop_v3_ensure_simx "$VORTEX_PATH_TCU" "$VORTEX_CONFIGS_TCU" || exit 1
# every run below (also the SIMT baseline) uses the same TCU+DXA hardware configuration
export VORTEX_PATH=$VORTEX_PATH_TCU VORTEX_CONFIGS="$VORTEX_CONFIGS_TCU"
export LD_LIBRARY_PATH=$VORTEX_PATH/sw/runtime:$LD_LIBRARY_PATH

HDR="example,variant,result,instrs,cycles,tcu_mma,tcu_mma_sp,tcu_ld,dxa,vote,shfl,split_join,barrier"
# run_one <csv> <example> <variant label> [make VAR=value ...]
run_one() {
  local csv=$1 ex=$2 label=$3; shift 3
  TUT_MAKE_ARGS=("$@")
  local log=$LOG_DIR/${ex}_${label// /_}.log
  tut_run_cupbop_example "$ex" 2 1 "$log"
  local isa; isa=$($ISA "$CuPBoP_PATH/examples/$ex/kernel.dump" --csv 2>/dev/null)
  echo "$ex,$label,$TUT_RESULT,$TUT_INSTRS,$TUT_CYCLES,$isa" >> "$csv"
  IFS=, read -r mma sp ld dxa _ <<< "$isa"
  printf "%-18s %-22s %-5s instrs=%-9s cycles=%-9s tcu_mma=%-3s dxa=%s\n" \
         "$ex" "$label" "$TUT_RESULT" "${TUT_INSTRS:--}" "${TUT_CYCLES:--}" "$mma" "$dxa"
  [ "$TUT_RESULT" = PASS ] || FAILS=$((FAILS + 1))
  TUT_MAKE_ARGS=()
}

for exp in $EXPS; do
  case $exp in
  paths)
    tut_banner "E1: CUDA tensor paths -> Vortex TCU / DXA (default sizes)"
    csv=$LOG_DIR/paths.csv; echo "$HDR" > "$csv"
    run_one "$csv" sgemm_tcu        "wmma f16"
    # (sgemm_tcu_bf16 is not run: the WMMA path lowers f16 only in this CuPBoP version,
    #  the translator stops with "only f16 inputs are lowered on the wmma path")
    run_one "$csv" sgemm_wgmma      "wgmma f16"
    run_one "$csv" sgemm_wgmma_bf16 "wgmma bf16"
    run_one "$csv" sgemm_dxa        "SIMT + DXA"
    run_one "$csv" sgemm_tcu_dxa    "wmma + smem staging"
    run_one "$csv" sgemm_wgmma_dxa  "wgmma + DXA"
    ;;
  n64)
    tut_banner "E2: 64x64x64 GEMM: SIMT vs WMMA vs wgmma, global loads vs DXA"
    csv=$LOG_DIR/n64.csv; echo "$HDR" > "$csv"
    run_one "$csv" sgemm            "SIMT"               CI_RUN_ARGS="-n 64 -b16x16"
    run_one "$csv" sgemm_tcu        "wmma"               CI_RUN_ARGS="-n 64"
    run_one "$csv" sgemm_tcu_dxa    "wmma + smem staging" CI_RUN_ARGS="-n 64"
    run_one "$csv" sgemm_wgmma      "wgmma"              CI_RUN_ARGS="-n 64"
    run_one "$csv" sgemm_wgmma_dxa  "wgmma + DXA 1-stage" CI_RUN_ARGS="-n 64" EXTRA_CLANG_FLAGS=-DDXA_STAGES=1
    run_one "$csv" sgemm_wgmma_dxa  "wgmma + DXA 2-stage" CI_RUN_ARGS="-n 64" EXTRA_CLANG_FLAGS=-DDXA_STAGES=2
    ;;
  lto)
    tut_banner "E3: device-runtime LTO on the WMMA path (64x64x64)"
    csv=$LOG_DIR/lto.csv; echo "$HDR" > "$csv"
    run_one "$csv" sgemm_tcu "CUPBOP_LTO=0" CI_RUN_ARGS="-n 64" CUPBOP_LTO=0
    run_one "$csv" sgemm_tcu "CUPBOP_LTO=1" CI_RUN_ARGS="-n 64" CUPBOP_LTO=1
    ;;
  *) echo "unknown experiment: $exp (paths | n64 | lto)"; exit 1 ;;
  esac
done

echo
echo "results: $LOG_DIR/*.csv"
[ $FAILS -eq 0 ] && echo "ALL PASSED" || { echo "$FAILS run(s) FAILED"; exit 1; }
