#!/bin/bash
# Default container command: IMM-LIO on the NCLT 2012-02-02 prefix bag, ATE vs. ground truth.
# Env: BAG (default /data/nclt/nclt_2012-02-02_head.bag), GT (default /data/nclt/groundtruth_2012-02-02.csv),
#      RATE (1.0), OUT (/data/out/immlio_<date>), ATE_MAX (PASS threshold on ATE RMSE, default 2.0 m)
set -u
BAG=${BAG:-/data/nclt/nclt_2012-02-02_head.bag}
GT=${GT:-/data/nclt/groundtruth_2012-02-02.csv}
RATE=${RATE:-1.0}; ATE_MAX=${ATE_MAX:-2.0}
OUT=${OUT:-/data/out/immlio_$(date +%Y%m%d_%H%M%S)}
if [ ! -f "$BAG" ]; then echo "[demo] bag $BAG not found (see Dockerfile header for docker/fetch_nclt.sh)"; echo "[demo] RESULT: FAIL"; exit 1; fi
/opt/demo/run_one.sh "$BAG" "$OUT" "$RATE"
ARGS=""; [ -f "$GT" ] && ARGS="--nclt-gt $GT"
python3 /opt/demo/analyze.py "$OUT" $ARGS --json "$OUT/summary.json" --ate-max "$ATE_MAX"
