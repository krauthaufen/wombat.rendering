#!/bin/bash
# remote-run.sh <ssh host> <remote cdp port> <label> <what: bench|suite-webgpu|suite-webgl2> [env…]
# Runs the benchmark or the browser suite of wombat.rendering in a browser on another machine
# (already started there with its CDP port open), through ssh port forwards.
host=$1; rport=$2; label=$3; what=$4; shift 4
# PW=1: the remote port is a Playwright Firefox server (ws path /wb), not CDP
S=$(cd "$(dirname "$0")" && pwd)
OUT=${OUT:-/tmp/wombat-remote-bench}; mkdir -p $OUT
# the probe page, on the same forwarded port the remote browser sees as localhost:8765
(cd $S/probe && python3 -m http.server 8765 --bind 127.0.0.1 >/dev/null 2>&1 &)
lport=$((19000 + RANDOM % 900)); vport=$((63400 + RANDOM % 400))
ssh -f -N -o ExitOnForwardFailure=yes -L $lport:127.0.0.1:$rport -R $vport:127.0.0.1:$vport -R 8765:127.0.0.1:8765 $host || exit 1
trap "pkill -f 'L $lport:127.0.0.1:$rport'; pkill -f 'http.server 8765'" EXIT
cd ~/projects/wombat.rendering
# WebGPU can take some seconds after the browser starts
[ -n "$PW$NOGPU" ] || for i in $(seq 30); do timeout 30 node $S/probe.cjs $lport 2>/dev/null | grep -q '"webgpu-high-performance": "' && break; sleep 3; done
export WOMBAT_CDP_URL=http://127.0.0.1:$lport WOMBAT_BENCH_PORT=$vport
[ -n "$PW" ] && export WOMBAT_PW_WS=ws://127.0.0.1:$lport/wb
for kv in "$@"; do export "$kv"; done
case $what in
  bench) ;;
  suite-webgpu) export WOMBAT_BENCH_SUITE=1 ;;
  suite-webgl2) export WOMBAT_BENCH_SUITE=1 VITE_BACKEND=webgl2 ;;
esac
timeout ${TMO:-1500} npx vitest run --config vitest.bench.cdp.config.ts $FILE 2>&1 | grep -v 'externalized\|unknown test' > $OUT/res-$label-$what.log
grep -E '^BENCH|Test Files|     Tests|^ ❯ .*failed' $OUT/res-$label-$what.log | cut -c1-900
