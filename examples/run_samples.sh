#!/usr/bin/env bash
# 依次提交预检与分桶规划样例。
# 用法: ./examples/run_samples.sh [BASE_URL]   （默认 http://localhost:8000）
#
# 01~04 走 POST /precheck，05~06 走 POST /bucket-plan（按文件名前缀判断）。
set -euo pipefail

BASE="${1:-http://localhost:8000}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

for f in "$HERE"/*.json; do
  case "$(basename "$f")" in
    0[56]_*) endpoint="bucket-plan" ;;
    *)       endpoint="precheck" ;;
  esac
  echo "=== $(basename "$f")  ->  POST /$endpoint ==="
  curl -sS -X POST "$BASE/$endpoint" \
    -H 'Content-Type: application/json' \
    --data @"$f" | python3 -m json.tool --no-ensure-ascii
  echo
done
