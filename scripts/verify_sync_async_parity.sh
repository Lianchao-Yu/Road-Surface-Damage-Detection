#!/usr/bin/env bash
# Verifies that the synchronous and asynchronous video pipelines produce the
# same detections for every frame of the same video/engine.
#
# usage:
#   scripts/verify_sync_async_parity.sh <road_damage_video> \
#       <road_damage_async> <compare_detections>
#
# Optional environment overrides: VIDEO, ENGINE, MAX_FRAMES, SLOTS, CONF, IOU.
#
# exit codes: 0 = parity, 1 = mismatch, 2 = usage error, 77 = fixtures missing
# (77 is registered as CTest SKIP_RETURN_CODE).
set -euo pipefail

if [[ $# -ne 3 ]]; then
    echo "usage: $0 <road_damage_video> <road_damage_async> <compare_detections>" >&2
    exit 2
fi

SYNC_BIN=$1
ASYNC_BIN=$2
CMP_BIN=$3

REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
VIDEO=${VIDEO:-"$REPO_DIR/dataset/video/uniform/test1_720p.mp4"}
ENGINE=${ENGINE:-"$REPO_DIR/models/best.engine"}
MAX_FRAMES=${MAX_FRAMES:-0}
SLOTS=${SLOTS:-2}
CONF=${CONF:-0.25}
IOU=${IOU:-0.45}

for bin in "$SYNC_BIN" "$ASYNC_BIN" "$CMP_BIN"; do
    if [[ ! -x "$bin" ]]; then
        echo "skip: missing or non-executable binary $bin" >&2
        exit 77
    fi
done
if [[ ! -f "$VIDEO" ]]; then
    echo "skip: missing video $VIDEO" >&2
    exit 77
fi
if [[ ! -f "$ENGINE" ]]; then
    echo "skip: missing engine $ENGINE" >&2
    exit 77
fi

TMP_DIR=$(mktemp -d)
trap 'rm -rf "$TMP_DIR"' EXIT

SYNC_JSONL=$TMP_DIR/sync.jsonl
ASYNC_JSONL=$TMP_DIR/async.jsonl

echo "sync : $(basename "$SYNC_BIN")"
"$SYNC_BIN" --video "$VIDEO" --engine "$ENGINE" --conf "$CONF" --iou "$IOU" \
    --max-frames "$MAX_FRAMES" --no-write --dump-detections "$SYNC_JSONL" \
    >/dev/null

echo "async: $(basename "$ASYNC_BIN") (slots=$SLOTS)"
"$ASYNC_BIN" --video "$VIDEO" --engine "$ENGINE" --conf "$CONF" --iou "$IOU" \
    --max-frames "$MAX_FRAMES" --slots "$SLOTS" --no-write \
    --dump-detections "$ASYNC_JSONL" >/dev/null

"$CMP_BIN" --left "$SYNC_JSONL" --right "$ASYNC_JSONL"
