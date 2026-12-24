#!/usr/bin/env bash
pkill -9 -f 'vllm serve' 2>/dev/null || true
pkill -9 -f 'vllm_omni' 2>/dev/null || true
pkill -9 -f 'resource_tracker' 2>/dev/null || true
pkill -9 -f 'v1_4card_mxfp8_only' 2>/dev/null || true
pkill -9 -f 'run_8card_5_10' 2>/dev/null || true
sleep 1
echo "vllm_count=$(ps -eo args | grep -F 'vllm serve' | grep -v grep | wc -l)"
ps -eo pid,args | grep -E 'vllm|sglang' | grep -v grep | head -5 || true
