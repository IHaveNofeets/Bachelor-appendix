#!/bin/bash
cd /e/websiteAPI
M=claude-opus-5-5
evals/run_variant.sh o_default_v0_hard40 prompts/default-v0.txt hard40 $M > /dev/null 2>&1
echo "$(date +%H:%M) finished o_default_v0_hard40" >> evals/logs/opus_progress.txt
evals/run_variant.sh o_default_v16_hard40 prompts/default-v16.txt hard40 $M > /dev/null 2>&1
echo "$(date +%H:%M) finished o_default_v16_hard40" >> evals/logs/opus_progress.txt
evals/run_variant.sh o_bbox_v0_hard40 prompts/default-bbox-v0.txt hard40 $M --only-bbox > /dev/null 2>&1
echo "$(date +%H:%M) finished o_bbox_v0_hard40" >> evals/logs/opus_progress.txt
evals/run_variant.sh o_bbox_v16_hard40 prompts/default-bbox-v16.txt hard40 $M --only-bbox > /dev/null 2>&1
echo "$(date +%H:%M) finished o_bbox_v16_hard40" >> evals/logs/opus_progress.txt
echo "$(date +%H:%M) OPUS BATCH DONE" >> evals/logs/opus_progress.txt
