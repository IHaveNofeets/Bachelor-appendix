#!/bin/bash
cd /e/websiteAPI
M=claude-opus-5-5
evals/run_variant.sh o_default_v16_devA prompts/default-v16.txt devA $M > /dev/null 2>&1
echo "$(date +%H:%M) finished o_default_v16_devA" >> evals/logs/opus_progress.txt
evals/run_variant.sh o_bbox_v0_devA prompts/default-bbox-v0.txt devA $M --only-bbox > /dev/null 2>&1
echo "$(date +%H:%M) finished o_bbox_v0_devA" >> evals/logs/opus_progress.txt
evals/run_variant.sh o_bbox_v16_devA prompts/default-bbox-v16.txt devA $M --only-bbox > /dev/null 2>&1
echo "$(date +%H:%M) OPUS DEVA DONE" >> evals/logs/opus_progress.txt
