#!/bin/bash
cd /e/websiteAPI
M=claude-opus-5-5
evals/run_variant.sh o_default_v21_hard40 prompts/default-v21.txt hard40 $M > /dev/null 2>&1
evals/run_variant.sh o_bbox_v21_hard40 prompts/default-bbox-v21.txt hard40 $M --only-bbox > /dev/null 2>&1
echo "$(date +%H:%M) OPUS V21 DONE" >> evals/logs/opus_progress.txt
