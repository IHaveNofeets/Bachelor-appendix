#!/bin/bash
cd /e/websiteAPI
for v in 0 10 16; do
  evals/run_variant.sh s_default_v${v}_hard40 prompts/default-v${v}.txt hard40 claude-sonnet-5-5 > /dev/null 2>&1
  evals/run_variant.sh s_bbox_v${v}_hard40 prompts/default-bbox-v${v}.txt hard40 claude-sonnet-5-5 --only-bbox > /dev/null 2>&1
  echo "$(date +%H:%M) finished sonnet v${v} hard40" >> evals/logs/mid_progress.txt
done
evals/run_variant.sh o_default_v10_hard40 prompts/default-v10.txt hard40 claude-opus-5-5 > /dev/null 2>&1
evals/run_variant.sh o_bbox_v10_hard40 prompts/default-bbox-v10.txt hard40 claude-opus-5-5 --only-bbox > /dev/null 2>&1
echo "$(date +%H:%M) MID BATCH DONE" >> evals/logs/mid_progress.txt
