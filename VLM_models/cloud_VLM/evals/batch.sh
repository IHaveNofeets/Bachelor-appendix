#!/bin/bash
# usage: batch.sh MODELTAG MODEL SET v1 v2 ...   -> runs default-vN and default-bbox-vN (in parallel) on SET for every N
TAG=$1; MODEL=$2; SET=$3; shift 3
cd /e/websiteAPI
for v in "$@"; do
  evals/run_variant.sh ${TAG}_default_v${v}_${SET} prompts/default-v${v}.txt $SET $MODEL > /dev/null 2>&1 &
  evals/run_variant.sh ${TAG}_bbox_v${v}_${SET} prompts/default-bbox-v${v}.txt $SET $MODEL --only-bbox > /dev/null 2>&1 &
  wait
  echo "$(date +%H:%M) finished ${TAG} v${v} on ${SET}" >> evals/logs/batch_progress.txt
done
echo "$(date +%H:%M) BATCH DONE ${TAG} $*" >> evals/logs/batch_progress.txt
