#!/bin/bash
# usage: run_variant.sh NAME PROMPT SET MODEL [extra run.py flags...]   (SET = devA | holdB | path to a samples file)
NAME=$1; PROMPT=$2; SET=$3; MODEL=$4; shift 4
case "$SET" in devA|holdB|devH|holdH|hard40) FILE=evals/$SET.txt;; *) FILE=$SET;; esac
cd /e/websiteAPI
.venv/Scripts/python.exe -u run.py run --test-name "$NAME" --prompt-file "$PROMPT" --samples-file "$FILE" --model "$MODEL" \
  --max-tests all --autolimit --autolimit-safety 0.2 --concurrency 3 "$@" > "evals/logs/$NAME.log" 2>&1
tail -3 "evals/logs/$NAME.log"
