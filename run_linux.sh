#!/usr/bin/env bash
# CERA on a Linux GPU server.
#   bash run_linux.sh setup   # once: venv, torch, requirements, GPU check
#   bash run_linux.sh step1   # about 1 hour: 600-instance decisive check
#   bash run_linux.sh step2   # about 10 to 14 hours: full runs (resumable)
#   bash run_linux.sh gulf    # about 9 hours: Gulf-question runs + dialect-shift evaluation (resumable)
#   bash run_linux.sh egy     # about 2 hours: Egyptian-question pilot (300 instances) + dialect-shift evaluation (resumable)
#   bash run_linux.sh rewrite # about 2 hours: each backbone rewrites the Gulf questions into MSA + evaluation (resumable)
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
export PYTHONUNBUFFERED=1

case "${1:-}" in
  setup)
    nvidia-smi
    df -h .
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -U pip
    pip install torch
    pip install -r requirements.txt
    python -c "import torch; ok=torch.cuda.is_available(); print('torch', torch.__version__, '| CUDA', ok, '|', torch.cuda.get_device_name(0) if ok else 'NO GPU')"
    ;;
  step1)
    source .venv/bin/activate
    [ -f data/benchmark.jsonl ] || python cera_arqa.py build-data --out data
    python cera_arqa.py judge --judge-model Qwen/Qwen2.5-14B-Instruct --load-4bit --limit 600
    python cera_arqa.py run --model Qwen/Qwen2.5-7B-Instruct --tag Qwen7B --limit 600
    python cera_arqa.py evaluate --tags Qwen7B --out results_check
    echo "STEP 1 DONE -> results_check/summary.json"
    ;;
  step2)
    source .venv/bin/activate
    [ -f data/benchmark.jsonl ] || python cera_arqa.py build-data --out data
    python cera_arqa.py judge --judge-model Qwen/Qwen2.5-14B-Instruct --load-4bit
    python cera_arqa.py run --model Qwen/Qwen2.5-7B-Instruct --tag Qwen7B
    python cera_arqa.py run --model humain-ai/ALLaM-7B-Instruct-preview --tag ALLaM7B
    python cera_arqa.py run --model Qwen/Qwen2.5-14B-Instruct --tag Qwen14B --load-4bit
    python cera_arqa.py evaluate --tags Qwen7B ALLaM7B Qwen14B --out results
    echo "STEP 2 DONE -> results/summary.json"
    ;;
  gulf)
    source .venv/bin/activate
    D=data_gulf/benchmark_gulf.jsonl
    [ -f "$D" ] || { echo "missing $D"; exit 1; }
    python cera_arqa.py judge --data $D --judge-model Qwen/Qwen2.5-14B-Instruct --load-4bit --out runs/judge_gulf.jsonl
    python cera_arqa.py run --data $D --model Qwen/Qwen2.5-7B-Instruct --tag Qwen7B_gulf
    python cera_arqa.py run --data $D --model humain-ai/ALLaM-7B-Instruct-preview --tag ALLaM7B_gulf
    python cera_arqa.py run --data $D --model Qwen/Qwen2.5-14B-Instruct --tag Qwen14B_gulf --load-4bit
    for M in Qwen7B ALLaM7B Qwen14B; do
      python cera_arqa.py evaluate-shift --data-tgt $D --tag-src $M --tag-tgt ${M}_gulf \
        --judge-tgt runs/judge_gulf.jsonl --out results_shift/$M
    done
    echo "GULF DONE -> results_shift/<model>/shift_summary.json"
    ;;
  rewrite)
    source .venv/bin/activate
    D=data_gulf/benchmark_gulf.jsonl
    python cera_arqa.py rewrite-msa --data $D --model Qwen/Qwen2.5-7B-Instruct --tag Qwen7B_gulf
    python cera_arqa.py rewrite-msa --data $D --model humain-ai/ALLaM-7B-Instruct-preview --tag ALLaM7B_gulf
    python cera_arqa.py rewrite-msa --data $D --model Qwen/Qwen2.5-14B-Instruct --tag Qwen14B_gulf --load-4bit
    for M in Qwen7B ALLaM7B Qwen14B; do
      python cera_arqa.py evaluate-shift --data-tgt $D --tag-src $M --tag-tgt ${M}_gulf \
        --judge-tgt runs/judge_gulf.jsonl --rewrite-tgt runs/${M}_gulf/rewrite.jsonl --out results_shift_rw/$M
    done
    echo "REWRITE DONE -> results_shift_rw/<model>/shift_summary.json"
    ;;
  egy)
    source .venv/bin/activate
    D=data_egy/benchmark_egy_pilot.jsonl
    [ -f "$D" ] || { echo "missing $D"; exit 1; }
    python cera_arqa.py judge --data $D --judge-model Qwen/Qwen2.5-14B-Instruct --load-4bit --out runs/judge_egy.jsonl
    python cera_arqa.py run --data $D --model Qwen/Qwen2.5-7B-Instruct --tag Qwen7B_egy
    python cera_arqa.py run --data $D --model humain-ai/ALLaM-7B-Instruct-preview --tag ALLaM7B_egy
    python cera_arqa.py run --data $D --model Qwen/Qwen2.5-14B-Instruct --tag Qwen14B_egy --load-4bit
    for M in Qwen7B ALLaM7B Qwen14B; do
      python cera_arqa.py evaluate-shift --data-tgt $D --tag-src $M --tag-tgt ${M}_egy \
        --judge-tgt runs/judge_egy.jsonl --folds 1 --out results_shift_egy/$M
    done
    echo "EGY DONE -> results_shift_egy/<model>/shift_summary.json"
    ;;
  *)
    echo "usage: bash run_linux.sh setup|step1|step2|gulf|rewrite|egy"; exit 1 ;;
esac
