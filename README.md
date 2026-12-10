# EviGate: risk-controlled abstention for Arabic question answering under Gulf-dialect shift

Code for the paper *EviGate: Risk-controlled abstention for Arabic question answering under Gulf-dialect shift*
(Yazan Adnan Ahmad Mohd Ali, Mohamed Ashraf, Mohamed Taleb, Saqib Iqbal; Al Ain University), submitted to
*Information Processing & Management*.

An abstention gate decides whether an answer generated from a passage is released or replaced by a refusal.
The paper calibrates every gate on Modern Standard Arabic (MSA) questions with conformal risk control and tests
whether the bound on unsupported answers still holds when the same passages are queried in Gulf Arabic
(and, in a 300-instance pilot, in Egyptian Arabic).

In the code the gate is still called **CERA** (its working name). `CERA` = EviGate, `CERA (training-free)` = EviGate-TF.

## Repository layout

| Path | Content |
|---|---|
| `cera_arqa.py` | All experiment code: benchmark construction, sufficiency autorater, backbone runs, EviGate and baselines (SC-Gen, Semantic Entropy, Lookback Lens), conformal risk control, MSA and dialect-shift evaluation |
| `run_linux.sh` | One command per stage on a Linux GPU server (`setup`, `step1`, `step2`, `gulf`, `rewrite`, `egy`) |
| `requirements.txt` | Python dependencies (install a CUDA build of PyTorch first) |
| `analysis/evlib.py` | Evaluation harness: MSA protocol (seed splits, paired bootstrap) and cross-fitted dialect protocol |
| `analysis/psi_robust.py` | Dialect-robust question overlap of EviGate-R (minimum document frequency 3) |
| `analysis/gate_v2.py` | Redesigned scorer (reported as a negative result) and the EviGate + Lookback Lens stack |
| `analysis/final_common2.py`, `analysis/final3_main.py` | Final evaluation of all gates on all, development and held-out question groups |
| `analysis/egy_main.py`, `analysis/gen_egy.py` | Egyptian pilot evaluation and its table |
| `analysis/gen_tables3.py` | Writes the LaTeX tables of the paper from the result files |
| `figures/dialect_shift_figure.py` | Figure 2 of the paper |

## Running

```bash
bash run_linux.sh setup      # virtual environment and dependencies
bash run_linux.sh step1      # MSA benchmark, autorater, first backbone
bash run_linux.sh step2      # remaining backbones
bash run_linux.sh gulf       # Gulf runs and dialect-shift evaluation
bash run_linux.sh egy        # Egyptian pilot (300 instances)
```

The analysis scripts expect the repository root to hold `data/benchmark.jsonl`, `data_gulf/benchmark_gulf.jsonl`,
`data_egy/benchmark_egy_pilot.jsonl` and the `runs/` folder written by the commands above
(set `CERA_ROOT` to use another folder). Then:

```bash
cd analysis
python final3_main.py      # final results, written as JSON
python egy_main.py         # Egyptian pilot
```

Backbones: Qwen2.5-7B-Instruct, ALLaM-7B-Instruct-preview and Qwen2.5-14B-Instruct (4-bit NF4).
Experiments ran on one NVIDIA RTX 4000 Ada GPU with 20 GB of memory.

## Data

The MSA questions and passages come from the Arabic part of TyDiQA-GoldP, ARCD and ArabicaQA; `build-data`
downloads them from the Hugging Face Hub. The paired benchmark (Gulf and Egyptian questions), model outputs
and native-speaker ratings will be released with the paper.
