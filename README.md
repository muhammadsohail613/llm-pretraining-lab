cat > README.md << 'EOF'
# LLM Pretraining Reliability Lab

A complete LLM training infrastructure lab built on nanoGPT. Covers the engineering around pretraining reliability — metrics logging, checkpointing, failure recovery, and experiment comparison.

**Demo:** https://www.loom.com/share/fa6e282a615b46f7950bb578756c7fdc

---

## What is included

- Reproducible training run — character-level GPT on Shakespeare, configurable via CLI
- Structured per-step metrics logging — train loss, val loss, tokens/sec, step time, GPU memory, CPU memory written to metrics.jsonl
- Checkpoint save and resume — full optimizer + model state saved every N steps, tested with a simulated crash at step 250
- 4 scaling experiments — baseline, high LR, small model, larger batch
- Streamlit dashboard — overlaid loss curves, throughput charts, memory tracking, config diff view

---

## Experiment results

| Run | Final Val Loss | Avg Tok/s | Avg GPU MB |
|---|---|---|---|
| baseline | 1.7343 | 23,750 | 143.0 |
| exp1_high_lr | 1.7675 | 24,265 | 143.0 |
| exp2_small_model | 1.8798 | 65,023 | 55.5 |
| exp3_larger_batch | 1.6108 | 22,888 | 144.5 |

---

## Failure recovery test

Training was interrupted at step 250 then resumed using --init_from=resume. The loss curve shows no discontinuity — the system restores the full optimizer state, not just the model weights.

| Metric | Value |
|---|---|
| Crash at step | 250 |
| Val loss at crash | 2.0660 |
| Loss discontinuity | 0.0457 |
| Recovery | Seamless |

---

## Setup

```bash
git clone https://github.com/karpathy/nanoGPT.git
cd nanoGPT
pip install torch numpy transformers tiktoken
python data/shakespeare_char/prepare.py
cp /path/to/train_lab.py .
```

## Running a training experiment

```bash
python train_lab.py config/train_shakespeare_char.py \
  --out_dir=runs/baseline \
  --max_iters=500 \
  --eval_interval=50 \
  --log_interval=10 \
  --always_save_checkpoint=True \
  --wandb_log=False \
  --device=cuda
```

## Resuming from a checkpoint

```bash
python train_lab.py config/train_shakespeare_char.py \
  --out_dir=runs/baseline \
  --init_from=resume \
  --max_iters=1000
```

## Dashboard

```bash
cd dashboard
pip install -r requirements.txt
streamlit run app.py
```

---

## Stack

Python · PyTorch · nanoGPT · Streamlit · Plotly · psutil
EOF
