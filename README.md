# Assignment 3: Reinforcement Learning for a Tool-Using Agent

**Student ID / database seed:** 2026776081
**Model:** `Qwen/Qwen2.5-0.5B-Instruct` + LoRA (PEFT), trained with REINFORCE and a moving-average baseline.

An agent answers questions about a fictional university by calling two database tools. Generation, evaluation and training all run in one Python program (`assignment3.py`) on CUDA, Apple Silicon (MPS) or CPU.

## Results (20 test questions, greedy decoding)

| Metric | Before | After |
|---|---|---|
| Answer accuracy | 30.0% | **95.0%** |
| Average tool calls | 1.95 | 2.95 |
| Invalid tool requests | 0.0% | 0.0% |
| Mean reward | 0.20 | 0.80 |

A first run without demonstrations in the prompt collapsed to an "answer immediately" policy (5% → 0%). Its results are in `outputs_v1/`.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Requires Python 3.10+ and `transformers>=4.56`. The model (~1 GB) is downloaded from Hugging Face on the first run; no login is needed.

## Run

```bash
python assignment3.py --quick --out outputs_quick   # smoke test: 3 updates, 5 test questions
python assignment3.py                               # full run: 100 updates (~20-45 min on a MacBook)
```

Defaults: `--batch-size 8 --lr 2e-5 --temperature 0.8 --baseline-beta 0.9`. Use `--device cpu` if MPS fails, or `--gen-batch-size 4` if memory is low.

## Design

- **Database:** 10 faculty, 10 courses and 5 projects, generated with `random.Random(2026776081)`. Records link to each other only by ID (`instructor_id`, `lead_id`, `teaches_course_id`), so many questions are multi-hop: `search` → `read_record(C..)` → `read_record(F..)` → `answer`.
- **Tools:** `search(query)` returns up to 5 lines of `ID | short description`, ranked by keyword overlap. `read_record(id)` returns the full record as JSON.
- **Questions:** 120 questions from 14 templates, shuffled with the seed; 30 for training and 20 for testing.
- **Request format:** One line per turn: `search("...")`, `read_record("ID")` or `answer("...")`. A request is invalid if no line matches, the argument is empty, or the ID does not exist. At most 4 tool calls (invalid ones included), then one final turn for `answer(...)`.
- **Reward:** +1 for a correct answer, 0 for a wrong one, −0.05 per tool call. An answer is correct if it contains the normalized reference and has at most 15 words.
- **REINFORCE:**
  1. Episodes are sampled without gradients (temperature 0.8).
  2. The same token sequence is passed through the model again with gradients.
  3. The loss `−(R − b) · Σ log π(token)` is summed over assistant-generated tokens only; prompt, question and tool outputs are masked out.
  4. The baseline is updated as `b ← 0.9·b + 0.1·mean_reward`.
  5. Training runs 100 AdamW updates with gradient clipping at 1.0, on LoRA parameters only (r=16, α=32, 8.8M trainable).

## Files

| Path | Contents |
|---|---|
| `assignment3.py` | Complete program |
| `outputs/database.json`, `questions.json` | Database, training and test questions |
| `outputs/eval_before.json`, `eval_after.json` | Metrics and all test dialogues before/after training |
| `outputs/training_log.csv`, `.jsonl`, `training_samples.jsonl`, `training_curves.png` | Training logs and curves |
| `outputs/final_lora_adapter/` | Final LoRA adapter |
| `outputs/comparison.json`, `report.md` | Before/after comparison, one successful and one failed interaction |
| `outputs_v1/` | First (collapsed) run |
