# Assignment 3 - Results report (auto-generated)

Student ID / seed: 2026776081  
Model: Qwen/Qwen2.5-0.5B-Instruct + LoRA (r=16, alpha=32, dropout=0)  
Device: mps  
Training: REINFORCE, 100 updates, batch size 4, lr 5e-05, sampling temperature 0.8, baseline beta 0.9  
Evaluation decoding (before and after): greedy, max_new_tokens per turn = 64, at most 4 tool calls + 1 answer turn.

## Test-set comparison (20 questions)

| Metric | Before | After | Change |
|---|---|---|---|
| Answer accuracy | 5.0% | 0.0% | -5.0% |
| Average tool calls | 3.90 | 0.00 | -3.90 |
| Invalid tool requests (% of requests) | 45.3% | 0.0% | -45.3% |
| Answered at all (%) | 15.0% | 100.0% | 85.0% |
| Mean reward | -0.15 | 0.00 | 0.15 |

Questions that became correct: **0**; questions that became wrong: **1**.

## Training summary

- Mean reward, first 10 updates: -0.105; last 10 updates: +0.000
- Training accuracy, first 10: 0.03; last 10: 0.00
- Avg tool calls, first 10: 2.60; last 10: 0.00
- Invalid requests, first 10: 60.8%; last 10: 0.0%
- Curves: `training_curves.png`; full log: `training_log.csv` / `training_log.jsonl`

## Per-question results (✓/✗ and number of tool calls)

| ID | Question | Reference | Before | After |
|---|---|---|---|---|
| test00 | In which building is the office of the instructor of Linear Algebra? | Cedar Building | ✗ (4) | ✗ (0) |
| test01 | What is the email address of Dr. Emre Sezer? | emre.sezer@kvu.edu | ✗ (4) | ✗ (0) |
| test02 | Which agency funds the project 'Smart Grid Scheduling'? | Horizon Research Council | ✗ (4) | ✗ (0) |
| test03 | Which department is the leader of the project 'Neural Code Search' in? | Mathematics | ✗ (4) | ✗ (0) |
| test04 | Which department does the instructor of Probability Theory belong to? | Computer Engineering | ✗ (3) | ✗ (0) |
| test05 | Who teaches Linear Algebra? | Mert Aydemir | ✗ (4) | ✗ (0) |
| test06 | Which department is Dr. Emre Sezer in? | Mathematics | ✗ (4) | ✗ (0) |
| test07 | Who leads the research project 'Quantum Sensor Arrays'? | Defne Akin | ✗ (4) | ✗ (0) |
| test08 | In which building is the office of the instructor of Computer Networks? | Meridian Hall | ✓ (3) | ✗ (0) |
| test09 | Which department is the leader of the project 'Smart Grid Scheduling' in? | Electrical Engineering | ✗ (4) | ✗ (0) |
| test10 | How many credits is the course Operating Systems? | 2 | ✗ (4) | ✗ (0) |
| test11 | Which department does the instructor of Quantum Mechanics belong to? | Molecular Biology | ✗ (4) | ✗ (0) |
| test12 | What is the email address of Dr. Kerem Sahin? | kerem.sahin@kvu.edu | ✗ (4) | ✗ (0) |
| test13 | What is the research area of Dr. Defne Erdem? | number theory | ✗ (4) | ✗ (0) |
| test14 | How many credits is the course Linear Algebra? | 6 | ✗ (4) | ✗ (0) |
| test15 | Who leads the research project 'Microbiome Signatures'? | Defne Erdem | ✗ (4) | ✗ (0) |
| test16 | What is the course code of Linear Algebra? | MATH 448 | ✗ (4) | ✗ (0) |
| test17 | Which course does Dr. Kaan Akin teach? | Operating Systems | ✗ (4) | ✗ (0) |
| test18 | Which course does Dr. Defne Erdem teach? | Digital Design | ✗ (4) | ✗ (0) |
| test19 | In which semester is Thermodynamics offered? | Fall | ✗ (4) | ✗ (0) |

## One successful interaction (after training)

_No correct answer on the test set after training._

## One failed interaction (after training)

**Question:** In which building is the office of the instructor of Linear Algebra?  
**Reference:** Cedar Building  

```
ASSISTANT: answer("answer")
```
Final answer: `answer` -> WRONG; tool calls = 0, invalid = 0, reward = 0.0, end = answered

## Explanation

_Write your analysis here in your own words, using the numbers above. Points to cover:_
- Did accuracy change? Is the change large compared with 20 test questions (1 question = 5%)?
- How did tool use change (more/fewer calls, fewer invalid requests)? Remember the -0.05 per-call penalty.
- Why did the successful example work (correct search -> read_record -> follow instructor_id/lead_id -> answer)?
- Why did the failed example fail (format error, wrong ID, stopped after one hop, hallucinated answer, ran out of calls)?
- Limitations: small 0.5B model, only 30 training questions, 100 noisy REINFORCE updates, sparse reward,
  no KL penalty; improvement is not guaranteed.