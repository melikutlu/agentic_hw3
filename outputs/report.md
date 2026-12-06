# Assignment 3 - Results report (auto-generated)

Student ID / seed: 2026776081  
Model: Qwen/Qwen2.5-0.5B-Instruct + LoRA (r=16, alpha=32, dropout=0)  
Device: mps  
Training: REINFORCE, 100 updates, batch size 8, lr 2e-05, sampling temperature 0.8, baseline beta 0.9  
Evaluation decoding (before and after): greedy, max_new_tokens per turn = 64, at most 4 tool calls + 1 answer turn.

## Test-set comparison (20 questions)

| Metric | Before | After | Change |
|---|---|---|---|
| Answer accuracy | 30.0% | 95.0% | 65.0% |
| Average tool calls | 1.95 | 2.95 | 1.00 |
| Invalid tool requests (% of requests) | 0.0% | 0.0% | 0.0% |
| Answered at all (%) | 100.0% | 100.0% | 0.0% |
| Mean reward | 0.20 | 0.80 | 0.60 |

Questions that became correct: **13**; questions that became wrong: **0**.

## Training summary

- Mean reward, first 10 updates: +0.206; last 10 updates: +0.852
- Training accuracy, first 10: 0.29; last 10: 1.00
- Avg tool calls, first 10: 1.64; last 10: 2.96
- Invalid requests, first 10: 0.7%; last 10: 0.0%
- Curves: `training_curves.png`; full log: `training_log.csv` / `training_log.jsonl`

## Per-question results (✓/✗ and number of tool calls)

| ID | Question | Reference | Before | After |
|---|---|---|---|---|
| test00 | In which building is the office of the instructor of Linear Algebra? | Cedar Building | ✗ (2) | ✓ (3) |
| test01 | What is the email address of Dr. Emre Sezer? | emre.sezer@kvu.edu | ✗ (1) | ✓ (3) |
| test02 | Which agency funds the project 'Smart Grid Scheduling'? | Horizon Research Council | ✓ (2) | ✓ (2) |
| test03 | Which department is the leader of the project 'Neural Code Search' in? | Mathematics | ✗ (2) | ✓ (3) |
| test04 | Which department does the instructor of Probability Theory belong to? | Computer Engineering | ✓ (3) | ✓ (3) |
| test05 | Who teaches Linear Algebra? | Mert Aydemir | ✗ (2) | ✓ (3) |
| test06 | Which department is Dr. Emre Sezer in? | Mathematics | ✗ (1) | ✓ (3) |
| test07 | Who leads the research project 'Quantum Sensor Arrays'? | Defne Akin | ✗ (2) | ✓ (3) |
| test08 | In which building is the office of the instructor of Computer Networks? | Meridian Hall | ✗ (2) | ✓ (3) |
| test09 | Which department is the leader of the project 'Smart Grid Scheduling' in? | Electrical Engineering | ✗ (2) | ✓ (3) |
| test10 | How many credits is the course Operating Systems? | 2 | ✗ (2) | ✓ (3) |
| test11 | Which department does the instructor of Quantum Mechanics belong to? | Molecular Biology | ✓ (3) | ✓ (3) |
| test12 | What is the email address of Dr. Kerem Sahin? | kerem.sahin@kvu.edu | ✗ (1) | ✓ (3) |
| test13 | What is the research area of Dr. Defne Erdem? | number theory | ✓ (2) | ✓ (3) |
| test14 | How many credits is the course Linear Algebra? | 6 | ✓ (2) | ✓ (3) |
| test15 | Who leads the research project 'Microbiome Signatures'? | Defne Erdem | ✗ (2) | ✓ (3) |
| test16 | What is the course code of Linear Algebra? | MATH 448 | ✗ (2) | ✓ (3) |
| test17 | Which course does Dr. Kaan Akin teach? | Operating Systems | ✗ (2) | ✗ (3) |
| test18 | Which course does Dr. Defne Erdem teach? | Digital Design | ✗ (2) | ✓ (3) |
| test19 | In which semester is Thermodynamics offered? | Fall | ✓ (2) | ✓ (3) |

## One successful interaction (after training)

**Question:** In which building is the office of the instructor of Linear Algebra?  
**Reference:** Cedar Building  

```
ASSISTANT: search("Linear Algebra")
TOOL (valid): C05 | Course: MATH 448 Linear Algebra
ASSISTANT: read_record("C05")
TOOL (valid): {"id": "C05", "type": "course", "title": "Linear Algebra", "code": "MATH 448", "credits": 6, "semester": "Spring", "instructor_id": "F09"}
ASSISTANT: read_record("F09")
TOOL (valid): {"id": "F09", "type": "faculty", "name": "Dr. Mert Aydemir", "title": "Associate Professor", "department": "Electrical Engineering", "office": "Cedar Building 416", "email": "mert.aydemir@kvu.edu", "research_area": "control theory", "teaches_course_id": "C05"}
ASSISTANT: answer("Cedar Building 416")
```
Final answer: `Cedar Building 416` -> CORRECT; tool calls = 3, invalid = 0, reward = 0.85, end = answered

## One failed interaction (after training)

**Question:** Which course does Dr. Kaan Akin teach?  
**Reference:** Operating Systems  

```
ASSISTANT: search("Kaan Akin")
TOOL (valid): F03 | Faculty member: Dr. Kaan Akin
F04 | Faculty member: Dr. Defne Akin
ASSISTANT: read_record("F03")
TOOL (valid): {"id": "F03", "type": "faculty", "name": "Dr. Kaan Akin", "title": "Professor", "department": "Electrical Engineering", "office": "Meridian Hall 231", "email": "kaan.akin@kvu.edu", "research_area": "robotics", "teaches_course_id": "C08"}
ASSISTANT: read_record("C08")
TOOL (valid): {"id": "C08", "type": "course", "title": "Operating Systems", "code": "CMPE 319", "credits": 2, "semester": "Fall", "instructor_id": "F03"}
ASSISTANT: answer("CMPE 319")
```
Final answer: `CMPE 319` -> WRONG; tool calls = 3, invalid = 0, reward = -0.15, end = answered

## Explanation

_Write your analysis here in your own words, using the numbers above. Points to cover:_
- Did accuracy change? Is the change large compared with 20 test questions (1 question = 5%)?
- How did tool use change (more/fewer calls, fewer invalid requests)? Remember the -0.05 per-call penalty.
- Why did the successful example work (correct search -> read_record -> follow instructor_id/lead_id -> answer)?
- Why did the failed example fail (format error, wrong ID, stopped after one hop, hallucinated answer, ran out of calls)?
- Limitations: small 0.5B model, only 30 training questions, 100 noisy REINFORCE updates, sparse reward,
  no KL penalty; improvement is not guaranteed.