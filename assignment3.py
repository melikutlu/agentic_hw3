"""
Assignment 3 - Reinforcement Learning for a Tool-Using Agent
============================================================

One Python program that does everything (generation + training in the same process):

  1. Builds a fictional-university database (10 faculty, 10 courses, 5 projects)
     with the student ID as the random seed, implements the two tools
     search(query) and read_record(id), and creates 30 training + 20 test
     questions with reference answers.
  2. Evaluates Qwen/Qwen2.5-0.5B-Instruct on the test questions BEFORE training
     (accuracy, average tool calls, % invalid tool requests).
  3. Trains the model's LoRA parameters with REINFORCE + moving-average baseline
     (100 optimizer updates), saves the training logs and the final adapter.
  4. Evaluates AFTER training with the same (greedy) decoding settings, compares,
     and writes a report with one successful and one failed interaction.

Runs locally on Apple Silicon (MPS), on CUDA, or on CPU.

Usage:
    python assignment3.py                 # full run (100 updates)
    python assignment3.py --quick         # 3-update smoke test to check that everything works

Tool-request format (documented, also given to the model in the system prompt)
-----------------------------------------------------------------------------
Every assistant turn must contain exactly ONE line in one of these forms:

    search("<keywords>")        -> list of matching record IDs + short descriptions
    read_record("<ID>")         -> the complete record (JSON) for an ID such as F03, C07, P02
    answer("<final answer>")    -> ends the episode with a final answer

The first line of the assistant message that matches one of these patterns is used
(quotes are optional). A turn is an INVALID tool request when:
  * no line matches the format (free text, wrong tool name, missing parentheses), or
  * the argument is empty, or
  * read_record is given an ID that does not exist.
A search that simply finds nothing is a VALID request ("No matching records.").
Invalid requests count as tool calls (toward the 4-call limit and the -0.05 penalty).
After 4 tool calls the model gets exactly one more turn, which must be answer(...);
anything else ends the episode with no answer (counted as incorrect).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

STUDENT_ID = 2026776081
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_TOOL_CALLS = 4
UNIVERSITY = "Kestrel Valley University"


# =============================================================================
# 1. DATABASE
# =============================================================================

FIRST_NAMES = ["Selin", "Emre", "Deniz", "Arda", "Elif", "Kerem", "Zeynep", "Mert", "Ece", "Baran",
               "Defne", "Onur", "Ilgaz", "Nehir", "Tuna", "Yaren", "Kaan", "Asli", "Cem", "Lara"]
LAST_NAMES = ["Aydemir", "Karaca", "Ozkan", "Tekin", "Sezer", "Gunes", "Yalcin", "Korkmaz",
              "Erdem", "Bulut", "Akin", "Tuncel", "Sahin", "Duman", "Kilinc", "Varol"]
DEPARTMENTS = ["Computer Engineering", "Electrical Engineering", "Mathematics", "Physics",
               "Industrial Engineering", "Molecular Biology"]
BUILDINGS = ["Aurora Hall", "Cedar Building", "Granite Hall", "Juniper Building",
             "Meridian Hall", "Orion Building"]
TITLES = ["Professor", "Associate Professor", "Assistant Professor"]
RESEARCH_AREAS = ["computer vision", "natural language processing", "power systems", "number theory",
                  "condensed matter physics", "supply chain optimization", "genomics",
                  "robotics", "cryptography", "climate modeling", "control theory", "bioinformatics"]
COURSE_POOL = [  # (title, subject prefix)
    ("Machine Learning", "CMPE"), ("Data Structures", "CMPE"), ("Operating Systems", "CMPE"),
    ("Computer Networks", "CMPE"), ("Signals and Systems", "EE"), ("Digital Design", "EE"),
    ("Linear Algebra", "MATH"), ("Probability Theory", "MATH"), ("Quantum Mechanics", "PHYS"),
    ("Thermodynamics", "PHYS"), ("Optimization Models", "IE"), ("Stochastic Processes", "IE"),
    ("Genetics", "MBG"), ("Cell Biology", "MBG"),
]
PROJECT_POOL = ["Low-Power Edge Vision", "Coastal Erosion Forecasting", "Protein Folding with Graph Networks",
                "Quantum Sensor Arrays", "Smart Grid Scheduling", "Urban Air Quality Mapping",
                "Neural Code Search", "Microbiome Signatures"]
AGENCIES = ["National Science Fund", "Horizon Research Council", "Kestrel Tech Foundation",
            "Green Future Agency", "Open Health Institute"]


def build_database(seed: int = STUDENT_ID) -> dict:
    """Deterministically generate the database from the student ID."""
    rng = random.Random(seed)

    # --- 10 faculty members ---------------------------------------------------
    names = set()
    while len(names) < 10:
        names.add((rng.choice(FIRST_NAMES), rng.choice(LAST_NAMES)))
    names = sorted(names)
    rng.shuffle(names)
    faculty = []
    for i, (first, last) in enumerate(names, start=1):
        faculty.append({
            "id": f"F{i:02d}",
            "type": "faculty",
            "name": f"Dr. {first} {last}",
            "title": rng.choice(TITLES),
            "department": rng.choice(DEPARTMENTS),
            "office": f"{rng.choice(BUILDINGS)} {rng.randint(1, 4)}{rng.randint(0, 3)}{rng.randint(1, 9)}",
            "email": f"{first.lower()}.{last.lower()}@kvu.edu",
            "research_area": rng.choice(RESEARCH_AREAS),
        })

    # --- 10 courses (always includes Machine Learning, as in the example) ------
    pool = [c for c in COURSE_POOL if c[0] != "Machine Learning"]
    chosen = [("Machine Learning", "CMPE")] + rng.sample(pool, 9)
    rng.shuffle(chosen)
    instructors = rng.sample(faculty, 10)          # each faculty member teaches exactly one course
    used_codes = set()
    courses = []
    for i, ((title, prefix), inst) in enumerate(zip(chosen, instructors), start=1):
        code = f"{prefix} {rng.randint(1, 4)}{rng.randint(0, 9)}{rng.randint(0, 9)}"
        while code in used_codes:
            code = f"{prefix} {rng.randint(1, 4)}{rng.randint(0, 9)}{rng.randint(0, 9)}"
        used_codes.add(code)
        courses.append({
            "id": f"C{i:02d}",
            "type": "course",
            "title": title,
            "code": code,
            "credits": rng.choice([2, 3, 4, 6]),
            "semester": rng.choice(["Fall", "Spring"]),
            "instructor_id": inst["id"],     # only the ID -> multi-hop questions need read_record
        })
        inst["teaches_course_id"] = f"C{i:02d}"

    # --- 5 research projects --------------------------------------------------
    leads = rng.sample(faculty, 5)
    projects = []
    for i, (title, lead) in enumerate(zip(rng.sample(PROJECT_POOL, 5), leads), start=1):
        projects.append({
            "id": f"P{i:02d}",
            "type": "project",
            "title": title,
            "lead_id": lead["id"],
            "funding_agency": rng.choice(AGENCIES),
            "start_year": rng.randint(2019, 2025),
            "budget_usd": rng.randrange(80_000, 900_000, 5_000),
        })

    return {"faculty": faculty, "courses": courses, "projects": projects}


# =============================================================================
# 1b. TOOLS
# =============================================================================

STOPWORDS = {"the", "a", "an", "of", "in", "on", "for", "and", "or", "to", "is", "who", "what",
             "which", "does", "do", "course", "project", "research", "dr", "prof", "professor",
             "about", "with", "by", "at", "teaches", "teach", "find"}


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(text).lower())


class UniversityTools:
    """search(query) and read_record(id) over the in-memory database."""

    def __init__(self, db: dict):
        self.records = {r["id"]: r for group in db.values() for r in group}

    @staticmethod
    def short_description(r: dict) -> str:
        if r["type"] == "faculty":
            return f"{r['id']} | Faculty member: {r['name']}"
        if r["type"] == "course":
            return f"{r['id']} | Course: {r['code']} {r['title']}"
        return f"{r['id']} | Research project: {r['title']}"

    def search(self, query: str) -> tuple[str, bool]:
        """Returns (text, valid). Matches query keywords against all fields;
        matches in the name/title/code count double."""
        q = set(_tokens(query)) - STOPWORDS
        if not q:
            return "ERROR: empty search query.", False
        hits = []
        for rid, r in self.records.items():
            primary = set(_tokens(r.get("name", "") + " " + r.get("title", "") + " " + r.get("code", "") + " " + rid))
            everything = set(_tokens(" ".join(str(v) for v in r.values())))
            score = 2 * len(q & primary) + len(q & everything)
            if score > 0:
                hits.append((-score, rid))
        if not hits:
            return "No matching records.", True
        hits.sort()
        return "\n".join(self.short_description(self.records[rid]) for _, rid in hits[:5]), True

    def read_record(self, rid: str) -> tuple[str, bool]:
        rid = rid.strip().strip("\"'").upper()
        if rid not in self.records:
            return f"ERROR: no record with ID '{rid}'. IDs look like F01, C01, P01.", False
        r = {k: v for k, v in self.records[rid].items()}
        return json.dumps(r, ensure_ascii=False), True


# =============================================================================
# 1c. QUESTIONS (30 train + 20 test)
# =============================================================================

def strip_dr(name: str) -> str:
    return name.replace("Dr. ", "")


def build_questions(db: dict, seed: int = STUDENT_ID) -> tuple[list[dict], list[dict]]:
    fac = {f["id"]: f for f in db["faculty"]}
    building = lambda f: f["office"].rsplit(" ", 1)[0]  # noqa: E731
    qs = []

    def add(template, question, answer, hops):
        qs.append({"template": template, "question": question, "answer": str(answer), "min_tool_calls": hops})

    for c in db["courses"]:
        f = fac[c["instructor_id"]]
        add("course_instructor_dept", f"Which department does the instructor of {c['title']} belong to?", f["department"], 3)
        add("course_instructor", f"Who teaches {c['title']}?", strip_dr(f["name"]), 3)
        add("course_credits", f"How many credits is the course {c['title']}?", c["credits"], 2)
        add("course_code", f"What is the course code of {c['title']}?", c["code"], 1)
        add("course_instructor_building", f"In which building is the office of the instructor of {c['title']}?", building(f), 3)
        add("course_semester", f"In which semester is {c['title']} offered?", c["semester"], 2)
    course_of = {c["instructor_id"]: c for c in db["courses"]}
    for f in db["faculty"]:
        add("faculty_dept", f"Which department is {f['name']} in?", f["department"], 2)
        add("faculty_area", f"What is the research area of {f['name']}?", f["research_area"], 2)
        add("faculty_course", f"Which course does {f['name']} teach?", course_of[f["id"]]["title"], 3)
        add("faculty_email", f"What is the email address of {f['name']}?", f["email"], 2)
    for p in db["projects"]:
        lead = fac[p["lead_id"]]
        add("project_lead", f"Who leads the research project '{p['title']}'?", strip_dr(lead["name"]), 3)
        add("project_agency", f"Which agency funds the project '{p['title']}'?", p["funding_agency"], 2)
        add("project_year", f"In what year did the project '{p['title']}' start?", p["start_year"], 2)
        add("project_lead_dept", f"Which department is the leader of the project '{p['title']}' in?", lead["department"], 3)

    rng = random.Random(seed)
    rng.shuffle(qs)
    train, test = qs[:30], qs[30:50]
    for i, q in enumerate(train):
        q["qid"] = f"train{i:02d}"
    for i, q in enumerate(test):
        q["qid"] = f"test{i:02d}"
    return train, test


def normalize(s: str) -> str:
    s = s.lower().replace("dr.", " ")
    return " ".join(re.findall(r"[a-z0-9]+", s))


def is_correct(pred: str | None, ref: str) -> bool:
    """Correct if the normalized reference appears (on word boundaries) in the
    normalized prediction and the prediction is short (<= 15 words), so the
    model cannot win by listing everything."""
    if not pred:
        return False
    p, r = normalize(pred), normalize(ref)
    if not r or len(p.split()) > 15:
        return False
    return f" {r} " in f" {p} "


# =============================================================================
# 2. AGENT / ROLLOUTS
# =============================================================================

SYSTEM_PROMPT = f"""You answer questions about {UNIVERSITY} by using its database tools.
Reply with exactly ONE line in one of these formats:
search("keywords")      - find records; returns record IDs with short descriptions
read_record("ID")       - get the full record for an ID such as F01, C01 or P01
answer("final answer")  - give your short final answer
You may use at most {MAX_TOOL_CALLS} tool calls, then you must answer.
Records link to each other by ID (instructor_id, lead_id, teaches_course_id); use read_record on that ID to follow the link.
"""

# Few-shot demonstrations given as real chat turns (same format as the episodes).
# Fictional data that is NOT in the database (IDs C21, F31, P41), so the model must copy IDs from tool results.
FEW_SHOT = [
    {"role": "user", "content": "Question: Which department does the instructor of Data Mining belong to?"},
    {"role": "assistant", "content": 'search("Data Mining")'},
    {"role": "user", "content": "Tool result: C21 | Course: CMPE 343 Data Mining"},
    {"role": "assistant", "content": 'read_record("C21")'},
    {"role": "user", "content": 'Tool result: {"id": "C21", "type": "course", "title": "Data Mining", "code": "CMPE 343", "credits": 3, "semester": "Spring", "instructor_id": "F31"}'},
    {"role": "assistant", "content": 'read_record("F31")'},
    {"role": "user", "content": 'Tool result: {"id": "F31", "type": "faculty", "name": "Dr. Ada Demir", "title": "Professor", "department": "Physics", "office": "Lotus Hall 204", "email": "ada.demir@kvu.edu", "research_area": "optics", "teaches_course_id": "C21"}'},
    {"role": "assistant", "content": 'answer("Physics")'},
    {"role": "user", "content": "Question: Which agency funds the project 'Deep Sea Robotics'?"},
    {"role": "assistant", "content": 'search("Deep Sea Robotics")'},
    {"role": "user", "content": "Tool result: P41 | Research project: Deep Sea Robotics"},
    {"role": "assistant", "content": 'read_record("P41")'},
    {"role": "user", "content": 'Tool result: {"id": "P41", "type": "project", "title": "Deep Sea Robotics", "lead_id": "F32", "funding_agency": "Blue Ocean Council", "start_year": 2020, "budget_usd": 250000}'},
    {"role": "assistant", "content": 'answer("Blue Ocean Council")'},
]

CALL_RE = re.compile(r"^\W*(search|read_record|answer)\s*\((.*)\)\W*$", re.IGNORECASE)


def parse_action(text: str) -> tuple[str | None, str | None]:
    """Returns (tool_name, argument) from the first line matching the documented format."""
    for line in text.strip().splitlines():
        m = CALL_RE.match(line.strip())
        if m:
            arg = m.group(2).strip().strip("\"'`").strip()
            return m.group(1).lower(), arg
    return None, None


@dataclass
class Episode:
    q: dict
    ids: list[int]                       # full token sequence (prompt + all turns)
    mask: list[int]                      # 1 = token generated by the assistant (used in the loss)
    tool_calls: int = 0
    invalid: int = 0
    answer: str | None = None
    done: bool = False
    end_reason: str = ""
    turns: list[dict] = field(default_factory=list)

    @property
    def correct(self) -> bool:
        return is_correct(self.answer, self.q["answer"])

    @property
    def reward(self) -> float:
        return (1.0 if self.correct else 0.0) - 0.05 * self.tool_calls

    def to_dict(self) -> dict:
        return {"qid": self.q["qid"], "question": self.q["question"], "reference": self.q["answer"],
                "answer": self.answer, "correct": self.correct, "tool_calls": self.tool_calls,
                "invalid_requests": self.invalid, "reward": round(self.reward, 3),
                "end_reason": self.end_reason, "turns": self.turns}


class Agent:
    def __init__(self, model, tok, tools: UniversityTools, device, max_new_tokens=64):
        self.model, self.tok, self.tools, self.device = model, tok, tools, device
        self.max_new_tokens = max_new_tokens
        self.im_end = tok.convert_tokens_to_ids("<|im_end|>")
        self.eos_ids = sorted({self.im_end, tok.convert_tokens_to_ids("<|endoftext|>")})
        self.pad_id = tok.pad_token_id if tok.pad_token_id is not None else self.eos_ids[-1]

    def _encode(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def new_episode(self, q: dict) -> Episode:
        msgs = ([{"role": "system", "content": SYSTEM_PROMPT}] + FEW_SHOT
                + [{"role": "user", "content": f"Question: {q['question']}"}])
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = self._encode(text)
        return Episode(q=q, ids=ids, mask=[0] * len(ids))

    def _tool_step(self, ep: Episode, gen_text: str, calls_left: int) -> str | None:
        """Applies one assistant turn. Returns the observation text, or None if the episode ended."""
        name, arg = parse_action(gen_text)
        turn = {"assistant": gen_text}
        ep.turns.append(turn)
        if name == "answer" and arg:
            ep.answer, ep.done, ep.end_reason = arg, True, "answered"
            return None
        if calls_left == 0:          # limit reached and still no answer -> episode fails
            ep.invalid += 1
            ep.done, ep.end_reason = True, "no_answer_after_limit"
            turn["note"] = "No answer after the tool-call limit."
            return None
        ep.tool_calls += 1
        if name == "search" and arg:
            obs, ok = self.tools.search(arg)
        elif name == "read_record" and arg:
            obs, ok = self.tools.read_record(arg)
        else:
            obs, ok = ('INVALID REQUEST. Use exactly one line: search("..."), '
                       'read_record("ID") or answer("...").'), False
        if not ok:
            ep.invalid += 1
        turn["tool_result"], turn["valid"] = obs, ok
        if ep.tool_calls >= MAX_TOOL_CALLS:
            obs += f'\nYou have used all {MAX_TOOL_CALLS} tool calls. Reply now with answer("...").'
        return obs

    @torch.no_grad()
    def run(self, questions: list[dict], sample: bool, temperature: float = 1.0, gen_batch_size: int = 8) -> list[Episode]:
        """Runs one episode per question. Generation is done WITHOUT gradients."""
        from transformers import GenerationConfig
        self.model.eval()
        if sample:
            gcfg = GenerationConfig(do_sample=True, temperature=temperature, top_k=0, top_p=1.0,
                                    repetition_penalty=1.0, max_new_tokens=self.max_new_tokens,
                                    eos_token_id=self.eos_ids, pad_token_id=self.pad_id)
        else:  # greedy: identical decoding before and after training
            gcfg = GenerationConfig(do_sample=False, repetition_penalty=1.0, max_new_tokens=self.max_new_tokens,
                                    eos_token_id=self.eos_ids, pad_token_id=self.pad_id)
        eps = [self.new_episode(q) for q in questions]
        for _turn in range(MAX_TOOL_CALLS + 1):
            active = [e for e in eps if not e.done]
            if not active:
                break
            for s in range(0, len(active), gen_batch_size):
                chunk = active[s:s + gen_batch_size]
                L = max(len(e.ids) for e in chunk)
                inp = torch.full((len(chunk), L), self.pad_id, dtype=torch.long)
                att = torch.zeros((len(chunk), L), dtype=torch.long)
                for i, e in enumerate(chunk):       # left padding
                    inp[i, L - len(e.ids):] = torch.tensor(e.ids)
                    att[i, L - len(e.ids):] = 1
                out = self.model.generate(input_ids=inp.to(self.device), attention_mask=att.to(self.device),
                                          generation_config=gcfg)
                new = out[:, L:].tolist()
                for e, gen in zip(chunk, new):
                    cut = next((k for k, t in enumerate(gen) if t in self.eos_ids), None)
                    gen = gen[:cut + 1] if cut is not None else gen
                    if gen and gen[-1] != self.im_end and gen[-1] in self.eos_ids:
                        gen = gen[:-1]
                    text = self.tok.decode(gen, skip_special_tokens=True)
                    e.ids += gen
                    e.mask += [1] * len(gen)            # assistant-generated tokens
                    if not gen or gen[-1] != self.im_end:   # close the turn (not part of the loss)
                        e.ids.append(self.im_end)
                        e.mask.append(0)
                    obs = self._tool_step(e, text, MAX_TOOL_CALLS - e.tool_calls)
                    if obs is not None:                 # tool response: never part of the loss
                        follow = self._encode(f"\n<|im_start|>user\nTool result: {obs[:700]}<|im_end|>\n<|im_start|>assistant\n")
                        e.ids += follow
                        e.mask += [0] * len(follow)
        return eps


def summarize(eps: list[Episode]) -> dict:
    n = len(eps)
    requests = sum(e.tool_calls + (1 if e.end_reason == "no_answer_after_limit" else 0) for e in eps)
    invalid = sum(e.invalid for e in eps)
    return {
        "n": n,
        "accuracy": sum(e.correct for e in eps) / n,
        "avg_tool_calls": sum(e.tool_calls for e in eps) / n,
        "invalid_request_pct": 100.0 * invalid / requests if requests else 0.0,
        "invalid_requests": invalid,
        "total_tool_requests": requests,
        "answered_pct": 100.0 * sum(e.answer is not None for e in eps) / n,
        "mean_reward": sum(e.reward for e in eps) / n,
    }


def evaluate(agent: Agent, questions: list[dict], tag: str, out_dir: Path, gen_batch_size: int) -> tuple[dict, list[Episode]]:
    t0 = time.time()
    eps = agent.run(questions, sample=False, gen_batch_size=gen_batch_size)
    m = summarize(eps)
    m["seconds"] = round(time.time() - t0, 1)
    (out_dir / f"eval_{tag}.json").write_text(json.dumps({"metrics": m, "episodes": [e.to_dict() for e in eps]}, indent=2))
    print(f"[eval {tag}] accuracy={m['accuracy']:.2%}  avg_tool_calls={m['avg_tool_calls']:.2f}  "
          f"invalid={m['invalid_request_pct']:.1f}%  ({m['seconds']}s)")
    return m, eps


# =============================================================================
# 3. REINFORCE
# =============================================================================

def sequence_logprob(model, ep: Episode, device, temperature: float) -> torch.Tensor:
    """Sum of log pi(token) over assistant-generated tokens only (WITH gradients)."""
    ids = torch.tensor(ep.ids, device=device).unsqueeze(0)
    mask = torch.tensor(ep.mask[1:], device=device, dtype=torch.bool)
    logits = model(input_ids=ids).logits[0, :-1]          # predicts token t+1 from prefix <= t
    sel_logits = logits[mask].float() / temperature        # only assistant positions
    targets = ids[0, 1:][mask]
    logp = F.log_softmax(sel_logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return logp.sum()


def train_reinforce(agent: Agent, train_qs: list[dict], args, out_dir: Path) -> list[dict]:
    model, device = agent.model, agent.device
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    rng = random.Random(STUDENT_ID)
    order: list[dict] = []
    baseline = None
    logs = []
    log_jsonl = open(out_dir / "training_log.jsonl", "w")
    samples_f = open(out_dir / "training_samples.jsonl", "w")

    for step in range(1, args.updates + 1):
        t0 = time.time()
        # ---- sample a batch of training questions (cycle through shuffled data)
        batch = []
        while len(batch) < args.batch_size:
            if not order:
                order = train_qs[:]
                rng.shuffle(order)
            batch.append(order.pop())

        # ---- 1) generate interactions WITHOUT gradients
        eps = agent.run(batch, sample=True, temperature=args.temperature, gen_batch_size=args.gen_batch_size)
        rewards = [e.reward for e in eps]
        mean_r = sum(rewards) / len(rewards)

        # ---- moving-average baseline (value used for this batch is from previous batches)
        if baseline is None:
            baseline = mean_r
        b_used = baseline
        advantages = [r - b_used for r in rewards]

        # ---- 2) recompute token log-probs WITH gradients, REINFORCE loss
        model.train()
        opt.zero_grad(set_to_none=True)
        total_loss = 0.0
        n_tok = 0
        for e, adv in zip(eps, advantages):
            if sum(e.mask) == 0:
                continue
            logp = sequence_logprob(model, e, device, args.temperature)
            loss = -(adv * logp) / len(eps)
            loss.backward()
            total_loss += loss.item()
            n_tok += sum(e.mask)
        grad_norm = torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm).item()
        opt.step()
        model.eval()

        baseline = args.baseline_beta * baseline + (1 - args.baseline_beta) * mean_r

        m = summarize(eps)
        rec = {"update": step, "mean_reward": round(mean_r, 4), "baseline_used": round(b_used, 4),
               "baseline_next": round(baseline, 4), "accuracy": m["accuracy"],
               "avg_tool_calls": m["avg_tool_calls"], "invalid_request_pct": round(m["invalid_request_pct"], 2),
               "loss": round(total_loss, 5), "grad_norm": round(grad_norm, 4),
               "assistant_tokens": n_tok, "seconds": round(time.time() - t0, 2)}
        logs.append(rec)
        log_jsonl.write(json.dumps(rec) + "\n")
        log_jsonl.flush()
        if step % 10 == 0 or step == 1:
            samples_f.write(json.dumps({"update": step, "episode": eps[0].to_dict()}) + "\n")
            samples_f.flush()
        print(f"[update {step:3d}/{args.updates}] reward={mean_r:+.3f} baseline={b_used:+.3f} "
              f"acc={m['accuracy']:.2f} calls={m['avg_tool_calls']:.2f} invalid={m['invalid_request_pct']:.0f}% "
              f"loss={total_loss:+.4f} |g|={grad_norm:.2f} ({rec['seconds']}s)")

    log_jsonl.close()
    samples_f.close()
    with open(out_dir / "training_log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(logs[0].keys()))
        w.writeheader()
        w.writerows(logs)
    plot_training(logs, out_dir)
    return logs


def plot_training(logs: list[dict], out_dir: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plot")
        return
    x = [r["update"] for r in logs]

    def smooth(v, k=10):
        return [sum(v[max(0, i - k + 1):i + 1]) / len(v[max(0, i - k + 1):i + 1]) for i in range(len(v))]

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(x, [r["mean_reward"] for r in logs], alpha=0.35, label="batch reward")
    ax[0].plot(x, smooth([r["mean_reward"] for r in logs]), label="reward (10-update avg)")
    ax[0].plot(x, [r["baseline_used"] for r in logs], "--", label="moving-avg baseline")
    ax[0].set_title("Reward"); ax[0].set_xlabel("update"); ax[0].legend()
    ax[1].plot(x, smooth([r["accuracy"] for r in logs]), label="train accuracy (10-update avg)")
    ax[1].set_title("Training accuracy"); ax[1].set_xlabel("update"); ax[1].set_ylim(0, 1)
    ax[2].plot(x, smooth([r["avg_tool_calls"] for r in logs]), label="avg tool calls")
    ax[2].plot(x, smooth([r["invalid_request_pct"] / 100 for r in logs]), label="invalid fraction")
    ax[2].set_title("Tool use"); ax[2].set_xlabel("update"); ax[2].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "training_curves.png", dpi=120)
    plt.close(fig)


# =============================================================================
# 4. COMPARISON / REPORT
# =============================================================================

def format_episode(d: dict) -> str:
    lines = [f"**Question:** {d['question']}  ", f"**Reference:** {d['reference']}  ", "", "```"]
    for t in d["turns"]:
        lines.append(f"ASSISTANT: {t['assistant'].strip()}")
        if "tool_result" in t:
            lines.append(f"TOOL ({'valid' if t['valid'] else 'INVALID'}): {t['tool_result']}")
        if "note" in t:
            lines.append(f"NOTE: {t['note']}")
    lines.append("```")
    lines.append(f"Final answer: `{d['answer']}` -> {'CORRECT' if d['correct'] else 'WRONG'}; "
                 f"tool calls = {d['tool_calls']}, invalid = {d['invalid_requests']}, reward = {d['reward']}, "
                 f"end = {d['end_reason']}")
    return "\n".join(lines)


def write_report(before: dict, after: dict, eps_b: list[Episode], eps_a: list[Episode],
                 logs: list[dict], args, out_dir: Path):
    db_b = {e.q["qid"]: e for e in eps_b}
    rows = []
    for e in eps_a:
        b = db_b[e.q["qid"]]
        rows.append(f"| {e.q['qid']} | {e.q['question']} | {e.q['answer']} | "
                    f"{'✓' if b.correct else '✗'} ({b.tool_calls}) | {'✓' if e.correct else '✗'} ({e.tool_calls}) |")
    fixed = sum((not db_b[e.q['qid']].correct) and e.correct for e in eps_a)
    broken = sum(db_b[e.q['qid']].correct and (not e.correct) for e in eps_a)

    succ = next((e for e in eps_a if e.correct and e.tool_calls > 0), None) or next((e for e in eps_a if e.correct), None)
    fail = next((e for e in eps_a if not e.correct), None)

    first10 = logs[:10]
    last10 = logs[-10:]
    avg = lambda rs, k: sum(r[k] for r in rs) / len(rs)  # noqa: E731

    def metric_row(name, key, fmt):
        return f"| {name} | {fmt(before[key])} | {fmt(after[key])} | {fmt(after[key] - before[key])} |"

    pct = lambda v: f"{100 * v:.1f}%"  # noqa: E731
    num = lambda v: f"{v:.2f}"  # noqa: E731
    pp = lambda v: f"{v:.1f}%"  # noqa: E731

    md = [
        "# Assignment 3 - Results report (auto-generated)", "",
        f"Student ID / seed: {STUDENT_ID}  ",
        f"Model: {args.model} + LoRA (r={args.lora_r}, alpha={args.lora_alpha}, dropout=0)  ",
        f"Device: {args.device_used}  ",
        f"Training: REINFORCE, {len(logs)} updates, batch size {args.batch_size}, lr {args.lr}, "
        f"sampling temperature {args.temperature}, baseline beta {args.baseline_beta}  ",
        "Evaluation decoding (before and after): greedy, max_new_tokens per turn = "
        f"{args.max_new_tokens}, at most {MAX_TOOL_CALLS} tool calls + 1 answer turn.", "",
        "## Test-set comparison (20 questions)", "",
        "| Metric | Before | After | Change |", "|---|---|---|---|",
        metric_row("Answer accuracy", "accuracy", pct),
        metric_row("Average tool calls", "avg_tool_calls", num),
        metric_row("Invalid tool requests (% of requests)", "invalid_request_pct", pp),
        metric_row("Answered at all (%)", "answered_pct", pp),
        metric_row("Mean reward", "mean_reward", num), "",
        f"Questions that became correct: **{fixed}**; questions that became wrong: **{broken}**.", "",
        "## Training summary", "",
        f"- Mean reward, first 10 updates: {avg(first10, 'mean_reward'):+.3f}; last 10 updates: {avg(last10, 'mean_reward'):+.3f}",
        f"- Training accuracy, first 10: {avg(first10, 'accuracy'):.2f}; last 10: {avg(last10, 'accuracy'):.2f}",
        f"- Avg tool calls, first 10: {avg(first10, 'avg_tool_calls'):.2f}; last 10: {avg(last10, 'avg_tool_calls'):.2f}",
        f"- Invalid requests, first 10: {avg(first10, 'invalid_request_pct'):.1f}%; last 10: {avg(last10, 'invalid_request_pct'):.1f}%",
        "- Curves: `training_curves.png`; full log: `training_log.csv` / `training_log.jsonl`", "",
        "## Per-question results (✓/✗ and number of tool calls)", "",
        "| ID | Question | Reference | Before | After |", "|---|---|---|---|---|", *rows, "",
        "## One successful interaction (after training)", "",
        format_episode(succ.to_dict()) if succ else "_No correct answer on the test set after training._", "",
        "## One failed interaction (after training)", "",
        format_episode(fail.to_dict()) if fail else "_No failed interaction on the test set after training._", "",
        "## Explanation", "",
        "_Write your analysis here in your own words, using the numbers above. Points to cover:_",
        "- Did accuracy change? Is the change large compared with 20 test questions (1 question = 5%)?",
        "- How did tool use change (more/fewer calls, fewer invalid requests)? Remember the -0.05 per-call penalty.",
        "- Why did the successful example work (correct search -> read_record -> follow instructor_id/lead_id -> answer)?",
        "- Why did the failed example fail (format error, wrong ID, stopped after one hop, hallucinated answer, ran out of calls)?",
        "- Limitations: small 0.5B model, only 30 training questions, 100 noisy REINFORCE updates, sparse reward,",
        "  no KL penalty; improvement is not guaranteed.",
    ]
    (out_dir / "report.md").write_text("\n".join(md))
    print(f"Report written to {out_dir / 'report.md'}")


# =============================================================================
# MAIN
# =============================================================================

def pick_device(pref: str) -> str:
    if pref != "auto":
        return pref
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=MODEL_NAME)
    ap.add_argument("--device", default="auto", help="auto | mps | cuda | cpu")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--updates", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=8, help="episodes per optimizer update")
    ap.add_argument("--gen-batch-size", type=int, default=8, help="episodes generated in parallel")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--temperature", type=float, default=0.8, help="sampling temperature of the policy during training")
    ap.add_argument("--baseline-beta", type=float, default=0.9, help="b <- beta*b + (1-beta)*mean_reward")
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--quick", action="store_true", help="smoke test: 3 updates, 5 test questions")
    args = ap.parse_args()
    if args.quick:
        args.updates = 3

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model

    random.seed(STUDENT_ID)
    torch.manual_seed(STUDENT_ID)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- Part 1: environment ---------------------------------------------------
    db = build_database(STUDENT_ID)
    tools = UniversityTools(db)
    train_qs, test_qs = build_questions(db, STUDENT_ID)
    (out_dir / "database.json").write_text(json.dumps(db, indent=2))
    (out_dir / "questions.json").write_text(json.dumps({"train": train_qs, "test": test_qs}, indent=2))
    print(f"Database: {len(db['faculty'])} faculty, {len(db['courses'])} courses, {len(db['projects'])} projects")
    print(f"Questions: {len(train_qs)} train, {len(test_qs)} test")
    if args.quick:
        test_qs = test_qs[:5]

    # ---- model + LoRA ----------------------------------------------------------
    device = pick_device(args.device)
    args.device_used = device
    print(f"Loading {args.model} on {device} ...")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model.to(device)
    lora_cfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0, bias="none",
                          task_type="CAUSAL_LM",
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora_cfg)   # LoRA B matrices start at 0 -> identical to the base model
    model.print_trainable_parameters()
    agent = Agent(model, tok, tools, device, max_new_tokens=args.max_new_tokens)

    # ---- Part 2: initial evaluation -------------------------------------------
    before, eps_b = evaluate(agent, test_qs, "before", out_dir, args.gen_batch_size)

    # ---- Part 3: REINFORCE -----------------------------------------------------
    logs = train_reinforce(agent, train_qs, args, out_dir)
    model.save_pretrained(out_dir / "final_lora_adapter")
    print(f"Adapter saved to {out_dir / 'final_lora_adapter'}")

    # ---- Part 4: evaluation after training + comparison ------------------------
    after, eps_a = evaluate(agent, test_qs, "after", out_dir, args.gen_batch_size)
    (out_dir / "comparison.json").write_text(json.dumps({"before": before, "after": after}, indent=2))
    write_report(before, after, eps_b, eps_a, logs, args, out_dir)
    print("\n            accuracy  avg_calls  invalid%")
    print(f"  before    {before['accuracy']:7.2%}  {before['avg_tool_calls']:9.2f}  {before['invalid_request_pct']:7.1f}")
    print(f"  after     {after['accuracy']:7.2%}  {after['avg_tool_calls']:9.2f}  {after['invalid_request_pct']:7.1f}")


if __name__ == "__main__":
    main()
