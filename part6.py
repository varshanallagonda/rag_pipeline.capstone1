# Part 6: answers with citations + answer evaluation.
# Needs Parts 1-5 in the same session and GEMINI_API_KEY (see the key cell):  %run -i part6.py

import json, re, time
from google import genai

assert globals().get("GEMINI_API_KEY"), "Set GEMINI_API_KEY first (see the key cell)."
GEMINI_MODEL = globals().get("GEMINI_MODEL", "gemini-2.5-flash")
PAUSE = globals().get("PAUSE", 4)                 # seconds between calls: the free tier limits requests per minute
N_QUESTIONS = globals().get("N_QUESTIONS", None)  # None = all golden questions
client = genai.Client(api_key=GEMINI_API_KEY)
_last_call = [0.0]

# ---------- the LLM call (timed, cached, token counts) ----------
@step("llm")
def llm(prompt):
    last = None
    for attempt in range(6):
        gap = PAUSE - (time.time() - _last_call[0])
        if gap > 0:
            time.sleep(gap)
        try:
            start = time.perf_counter()
            resp = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
            latency = round(time.perf_counter() - start, 3)
            _last_call[0] = time.time()
            usage = resp.usage_metadata
            return {"text": resp.text or "", "latency": latency,
                    "tokens_in": getattr(usage, "prompt_token_count", 0) or 0,
                    "tokens_out": getattr(usage, "candidates_token_count", 0) or 0}
        except Exception as e:
            last = e
            if any(s in str(e) for s in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE")):
                time.sleep(15 * (attempt + 1))      # rate limit or busy server: wait and retry
                continue
            raise
    raise last

# ---------- answer with citations ----------
SYSTEM = """You answer questions using ONLY the numbered passages below, which come from research papers.
- Cite every claim with the passage number in square brackets, like [1] or [2][3].
- If the passages do not contain the answer, reply exactly: I could not find this in the documents.
- Be concise: 1 to 3 sentences. Do not use outside knowledge."""

def passages_text(ids):
    return "\n\n".join(f"[{n}] ({by_id[i]['doc_id']}, page {by_id[i]['page']})\n{by_id[i]['text']}"
                       for n, i in enumerate(ids, 1))

def build_prompt(question, ids):
    return f"{SYSTEM}\n\nPassages:\n{passages_text(ids)}\n\nQuestion: {question}\nAnswer:"

def parse_citations(text):
    nums = []
    for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", text):
        nums += [int(n) for n in re.split(r"\s*,\s*", group)]
    return sorted(set(nums))

def answer(question, cfg):
    ids = retrieve(question, cfg)
    out = llm(build_prompt(question, ids))
    cited = parse_citations(out["text"])
    valid = [n for n in cited if 1 <= n <= len(ids)]
    return {"question": question, "answer": out["text"].strip(), "ids": ids,
            "sources": [(by_id[ids[n - 1]]["doc_id"], by_id[ids[n - 1]]["page"]) for n in valid],
            "abstained": "could not find" in out["text"].lower(),
            "citation_ok": bool(cited) and len(valid) == len(cited),
            "latency": out["latency"], "tokens_in": out["tokens_in"], "tokens_out": out["tokens_out"]}

def ask(question, cfg=None):
    cfg = cfg or LADDER[-1]
    a = answer(question, cfg)
    print("Q:", question, f"\n   config: {cfg.name} | {a['latency']}s | tokens in/out {a['tokens_in']}/{a['tokens_out']}")
    print("A:", a["answer"])
    for doc, page in a["sources"]:
        print(f"   source: {doc}, page {page}")
    save()
    return a

print("Examples (model:", GEMINI_MODEL, ")\n")
for q in ["How many parameters do BERT BASE and BERT LARGE have?",
          "Why does LoRA not slow down inference?",
          "What is the capital of France?"]:      # the last one is not in the papers: it should refuse
    ask(q)
    print()

# ---------- answer evaluation (LLM as judge) ----------
JUDGE = """You are grading an answer from a question-answering system.

Question: {q}

Reference passages (they contain the correct answer):
{ref}

Passages the system was given:
{ctx}

System answer: {ans}

Reply with JSON only, like {{"correct": true, "faithful": true}}.
correct = the answer agrees with the reference passages.
faithful = every claim in the answer is supported by the passages the system was given (no outside knowledge)."""

def judge(g, a):
    ref = "\n\n".join(by_id[i]["text"][:1500] for i in g["relevant"][:2])
    out = llm(JUDGE.format(q=g["q"], ref=ref, ctx=passages_text(a["ids"]), ans=a["answer"]))
    try:
        verdict = json.loads(re.search(r"\{.*\}", out["text"], re.S).group(0))
        return bool(verdict["correct"]), bool(verdict["faithful"])
    except Exception:
        return None, None                                   # judge reply could not be read

hit_of = {(r.config, r.q): r.hit for r in results.itertuples()}
questions = golden if N_QUESTIONS is None else list(np.random.default_rng(42).permutation(golden)[:N_QUESTIONS])
ANSWER_CONFIGS = globals().get("ANSWER_CONFIGS", [BASELINE, LADDER[-1]])
print(f"Evaluating {len(questions)} questions x {len(ANSWER_CONFIGS)} configs: up to {2 * len(questions) * len(ANSWER_CONFIGS)} LLM calls. Cached calls are free on a rerun.")

rows = []
for cfg in ANSWER_CONFIGS:
    for g in questions:
        a = answer(g["q"], cfg)
        if a["abstained"]:
            correct, faithful = False, True
        else:
            correct, faithful = judge(g, a)
        rows.append({"config": cfg.name, "type": g["type"], "q": g["q"], "answer": a["answer"],
                     "retrieval_hit": hit_of.get((cfg.name, g["q"])),
                     "correct": correct, "faithful": faithful, "abstained": a["abstained"],
                     "citation_ok": a["citation_ok"], "latency": a["latency"],
                     "tokens_in": a["tokens_in"], "tokens_out": a["tokens_out"]})
    save()
ans = pd.DataFrame(rows)
for col in ("correct", "faithful"):
    ans[col] = ans[col].astype("float")                     # None -> NaN (judge reply unreadable)

summary = ans.groupby("config", sort=False).agg(
    correct=("correct", "mean"), faithful=("faithful", "mean"), abstained=("abstained", "mean"),
    citations_valid=("citation_ok", "mean"), latency_s=("latency", "mean"),
    tokens_in=("tokens_in", "mean"), tokens_out=("tokens_out", "mean")).round(3)
print("\nAnswer scorecard:")
display(summary)
print("Answer correctness when retrieval found / missed a relevant chunk:")
display(ans.pivot_table(index="config", columns="retrieval_hit", values="correct", aggfunc=["mean", "count"], sort=False).round(3))
print("Unreadable judge replies:", int(ans.correct.isna().sum()))

wrong = ans[(ans.config == ANSWER_CONFIGS[-1].name) & (ans.correct == 0)]
print(f"\n{ANSWER_CONFIGS[-1].name}: {len(wrong)} wrong or refused answers. First 4:")
for r in wrong.head(4).itertuples():
    print(f"  Q: {r.q}\n  A: {' '.join(r.answer.split())[:160]}\n  (retrieval hit: {r.retrieval_hit}, abstained: {r.abstained})\n")
