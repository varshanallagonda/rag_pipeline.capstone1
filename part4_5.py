# Part 4 + Part 5: golden set and ladder. Run in the same session as Parts 1-3:  %run -i part4_5.py

# ---- Part 4: golden set ----

GOLDEN = [
    # (question, document, phrases that must all appear in a relevant chunk, type)
    ("How many parallel attention heads does the base Transformer use?", "attention-is-all-you-need", [r"h\s*=\s*8|8 parallel attention"], "keyword"),
    ("Which optimizer was used to train the Transformer, and with what beta values?", "attention-is-all-you-need", [r"Adam", r"0\.98"], "keyword"),
    ("What is the inner-layer dimensionality of the feed-forward network in the base Transformer?", "attention-is-all-you-need", [r"dff\s*=\s*2048"], "keyword"),
    ("Why is the dot product divided by the square root of d_k?", "attention-is-all-you-need", [r"extremely small gradients"], "semantic"),
    ("What BLEU score did the big Transformer reach on WMT 2014 English-to-German?", "attention-is-all-you-need", [r"28\.4"], "keyword"),
    ("How does the Transformer know the order of the tokens?", "attention-is-all-you-need", [r"sine and cosine"], "semantic"),
    ("How is the learning rate changed during Transformer training?", "attention-is-all-you-need", [r"warmup"], "semantic"),
    ("What are the two unsupervised pre-training tasks of BERT?", "bert", [r"Next Sentence Prediction", r"Masked LM"], "semantic"),
    ("How many parameters do BERT BASE and BERT LARGE have?", "bert", [r"110M", r"340M"], "keyword"),
    ("What fraction of the input tokens does BERT hide during pre-training?", "bert", [r"mask 15% of all WordPiece"], "semantic"),
    ("What GLUE score did BERT LARGE reach on the leaderboard?", "bert", [r"80\.5"], "keyword"),
    ("Which learning rates were tried when fine-tuning BERT?", "bert", [r"5e-5, 4e-5"], "keyword"),
    ("How does DPR measure how well a passage matches a question?", "dpr", [r"dot product of their vectors"], "semantic"),
    ("Where do the negative passages come from when training DPR efficiently?", "dpr", [r"in-batch negatives"], "semantic"),
    ("By how much does DPR beat BM25 on top-20 retrieval accuracy?", "dpr", [r"9%-19%"], "keyword"),
    ("Which library is used to index and search the passage vectors?", "dpr", [r"index them using FAISS"], "keyword"),
    ("What are the two RAG variants that handle the retrieved documents differently?", "rag", [r"two RAG formulations|propose two models"], "semantic"),
    ("Which pre-trained model is the generator in RAG?", "rag", [r"Generator: BART"], "keyword"),
    ("What does RAG use as its non-parametric memory?", "rag", [r"dense vector index of Wikipedia"], "semantic"),
    ("By how much does LoRA cut the trainable parameters for GPT-3 175B?", "lora", [r"by 10,000 times"], "keyword"),
    ("Which parts of the Transformer does LoRA adapt in its experiments?", "lora", [r"only adapting the attention weights"], "semantic"),
    ("What happens to the original pre-trained weights when LoRA is used?", "lora", [r"keeping the pre-trained weights frozen|freezes the pretrained model weights"], "semantic"),
    ("Does LoRA make inference slower than a fully fine-tuned model?", "lora", [r"no (additional )?inference latency"], "semantic"),
    ("What shape does the accuracy curve have as the relevant document moves through the context?", "lost-in-the-middle", [r"distinctive U-shaped|results in a U-shaped"], "semantic"),
    ("Which two tasks are used to test how models use their input context?", "lost-in-the-middle", [r"multi-document question answering and key-value"], "semantic"),
    ("Which language models are evaluated in the long-context study?", "lost-in-the-middle", [r"MPT-30B-Instruct, LongChat"], "keyword"),
    ("Do models with a longer context window use their input better than their shorter versions?", "lost-in-the-middle", [r"extended-context models are not necessarily better"], "semantic"),
]

golden = []
for q, doc, must, kind in GOLDEN:
    relevant = [c["chunk_id"] for c in chunks if c["doc_id"] == doc and all(re.search(p, c["text"], re.I) for p in must)]
    golden.append({"q": q, "doc": doc, "type": kind, "relevant": relevant})

gs = pd.DataFrame([{"question": g["q"], "doc": g["doc"], "type": g["type"], "relevant_chunks": len(g["relevant"]),
                    "pages": sorted({by_id[i]["page"] for i in g["relevant"]})} for g in golden])
print(len(golden), "questions;", gs.type.value_counts().to_dict())
assert (gs.relevant_chunks > 0).all(), "a question has no relevant chunk: fix its phrase"
display(gs)

# ---- Part 5: ladder scorecard ----

def evaluate(cfg):
    rows = []
    for g in golden:
        trace = []
        current_trace.set(trace)
        ids = retrieve(g["q"], cfg)
        current_trace.set(None)
        relevant = set(g["relevant"])
        got = [i in relevant for i in ids]
        rows.append({"config": cfg.name, "type": g["type"], "q": g["q"],
                     "hit": float(any(got)),
                     "precision": sum(got) / cfg.k,
                     "recall": len(relevant & set(ids)) / len(relevant),
                     "mrr": next((1 / (r + 1) for r, ok in enumerate(got) if ok), 0.0),
                     "seconds": sum(t["seconds"] for t in trace)})
    save()
    return pd.DataFrame(rows)

results = pd.concat([evaluate(cfg) for cfg in LADDER], ignore_index=True)
metrics = ["hit", "precision", "recall", "mrr", "seconds"]
scorecard = results.groupby("config", sort=False)[metrics].mean().round(3)
scorecard.columns = [f"Hit@{BASELINE.k}", f"Precision@{BASELINE.k}", f"Recall@{BASELINE.k}", "MRR", "avg seconds"]
display(scorecard)

# ---- by question type ----

display(results.pivot_table(index="config", columns="type", values=["hit", "mrr"], aggfunc="mean", sort=False).round(3))

# ---- what the last config still misses ----

best = LADDER[-1]
missed = results[(results.config == best.name) & (results.hit == 0)]
print(f"{best.name}: {len(missed)} of {len(golden)} questions without a relevant chunk in the top {best.k}\n")
for q in missed.q:
    g = next(x for x in golden if x["q"] == q)
    got = retrieve(q, best)
    print("Q:", q, f"  [expected in {g['doc']}, pages {sorted({by_id[i]['page'] for i in g['relevant']})}]")
    for i in got[:2]:
        print("   got:", i, "|", " ".join(by_id[i]["text"].split())[:90])
