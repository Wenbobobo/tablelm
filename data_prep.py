"""
Data preparation, disjoint split construction, byte-level BPE tokenizer training,
and WikiBigEdit-style continual editing benchmark for wtable-lm reproduction.
"""
import ast
import hashlib
import json
import os
import random
import re
import site
from collections import Counter


def extract_english_docs():
    """Extract unique, clean English technical prose from local Python stdlib & packages."""
    paths = ["/usr/lib/python3.11"] + site.getsitepackages()
    docs = []
    seen_sha = set()

    for base in paths:
        if not os.path.exists(base):
            continue
        for root, dirs, files in os.walk(base):
            dirs[:] = [d for d in dirs if d not in ("test", "tests", "__pycache__", "idlelib")]
            for f in sorted(files):
                if not f.endswith(".py"):
                    continue
                p = os.path.join(root, f)
                try:
                    with open(p, "r", encoding="utf-8", errors="ignore") as fh:
                        src = fh.read()
                    tree = ast.parse(src)
                except Exception:
                    continue
                for node in ast.walk(tree):
                    if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                        ds = ast.get_docstring(node, clean=True)
                        if ds and len(ds) >= 120:
                            ds = re.sub(r"[ \t]+", " ", ds).strip()
                            ds = re.sub(r"\n{3,}", "\n\n", ds)
                            ascii_ratio = sum(1 for c in ds if ord(c) < 128) / max(1, len(ds))
                            alpha_ratio = sum(1 for c in ds if c.isalpha()) / max(1, len(ds))
                            if ascii_ratio > 0.95 and alpha_ratio > 0.55:
                                h = hashlib.sha256(ds.encode("utf-8")).hexdigest()
                                if h not in seen_sha:
                                    seen_sha.add(h)
                                    docs.append((h, ds))
    return docs


def generate_qa_templates_and_editing_benchmark(seed=42):
    """
    Generate:
    1. Background QA training docs (disjoint entities) so the model learns 'Question: ...\\nAnswer: ...' format.
    2. 200 sequential WikiBigEdit-style facts (subject, relation, question, rephrase, old_answer, new_answer)
       plus 80 unrelated locality questions for continual editing evaluation.
    """
    rng = random.Random(seed)

    # Background QA docs (entities completely disjoint from editing benchmark)
    bg_subjects = [
        "Alder", "Birch", "Cedar", "Delta", "Ember", "Frost", "Grove", "Haven",
        "Ivory", "Jasper", "Kestrel", "Linden", "Maple", "Nectar", "Ochre", "Prism",
        "Quartz", "Ridge", "Sable", "Timber", "Umber", "Vale", "Willow", "Zephyr",
        "Beryl", "Coral", "Dune", "Flint", "Glade", "Heath", "Inlet", "Knoll",
    ]
    bg_cities = [
        "Norwich", "Bremen", "Ghent", "Aarhus", "Lille", "Modena", "Parma", "Siena",
        "Toledo", "Bilbao", "Braga", "Coimbra", "Graz", "Linz", "Basel", "Bern",
    ]
    bg_people = [
        "Clara Vance", "Arthur Reed", "Nora Hale", "Owen Brooks", "Iris Shaw",
        "Liam Cross", "Maya Cole", "Evan Frost", "Elena Ward", "Miles Grant",
        "Hannah Bell", "Victor Lane", "Grace Ross", "Julian Fox", "Tessa Ray", "Leo Park",
    ]
    bg_qa_docs = []
    for i, subj in enumerate(bg_subjects):
        city = bg_cities[i % len(bg_cities)]
        person = bg_people[i % len(bg_people)]
        year = 1950 + (i * 3) % 70
        doc = (
            f"Question: Where is {subj} Lab located?\nAnswer: {city}\n\n"
            f"Question: Who leads {subj} Lab?\nAnswer: {person}\n\n"
            f"Question: When was {subj} Lab founded?\nAnswer: {year}\n"
        )
        bg_qa_docs.append(doc)

    # Continual editing benchmark (200 sequential facts + 80 locality questions)
    prefixes = [
        "Apex", "Beacon", "Crest", "Dynamo", "Echo", "Forge", "Gala", "Helix",
        "Icon", "Juno", "Kinetic", "Lumen", "Matrix", "Nova", "Orbit", "Pulse",
        "Quasar", "Relay", "Solar", "Titan", "Unity", "Vertex", "Wave", "Xenon",
        "Yield", "Zenith", "Aero", "Bolt", "Core", "Drift",
    ]
    suffixes = ["FC", "Tech", "Labs", "Works", "Group", "Corp", "Media", "Air"]
    relations = [
        ("head coach", "Who is the head coach of {s}?", "Which person serves as the head coach of {s}?"),
        ("capital city", "What is the headquarters city of {s}?", "Where is the main office of {s} located?"),
        ("chief director", "Who is the chief director of {s}?", "Who directs operations at {s}?"),
        ("founding year", "What year was {s} established?", "When was {s} officially founded?"),
    ]
    new_names = [
        "Alice Chen", "Bruno Silva", "Celine Roy", "David Kim", "Eva Novak",
        "Felix Otto", "Gina Rossi", "Hugo Lind", "Ines Vega", "Jonas Berg",
        "Kira Sato", "Lucas Meyer", "Mona Patel", "Nils Holm", "Olga Krol",
        "Paul Weber", "Quinn Diaz", "Rosa Cruz", "Sami Nouri", "Tara Okafor",
        "Umar Khan", "Vera Popov", "Will Scott", "Yara Haddad", "Zane Miller",
    ]
    new_cities = [
        "Zurich", "Osaka", "Lyon", "Porto", "Turin", "Malmo", "Cork", "Genoa",
        "Fukuoka", "Toulouse", "Antwerp", "Utrecht", "Bologna", "Valencia", "Bergen", "Gdansk",
    ]

    all_entities = [f"{p} {s}" for p in prefixes for s in suffixes]
    rng.shuffle(all_entities)

    edit_entities = all_entities[:200]
    loc_entities = all_entities[200:240]

    edits = []
    for idx, ent in enumerate(edit_entities):
        rel_name, q_tmpl, r_tmpl = relations[idx % len(relations)]
        if rel_name in ("head coach", "chief director"):
            ans = new_names[(idx * 7 + 3) % len(new_names)]
        elif rel_name == "capital city":
            ans = new_cities[(idx * 5 + 1) % len(new_cities)]
        else:
            ans = str(1980 + (idx * 11) % 45)
        edits.append({
            "id": idx,
            "subject": ent,
            "relation": rel_name,
            "question": f"Question: {q_tmpl.format(s=ent)}\nAnswer:",
            "rephrase": f"Question: {r_tmpl.format(s=ent)}\nAnswer:",
            "answer": f" {ans}",
        })

    locality = []
    for idx, ent in enumerate(loc_entities):
        rel_name, q_tmpl, _ = relations[idx % len(relations)]
        locality.append({
            "id": idx,
            "subject": ent,
            "relation": rel_name,
            "question": f"Question: {q_tmpl.format(s=ent)}\nAnswer:",
        })

    return bg_qa_docs, {"edits": edits, "locality": locality}


class SimpleBPE:
    """Clean, fast byte-level BPE tokenizer with token 0 = <eos>."""

    def __init__(self, vocab_size=1024):
        self.vocab_size = vocab_size
        self.eos_id = 0
        # 0: <eos>, 1..256: raw bytes 0..255, 257+: merged tokens
        self.merges = []  # list of (a, b, new_id)
        self.id_to_bytes = {0: b"<eos>"}
        for b in range(256):
            self.id_to_bytes[b + 1] = bytes([b])
        self.merge_map = {}

    def train(self, texts, sample_chars=400_000):
        # Concatenate a representative sample for fast BPE training
        buf = []
        total = 0
        for t in texts:
            buf.append(t)
            total += len(t)
            if total >= sample_chars:
                break
        corpus = "\n".join(buf)
        # Pre-tokenize into chunks (words with leading space, punctuation, newlines)
        chunks = re.findall(r" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+", corpus)
        word_counts = Counter(chunks)

        # Represent each unique chunk as tuple of token IDs (byte + 1)
        vocab = {tuple(b + 1 for b in w.encode("utf-8")): c for w, c in word_counts.items()}

        num_merges = self.vocab_size - 257
        for i in range(num_merges):
            pair_counts = Counter()
            for seq, cnt in vocab.items():
                if len(seq) < 2:
                    continue
                for j in range(len(seq) - 1):
                    pair_counts[(seq[j], seq[j + 1])] += cnt
            if not pair_counts:
                break
            best_pair, best_cnt = pair_counts.most_common(1)[0]
            if best_cnt < 2:
                break
            new_id = 257 + i
            self.merges.append((best_pair[0], best_pair[1], new_id))
            self.merge_map[best_pair] = new_id
            self.id_to_bytes[new_id] = self.id_to_bytes[best_pair[0]] + self.id_to_bytes[best_pair[1]]

            # Apply merge across vocab
            a, b = best_pair
            new_vocab = {}
            for seq, cnt in vocab.items():
                if len(seq) < 2 or a not in seq:
                    new_vocab[seq] = cnt
                    continue
                out = []
                j = 0
                n = len(seq)
                while j < n:
                    if j + 1 < n and seq[j] == a and seq[j + 1] == b:
                        out.append(new_id)
                        j += 2
                    else:
                        out.append(seq[j])
                        j += 1
                new_vocab[tuple(out)] = cnt
            vocab = new_vocab

        self.vocab_size = 257 + len(self.merges)
        self._build_encode_cache()

    def _build_encode_cache(self):
        self._chunk_cache = {}
        self.merge_rank = {(a, b): idx for idx, (a, b, _) in enumerate(self.merges)}
        self.merge_new_id = {(a, b): nid for a, b, nid in self.merges}

    def _encode_chunk(self, chunk):
        if chunk in self._chunk_cache:
            return self._chunk_cache[chunk]
        seq = [b + 1 for b in chunk.encode("utf-8")]
        while len(seq) >= 2:
            best_rank = None
            best_pair = None
            for j in range(len(seq) - 1):
                p = (seq[j], seq[j + 1])
                r = self.merge_rank.get(p)
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_pair = p
            if best_pair is None:
                break
            nid = self.merge_new_id[best_pair]
            a, b = best_pair
            out = []
            j = 0
            n = len(seq)
            while j < n:
                if j + 1 < n and seq[j] == a and seq[j + 1] == b:
                    out.append(nid)
                    j += 2
                else:
                    out.append(seq[j])
                    j += 1
            seq = out
        if len(self._chunk_cache) < 50000:
            self._chunk_cache[chunk] = seq
        return seq

    def encode(self, text):
        ids = []
        for chunk in re.findall(r" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+", text):
            ids.extend(self._encode_chunk(chunk))
        return ids

    def decode(self, ids):
        parts = []
        for idx in ids:
            if idx == self.eos_id:
                continue
            b = self.id_to_bytes.get(int(idx), b"")
            parts.append(b)
        return b"".join(parts).decode("utf-8", errors="replace")

    def word_boundary_tables(self):
        starts_alnum = [False] * self.vocab_size
        ends_alnum = [False] * self.vocab_size
        for tid in range(1, self.vocab_size):
            s = self.id_to_bytes[tid].decode("utf-8", errors="ignore")
            if s:
                starts_alnum[tid] = s[0].isalnum()
                ends_alnum[tid] = s[-1].isalnum()
        return starts_alnum, ends_alnum

    def save(self, path):
        data = {
            "vocab_size": self.vocab_size,
            "eos_id": self.eos_id,
            "merges": self.merges,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        tok = cls(vocab_size=data["vocab_size"])
        tok.eos_id = data["eos_id"]
        tok.merges = [tuple(m) for m in data["merges"]]
        tok.id_to_bytes = {0: b"<eos>"}
        for b in range(256):
            tok.id_to_bytes[b + 1] = bytes([b])
        for a, b, nid in tok.merges:
            tok.id_to_bytes[nid] = tok.id_to_bytes[a] + tok.id_to_bytes[b]
        tok._build_encode_cache()
        return tok


def prepare_all(out_dir="data", vocab_size=1024, seed=42):
    os.makedirs(out_dir, exist_ok=True)
    docs = extract_english_docs()
    rng = random.Random(seed)
    rng.shuffle(docs)

    # Disjoint splits matching paper ratio (~3.15x compile:train)
    n_val = 250
    n_test = 250
    val_docs = docs[:n_val]
    test_docs = docs[n_val : n_val + n_test]
    rem = docs[n_val + n_test :]
    n_compile = int(len(rem) * 0.76)
    compile_docs = rem[:n_compile]
    train_docs = rem[n_compile:]

    # Add disjoint background QA docs to compile & train so model knows QA format
    bg_qa_docs, wbe_data = generate_qa_templates_and_editing_benchmark(seed=seed)
    for i, qd in enumerate(bg_qa_docs):
        h = hashlib.sha256(qd.encode("utf-8")).hexdigest()
        if i % 2 == 0:
            compile_docs.append((h, qd))
        else:
            train_docs.append((h, qd))

    # Verify zero overlap between held-out and compile/train
    heldout_hashes = {h for h, _ in val_docs} | {h for h, _ in test_docs}
    compile_docs = [(h, d) for h, d in compile_docs if h not in heldout_hashes]
    train_docs = [(h, d) for h, d in train_docs if h not in heldout_hashes]

    def write_jsonl(path, items):
        with open(path, "w", encoding="utf-8") as f:
            for h, text in items:
                f.write(json.dumps({"sha256": h, "text": text}) + "\n")

    write_jsonl(os.path.join(out_dir, "compile_docs.jsonl"), compile_docs)
    write_jsonl(os.path.join(out_dir, "train_docs.jsonl"), train_docs)
    write_jsonl(os.path.join(out_dir, "val_docs.jsonl"), val_docs)
    write_jsonl(os.path.join(out_dir, "test_docs.jsonl"), test_docs)

    with open(os.path.join(out_dir, "wbe_mini.json"), "w", encoding="utf-8") as f:
        json.dump(wbe_data, f, indent=2)

    # Train BPE tokenizer on compile corpus only
    tok = SimpleBPE(vocab_size=vocab_size)
    tok.train([d for _, d in compile_docs], sample_chars=350_000)
    tok.save(os.path.join(out_dir, "bpe1k.json"))

    # Pre-encode splits for fast loading
    import numpy as np

    def encode_split(items, name):
        all_ids = []
        total_words = 0
        for _, text in items:
            ids = tok.encode(text)
            all_ids.append(tok.eos_id)
            all_ids.extend(ids)
            total_words += len(text.split())
        all_ids.append(tok.eos_id)
        arr = np.array(all_ids, dtype=np.int32)
        np.save(os.path.join(out_dir, f"{name}_tokens.npy"), arr)
        return len(arr), total_words

    c_toks, c_words = encode_split(compile_docs, "compile")
    t_toks, t_words = encode_split(train_docs, "train")
    v_toks, v_words = encode_split(val_docs, "val")
    te_toks, te_words = encode_split(test_docs, "test")

    meta = {
        "vocab_size": tok.vocab_size,
        "eos_id": tok.eos_id,
        "splits": {
            "compile": {"docs": len(compile_docs), "tokens": c_toks, "words": c_words},
            "train": {"docs": len(train_docs), "tokens": t_toks, "words": t_words},
            "val": {"docs": len(val_docs), "tokens": v_toks, "words": v_words},
            "test": {"docs": len(test_docs), "tokens": te_toks, "words": te_words},
        },
        "heldout_sha256_count": len(heldout_hashes),
        "compile_to_train_token_ratio": round(c_toks / max(1, t_toks), 2),
        "wbe_edits": len(wbe_data["edits"]),
        "wbe_locality": len(wbe_data["locality"]),
    }
    with open(os.path.join(out_dir, "split_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))
    return meta


if __name__ == "__main__":
    prepare_all()
