"""Descriptive instruction metrics (Table 1) and automatic acceptance checks.

Runtime protocol: every metric is computed on one formulation with 1 untimed warm-up call followed
by N timed repetitions (config: instructions.metric_runtime); median wall time (perf_counter) is
reported. One-time model/lexicon/tokenizer loading is excluded and timed separately.
"""
from __future__ import annotations

import json
import platform
import statistics
import time
from pathlib import Path

from pilot import textmetrics as tm
from pilot.common import ROOT, load_config

MIS_REPO, MIS_REVISION = "s-nlp/Mutual_Implication_Score", "532ad7079bdbf7352948cc463f525cf57f026cc8"


def timed(fn, warmup: int, reps: int):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        ts.append(time.perf_counter() - t0)
    return out, statistics.median(ts) * 1000


def machine() -> dict:
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "unknown")
    import os
    return {"cpu": cpu, "logical_cpus": os.cpu_count(), "python": platform.python_version(), "device": "cpu"}


# --------------------------------------------------------------------------- lexical / syntactic
class Syntax:
    def __init__(self):
        import spacy
        t0 = time.perf_counter()
        self.nlp = spacy.load("en_core_web_sm")
        self.load_s = time.perf_counter() - t0
        self.version = f"spacy {spacy.__version__}, en_core_web_sm {self.nlp.meta['version']}"

    def mean_dependency_distance(self, text: str) -> float:
        """Mean |head - dependent| over non-punctuation, non-root tokens (Liu 2008)."""
        doc = self.nlp(text)
        d = [abs(t.i - t.head.i) for t in doc if not t.is_punct and t.dep_ != "ROOT"]
        return sum(d) / len(d)


def mean_zipf(text: str) -> float:
    """Mean wordfreq Zipf frequency (en, wordlist='best') over the FRE word list, lower-cased.
    wordfreq splits hyphenated compounds internally and returns the combined frequency."""
    from wordfreq import zipf_frequency
    ws = tm.words(text)
    return sum(zipf_frequency(w.lower(), "en", wordlist="best") for w in ws) / len(ws)


# --------------------------------------------------------------------------- tokenizers
def ollama_model_blob(tag: str) -> Path:
    name, _, ver = tag.partition(":")
    base = ROOT / "external" / "ollama_models"
    man = json.loads((base / "manifests" / "registry.ollama.ai" / "library" / name / ver).read_text())
    layer = next(l for l in man["layers"] if l["mediaType"] == "application/vnd.ollama.image.model")
    return base / "blobs" / layer["digest"].replace(":", "-")


def load_tokenizers() -> dict:
    """Llama: tokenizer embedded in the Ollama GGUF (HF repo is gated). Others: pinned HF revision."""
    from transformers import AutoTokenizer
    toks = {}
    for m in load_config()["models"]:
        t0 = time.perf_counter()
        if m["key"] == "llama":
            blob = ollama_model_blob(m["ollama_tag"])
            tok = AutoTokenizer.from_pretrained(str(blob.parent), gguf_file=blob.name)
            src = f"GGUF in Ollama blob {blob.name} ({m['ollama_tag']})"
        else:
            kw = {"fix_mistral_regex": True} if m["key"] == "ministral" else {}  # transformers warns the
            # shipped Ministral pre-tokenizer regex is wrong; this flag applies the upstream fix
            tok = AutoTokenizer.from_pretrained(m["hf_tokenizer"], revision=m["hf_revision"], **kw)
            src = f"HF {m['hf_tokenizer']}@{m['hf_revision']}" + (" (fix_mistral_regex=True)" if kw else "")
        toks[m["key"]] = {"tok": tok, "source": src, "load_s": time.perf_counter() - t0}
    return toks


# --------------------------------------------------------------------------- MIS
class MISScorer:
    def __init__(self):
        from huggingface_hub import snapshot_download
        from mutual_implication_score import MIS
        t0 = time.perf_counter()
        path = snapshot_download(MIS_REPO, revision=MIS_REVISION)
        self.mis = MIS(model_name=path, device="cpu")
        self.load_s = time.perf_counter() - t0
        import importlib.metadata as md
        self.version = (f"{MIS_REPO}@{MIS_REVISION}; mutual_implication_score "
                        f"{md.version('mutual_implication_score')} (git b47c88e); torch {md.version('torch')}; cpu")

    def score(self, a: str, b: str) -> float:
        """Same computation as MIS.compute (git b47c88e) for one pair: sigmoid of TwoFoldRoberta on the
        (a,b) and (b,a) encodings. Re-implemented only because the package's final float(e) fails on
        1-element arrays under numpy>=2.5; the model call and tokenisation are identical."""
        import torch
        m = self.mis
        with torch.no_grad():
            t1 = m.tokenizer([a], [b], padding=True, truncation="longest_first", return_tensors="pt").to(m.device)
            t2 = m.tokenizer([b], [a], padding=True, truncation="longest_first", return_tensors="pt").to(m.device)
            return float(torch.sigmoid(m.model(t1, t2)).reshape(-1)[0])
