import re
from collections import Counter
from typing import Any
from collections.abc import Iterable
from .io_helpers import read_text_file
from config import VALID_EXTS, MIN_LEN_FOR_INCLUDE, STOPWORDS

# optional heavy deps
try:
    from snownlp import SnowNLP  # type: ignore
except Exception:
    SnowNLP = None  # type: ignore

try:
    import textstat  # type: ignore
except Exception:
    textstat = None  # type: ignore

import jieba


def is_text_file(filename: str) -> bool:
    return filename.lower().endswith(VALID_EXTS)


def clean_text(s: str) -> str:
    s = re.sub(r"```[\s\S]*?```", " ", s)
    s = re.sub(r"`[^`]+`", " ", s)
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"(?m)^(?:\s{4,}|\t).*$", " ", s)
    s = re.sub(r"[\s]+", " ", s)
    return s.strip()


def tokenize_cn(text: str) -> list[str]:
    toks = jieba.lcut(text)
    return [t for t in toks if t.strip() and re.search(r"[\u4e00-\u9fffA-Za-z0-9]", t)]


def compute_from_paths(
    paths: Iterable[str],
) -> tuple[dict[str, int], dict[str, int], dict[str, int], int, int]:
    all_counter: Counter = Counter()
    filtered_counter: Counter = Counter()
    sw_counter: Counter = Counter()
    total_tokens = 0
    num_files = 0
    for p in paths:
        raw = read_text_file(p)
        text = clean_text(raw)
        if len(text) < MIN_LEN_FOR_INCLUDE:
            continue
        toks = tokenize_cn(text)
        if not toks:
            continue
        num_files += 1
        all_counter.update(toks)
        sw_counter.update([t for t in toks if t in STOPWORDS])
        filtered_counter.update([t for t in toks if t not in STOPWORDS])
        total_tokens += len(toks)
    return (
        dict(all_counter),
        dict(filtered_counter),
        dict(sw_counter),
        total_tokens,
        num_files,
    )


def analyze_text_file(filepath: str) -> dict[str, Any]:
    text = read_text_file(filepath).strip()
    sentences = [s.strip() for s in re.split(r"[。！？!?\.]+", text) if s.strip()]
    out: dict[str, Any] = {"sentence_count": len(sentences)}
    # sentiment
    if SnowNLP is not None and sentences:
        try:
            scores = [SnowNLP(s).sentiments for s in sentences]
            out["avg_sentiment"] = sum(scores) / len(scores)
        except Exception:
            out["avg_sentiment"] = None
    else:
        out["avg_sentiment"] = None
    # textstat measures (may be English-oriented)
    if textstat is not None:
        try:
            out["flesch_reading_ease"] = textstat.flesch_reading_ease(text)  # type: ignore
            out["smog_index"] = textstat.smog_index(text)  # type: ignore
            out["dale_chall_score"] = textstat.dale_chall_readability_score(text)  # type: ignore
            out["avg_sentence_length"] = textstat.avg_sentence_length(text)  # type: ignore
            out["avg_syllables_per_word"] = textstat.avg_syllables_per_word(text)  # type: ignore
        except Exception:
            out.update(
                {
                    "flesch_reading_ease": None,
                    "smog_index": None,
                    "dale_chall_score": None,
                    "avg_sentence_length": None,
                    "avg_syllables_per_word": None,
                }
            )
    else:
        out.update(
            {
                "flesch_reading_ease": None,
                "smog_index": None,
                "dale_chall_score": None,
                "avg_sentence_length": None,
                "avg_syllables_per_word": None,
            }
        )
    return out
