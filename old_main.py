#!/usr/bin/env python3
# analyze_by_category_v3.py
from __future__ import annotations

import os
import re
import json
import shutil
import traceback
from enum import Enum
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Tuple
from dataclasses import dataclass

import jieba
import pandas as pd
from wordcloud import WordCloud
import matplotlib.pyplot as plt

# Optional heavy deps (wrapped)
try:
    from snownlp import SnowNLP  # type: ignore
except Exception:
    SnowNLP = None  # type: ignore

try:
    import textstat  # type: ignore
except Exception:
    textstat = None  # type: ignore

# ================== CONFIG ==================
ROOT_FOLDER: str = "texts"
OUTPUT_ROOT: str = "results"
FONT_PATH: str = "assets/NotoSansSC-Regular.ttf"
VALID_EXTS: tuple[str, ...] = (".txt", ".md")
MIN_LEN_FOR_INCLUDE: int = 10

# Stopwords (you can load from file or extend)
STOPWORDS: set = set(
    [
        "的",
        "了",
        "是",
        "和",
        "我",
        "在",
        "就",
        "不",
        "也",
        "与",
        "你",
        "他",
        "她",
        "啊",
        "吗",
        "呢",
        "都",
        "而",
        "被",
        "很",
        "那",
        "这",
        "有",
        "之",
        "为",
        "其",
    ]
)


# Output style enum
class OutputStyle(Enum):
    Hierarchical = "hierarchical"
    Flat = "flat"


# Choose style
OUTPUT_STYLE: OutputStyle = OutputStyle.Hierarchical
FLAT_SEP: str = "."

# Clean results dir before run?
CLEAN_RESULTS: bool = True

# Candidate stopwords: top N frequent tokens across corpus (excluding default STOPWORDS)
CANDIDATE_STOPWORDS_TOPN: int = 200

# Threshold alarm: if stopword_ratio > STOPWORD_THRESHOLD, generate alert
STOPWORD_THRESHOLD: float = 0.12  # 12%

# Per-file heavy analysis (SnowNLP/textstat) - optional (may be slow)
ENABLE_PER_FILE_ANALYSIS: bool = True

# ============================================

# runtime counters / summary
processed_count = {"big": 0, "small": 0, "skipped": 0, "warnings": 0}
summary_rows: list[dict[str, Any]] = []
alerts: list[dict[str, Any]] = []


# ----------------- helpers -------------------
def is_text_file(fn: str) -> bool:
    return fn.lower().endswith(VALID_EXTS)


def read_file(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    except Exception:
        return ""


def clean_text(s: str) -> str:
    s = re.sub(r"```[\s\S]*?```", " ", s)
    s = re.sub(r"`[^`]+`", " ", s)
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"(?m)^(?:\s{4,}|\t).*$", " ", s)
    s = re.sub(r"[\s]+", " ", s)
    return s.strip()


def tokenize_cn(text: str) -> List[str]:
    toks = jieba.lcut(text)
    return [t for t in toks if t.strip() and re.search(r"[\u4e00-\u9fffA-Za-z0-9]", t)]


def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def safe_print(msg: str) -> None:
    # centralized printing, could be enhanced to log levels
    print(msg)


# ---------- file-level analysis (optional) ----------
def analyze_text_file(filepath: str) -> Dict[str, Any]:
    """
    Use the demo logic you provided: sentence split, SnowNLP sentiment average,
    and several textstat readability metrics if available.
    Returns a dict of metrics (or partial metrics if libs missing).
    """
    text = read_file(filepath).strip()
    # naive sentence split for Chinese+EN punctuation
    sentences = [s.strip() for s in re.split(r"[。！？!?\.]+", text) if s.strip()]
    result: Dict[str, Any] = {"sentence_count": len(sentences)}
    # sentiment via SnowNLP if available
    if SnowNLP is not None and sentences:
        try:
            scores = [SnowNLP(s).sentiments for s in sentences]
            result["avg_sentiment"] = sum(scores) / len(scores)
        except Exception:
            result["avg_sentiment"] = None
    else:
        result["avg_sentiment"] = None
    # textstat readability (best-effort; may be English-oriented)
    if textstat is not None:
        try:
            result["flesch_reading_ease"] = textstat.flesch_reading_ease(text)
            result["smog_index"] = textstat.smog_index(text)
            result["dale_chall_score"] = textstat.dale_chall_readability_score(text)
            result["avg_sentence_length"] = textstat.avg_sentence_length(text)
            result["avg_syllables_per_word"] = textstat.avg_syllables_per_word(text)
        except Exception:
            # if textstat fails (likely for Chinese), set None
            result.update(
                {
                    "flesch_reading_ease": None,
                    "smog_index": None,
                    "dale_chall_score": None,
                    "avg_sentence_length": None,
                    "avg_syllables_per_word": None,
                }
            )
    else:
        result.update(
            {
                "flesch_reading_ease": None,
                "smog_index": None,
                "dale_chall_score": None,
                "avg_sentence_length": None,
                "avg_syllables_per_word": None,
            }
        )
    return result


# ---------- CSV / WordCloud writers ----------
def save_topn_csv(counter: Counter, outpath: str, n: int = 20) -> None:
    top = counter.most_common(n)
    pd.DataFrame(top, columns=["word", "count"]).to_csv(
        outpath, index=False, encoding="utf-8"
    )


def save_stopword_stats_csv(
    sw_counter: Counter, total_tokens: int, outpath: str
) -> None:
    rows: list[Tuple[str, int, int, float]] = []
    total = int(total_tokens)
    for w, cnt in sw_counter.most_common():
        ratio = (cnt / total) if total > 0 else 0.0
        rows.append((w, int(cnt), total, float(ratio)))
    df = pd.DataFrame(rows, columns=["word", "count", "total_tokens", "ratio"])
    df.to_csv(outpath, index=False, encoding="utf-8")


def save_stopword_summary_csv(
    num_files: int, total_tokens: int, sw_count: int, outpath: str
) -> None:
    df = pd.DataFrame(
        [
            {
                "num_files": int(num_files),
                "total_tokens": int(total_tokens),
                "stopword_count": int(sw_count),
                "stopword_ratio": float(
                    sw_count / total_tokens if total_tokens > 0 else 0.0
                ),
            }
        ]
    )
    df.to_csv(outpath, index=False, encoding="utf-8")


def save_wordcloud(
    counter: Counter, outpath: str, font_path: str = FONT_PATH, topn: int = 80
) -> bool:
    if not counter or sum(counter.values()) == 0:
        return False
    try:
        top = dict(counter.most_common(topn))
        if font_path and os.path.exists(font_path):
            wc = WordCloud(
                font_path=font_path, width=900, height=450
            ).generate_from_frequencies(top)
        else:
            wc = WordCloud(width=900, height=450).generate_from_frequencies(top)
        plt.figure(figsize=(10, 5))
        plt.imshow(wc, interpolation="bilinear")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(outpath, dpi=150)
        plt.close()
        return True
    except Exception as e:
        safe_print(f"[WARN] wordcloud failed for {outpath}: {e}")
        return False


# ---------- compute tokens / counters ----------
def compute_from_paths(
    paths: Iterable[str],
) -> Tuple[Counter, Counter, Counter, int, int]:
    all_counter = Counter()
    filtered_counter = Counter()
    sw_counter = Counter()
    total_tokens = 0
    num_files = 0
    for p in paths:
        txt = read_file(p)
        txt = clean_text(txt)
        if len(txt) < MIN_LEN_FOR_INCLUDE:
            continue
        toks = tokenize_cn(txt)
        if not toks:
            continue
        num_files += 1
        all_counter.update(toks)
        sw_counter.update([t for t in toks if t in STOPWORDS])
        filtered_counter.update([t for t in toks if t not in STOPWORDS])
        total_tokens += len(toks)
    return all_counter, filtered_counter, sw_counter, total_tokens, num_files


# ---------- candidate stopwords ----------
def generate_candidate_stopwords(
    paths: Iterable[str],
    topn: int = CANDIDATE_STOPWORDS_TOPN,
    outpath: Optional[str] = None,
) -> List[Tuple[str, int]]:
    """
    Generate top-N frequent tokens across given paths, excluding existing STOPWORDS.
    Returns list of (token, count) and writes to outpath if provided.
    """
    counter = Counter()
    for p in paths:
        txt = clean_text(read_file(p))
        if len(txt) < MIN_LEN_FOR_INCLUDE:
            continue
        toks = tokenize_cn(txt)
        counter.update(toks)
    # remove existing stopwords
    for s in list(STOPWORDS):
        if s in counter:
            del counter[s]
    top = counter.most_common(topn)
    if outpath:
        ensure_dir(os.path.dirname(outpath) or ".")
        with open(outpath, "w", encoding="utf-8") as f:
            for token, cnt in top:
                f.write(f"{token}\t{cnt}\n")
    return top


# ---------- output path helpers ----------
def make_output_paths(relpath: str, scope_label: str) -> Tuple[str, Optional[str]]:
    if OUTPUT_STYLE == OutputStyle.Hierarchical:
        out_dir = os.path.join(OUTPUT_ROOT, relpath) if relpath else OUTPUT_ROOT
        return out_dir, None
    else:
        out_dir = OUTPUT_ROOT
        flat_name = relpath.replace(os.sep, FLAT_SEP) if relpath else "root"
        return out_dir, flat_name


def write_results(
    relpath: str,
    scope_label: str,
    filtered_counter: Counter,
    sw_counter: Counter,
    total_tokens: int,
    num_files: int,
    per_file_paths: Optional[List[str]] = None,
) -> bool:
    out_dir, flat_prefix = make_output_paths(relpath, scope_label)
    ensure_dir(out_dir)
    generated_any = False

    if filtered_counter and total_tokens > 0:
        if OUTPUT_STYLE == OutputStyle.Hierarchical:
            save_topn_csv(filtered_counter, os.path.join(out_dir, "top20_filtered.csv"))
        else:
            save_topn_csv(
                filtered_counter,
                os.path.join(
                    out_dir, f"{flat_prefix}.{scope_label}.top20_filtered.csv"
                ),
            )
        generated_any = True

    sw_total = sum(sw_counter.values()) if sw_counter else 0
    if (sw_counter and total_tokens > 0) or (num_files > 0):
        if OUTPUT_STYLE == OutputStyle.Hierarchical:
            save_stopword_stats_csv(
                sw_counter, total_tokens, os.path.join(out_dir, "stopword_stats.csv")
            )
            save_stopword_summary_csv(
                num_files,
                total_tokens,
                sw_total,
                os.path.join(out_dir, "stopword_summary.csv"),
            )
        else:
            save_stopword_stats_csv(
                sw_counter,
                total_tokens,
                os.path.join(
                    out_dir, f"{flat_prefix}.{scope_label}.stopword_stats.csv"
                ),
            )
            save_stopword_summary_csv(
                num_files,
                total_tokens,
                sw_total,
                os.path.join(
                    out_dir, f"{flat_prefix}.{scope_label}.stopword_summary.csv"
                ),
            )
        generated_any = True
    # wordcloud
    if filtered_counter and sum(filtered_counter.values()) > 0:
        if OUTPUT_STYLE == OutputStyle.Hierarchical:
            wc_path = os.path.join(out_dir, "wordcloud.png")
        else:
            wc_path = os.path.join(
                out_dir, f"{flat_prefix}.{scope_label}.wordcloud.png"
            )
        ok = save_wordcloud(filtered_counter, wc_path)
        if ok:
            generated_any = True

    # optional per-file analysis (if enabled and paths provided)
    if ENABLE_PER_FILE_ANALYSIS and per_file_paths:
        per_file_dir = os.path.join(out_dir, "per_file_analysis")
        ensure_dir(per_file_dir)
        for fp in per_file_paths:
            try:
                metrics = analyze_text_file(fp)
                base = os.path.basename(fp)
                name = re.sub(r"[\\/:\s]+", "_", base)
                outjson = os.path.join(per_file_dir, f"{name}.analysis.json")
                with open(outjson, "w", encoding="utf-8") as wf:
                    json.dump(metrics, wf, ensure_ascii=False, indent=2)
            except Exception:
                safe_print(f"[WARN] per-file analysis failed for {fp}")
                traceback.print_exc()

    return generated_any


# ---------- recursive processing (big / small logic) ----------
def process_dir(dirpath: str, relpath: str) -> None:
    try:
        entries = sorted(os.listdir(dirpath))
    except Exception as e:
        safe_print(f"[WARN] cannot list {dirpath}: {e}")
        processed_count["skipped"] += 1
        return

    subdirs = [d for d in entries if os.path.isdir(os.path.join(dirpath, d))]
    direct_files = [
        f
        for f in entries
        if os.path.isfile(os.path.join(dirpath, f)) and is_text_file(f)
    ]

    if not subdirs and not direct_files:
        safe_print(f"[SKIP] empty directory: {relpath or '.'}")
        processed_count["skipped"] += 1
        return

    # small category (leaf)
    if not subdirs and direct_files:
        paths = [os.path.join(dirpath, f) for f in direct_files]
        try:
            _, filtered_cnt, sw_cnt, total_tokens, num_files = compute_from_paths(paths)
        except Exception:
            safe_print(f"[ERROR] computing tokens for {relpath or '.'}")
            traceback.print_exc()
            processed_count["skipped"] += 1
            return

        if num_files == 0 or total_tokens == 0:
            safe_print(f"[SKIP] small category {relpath or '.'} has no valid tokens")
            processed_count["skipped"] += 1
            return

        sw_total = sum(sw_cnt.values()) if sw_cnt else 0
        stop_ratio = float(sw_total / total_tokens) if total_tokens > 0 else 0.0

        try:
            write_results(
                relpath,
                "small",
                filtered_cnt,
                sw_cnt,
                total_tokens,
                num_files,
                per_file_paths=paths if ENABLE_PER_FILE_ANALYSIS else None,
            )
            processed_count["small"] += 1
            summary_rows.append(
                {
                    "category": relpath or ".",
                    "type": "small",
                    "num_files": num_files,
                    "total_tokens": total_tokens,
                    "stopword_count": sw_total,
                    "stopword_ratio": stop_ratio,
                }
            )
            safe_print(
                f"[ANALYZER] small: {relpath or '.'} files={num_files} tokens={total_tokens} stop_ratio={stop_ratio:.3f}"
            )
            if stop_ratio > STOPWORD_THRESHOLD:
                alerts.append(
                    {
                        "category": relpath or ".",
                        "type": "small",
                        "stopword_ratio": stop_ratio,
                    }
                )
        except Exception:
            safe_print(f"[ERROR] writing results for small {relpath or '.'}")
            traceback.print_exc()
        return

    # big category (has subdirs) - warn if also contains direct files
    if subdirs:
        if direct_files:
            safe_print(
                f"[WARN] directory {relpath or '.'} contains BOTH subdirectories AND direct files -> treating as BIG category; direct files will be included in total."
            )
            processed_count["warnings"] += 1

        # process children
        for child in subdirs:
            child_path = os.path.join(dirpath, child)
            child_rel = os.path.join(relpath, child) if relpath else child
            process_dir(child_path, child_rel)

        # after children processed, compute total for this big category
        desc_paths: list[str] = []
        for root, dirs, files in os.walk(dirpath):
            for fn in files:
                if is_text_file(fn):
                    desc_paths.append(os.path.join(root, fn))

        if not desc_paths:
            safe_print(
                f"[SKIP] big category {relpath or '.'} has no descendant text files -> skip"
            )
            processed_count["skipped"] += 1
            return

        try:
            _, filtered_cnt, sw_cnt, total_tokens, num_files = compute_from_paths(
                desc_paths
            )
        except Exception:
            safe_print(f"[ERROR] computing total for {relpath or '.'}")
            traceback.print_exc()
            processed_count["skipped"] += 1
            return

        if num_files == 0 or total_tokens == 0:
            safe_print(
                f"[SKIP] big category {relpath or '.'} total has no valid tokens -> skip"
            )
            processed_count["skipped"] += 1
            return

        sw_total = sum(sw_cnt.values()) if sw_cnt else 0
        stop_ratio = float(sw_total / total_tokens) if total_tokens > 0 else 0.0

        try:
            write_results(
                relpath,
                "total",
                filtered_cnt,
                sw_cnt,
                total_tokens,
                num_files,
                per_file_paths=desc_paths if ENABLE_PER_FILE_ANALYSIS else None,
            )
            processed_count["big"] += 1
            summary_rows.append(
                {
                    "category": relpath or ".",
                    "type": "big",
                    "num_files": num_files,
                    "total_tokens": total_tokens,
                    "stopword_count": sw_total,
                    "stopword_ratio": stop_ratio,
                }
            )
            safe_print(
                f"[ANALYZER] big: {relpath or '.'} files={num_files} tokens={total_tokens} stop_ratio={stop_ratio:.3f}"
            )
            if stop_ratio > STOPWORD_THRESHOLD:
                alerts.append(
                    {
                        "category": relpath or ".",
                        "type": "big",
                        "stopword_ratio": stop_ratio,
                    }
                )
        except Exception:
            safe_print(f"[ERROR] writing results for big {relpath or '.'}")
            traceback.print_exc()
        return


# ---------- main ----------
def main() -> None:
    safe_print("=== analyze_by_category_v3 starting ===")
    safe_print(
        f"ROOT_FOLDER = {ROOT_FOLDER}, OUTPUT_STYLE = {OUTPUT_STYLE.value}, FLAT_SEP = '{FLAT_SEP}', CLEAN_RESULTS = {CLEAN_RESULTS}"
    )
    if not os.path.exists(ROOT_FOLDER):
        safe_print(f"[ERR] root folder not found: {ROOT_FOLDER}")
        return

    if CLEAN_RESULTS and os.path.exists(OUTPUT_ROOT):
        try:
            shutil.rmtree(OUTPUT_ROOT)
            safe_print(f"[INFO] cleaned existing output directory: {OUTPUT_ROOT}")
        except Exception as e:
            safe_print(f"[WARN] failed to clean {OUTPUT_ROOT}: {e}")

    ensure_dir(OUTPUT_ROOT)

    try:
        process_dir(ROOT_FOLDER, "")
    except Exception:
        safe_print("[FATAL] uncaught exception during processing:")
        traceback.print_exc()

    # write summary
    summary_path = os.path.join(OUTPUT_ROOT, "summary_by_category.csv")
    if summary_rows:
        pd.DataFrame(summary_rows).to_csv(summary_path, index=False, encoding="utf-8")
        safe_print(f"[INFO] summary saved to {summary_path}")
    else:
        safe_print("[INFO] no summary produced (no valid data)")

    # write alerts
    alerts_path = os.path.join(OUTPUT_ROOT, "alerts.csv")
    if alerts:
        pd.DataFrame(alerts).to_csv(alerts_path, index=False, encoding="utf-8")
        safe_print(
            f"[INFO] alerts saved to {alerts_path} (threshold={STOPWORD_THRESHOLD})"
        )
    else:
        safe_print(f"[INFO] no alerts (threshold={STOPWORD_THRESHOLD})")

    # generate candidate stopwords across whole corpus
    try:
        # gather all descendant files from ROOT_FOLDER
        all_paths: list[str] = []
        for root, dirs, files in os.walk(ROOT_FOLDER):
            for fn in files:
                if is_text_file(fn):
                    all_paths.append(os.path.join(root, fn))
        cand_path = os.path.join(OUTPUT_ROOT, "candidate_stopwords.txt")
        top_candidates = generate_candidate_stopwords(
            all_paths, topn=CANDIDATE_STOPWORDS_TOPN, outpath=cand_path
        )
        safe_print(
            f"[INFO] candidate stopwords (top {CANDIDATE_STOPWORDS_TOPN}) written to {cand_path}"
        )
    except Exception:
        safe_print("[WARN] failed to generate candidate stopwords")
        traceback.print_exc()

    safe_print("=== done ===")
    safe_print(
        f"Processed counts: big={processed_count['big']}, small={processed_count['small']}, skipped={processed_count['skipped']}, warnings={processed_count['warnings']}"
    )
    safe_print(f"Results directory: {os.path.abspath(OUTPUT_ROOT)}")


if __name__ == "__main__":
    main()
