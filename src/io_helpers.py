import os
import json
from pathlib import Path
import pandas as pd
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from collections import Counter
from config import ANALYZER_WORDS_TOPN


def ensure_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def read_text_file(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    except Exception:
        return ""


def save_csv_from_pairs(
    pairs: list[tuple[str, int]],
    outpath: str,
    columns: tuple[str, str] = ("word", "count"),
) -> None:
    df = pd.DataFrame(pairs, columns=list(columns))
    df.to_csv(outpath, index=False, encoding="utf-8")


def save_stopword_stats(
    sw_counter: dict[str, int], total_tokens: int, outpath: str
) -> None:
    rows = []
    total = int(total_tokens)
    for w, cnt in sw_counter.items():
        ratio = (cnt / total) if total > 0 else 0.0
        rows.append(
            {"word": w, "count": int(cnt), "total_tokens": total, "ratio": float(ratio)}
        )
    df = pd.DataFrame(rows)
    df.to_csv(outpath, index=False, encoding="utf-8")


def save_summary_csv(summary: list[dict], outpath: str) -> None:
    df = pd.DataFrame(summary)
    df.to_csv(outpath, index=False, encoding="utf-8")


def save_json(obj: dict, outpath: str) -> None:
    ensure_dir(os.path.dirname(outpath) or ".")
    with open(outpath, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def save_wordcloud_from_counter(
    counter: dict[str, int],
    outpath: str,
    font_path: str | None = None,
    topn: int = 80,
) -> bool:
    if not counter or sum(counter.values()) == 0:
        return False
    try:
        top = dict(sorted(counter.items(), key=lambda x: -x[1])[:topn])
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
        ensure_dir(os.path.dirname(outpath) or ".")
        plt.savefig(outpath, dpi=150)
        plt.close()
        return True
    except Exception as e:
        print("[WARN] wordcloud failed:", e)
        return False


def save_topn_csv(counter: Counter, outpath: str) -> None:
    top = counter.most_common(ANALYZER_WORDS_TOPN)
    pd.DataFrame(top, columns=["word", "count"]).to_csv(
        outpath, index=False, encoding="utf-8"
    )
