import os
import traceback
from collections import Counter
from .metrics import compute_from_paths, is_text_file
from .common import OutputStyle
from .io_helpers import (
    ensure_dir,
    save_topn_csv,
    save_stopword_stats,
    save_summary_csv,
    save_wordcloud_from_counter,
)
from config import (
    OUTPUT_ROOT,
    FONT_PATH,
    OUTPUT_STYLE,
    FLAT_SEP,
    STOPWORD_THRESHOLD,
)

processed_count: dict[str, int] = {"big": 0, "small": 0, "skipped": 0, "warnings": 0}
summary_rows: list[dict] = []
alerts: list[dict] = []


def _make_output_paths(relpath: str, scope_label: str):
    if OUTPUT_STYLE == OutputStyle.Hierarchical:
        out_dir = os.path.join(OUTPUT_ROOT, relpath) if relpath else OUTPUT_ROOT
        return out_dir, None
    else:
        out_dir = OUTPUT_ROOT
        flat_name = relpath.replace(os.sep, FLAT_SEP) if relpath else "root"
        return out_dir, flat_name


def _write_results(
    relpath: str,
    scope_label: str,
    filtered_counter: dict[str, int],
    sw_counter: dict[str, int],
    total_tokens: int,
    num_files: int,
) -> bool:
    """
    Write the classification-level outputs (top20, stopword stats, summary, wordcloud).
    NOTE: removed per-file JSON generation from here — per-file is generated once later in main.py.
    """
    out_dir, flat_prefix = _make_output_paths(relpath, scope_label)
    ensure_dir(out_dir)
    generated = False

    if filtered_counter and total_tokens > 0:
        if OUTPUT_STYLE == OutputStyle.Hierarchical:
            save_topn_csv(
                Counter(filtered_counter), os.path.join(out_dir, "top20_filtered.csv")
            )
        else:
            save_topn_csv(
                Counter(filtered_counter),
                os.path.join(
                    out_dir, f"{flat_prefix}.{scope_label}.top20_filtered.csv"
                ),
            )
        generated = True

    sw_total = sum(sw_counter.values()) if sw_counter else 0
    if (sw_counter and total_tokens > 0) or (num_files > 0):
        if OUTPUT_STYLE == OutputStyle.Hierarchical:
            save_stopword_stats(
                sw_counter, total_tokens, os.path.join(out_dir, "stopword_stats.csv")
            )
            save_summary_csv(
                [
                    {
                        "num_files": num_files,
                        "total_tokens": total_tokens,
                        "stopword_count": sw_total,
                        "stopword_ratio": (
                            sw_total / total_tokens if total_tokens > 0 else 0
                        ),
                    }
                ],
                os.path.join(out_dir, "stopword_summary.csv"),
            )
        else:
            save_stopword_stats(
                sw_counter,
                total_tokens,
                os.path.join(
                    out_dir, f"{flat_prefix}.{scope_label}.stopword_stats.csv"
                ),
            )
            save_summary_csv(
                [
                    {
                        "num_files": num_files,
                        "total_tokens": total_tokens,
                        "stopword_count": sw_total,
                        "stopword_ratio": (
                            sw_total / total_tokens if total_tokens > 0 else 0
                        ),
                    }
                ],
                os.path.join(
                    out_dir, f"{flat_prefix}.{scope_label}.stopword_summary.csv"
                ),
            )
        generated = True

    if filtered_counter and sum(filtered_counter.values()) > 0:
        if OUTPUT_STYLE == OutputStyle.Hierarchical:
            wc_path = os.path.join(out_dir, "wordcloud.png")
        else:
            wc_path = os.path.join(
                out_dir, f"{flat_prefix}.{scope_label}.wordcloud.png"
            )
        ok = save_wordcloud_from_counter(filtered_counter, wc_path, font_path=FONT_PATH)
        if ok:
            generated = True

    return generated


def _gather_all_descendant_paths(rootdir: str) -> list[str]:
    res: list[str] = []
    for r, ds, files in os.walk(rootdir):
        for fn in files:
            if is_text_file(fn):
                res.append(os.path.join(r, fn))
    return res


def process_dir(dirpath: str, relpath: str) -> None:
    """
    Unchanged big/small logic except NOT writing per-file analysis here.
    """
    try:
        entries = sorted(os.listdir(dirpath))
    except Exception:
        print("[WARN] cannot list", dirpath)
        processed_count["skipped"] += 1
        return

    subdirs = [d for d in entries if os.path.isdir(os.path.join(dirpath, d))]
    direct_files = [
        f
        for f in entries
        if os.path.isfile(os.path.join(dirpath, f)) and is_text_file(f)
    ]

    if not subdirs and not direct_files:
        print("[SKIP] empty dir:", relpath or ".")
        processed_count["skipped"] += 1
        return

    # small (leaf)
    if not subdirs and direct_files:
        paths = [os.path.join(dirpath, f) for f in direct_files]
        try:
            _, filtered_cnt, sw_cnt, total_tokens, num_files = compute_from_paths(paths)
        except Exception:
            print("[ERROR] computing tokens for", relpath or ".")
            traceback.print_exc()
            processed_count["skipped"] += 1
            return
        if num_files == 0 or total_tokens == 0:
            print("[SKIP] small category", relpath or ".", "no valid tokens")
            processed_count["skipped"] += 1
            return
        sw_total = sum(sw_cnt.values()) if sw_cnt else 0
        stop_ratio = sw_total / total_tokens if total_tokens > 0 else 0.0
        _write_results(relpath, "small", filtered_cnt, sw_cnt, total_tokens, num_files)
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
        print(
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
        return

    # big (has subdirs)
    if subdirs:
        if direct_files:
            print(
                f"[WARN] dir {relpath or '.'} has BOTH subdirs and direct files -> treat as BIG, direct files included only in total"
            )
            processed_count["warnings"] += 1
        for child in subdirs:
            child_path = os.path.join(dirpath, child)
            child_rel = os.path.join(relpath, child) if relpath else child
            process_dir(child_path, child_rel)

        desc_paths = _gather_all_descendant_paths(dirpath)
        if not desc_paths:
            print("[SKIP] big category", relpath or ".", "has no descendant text files")
            processed_count["skipped"] += 1
            return
        try:
            _, filtered_cnt, sw_cnt, total_tokens, num_files = compute_from_paths(
                desc_paths
            )
        except Exception:
            print("[ERROR] computing total for", relpath or ".")
            traceback.print_exc()
            processed_count["skipped"] += 1
            return
        if num_files == 0 or total_tokens == 0:
            print("[SKIP] big category", relpath or ".", "total has no valid tokens")
            processed_count["skipped"] += 1
            return
        sw_total = sum(sw_cnt.values()) if sw_cnt else 0
        stop_ratio = sw_total / total_tokens if total_tokens > 0 else 0.0
        _write_results(relpath, "total", filtered_cnt, sw_cnt, total_tokens, num_files)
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
        print(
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
        return
