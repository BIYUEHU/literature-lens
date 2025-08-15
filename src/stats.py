from config import (
    ROOT_FOLDER,
    OUTPUT_ROOT,
    OUTPUT_STYLE,
    FLAT_SEP,
)
from src.metrics import analyze_text_file, is_text_file
from src.io_helpers import ensure_dir, save_json
import os, traceback
from typing import Any


def map_input_to_output_for_file(input_path: str) -> str:
    """
    Given input file path under ROOT_FOLDER, return output path for its analysis JSON.
    Honor OUTPUT_STYLE.
    """
    rel = os.path.relpath(input_path, ROOT_FOLDER)
    rel_dir = os.path.dirname(rel)  # may be ''
    base = os.path.basename(rel)
    name = base.replace(os.sep, "_")
    if OUTPUT_STYLE.name == "Hierarchical" or OUTPUT_STYLE.value == "hierarchical":
        out_dir = os.path.join(OUTPUT_ROOT, rel_dir) if rel_dir else OUTPUT_ROOT
        ensure_dir(out_dir)
        outpath = os.path.join(out_dir, f"{name}.analysis.json")
    else:
        # flat: prefix the rel (with FLAT_SEP) and place in OUTPUT_ROOT
        prefix = rel.replace(os.sep, FLAT_SEP)
        ensure_dir(OUTPUT_ROOT)
        outpath = os.path.join(OUTPUT_ROOT, f"{prefix}.analysis.json")
    return outpath


def gather_all_text_paths(root: str) -> list[str]:
    paths: list[str] = []
    for r, ds, files in os.walk(root):
        for fn in files:
            if is_text_file(fn):
                paths.append(os.path.join(r, fn))
    return paths


def compute_average_metrics(metrics: list[dict[str, Any]]) -> dict[str, float]:
    if not metrics:
        return {}
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    for m in metrics:
        for k, v in m.items():
            if isinstance(v, (int, float)) and v is not None:
                sums[k] = sums.get(k, 0.0) + float(v)
                counts[k] = counts.get(k, 0) + 1
    return {k: (sums[k] / counts[k]) for k in sums.keys()}


def stat_files(root: str) -> None:
    text_paths = gather_all_text_paths(root)
    metrics_list: list[dict[str, Any]] = []
    for p in text_paths:
        try:
            metrics = analyze_text_file(p)
            outpath = map_input_to_output_for_file(p)
            save_json(metrics, outpath)
            metrics_list.append(metrics)
            print(f"[STAT] Processing file: {p}")
        except Exception:
            print("[WARN] failed per-file analysis for", p)
            traceback.print_exc()

    # compute averages and write textstat.json
    avg = compute_average_metrics(metrics_list)
    if avg:
        textstat_path = os.path.join(OUTPUT_ROOT, "textstat.json")
        save_json(avg, textstat_path)
        print("[INFO] aggregated textstat averages written to", textstat_path)
        print("=== textstat averages ===")
        for k, v in avg.items():
            try:
                print(f"  {k}: {v:.4f}")
            except Exception:
                print(f"  {k}: {v}")
    else:
        print("[INFO] no per-file metrics produced; textstat.json not created")
