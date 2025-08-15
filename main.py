import os, shutil, traceback
from config import (
    ROOT_FOLDER,
    OUTPUT_ROOT,
    CLEAN_RESULTS,
    ENABLE_STAT_FILES,
)
from src.analyzer import process_dir, processed_count, summary_rows, alerts
from src.io_helpers import ensure_dir
from src.stats import stat_files


def main() -> None:
    print("=== runner ===")
    if CLEAN_RESULTS and os.path.exists(OUTPUT_ROOT):
        shutil.rmtree(OUTPUT_ROOT)
        print("[INFO] cleaned existing results")
    ensure_dir(OUTPUT_ROOT)

    # run hierarchical/small/big classification stats (processor writes category outputs)
    try:
        process_dir(ROOT_FOLDER, "")
    except Exception:
        print("[FATAL] uncaught exception during processing")
        traceback.print_exc()

    # AFTER ALL CATEGORY STATISTICS: do per-file analysis ONCE (if enabled)
    if ENABLE_STAT_FILES:
        stat_files(ROOT_FOLDER)
    else:
        print("[INFO] per-file analysis disabled by config")

    # write alerts CSV if any (processor created alerts list)
    if alerts:
        import pandas as pd

        alert_path = os.path.join(OUTPUT_ROOT, "alerts.csv")
        pd.DataFrame(alerts).to_csv(alert_path, index=False, encoding="utf-8")
        print("[WARN] some categories exceeded stopword threshold; see", alert_path)

    # final summary
    print("=== done ===")
    print("Processed counts:", processed_count)
    if summary_rows:
        import pandas as pd

        summary_path = os.path.join(OUTPUT_ROOT, "summary_by_category.csv")
        pd.DataFrame(summary_rows).to_csv(summary_path, index=False, encoding="utf-8")
        print("[INFO] summary saved to", summary_path)


if __name__ == "__main__":
    main()
