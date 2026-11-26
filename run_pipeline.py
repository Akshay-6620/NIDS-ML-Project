"""
run_pipeline.py â€” Master Pipeline Runner
=========================================
Runs all 7 steps of the NIDS ML pipeline in sequence.
Each step is self-contained and can also be run individually.

Usage:
    python run_pipeline.py           # run all steps
    python run_pipeline.py --step 3  # run from step 3 onward
    python run_pipeline.py --only 1  # run only step 1

Steps:
    1  EDA            (reports/eda/*.png)
    2  Preprocess     (models/preprocessor.joblib)
    3  Binary Train   (models/*.joblib, reports/results.csv)
    4  Tune           (models/*_tuned.joblib)
    5  SHAP           (reports/shap/*.png)
    6  Multiclass     (models/*_multiclass.joblib)
    7  HTML Report    (reports/final_report.html)
"""

import sys
import os
import time
import subprocess
import argparse

STEPS = {
    1: ("EDA",                "src/step1_eda.py"),
    2: ("Preprocessing",      "src/step2_preprocess.py"),
    3: ("Binary Training",    "src/step3_train_binary.py"),
    4: ("Hyperparameter Tune","src/step4_tune.py"),
    5: ("SHAP Explainability","src/step5_explain.py"),
    6: ("Multi-Class Train",  "src/step6_multiclass.py"),
    7: ("Final HTML Report",  "src/step7_report.py"),
}

COLORS = {
    "green":  "\033[92m",
    "yellow": "\033[93m",
    "red":    "\033[91m",
    "blue":   "\033[94m",
    "cyan":   "\033[96m",
    "bold":   "\033[1m",
    "reset":  "\033[0m",
}


def c(text, *styles):
    codes = "".join(COLORS.get(s, "") for s in styles)
    return f"{codes}{text}{COLORS['reset']}"


def run_step(step_num: int, name: str, script: str) -> bool:
    print(f"\n{c('='*65, 'cyan')}")
    print(c(f"  STEP {step_num}: {name}", "bold", "cyan"))
    print(c(f"  Script: {script}", "blue"))
    print(c('='*65, 'cyan'))
    t0 = time.time()
    result = subprocess.run(
        [sys.executable, script],
        cwd=os.getcwd(),
    )
    elapsed = time.time() - t0
    if result.returncode == 0:
        print(c(f"\n  âœ… Step {step_num} completed in {elapsed:.1f}s", "green", "bold"))
        return True
    else:
        print(c(f"\n  âŒ Step {step_num} FAILED (exit code {result.returncode})", "red", "bold"))
        return False


def main():
    parser = argparse.ArgumentParser(description="NIDS ML Pipeline Runner")
    parser.add_argument("--step",  type=int, default=1,  help="Start from this step (default: 1)")
    parser.add_argument("--only",  type=int, default=None, help="Run only this step")
    args = parser.parse_args()

    print(c("\nðŸ›¡ï¸  NIDS â€” Full Machine Learning Pipeline", "bold", "cyan"))
    print(c("    NSL-KDD Dataset\n", "blue"))

    if args.only:
        steps_to_run = {args.only: STEPS[args.only]}
    else:
        steps_to_run = {k: v for k, v in STEPS.items() if k >= args.step}

    results = {}
    total_start = time.time()

    for step_num, (name, script) in steps_to_run.items():
        ok = run_step(step_num, name, script)
        results[step_num] = ok
        if not ok:
            print(c(f"\n  Pipeline stopped at Step {step_num}.", "red"))
            print(c(f"  Fix the error above and re-run from:  "
                    f"python run_pipeline.py --step {step_num}", "yellow"))
            break

    total_elapsed = time.time() - total_start
    print(f"\n{c('='*65, 'bold')}")
    print(c("  PIPELINE SUMMARY", "bold"))
    print(c('='*65, 'bold'))
    for step_num, ok in results.items():
        name = STEPS[step_num][0]
        status = c("âœ… PASS", "green") if ok else c("âŒ FAIL", "red")
        print(f"  Step {step_num}: {name:25s}  {status}")
    print(f"\n  Total time: {total_elapsed/60:.1f} min")

    if all(results.values()):
        print(c("\n  ðŸŽ‰ All steps completed successfully!", "green", "bold"))
        print(c("  â†’ Open reports/final_report.html in your browser", "cyan"))
        print(c("  â†’ Run:  streamlit run app.py  to launch the demo UI", "cyan"))


if __name__ == "__main__":
    main()

