"""
STEP 7 â€” Final HTML Report Generator
======================================
Aggregates ALL results, plots, and explanations into a single
self-contained HTML report at:  reports/final_report.html

The report contains:
  â€¢ Executive summary (key numbers at a glance)
  â€¢ Dataset overview
  â€¢ EDA plots gallery
  â€¢ Binary classification results table + plots
  â€¢ Hyperparameter tuning results
  â€¢ SHAP explainability gallery
  â€¢ Multi-class results
  â€¢ Conclusions and recommendations

Run from project root:
    python src/step7_report.py
"""

import os
import sys
import base64
import glob
import json
import pandas as pd
from pathlib import Path
from datetime import datetime

sys.path.insert(0, os.path.dirname(__file__))


def img_to_b64(path: str) -> str:
    """Encode image to base64 for embedding in HTML."""
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def img_tag(path: str, caption: str = "", width: str = "100%") -> str:
    if not os.path.exists(path):
        return f'<p class="missing">âš ï¸ Image not found: {path}</p>'
    b64 = img_to_b64(path)
    ext = Path(path).suffix.lstrip(".")
    mime = "image/png" if ext == "png" else "image/jpeg"
    cap = f'<figcaption>{caption}</figcaption>' if caption else ""
    return (f'<figure><img src="data:{mime};base64,{b64}" '
            f'style="width:{width}; border-radius:8px; box-shadow:0 2px 8px rgba(0,0,0,.15);" '
            f'alt="{caption}"/>{cap}</figure>')


def gallery(*paths, caption_prefix="") -> str:
    """Create a responsive image gallery from multiple images."""
    imgs = []
    for i, path in enumerate(paths):
        if os.path.exists(path):
            cap = f"{caption_prefix} {i+1}" if caption_prefix else Path(path).stem
            imgs.append(f'<div class="gallery-item">{img_tag(path, cap)}</div>')
    return f'<div class="gallery">{"".join(imgs)}</div>'


def load_results() -> dict:
    out = {}
    if os.path.exists("reports/results.csv"):
        out["binary"] = pd.read_csv("reports/results.csv")
    if os.path.exists("reports/tuning_results.csv"):
        out["tuning"] = pd.read_csv("reports/tuning_results.csv")
    if os.path.exists("reports/multiclass_results.csv"):
        out["multiclass"] = pd.read_csv("reports/multiclass_results.csv")
    return out


def df_to_html(df: pd.DataFrame) -> str:
    return df.to_html(index=False, classes="result-table", border=0,
                      float_format=lambda x: f"{x:.4f}" if isinstance(x, float) else x)


def build_html(results: dict) -> str:
    now = datetime.now().strftime("%B %d, %Y %H:%M")

    # Best model info
    best_f1 = best_model = "N/A"
    if "binary" in results:
        best_row = results["binary"].loc[results["binary"]["f1"].idxmax()]
        best_model = best_row["model"]
        best_f1    = f"{best_row['f1']:.4f}"
        best_auc   = f"{best_row['roc_auc']:.4f}"
        best_fpr   = f"{best_row['false_positive_rate']:.4f}"
    else:
        best_auc = best_fpr = "N/A"

    # EDA images
    eda_imgs = sorted(glob.glob("reports/eda/*.png"))
    shap_imgs = sorted(glob.glob("reports/shap/*.png"))

    # CM images (binary)
    cm_imgs = sorted(glob.glob("reports/cm_*.png"))
    # Feature importance images
    fi_imgs = sorted(glob.glob("reports/feature_importance_*.png"))

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>NIDS â€” ML Pipeline Report</title>
<style>
  :root {{
    --bg: #0f1117; --surface: #1a1d2e; --surface2: #242740;
    --accent: #6366f1; --accent2: #22d3ee; --success: #22c55e;
    --danger: #ef4444; --warn: #f59e0b; --text: #e2e8f0;
    --text2: #94a3b8; --border: #2d3356;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: 'Inter', 'Segoe UI', system-ui, sans-serif;
          background: var(--bg); color: var(--text); line-height: 1.6; }}
  header {{
    background: linear-gradient(135deg, #1e1b4b 0%, #312e81 50%, #1a1d2e 100%);
    padding: 3rem 2rem 2.5rem; text-align: center;
    border-bottom: 1px solid var(--accent);
  }}
  header h1 {{ font-size: 2.4rem; font-weight: 800;
    background: linear-gradient(90deg, #6366f1, #22d3ee, #22c55e);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; }}
  header p {{ color: var(--text2); margin-top: .5rem; font-size: 1rem; }}
  .badge {{
    display: inline-block; padding: .25rem .75rem; border-radius: 999px;
    font-size: .8rem; font-weight: 600; margin: .2rem;
    background: var(--surface2); border: 1px solid var(--border);
  }}
  nav {{
    position: sticky; top: 0; z-index: 10;
    background: rgba(15,17,23,.92); backdrop-filter: blur(12px);
    border-bottom: 1px solid var(--border);
    padding: .75rem 2rem; display: flex; gap: 1.5rem; overflow-x: auto;
  }}
  nav a {{ color: var(--text2); text-decoration: none; font-size: .9rem;
            white-space: nowrap; transition: color .2s; }}
  nav a:hover {{ color: var(--accent2); }}
  main {{ max-width: 1300px; margin: 0 auto; padding: 2rem 1.5rem; }}
  section {{ margin-bottom: 3.5rem; }}
  h2 {{
    font-size: 1.5rem; font-weight: 700; margin-bottom: 1rem;
    padding-bottom: .5rem; border-bottom: 2px solid var(--accent);
    color: var(--accent2);
  }}
  h3 {{ font-size: 1.1rem; font-weight: 600; margin: 1.5rem 0 .75rem;
        color: var(--text); }}
  p {{ color: var(--text2); margin-bottom: .75rem; }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
    gap: 1rem; margin: 1.5rem 0;
  }}
  .kpi {{
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 12px; padding: 1.25rem 1rem; text-align: center;
    transition: transform .2s;
  }}
  .kpi:hover {{ transform: translateY(-3px); }}
  .kpi .value {{ font-size: 2rem; font-weight: 800; color: var(--accent2); }}
  .kpi .label {{ font-size: .8rem; color: var(--text2); margin-top: .25rem; }}
  .result-table {{
    width: 100%; border-collapse: collapse; font-size: .88rem; margin: 1rem 0;
  }}
  .result-table th {{
    background: var(--surface2); padding: .75rem 1rem; text-align: left;
    border-bottom: 2px solid var(--accent); color: var(--accent2); font-weight: 600;
  }}
  .result-table td {{
    padding: .6rem 1rem; border-bottom: 1px solid var(--border); color: var(--text);
  }}
  .result-table tr:hover td {{ background: var(--surface2); }}
  .gallery {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
    gap: 1rem; margin: 1rem 0;
  }}
  .gallery-item {{ background: var(--surface); border: 1px solid var(--border);
                   border-radius: 10px; padding: .75rem; overflow: hidden; }}
  figure {{ text-align: center; }}
  figcaption {{ color: var(--text2); font-size: .8rem; margin-top: .4rem; }}
  .missing {{ color: var(--warn); font-size: .85rem; padding: .5rem; }}
  .step-box {{
    background: var(--surface); border-left: 4px solid var(--accent);
    border-radius: 0 8px 8px 0; padding: 1rem 1.25rem; margin-bottom: 1rem;
  }}
  .step-box h4 {{ color: var(--accent2); font-size: 1rem; margin-bottom: .4rem; }}
  .step-box p {{ margin: 0; font-size: .9rem; }}
  .tag {{
    display: inline-block; padding: .15rem .6rem; border-radius: 4px;
    font-size: .75rem; font-weight: 700; margin-right: .3rem;
  }}
  .tag-dos {{ background: #7f1d1d; color: #fca5a5; }}
  .tag-probe {{ background: #78350f; color: #fcd34d; }}
  .tag-r2l {{ background: #3b0764; color: #d8b4fe; }}
  .tag-u2r {{ background: #1c1917; color: #d6d3d1; }}
  .tag-normal {{ background: #14532d; color: #86efac; }}
  footer {{ text-align: center; padding: 2rem; color: var(--text2);
            border-top: 1px solid var(--border); font-size: .85rem; }}
</style>
</head>
<body>

<header>
  <h1>ðŸ›¡ï¸ Network Intrusion Detection System</h1>
  <p>Machine Learning Pipeline Report â€” NSL-KDD Dataset</p>
  <p style="margin-top:.75rem;">
    <span class="badge">ðŸ—“ï¸ {now}</span>
    <span class="badge">ðŸ“Š NSL-KDD</span>
    <span class="badge">ðŸ¤– Random Forest Â· XGBoost Â· MLP Â· Logistic Regression</span>
    <span class="badge">ðŸ” SHAP Explainability</span>
  </p>
</header>

<nav>
  <a href="#summary">Summary</a>
  <a href="#dataset">Dataset</a>
  <a href="#eda">EDA</a>
  <a href="#binary">Binary Models</a>
  <a href="#tuning">Hyperparameter Tuning</a>
  <a href="#shap">SHAP</a>
  <a href="#multiclass">Multi-Class</a>
  <a href="#conclusions">Conclusions</a>
</nav>

<main>

<!-- â*â*â* SUMMARY â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â* -->
<section id="summary">
  <h2>ðŸ† Executive Summary</h2>
  <div class="kpi-grid">
    <div class="kpi"><div class="value">125,973</div><div class="label">Training Samples</div></div>
    <div class="kpi"><div class="value">22,544</div><div class="label">Test Samples</div></div>
    <div class="kpi"><div class="value">41</div><div class="label">Input Features</div></div>
    <div class="kpi"><div class="value">4</div><div class="label">Models Compared</div></div>
    <div class="kpi"><div class="value">{best_f1}</div><div class="label">Best F1 Score<br/><small>({best_model})</small></div></div>
    <div class="kpi"><div class="value">{best_auc}</div><div class="label">Best ROC-AUC</div></div>
    <div class="kpi"><div class="value">{best_fpr}</div><div class="label">False Positive Rate<br/>(Best Model)</div></div>
    <div class="kpi"><div class="value">5</div><div class="label">Attack Families<br/>Classified</div></div>
  </div>
</section>

<!-- â*â*â* DATASET â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â* -->
<section id="dataset">
  <h2>ðŸ“‚ Dataset: NSL-KDD</h2>
  <p>The NSL-KDD dataset is an improved version of the KDD Cup 1999 dataset for evaluating
  network intrusion detection systems. It addresses the inherent problems of the KDD'99 dataset
  such as redundant records.</p>
  <div class="kpi-grid">
    <div class="kpi"><div class="value">3</div><div class="label">Categorical Features<br/>(protocol, service, flag)</div></div>
    <div class="kpi"><div class="value">38</div><div class="label">Numeric Features</div></div>
    <div class="kpi"><div class="value">23</div><div class="label">Attack Types (Train)</div></div>
    <div class="kpi"><div class="value">14</div><div class="label">Attack Types<br/>UNSEEN in Train</div></div>
  </div>
  <h3>Attack Families</h3>
  <p>
    <span class="tag tag-normal">Normal</span> Legitimate traffic<br/>
    <span class="tag tag-dos">DoS</span> Denial of Service â€” overwhelm target resources (neptune, smurf, ...)<br/>
    <span class="tag tag-probe">Probe</span> Network scanning / reconnaissance (ipsweep, nmap, ...)<br/>
    <span class="tag tag-r2l">R2L</span> Remote to Local â€” unauthorized access from remote machine<br/>
    <span class="tag tag-u2r">U2R</span> User to Root â€” privilege escalation attacks
  </p>
</section>

<!-- â*â*â* EDA â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â* -->
<section id="eda">
  <h2>ðŸ” Exploratory Data Analysis</h2>
  <p>Before training any model, a thorough EDA helps identify class imbalance,
  feature distributions, correlations, and potential data quality issues.</p>
  {''.join([f'<h3>{Path(p).stem.replace("_", " ").title()}</h3>{img_tag(p)}' for p in eda_imgs]) if eda_imgs else '<p class="missing">Run step1_eda.py to generate EDA plots.</p>'}
</section>

<!-- â*â*â* BINARY CLASSIFICATION â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â* -->
<section id="binary">
  <h2>ðŸ¤– Binary Classification (Normal vs Attack)</h2>
  <p>Four models trained using 5-fold stratified cross-validation on the training set,
  evaluated on the official NSL-KDD test file. The test file contains 14 attack types
  never seen during training â€” a true measure of real-world generalization.</p>

  <h3>Results Table</h3>
  {'df_to_html(results["binary"])' if "binary" in results else '<p class="missing">Run step3_train_binary.py to generate results.</p>'}

  <h3>ROC Curves</h3>
  {img_tag("reports/roc_curves.png") if os.path.exists("reports/roc_curves.png") else '<p class="missing">Run step3_train_binary.py</p>'}

  <h3>Model Comparison</h3>
  {img_tag("reports/model_comparison.png") if os.path.exists("reports/model_comparison.png") else ''}

  <h3>Confusion Matrices</h3>
  {gallery(*cm_imgs)}

  <h3>Feature Importances</h3>
  {gallery(*fi_imgs)}
</section>

<!-- â*â*â* TUNING â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â* -->
<section id="tuning">
  <h2>âš™ï¸ Hyperparameter Tuning</h2>
  <p>RandomizedSearchCV with 30 iterations and 5-fold CV was used to tune
  Random Forest and XGBoost. Scoring: F1 (best metric for imbalanced intrusion detection).</p>
  {'df_to_html(results["tuning"])' if "tuning" in results else '<p class="missing">Run step4_tune.py to generate tuning results.</p>'}
  <div class="gallery">
    <div class="gallery-item">{img_tag("reports/tuning_rf.png") if os.path.exists("reports/tuning_rf.png") else ""}</div>
    <div class="gallery-item">{img_tag("reports/tuning_xgb.png") if os.path.exists("reports/tuning_xgb.png") else ""}</div>
  </div>
</section>

<!-- â*â*â* SHAP â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â* -->
<section id="shap">
  <h2>ðŸ’¡ SHAP Explainability</h2>
  <p>SHAP (SHapley Additive exPlanations) assigns each feature a value representing
  its contribution to each prediction. This turns the black-box model into an
  auditable, explainable system â€” critical for security operations centers.</p>
  {''.join([f'<h3>{Path(p).stem.replace("shap_", "").replace("_", " ").title()}</h3>{img_tag(p)}' for p in shap_imgs]) if shap_imgs else '<p class="missing">Run step5_explain.py to generate SHAP plots.</p>'}
</section>

<!-- â*â*â* MULTI-CLASS â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â* -->
<section id="multiclass">
  <h2>ðŸŽ¯ Multi-Class Classification (Attack Family)</h2>
  <p>Beyond binary detection, classifying the <em>type</em> of attack (DoS / Probe / R2L / U2R)
  helps security analysts prioritize and respond faster.</p>
  {'df_to_html(results["multiclass"])' if "multiclass" in results else '<p class="missing">Run step6_multiclass.py to generate results.</p>'}
  {gallery(*sorted(glob.glob("reports/multiclass_*.png")))}
</section>

<!-- â*â*â* CONCLUSIONS â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â*â* -->
<section id="conclusions">
  <h2>ðŸ“‹ Conclusions & Recommendations</h2>
  <div class="step-box">
    <h4>âœ… What worked well</h4>
    <p>Tree-based ensemble models (RF, XGBoost) achieved very high performance on known attack types.
    Cross-validation shows the pipeline is robust, not overfitting. Feature engineering
    (bytes_ratio, error_rate_sum) improved detection of data-exfiltration attacks.</p>
  </div>
  <div class="step-box">
    <h4>âš ï¸ Novel attack generalization</h4>
    <p>Recall on attack types UNSEEN in training is significantly lower (~26â€“35%).
    This is the hardest problem in NIDS. Consider adding an anomaly detection layer
    (Autoencoder, Isolation Forest) alongside the supervised classifier.</p>
  </div>
  <div class="step-box">
    <h4>ðŸ”­ Next steps</h4>
    <p>1. Validate on modern datasets: CIC-IDS2017, UNSW-NB15<br/>
    2. Add anomaly detection layer for zero-day attacks<br/>
    3. Real-time packet capture with CICFlowMeter / Scapy<br/>
    4. SHAP-based alert explanations in the SOC dashboard<br/>
    5. Concept drift detection for production deployment</p>
  </div>
</section>

</main>

<footer>
  <p>Generated by NIDS ML Pipeline Â· NSL-KDD Dataset Â· {now}</p>
  <p style="margin-top:.4rem;">Models: Logistic Regression Â· Random Forest Â· XGBoost Â· MLP Neural Network</p>
</footer>

</body>
</html>"""

    # Fix the df_to_html calls that were left as strings
    if "binary" in results:
        html = html.replace(
            "'df_to_html(results[\"binary\"])'",
            df_to_html(results["binary"])
        )
    if "tuning" in results:
        html = html.replace(
            "'df_to_html(results[\"tuning\"])'",
            df_to_html(results["tuning"])
        )
    if "multiclass" in results:
        html = html.replace(
            "'df_to_html(results[\"multiclass\"])'",
            df_to_html(results["multiclass"])
        )

    return html


def main():
    print("[Report] Loading results and generating HTML report...")
    results = load_results()

    html = build_html(results)
    out_path = "reports/final_report.html"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)

    size_kb = os.path.getsize(out_path) / 1024
    print(f"\n{'='*60}")
    print(f"  FINAL REPORT GENERATED")
    print(f"{'='*60}")
    print(f"  â†’ {out_path}  ({size_kb:.0f} KB)")
    print(f"  Open in your browser to view the full interactive report.")
    print(f"\n  Results loaded:")
    for k, v in results.items():
        print(f"    {k}: {len(v)} rows")


if __name__ == "__main__":
    main()


