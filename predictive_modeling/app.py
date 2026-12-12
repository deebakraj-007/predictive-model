"""
Web Dashboard & Live Inference Server for Predictive Modeling Using Machine Learning.
Serves the generated charts/metrics from ./outputs/ and provides live predictions
using the trained Logistic Regression, Decision Tree, and Random Forest models.
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import csv
import json
import mimetypes
import os
import subprocess
import sys
from urllib.parse import urlparse

import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "outputs")
PORT = int(os.environ.get("PORT", "8501"))


def load_models_and_data():
    """Load the Breast Cancer dataset and fit the three models matching predictive_modeling.py."""
    data = load_breast_cancer(as_frame=True)
    X, y = data.data, data.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    models = {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000)
        ),
        "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    }
    for model in models.values():
        model.fit(X_train, y_train)

    feature_stats = []
    for col in X.columns:
        feature_stats.append(
            {
                "name": col,
                "min": float(X[col].min()),
                "max": float(X[col].max()),
                "mean": float(X[col].mean()),
            }
        )

    # Pick a few representative test samples (2 malignant, 2 benign)
    samples = []
    for target_val, label in [(0, "Malignant Sample"), (1, "Benign Sample")]:
        idxs = y_test[y_test == target_val].index[:2]
        for i, idx in enumerate(idxs, start=1):
            samples.append(
                {
                    "id": f"{label} #{i}",
                    "actual": "malignant" if target_val == 0 else "benign",
                    "features": {col: float(X_test.loc[idx, col]) for col in X.columns},
                }
            )

    return data, X, y, models, feature_stats, samples


DATA, X_DF, Y_SR, MODELS, FEATURE_STATS, SAMPLES = load_models_and_data()


def read_metrics():
    csv_path = os.path.join(OUT_DIR, "model_comparison.csv")
    if not os.path.exists(csv_path):
        return []
    with open(csv_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Predictive Modeling — Breast Cancer Classification</title>
  <style>
    :root {
      --bg: #0b1020;
      --card: #131a2e;
      --border: #253052;
      --text: #e6ecff;
      --muted: #9aa8cc;
      --accent: #5b8cff;
      --good: #2dd4bf;
      --warn: #f87171;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    .container { max-width: 1200px; margin: 0 auto; padding: 28px 20px 60px; }
    header {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 16px; margin-bottom: 24px; padding-bottom: 18px; border-bottom: 1px solid var(--border);
    }
    h1 { margin: 0; font-size: 1.65rem; }
    .subtitle { color: var(--muted); margin: 4px 0 0; font-size: 0.95rem; }
    .btn {
      background: var(--accent); color: #fff; border: none; border-radius: 8px;
      padding: 10px 16px; font-weight: 600; cursor: pointer; font-size: 0.9rem;
    }
    .btn:hover { opacity: 0.92; }
    .btn.secondary { background: #1e2946; border: 1px solid var(--border); }
    .stats-grid {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
      gap: 14px; margin-bottom: 24px;
    }
    .card {
      background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px;
    }
    .stat-label { color: var(--muted); font-size: 0.82rem; text-transform: uppercase; letter-spacing: .04em; }
    .stat-val { font-size: 1.5rem; font-weight: 700; margin-top: 4px; }
    h2 { font-size: 1.2rem; margin: 0 0 14px; }
    table { width: 100%; border-collapse: collapse; font-size: 0.92rem; }
    th, td { text-align: left; padding: 10px 12px; border-bottom: 1px solid var(--border); }
    th { color: var(--muted); font-weight: 600; }
    tr.best-row td { color: var(--good); font-weight: 600; }
    .charts-grid {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
      gap: 18px; margin-top: 24px;
    }
    .chart-card img {
      width: 100%; height: auto; border-radius: 8px; background: #fff; display: block;
    }
    .predictor { margin-top: 24px; }
    .sample-bar { display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 16px; align-items: center; }
    .features-grid {
      display: grid; grid-template-columns: repeat(auto-fill, minmax(210px, 1fr));
      gap: 10px; max-height: 360px; overflow-y: auto; padding-right: 6px; margin-bottom: 16px;
    }
    .field label { display: block; font-size: 0.78rem; color: var(--muted); margin-bottom: 4px; }
    .field input {
      width: 100%; background: #0d1324; color: var(--text); border: 1px solid var(--border);
      border-radius: 6px; padding: 6px 8px; font-size: 0.88rem;
    }
    .pred-grid {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 14px; margin-top: 16px;
    }
    .pred-box {
      background: #0e1528; border: 1px solid var(--border); border-radius: 10px; padding: 14px;
    }
    .badge {
      display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 0.8rem; font-weight: 700;
    }
    .badge.benign { background: rgba(45, 212, 191, 0.16); color: var(--good); }
    .badge.malignant { background: rgba(248, 113, 113, 0.16); color: var(--warn); }
    .status { font-size: 0.85rem; color: var(--muted); margin-left: 10px; }
    @media (max-width: 600px) { .charts-grid { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>Predictive Modeling Using Machine Learning</h1>
        <p class="subtitle">Breast Cancer Wisconsin Dataset — Binary Classification (Malignant vs. Benign)</p>
      </div>
      <div>
        <button class="btn" onclick="rerunScript()">Re-run Training Script</button>
        <span id="rerun-status" class="status"></span>
      </div>
    </header>

    <div class="stats-grid" id="summary-cards"></div>

    <div class="card">
      <h2>Model Comparison (80/20 Train-Test Split &amp; 5-Fold CV)</h2>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr>
              <th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th>
              <th>F1</th><th>ROC AUC</th><th>CV Acc (Mean ± Std)</th>
            </tr>
          </thead>
          <tbody id="metrics-body"></tbody>
        </table>
      </div>
    </div>

    <div class="charts-grid">
      <div class="card chart-card">
        <h2>Confusion Matrices</h2>
        <img id="img-cm" src="/outputs/confusion_matrices.png" alt="Confusion Matrices" />
      </div>
      <div class="card chart-card">
        <h2>ROC Curves</h2>
        <img id="img-roc" src="/outputs/roc_curves.png" alt="ROC Curves" />
      </div>
      <div class="card chart-card">
        <h2>Performance Comparison</h2>
        <img id="img-comp" src="/outputs/model_comparison.png" alt="Model Comparison" />
      </div>
      <div class="card chart-card">
        <h2>Top 10 Features (Random Forest)</h2>
        <img id="img-fi" src="/outputs/feature_importance.png" alt="Feature Importance" />
      </div>
    </div>

    <div class="card predictor">
      <h2>Interactive Tumor Classifier</h2>
      <div class="sample-bar">
        <span style="color:var(--muted);font-size:0.9rem;">Load test sample:</span>
        <div id="sample-buttons" style="display:flex;flex-wrap:wrap;gap:8px;"></div>
        <button class="btn" onclick="predictNow()">Predict</button>
        <span id="actual-label" class="status"></span>
      </div>
      <div class="features-grid" id="features-grid"></div>
      <div class="pred-grid" id="pred-results"></div>
    </div>
  </div>

  <script>
    let appInfo = null;

    async function loadInfo() {
      const res = await fetch('/api/info');
      appInfo = await res.json();

      document.getElementById('summary-cards').innerHTML = `
        <div class="card"><div class="stat-label">Dataset Samples</div><div class="stat-val">${appInfo.dataset.samples}</div></div>
        <div class="card"><div class="stat-label">Cell Features</div><div class="stat-val">${appInfo.dataset.features}</div></div>
        <div class="card"><div class="stat-label">Class Balance</div><div class="stat-val">${appInfo.dataset.malignant} M / ${appInfo.dataset.benign} B</div></div>
        <div class="card"><div class="stat-label">Best Model (ROC AUC)</div><div class="stat-val" style="font-size:1.15rem;color:var(--good);">${appInfo.best_model}</div></div>
      `;

      const tbody = document.getElementById('metrics-body');
      tbody.innerHTML = appInfo.metrics.map(r => {
        const isBest = r.Model === appInfo.best_model;
        return `<tr class="${isBest ? 'best-row' : ''}">
          <td>${r.Model}</td>
          <td>${(Number(r.Accuracy) * 100).toFixed(2)}%</td>
          <td>${(Number(r.Precision) * 100).toFixed(2)}%</td>
          <td>${(Number(r.Recall) * 100).toFixed(2)}%</td>
          <td>${(Number(r.F1) * 100).toFixed(2)}%</td>
          <td>${Number(r['ROC AUC']).toFixed(4)}</td>
          <td>${(Number(r['CV Acc (mean)']) * 100).toFixed(2)}% ± ${(Number(r['CV Acc (std)']) * 100).toFixed(2)}%</td>
        </tr>`;
      }).join('');

      const sb = document.getElementById('sample-buttons');
      sb.innerHTML = appInfo.samples.map((s, idx) =>
        `<button class="btn secondary" onclick="fillSample(${idx})">${s.id}</button>`
      ).join('');

      const fg = document.getElementById('features-grid');
      fg.innerHTML = appInfo.feature_stats.map(f => `
        <div class="field">
          <label for="feat-${f.name}">${f.name}</label>
          <input id="feat-${f.name}" type="number" step="any" value="${f.mean.toFixed(4)}" />
        </div>
      `).join('');

      if (appInfo.samples.length > 0) {
        fillSample(0);
      }
    }

    function fillSample(idx) {
      const s = appInfo.samples[idx];
      for (const [k, v] of Object.entries(s.features)) {
        const el = document.getElementById('feat-' + k);
        if (el) el.value = v;
      }
      document.getElementById('actual-label').textContent = `Ground truth: ${s.actual}`;
      predictNow();
    }

    async function predictNow() {
      const features = {};
      for (const f of appInfo.feature_stats) {
        features[f.name] = parseFloat(document.getElementById('feat-' + f.name).value) || 0;
      }
      const res = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ features })
      });
      const data = await res.json();
      document.getElementById('pred-results').innerHTML = data.predictions.map(p => `
        <div class="pred-box">
          <div style="font-weight:600;margin-bottom:8px;">${p.model}</div>
          <span class="badge ${p.label}">${p.label.toUpperCase()}</span>
          <div style="margin-top:10px;font-size:0.86rem;color:var(--muted);">
            Benign prob: <strong>${(p.prob_benign * 100).toFixed(1)}%</strong><br/>
            Malignant prob: <strong>${(p.prob_malignant * 100).toFixed(1)}%</strong>
          </div>
        </div>
      `).join('');
    }

    async function rerunScript() {
      const st = document.getElementById('rerun-status');
      st.textContent = 'Running predictive_modeling.py...';
      const res = await fetch('/api/rerun', { method: 'POST' });
      const data = await res.json();
      if (data.ok) {
        st.textContent = 'Updated!';
        const ts = Date.now();
        document.getElementById('img-cm').src = '/outputs/confusion_matrices.png?t=' + ts;
        document.getElementById('img-roc').src = '/outputs/roc_curves.png?t=' + ts;
        document.getElementById('img-comp').src = '/outputs/model_comparison.png?t=' + ts;
        document.getElementById('img-fi').src = '/outputs/feature_importance.png?t=' + ts;
        await loadInfo();
      } else {
        st.textContent = 'Error: ' + data.error;
      }
    }

    loadInfo();
  </script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def _send_json(self, obj, status=200):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/" or path == "/index.html":
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/api/info":
            metrics = read_metrics()
            best_model = (
                max(metrics, key=lambda r: float(r["ROC AUC"]))["Model"]
                if metrics
                else "Logistic Regression"
            )
            self._send_json(
                {
                    "dataset": {
                        "samples": int(X_DF.shape[0]),
                        "features": int(X_DF.shape[1]),
                        "malignant": int((Y_SR == 0).sum()),
                        "benign": int((Y_SR == 1).sum()),
                    },
                    "best_model": best_model,
                    "metrics": metrics,
                    "feature_stats": FEATURE_STATS,
                    "samples": SAMPLES,
                }
            )
            return

        if path.startswith("/outputs/"):
            rel = path[len("/outputs/") :]
            safe_name = os.path.basename(rel)
            file_path = os.path.join(OUT_DIR, safe_name)
            if os.path.isfile(file_path):
                mime, _ = mimetypes.guess_type(file_path)
                with open(file_path, "rb") as f:
                    data = f.read()
                self.send_response(200)
                self.send_header("Content-Type", mime or "application/octet-stream")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

        self.send_error(404, "Not found")

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/predict":
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8"))
            feats = payload.get("features", {})
            row = pd.DataFrame(
                [[float(feats.get(col, 0.0)) for col in X_DF.columns]],
                columns=X_DF.columns,
            )
            preds = []
            for name, model in MODELS.items():
                pred = int(model.predict(row)[0])
                proba = model.predict_proba(row)[0]
                preds.append(
                    {
                        "model": name,
                        "label": "benign" if pred == 1 else "malignant",
                        "prob_malignant": float(proba[0]),
                        "prob_benign": float(proba[1]),
                    }
                )
            self._send_json({"predictions": preds})
            return

        if parsed.path == "/api/rerun":
            proc = subprocess.run(
                [sys.executable, os.path.join(BASE_DIR, "predictive_modeling.py")],
                cwd=BASE_DIR,
                capture_output=True,
                text=True,
            )
            if proc.returncode == 0:
                self._send_json({"ok": True, "stdout": proc.stdout})
            else:
                self._send_json({"ok": False, "error": proc.stderr}, status=500)
            return

        self.send_error(404, "Not found")


if __name__ == "__main__":
    if not os.path.exists(os.path.join(OUT_DIR, "model_comparison.csv")):
        subprocess.run(
            [sys.executable, os.path.join(BASE_DIR, "predictive_modeling.py")],
            cwd=BASE_DIR,
            check=True,
        )
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Dashboard running at http://127.0.0.1:{PORT}", flush=True)
    server.serve_forever()
