# EdgeSense Interactive Dashboard

Single-page static dashboard (`index.html`, `app.js`, `style.css`) for inspecting the EdgeSense ML evaluations (`edgesense_ml/`) and hybrid edge-cloud routing rules (`edgecloud/`).

## Run

Serve the repository root over HTTP (`file://` will not work because browsers block `fetch()` requests for relative JSON and CSV files over `file://`):

```bash
python3 -m http.server 8000
```

Then open:

```text
http://localhost:8000/dashboard/
```

## Data Sources Read at Runtime

The dashboard fetches the following files directly from `../edgesense_ml/` without copying them into `dashboard/`:

- `report_real.json` (NLN-EMP real-data 96-feature Random Forest evaluation)
- `report.json` (simulated 21-feature Random Forest evaluation, tagged `SIMULATED`)
- `report_base15.json` (simulated 15-feature baseline timing & evaluation)
- `report_no_hum_aug.json` (simulated ablation without mains-harmonic hum augmentation)
- `report_robustness.json` (fresh simulated stress test including OOD hum scenarios)
- `report_comparison.json` (synthetic-trained `S`, real-trained `R`, and mixed `S+R` models scored on identical real test windows across `nln`, `kaist`, `mendeley`, `skab`, `uci`, and `mathworks`)
- `sample_predictions.csv` (40 held-out simulated windows)
- `nln_emp_measurement_overview.csv` (operating-point reference metadata filter)
- `nln_emp_index.json` (NLN-EMP archive layout facts; URL is intentionally omitted)

## Notes

- **Simulated vs Real separation:** Simulated results (`simulate_dataset.py`) are not measurements of a real pump and are always tagged `SIMULATED`.
- **Deployed model status:** `edgesense_ml/model.joblib` (copied into `edgecloud/Dockerfile`) is simulated-trained and scores `0.500` balanced accuracy on real NLN-EMP data.
- **Endpoints & secrets:** Cloud and edge endpoints are referenced only as `configured via CLOUD_URL / LOCAL_EDGE_URL`. No credentials, keys, IP addresses, or SSH details are loaded or displayed.
- **No build step:** Uses vanilla HTML/CSS/JS with Chart.js `4.4.7` from jsDelivr CDN and system fonts, supporting light and dark system themes.
