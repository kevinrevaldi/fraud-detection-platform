# Blueprint — Fraud Detection Platform (Portofolio Kevin)

**Status:** scaffold Milestone 1–2 selesai dan terbukti jalan 14 Des 2026 (lokal, belum di-push).
**Posisi:** proyek flagship ketiga setelah Dota 2 Analytics dan Climate Analytics Indonesia — yang pertama berorientasi *sistem produksi*, bukan dashboard.

## Kenapa proyek ini kuat

- **Masalahnya nyata dan mahal.** Fraud e-wallet adalah masalah inti fintech Indonesia (GoTo, DANA, OVO, bank digital). Interviewer AI/DS senior hampir selalu menggali: data tidak seimbang, leakage, threshold berbasis biaya, explainability. Proyek ini menjawab keempatnya dengan bukti.
- **Kompleksitasnya jujur.** Bukan akurasi 99% di dataset mainan: fraud rate 0,23%, validasi berbasis waktu, fitur leakage-safe, dan keputusan operasional dihitung dari biaya false positive vs false negative.
- **Tanpa ketergantungan eksternal.** Generator data sintetis ber-seed (pola e-wallet Indonesia: QRIS, transfer bank, top-up, bayar tagihan) membuat seluruh pipeline reprodusibel tanpa akun Kaggle atau data rahasia.

## Bukti run pertama (14 Des 2026)

- 538.757 transaksi, 1.223 fraud (0,227%) dari 4 pola: account takeover, velocity attack, mule fan-out, amount anomaly.
- Validasi time-based (75% awal train, 25% akhir test): test 134.689 transaksi, 590 fraud.

| Model | PR-AUC | ROC-AUC | P@100 | P@500 | Recall@cost-optimal | Precision | Biaya total |
|---|---|---|---|---|---|---|---|
| Isolation Forest (unsupervised) | 0,407 | 0,900 | 0,970 | 0,468 | 47,3% | 20,8% | 13.502 |
| HistGradientBoosting (supervised) | **0,905** | **0,968** | 0,960 | **0,950** | **93,9%** | **68,8%** | **1.691** |

Biaya memakai bobot FN=40×FP. Model supervised 8× lebih murah secara operasional daripada baseline unsupervised — narasi yang benar untuk cold-start: mulai tanpa label, lalu naik kelas saat label terkumpul.

- SHAP teratas: `tx_count_1h`, `minutes_since_prev_tx`, `amount_vs_user_median` — velocity dan deviasi perilaku, sesuai intuisi fraud nyata.
- API scoring terbukti: transaksi pola takeover → probabilitas 0,9864, keputusan **block**; transaksi normal → 0,0134, **allow**. 2 unit test lulus (termasuk uji anti-leakage: transaksi pertama tiap user melihat velocity nol).

## Arsitektur per milestone

### Milestone 1 — Data & fitur (SELESAI)
- `src/generate_data.py` — generator sintetis ber-seed, 4 pola fraud berlabel.
- `src/features.py` — 17 fitur perilaku leakage-safe (rolling window digeser satu; hanya masa lalu yang dipakai, seperti scoring real-time sungguhan).

### Milestone 2 — Model & evaluasi (SELESAI)
- `src/train.py` — Isolation Forest vs gradient boosting, PR-AUC/P@k, threshold cost-optimal, SHAP.
- `src/serve.py` — FastAPI `POST /score` (probabilitas + keputusan + threshold) dan `GET /health`.
- `tests/` — pytest: label/rate generator dan anti-leakage fitur.

### Milestone 3 — Streaming & monitoring (SELESAI 22 Des 2026)
- `src/streaming.py` — scoring satu per satu, state incremental per user; fitur streaming terbukti identik batch (selisih maks 1,8e-15 di 134.689 transaksi test), PR-AUC streaming = batch 0,905; latensi p50 0,89 ms, p95 4,7 ms, throughput rata-rata 292 tx/detik (CPU bersama).
- `src/drift.py` + `src/dashboard.py` — PSI per fitur train-vs-test: hanya `new_beneficiary` bergeser moderat (0,149), 16 fitur lain stabil (<0,05); seri PSI mingguan menunjukkan drift warm-up velocity (`tx_count_24h` s.d. 0,78). Dashboard Streamlit: PR-AUC harian, volume alert (805 alert/15 hari), PSI mingguan + tabel per fitur.
- `src/delayed_labels.py` — label fraud matang 3–7 hari: retraining naif menurunkan PR-AUC 0,905 → 0,848 (delay 3 hari) dan 0,803 (7 hari); label matang saja memulihkan ke 0,878/0,859; delay 5 hari kedua strategi dalam noise (0,882 vs 0,873). Kebijakan: latih ulang hanya label matang.
- `src/run_m3.py` menulis `results/m3_metrics.json`, `results/monitoring_daily.csv`, `results/psi_weekly.csv`. Test: 7 lulus (kesetaraan incremental-vs-batch, PSI).

### Milestone 4 — Produksi & publikasi
- Docker + GitHub Actions (test, lint, train terjadwal), model registry sederhana (versi + metrik per versi).
- Deploy API publik (Hugging Face Spaces/Render), README dengan diagram arsitektur dan keputusan teknis (ADR singkat: kenapa PR-AUC, kenapa cost-based threshold, kenapa fitur digeser).
- Halaman proyek di portfolio website + bullet CV/LinkedIn.

## Bullet CV per milestone

- M1: "Built a leakage-safe behavioral feature pipeline (velocity, beneficiary novelty, per-user amount baselines) over 538k synthetic Indonesian e-wallet transactions with four labeled fraud patterns."
- M2: "Trained fraud models under time-based validation: gradient boosting reached PR-AUC 0.905 and 93.9% recall at a cost-optimal threshold (FN=40×FP), 8× lower operational cost than an unsupervised Isolation Forest baseline; served via FastAPI with SHAP explanations."
- M3: "Implemented one-by-one streaming scoring with incremental features proven identical to batch (PR-AUC 0.905, p50 latency 0.89 ms), PSI drift monitoring with a Streamlit dashboard, and a delayed-label retraining policy (naive retraining loses up to 0.10 PR-AUC at 7-day label delay; matured-label training recovers most of it)."
- M4: "Containerized and deployed the scoring service with CI (pytest, scheduled retraining) and a public demo."

## Jadwal (tidak mengganggu tenggat)

- 14–21 Des 2026: scaffold lokal selesai; push ke GitHub menunggu keputusan Kevin. Prioritas tetap PTFI (tutup 16 Des), CPNS (21 Des), MGO (21 Des).
- 22 Des 2026 →: Milestone 3 (streaming + drift), lalu Milestone 4 (deploy + publikasi). Target repo publik sebelum gelombang lamaran Januari.

## Risiko & mitigasi

- **Data sintetis ditanya interviewer** → jawab jujur: generator meniru pola fraud terdokumentasi; pipeline dirancang agar dataset nyata (mis. IEEE-CIS) bisa menggantikan generator tanpa mengubah fitur/model. Itu justru menunjukkan desain yang benar.
- **Overfitting ke pola generator** → validasi time-based + baseline unsupervised menjaga klaim tetap konservatif; Milestone 3 menambah pola fraud baru di periode test untuk menguji generalisasi.
