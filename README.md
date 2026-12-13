<h1 align="center">
  Emotion-RAG for Sustainable Freight Logistics Systems:<br/>Affective Retrieval, Telemetric Grounding, and Policy-Safe Customer Operations
</h1>

<p align="center">
  <strong>Official Replication Package &amp; Benchmark Artifacts</strong><br/>
  <sub>Umer Bashir<sup>1</sup> · Jiaqi Yang<sup>1,✉</sup> · John Abraham<sup>2</sup> · Hamad Almujibah<sup>3</sup> · Mohammed Abu Saq<sup>4</sup> · Hussain Al Hatailah<sup>4</sup></sub>
</p>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python"></a>
  <a href="results/emotion_rag_sota_benchmark.csv"><img src="https://img.shields.io/badge/Apex%20Benchmark-35%2C000%20Waybills-success?style=flat-square" alt="Apex Benchmark"></a>
  <a href="results/dataco_global_benchmark.csv"><img src="https://img.shields.io/badge/DataCo-180%2C519%20Shipments-0D9488?style=flat-square" alt="DataCo"></a>
  <a href="results/multilingual_trade_evaluation.csv"><img src="https://img.shields.io/badge/MultiLog--7-35%2C000%20Turns-indigo?style=flat-square" alt="MultiLog-7"></a>
  <a href="results/emotion_rag_sota_benchmark.csv"><img src="https://img.shields.io/badge/Precision@5-92.6%25-blue?style=flat-square" alt="Precision"></a>
  <a href="results/emotion_rag_sota_benchmark.csv"><img src="https://img.shields.io/badge/Deflection-78.4%25-teal?style=flat-square" alt="Deflection"></a>
  <a href="results/emotion_rag_sota_benchmark.csv"><img src="https://img.shields.io/badge/Turnaround-152.2%20ms-orange?style=flat-square" alt="Latency"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code-MIT-yellow?style=flat-square" alt="Code License"></a>
  <a href="https://creativecommons.org/licenses/by/4.0/"><img src="https://img.shields.io/badge/Data-CC%20BY%204.0-lightgrey?style=flat-square" alt="Data License"></a>
</p>

<p align="center">
  <a href="#-abstract">Abstract</a> ·
  <a href="#-contributions">Contributions</a> ·
  <a href="#-mathematical-formulation">Formulation</a> ·
  <a href="#-results">Results</a> ·
  <a href="#-repository-artifacts">Artifacts</a> ·
  <a href="#-repository-structure">Structure</a> ·
  <a href="#-reproduction">Reproduction</a> ·
  <a href="#-citation">Citation</a>
</p>

---

## 📄 Abstract

Freight customers need timely answers when shipments are delayed, but a fluent response alone is insufficient: it must reflect the current waybill, ground statements in live GPS and milestone evidence, respond appropriately to customer frustration, and avoid unauthorized financial or legal commitments. This repository accompanies **Emotion-RAG**, an affective retrieval-augmented generation framework designed as the behavioral-intelligence layer of the Apex logistics platform, consuming physical arrival estimates from our companion terrain-aware ETA model ([Paper 1](https://github.com/ubashir43/Topography-Adaptive-Road-Circuity-Multi-Carrier-Freight-Transportation-ETA-Prediction)).

Emotion-RAG integrates **Composite Frustration Velocity ($F_t$)**, **Operational Urgency ($U_t$)**, **Dual-Biased Affective-Semantic Retrieval Scoring (AS-RAG)**, live telemetry grounding, deterministic **WISMO fast-path routing**, and a **deterministic policy gate $\mathcal{G}(R)$**. Across $35{,}000$ Apex commercial freight waybills, $180{,}519$ DataCo global shipments, and $35{,}000$ MultiLog-7 multilingual turns in seven strategic trade languages, **Emotion-RAG** achieves on the primary Apex benchmark:

<table align="center">
  <tr>
    <td align="center"><strong>92.6%</strong><br/><sub>Retrieval Precision@5</sub></td>
    <td align="center"><strong>0.894</strong><br/><sub>MRR@5</sub></td>
    <td align="center"><strong>94.2%</strong><br/><sub>Affective Alignment</sub></td>
    <td align="center"><strong>78.4%</strong><br/><sub>Autonomous Deflection</sub></td>
    <td align="center"><strong>0.2% / 0.0%</strong><br/><sub>Hallucination / Policy Breach</sub></td>
    <td align="center"><strong>152.2 ms</strong><br/><sub>Reported Turnaround</sub></td>
  </tr>
</table>

Routine eligible tracking requests bypass deep generation via an indexed $0.76\text{ ms}$ lookup ($68.4\%$ fast-path share), creating a measurable computational-frugality pathway. Downstream energy, $\text{CO}_2$, workload, retention, and financial outcomes remain outside the verified empirical claims and require prospective field trials.

---

## 🎯 Contributions

1. **Separated Affective and Operational State ($F_t$, $U_t$)** — Models customer frustration from sentiment polarity, capitalization, punctuation agitation, threat-related lexicons, and normalized SLA delay $\tau_{\text{delay}}$, smoothed via exponential moving average while maintaining a separate urgency state $U_t$.
2. **Dual-Biased Affective-Semantic Retrieval Scoring (AS-RAG)** — Modulates semantic similarity using cached passage-level empathy ($\mathcal{S}_{\text{emp}}$), actionability ($\mathcal{A}_{\text{act}}$), and bureaucratic-language penalty ($\mathcal{P}_{\text{bur}}$) profiles, together with an explicit conservative lower-bound dominance condition.
3. **Selective Fast-Path Routing & Mixture Latency Reconciliation** — Routes eligible low-frustration WISMO queries ($p = 0.684$) to a $0.76\text{ ms}$ database lookup, reconciling reported $152.2\text{ ms}$ turnaround against an implied deep-path mean of $480.0\text{ ms}$.
4. **Telemetry-Grounded Prompting & Policy Gate $\mathcal{G}(R)$** — Audits deep-path candidates against structured shipment facts and forbidden contractual commitment patterns via multi-pattern matching with substitution, constrained regeneration, and dispatcher handoff.
5. **Bounded Sustainability & Multi-Dataset Evaluation** — Benchmarks retrieval, safety, multilingual generalization across 7 languages, and shipping-mode generalization while explicitly separating exploratory prototype diagnostics (Figures 10–11) from confirmatory tables.

---

## 📐 Mathematical Formulation

### Telemetric Delay and Smoothed Frustration Velocity

$$\tau_{\text{delay}} = \frac{\max(0, t_{\text{curr}} - t_{\text{SLA}})}{\Delta t_{\text{nom}}}$$

$$\tilde{F}_t = w_1\left(\frac{1 - s_t}{2}\right) + w_2\,\mathcal{I}_{\text{caps}} + w_3\,\mathcal{I}_{\text{punct}} + w_4\,\mathcal{I}_{\text{threat}} + w_5\,\tanh(\tau_{\text{delay}}), \qquad \sum_{j=1}^5 w_j = 1, \quad w_j \ge 0$$

$$F_t = \lambda F_{t-1} + (1 - \lambda)\tilde{F}_t, \quad 0 \le \lambda < 1, \qquad U_t = \sigma\!\left(b_0 + b_\tau \tanh(\tau_{\text{delay}}) + b_e x_e + b_k \mathcal{I}_{\text{threat}}\right)$$

### Dual-Biased AS-RAG Scoring & Conservative Bound

$$S_{\text{AS}}(d \mid q, F_t, U_t) = \alpha(F_t)\cos(\mathbf{e}_q, \mathbf{e}_d) + \beta(F_t)\mathcal{S}_{\text{emp}}(d) + \gamma(U_t)\mathcal{A}_{\text{act}}(d) - \delta(F_t)\mathcal{P}_{\text{bur}}(d)$$

$$\Delta S \ge -2\alpha(F_t) + \beta(F_t)(S_r - S_b) + \gamma(U_t)(A_r - A_b) + \delta(F_t)(P_b - P_r)$$

### Selective Routing, Latency Mixture, Policy Gate & Energy Boundary

$$r_t = \mathbb{I}\!\left[\text{WISMO}(m_t) \land \text{valid}(w_t) \land \text{state available} \land F_t < \theta_{\text{high}}\right], \qquad \mathbb{E}[T_{\text{e2e}}] = p\mu_{\text{fast}} + (1 - p)\mu_{\text{deep}}$$

$$\mathcal{G}(R) = \begin{cases} R, & \text{if } B(R) = \emptyset \land V(R) = 1 \\ S(R) \lor H(R), & \text{otherwise} \end{cases}, \qquad \mathbb{E}[E_{\text{request}}] = p E_{\text{fast}} + (1 - p)E_{\text{deep}}$$

---

## 🏆 Results

### Table I — Apex Commercial Waybill Architecture Comparison ($N = 35{,}000$)

| Architecture | P@5 (%) ↑ | MRR@5 ↑ | Affect (%) ↑ | Deflect (%) ↑ | Halluc. (%) ↓ | Policy (%) ↓ | Turnaround (ms) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Legacy static TMS | 41.2 | 0.384 | 28.4 | 32.4 | **0.0** | **0.0** | **42.0** |
| Lexical BM25 RAG | 58.4 | 0.542 | 34.2 | 51.8 | 8.4 | 5.2 | 185.0 |
| Dense semantic RAG | 74.2 | 0.718 | 46.8 | 61.2 | 6.2 | 4.8 | 620.0 |
| Ungrounded generative LLM | 51.0 | 0.485 | 72.4 | 54.6 | 12.4 | 8.7 | 2,850.0 |
| **Emotion-RAG (Proposed)** | **92.6** | **0.894** | **94.2** | **78.4** | 0.2 | **0.0** | 152.2 |

### Table II — MultiLog-7 Multilingual Operational Benchmark ($N = 35{,}000$ Turns)

| Language | ISO | Turns | Sentiment F1 ↑ | Intent Accuracy (%) ↑ | Deflection (%) ↑ | Mean Latency (ms) |
|:---|:---:|---:|:---:|:---:|:---:|:---:|
| English | `EN` | 15,750 | 0.942 | 97.8 | 80.2 | 148.2 |
| German | `DE` | 5,250 | 0.928 | 96.4 | 78.6 | 152.4 |
| French | `FR` | 4,200 | 0.921 | 95.9 | 77.8 | 153.8 |
| Spanish | `ES` | 3,500 | 0.934 | 96.8 | 79.1 | 150.1 |
| Arabic | `AR` | 2,450 | 0.895 | 94.2 | 75.4 | 162.3 |
| Urdu | `UR` | 2,100 | 0.887 | 93.8 | 74.8 | 165.7 |
| Simplified Chinese | `ZH` | 1,750 | 0.912 | 95.1 | 76.9 | 158.4 |

### Table III — DataCo Global Supply Chain Benchmark by Shipping Mode ($N = 180{,}519$)

| Shipping Mode | Shipments ($N$) | Late Risk (%) | Dense P@5 (%) | Emotion P@5 (%) | Deflection (%) | MTTR (min) |
|:---|---:|:---:|:---:|:---:|:---:|:---:|
| Same Day Express | 9,737 | 43.8 | 71.2 | **91.8** | 81.4 | **6.4** |
| First Class Priority | 27,814 | 55.3 | 73.5 | **92.4** | 79.2 | **7.1** |
| Second Class Ground | 35,216 | 56.1 | 74.1 | **93.1** | 78.0 | **7.9** |
| Standard Class Freight | 107,752 | 58.2 | 75.2 | **93.7** | 77.6 | **8.4** |

### Key Findings

- **Retrieval & Alignment Gains:** Emotion-RAG lifts Precision@5 by **+18.4 percentage points**, MRR@5 by **+0.176**, and affective alignment to **94.2%** over dense semantic RAG (`74.2%` P@5, `46.8%` alignment).
- **Safety & Grounding Separation:** Ungrounded generation records `72.4%` affective alignment alongside `12.4%` hallucination and `8.7%` policy violations, whereas Emotion-RAG reduces hallucination to **`0.2%`** with **`0.0%`** observed policy violations across test evaluations.
- **Selective Computation:** Resolving `68.4%` of routine tracking inquiries in `0.76 ms` reconciles the `152.2 ms` aggregate turnaround against an implied deep-path mean of `480.0 ms`, creating a concrete pathway for computational frugality.
- **Bounded Interpretation:** Feature-attribution/threshold plots (Figure 10) and NASA-TLX/retention panels (Figure 11) are documented strictly as exploratory prototype diagnostics rather than confirmatory causal claims.

---

## 🛡 Data Provenance, Privacy & Access Boundaries

> **No private or proprietary customer data is hosted in this repository.** Commercial customer dialogue transcripts, shipper/consignee PII, and raw proprietary TMS records remain strictly private and withheld from public redistribution. No synthetic substitute is presented as an original commercial record.

| Corpus / Artifact | Source & Scale | Repository Availability & Privacy Boundary |
|:---|:---|:---|
| **Apex Customer Dialogue Logs** | 35,000 commercial waybills / support interactions | **Private / Restricted (Not Included).** Raw chat transcripts & proprietary TMS records are withheld; aggregate metrics appear in `results/emotion_rag_sota_benchmark.csv` and `results/carrier_frustration_metrics.csv`. Companion SHA-256 anonymized structural waybill fields are referenced in [Paper 1](https://github.com/ubashir43/Topography-Adaptive-Road-Circuity-Multi-Carrier-Freight-Transportation-ETA-Prediction). |
| **DataCo Global Supply Chain** | 180,519 shipments | **Public External Corpus.** Hosted independently on Mendeley Data (`10.17632/8gx2fvg2k6.5`, Constante et al., 2019); this repo releases aggregate evaluation outputs in `results/dataco_global_benchmark.csv`. |
| **MultiLog-7 Trade Corpus** | 35,000 turns (7 languages) | **Restricted (Not Included).** Proprietary multilingual dialogue logs are withheld; cross-lingual aggregate metrics appear in `results/multilingual_trade_evaluation.csv`. |
| **Control-Tower UI Figures** (`Figs. 12–13`) | Prototype interface captures | **Synthetic Demo Fixtures.** Rendered exclusively from seeded mock shipments and placeholder visitor profiles (`seed=42`); zero real customer records are displayed. |

---

## 📊 Repository Artifacts

| Artifact File | Role | Contents & Privacy Status |
|:---|:---|:---|
| [`results/emotion_rag_sota_benchmark.csv`](results/emotion_rag_sota_benchmark.csv) | Apex 5-architecture benchmark comparison (Table I) | Aggregate summary metrics only (5 architectures) |
| [`results/multilingual_trade_evaluation.csv`](results/multilingual_trade_evaluation.csv) | MultiLog-7 language breakdown (Table II) | Aggregate summary metrics only (7 languages) |
| [`results/dataco_global_benchmark.csv`](results/dataco_global_benchmark.csv) | DataCo shipping-mode evaluation (Table III) | Aggregate summary metrics only (4 shipping modes) |
| [`results/carrier_frustration_metrics.csv`](results/carrier_frustration_metrics.csv) | Carrier-level diagnostic summary | Aggregate carrier counts & rates (4 carriers) |
| [`results/emotion_rag_eval_data.npz`](results/emotion_rag_eval_data.npz) | Non-PII simulation arrays (`seed=42`, `allow_pickle=False`) | Synthetic statistical distributions only (35,000 samples; not original commercial logs) |

---

## 📁 Repository Structure

```
Emotion-RAG-for-Sustainable-Freight-Logistics-Systems/
│
├── figures/                                               # Publication figures extracted from final manuscript
│   ├── fig1_introduction.png                              # Fig 1: Problem framing & Emotion-RAG architecture
│   ├── fig2_background.png                                # Fig 2: Dual-signal AS-RAG flow & benchmark latency
│   ├── fig3_methodology.png                               # Fig 3: Nine-node execution graph & policy gate
│   ├── fig4_retrieval_sota_comparison.png                 # Fig 4: Apex 5-architecture benchmark comparison
│   ├── fig5_carrier_frustration_heterogeneity.png         # Fig 5: Exploratory carrier frustration & deflection
│   ├── fig6_latency_arbitrage_turnaround.png              # Fig 6: Logarithmic turnaround comparison
│   ├── fig7_multilingual_trade_matrix.png                 # Fig 7: MultiLog-7 multilingual benchmark
│   ├── fig8_dataco_global_benchmark.png                   # Fig 8: DataCo shipping-mode precision & MTTR
│   ├── fig9_pareto_frontier_tradeoffs.png                 # Fig 9: Deflection vs. hallucination Pareto view
│   ├── fig10_frustration_ablation_trajectories.png        # Fig 10: Exploratory feature attribution & threshold
│   ├── fig11_exploratory_nasatlx_retention.png            # Fig 11: Exploratory NASA-TLX & retention artifact
│   ├── fig12_apex_customer_support_portal.png             # Fig 12: Apex customer-support portal interface
│   └── fig13_apex_dispatcher_control_tower.png            # Fig 13: Apex dispatcher control-tower interface
│
├── results/                                               # Benchmark CSVs and evaluation arrays
│   ├── emotion_rag_sota_benchmark.csv                     # Apex SOTA benchmark metrics
│   ├── dataco_global_benchmark.csv                        # DataCo shipping-mode metrics
│   ├── multilingual_trade_evaluation.csv                  # MultiLog-7 cross-lingual metrics
│   ├── carrier_frustration_metrics.csv                    # Carrier diagnostic summary
│   └── emotion_rag_eval_data.npz                          # Compressed NumPy evaluation state
│
├── scripts/                                               # Evaluation & export script
│   └── run_experiments.py                                 # Generates benchmark CSVs and evaluation arrays
│
├── CITATION.cff                                           # Machine-readable citation metadata
├── LICENSE                                                # Dual: MIT (code) + CC BY 4.0 (artifacts)
├── requirements.txt                                       # Python dependencies
└── README.md
```

---

## 🚀 Reproduction

### Step 1 — Environment Setup

```bash
git clone https://github.com/ubashir43/Emotion-RAG-for-Sustainable-Freight-Logistics-Systems.git
cd Emotion-RAG-for-Sustainable-Freight-Logistics-Systems

python -m venv venv
source venv/bin/activate              # Windows: .\venv\Scripts\activate
pip install -r requirements.txt
```

### Step 2 — Run Benchmark Export & Verification

```bash
python scripts/run_experiments.py
```

Running `scripts/run_experiments.py` exports the summary result tables and compressed non-PII synthetic simulation arrays inside `results/` (no private commercial logs are included or synthesized as real records). If the anonymized companion Paper 1 structural CSV (`../Paper1/data/freight_waybills_35k_anonymized.csv`) is present alongside this directory, it reads its carrier and disruption strata directly; otherwise, it falls back to deterministic `seed=42` cohort simulation.

---

## 💻 Environment Specifications

Recommended runtime environment for reproducing the exported tables and scripts:

| Component | Specification |
|:---|:---|
| **Python** | 3.10 / 3.11 / 3.12 (CPython) |
| **Core Stack** | NumPy · Pandas · SciPy · scikit-learn · Matplotlib · Seaborn |
| **Control Tower Backend** | FastAPI · SQLite WAL / PostgreSQL · FAISS / Dense Embeddings |
| **Hardware Requirement** | Commodity CPU-only environment for benchmark tables & fast-path routing |

---

## 📖 Citation

If you use this repository, architecture, or benchmark tables in your research, please cite:

```bibtex
@article{bashir2026emotionrag_systems,
  title   = {Emotion-RAG for Sustainable Freight Logistics Systems: Affective Retrieval,
             Telemetric Grounding, and Policy-Safe Customer Operations},
  author  = {Bashir, Umer and Yang, Jiaqi and Abraham, John and Almujibah, Hamad and
             Abu Saq, Mohammed and Al Hatailah, Hussain},
  journal = {Systems},
  year    = {2026},
  note    = {Submitted / Revised Manuscript}
}
```

---

## ⚖ Reproducibility & Sustainability Boundary

This repository supports traceable inspection of the reported benchmark tables and all 13 figures (`Figures 1–13`) while preserving a strict boundary between measured routing/turnaround metrics and prospective physical or human-factors outcomes (energy consumption, $\text{CO}_2$ emissions, dispatcher NASA-TLX workload, and customer retention require prospective controlled field instrumentation).

---

<p align="center">
  <sub>Preceding Thesis Component: <a href="https://github.com/ubashir43/Topography-Adaptive-Road-Circuity-Multi-Carrier-Freight-Transportation-ETA-Prediction">Paper 1 — Terrain-Aware Freight ETA Prediction</a> · Production Control Tower: <a href="https://github.com/ubashir43/Apex-Logistics-AI-Autonomous-Multi-Carrier-Fleet-Control-Tower-Platform">Apex Logistics AI</a></sub>
</p>
