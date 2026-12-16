# IPIND² Dashboard Expansion — Product and Competitive Benchmark

Scope: dashboard/product-surface expansion. This document distinguishes implemented API-backed workflows from roadmap placeholders; it is not a claim of clinical validation or commercial parity.

## Product positioning

IPIND² is positioned as a research workbench for integrated nanocarrier design, not merely a molecular generator. The expanded dashboard unifies secure access, natural-language design, candidate ranking, physicochemical and biological prediction, molecular validation, formulation/QbD planning, experimental feedback, benchmark/readiness evidence, FAIR exports, reports, audit and governance.

## External benchmark

| Reference | Publicly described strength | IPIND² response | Remaining gap |
|---|---|---|---|
| NanoForge / METiS TechBio | End-to-end AI nano-delivery; lipid library; generative models; property prediction; dry/wet lab iteration; formulation optimization | Design, prediction, lab feedback and formulation are presented as one workflow | Curated versioned lipid library; real HTS and robotic synthesis; prospective validation |
| Toronto self-driving LNP laboratory | Closed-loop experimental optimization with automated synthesis and testing | Lab ingestion and active-learning feedback | Instrument adapters, experiment orchestration and real-time feedback |
| caNanoLab / NanoCommons | Nanomaterial characterization metadata, FAIR data and reproducible exchange | Provenance, structured lab records and FAIR exports | Complete MIRIBEL metadata and interoperability tests |
| LANTERN / AGILE | Public LNP datasets and benchmark tasks | Benchmark/readiness workspace | External validation for size, PDI, zeta, loading and biological endpoints |
| Chemistry42 / Insilico Medicine | Generative chemistry and multi-agent molecular design | Multi-objective nanocarrier design and interpretable predictions | Agent orchestration and prospective experimental evidence |

## New dashboard modules

### API-backed workflows

- Overview: live /health, loaded model version and metrics from the latest design result.
- Design studio: /nlp/parse, asynchronous /design and /jobs/{job_id}.
- Candidate explorer: ranked candidates from completed jobs.
- Bio & pharmacology: /predict for valid SMILES; displays predictions and ensemble uncertainty.
- Simulation & validation: /validate, with explicit disclosure of full-MD status.
- Lab & active learning: /lab/results and /active-learning/retrain.
- FAIR data & reports: /reports/{job_id} and /export/{job_id}?fmt=jsonld|csv.
- Governance & audit: /audit and /metrics, subject to audit_read RBAC permission.

### Integration roadmap

- Formulation & scale-up: CQA/CPP/QbD, DoE, batch genealogy, stability and process analytical technology.
- Translational pharmacology: PK/PD, biodistribution, tissue barriers, protein corona, immunogenicity and complement activation.
- Regulatory dossier: structured evidence, method provenance, uncertainty, data lineage and reproducibility.
- Laboratory automation: instrument adapters, LIMS/ELN integration, robotic synthesis and closed-loop scheduling.

These workspaces are intentionally marked integration-required; no fake experimental values or live instrument connections are displayed.

## Scientific and product safeguards

- Predictions are labelled in-silico and are not represented as experimental outcomes.
- A UI feature or design run does not increase TRL.
- Short conformer calculations or short MD trajectories are not a completed 100 ns validation.
- PK/PD, patient-specific biodistribution, immunogenicity and manufacturing process predictions remain roadmap items until validated models and real evidence exist.
- Competitor comparisons reflect public descriptions, not independently audited performance.
- User/server content is rendered as text; dashboard calls use existing authentication and RBAC.

## Recommended next releases

**TRL 5 research validation:** run ≥100 ns real MD on selected candidates; collect ≥10 real laboratory records and evaluate improvement on a frozen real holdout; deploy in a relevant staging environment; complete an independent security review.

**TRL 6 translational product:** integrate LIMS/ELN and instrument adapters; add validated PK/PD and biodistribution models; implement complete MIRIBEL metadata; add QbD/DoE and stability modules backed by partner datasets; validate on independent prospective experiments.


## Public sources consulted

- METiS TechBio, NanoForge launch announcement (16 September 2025): https://www.metistechbio.com/en/qyxw/180.html
- METiS TechBio, platform portfolio and AiLNP / AiRNA / AiTEM descriptions: https://www.metistechbio.com/en/jsyyf.html
- Nature Reviews Bioengineering (17 September 2026), *Artificial intelligence and machine learning in nanoparticle drug delivery systems*: https://www.nature.com/articles/s44222-026-00495-7
- Nature / npj Computational Materials, review of AI methodologies in nanoparticle drug-delivery optimization: https://www.nature.com/articles/s41698-026-01513-y
- Public research overview of nanomaterial repositories and AI workflows: https://pmc.ncbi.nlm.nih.gov/articles/PMC13158431/
