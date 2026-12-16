from ipind2.api.dashboard import render_dashboard


def test_dashboard_exposes_research_workbench_modules():
    html = render_dashboard("test-nonce")
    for label in (
        "Platform overview", "Design studio", "Candidate explorer",
        "Bio & pharmacology", "Simulation & validation",
        "Formulation & scale-up", "Lab & active learning",
        "Benchmark & readiness", "FAIR data & reports",
        "Governance & audit", "Translational research models",
    ):
        assert label in html


def test_dashboard_uses_existing_api_routes_and_nonce():
    html = render_dashboard("nonce-value")
    for route in (
        "/health", "/auth/login", "/nlp/parse", "/design", "/jobs/",
        "/predict", "/validate", "/lab/results", "/active-learning/retrain",
        "/reports/", "/export/", "/audit", "/metrics", "/translational/pkpd/simulate",\n        "/translational/biodistribution/simulate", "/translational/protein-corona/analyze",\n        "/translational/immunogenicity/screen", "/translational/lims/validate",
    ):
        assert route in html
    assert 'nonce="nonce-value"' in html
    assert "__NONCE__" not in html


def test_dashboard_avoids_unsafe_html_insertion_and_remote_assets():
    html = render_dashboard("test-nonce")
    assert "innerHTML" not in html
    assert "https://" not in html
