from fastapi.testclient import TestClient

from sortline.labels import MATERIALS
from sortline.service import app

client = TestClient(app)


def uniform():
    return [1 / len(MATERIALS)] * len(MATERIALS)


def test_health_lists_profiles():
    r = client.get("/health")
    assert r.status_code == 200
    assert "recycling_mixed" in r.json()["profiles"]


def test_audit_returns_rate_and_drivers():
    items = [{"probabilities": uniform()}, {"probabilities": uniform()}]
    r = client.post("/audit", json={"profile": "recycling_mixed", "items": items})
    assert r.status_code == 200
    body = r.json()
    rejected = len(MATERIALS) - 5
    assert abs(body["contamination_rate"] - rejected / len(MATERIALS)) < 1e-6
    assert body["items"] == 2


def test_audit_rejects_bad_rows():
    r = client.post("/audit", json={"profile": "recycling_mixed", "items": [{"probabilities": [0.5, 0.5]}]})
    assert r.status_code == 422


def test_audit_rejects_unknown_profile():
    r = client.post("/audit", json={"profile": "compost", "items": [{"probabilities": uniform()}]})
    assert r.status_code == 422


def test_dashboard_renders():
    r = client.get("/")
    assert r.status_code == 200
    assert "SortLine" in r.text
