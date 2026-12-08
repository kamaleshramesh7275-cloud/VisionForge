"""FastAPI REST endpoint tests using TestClient."""

from __future__ import annotations

from fastapi.testclient import TestClient

from vtf.api.server import app

client = TestClient(app)


def test_api_health_and_models() -> None:
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert len(body["families"]) == 12

    m = client.get("/api/models")
    assert m.status_code == 200
    assert any(x["spec"] == "mock:strong" for x in m.json())


def test_api_generate_and_probe_task() -> None:
    g = client.post("/api/tasks/generate", json={"family": "bar", "seed": 42})
    assert g.status_code == 200
    data = g.json()
    assert data["verification"]["passed"] is True
    assert len(data["png_base64"]) > 100

    p = client.post("/api/tasks/probe", json={"spec": data["spec"], "models": ["mock:strong", "mock:weak"]})
    assert p.status_code == 200
    preds = p.json()
    assert len(preds) == 2
    assert preds[0]["model"] == "mock-strong"


def test_api_corruption_check() -> None:
    r = client.post("/api/verify/corruption-check", json={"count": 8, "seed": 50})
    assert r.status_code == 200
    body = r.json()
    assert body["tested"] > 0
    assert body["catch_rate"] == 1.0


def test_api_keys_and_verify_edited_spec() -> None:
    ks = client.get("/api/settings/keys")
    assert ks.status_code == 200
    assert "GEMINI_API_KEY" in ks.json()

    g = client.post("/api/tasks/generate", json={"family": "bar", "seed": 42})
    spec = g.json()["spec"]
    spec["title"] = "Edited Live Spec Title"
    v = client.post("/api/tasks/verify-spec", json={"spec": spec, "rebuild_question": True})
    assert v.status_code == 200
    assert v.json()["spec"]["title"] == "Edited Live Spec Title"
    assert v.json()["verification"]["passed"] is True


def test_api_run_dataset() -> None:
    r = client.get("/api/runs/dataset?limit=10")
    assert r.status_code == 200
    body = r.json()
    assert "total" in body and "items" in body
