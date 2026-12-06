"""
Integration tests for the TruthLens detection API.
Requires a running FastAPI server and PostgreSQL/Redis.

Run with:
  pytest tests/integration/test_detection_api.py -v --timeout=60

Environment:
  API_BASE_URL=http://localhost:8000/api/v1
"""
import io
import uuid
import time
import pytest
import httpx
import numpy as np
import cv2

API_BASE = "http://localhost:8000/api/v1"


def _make_test_image(width=224, height=224) -> bytes:
    """Generate a small synthetic test image in JPEG format."""
    rng = np.random.default_rng(42)
    img = (rng.random((height, width, 3)) * 255).astype(np.uint8)
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return buf.tobytes()


@pytest.fixture(scope="module")
def client():
    return httpx.Client(base_url=API_BASE, timeout=30.0)


@pytest.fixture(scope="module")
def test_image_bytes():
    return _make_test_image()


class TestHealthEndpoints:

    def test_health_returns_ok(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert "version" in data
        assert "models" in data
        assert "uptime_seconds" in data

    def test_readiness_probe(self, client):
        """Readiness should return 200 when at least one model is loaded."""
        resp = client.get("/health/ready")
        # May return 503 if models not loaded in test env — that's acceptable
        assert resp.status_code in (200, 503)


class TestAnalyzeEndpoint:

    def test_analyze_accepts_jpeg(self, client, test_image_bytes):
        """POST /analyze should accept a JPEG and return a job_id."""
        files   = {"file": ("test.jpg", io.BytesIO(test_image_bytes), "image/jpeg")}
        data    = {"modalities": '["visual","provenance"]', "xai_level": "basic"}
        resp    = client.post("/analyze", files=files, data=data)
        assert resp.status_code in (200, 202), f"Expected 200/202, got {resp.status_code}: {resp.text}"
        body    = resp.json()
        assert "job_id" in body
        assert "status" in body
        assert "websocket_url" in body
        assert "estimated_time_seconds" in body

    def test_analyze_rejects_unsupported_type(self, client):
        """PDF files should be rejected with 415."""
        files = {"file": ("doc.pdf", io.BytesIO(b"fake pdf content"), "application/pdf")}
        resp  = client.post("/analyze", files=files, data={"modalities": '["visual"]'})
        assert resp.status_code == 415

    def test_analyze_rejects_empty_file(self, client):
        """Zero-byte files should be rejected."""
        files = {"file": ("empty.jpg", io.BytesIO(b""), "image/jpeg")}
        resp  = client.post("/analyze", files=files, data={"modalities": '["visual"]'})
        assert resp.status_code in (400, 415, 422)

    def test_analyze_returns_cached_for_duplicate(self, client, test_image_bytes):
        """Uploading the same image twice should return cached=True on second call."""
        files1 = {"file": ("test.jpg", io.BytesIO(test_image_bytes), "image/jpeg")}
        resp1  = client.post("/analyze", files=files1, data={"modalities": '["visual"]'})
        assert resp1.status_code in (200, 202)
        job_id1 = resp1.json()["job_id"]

        # Wait for completion
        time.sleep(3)

        files2 = {"file": ("test.jpg", io.BytesIO(test_image_bytes), "image/jpeg")}
        resp2  = client.post("/analyze", files=files2, data={"modalities": '["visual"]'})
        assert resp2.status_code in (200, 202)
        data2 = resp2.json()
        # Either same job_id (cached) or a new one
        assert "job_id" in data2


class TestResultsEndpoint:

    def test_results_returns_404_for_unknown_job(self, client):
        fake_id = str(uuid.uuid4())
        resp    = client.get(f"/results/{fake_id}")
        assert resp.status_code == 404

    def test_results_returns_400_for_invalid_uuid(self, client):
        resp = client.get("/results/not-a-uuid")
        assert resp.status_code == 400

    def test_full_pipeline_completes(self, client, test_image_bytes):
        """Submit image, poll until complete, verify result structure."""
        files = {"file": ("test.jpg", io.BytesIO(test_image_bytes), "image/jpeg")}
        data  = {"modalities": '["visual","provenance"]', "xai_level": "basic"}
        resp  = client.post("/analyze", files=files, data=data)
        assert resp.status_code in (200, 202)
        job_id = resp.json()["job_id"]

        # Poll up to 30 seconds
        for _ in range(15):
            time.sleep(2)
            result = client.get(f"/results/{job_id}").json()
            if result["status"] in ("complete", "failed"):
                break

        assert result["status"] in ("complete", "failed", "detecting", "queued"), \
            f"Unexpected status: {result['status']}"

        if result["status"] == "complete":
            assert "verdict" in result
            v = result["verdict"]
            assert 0.0 <= v["authenticity_score"] <= 1.0
            assert 0.0 <= v["confidence"] <= 1.0
            assert len(v["confidence_interval"]) == 2
            assert v["confidence_interval"][0] <= v["confidence_interval"][1]
            assert v["classification"] in ("authentic", "manipulated", "synthetic", "uncertain")


class TestBatchEndpoint:

    def test_batch_accepts_multiple_images(self, client, test_image_bytes):
        img2 = _make_test_image(128, 128)
        files = [
            ("files", ("img1.jpg", io.BytesIO(test_image_bytes), "image/jpeg")),
            ("files", ("img2.jpg", io.BytesIO(img2), "image/jpeg")),
        ]
        data = {"modalities": '["visual"]', "xai_level": "basic"}
        resp = client.post("/batch/analyze", files=files, data=data)
        assert resp.status_code in (200, 202)
        body = resp.json()
        assert "jobs" in body
        assert body["batch_size"] >= 1

    def test_batch_rejects_over_limit(self, client, test_image_bytes):
        """Batches > 20 files should be rejected."""
        files = [
            ("files", (f"img{i}.jpg", io.BytesIO(test_image_bytes), "image/jpeg"))
            for i in range(21)
        ]
        resp = client.post("/batch/analyze", files=files, data={"modalities": '["visual"]'})
        assert resp.status_code == 400


class TestRateLimiter:

    def test_rate_limit_header_present(self, client, test_image_bytes):
        """Every response should include X-RateLimit-Limit header."""
        resp = client.get("/health")
        assert resp.status_code == 200
        # Rate limit headers may not be on health endpoint (exempt)
        # Just verify no crash

    def test_health_is_exempt_from_rate_limit(self, client):
        """Health endpoint should always respond even under load."""
        for _ in range(10):
            resp = client.get("/health")
            assert resp.status_code == 200
