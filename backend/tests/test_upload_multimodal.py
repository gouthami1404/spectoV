"""Comprehensive tests for all 10 upload, PDF, scanned OCR, image, audio, validation, and RAG QA cases."""

from __future__ import annotations

import io
import struct
import wave
import pymupdf
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont

import backend.nodes.retrieval as ret_mod
import backend.storage.db as db_mod
from backend.main import app


def _make_text_pdf(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((50, 72), text, fontsize=12)
    raw = doc.tobytes()
    doc.close()
    return raw


def _make_raster_image_with_text(
    lines: list[str],
    fmt: str = "PNG",
    size: tuple[int, int] = (720, 320),
    draw_chart: bool = False,
) -> bytes:
    im = Image.new("RGB", size, color=(255, 255, 255))
    draw = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("arial.ttf", 26)
    except Exception:
        font = ImageFont.load_default()

    y = 24
    for line in lines:
        draw.text((28, y), line, fill=(10, 10, 10), font=font)
        y += 40

    if draw_chart:
        # Draw simple labeled bar chart
        draw.rectangle([60, 200, 130, 280], fill=(37, 99, 235))
        draw.rectangle([180, 150, 250, 280], fill=(16, 185, 129))
        draw.rectangle([300, 110, 370, 280], fill=(245, 158, 11))
        draw.line([40, 280, 440, 280], fill=(0, 0, 0), width=3)

    buf = io.BytesIO()
    im.save(buf, format=fmt)
    return buf.getvalue()


def _make_scanned_pdf(lines: list[str]) -> bytes:
    """Create a PDF containing ONLY a rasterized image page (zero selectable native text)."""
    png_bytes = _make_raster_image_with_text(lines, fmt="PNG", size=(820, 360))
    doc = pymupdf.open()
    page = doc.new_page(width=820, height=360)
    page.insert_image(pymupdf.Rect(0, 0, 820, 360), stream=png_bytes)
    raw = doc.tobytes()
    doc.close()
    return raw


def _make_wav_bytes() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(8000)
        wf.writeframes(struct.pack("<" + "h" * 800, *([0] * 800)))
    return buf.getvalue()


@pytest.fixture
def client_with_isolated_db(monkeypatch, tmp_path):
    db_file = tmp_path / "upload_test.db"
    monkeypatch.setattr(db_mod, "DB_PATH", db_file)
    db_mod.init_db(db_file)

    # Fresh unified vector store pointing to isolated DB
    store = ret_mod.LocalVectorStore()
    monkeypatch.setattr(ret_mod, "_VECTOR_STORE", store)
    import backend.executor.runner as runner_mod
    runner_mod.NODE_REGISTRY["retrieval"].store = store
    store.ensure_loaded()

    with TestClient(app) as client:
        yield client


def test_01_normal_text_pdf_and_qa(client_with_isolated_db):
    client = client_with_isolated_db
    pdf_bytes = _make_text_pdf([
        "NeuroRoute Q3 Performance Report\nTotal inference cost dropped by 64% to $0.0012 per query.\nRecommendation: Enable adaptive verification for high-risk medical workflows."
    ])
    # Deliberately send odd MIME type to verify backend does not reject valid PDF
    res = client.post(
        "/api/upload",
        data={"session_id": "sess-pdf1", "mode": "mock"},
        files={"file": ("q3_report.pdf", pdf_bytes, "application/octet-stream")},
    )
    assert res.status_code == 200, res.text
    info = res.json()
    assert info["file_type"] == "pdf"
    assert info["page_count"] == 1
    assert info["chunk_count"] >= 1
    assert "64%" in info["preview_text"]

    qa = client.post(
        "/api/route",
        json={"query": "What percentage did inference cost drop in the Q3 report?", "session_id": "sess-pdf1", "mode": "mock"},
    )
    assert qa.status_code == 200
    data = qa.json()
    assert "64%" in data["answer"]
    assert any(m["node_type"] == "retrieval" for m in data["node_metrics"])


def test_02_scanned_pdf_ocr_and_qa(client_with_isolated_db):
    client = client_with_isolated_db
    scanned_bytes = _make_scanned_pdf([
        "SCANNED CLINICAL MEMO 2026",
        "Patient Cohort Alpha: 412 participants",
        "Primary Finding: Dosage reduced by 25 mg daily",
    ])
    # Confirm native PyMuPDF text is empty before upload
    chk = pymupdf.open(stream=scanned_bytes, filetype="pdf")
    assert chk[0].get_text("text").strip() == ""
    chk.close()

    res = client.post(
        "/api/upload",
        data={"session_id": "sess-scan", "mode": "mock"},
        files={"file": ("scanned_memo.pdf", scanned_bytes, "application/pdf")},
    )
    assert res.status_code == 200, res.text
    info = res.json()
    assert info["ocr_pages"] == [1]
    assert "rapidocr" in info["extraction_method"]
    assert "412" in info["preview_text"]

    qa = client.post(
        "/api/route",
        json={"query": "How many participants were in Patient Cohort Alpha?", "session_id": "sess-scan", "mode": "mock"},
    )
    assert qa.status_code == 200
    assert "412" in qa.json()["answer"]


def test_03_multipage_pdf_preserves_pages_and_qa(client_with_isolated_db):
    client = client_with_isolated_db
    pdf_bytes = _make_text_pdf([
        "Page One: Project Helios solar efficiency reached 28.4 percent in lab trials.",
        "Page Two: Battery thermal loss decreased by 19 percent after phase-change cooling.",
        "Page Three: Final recommendation is deploying Helios arrays in arid zones.",
    ])
    res = client.post(
        "/api/upload",
        data={"session_id": "sess-multi", "mode": "mock"},
        files={"file": ("helios_multipage.pdf", pdf_bytes, "application/pdf")},
    )
    assert res.status_code == 200
    info = res.json()
    assert info["page_count"] == 3
    assert info["chunk_count"] >= 3

    qa = client.post(
        "/api/route",
        json={"query": "What did Page Two report about battery thermal loss?", "session_id": "sess-multi", "mode": "mock"},
    )
    assert qa.status_code == 200
    assert "19 percent" in qa.json()["answer"] or "Page 2" in str(qa.json()["node_metrics"])


def test_04_jpg_image_upload_and_qa(client_with_isolated_db):
    client = client_with_isolated_db
    jpg_bytes = _make_raster_image_with_text(["SERVER UPTIME 99.98%", "REGION US-EAST-1"], fmt="JPEG")
    res = client.post(
        "/api/upload",
        data={"session_id": "sess-jpg", "mode": "mock"},
        files={"file": ("status_board.jpg", jpg_bytes, "image/jpeg")},
    )
    assert res.status_code == 200, res.text
    info = res.json()
    assert info["file_type"] == "image"
    assert "99.98" in info["preview_text"]

    qa = client.post(
        "/api/route",
        json={"query": "What server uptime is shown in the uploaded image?", "session_id": "sess-jpg", "mode": "mock"},
    )
    assert qa.status_code == 200
    assert "99.98" in qa.json()["answer"]


def test_05_png_screenshot_ocr_and_qa(client_with_isolated_db):
    client = client_with_isolated_db
    png_bytes = _make_raster_image_with_text(
        ["INVOICE #88412", "TOTAL DUE: $1,450.00", "STATUS: APPROVED"],
        fmt="PNG",
    )
    res = client.post(
        "/api/upload",
        data={"session_id": "sess-png", "mode": "mock"},
        files={"file": ("invoice_screenshot.png", png_bytes, "image/png")},
    )
    assert res.status_code == 200
    info = res.json()
    assert "88412" in info["preview_text"]

    qa = client.post(
        "/api/route",
        json={"query": "Extract the invoice number and total due from this screenshot.", "session_id": "sess-png", "mode": "mock"},
    )
    assert qa.status_code == 200
    assert "88412" in qa.json()["answer"]


def test_06_webp_image_upload_and_qa(client_with_isolated_db):
    client = client_with_isolated_db
    webp_bytes = _make_raster_image_with_text(["QUARTERLY REVENUE $9.4M", "GROWTH +22%"], fmt="WEBP")
    res = client.post(
        "/api/upload",
        data={"session_id": "sess-webp", "mode": "mock"},
        files={"file": ("revenue_slide.webp", webp_bytes, "image/webp")},
    )
    assert res.status_code == 200
    assert "9.4M" in res.json()["preview_text"]

    qa = client.post(
        "/api/route",
        json={"query": "What quarterly revenue is shown in the slide?", "session_id": "sess-webp", "mode": "mock"},
    )
    assert qa.status_code == 200
    assert "9.4M" in qa.json()["answer"]


def test_07_chart_diagram_image_upload(client_with_isolated_db):
    client = client_with_isolated_db
    chart_bytes = _make_raster_image_with_text(
        ["LATENCY BENCHMARK CHART (ms)", "Tier1: 120ms   Tier2: 450ms   Tier3: 1300ms"],
        fmt="PNG",
        draw_chart=True,
    )
    res = client.post(
        "/api/upload",
        data={"session_id": "sess-chart", "mode": "mock"},
        files={"file": ("latency_chart.png", chart_bytes, "image/png")},
    )
    assert res.status_code == 200
    assert "120" in res.json()["preview_text"]

    qa = client.post(
        "/api/route",
        json={"query": "Explain the latency values in the benchmark chart.", "session_id": "sess-chart", "mode": "mock"},
    )
    assert qa.status_code == 200
    assert "120" in qa.json()["answer"]


def test_08_audio_upload_and_qa(client_with_isolated_db):
    client = client_with_isolated_db
    wav_bytes = _make_wav_bytes()
    res = client.post(
        "/api/upload",
        data={"session_id": "sess-audio", "mode": "mock"},
        files={"file": ("meeting_clip.wav", wav_bytes, "audio/wav")},
    )
    assert res.status_code == 200
    info = res.json()
    assert info["file_type"] == "audio"
    assert info["chunk_count"] >= 1

    qa = client.post(
        "/api/route",
        json={"query": "What audio file was uploaded?", "session_id": "sess-audio", "mode": "mock"},
    )
    assert qa.status_code == 200
    assert "meeting_clip.wav" in qa.json()["answer"]


def test_09_unsupported_file_rejected(client_with_isolated_db):
    client = client_with_isolated_db
    res = client.post(
        "/api/upload",
        data={"session_id": "sess-bad"},
        files={"file": ("payload.exe", b"MZ\x90\x00not-allowed", "application/octet-stream")},
    )
    assert res.status_code == 400
    assert "Unsupported file extension" in res.json()["detail"]

    # Path traversal rejected
    res_trav = client.post(
        "/api/upload",
        data={"session_id": "sess-bad"},
        files={"file": ("../../etc/passwd.pdf", b"%PDF-1.4 fake", "application/pdf")},
    )
    assert res_trav.status_code == 400


def test_10_corrupted_pdf_rejected(client_with_isolated_db):
    client = client_with_isolated_db
    res = client.post(
        "/api/upload",
        data={"session_id": "sess-corrupt"},
        files={"file": ("broken.pdf", b"%PDF-1.7\ncorrupted-truncated-bytes", "application/pdf")},
    )
    assert res.status_code == 400
    assert "Corrupted or unreadable PDF" in res.json()["detail"]
