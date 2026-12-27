import os
import torch
import pytest
from app.utils.security import validate_image_magic_bytes
from app.services.inference import predict, predict_batch_tensors, find_model_weights_path, is_model_loaded


def test_health_endpoint(client):
    """1. Test GET /health returns 200 and valid JSON status."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert data["status"] == "operational"
    assert "model_loaded" in data
    assert isinstance(data["model_loaded"], bool)
    assert "models" in data
    assert isinstance(data["models"], dict)


def test_predict_valid_jpeg(client, valid_jpeg_bytes):
    """2. Test POST /api/v1/predict with valid JPEG returns 200 and expected fields."""
    response = client.post(
        "/api/v1/predict",
        files={"image": ("sample.jpg", valid_jpeg_bytes, "image/jpeg")}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["label"] in ["AI Generated", "Real"]
    assert isinstance(data["confidence"], float)
    assert 0.0 <= data["confidence"] <= 1.0
    assert isinstance(data["inference_time_ms"], float)
    assert data["inference_time_ms"] >= 0.0
    assert data["model_used"] == "efficientnet"
    assert data["model_display_name"] == "EfficientNet-B0"


def test_predict_valid_png(client, valid_png_bytes):
    """3. Test POST /api/v1/predict with valid PNG returns 200."""
    response = client.post(
        "/api/v1/predict",
        files={"image": ("sample.png", valid_png_bytes, "image/png")}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["label"] in ["AI Generated", "Real"]
    assert 0.0 <= data["confidence"] <= 1.0
    assert data["model_used"] == "efficientnet"
    assert data["model_display_name"] == "EfficientNet-B0"


def test_predict_rejects_non_image(client, invalid_txt_bytes):
    """4. Test POST with a text file disguised as .jpg returns 415 or 422."""
    response = client.post(
        "/api/v1/predict",
        files={"image": ("disguised.jpg", invalid_txt_bytes, "image/jpeg")}
    )
    assert response.status_code in [415, 422]


def test_predict_rejects_oversized_file(client, oversized_file_bytes):
    """5. Test POST with a file larger than 10MB returns HTTP 413."""
    response = client.post(
        "/api/v1/predict",
        files={"image": ("large.jpg", oversized_file_bytes, "image/jpeg")}
    )
    assert response.status_code == 413


def test_predict_rejects_corrupted_image(client, corrupted_image_bytes):
    """6. Test POST with corrupted image bytes returns HTTP 415 or 422."""
    response = client.post(
        "/api/v1/predict",
        files={"image": ("corrupt.jpg", corrupted_image_bytes, "image/jpeg")}
    )
    assert response.status_code in [415, 422]


def test_magic_bytes_validation(valid_jpeg_bytes, valid_png_bytes, valid_webp_bytes, invalid_txt_bytes):
    """7. Unit test for validate_image_magic_bytes() function."""
    assert validate_image_magic_bytes(valid_jpeg_bytes) is True
    assert validate_image_magic_bytes(valid_png_bytes) is True
    assert validate_image_magic_bytes(valid_webp_bytes) is True
    assert validate_image_magic_bytes(invalid_txt_bytes) is False
    assert validate_image_magic_bytes(b"Short") is False


def test_inference_service_output_shape(valid_jpeg_bytes):
    """8. Unit test for inference.predict() return dict shape and value types."""
    res = predict(valid_jpeg_bytes)
    assert isinstance(res, dict)
    assert "label" in res and res["label"] in ["AI Generated", "Real"]
    assert "confidence" in res and isinstance(res["confidence"], float)
    assert 0.0 <= res["confidence"] <= 1.0
    assert "inference_time_ms" in res and isinstance(res["inference_time_ms"], float)
    assert "model_used" in res and res["model_used"] == "efficientnet"
    assert "model_display_name" in res and res["model_display_name"] == "EfficientNet-B0"


def test_get_models_endpoint(client):
    """9. Test GET /api/v1/models returns metadata for both available models."""
    response = client.get("/api/v1/models")
    assert response.status_code == 200
    models = response.json()
    assert isinstance(models, list)
    assert len(models) == 2

    model_ids = {m["id"]: m for m in models}
    assert "efficientnet" in model_ids
    assert "forensicnet" in model_ids

    import json
    from pathlib import Path
    ml_dir = Path(__file__).resolve().parent.parent / "ml"
    eff_json = json.loads((ml_dir / "evaluation_results_v2data.json").read_text(encoding="utf-8"))
    fn_json = json.loads((ml_dir / "evaluation_results_forensicnet_v2data.json").read_text(encoding="utf-8"))

    eff = model_ids["efficientnet"]
    assert eff["display_name"] == "EfficientNet-B0"
    assert eff["test_accuracy"] == eff_json["overall_accuracy"]
    assert eff["auc_roc"] == eff_json["auc_roc_score"]
    assert eff["params"] == "4.66M"
    assert eff["avg_inference_ms_gpu"] == eff_json["inference_speed_ms"]["gpu_per_image"]
    assert eff["available"] is True

    fn = model_ids["forensicnet"]
    assert fn["display_name"] == "ForensicNet"
    assert fn["test_accuracy"] == fn_json["overall_accuracy"]
    assert fn["auc_roc"] == fn_json["auc_roc_score"]
    assert fn["params"] == "1.05M"
    assert fn["avg_inference_ms_gpu"] == fn_json["inference_speed_ms"]["gpu_per_image"]
    assert fn["available"] is True

    # Confirm default production paths resolve to _v2data weights
    assert find_model_weights_path("efficientnet").endswith("best_efficientnet_b0_v2data.pth")
    assert find_model_weights_path("forensicnet").endswith("best_forensicnet_v2data.pth")


def test_predict_with_efficientnet_model(client, valid_jpeg_bytes):
    """10. Test POST /api/v1/predict with explicit model='efficientnet'."""
    response = client.post(
        "/api/v1/predict",
        data={"model": "efficientnet"},
        files={"image": ("sample.jpg", valid_jpeg_bytes, "image/jpeg")}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["model_used"] == "efficientnet"
    assert data["model_display_name"] == "EfficientNet-B0"
    assert data["label"] in ["AI Generated", "Real"]


def test_predict_with_forensicnet_model(client, valid_jpeg_bytes):
    """11. Test POST /api/v1/predict with explicit model='forensicnet'."""
    response = client.post(
        "/api/v1/predict",
        data={"model": "forensicnet"},
        files={"image": ("sample.jpg", valid_jpeg_bytes, "image/jpeg")}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["model_used"] == "forensicnet"
    assert data["model_display_name"] == "ForensicNet"
    assert data["label"] in ["AI Generated", "Real"]


def test_predict_with_invalid_model(client, valid_jpeg_bytes):
    """12. Test POST /api/v1/predict with an invalid model name returns HTTP 400."""
    response = client.post(
        "/api/v1/predict",
        data={"model": "invalid_supernet_3000"},
        files={"image": ("sample.jpg", valid_jpeg_bytes, "image/jpeg")}
    )
    assert response.status_code == 400
    data = response.json()
    assert "Invalid model specified" in data["detail"]
    assert "efficientnet" in data["detail"]
    assert "forensicnet" in data["detail"]


def test_predict_batch_valid(client, valid_jpeg_bytes, valid_png_bytes, valid_webp_bytes):
    """13. Test POST /api/v1/predict/batch with a valid batch of 3 images."""
    files = [
        ("images", ("image1.jpg", valid_jpeg_bytes, "image/jpeg")),
        ("images", ("image2.png", valid_png_bytes, "image/png")),
        ("images", ("image3.webp", valid_webp_bytes, "image/webp")),
    ]
    response = client.post("/api/v1/predict/batch", files=files)
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    assert len(data) == 3

    assert data[0]["filename"] == "image1.jpg"
    assert data[0]["success"] is True
    assert data[0]["label"] in ["AI Generated", "Real"]
    assert data[0]["model_used"] == "efficientnet"
    assert data[0]["model_display_name"] == "EfficientNet-B0"

    assert data[1]["filename"] == "image2.png"
    assert data[1]["success"] is True
    assert data[1]["label"] in ["AI Generated", "Real"]

    assert data[2]["filename"] == "image3.webp"
    assert data[2]["success"] is True
    assert data[2]["label"] in ["AI Generated", "Real"]


def test_predict_batch_with_forensicnet(client, valid_jpeg_bytes, valid_png_bytes):
    """14. Test POST /api/v1/predict/batch with model='forensicnet'."""
    files = [
        ("images", ("image1.jpg", valid_jpeg_bytes, "image/jpeg")),
        ("images", ("image2.png", valid_png_bytes, "image/png")),
    ]
    response = client.post(
        "/api/v1/predict/batch",
        data={"model": "forensicnet"},
        files=files
    )
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    assert len(data) == 2
    assert data[0]["model_used"] == "forensicnet"
    assert data[0]["model_display_name"] == "ForensicNet"
    assert data[1]["model_used"] == "forensicnet"
    assert data[1]["model_display_name"] == "ForensicNet"


def test_predict_batch_exceeds_max(client, valid_jpeg_bytes):
    """15. Test POST /api/v1/predict/batch with 11 images returns HTTP 400."""
    files = [
        ("images", (f"image{i}.jpg", valid_jpeg_bytes, "image/jpeg"))
        for i in range(11)
    ]
    response = client.post("/api/v1/predict/batch", files=files)
    assert response.status_code == 400
    data = response.json()
    assert data["detail"] == "Maximum 10 images per batch request."


def test_predict_batch_partial_success(client, valid_jpeg_bytes, corrupted_image_bytes, valid_png_bytes):
    """16. Test POST /api/v1/predict/batch with one corrupted image returns partial success."""
    files = [
        ("images", ("valid1.jpg", valid_jpeg_bytes, "image/jpeg")),
        ("images", ("corrupted.jpg", corrupted_image_bytes, "image/jpeg")),
        ("images", ("valid2.png", valid_png_bytes, "image/png")),
    ]
    response = client.post("/api/v1/predict/batch", files=files)
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    assert len(data) == 3

    assert data[0]["filename"] == "valid1.jpg"
    assert data[0]["success"] is True
    assert data[0]["label"] in ["AI Generated", "Real"]

    assert data[1]["filename"] == "corrupted.jpg"
    assert data[1]["success"] is False
    assert "error" in data[1]
    assert data[1]["error"] is not None

    assert data[2]["filename"] == "valid2.png"
    assert data[2]["success"] is True
    assert data[2]["label"] in ["AI Generated", "Real"]


def test_unavailable_model_returns_503(client, valid_jpeg_bytes):
    """17. Test requesting an unavailable model returns HTTP 503."""
    from app.services import inference
    orig_model = inference._models["forensicnet"]
    orig_status = inference._model_statuses["forensicnet"]
    try:
        inference._models["forensicnet"] = None
        inference._model_statuses["forensicnet"] = False

        response = client.post(
            "/api/v1/predict",
            data={"model": "forensicnet"},
            files={"image": ("sample.jpg", valid_jpeg_bytes, "image/jpeg")}
        )
        assert response.status_code == 503
        data = response.json()
        assert "Model 'forensicnet' is not loaded or unavailable." in data["detail"]

        models_resp = client.get("/api/v1/models")
        assert models_resp.status_code == 200
        models_data = {m["id"]: m for m in models_resp.json()}
        assert models_data["forensicnet"]["available"] is False
        assert models_data["efficientnet"]["available"] is True

    finally:
        inference._models["forensicnet"] = orig_model
        inference._model_statuses["forensicnet"] = orig_status


def test_security_headers_include_hsts(client):
    """18. Test security headers include HSTS, nosniff, and DENY."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.headers.get("Strict-Transport-Security") == "max-age=31536000; includeSubDomains"
    assert response.headers.get("X-Content-Type-Options") == "nosniff"
    assert response.headers.get("X-Frame-Options") == "DENY"


def test_rate_limiter_uses_forwarded_for(client, valid_jpeg_bytes):
    """19. Test rate limiter distinguishes clients by X-Forwarded-For header."""
    for i in range(5):
        resp = client.post(
            "/api/v1/predict",
            headers={"X-Forwarded-For": f"198.51.100.{i}"},
            files={"image": ("sample.jpg", valid_jpeg_bytes, "image/jpeg")}
        )
        assert resp.status_code == 200


def test_batched_tensor_forward_pass():
    """20. Test predict_batch_tensors with stacked tensors runs in a single forward pass."""
    dummy_tensors = [torch.zeros(1, 3, 224, 224) for _ in range(4)]
    
    # Test EfficientNet batched forward pass
    eff_results = predict_batch_tensors(dummy_tensors, model_id="efficientnet")
    assert len(eff_results) == 4
    for item in eff_results:
        assert item["label"] in ["AI Generated", "Real"]
        assert item["model_used"] == "efficientnet"
        assert item["model_display_name"] == "EfficientNet-B0"
        assert item["inference_time_ms"] >= 0.0

    # Test ForensicNet batched forward pass
    fn_results = predict_batch_tensors(dummy_tensors, model_id="forensicnet")
    assert len(fn_results) == 4
    for item in fn_results:
        assert item["label"] in ["AI Generated", "Real"]
        assert item["model_used"] == "forensicnet"
        assert item["model_display_name"] == "ForensicNet"
        assert item["inference_time_ms"] >= 0.0


def test_find_model_weights_path_env_override(tmp_path, monkeypatch):
    """21. Test MODEL_WEIGHTS_PATH env var override correctly finds weight file."""
    fake_weight_file = tmp_path / "custom_effnet.pth"
    fake_weight_file.write_text("fake_weights")

    monkeypatch.setenv("MODEL_WEIGHTS_PATH", str(fake_weight_file))
    found = find_model_weights_path("efficientnet")
    assert found == str(fake_weight_file)


def test_missing_or_corrupt_weights_mark_model_unavailable(client, valid_jpeg_bytes, tmp_path, monkeypatch):
    """23. Test missing or corrupt weights mark the model unavailable instead of serving random weights."""
    from app.services import inference

    orig_models = dict(inference._models)
    orig_statuses = dict(inference._model_statuses)
    orig_params = dict(inference._model_params)
    try:
        # Case A: Missing weights file
        inference._models["forensicnet"] = None
        inference._model_statuses["forensicnet"] = False
        inference._model_params["forensicnet"] = None
        monkeypatch.setattr(
            inference,
            "find_model_weights_path",
            lambda model_id="efficientnet": None if model_id == "forensicnet" else orig_models.get(model_id) and str(tmp_path / "unused"),
        )
        statuses = inference.initialize_models()
        assert statuses["forensicnet"] is False
        assert inference._models["forensicnet"] is None
        assert inference.is_model_loaded("forensicnet") is False

        resp = client.post(
            "/api/v1/predict",
            data={"model": "forensicnet"},
            files={"image": ("sample.jpg", valid_jpeg_bytes, "image/jpeg")},
        )
        assert resp.status_code == 503

        # Case B: Corrupt weights file
        bad_file = tmp_path / "corrupt_forensicnet.pth"
        bad_file.write_bytes(b"not a valid torch checkpoint")
        inference._models["forensicnet"] = None
        inference._model_statuses["forensicnet"] = False
        monkeypatch.setattr(
            inference,
            "find_model_weights_path",
            lambda model_id="efficientnet": str(bad_file) if model_id == "forensicnet" else None,
        )
        statuses = inference.initialize_models()
        assert statuses["forensicnet"] is False
        assert inference._models["forensicnet"] is None
        assert inference.is_model_loaded("forensicnet") is False
    finally:
        inference._models.clear()
        inference._models.update(orig_models)
        inference._model_statuses.clear()
        inference._model_statuses.update(orig_statuses)
        inference._model_params.clear()
        inference._model_params.update(orig_params)


def test_shared_preprocessing_per_model_transforms():
    """24. Test shared preprocessing applies Resize(256) for EfficientNet and Resize(240) for ForensicNet."""
    from ml.preprocessing import get_eval_transform

    eff_tf = get_eval_transform("efficientnet")
    fn_tf = get_eval_transform("forensicnet")

    assert eff_tf.transforms[0].size == 256
    assert eff_tf.transforms[1].size == (224, 224)
    assert fn_tf.transforms[0].size == 240
    assert fn_tf.transforms[1].size == (224, 224)


def test_static_asset_cache_control_headers(client):
    """22. Test static assets have proper Cache-Control headers."""
    # Test index.html / SPA route has no-cache
    resp_spa = client.get("/")
    if resp_spa.status_code == 200:
        assert "no-cache" in resp_spa.headers.get("Cache-Control", "")
    
    # Test hashed JS asset has immutable caching
    assets_dir = os.path.join(os.path.dirname(__file__), "..", "..", "frontend", "dist", "assets")
    if os.path.exists(assets_dir):
        files = os.listdir(assets_dir)
        if files:
            asset_file = files[0]
            resp_asset = client.get(f"/assets/{asset_file}")
            if resp_asset.status_code == 200:
                assert "max-age=31536000" in resp_asset.headers.get("Cache-Control", "")
                assert "immutable" in resp_asset.headers.get("Cache-Control", "")


def _make_solid_jpeg_bytes(width: int, height: int, quality: int = 50) -> bytes:
    """Creates a compact solid-color JPEG of exact pixel dimensions (<10 MB even at 41+ MP)."""
    import io
    from PIL import Image
    buf = io.BytesIO()
    img = Image.new("RGB", (width, height), (120, 140, 160))
    img.save(buf, format="JPEG", quality=quality)
    img.close()
    return buf.getvalue()


def test_predict_rejects_over_40mp_before_decoding(client, monkeypatch):
    """25. Single predict rejects >40 MP images with HTTP 413 before decoding pixel data."""
    from PIL import Image
    from app.routes import predict as predict_route

    over_40mp_bytes = _make_solid_jpeg_bytes(6400, 6401)  # 40,966,400 px
    assert len(over_40mp_bytes) < 10 * 1024 * 1024

    decode_calls = []

    def fail_if_called(*args, **kwargs):
        decode_calls.append("called")
        raise AssertionError("Pixel decoding must not run for images exceeding 40 megapixels")

    monkeypatch.setattr(Image.Image, "load", fail_if_called)
    monkeypatch.setattr(Image.Image, "convert", fail_if_called)
    monkeypatch.setattr(predict_route, "predict", fail_if_called)

    response = client.post(
        "/api/v1/predict",
        files={"image": ("huge.jpg", over_40mp_bytes, "image/jpeg")},
    )
    assert response.status_code == 413
    detail = response.json()["detail"]
    assert "40 megapixels" in detail
    assert "6400x6401" in detail
    assert decode_calls == []


def test_predict_batch_rejects_over_40mp_partial_success(client, valid_jpeg_bytes, valid_png_bytes, monkeypatch):
    """26. Batch predict rejects >40 MP images before decoding while valid items still succeed."""
    from app.routes import predict as predict_route

    over_40mp_bytes = _make_solid_jpeg_bytes(6400, 6401)
    orig_preprocess = predict_route.preprocess_image_bytes
    seen_sizes = []

    def spy_preprocess(image_bytes, model_id="efficientnet"):
        seen_sizes.append(len(image_bytes))
        return orig_preprocess(image_bytes, model_id=model_id)

    monkeypatch.setattr(predict_route, "preprocess_image_bytes", spy_preprocess)

    files = [
        ("images", ("valid1.jpg", valid_jpeg_bytes, "image/jpeg")),
        ("images", ("huge.jpg", over_40mp_bytes, "image/jpeg")),
        ("images", ("valid2.png", valid_png_bytes, "image/png")),
    ]
    response = client.post(
        "/api/v1/predict/batch",
        headers={"X-Forwarded-For": "198.51.100.201"},
        files=files,
    )
    assert response.status_code == 200
    data = response.json()
    assert len(data) == 3

    assert data[0]["success"] is True
    assert data[1]["success"] is False
    assert "40 megapixels" in data[1]["error"]
    assert "6400x6401" in data[1]["error"]
    assert data[2]["success"] is True

    # Only the two valid images were decoded; the >40 MP image was skipped before decoding
    assert seen_sizes == [len(valid_jpeg_bytes), len(valid_png_bytes)]


def test_predict_rejects_decompression_bomb_header(client, valid_jpeg_bytes, monkeypatch):
    """27. Pillow DecompressionBombError maps to HTTP 413 with the 40 MP error message."""
    from PIL import Image

    def raise_bomb(*args, **kwargs):
        raise Image.DecompressionBombError("Image size exceeds limit")

    monkeypatch.setattr(Image, "open", raise_bomb)

    response = client.post(
        "/api/v1/predict",
        files={"image": ("bomb.jpg", valid_jpeg_bytes, "image/jpeg")},
    )
    assert response.status_code == 413
    assert "40 megapixels" in response.json()["detail"]


def test_pixel_limit_boundary(valid_jpeg_bytes, monkeypatch):
    """28. Boundary check: 40,000,000 px passes; 40,008,000 px raises HTTP 413."""
    from fastapi import HTTPException
    from PIL import Image
    from app.routes.predict import validate_file_binary_integrity

    class _FakeHeaderImage:
        def __init__(self, size):
            self.size = size
            self.verified = False

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def verify(self):
            self.verified = True

    monkeypatch.setattr(Image, "open", lambda *a, **kw: _FakeHeaderImage((8000, 5000)))
    validate_file_binary_integrity(valid_jpeg_bytes)  # exactly 40,000,000 px -> OK

    monkeypatch.setattr(Image, "open", lambda *a, **kw: _FakeHeaderImage((8000, 5001)))
    with pytest.raises(HTTPException) as exc_info:
        validate_file_binary_integrity(valid_jpeg_bytes)
    assert exc_info.value.status_code == 413
    assert "40 megapixels" in exc_info.value.detail


def test_predict_batch_decodes_one_at_a_time(client, valid_jpeg_bytes, valid_png_bytes, valid_webp_bytes, monkeypatch):
    """29. Batch endpoint decodes images strictly sequentially and closes each UploadFile after use."""
    from starlette.datastructures import UploadFile
    from app.routes import predict as predict_route

    events = []
    orig_preprocess = predict_route.preprocess_image_bytes
    orig_close = UploadFile.close

    def spy_preprocess(image_bytes, model_id="efficientnet"):
        events.append(("decode", len(image_bytes)))
        return orig_preprocess(image_bytes, model_id=model_id)

    async def spy_close(self):
        events.append(("close", self.filename))
        return await orig_close(self)

    monkeypatch.setattr(predict_route, "preprocess_image_bytes", spy_preprocess)
    monkeypatch.setattr(UploadFile, "close", spy_close)

    files = [
        ("images", ("a.jpg", valid_jpeg_bytes, "image/jpeg")),
        ("images", ("b.png", valid_png_bytes, "image/png")),
        ("images", ("c.webp", valid_webp_bytes, "image/webp")),
    ]
    response = client.post(
        "/api/v1/predict/batch",
        headers={"X-Forwarded-For": "198.51.100.202"},
        files=files,
    )
    assert response.status_code == 200
    assert all(item["success"] for item in response.json())

    # Each image's decode completes and its upload handle closes before the next decode starts
    # (Starlette may call close() again on form teardown after the handler returns.)
    assert events[:6] == [
        ("decode", len(valid_jpeg_bytes)),
        ("close", "a.jpg"),
        ("decode", len(valid_png_bytes)),
        ("close", "b.png"),
        ("decode", len(valid_webp_bytes)),
        ("close", "c.webp"),
    ]



