"""Verify S3 key handling and duplicate-safe splits."""

import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from kfp import dsl

from ..component import multimodal_image_data_loader


class BotoCoreError(Exception):
    """Stand in for an SDK error."""


class ClientError(Exception):
    """Stand in for an S3 service error."""


class EndpointConnectionError(BotoCoreError):
    """Stand in for an unreachable S3 endpoint."""


class SSLError(BotoCoreError):
    """Stand in for an S3 TLS error."""


@pytest.fixture
def s3(monkeypatch):
    """Serve small PNGs and a manifest from a simulated S3 client."""
    image = pytest.importorskip("PIL.Image")
    files = {}
    lines = ["image_key,category"]
    for i in range(8):
        body = io.BytesIO()
        image.new("RGB", (8, 8), (i * 30, 0, 0)).save(body, format="PNG")
        files[f"products/images/{i}.png"] = body.getvalue()
        lines.append(f"images/{i}.png,{'bag' if i < 4 else 'shoe'}")
    files["products/images/copy.png"] = files["products/images/0.png"]
    files["products/train.csv"] = ("\n".join([*lines, "images/copy.png,bag"]) + "\n").encode()
    client = MagicMock()
    client.get_object.side_effect = lambda Bucket, Key: {"Body": io.BytesIO(files[Key])}
    monkeypatch.setitem(sys.modules, "boto3", SimpleNamespace(client=lambda *args, **kwargs: client))
    monkeypatch.setitem(
        sys.modules,
        "botocore.exceptions",
        SimpleNamespace(
            BotoCoreError=BotoCoreError,
            ClientError=ClientError,
            EndpointConnectionError=EndpointConnectionError,
            SSLError=SSLError,
        ),
    )
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "access")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret")
    monkeypatch.setenv("AWS_S3_ENDPOINT", "https://s3.example.invalid")
    return files, client


def run_loader(workspace, *, task_type="binary", **test_data):
    """Return the split path and public data quality document."""
    output = dsl.Artifact(uri=str(workspace / "quality.json"))
    status = dsl.Artifact(uri=str(workspace / "status"))
    split = multimodal_image_data_loader.python_func(
        "bucket",
        "products/train.csv",
        ["image_key"],
        "category",
        task_type,
        "image_prediction",
        str(workspace),
        output,
        status,
        **test_data,
    )
    return json.loads(Path(split).read_text()), json.loads(Path(output.path).read_text())


def test_splits_are_reproducible_and_deduplicate_image_content(tmp_path, s3):
    """Deduplicate copied bytes and keep each distinct image in one split."""
    staged, quality = run_loader(tmp_path / "first")
    second, _ = run_loader(tmp_path / "second")
    assert staged == second
    assert quality["manifest_rows"] == 9
    assert quality["distinct_images"] == 8
    assert quality["duplicate_rows"] == 1
    assert quality["split_sizes"] == {"train": 2, "tuning": 2, "selection": 2, "holdout": 2}
    all_paths = []
    for split in staged["splits"].values():
        assert {row["label"] for row in split} == {"bag", "shoe"}
        all_paths.extend(row["image"] for row in split)
    assert len(all_paths) == len(set(all_paths))
    assert "products/" not in json.dumps(quality)
    assert len(s3[1].get_object.call_args_list) == 20
    status = json.loads((tmp_path / "first/status/component_status.json").read_text())
    assert [(stage["id"], stage["status"]["state"]) for stage in status["stages"]] == [
        ("validate_manifest", "completed"),
        ("stage_images", "completed"),
        ("split_dataset", "completed"),
    ]


def test_regression_splits_numeric_targets_and_accepts_new_holdout_values(tmp_path, s3):
    """Keep finite floats through deterministic splits and allow unseen holdout targets."""
    files, _ = s3
    rows = [f"images/{i}.png,{i - 0.5}" for i in range(8)]
    files["products/train.csv"] = ("image_key,category\n" + "\n".join([*rows, "images/copy.png,-5e-1"])).encode()
    first, quality = run_loader(tmp_path / "first", task_type="regression")
    second, _ = run_loader(tmp_path / "second", task_type="regression")
    assert first == second
    assert quality["split_sizes"] == {"train": 5, "tuning": 1, "selection": 1, "holdout": 1}
    assert "distinct_images_per_class" not in quality
    all_rows = [row for split in first["splits"].values() for row in split]
    assert len({row["image"] for row in all_rows}) == 8
    assert all(isinstance(row["label"], float) for row in all_rows)
    assert {row["label"] for row in all_rows} == {i - 0.5 for i in range(8)}

    image = pytest.importorskip("PIL.Image")
    buffer = io.BytesIO()
    image.new("RGB", (8, 8), (0, 0, 255)).save(buffer, format="PNG")
    files["external/image.png"] = buffer.getvalue()
    files["external/test.csv"] = b"image_key,category\nimage.png,19.5\n"
    external, _ = run_loader(
        tmp_path / "external",
        task_type="regression",
        test_data_bucket_name="bucket",
        test_data_file_key="external/test.csv",
    )
    assert [row["label"] for row in external["splits"]["holdout"]] == [19.5]
    assert all(external["splits"][split] == first["splits"][split] for split in ("train", "tuning", "selection"))


@pytest.mark.parametrize("target", ["missing", "NaN", "-inf", ""])
def test_regression_rejects_invalid_targets_before_reading_images(tmp_path, s3, target):
    """Reject missing, nonnumeric, or nonfinite targets during manifest validation."""
    files, client = s3
    files["products/train.csv"] = f"image_key,category\nimages/0.png,{target}\n".encode()
    with pytest.raises(ValueError, match="finite numeric target"):
        run_loader(tmp_path, task_type="regression")
    client.get_object.assert_called_once_with(Bucket="bucket", Key="products/train.csv")


@pytest.mark.parametrize("overlap", [False, True])
def test_external_holdout_is_independent(tmp_path, s3, overlap):
    """Use the external manifest for holdout and reject byte-identical training images."""
    files, client = s3
    internal, _ = run_loader(tmp_path / "internal")
    image = pytest.importorskip("PIL.Image")
    files["external/test.csv"] = b"image_key,category\nimages/bag.png,bag\nimages/shoe.png,shoe\n"
    for label, color in (("bag", (0, 255, 0)), ("shoe", (0, 0, 255))):
        buffer = io.BytesIO()
        image.new("RGB", (8, 8), color).save(buffer, format="PNG")
        files[f"external/images/{label}.png"] = buffer.getvalue()
    if overlap:
        files["external/images/bag.png"] = files["products/images/0.png"]
    arguments = {"test_data_bucket_name": "external-bucket", "test_data_file_key": "external/test.csv"}
    if overlap:
        with pytest.raises(ValueError, match="also present in the training manifest"):
            run_loader(tmp_path / "overlap", **arguments)
        return

    external, quality = run_loader(tmp_path / "external", **arguments)
    for split in ("train", "tuning", "selection"):
        assert external["splits"][split] == internal["splits"][split]
    assert external["splits"]["holdout"] != internal["splits"]["holdout"]
    assert quality["external_test"]["distinct_images"] == 2
    assert {"Bucket": "external-bucket", "Key": "external/test.csv"} in [
        call.kwargs for call in client.get_object.call_args_list
    ]


def test_rejects_path_traversal_before_fetching_images(tmp_path, s3):
    """Reject relative traversal before requesting any image objects."""
    files, client = s3
    files["products/train.csv"] = b"image_key,category\n../hidden.png,bag\nimages/3.png,shoe\n"
    with pytest.raises(ValueError, match="requires a relative image key"):
        run_loader(tmp_path)
    client.get_object.assert_called_once_with(Bucket="bucket", Key="products/train.csv")


def test_reports_s3_status_without_logging_response_details(tmp_path, s3):
    """Give the user an actionable diagnosis without exposing S3 response details."""
    error = ClientError("private object path")
    error.response = {"ResponseMetadata": {"HTTPStatusCode": 403}}
    s3[1].get_object.side_effect = error
    with pytest.raises(ValueError, match=r"CSV manifest .*\(HTTP 403\).*read access") as result:
        run_loader(tmp_path)
    assert "private object path" not in str(result.value)
    assert result.value.__suppress_context__
    status = json.loads((tmp_path / "status/component_status.json").read_text())
    assert status["stages"][0]["status"]["state"] == "failed"


@pytest.mark.parametrize(("image", "error"), [(b"not an image", "readable JPEG or PNG"), (None, "conflicting label")])
def test_rejects_bad_images_and_conflicting_duplicates(tmp_path, s3, image, error):
    """Fail the run on unreadable images or inconsistent labels."""
    files, _ = s3
    if image is None:
        files["products/train.csv"] = files["products/train.csv"].replace(b"copy.png,bag", b"copy.png,shoe")
    else:
        files["products/images/0.png"] = image
    with pytest.raises(ValueError, match=error):
        run_loader(tmp_path)
