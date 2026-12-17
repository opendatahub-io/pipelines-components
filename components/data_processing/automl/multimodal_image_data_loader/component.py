"""Stage and split an S3 image prediction dataset."""

from kfp import dsl
from kfp_components.components.training.automl.shared import component_status as status_module
from kfp_components.components.training.automl.shared.user_test_data import (
    resolve_s3_env_credentials,
    validate_s3_env_credentials,
)

LOADER_BASE_IMAGE = "registry.access.redhat.com/ubi9/python-312:latest"


@dsl.component(
    base_image=LOADER_BASE_IMAGE,
    packages_to_install=["kfp==2.16.1", "boto3", "Pillow"],
    additional_funcs=[resolve_s3_env_credentials, validate_s3_env_credentials],
    embedded_artifact_path=status_module.__file__,
)
def multimodal_image_data_loader(
    bucket_name: str,
    file_key: str,
    image_columns: list[str],
    label_column: str,
    task_type: str,
    task_family: str,
    workspace_path: str,
    data_quality: dsl.Output[dsl.Artifact],
    component_status: dsl.Output[dsl.Artifact],
    test_data_bucket_name: str = "",
    test_data_file_key: str = "",
) -> str:
    """Validate an image manifest, stage images, and write four fixed dataset splits.

    Args:
        bucket_name: S3 bucket containing the manifest and images.
        file_key: CSV manifest object key. Image keys are relative to its directory.
        image_columns: One manifest column holding JPEG or PNG object keys.
        label_column: Manifest column holding the class label or numeric regression target.
        task_type: binary, multiclass, or regression.
        task_family: image_prediction.
        workspace_path: Run-scoped workspace shared with the trainer.
        data_quality: Aggregate validation and split information.
        component_status: Stage status for manifest validation, image staging, and dataset splitting.
        test_data_bucket_name: Optional bucket for an independent holdout manifest.
        test_data_file_key: Optional CSV holdout manifest key, paired with the test bucket.

    Returns:
        Path to the split manifest in the shared workspace.
    """
    import csv
    import hashlib
    import io
    import json
    import logging
    import math
    import os
    from collections import Counter, defaultdict
    from contextlib import closing
    from pathlib import Path
    from random import Random

    import boto3
    from botocore.exceptions import BotoCoreError, ClientError, EndpointConnectionError, SSLError
    from PIL import Image

    if "__KFP_EMBEDDED_ASSET_DIR" in globals():
        from component_status import ComponentStatusTracker
    else:
        from kfp_components.components.training.automl.shared.component_status import ComponentStatusTracker

    logging.basicConfig()
    logging.getLogger(ComponentStatusTracker.__module__).setLevel(logging.INFO)
    with ComponentStatusTracker(component_status.path, "multimodal_image_data_loader") as status:
        status.set_metadata(display_name="Load image dataset")
        with status.stage("validate_manifest"):
            if task_family != "image_prediction" or task_type not in {"binary", "multiclass", "regression"}:
                raise ValueError("Use image_prediction with task_type binary, multiclass, or regression.")
            is_regression = task_type == "regression"
            if len(image_columns) != 1 or not image_columns[0].strip() or image_columns[0] == label_column:
                raise ValueError("Declare one image column distinct from the label column.")
            image_column = image_columns[0]
            if not bucket_name.strip() or not label_column.strip() or not workspace_path:
                raise ValueError("The S3 bucket, label column, and run workspace are required.")

            def relative_key(value):
                return (
                    bool(value)
                    and all(segment not in {"", ".", ".."} for segment in value.split("/"))
                    and not any(char in value for char in "\\:?#")
                    and not any(ord(char) < 32 for char in value)
                )

            test_bucket = test_data_bucket_name.strip()
            test_key = test_data_file_key.strip()
            if bool(test_bucket) != bool(test_key):
                raise ValueError("Provide both the test data bucket and CSV manifest key.")
            if test_key and (not relative_key(test_key) or not test_key.lower().endswith(".csv")):
                raise ValueError("Provide a relative S3 object key for the test CSV manifest.")

            if not relative_key(file_key) or not file_key.lower().endswith(".csv"):
                raise ValueError("Provide a relative S3 object key for a CSV manifest.")

            mib = 1024**2
            seed = 42
            data_dir = Path(workspace_path) / "automl-image-data"
            image_dir = data_dir / "images"
            image_dir.mkdir(parents=True, exist_ok=True)
            credentials = resolve_s3_env_credentials()
            validate_s3_env_credentials(credentials)
            client = boto3.client(
                "s3",
                endpoint_url=credentials["endpoint_url"],
                region_name=credentials["region_name"],
                aws_access_key_id=credentials["access_key"],
                aws_secret_access_key=credentials["secret_key"],
                verify=os.getenv("SSL_CERT_FILE") or os.getenv("AWS_CA_BUNDLE") or True,
            )

            def read_object(bucket, key, limit, description):
                try:
                    with closing(client.get_object(Bucket=bucket, Key=key)["Body"]) as body:
                        data = body.read(limit + 1)
                except ClientError as error:
                    status = error.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
                    detail = {
                        301: "Check the S3 endpoint and bucket region.",
                        400: "Check the S3 endpoint, bucket region, and request credentials.",
                        401: "Check the credentials in the training data Connection.",
                        403: "Check whether the object exists and the Connection credentials have read access.",
                        404: "Check the bucket name and object key.",
                    }.get(status, "Check the S3 service status and Connection settings.")
                    status_label = f" (HTTP {status})" if isinstance(status, int) else ""
                    raise ValueError(
                        f"Could not read {description} from the configured S3 bucket{status_label}. {detail}"
                    ) from None
                except SSLError:
                    raise ValueError(f"Could not read {description}. Check TLS trust for the S3 endpoint.") from None
                except EndpointConnectionError:
                    raise ValueError(
                        f"Could not read {description}. Check the S3 endpoint and network access."
                    ) from None
                except BotoCoreError:
                    raise ValueError(
                        f"Could not read {description} from the configured S3 bucket. Check the S3 Connection."
                    ) from None
                if len(data) > limit:
                    raise ValueError(f"{description} exceeds the prototype size limit.")
                return data

            def read_manifest(bucket, key, dataset=""):
                manifest = read_object(bucket, key, 16 * mib, f"the {dataset}CSV manifest")
                try:
                    reader = csv.DictReader(io.StringIO(manifest.decode("utf-8-sig"), newline=""), strict=True)
                    columns = reader.fieldnames or []
                    if len(columns) != len(set(columns)) or not {image_column, label_column}.issubset(columns):
                        raise ValueError("The CSV must have unique headers and include the image and label columns.")
                    rows = []
                    for row_number, row in enumerate(reader, start=2):
                        if row_number > 10_001:
                            raise ValueError("The prototype accepts at most 10,000 manifest rows.")
                        key, label = row[image_column], row[label_column]
                        if not isinstance(key, str) or not relative_key(key) or None in row:
                            raise ValueError(f"CSV row {row_number} requires a relative image key and a label.")
                        label = (label or "").strip()
                        if is_regression:
                            try:
                                label = float(label)
                            except ValueError:
                                raise ValueError(f"CSV row {row_number} requires a finite numeric target.") from None
                            if not math.isfinite(label):
                                raise ValueError(f"CSV row {row_number} requires a finite numeric target.")
                        elif not label:
                            raise ValueError(f"CSV row {row_number} requires a class label.")
                        rows.append((key, label))
                except (UnicodeError, csv.Error):
                    raise ValueError("The manifest must be a well-formed UTF-8 CSV.") from None
                return manifest, rows

            manifest, rows = read_manifest(bucket_name, file_key)
            if is_regression and not rows:
                raise ValueError("The training manifest must contain at least one row.")
            train_labels = {label for _, label in rows}
            class_count = len(train_labels)
            if (task_type == "binary" and class_count != 2) or (task_type == "multiclass" and class_count < 3):
                raise ValueError("Binary requires two classes. Multiclass requires at least three.")
            if test_key:
                external_manifest, test_rows = read_manifest(test_bucket, test_key, "test ")
                if not test_rows:
                    raise ValueError("The test manifest must contain at least one row.")
                if not is_regression and {label for _, label in test_rows} != train_labels:
                    raise ValueError(
                        "The test manifest must contain exactly the same classes as the training manifest."
                    )

        staged_bytes = 0

        def stage_images(bucket, manifest_key, rows, training_digests=None):
            nonlocal staged_bytes
            prefix = manifest_key.rpartition("/")[0]
            by_image = {}
            by_digest = {}
            groups = defaultdict(list)
            formats = Counter()
            for ordinal, (key, label) in enumerate(rows, start=2):
                if key not in by_image:
                    object_key = f"{prefix}/{key}" if prefix else key
                    data = read_object(bucket, object_key, 8 * mib, f"the image for CSV row {ordinal}")
                    digest = hashlib.sha256(data).hexdigest()
                    if training_digests is not None and digest in training_digests:
                        raise ValueError(
                            f"Test CSV row {ordinal} contains an image also present in the training manifest."
                        )
                    if digest not in by_digest:
                        try:
                            with Image.open(io.BytesIO(data), formats=["JPEG", "PNG"]) as image:
                                if image.width * image.height > 16_000_000 or getattr(image, "n_frames", 1) != 1:
                                    raise ValueError("Image dimensions or frame count exceed the limit.")
                                image.load()
                                image_format = image.format
                        except (OSError, ValueError, Image.DecompressionBombError):
                            raise ValueError(
                                f"CSV row {ordinal} must reference a readable JPEG or PNG within limits."
                            ) from None
                        staged_bytes += len(data)
                        if staged_bytes > 4096 * mib:
                            raise ValueError("Staged images exceed the 4 GiB workspace budget.")
                        suffix = "jpg" if image_format == "JPEG" else "png"
                        relative_path = f"images/{digest}.{suffix}"
                        (data_dir / relative_path).write_bytes(data)
                        by_digest[digest] = (relative_path, label)
                        if not is_regression:
                            groups[label].append(digest)
                        formats[image_format] += 1
                    by_image[key] = digest
                if by_digest[by_image[key]][1] != label:
                    raise ValueError(f"CSV row {ordinal} assigns a conflicting label to a duplicate image.")

            return by_digest, groups, formats

        with status.stage("stage_images"):
            by_digest, groups, formats = stage_images(bucket_name, file_key, rows)
            train_bytes = staged_bytes
            test_summary = None
            if test_key:
                test_images, _, test_formats = stage_images(test_bucket, test_key, test_rows, by_digest)
                test_summary = {
                    "manifest_sha256": hashlib.sha256(external_manifest).hexdigest(),
                    "manifest_rows": len(test_rows),
                    "distinct_images": len(test_images),
                    "duplicate_rows": len(test_rows) - len(test_images),
                    "image_formats": dict(test_formats),
                    "staged_image_bytes": staged_bytes - train_bytes,
                }

        with status.stage("split_dataset"):
            split_rows = {"train": [], "tuning": [], "selection": [], "holdout": []}
            rng = Random(seed)
            if is_regression and len(by_digest) < 5:
                raise ValueError("Regression needs at least five distinct images for the four splits.")
            split_groups = [list(by_digest)] if is_regression else [digests for _, digests in sorted(groups.items())]
            for digests in split_groups:
                if len(digests) < 4:
                    raise ValueError("Each class needs at least four distinct images for the four splits.")
                digests.sort()
                rng.shuffle(digests)
                holdout_count = max(1, int(len(digests) * 0.15))
                selections = (
                    digests[3 * holdout_count :],
                    digests[2 * holdout_count : 3 * holdout_count],
                    digests[holdout_count : 2 * holdout_count],
                    digests[:holdout_count],
                )
                for name, selection in zip(split_rows, selections, strict=True):
                    split_rows[name].extend(
                        {"image": by_digest[digest][0], "label": by_digest[digest][1]} for digest in selection
                    )
            if test_summary is not None:
                split_rows["holdout"] = [{"image": image, "label": label} for image, label in test_images.values()]
            for split in split_rows.values():
                rng.shuffle(split)

            quality = {
                "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
                "seed": seed,
                "manifest_rows": len(rows),
                "distinct_images": len(by_digest),
                "duplicate_rows": len(rows) - len(by_digest),
                "image_formats": dict(formats),
                "staged_image_bytes": train_bytes,
                "split_sizes": {name: len(split) for name, split in split_rows.items()},
            }
            if not is_regression:
                quality["distinct_images_per_class"] = sorted(map(len, groups.values()))
            if test_summary is not None:
                quality["external_test"] = test_summary
            split_path = data_dir / "splits.json"
            split_path.write_text(
                json.dumps(
                    {
                        "splits": split_rows,
                        "data_quality": quality,
                        "task_type": task_type,
                        "label_column": label_column,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            quality_path = Path(data_quality.path)
            quality_path.parent.mkdir(parents=True, exist_ok=True)
            quality_path.write_text(json.dumps(quality, indent=2) + "\n", encoding="utf-8")
            return str(split_path)
