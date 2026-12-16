"""Unit tests for the timeseries_data_loader component.

S3 is mocked; pandas, typed Parquet files and the disk sampler run for real.
"""

import datetime
import io
import json
import os
import random
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import pandas as pd
import pytest
from kfp_components.components.training.automl.shared import timeseries_sampling as sampling
from kfp_components.components.training.automl.shared.run_status import (
    PIPELINE_TIMESERIES_TRAINING,
    validate_component_status_against_manifest,
)

from ..component import timeseries_data_loader

mocked_env_variables = {
    "AWS_ACCESS_KEY_ID": "test_key",
    "AWS_SECRET_ACCESS_KEY": "test_secret",
    "AWS_S3_ENDPOINT": "https://s3.example.local",
    "AWS_DEFAULT_REGION": "us-east-1",
}


class _MockSSLError(Exception):
    """Stand-in for botocore.exceptions.SSLError used in unit tests."""

    pass


@contextmanager
def _mock_boto3_module(get_object_return=None, get_object_side_effect=None):
    """Inject fake boto3/botocore so tests don't require real packages for SSLError handling."""
    mock_boto3 = mock.MagicMock()
    mock_s3 = mock.MagicMock()
    if get_object_side_effect is not None:
        mock_s3.get_object.side_effect = get_object_side_effect
    else:
        mock_s3.get_object.return_value = get_object_return or {"Body": io.BytesIO(b"")}
    mock_boto3.client.return_value = mock_s3

    mock_botocore = mock.MagicMock()
    mock_botocore_exceptions = mock.MagicMock()
    mock_botocore_exceptions.SSLError = _MockSSLError
    mock_botocore.exceptions = mock_botocore_exceptions

    with pytest.MonkeyPatch.context() as patcher:
        # Restore only these entries. Restoring the entire sys.modules mapping
        # unregisters newly imported pandas modules but leaves Arrow's C++ type
        # registry populated, breaking subsequent Parquet operations.
        for name, module in {
            "boto3": mock_boto3,
            "botocore": mock_botocore,
            "botocore.exceptions": mock_botocore_exceptions,
        }.items():
            patcher.setitem(sys.modules, name, module)
        yield mock_s3


@contextmanager
def _mock_boto3_and_pandas(get_object_return=None, get_object_side_effect=None):
    """Mock S3 while exercising real pandas and Parquet operations."""
    with _mock_boto3_module(
        get_object_return=get_object_return, get_object_side_effect=get_object_side_effect
    ) as mock_s3:
        yield mock_s3


def _make_test_artifact(tmp_path, name="sampled_test.parquet"):
    """Create a simple artifact-like object for sampled_test_dataset."""
    art = mock.MagicMock()
    art.path = str(tmp_path / name)
    art.uri = "/artifacts/test"
    return art


def _read_csv_rows(path):
    """Read actual Parquet and preserve the existing text-based assertions."""
    frame = pd.read_parquet(path)
    return [{key: str(value) for key, value in row.items()} for row in frame.to_dict(orient="records")]


MIN_VALID_RECORDS = 100


def _date_from_day_offset(day_offset):
    return (datetime.date(2024, 1, 1) + datetime.timedelta(days=day_offset)).isoformat()


def _timeseries_csv(n_rows=MIN_VALID_RECORDS):
    """Build deterministic timeseries CSV content with required columns."""
    lines = ["item_id,timestamp,target,feature"]
    for i in range(n_rows):
        day = (i % 28) + 1
        month = (i // 28) + 1
        lines.append(f"series-1,2024-{month:02d}-{day:02d},{i},{i * 10}")
    return "\n".join(lines) + "\n"


def _shuffled_timeseries_csv(n_rows=MIN_VALID_RECORDS, seed=42):
    """Same rows as ``_timeseries_csv`` but data lines in pseudo-random order (header first)."""
    lines = ["item_id,timestamp,target,feature"]
    data = []
    for i in range(n_rows):
        day = (i % 28) + 1
        month = (i // 28) + 1
        data.append(f"series-1,2024-{month:02d}-{day:02d},{i},{i * 10}")
    rng = random.Random(seed)
    rng.shuffle(data)
    lines.extend(data)
    return "\n".join(lines) + "\n"


def _pad_timeseries_csv(csv_content: str, min_rows: int = MIN_VALID_RECORDS + 1) -> str:
    """Append unique series rows so cleansed data meets the component minimum record count."""
    lines = [ln for ln in csv_content.strip().splitlines() if ln]
    if len(lines) <= 1:
        return csv_content
    header = lines[0]
    data = lines[1:]
    i = len(data)
    while len(data) < min_rows:
        day = (i % 28) + 1
        month = (i // 28) + 1
        data.append(f"series-1,2024-{month:02d}-{day:02d},{i},{i * 10}")
        i += 1
    return header + "\n" + "\n".join(data) + "\n"


def _two_column_timeseries_csv(n_rows=MIN_VALID_RECORDS):
    """Build deterministic two-column timeseries CSV (timestamp + target only)."""
    lines = ["timestamp,target"]
    for i in range(n_rows):
        day = (i % 28) + 1
        month = (i // 28) + 1
        lines.append(f"2024-{month:02d}-{day:02d},{i}")
    return "\n".join(lines) + "\n"


def _run_loader(tmp_path, csv_body, selection_train_size=0.3, id_column="item_id", preset="speed"):
    """Execute ``python_func`` with mocked S3/pandas; return paths and ``sample_config``."""
    sampled_test = _make_test_artifact(tmp_path)
    with _mock_boto3_and_pandas(get_object_return={"Body": io.BytesIO(csv_body.encode("utf-8"))}):
        result = timeseries_data_loader.python_func(
            file_key="ts.csv",
            bucket_name="b",
            workspace_path=str(tmp_path),
            target="target",
            id_column=id_column,
            timestamp_column="timestamp",
            sampled_test_dataset=sampled_test,
            selection_train_size=selection_train_size,
            preset=preset,
        )
    return result, sampled_test


def _multiset_observations(selection_path, extra_path, test_path):
    """Stable sort of (id, timestamp, target) across all written splits."""
    rows = []
    for p in (selection_path, extra_path, test_path):
        rows.extend(_read_csv_rows(p))
    return sorted((r["item_id"], str(r["timestamp"]), r["target"]) for r in rows)


TEST_DATA_DIR = Path(__file__).resolve().parent / "data"
MINIMAL_PANEL_CSV = TEST_DATA_DIR / "minimal_panel.csv"


class TestTimeseriesDataLoaderUnitTests:
    """Unit tests for timeseries_data_loader behavior."""

    def test_component_function_exists(self):
        """Component exposes a KFP python_func entrypoint."""
        assert callable(timeseries_data_loader)
        assert hasattr(timeseries_data_loader, "python_func")

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    @pytest.mark.parametrize("with_gaps", [False, True])
    def test_reports_irregular_panel_before_export(self, tmp_path, caplog, with_gaps):
        """Report a three-series, 383-row panel without changing its calendar mapping."""
        lines = ["item_id,timestamp,target,feature"]
        for item, count in enumerate([128, 128, 127]):
            for i in range(count):
                day = i + i // 7 if with_gaps else i
                lines.append(f"{item},{_date_from_day_offset(day)},{i},{i * 10}")
        csv_body = "\n".join(lines) + "\n"
        sampled_test = _make_test_artifact(tmp_path)
        write_parquet = pd.DataFrame.to_parquet

        def check_before_export(*args, **kwargs):
            if with_gaps:
                assert "Detected 3 series with irregular timestamps before splitting" in caplog.text
            return write_parquet(*args, **kwargs)

        with (
            _mock_boto3_module(get_object_return={"Body": io.BytesIO(csv_body.encode())}),
            mock.patch.object(pd.DataFrame, "to_parquet", autospec=True, side_effect=check_before_export),
        ):
            result = timeseries_data_loader.python_func(
                file_key="ts.csv",
                bucket_name="b",
                workspace_path=str(tmp_path),
                target="target",
                id_column="item_id",
                timestamp_column="timestamp",
                sampled_test_dataset=sampled_test,
            )

        exported = (
            pd.concat(
                pd.read_parquet(path)
                for path in [result.models_selection_train_data_path, result.extra_train_data_path, sampled_test.path]
            )
            .sort_values(["item_id", "timestamp"])
            .reset_index(drop=True)
        )
        original = pd.read_csv(io.StringIO(csv_body), parse_dates=["timestamp"], dtype={"item_id": str})
        pd.testing.assert_frame_equal(exported, original)

        status = json.loads((tmp_path / "component_status" / "component_status.json").read_text())
        preparation = next(stage for stage in status["stages"] if stage["id"] == "prepare_data")
        assert preparation["metrics"]["irregular_series"] == (3 if with_gaps else 0)
        if with_gaps:
            assert preparation["status"]["message"]["level"] == "warning"
            assert "freq parameter" in preparation["status"]["message"]["text"]
        else:
            assert "message" not in preparation["status"]

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_component_default_split_outputs(self, tmp_path):
        """Default split creates expected files with chronological partitioning."""
        body_stream = io.BytesIO(_timeseries_csv().encode("utf-8"))
        sampled_test = _make_test_artifact(tmp_path)

        with (
            _mock_boto3_and_pandas(get_object_return={"Body": body_stream}) as mock_s3,
            mock.patch.object(
                pd.DataFrame, "to_parquet", autospec=True, side_effect=pd.DataFrame.to_parquet
            ) as mock_to_parquet,
        ):
            result = timeseries_data_loader.python_func(
                file_key="timeseries/train.csv",
                bucket_name="my-bucket",
                workspace_path=str(tmp_path),
                target="target",
                id_column="item_id",
                timestamp_column="timestamp",
                sampled_test_dataset=sampled_test,
            )

            mock_s3.get_object.assert_called_once_with(Bucket="my-bucket", Key="timeseries/train.csv")

        # Parquet is actually written (not just filenames ending in .parquet with CSV
        # content underneath): one call each for test, selection-train, extra-train.
        assert mock_to_parquet.call_count == 3

        selection_rows = _read_csv_rows(result.models_selection_train_data_path)
        extra_rows = _read_csv_rows(result.extra_train_data_path)
        test_rows = _read_csv_rows(sampled_test.path)

        assert len(selection_rows) == 24
        assert len(extra_rows) == 56
        assert len(test_rows) == 20
        assert selection_rows[0]["target"] == "0"
        assert extra_rows[0]["target"] == "24"

        # Train/test splits are written as Parquet, not CSV (RHOAIENG-96416).
        assert result.models_selection_train_data_path.endswith(".parquet")
        assert result.extra_train_data_path.endswith(".parquet")
        assert sampled_test.uri == "/artifacts/test.parquet"
        assert test_rows[0]["target"] == "80"

        assert result.sample_config["sampling_method"] == "latest_per_series"
        assert result.sample_config["total_rows_loaded"] == MIN_VALID_RECORDS
        profile_path = tmp_path / "component_status" / "training_series_profile.jsonl"
        profile = [json.loads(line) for line in profile_path.read_text().splitlines()]
        assert profile[0]["retained_rows"] == MIN_VALID_RECORDS
        assert profile[0]["splits"]["selection_train"]["rows"] == 24
        assert profile[0]["splits"]["extra_train"]["rows"] == 56
        assert profile[0]["splits"]["test"]["rows"] == 20
        assert result.split_config["test_size"] == 0.2
        assert result.split_config["selection_train_size"] == 0.3

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_quality_preset_loads_valid_data(self, tmp_path):
        """Quality accepts the 10 GiB sampling-profile preset."""
        result, sampled_test = _run_loader(tmp_path, _timeseries_csv(), preset="quality")

        assert result.sample_config["sampling_method"] == "latest_per_series"
        assert Path(result.models_selection_train_data_path).exists()
        assert Path(sampled_test.path).exists()

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_per_series_split_each_id_gets_holdout(self, tmp_path):
        """Panel data: every series with >=2 rows contributes late timestamps to test, not only tail IDs."""
        lines = ["item_id,timestamp,target,feature"]
        for sid, letter in enumerate(["A", "B"]):
            base = sid * 100
            for i in range(50):
                lines.append(f"{letter},{_date_from_day_offset(i)},{base + i},{i}")
        body_stream = io.BytesIO(("\n".join(lines) + "\n").encode("utf-8"))
        sampled_test = _make_test_artifact(tmp_path)

        with _mock_boto3_and_pandas(get_object_return={"Body": body_stream}):
            timeseries_data_loader.python_func(
                file_key="ts.csv",
                bucket_name="b",
                workspace_path=str(tmp_path),
                target="target",
                id_column="item_id",
                timestamp_column="timestamp",
                sampled_test_dataset=sampled_test,
            )

        test_rows = _read_csv_rows(sampled_test.path)
        by_id = {letter: [r["target"] for r in test_rows if r["item_id"] == letter] for letter in ("A", "B")}
        assert sorted(by_id["A"], key=int) == ["40", "41", "42", "43", "44", "45", "46", "47", "48", "49"]
        assert sorted(by_id["B"], key=int) == ["140", "141", "142", "143", "144", "145", "146", "147", "148", "149"]
        assert len(test_rows) == 20

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_component_custom_selection_train_size(self, tmp_path):
        """Custom selection_train_size is reflected in split sizes and output metadata."""
        body_stream = io.BytesIO(_timeseries_csv().encode("utf-8"))
        sampled_test = _make_test_artifact(tmp_path)

        with _mock_boto3_and_pandas(get_object_return={"Body": body_stream}):
            result = timeseries_data_loader.python_func(
                file_key="timeseries/train.csv",
                bucket_name="my-bucket",
                workspace_path=str(tmp_path),
                target="target",
                id_column="item_id",
                timestamp_column="timestamp",
                sampled_test_dataset=sampled_test,
                selection_train_size=0.5,
            )

        selection_rows = _read_csv_rows(result.models_selection_train_data_path)
        extra_rows = _read_csv_rows(result.extra_train_data_path)

        assert len(selection_rows) == 40
        assert len(extra_rows) == 40
        assert result.split_config["selection_train_size"] == 0.5

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_sample_rows_json_matches_test_tail(self, tmp_path):
        """sample_rows returns JSON records from test split tail (up to 5 rows)."""
        body_stream = io.BytesIO(_timeseries_csv().encode("utf-8"))
        sampled_test = _make_test_artifact(tmp_path)

        with _mock_boto3_and_pandas(get_object_return={"Body": body_stream}):
            result = timeseries_data_loader.python_func(
                file_key="timeseries/train.csv",
                bucket_name="my-bucket",
                workspace_path=str(tmp_path),
                target="target",
                id_column="item_id",
                timestamp_column="timestamp",
                sampled_test_dataset=sampled_test,
            )

        parsed = json.loads(result.sample_rows)
        assert isinstance(parsed, list)
        assert len(parsed) == 5
        assert parsed[-1]["target"] == 99
        assert isinstance(parsed[0]["timestamp"], str)

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_sampling_truncates_below_minimum_raises(self, tmp_path):
        """An undersized source still fails the global 100-record guard."""
        with pytest.raises(ValueError, match="at least 100"):
            _run_loader(tmp_path, _timeseries_csv(3))

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_partial_train_read_fails_closed(self, tmp_path):
        """A mid-stream training read cannot establish the latest observations."""
        train_csv = _timeseries_csv(n_rows=MIN_VALID_RECORDS + 20)
        real_read_csv = pd.read_csv

        def flaky_read_csv(stream, chunksize=None, **kwargs):
            if chunksize is None:
                return real_read_csv(stream, chunksize=chunksize, **kwargs)

            def _chunks():
                yield from real_read_csv(stream, chunksize=chunksize, **kwargs)
                raise OSError("connection reset by peer")

            class Reader:
                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def __iter__(self):
                    return self

                def __next__(self):
                    return next(self.iterator)

            reader = Reader()
            reader.iterator = _chunks()
            return reader

        sampled_test = _make_test_artifact(tmp_path)
        component_status = mock.MagicMock()
        component_status.path = str(tmp_path / "component_status")
        component_status.metadata = {}

        with _mock_boto3_module(get_object_return={"Body": io.BytesIO(train_csv.encode("utf-8"))}):
            with mock.patch.object(pd, "read_csv", flaky_read_csv):
                with pytest.raises(ValueError, match="connection reset by peer"):
                    timeseries_data_loader.python_func(
                        file_key="train.csv",
                        bucket_name="b",
                        workspace_path=str(tmp_path),
                        target="target",
                        id_column="item_id",
                        timestamp_column="timestamp",
                        sampled_test_dataset=sampled_test,
                        component_status=component_status,
                    )
        payload = json.loads((Path(component_status.path) / "component_status.json").read_text())
        assert payload["stages"][-1]["status"]["state"] == "failed"

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_sample_cap_reached_with_full_source_scan(self, tmp_path):
        """A small sample budget does not prevent scanning the newest observations."""
        source = pd.DataFrame(
            {
                "item_id": "series-1",
                "timestamp": pd.date_range("2024-01-01", periods=3000),
                "target": range(3000),
                "feature": range(3000),
            }
        )
        body_stream = io.BytesIO(source.to_csv(index=False).encode("utf-8"))
        sampled_test = _make_test_artifact(tmp_path)
        component_status = mock.MagicMock()
        component_status.path = str(tmp_path / "component_status")
        component_status.metadata = {}

        # The two numeric columns alone exceed this budget (3000 * 2 * 8 bytes),
        # even when pandas stores the string column in a compact Arrow array.
        with mock.patch.dict(sampling.PRESET_MAX_SIZE_BYTES, {"speed": 15_000}):
            with _mock_boto3_and_pandas(get_object_return={"Body": body_stream}):
                timeseries_data_loader.python_func(
                    file_key="timeseries/train.csv",
                    bucket_name="my-bucket",
                    workspace_path=str(tmp_path),
                    target="target",
                    id_column="item_id",
                    timestamp_column="timestamp",
                    sampled_test_dataset=sampled_test,
                    component_status=component_status,
                )

        payload = json.loads((Path(component_status.path) / "component_status.json").read_text())
        stages = {stage["id"]: stage for stage in payload["stages"]}
        assert stages["prepare_data"]["metrics"]["sample_cap_reached"] is True
        assert stages["prepare_data"]["metrics"]["scanned_rows"] == 3000

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_no_data_rows_raises(self, tmp_path):
        """Header-only training CSV yields zero chunks; fail before split with a clear error.

        pandas returns no chunks at all for a header-only file, so the training path stops
        in the loader rather than reaching the later ``len(df) == 0`` guard.
        """
        body_stream = io.BytesIO(b"item_id,timestamp,target,feature\n")
        sampled_test = _make_test_artifact(tmp_path)
        with _mock_boto3_and_pandas(get_object_return={"Body": body_stream}):
            with pytest.raises(ValueError, match="No data was loaded from S3"):
                timeseries_data_loader.python_func(
                    file_key="timeseries/train.csv",
                    bucket_name="my-bucket",
                    workspace_path=str(tmp_path),
                    target="target",
                    id_column="item_id",
                    timestamp_column="timestamp",
                    sampled_test_dataset=sampled_test,
                )

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_missing_required_columns_raises(self, tmp_path):
        """Missing target/id/timestamp columns causes ValueError."""
        csv_content = "item_id,timestamp,feature\nseries-1,2024-01-01,10\n"
        body_stream = io.BytesIO(csv_content.encode("utf-8"))
        sampled_test = _make_test_artifact(tmp_path)

        with _mock_boto3_and_pandas(get_object_return={"Body": body_stream}):
            with pytest.raises(ValueError, match="Missing required columns in dataset"):
                timeseries_data_loader.python_func(
                    file_key="timeseries/train.csv",
                    bucket_name="my-bucket",
                    workspace_path=str(tmp_path),
                    target="target",
                    id_column="item_id",
                    timestamp_column="timestamp",
                    sampled_test_dataset=sampled_test,
                )

    @mock.patch.dict(os.environ, {"AWS_ACCESS_KEY_ID": "test_key"}, clear=True)
    def test_partial_credentials_raises(self, tmp_path):
        """Setting only one credential variable raises a configuration error."""
        sampled_test = _make_test_artifact(tmp_path)
        with _mock_boto3_and_pandas():
            with pytest.raises(ValueError, match="S3 credentials misconfigured"):
                timeseries_data_loader.python_func(
                    file_key="timeseries/train.csv",
                    bucket_name="my-bucket",
                    workspace_path=str(tmp_path),
                    target="target",
                    id_column="item_id",
                    timestamp_column="timestamp",
                    sampled_test_dataset=sampled_test,
                )

    @mock.patch.dict(os.environ, {}, clear=True)
    def test_missing_credentials_raises(self, tmp_path):
        """No AWS credentials configured raises an explicit error."""
        sampled_test = _make_test_artifact(tmp_path)
        with _mock_boto3_and_pandas():
            with pytest.raises(ValueError, match="S3 credentials missing"):
                timeseries_data_loader.python_func(
                    file_key="timeseries/train.csv",
                    bucket_name="my-bucket",
                    workspace_path=str(tmp_path),
                    target="target",
                    id_column="item_id",
                    timestamp_column="timestamp",
                    sampled_test_dataset=sampled_test,
                )

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_invalid_selection_train_size(self, tmp_path):
        """Test that invalid selection_train_size raises ValueError."""
        sampled_test = _make_test_artifact(tmp_path)
        with _mock_boto3_and_pandas():
            with pytest.raises(ValueError, match="must be in a range 0 to 1"):
                timeseries_data_loader.python_func(
                    file_key="timeseries/train.csv",
                    bucket_name="my-bucket",
                    workspace_path=str(tmp_path),
                    target="target",
                    id_column="item_id",
                    timestamp_column="timestamp",
                    sampled_test_dataset=sampled_test,
                    selection_train_size=1.5,
                )

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_invalid_selection_train_size_at_upper_bound(self, tmp_path):
        """selection_train_size == 1 is outside (0, 1)."""
        sampled_test = _make_test_artifact(tmp_path)
        with _mock_boto3_and_pandas():
            with pytest.raises(ValueError, match="must be in a range 0 to 1"):
                timeseries_data_loader.python_func(
                    file_key="timeseries/train.csv",
                    bucket_name="my-bucket",
                    workspace_path=str(tmp_path),
                    target="target",
                    id_column="item_id",
                    timestamp_column="timestamp",
                    sampled_test_dataset=sampled_test,
                    selection_train_size=1.0,
                )

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_invalid_selection_train_size_non_numeric(self, tmp_path):
        """selection_train_size must be int or float."""
        sampled_test = _make_test_artifact(tmp_path)
        with _mock_boto3_and_pandas():
            with pytest.raises(TypeError, match="not supported between instances"):
                timeseries_data_loader.python_func(
                    file_key="timeseries/train.csv",
                    bucket_name="my-bucket",
                    workspace_path=str(tmp_path),
                    target="target",
                    id_column="item_id",
                    timestamp_column="timestamp",
                    sampled_test_dataset=sampled_test,
                    selection_train_size="0.3",
                )

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_invalid_file_key(self, tmp_path):
        """Test that invalid file_key format raises ValueError."""
        sampled_test = _make_test_artifact(tmp_path)
        with _mock_boto3_and_pandas():
            with pytest.raises(ValueError, match="valid S3 object key"):
                timeseries_data_loader.python_func(
                    file_key="/invalid/path/",
                    bucket_name="my-bucket",
                    workspace_path=str(tmp_path),
                    target="target",
                    id_column="item_id",
                    timestamp_column="timestamp",
                    sampled_test_dataset=sampled_test,
                )

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_invalid_file_key_double_slash(self, tmp_path):
        """file_key must not contain '//'."""
        sampled_test = _make_test_artifact(tmp_path)
        with _mock_boto3_and_pandas():
            with pytest.raises(ValueError, match="valid S3 object key"):
                timeseries_data_loader.python_func(
                    file_key="timeseries//train.csv",
                    bucket_name="my-bucket",
                    workspace_path=str(tmp_path),
                    target="target",
                    id_column="item_id",
                    timestamp_column="timestamp",
                    sampled_test_dataset=sampled_test,
                )

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_empty_string_inputs_raise_type_error(self, tmp_path):
        """Required string parameters must be non-empty."""
        sampled_test = _make_test_artifact(tmp_path)
        with _mock_boto3_and_pandas():
            with pytest.raises(ValueError, match="bucket_name must be a non-empty string"):
                timeseries_data_loader.python_func(
                    file_key="timeseries/train.csv",
                    bucket_name="   ",
                    workspace_path=str(tmp_path),
                    target="target",
                    id_column="item_id",
                    timestamp_column="timestamp",
                    sampled_test_dataset=sampled_test,
                )

    @pytest.mark.parametrize(
        ("ssl_cert_path", "aws_ca_bundle", "expected_verify"),
        [
            ("", "", True),
            ("", "/env/ca-bundle.pem", "/env/ca-bundle.pem"),
            ("/component/ca-bundle.crt", "/env/ca-bundle.pem", "/component/ca-bundle.crt"),
        ],
    )
    def test_ssl_error_fails_closed_with_actionable_error(
        self, tmp_path, monkeypatch, ssl_cert_path, aws_ca_bundle, expected_verify
    ):
        """SSLError on get_object fails closed with an actionable error instead of an unverified retry."""
        for key, value in {**mocked_env_variables, "AWS_CA_BUNDLE": aws_ca_bundle}.items():
            monkeypatch.setenv(key, value)

        def get_object_side_effect(**kwargs):
            raise _MockSSLError("SSL validation failed")

        sampled_test = _make_test_artifact(tmp_path)

        with _mock_boto3_and_pandas(get_object_side_effect=get_object_side_effect) as mock_s3:
            import boto3 as mocked_boto3

            component_kwargs = {"ssl_cert_path": ssl_cert_path} if ssl_cert_path else {}
            with pytest.raises(RuntimeError, match="S3 TLS certificate validation failed") as exc_info:
                timeseries_data_loader.python_func(
                    file_key="timeseries/train.csv",
                    bucket_name="my-bucket",
                    workspace_path=str(tmp_path),
                    target="target",
                    id_column="item_id",
                    timestamp_column="timestamp",
                    sampled_test_dataset=sampled_test,
                    **component_kwargs,
                )

            message = str(exc_info.value)
            assert "Do not disable certificate verification" in message
            expected_source = expected_verify if isinstance(expected_verify, str) else "the system trust bundle"
            assert f"ssl_cert_path='{expected_source}'" in message
            assert "s3://my-bucket/timeseries/train.csv" in message
            assert isinstance(exc_info.value.__cause__, _MockSSLError)

            # No unverified retry: the object is requested once, with one verified client.
            mock_s3.get_object.assert_called_once()
            client_calls = mocked_boto3.client.call_args_list
            assert len(client_calls) == 1
            assert client_calls[0][1]["verify"] == expected_verify

    @mock.patch.dict(os.environ, {**mocked_env_variables, "AWS_CA_BUNDLE": "/etc/pki/tls/custom-ca.crt"}, clear=True)
    def test_aws_ca_bundle_selects_s3_verification_bundle(self, tmp_path):
        """AWS_CA_BUNDLE is passed to the S3 client so verification uses the configured bundle."""
        csv_content = _timeseries_csv()
        sampled_test = _make_test_artifact(tmp_path)

        with _mock_boto3_and_pandas(get_object_return={"Body": io.BytesIO(csv_content.encode("utf-8"))}) as mock_s3:
            import boto3 as mocked_boto3

            result = timeseries_data_loader.python_func(
                file_key="timeseries/train.csv",
                bucket_name="my-bucket",
                workspace_path=str(tmp_path),
                target="target",
                id_column="item_id",
                timestamp_column="timestamp",
                sampled_test_dataset=sampled_test,
            )

            assert result.sample_config["total_rows_loaded"] == MIN_VALID_RECORDS
            mock_s3.get_object.assert_called_once_with(Bucket="my-bucket", Key="timeseries/train.csv")
            client_calls = mocked_boto3.client.call_args_list
            assert len(client_calls) == 1
            assert client_calls[0][1]["verify"] == "/etc/pki/tls/custom-ca.crt"

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_duplicate_id_timestamp_keep_last(self, tmp_path):
        """Duplicate (item_id, timestamp) rows: keep last by time order after stable sort."""
        lines = ["item_id,timestamp,target,feature"]
        for i in range(10):
            lines.append(f"series-1,2024-01-{i + 1:02d},{i},{i * 10}")
        # Same day as row with target 4; later in file so keep=last prefers 999
        lines.append("series-1,2024-01-05,999,40")
        body_stream = io.BytesIO(_pad_timeseries_csv("\n".join(lines) + "\n").encode("utf-8"))
        sampled_test = _make_test_artifact(tmp_path)

        with _mock_boto3_and_pandas(get_object_return={"Body": body_stream}):
            result = timeseries_data_loader.python_func(
                file_key="ts.csv",
                bucket_name="b",
                workspace_path=str(tmp_path),
                target="target",
                id_column="item_id",
                timestamp_column="timestamp",
                sampled_test_dataset=sampled_test,
            )

        assert result.sample_config["total_rows_loaded"] == MIN_VALID_RECORDS
        all_rows = (
            _read_csv_rows(result.models_selection_train_data_path)
            + _read_csv_rows(result.extra_train_data_path)
            + _read_csv_rows(sampled_test.path)
        )
        jan5 = [r for r in all_rows if r["timestamp"].startswith("2024-01-05")]
        assert len(jan5) == 1
        assert jan5[0]["target"] == "999"

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_invalid_timestamp_raises_value_error(self, tmp_path):
        """Unparseable timestamps fail fast (no silent row drops that break regular frequency)."""
        lines = ["item_id,timestamp,target,feature"]
        for i in range(10):
            lines.append(f"series-1,2024-01-{i + 1:02d},{i},{i * 10}")
        lines.append("series-1,not-a-date,99,0")
        body_stream = io.BytesIO(("\n".join(lines) + "\n").encode("utf-8"))
        sampled_test = _make_test_artifact(tmp_path)

        with _mock_boto3_and_pandas(get_object_return={"Body": body_stream}):
            with pytest.raises(ValueError, match="could not be parsed"):
                timeseries_data_loader.python_func(
                    file_key="ts.csv",
                    bucket_name="b",
                    workspace_path=str(tmp_path),
                    target="target",
                    id_column="item_id",
                    timestamp_column="timestamp",
                    sampled_test_dataset=sampled_test,
                )

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_non_finite_target_inf_becomes_nan_row_retained(self, tmp_path):
        """±inf in target is replaced with NaN; row is kept so AutoGluon can apply model-specific fill."""
        lines = ["item_id,timestamp,target,feature"]
        for i in range(10):
            lines.append(f"series-1,2024-01-{i + 1:02d},{i},{i * 10}")
        lines.append("series-1,2024-01-11,inf,0")
        body_stream = io.BytesIO(_pad_timeseries_csv("\n".join(lines) + "\n").encode("utf-8"))
        sampled_test = _make_test_artifact(tmp_path)

        with _mock_boto3_and_pandas(get_object_return={"Body": body_stream}):
            result = timeseries_data_loader.python_func(
                file_key="ts.csv",
                bucket_name="b",
                workspace_path=str(tmp_path),
                target="target",
                id_column="item_id",
                timestamp_column="timestamp",
                sampled_test_dataset=sampled_test,
            )

        assert result.sample_config["total_rows_loaded"] >= MIN_VALID_RECORDS
        all_targets = []
        for path in (
            result.models_selection_train_data_path,
            result.extra_train_data_path,
            sampled_test.path,
        ):
            all_targets.extend(r["target"] for r in _read_csv_rows(path))
        assert "inf" not in all_targets
        assert len(all_targets) >= MIN_VALID_RECORDS

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_whitespace_only_id_column_raises(self, tmp_path):
        """Whitespace-only id_column is rejected (only empty string or real column name allowed)."""
        csv_body = _timeseries_csv()
        sampled_test = _make_test_artifact(tmp_path)
        with _mock_boto3_and_pandas(get_object_return={"Body": io.BytesIO(csv_body.encode("utf-8"))}):
            with pytest.raises(ValueError, match="whitespace-only values are not allowed"):
                timeseries_data_loader.python_func(
                    file_key="ts.csv",
                    bucket_name="b",
                    workspace_path=str(tmp_path),
                    target="target",
                    id_column="   ",
                    timestamp_column="timestamp",
                    sampled_test_dataset=sampled_test,
                )


class TestTimeseriesDataLoaderScenarioMatrix:
    """Scenario tests inspired by fixture-driven and ordering-invariant patterns."""

    @staticmethod
    def _two_series_sorted_csv():
        lines = ["item_id,timestamp,target,feature"]
        for sid, base in (("X", 0), ("Y", 100)):
            for i in range(50):
                lines.append(f"{sid},{_date_from_day_offset(i)},{base + i},{i}")
        return "\n".join(lines) + "\n"

    @staticmethod
    def _two_series_shuffled_csv(seed=7):
        lines = ["item_id,timestamp,target,feature"]
        rows = []
        for idx, (sid, base) in enumerate((("X", 0), ("Y", 100))):
            order = list(range(50))
            rng = random.Random(seed + idx * 31)
            rng.shuffle(order)
            for i in order:
                rows.append(f"{sid},{_date_from_day_offset(i)},{base + i},{i}")
        rng2 = random.Random(seed + 99)
        rng2.shuffle(rows)
        lines.extend(rows)
        return "\n".join(lines) + "\n"

    @staticmethod
    def _fractional_year_csv(n_rows=MIN_VALID_RECORDS):
        """Numeric timestamps (fractional year), monotonic in file order."""
        lines = ["item_id,timestamp,target,feature"]
        for i in range(n_rows):
            t = 1949.0 + (i / 12.0)
            lines.append(f"S,{t},{i * 10},{i}")
        return "\n".join(lines) + "\n"

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_unsorted_rows_same_multiset_as_chronological_file(self, tmp_path_factory):
        """Shuffled row order yields the same observations per split as pre-sorted CSV."""
        d_sorted = tmp_path_factory.mktemp("sorted")
        d_shuf = tmp_path_factory.mktemp("shuffled")
        res_s, st_s = _run_loader(d_sorted, _timeseries_csv())
        res_h, st_h = _run_loader(d_shuf, _shuffled_timeseries_csv(seed=123))
        m_s = _multiset_observations(res_s.models_selection_train_data_path, res_s.extra_train_data_path, st_s.path)
        m_h = _multiset_observations(res_h.models_selection_train_data_path, res_h.extra_train_data_path, st_h.path)
        assert m_s == m_h
        test_s = sorted((r["timestamp"], r["target"]) for r in _read_csv_rows(st_s.path))
        test_h = sorted((r["timestamp"], r["target"]) for r in _read_csv_rows(st_h.path))
        assert test_s == test_h

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_two_series_interleaved_matches_sorted_multiset(self, tmp_path_factory):
        """Panel data with permuted row order matches sorted canonical multiset."""
        d1 = tmp_path_factory.mktemp("canon")
        d2 = tmp_path_factory.mktemp("mixed")
        res_a, st_a = _run_loader(d1, self._two_series_sorted_csv())
        res_b, st_b = _run_loader(d2, self._two_series_shuffled_csv())
        assert _multiset_observations(
            res_a.models_selection_train_data_path, res_a.extra_train_data_path, st_a.path
        ) == _multiset_observations(res_b.models_selection_train_data_path, res_b.extra_train_data_path, st_b.path)

    @pytest.mark.parametrize(
        "n_rows,selection_train_size,expect_selection,expect_extra,expect_test",
        [
            (100, 0.3, 24, 56, 20),
            (100, 0.5, 40, 40, 20),
        ],
        ids=["n100-default", "n100-sel05"],
    )
    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_split_output_sizes_parametrize(
        self,
        tmp_path,
        n_rows,
        selection_train_size,
        expect_selection,
        expect_extra,
        expect_test,
    ):
        """JSON-style matrix: (rows, selection_train_size) → expected split sizes."""
        result, sampled = _run_loader(tmp_path, _timeseries_csv(n_rows), selection_train_size)
        assert len(_read_csv_rows(result.models_selection_train_data_path)) == expect_selection
        assert len(_read_csv_rows(result.extra_train_data_path)) == expect_extra
        assert len(_read_csv_rows(sampled.path)) == expect_test
        assert result.sample_config["total_rows_loaded"] == n_rows

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_numeric_fractional_year_timestamps_split_by_order(self, tmp_path):
        """Non-ISO numeric time axis (fractional year) sorts and splits chronologically."""
        csv_body = self._fractional_year_csv()
        result, sampled = _run_loader(tmp_path, csv_body)
        assert result.sample_config["total_rows_loaded"] == MIN_VALID_RECORDS
        test_rows = _read_csv_rows(sampled.path)
        assert len(test_rows) == 20
        # Latest observations by time should land in test for default 20% per-series split.
        targets = sorted(int(r["target"]) for r in test_rows)
        assert targets == list(range(800, 1000, 10))
        original = pd.read_csv(io.StringIO(csv_body))["timestamp"].tail(20).reset_index(drop=True)
        pd.testing.assert_series_equal(pd.read_parquet(sampled.path)["timestamp"], original)

        status = json.loads((tmp_path / "component_status" / "component_status.json").read_text())
        preparation = next(stage for stage in status["stages"] if stage["id"] == "prepare_data")
        assert preparation["metrics"]["irregular_series"] == 0
        assert "message" not in preparation["status"]

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_fixture_minimal_panel_matches_inline_generator(self, tmp_path):
        """Committed ``tests/data/minimal_panel.csv`` drives the same outcome as ``_timeseries_csv()``."""
        assert MINIMAL_PANEL_CSV.is_file()
        body = MINIMAL_PANEL_CSV.read_text(encoding="utf-8")
        res_fix, st_fix = _run_loader(tmp_path / "fx", body)
        res_inl, st_inl = _run_loader(tmp_path / "in", _timeseries_csv())
        assert _multiset_observations(
            res_fix.models_selection_train_data_path, res_fix.extra_train_data_path, st_fix.path
        ) == _multiset_observations(
            res_inl.models_selection_train_data_path, res_inl.extra_train_data_path, st_inl.path
        )

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_too_few_valid_records_after_cleansing_raises(self, tmp_path):
        """Fail early when cleansed data has fewer than 100 valid records."""
        sampled_test = _make_test_artifact(tmp_path)
        with _mock_boto3_and_pandas(get_object_return={"Body": io.BytesIO(_timeseries_csv(5).encode("utf-8"))}):
            with pytest.raises(ValueError, match="at least 100"):
                timeseries_data_loader.python_func(
                    file_key="ts.csv",
                    bucket_name="b",
                    workspace_path=str(tmp_path),
                    target="target",
                    id_column="item_id",
                    timestamp_column="timestamp",
                    sampled_test_dataset=sampled_test,
                )

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_all_rows_invalid_timestamp_raises_after_cleansing(self, tmp_path):
        """If every timestamp is unparseable, fail with a clear error (do not drop all rows)."""
        body = "item_id,timestamp,target,feature\na,not-a-date,0,x\nb,bad-ts,1,y\n"
        sampled_test = _make_test_artifact(tmp_path)
        with _mock_boto3_and_pandas(get_object_return={"Body": io.BytesIO(body.encode("utf-8"))}):
            with pytest.raises(ValueError, match="could not be parsed"):
                timeseries_data_loader.python_func(
                    file_key="ts.csv",
                    bucket_name="b",
                    workspace_path=str(tmp_path),
                    target="target",
                    id_column="item_id",
                    timestamp_column="timestamp",
                    sampled_test_dataset=sampled_test,
                )

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_effective_id_column_matches_input_for_standard_path(self, tmp_path):
        """Standard three-column path returns the user-provided id_column as effective_id_column."""
        result, _ = _run_loader(tmp_path, _timeseries_csv())
        assert result.effective_id_column == "item_id"
        assert result.uses_synthetic_id is False


class TestTwoColumnSyntheticItemId:
    """Tests for two-column (timestamp + target) datasets with synthetic item ID injection."""

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_two_column_csv_injects_synthetic_item_id(self, tmp_path):
        """Two-column CSV with empty id_column injects synthetic __synthetic_item_id column."""
        result, sampled_test = _run_loader(tmp_path, _two_column_timeseries_csv(), id_column="")

        assert result.effective_id_column == "__synthetic_item_id"
        assert result.uses_synthetic_id is True

        selection_rows = _read_csv_rows(result.models_selection_train_data_path)
        extra_rows = _read_csv_rows(result.extra_train_data_path)
        test_rows = _read_csv_rows(sampled_test.path)

        assert len(selection_rows) > 0
        assert len(extra_rows) > 0
        assert len(test_rows) > 0

        for row in selection_rows:
            assert "__synthetic_item_id" in row
            assert row["__synthetic_item_id"] == "item_0"

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_two_column_split_sizes_match_single_series(self, tmp_path):
        """Two-column dataset produces the same split sizes as a single-series three-column dataset."""
        result, sampled_test = _run_loader(tmp_path, _two_column_timeseries_csv(), id_column="")

        selection_rows = _read_csv_rows(result.models_selection_train_data_path)
        extra_rows = _read_csv_rows(result.extra_train_data_path)
        test_rows = _read_csv_rows(sampled_test.path)

        assert len(selection_rows) == 24
        assert len(extra_rows) == 56
        assert len(test_rows) == 20

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_two_column_mode_rejects_three_column_dataset(self, tmp_path):
        """Empty id_column with 3+ columns raises ValueError."""
        csv_body = _timeseries_csv()
        sampled_test = _make_test_artifact(tmp_path)
        with _mock_boto3_and_pandas(get_object_return={"Body": io.BytesIO(csv_body.encode("utf-8"))}):
            with pytest.raises(ValueError, match="exactly 2 columns"):
                timeseries_data_loader.python_func(
                    file_key="ts.csv",
                    bucket_name="b",
                    workspace_path=str(tmp_path),
                    target="target",
                    id_column="",
                    timestamp_column="timestamp",
                    sampled_test_dataset=sampled_test,
                )

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_two_column_mode_rejects_missing_target(self, tmp_path):
        """Empty id_column with two columns but wrong column names raises ValueError."""
        csv_body = "timestamp,wrong_col\n2024-01-01,1\n"
        sampled_test = _make_test_artifact(tmp_path)
        with _mock_boto3_and_pandas(get_object_return={"Body": io.BytesIO(csv_body.encode("utf-8"))}):
            with pytest.raises(ValueError, match="Missing required columns"):
                timeseries_data_loader.python_func(
                    file_key="ts.csv",
                    bucket_name="b",
                    workspace_path=str(tmp_path),
                    target="target",
                    id_column="",
                    timestamp_column="timestamp",
                    sampled_test_dataset=sampled_test,
                )

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_three_column_path_unchanged_with_explicit_id_column(self, tmp_path):
        """Explicit id_column bypasses synthetic injection; effective_id_column matches input."""
        result, sampled_test = _run_loader(tmp_path, _timeseries_csv(), id_column="item_id")

        assert result.effective_id_column == "item_id"
        assert result.uses_synthetic_id is False

        selection_rows = _read_csv_rows(result.models_selection_train_data_path)
        assert "__synthetic_item_id" not in selection_rows[0]
        assert "item_id" in selection_rows[0]

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_two_column_too_few_records_raises(self, tmp_path):
        """Two-column dataset with fewer than 100 records after cleansing raises ValueError."""
        csv_body = _two_column_timeseries_csv(5)
        sampled_test = _make_test_artifact(tmp_path)
        with _mock_boto3_and_pandas(get_object_return={"Body": io.BytesIO(csv_body.encode("utf-8"))}):
            with pytest.raises(ValueError, match="at least 100"):
                timeseries_data_loader.python_func(
                    file_key="ts.csv",
                    bucket_name="b",
                    workspace_path=str(tmp_path),
                    target="target",
                    id_column="",
                    timestamp_column="timestamp",
                    sampled_test_dataset=sampled_test,
                )

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_two_column_sample_rows_excludes_synthetic_id(self, tmp_path):
        """sample_rows JSON from two-column path contains the synthetic column (it is in the CSV)."""
        result, _ = _run_loader(tmp_path, _two_column_timeseries_csv(), id_column="")
        parsed = json.loads(result.sample_rows)
        assert isinstance(parsed, list)
        assert len(parsed) == 5
        assert "__synthetic_item_id" in parsed[0]


class TestUserProvidedTestData:
    """Tests for user-provided test dataset feature."""

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_user_provided_test_data_happy_path(self, tmp_path):
        """User-provided test data is written to sampled_test_dataset."""
        train_csv = _timeseries_csv(n_rows=MIN_VALID_RECORDS + 10)
        test_csv = "item_id,timestamp,target,feature\nseries-1,2025-01-01,100,1000\nseries-1,2025-01-02,200,2000\n"
        padded_test_csv = _pad_timeseries_csv(test_csv, min_rows=MIN_VALID_RECORDS + 1)

        call_count = 0

        def get_object_side_effect(**kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return {"Body": io.BytesIO(train_csv.encode("utf-8"))}
            return {"Body": io.BytesIO(padded_test_csv.encode("utf-8"))}

        sampled_test = _make_test_artifact(tmp_path)

        with _mock_boto3_and_pandas(get_object_side_effect=get_object_side_effect):
            result = timeseries_data_loader.python_func(
                file_key="train.csv",
                bucket_name="b",
                workspace_path=str(tmp_path),
                target="target",
                id_column="item_id",
                timestamp_column="timestamp",
                sampled_test_dataset=sampled_test,
                test_data_bucket_name="test-bucket",
                test_data_file_key="test.csv",
            )

        assert result.split_config["test_size"] == 0.0
        assert Path(sampled_test.path).exists()
        # Verify test artifact CSV has rows and expected columns
        test_rows = _read_csv_rows(sampled_test.path)
        assert len(test_rows) >= 2, f"Expected at least 2 test rows from multi-row test data, got {len(test_rows)}"
        assert "target" in test_rows[0]
        # The 2025 timestamps exist only in the user test CSV (training data and padding
        # are all 2024), so finding them proves the artifact is the user's data.
        test_only = {
            (str(row["timestamp"])[:10], row["target"], row["feature"])
            for row in test_rows
            if str(row["timestamp"]).startswith("2025-01")
        }
        assert test_only == {("2025-01-01", "100", "1000"), ("2025-01-02", "200", "2000")}
        assert Path(result.models_selection_train_data_path).exists()
        assert Path(result.extra_train_data_path).exists()
        # User test metadata is recorded on split_and_export
        payload = json.loads((tmp_path / "component_status" / "component_status.json").read_text())
        validate_component_status_against_manifest(payload, pipeline_id=PIPELINE_TIMESERIES_TRAINING)
        stages = {stage["id"]: stage for stage in payload["stages"]}
        assert stages["split_and_export"]["status"]["state"] == "completed"
        assert stages["split_and_export"]["metrics"]["test_rows"] == len(test_rows)
        assert stages["split_and_export"]["metrics"]["truncated"] is False
        assert stages["split_and_export"]["metrics"]["user_test_source"] == "s3://test-bucket/test.csv"

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_user_test_data_skips_internal_holdout_split(self, tmp_path):
        """External test data disables the primary temporal holdout; all training rows feed selection/extra."""
        n_train = MIN_VALID_RECORDS + 10
        train_csv = _timeseries_csv(n_rows=n_train)
        test_csv = "item_id,timestamp,target,feature\nseries-1,2025-01-01,100,1000\n"
        padded_test_csv = _pad_timeseries_csv(test_csv, min_rows=MIN_VALID_RECORDS + 1)

        call_count = 0

        def get_object_side_effect(**kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return {"Body": io.BytesIO(train_csv.encode("utf-8"))}
            return {"Body": io.BytesIO(padded_test_csv.encode("utf-8"))}

        sampled_test = _make_test_artifact(tmp_path)

        with _mock_boto3_and_pandas(get_object_side_effect=get_object_side_effect):
            result = timeseries_data_loader.python_func(
                file_key="train.csv",
                bucket_name="b",
                workspace_path=str(tmp_path),
                target="target",
                id_column="item_id",
                timestamp_column="timestamp",
                sampled_test_dataset=sampled_test,
                test_data_bucket_name="test-bucket",
                test_data_file_key="test.csv",
            )

        selection_rows = _read_csv_rows(result.models_selection_train_data_path)
        extra_rows = _read_csv_rows(result.extra_train_data_path)
        assert len(selection_rows) + len(extra_rows) == n_train
        assert result.split_config["test_size"] == 0.0

        result_auto, sampled_auto = _run_loader(tmp_path / "auto", _timeseries_csv(n_rows=n_train))
        auto_sel = _read_csv_rows(result_auto.models_selection_train_data_path)
        auto_extra = _read_csv_rows(result_auto.extra_train_data_path)
        auto_test = _read_csv_rows(sampled_auto.path)
        assert len(auto_sel) + len(auto_extra) + len(auto_test) == n_train
        assert len(auto_sel) + len(auto_extra) < n_train

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_no_test_data_backward_compatible(self, tmp_path):
        """Default empty test data params yield unchanged auto-split behavior."""
        csv_body = _timeseries_csv(n_rows=MIN_VALID_RECORDS + 10)
        result, sampled_test = _run_loader(tmp_path, csv_body)

        assert Path(result.models_selection_train_data_path).exists()
        assert Path(result.extra_train_data_path).exists()
        assert result.split_config["test_size"] == 0.2
        assert result.split_config["selection_train_size"] == 0.3

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_user_test_data_empty_file(self, tmp_path):
        """Test dataset with headers only raises ValueError."""
        train_csv = _timeseries_csv(n_rows=MIN_VALID_RECORDS + 10)
        test_csv = "item_id,timestamp,target,feature\n"

        call_count = 0

        def get_object_side_effect(**kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return {"Body": io.BytesIO(train_csv.encode("utf-8"))}
            return {"Body": io.BytesIO(test_csv.encode("utf-8"))}

        sampled_test = _make_test_artifact(tmp_path)

        with _mock_boto3_and_pandas(get_object_side_effect=get_object_side_effect):
            with pytest.raises(ValueError, match="Test dataset contains no data rows"):
                timeseries_data_loader.python_func(
                    file_key="train.csv",
                    bucket_name="b",
                    workspace_path=str(tmp_path),
                    target="target",
                    id_column="item_id",
                    timestamp_column="timestamp",
                    sampled_test_dataset=sampled_test,
                    test_data_bucket_name="test-bucket",
                    test_data_file_key="test.csv",
                )

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_user_test_data_s3_download_failure(self, tmp_path):
        """Inaccessible test data S3 path raises ValueError mentioning 'test dataset'."""
        train_csv = _timeseries_csv(n_rows=MIN_VALID_RECORDS + 10)

        call_count = 0

        def get_object_side_effect(**kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return {"Body": io.BytesIO(train_csv.encode("utf-8"))}
            raise Exception("NoSuchKey: The specified key does not exist.")

        sampled_test = _make_test_artifact(tmp_path)

        with _mock_boto3_and_pandas(get_object_side_effect=get_object_side_effect):
            with pytest.raises(ValueError, match="test dataset"):
                timeseries_data_loader.python_func(
                    file_key="train.csv",
                    bucket_name="b",
                    workspace_path=str(tmp_path),
                    target="target",
                    id_column="item_id",
                    timestamp_column="timestamp",
                    sampled_test_dataset=sampled_test,
                    test_data_bucket_name="test-bucket",
                    test_data_file_key="nonexistent.csv",
                )

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_user_test_data_all_null_targets_raises(self, tmp_path):
        """External test data with rows but no observed targets fails before training."""
        train_csv = _timeseries_csv(n_rows=MIN_VALID_RECORDS + 10)
        test_csv = (
            "item_id,timestamp,target,feature\n"
            "series-1,2025-01-01,,1000\n"
            "series-1,2025-01-02,,2000\n"
            "series-1,2025-01-03,,3000\n"
        )

        call_count = 0

        def get_object_side_effect(**kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return {"Body": io.BytesIO(train_csv.encode("utf-8"))}
            return {"Body": io.BytesIO(test_csv.encode("utf-8"))}

        sampled_test = _make_test_artifact(tmp_path)

        with _mock_boto3_and_pandas(get_object_side_effect=get_object_side_effect):
            with pytest.raises(ValueError, match="no observed values in target column 'target'"):
                timeseries_data_loader.python_func(
                    file_key="train.csv",
                    bucket_name="b",
                    workspace_path=str(tmp_path),
                    target="target",
                    id_column="item_id",
                    timestamp_column="timestamp",
                    sampled_test_dataset=sampled_test,
                    test_data_bucket_name="test-bucket",
                    test_data_file_key="test.csv",
                )

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_user_test_data_missing_required_columns(self, tmp_path):
        """Test data missing required columns raises ValueError."""
        train_csv = _timeseries_csv(n_rows=MIN_VALID_RECORDS + 10)
        test_csv = "wrong_id,timestamp,target,feature\nseries-1,2025-01-01,100,1000\n"
        padded_test_csv = _pad_timeseries_csv(test_csv, min_rows=MIN_VALID_RECORDS + 1)

        call_count = 0

        def get_object_side_effect(**kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return {"Body": io.BytesIO(train_csv.encode("utf-8"))}
            return {"Body": io.BytesIO(padded_test_csv.encode("utf-8"))}

        sampled_test = _make_test_artifact(tmp_path)

        with _mock_boto3_and_pandas(get_object_side_effect=get_object_side_effect):
            with pytest.raises(ValueError, match="Missing required columns in test dataset"):
                timeseries_data_loader.python_func(
                    file_key="train.csv",
                    bucket_name="b",
                    workspace_path=str(tmp_path),
                    target="target",
                    id_column="item_id",
                    timestamp_column="timestamp",
                    sampled_test_dataset=sampled_test,
                    test_data_bucket_name="test-bucket",
                    test_data_file_key="test.csv",
                )

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_user_test_data_bucket_without_key(self, tmp_path):
        """Providing test_data_bucket_name without test_data_file_key raises ValueError."""
        train_csv = _timeseries_csv(n_rows=MIN_VALID_RECORDS + 10)
        sampled_test = _make_test_artifact(tmp_path)

        with _mock_boto3_and_pandas(get_object_return={"Body": io.BytesIO(train_csv.encode("utf-8"))}):
            with pytest.raises(ValueError, match="test_data_file_key must be provided"):
                timeseries_data_loader.python_func(
                    file_key="train.csv",
                    bucket_name="b",
                    workspace_path=str(tmp_path),
                    target="target",
                    id_column="item_id",
                    timestamp_column="timestamp",
                    sampled_test_dataset=sampled_test,
                    test_data_bucket_name="test-bucket",
                    test_data_file_key="",
                )

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_user_test_data_key_without_bucket(self, tmp_path):
        """Providing test_data_file_key without test_data_bucket_name raises ValueError."""
        train_csv = _timeseries_csv(n_rows=MIN_VALID_RECORDS + 10)
        sampled_test = _make_test_artifact(tmp_path)

        with _mock_boto3_and_pandas(get_object_return={"Body": io.BytesIO(train_csv.encode("utf-8"))}):
            with pytest.raises(ValueError, match="test_data_bucket_name must be provided"):
                timeseries_data_loader.python_func(
                    file_key="train.csv",
                    bucket_name="b",
                    workspace_path=str(tmp_path),
                    target="target",
                    id_column="item_id",
                    timestamp_column="timestamp",
                    sampled_test_dataset=sampled_test,
                    test_data_bucket_name="",
                    test_data_file_key="test.csv",
                )

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_user_provided_test_data_truncation_warns_and_is_recorded(self, tmp_path, caplog):
        """A test dataset over the speed preset's 50 MiB limit is truncated with a WARNING and a status flag.

        Only the test budget is reduced; training data loads in full.
        """
        train_csv = _timeseries_csv(n_rows=MIN_VALID_RECORDS + 10)
        test_csv = _timeseries_csv(n_rows=MIN_VALID_RECORDS + 10)

        call_count = 0

        def get_object_side_effect(**kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return {"Body": io.BytesIO(train_csv.encode("utf-8"))}
            return {"Body": io.BytesIO(test_csv.encode("utf-8"))}

        sampled_test = _make_test_artifact(tmp_path)

        with mock.patch.dict(sampling.PRESET_TEST_DATA_MAX_SIZE_BYTES, {"speed": 1000}):
            with caplog.at_level("WARNING"):
                with _mock_boto3_and_pandas(get_object_side_effect=get_object_side_effect):
                    timeseries_data_loader.python_func(
                        file_key="train.csv",
                        bucket_name="b",
                        workspace_path=str(tmp_path),
                        target="target",
                        id_column="item_id",
                        timestamp_column="timestamp",
                        sampled_test_dataset=sampled_test,
                        test_data_bucket_name="test-bucket",
                        test_data_file_key="test.csv",
                    )

        assert "was truncated" in caplog.text
        payload = json.loads((tmp_path / "component_status" / "component_status.json").read_text())
        stages = {stage["id"]: stage for stage in payload["stages"]}
        assert stages["split_and_export"]["metrics"]["truncated"] is True
        assert stages["split_and_export"]["metrics"]["test_rows"] > 0
        assert _read_csv_rows(sampled_test.path)[-1]["target"] == "109"
        profile = [
            json.loads(line)
            for line in (tmp_path / "component_status" / "test_series_profile.jsonl").read_text().splitlines()
        ]
        assert profile[0]["retained_max_timestamp"] == profile[0]["source_max_timestamp"]
        assert stages["split_and_export"]["status"]["state"] == "completed"

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    @pytest.mark.parametrize("bad_key", ["/test.csv", "data/test.csv/", "data//test.csv"])
    def test_user_test_data_rejects_malformed_s3_key(self, tmp_path, bad_key):
        """Keys with a leading/trailing '/' or an empty path segment are rejected up front."""
        train_csv = _timeseries_csv(n_rows=MIN_VALID_RECORDS + 10)
        sampled_test = _make_test_artifact(tmp_path)

        with _mock_boto3_and_pandas(get_object_return={"Body": io.BytesIO(train_csv.encode("utf-8"))}):
            with pytest.raises(ValueError, match="must be a valid S3 object key"):
                timeseries_data_loader.python_func(
                    file_key="train.csv",
                    bucket_name="b",
                    workspace_path=str(tmp_path),
                    target="target",
                    id_column="item_id",
                    timestamp_column="timestamp",
                    sampled_test_dataset=sampled_test,
                    test_data_bucket_name="test-bucket",
                    test_data_file_key=bad_key,
                )

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_user_test_data_params_are_stripped(self, tmp_path):
        """Surrounding whitespace is stripped before the S3 request is issued."""
        train_csv = _timeseries_csv(n_rows=MIN_VALID_RECORDS + 10)
        test_csv = _pad_timeseries_csv(
            "item_id,timestamp,target,feature\nseries-1,2025-01-01,100,1000\n",
            min_rows=MIN_VALID_RECORDS + 1,
        )

        call_count = 0

        def get_object_side_effect(**kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return {"Body": io.BytesIO(train_csv.encode("utf-8"))}
            return {"Body": io.BytesIO(test_csv.encode("utf-8"))}

        sampled_test = _make_test_artifact(tmp_path)

        with _mock_boto3_and_pandas(get_object_side_effect=get_object_side_effect) as mock_s3:
            timeseries_data_loader.python_func(
                file_key="train.csv",
                bucket_name="b",
                workspace_path=str(tmp_path),
                target="target",
                id_column="item_id",
                timestamp_column="timestamp",
                sampled_test_dataset=sampled_test,
                test_data_bucket_name="  test-bucket  ",
                test_data_file_key="  test.csv  ",
            )

        test_call = mock_s3.get_object.call_args_list[1]
        assert test_call.kwargs["Bucket"] == "test-bucket"
        assert test_call.kwargs["Key"] == "test.csv"

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_user_test_data_duplicate_keys_are_deduplicated(self, tmp_path):
        """Duplicate ``(item_id, timestamp)`` rows in the test data collapse to the last one."""
        train_csv = _timeseries_csv(n_rows=MIN_VALID_RECORDS + 10)
        test_csv = (
            "item_id,timestamp,target,feature\n"
            "series-1,2025-01-01,100,1000\n"
            "series-1,2025-01-01,111,1111\n"
            "series-1,2025-01-02,200,2000\n"
        )

        call_count = 0

        def get_object_side_effect(**kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return {"Body": io.BytesIO(train_csv.encode("utf-8"))}
            return {"Body": io.BytesIO(test_csv.encode("utf-8"))}

        sampled_test = _make_test_artifact(tmp_path)

        with _mock_boto3_and_pandas(get_object_side_effect=get_object_side_effect):
            timeseries_data_loader.python_func(
                file_key="train.csv",
                bucket_name="b",
                workspace_path=str(tmp_path),
                target="target",
                id_column="item_id",
                timestamp_column="timestamp",
                sampled_test_dataset=sampled_test,
                test_data_bucket_name="test-bucket",
                test_data_file_key="test.csv",
            )

        rows = _read_csv_rows(sampled_test.path)
        assert len(rows) == 2
        by_timestamp = {str(row["timestamp"])[:10]: row["target"] for row in rows}
        assert by_timestamp == {"2025-01-01": "111", "2025-01-02": "200"}

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_user_test_data_no_shared_series_raises(self, tmp_path):
        """A test dataset whose series are all absent from the training data is rejected."""
        train_csv = _timeseries_csv(n_rows=MIN_VALID_RECORDS + 10)
        test_csv = "item_id,timestamp,target,feature\nseries-99,2025-01-01,100,1000\nseries-99,2025-01-02,200,2000\n"

        call_count = 0

        def get_object_side_effect(**kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return {"Body": io.BytesIO(train_csv.encode("utf-8"))}
            return {"Body": io.BytesIO(test_csv.encode("utf-8"))}

        sampled_test = _make_test_artifact(tmp_path)

        with _mock_boto3_and_pandas(get_object_side_effect=get_object_side_effect):
            with pytest.raises(ValueError, match="shares no 'item_id' values with the training data"):
                timeseries_data_loader.python_func(
                    file_key="train.csv",
                    bucket_name="b",
                    workspace_path=str(tmp_path),
                    target="target",
                    id_column="item_id",
                    timestamp_column="timestamp",
                    sampled_test_dataset=sampled_test,
                    test_data_bucket_name="test-bucket",
                    test_data_file_key="test.csv",
                )

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_user_test_data_series_shorter_than_prediction_length_raises(self, tmp_path):
        """A test series with fewer rows than ``prediction_length`` cannot be scored."""
        train_csv = _timeseries_csv(n_rows=MIN_VALID_RECORDS + 10)
        test_csv = "item_id,timestamp,target,feature\nseries-1,2025-01-01,100,1000\nseries-1,2025-01-02,200,2000\n"

        call_count = 0

        def get_object_side_effect(**kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return {"Body": io.BytesIO(train_csv.encode("utf-8"))}
            return {"Body": io.BytesIO(test_csv.encode("utf-8"))}

        sampled_test = _make_test_artifact(tmp_path)

        with _mock_boto3_and_pandas(get_object_side_effect=get_object_side_effect):
            with pytest.raises(ValueError, match=r"too short for prediction_length \(5\)"):
                timeseries_data_loader.python_func(
                    file_key="train.csv",
                    bucket_name="b",
                    workspace_path=str(tmp_path),
                    target="target",
                    id_column="item_id",
                    timestamp_column="timestamp",
                    sampled_test_dataset=sampled_test,
                    prediction_length=5,
                    test_data_bucket_name="test-bucket",
                    test_data_file_key="test.csv",
                )

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_user_test_data_missing_known_covariate_raises(self, tmp_path):
        """A test dataset missing a declared known covariate fails before training starts."""
        train_csv = _timeseries_csv(n_rows=MIN_VALID_RECORDS + 10)
        test_csv = "item_id,timestamp,target\nseries-1,2025-01-01,100\nseries-1,2025-01-02,200\n"

        call_count = 0

        def get_object_side_effect(**kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return {"Body": io.BytesIO(train_csv.encode("utf-8"))}
            return {"Body": io.BytesIO(test_csv.encode("utf-8"))}

        sampled_test = _make_test_artifact(tmp_path)

        with _mock_boto3_and_pandas(get_object_side_effect=get_object_side_effect):
            with pytest.raises(ValueError, match="Missing known covariate column"):
                timeseries_data_loader.python_func(
                    file_key="train.csv",
                    bucket_name="b",
                    workspace_path=str(tmp_path),
                    target="target",
                    id_column="item_id",
                    timestamp_column="timestamp",
                    sampled_test_dataset=sampled_test,
                    known_covariates_names=["feature"],
                    test_data_bucket_name="test-bucket",
                    test_data_file_key="test.csv",
                )

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_invalid_prediction_length_raises(self, tmp_path):
        """A non-positive ``prediction_length`` is rejected."""
        train_csv = _timeseries_csv(n_rows=MIN_VALID_RECORDS + 10)
        sampled_test = _make_test_artifact(tmp_path)

        with _mock_boto3_and_pandas(get_object_return={"Body": io.BytesIO(train_csv.encode("utf-8"))}):
            with pytest.raises(ValueError, match="prediction_length must be greater than 0"):
                timeseries_data_loader.python_func(
                    file_key="train.csv",
                    bucket_name="b",
                    workspace_path=str(tmp_path),
                    target="target",
                    id_column="item_id",
                    timestamp_column="timestamp",
                    sampled_test_dataset=sampled_test,
                    prediction_length=0,
                )

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_user_test_data_unparseable_timestamps_raise(self, tmp_path):
        """Test data with unparseable timestamps fails during cleansing timestamp validation."""
        train_csv = _timeseries_csv(n_rows=MIN_VALID_RECORDS + 10)
        # Test data with unparseable timestamps -> timestamp parsing fails in _clean_timeseries_dataframe
        test_csv = "item_id,timestamp,target,feature\nseries-1,not-a-date,100,1000\nseries-1,also-bad,200,2000\n"

        call_count = 0

        def get_object_side_effect(**kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return {"Body": io.BytesIO(train_csv.encode("utf-8"))}
            return {"Body": io.BytesIO(test_csv.encode("utf-8"))}

        sampled_test = _make_test_artifact(tmp_path)

        with _mock_boto3_and_pandas(get_object_side_effect=get_object_side_effect):
            with pytest.raises(ValueError, match="could not be parsed"):
                timeseries_data_loader.python_func(
                    file_key="train.csv",
                    bucket_name="b",
                    workspace_path=str(tmp_path),
                    target="target",
                    id_column="item_id",
                    timestamp_column="timestamp",
                    sampled_test_dataset=sampled_test,
                    test_data_bucket_name="test-bucket",
                    test_data_file_key="test.csv",
                )

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_user_test_data_in_two_column_mode_injects_synthetic_id(self, tmp_path):
        """Two-column (synthetic-id) mode accepts a two-column test CSV.

        The user cannot supply ``__synthetic_item_id`` -- the training path rejects it as
        reserved -- so the loader must inject it into the test frame rather than demand it.
        """
        train_csv = _two_column_timeseries_csv(n_rows=MIN_VALID_RECORDS + 10)
        test_csv = "timestamp,target\n2025-01-01,100\n2025-01-02,200\n2025-01-03,300\n"

        call_count = 0

        def get_object_side_effect(**kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return {"Body": io.BytesIO(train_csv.encode("utf-8"))}
            return {"Body": io.BytesIO(test_csv.encode("utf-8"))}

        sampled_test = _make_test_artifact(tmp_path)

        with _mock_boto3_and_pandas(get_object_side_effect=get_object_side_effect):
            result = timeseries_data_loader.python_func(
                file_key="train.csv",
                bucket_name="b",
                workspace_path=str(tmp_path),
                target="target",
                id_column="",
                timestamp_column="timestamp",
                sampled_test_dataset=sampled_test,
                test_data_bucket_name="test-bucket",
                test_data_file_key="test.csv",
            )

        assert result.uses_synthetic_id is True
        assert result.effective_id_column == "__synthetic_item_id"
        test_rows = _read_csv_rows(sampled_test.path)
        assert len(test_rows) == 3
        assert {row["__synthetic_item_id"] for row in test_rows} == {"item_0"}

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_user_test_data_series_of_exactly_prediction_length_raises(self, tmp_path):
        """A series with exactly ``prediction_length`` rows leaves no history to forecast from.

        AutoGluon reserves the last ``prediction_length`` steps as ground truth and needs at
        least one observation before them, so this must fail here, not hours later in
        ``leaderboard()``.
        """
        train_csv = _timeseries_csv(n_rows=MIN_VALID_RECORDS + 10)
        test_csv = "item_id,timestamp,target,feature\nseries-1,2025-01-01,100,1000\nseries-1,2025-01-02,200,2000\n"

        call_count = 0

        def get_object_side_effect(**kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return {"Body": io.BytesIO(train_csv.encode("utf-8"))}
            return {"Body": io.BytesIO(test_csv.encode("utf-8"))}

        sampled_test = _make_test_artifact(tmp_path)

        with _mock_boto3_and_pandas(get_object_side_effect=get_object_side_effect):
            with pytest.raises(ValueError, match=r"too short for prediction_length \(2\)"):
                timeseries_data_loader.python_func(
                    file_key="train.csv",
                    bucket_name="b",
                    workspace_path=str(tmp_path),
                    target="target",
                    id_column="item_id",
                    timestamp_column="timestamp",
                    prediction_length=2,
                    sampled_test_dataset=sampled_test,
                    test_data_bucket_name="test-bucket",
                    test_data_file_key="test.csv",
                )

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_user_test_data_partial_read_fails_closed(self, tmp_path):
        """A mid-stream read error on test data fails instead of yielding a partial holdout.

        Returning the rows read so far would have evaluation report metrics on an arbitrary
        prefix with ``truncated: False``, i.e. as if the set were complete.
        """
        train_csv = _timeseries_csv(n_rows=MIN_VALID_RECORDS + 10)
        test_csv = "item_id,timestamp,target,feature\nseries-1,2025-01-01,100,1000\nseries-1,2025-01-02,200,2000\n"

        call_count = 0

        def get_object_side_effect(**kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return {"Body": io.BytesIO(train_csv.encode("utf-8"))}
            return {"Body": io.BytesIO(test_csv.encode("utf-8"))}

        real_read_csv = pd.read_csv
        read_calls = 0

        def flaky_read_csv(stream, chunksize=None, **kwargs):
            """Read the training CSV normally; fail the test CSV after its chunks are read."""
            nonlocal read_calls
            read_calls += 1
            if read_calls == 1 or chunksize is None:
                return real_read_csv(stream, chunksize=chunksize, **kwargs)

            def _chunks():
                yield from real_read_csv(stream, chunksize=chunksize, **kwargs)
                raise OSError("connection reset by peer")

            class Reader:
                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def __iter__(self):
                    return self

                def __next__(self):
                    return next(self.iterator)

            reader = Reader()
            reader.iterator = _chunks()
            return reader

        sampled_test = _make_test_artifact(tmp_path)

        with _mock_boto3_module(get_object_side_effect=get_object_side_effect):
            with mock.patch.object(pd, "read_csv", flaky_read_csv):
                with pytest.raises(ValueError, match="Failed to load user-provided test dataset"):
                    timeseries_data_loader.python_func(
                        file_key="train.csv",
                        bucket_name="b",
                        workspace_path=str(tmp_path),
                        target="target",
                        id_column="item_id",
                        timestamp_column="timestamp",
                        sampled_test_dataset=sampled_test,
                        test_data_bucket_name="test-bucket",
                        test_data_file_key="test.csv",
                    )


@mock.patch.dict(os.environ, mocked_env_variables, clear=True)
def test_large_shuffled_panel_reads_s3_once_and_keeps_latest_per_id(tmp_path):
    """Exercise CSV parsing, cross-chunk sampling, typed splits and status together."""
    rows = [
        {"item_id": series, "timestamp": _date_from_day_offset(i), "target": i}
        for series in ("001", "01")
        for i in range(400)
    ]
    source = pd.DataFrame(rows).sample(frac=1, random_state=9)
    body = io.BytesIO(source.to_csv(index=False).encode())
    sampled_test = _make_test_artifact(tmp_path)
    with (
        mock.patch.dict(sampling.PRESET_MAX_SIZE_BYTES, {"speed": 15_000}),
        mock.patch.object(sampling, "PANDAS_CHUNK_SIZE", 13),
        _mock_boto3_module(get_object_return={"Body": body}) as client,
    ):
        result = timeseries_data_loader.python_func(
            file_key="panel.csv",
            bucket_name="b",
            workspace_path=str(tmp_path),
            target="target",
            id_column="item_id",
            timestamp_column="timestamp",
            sampled_test_dataset=sampled_test,
        )
    assert body.closed
    client.get_object.assert_called_once_with(Bucket="b", Key="panel.csv")
    assert result.sample_config["scanned_rows"] == 800
    assert result.sample_config["sampled_in_memory_bytes"] <= 15_000
    test = pd.read_parquet(sampled_test.path)
    assert test.groupby("item_id")["target"].max().to_dict() == {"001": 399, "01": 399}
    assert not list(tmp_path.glob("timeseries-sampling-*"))


@mock.patch.dict(os.environ, mocked_env_variables, clear=True)
def test_invalid_timestamp_after_budget_exhaustion_fails(tmp_path):
    """Validation covers the source suffix that the former head sampler never read."""
    csv_body = _timeseries_csv(200) + "series-1,not-a-date,200,0\n"
    with (
        mock.patch.dict(sampling.PRESET_MAX_SIZE_BYTES, {"speed": 15_000}),
        mock.patch.object(sampling, "PANDAS_CHUNK_SIZE", 31),
        pytest.raises(ValueError, match="could not be parsed"),
    ):
        _run_loader(tmp_path, csv_body)
    assert not list(tmp_path.glob("timeseries-sampling-*"))


def _panel_frame(rows_per_series=60, series=("series-1", "series-2")):
    """Deterministic panel: string ids, typed datetime timestamps, int targets."""
    frames = []
    for index, series_id in enumerate(series):
        base = index * 1000
        frames.append(
            pd.DataFrame(
                {
                    "item_id": [series_id] * rows_per_series,
                    "timestamp": pd.date_range("2024-01-01", periods=rows_per_series, freq="D"),
                    "target": [base + i for i in range(rows_per_series)],
                    "feature": [i * 10 for i in range(rows_per_series)],
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _parquet_bytes(frame, compression="snappy"):
    """Serialize a dataframe to an in-memory Parquet file."""
    buffer = io.BytesIO()
    frame.to_parquet(buffer, index=False, compression=compression)
    return buffer.getvalue()


@contextmanager
def _mock_boto3_parquet(payloads):
    """Serve S3 objects by key, including ranged GETs for format detection."""
    with _mock_boto3_module() as mock_s3:
        mock_s3.head_object.side_effect = lambda *, Bucket, Key: {"ContentLength": len(payloads[Key])}

        def get_object(*, Bucket, Key, Range=None):
            payload = payloads[Key]
            return {"Body": io.BytesIO(payload[:4] if Range else payload), "ContentLength": len(payload)}

        mock_s3.get_object.side_effect = get_object
        yield mock_s3


class TestParquetInput:
    """Parquet sources load, split, and validate exactly like CSV sources."""

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    @pytest.mark.parametrize("compression", ["snappy", "gzip", "lz4", "zstd", "brotli"])
    def test_parquet_panel_with_datetime_column(self, tmp_path, compression):
        """A valid Parquet panel trains-ready splits; typed timestamps skip the numeric-year probe."""
        frame = _panel_frame()
        sampled_test = _make_test_artifact(tmp_path)

        with _mock_boto3_parquet({"ts.parquet": _parquet_bytes(frame, compression)}) as mock_s3:
            result = timeseries_data_loader.python_func(
                file_key="ts.parquet",
                bucket_name="b",
                workspace_path=str(tmp_path),
                target="target",
                id_column="item_id",
                timestamp_column="timestamp",
                sampled_test_dataset=sampled_test,
            )

        mock_s3.get_object.assert_called_once_with(Bucket="b", Key="ts.parquet")

        assert result.sample_config["source_format"] == "parquet"
        assert result.sample_config["total_rows_loaded"] == 120
        selection = pd.read_parquet(result.models_selection_train_data_path)
        extra = pd.read_parquet(result.extra_train_data_path)
        test = pd.read_parquet(sampled_test.path)
        # Per-series temporal split: 48/12 per series, then 14/34 of the train rows.
        assert len(selection) == 28
        assert len(extra) == 68
        assert len(test) == 24
        assert pd.api.types.is_datetime64_ns_dtype(test["timestamp"])
        assert test.groupby("item_id")["target"].max().to_dict() == {"series-1": 59, "series-2": 1059}

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_extensionless_parquet_detected_by_magic_bytes(self, tmp_path):
        """A Parquet file without a Parquet extension is sniffed via a ranged GET and staged."""
        payload = _parquet_bytes(_panel_frame())
        sampled_test = _make_test_artifact(tmp_path)

        with _mock_boto3_parquet({"ts-export": payload}) as mock_s3:
            result = timeseries_data_loader.python_func(
                file_key="ts-export",
                bucket_name="b",
                workspace_path=str(tmp_path),
                target="target",
                id_column="item_id",
                timestamp_column="timestamp",
                sampled_test_dataset=sampled_test,
            )

        assert mock_s3.get_object.call_args_list[0].kwargs["Range"] == "bytes=0-3"
        assert result.sample_config["source_format"] == "parquet"

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    @pytest.mark.parametrize("start", ["1600-01-01", "2500-01-01"])
    @pytest.mark.parametrize("max_bytes", [12_000, 100 * 1024**2], ids=["spill-budget", "in-memory-budget"])
    def test_parquet_timestamps_outside_nanosecond_range_are_rejected(self, tmp_path, start, max_bytes):
        """Reject timestamps that would overflow the sampler's nanosecond keys."""
        frame = _panel_frame(100)
        frame["timestamp"] = pd.date_range(start, periods=len(frame), freq="D", unit="us")
        sampled_test = _make_test_artifact(tmp_path)

        with (
            mock.patch.dict(sampling.PRESET_MAX_SIZE_BYTES, {"speed": max_bytes}),
            _mock_boto3_parquet({"ts.parquet": _parquet_bytes(frame)}),
            pytest.raises(ValueError, match=r"Column 'timestamp'.*outside the supported nanosecond range"),
        ):
            timeseries_data_loader.python_func(
                file_key="ts.parquet",
                bucket_name="b",
                workspace_path=str(tmp_path),
                target="target",
                id_column="item_id",
                timestamp_column="timestamp",
                sampled_test_dataset=sampled_test,
            )

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_parquet_numeric_fractional_year_timestamps(self, tmp_path):
        """Numeric fractional-year timestamps kept as floats keep working through Parquet."""
        frame = pd.DataFrame(
            {
                "item_id": ["series-1"] * 120,
                "timestamp": [2020.0 + i / 12 for i in range(120)],
                "target": list(range(120)),
            }
        )
        sampled_test = _make_test_artifact(tmp_path)

        with _mock_boto3_parquet({"ts.parquet": _parquet_bytes(frame)}):
            result = timeseries_data_loader.python_func(
                file_key="ts.parquet",
                bucket_name="b",
                workspace_path=str(tmp_path),
                target="target",
                id_column="item_id",
                timestamp_column="timestamp",
                sampled_test_dataset=sampled_test,
            )

        assert result.sample_config["source_format"] == "parquet"
        assert result.sample_config["total_rows_loaded"] == 120
        assert pd.read_parquet(sampled_test.path)["target"].max() == 119

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_csv_and_parquet_inputs_produce_identical_outputs(self, tmp_path):
        """The same panel as CSV and as Parquet yields row-for-row identical splits."""
        frame = _panel_frame()

        csv_run = tmp_path / "csv-run"
        csv_run.mkdir()
        csv_result, csv_artifact = _run_loader(csv_run, frame.to_csv(index=False))

        parquet_run = tmp_path / "parquet-run"
        parquet_run.mkdir()
        parquet_artifact = _make_test_artifact(parquet_run)
        with _mock_boto3_parquet({"ts.parquet": _parquet_bytes(frame)}):
            parquet_result = timeseries_data_loader.python_func(
                file_key="ts.parquet",
                bucket_name="b",
                workspace_path=str(parquet_run),
                target="target",
                id_column="item_id",
                timestamp_column="timestamp",
                sampled_test_dataset=parquet_artifact,
            )

        assert csv_result.sample_config["source_format"] == "csv"
        assert parquet_result.sample_config["source_format"] == "parquet"
        assert csv_result.sample_config["total_rows_loaded"] == parquet_result.sample_config["total_rows_loaded"]
        for csv_path, parquet_path in (
            (csv_artifact.path, parquet_artifact.path),
            (csv_result.models_selection_train_data_path, parquet_result.models_selection_train_data_path),
            (csv_result.extra_train_data_path, parquet_result.extra_train_data_path),
        ):
            pd.testing.assert_frame_equal(pd.read_parquet(csv_path), pd.read_parquet(parquet_path))

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_user_parquet_test_data_happy_path(self, tmp_path):
        """A user-provided Parquet test dataset replaces the holdout split."""
        train = _panel_frame()
        test = _panel_frame(rows_per_series=10)
        payloads = {"train.parquet": _parquet_bytes(train), "test.parquet": _parquet_bytes(test)}
        sampled_test = _make_test_artifact(tmp_path)

        with _mock_boto3_parquet(payloads):
            result = timeseries_data_loader.python_func(
                file_key="train.parquet",
                bucket_name="b",
                workspace_path=str(tmp_path),
                target="target",
                id_column="item_id",
                timestamp_column="timestamp",
                sampled_test_dataset=sampled_test,
                test_data_bucket_name="test-bucket",
                test_data_file_key="test.parquet",
            )

        assert result.split_config["test_size"] == 0.0
        written_test = pd.read_parquet(sampled_test.path)
        assert len(written_test) == 20
        # No primary holdout: all training rows are split between selection and extra.
        selection = pd.read_parquet(result.models_selection_train_data_path)
        extra = pd.read_parquet(result.extra_train_data_path)
        assert len(selection) + len(extra) == 120

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_two_column_parquet_uses_synthetic_id(self, tmp_path):
        """Single-series Parquet input (timestamp + target) injects the synthetic id like CSV."""
        frame = pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=120, freq="D"),
                "target": list(range(120)),
            }
        )
        sampled_test = _make_test_artifact(tmp_path)

        with _mock_boto3_parquet({"ts.parquet": _parquet_bytes(frame)}):
            result = timeseries_data_loader.python_func(
                file_key="ts.parquet",
                bucket_name="b",
                workspace_path=str(tmp_path),
                target="target",
                id_column="",
                timestamp_column="timestamp",
                sampled_test_dataset=sampled_test,
            )

        assert result.uses_synthetic_id is True
        assert result.effective_id_column == "__synthetic_item_id"
        written_test = pd.read_parquet(sampled_test.path)
        assert set(written_test.columns) == {"__synthetic_item_id", "timestamp", "target"}

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_csv_train_with_parquet_user_test_data(self, tmp_path):
        """Formats are detected per source: CSV training data with a Parquet test dataset."""
        train = _panel_frame()
        test = _panel_frame(rows_per_series=10)
        payloads = {"train.csv": train.to_csv(index=False).encode("utf-8"), "test.parquet": _parquet_bytes(test)}
        sampled_test = _make_test_artifact(tmp_path)

        with _mock_boto3_parquet(payloads):
            result = timeseries_data_loader.python_func(
                file_key="train.csv",
                bucket_name="b",
                workspace_path=str(tmp_path),
                target="target",
                id_column="item_id",
                timestamp_column="timestamp",
                sampled_test_dataset=sampled_test,
                test_data_bucket_name="test-bucket",
                test_data_file_key="test.parquet",
            )

        assert result.sample_config["source_format"] == "csv"
        assert result.sample_config["test_sampling"]["source_format"] == "parquet"
        assert result.split_config["test_size"] == 0.0
        assert len(pd.read_parquet(sampled_test.path)) == 20

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_parquet_float_item_ids_normalized_to_string(self, tmp_path):
        """Float64 item ids pass every loader check but AutoGluon rejects them; they become strings.

        CSV sources read the id column as strings (the loader's dtype policy), so
        Parquet's preserved float64 dtype would produce artifacts AutoGluon refuses
        (item_id must be integer or string) and diverge from the CSV behavior.
        """
        frame = _panel_frame()
        frame["item_id"] = frame["item_id"].map({"series-1": 1.0, "series-2": 2.5})
        sampled_test = _make_test_artifact(tmp_path)

        with _mock_boto3_parquet({"ts.parquet": _parquet_bytes(frame)}):
            result = timeseries_data_loader.python_func(
                file_key="ts.parquet",
                bucket_name="b",
                workspace_path=str(tmp_path),
                target="target",
                id_column="item_id",
                timestamp_column="timestamp",
                sampled_test_dataset=sampled_test,
            )

        for artifact_path in (sampled_test.path, result.models_selection_train_data_path, result.extra_train_data_path):
            item_ids = pd.read_parquet(artifact_path)["item_id"]
            assert item_ids.map(type).eq(str).all()
            assert set(item_ids) == {"1", "2.5"}

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    @pytest.mark.parametrize("parquet_is_training", [False, True])
    @pytest.mark.parametrize(
        ("csv_ids", "parquet_ids", "expected_ids"),
        [
            pytest.param(("1", "2"), (1.0, 2.0), {"1", "2"}, id="integer-text"),
            pytest.param(("1.0", "-0.00"), (1.0, -0.0), {"1", "0"}, id="float-text"),
            pytest.param(("001", "01"), ("001", "01"), {"001", "01"}, id="leading-zeros"),
        ],
    )
    def test_mixed_csv_parquet_item_ids_match(self, tmp_path, parquet_is_training, csv_ids, parquet_ids, expected_ids):
        """Both formats resolve the same series IDs in either direction."""
        train = _panel_frame()
        test = _panel_frame(rows_per_series=10)
        parquet_frame, csv_frame = (train, test) if parquet_is_training else (test, train)
        parquet_frame["item_id"] = parquet_frame["item_id"].map(dict(zip(("series-1", "series-2"), parquet_ids)))
        csv_frame["item_id"] = csv_frame["item_id"].map(dict(zip(("series-1", "series-2"), csv_ids)))
        payloads = {
            "data.csv": csv_frame.to_csv(index=False).encode("utf-8"),
            "data.parquet": _parquet_bytes(parquet_frame),
        }
        train_key, test_key = ("data.parquet", "data.csv") if parquet_is_training else ("data.csv", "data.parquet")
        sampled_test = _make_test_artifact(tmp_path)

        with _mock_boto3_parquet(payloads):
            result = timeseries_data_loader.python_func(
                file_key=train_key,
                bucket_name="b",
                workspace_path=str(tmp_path),
                target="target",
                id_column="item_id",
                timestamp_column="timestamp",
                sampled_test_dataset=sampled_test,
                test_data_bucket_name="test-bucket",
                test_data_file_key=test_key,
            )

        written_test = pd.read_parquet(sampled_test.path)
        assert set(written_test["item_id"]) == expected_ids
        selection = pd.read_parquet(result.models_selection_train_data_path)
        assert set(selection["item_id"]) == expected_ids

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    @pytest.mark.parametrize("colliding_format", ["csv", "parquet"])
    @pytest.mark.parametrize("collision_in_test", [False, True])
    def test_rejects_item_id_normalization_collision_across_chunks(self, tmp_path, colliding_format, collision_in_test):
        """Reject two distinct IDs in one source before their observations can be merged."""
        csv_ids = ("1", "1.0") if colliding_format == "csv" else ("1", "2")
        parquet_ids = ("1", "1.0") if colliding_format == "parquet" else ("1", "2")
        payloads = {
            "panel.csv": _panel_frame(100, csv_ids).to_csv(index=False).encode("utf-8"),
            "panel.parquet": _parquet_bytes(_panel_frame(100, parquet_ids)),
        }
        colliding_key = f"panel.{colliding_format}"
        other_key = "panel.parquet" if colliding_format == "csv" else "panel.csv"
        train_key, test_key = (other_key, colliding_key) if collision_in_test else (colliding_key, other_key)
        sampled_test = _make_test_artifact(tmp_path)

        # Each original ID occupies ten separate chunks before the next ID starts.
        with (
            mock.patch.object(sampling, "PANDAS_CHUNK_SIZE", 10),
            _mock_boto3_parquet(payloads),
            pytest.raises(ValueError, match=r"ID normalization collision.*'item_id'"),
        ):
            timeseries_data_loader.python_func(
                file_key=train_key,
                bucket_name="b",
                workspace_path=str(tmp_path),
                target="target",
                id_column="item_id",
                timestamp_column="timestamp",
                sampled_test_dataset=sampled_test,
                test_data_bucket_name="test-bucket",
                test_data_file_key=test_key,
            )

        assert not Path(sampled_test.path).exists()
        assert not list((tmp_path / "datasets").glob("*.parquet"))

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_csv_only_preserves_decimal_text_item_ids(self, tmp_path):
        """CSV-only runs keep integer and decimal spellings as distinct series."""
        frame = _panel_frame()
        frame["item_id"] = frame["item_id"].map({"series-1": "1", "series-2": "1.0"})

        _, sampled_test = _run_loader(tmp_path, frame.to_csv(index=False))

        assert set(pd.read_parquet(sampled_test.path)["item_id"]) == {"1", "1.0"}


class TestCorruptParquetRejected:
    """Corrupted or malformed Parquet sources fail fast with descriptive errors and no outputs."""

    @staticmethod
    def _assert_no_outputs(tmp_path, sampled_test):
        """No split artifacts or sampler scratch may remain after a rejected load."""
        datasets_dir = tmp_path / "datasets"
        assert not datasets_dir.exists() or list(datasets_dir.glob("*")) == []
        assert not Path(sampled_test.path).exists()
        assert not list(tmp_path.glob("timeseries-sampling-*"))

    def _run_parquet_loader(self, tmp_path, payload, sampled_test):
        """Run the loader against a single staged Parquet payload."""
        with _mock_boto3_parquet({"ts.parquet": payload}):
            timeseries_data_loader.python_func(
                file_key="ts.parquet",
                bucket_name="b",
                workspace_path=str(tmp_path),
                target="target",
                id_column="item_id",
                timestamp_column="timestamp",
                sampled_test_dataset=sampled_test,
            )

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_non_parquet_bytes_named_parquet_rejected(self, tmp_path):
        """A CSV payload renamed to .parquet is rejected naming the file and the problem."""
        sampled_test = _make_test_artifact(tmp_path)
        with pytest.raises(ValueError) as exc_info:
            self._run_parquet_loader(tmp_path, b"item_id,timestamp,target\nseries-1,2024-01-01,5\n", sampled_test)

        message = str(exc_info.value)
        assert "s3://b/ts.parquet" in message
        assert "is not a valid Parquet file" in message
        assert "does not start with the Parquet magic bytes" in message
        self._assert_no_outputs(tmp_path, sampled_test)

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_truncated_parquet_rejected(self, tmp_path):
        """A Parquet file cut short is rejected with a truncation-specific message."""
        payload = _parquet_bytes(_panel_frame())
        sampled_test = _make_test_artifact(tmp_path)
        with pytest.raises(ValueError) as exc_info:
            self._run_parquet_loader(tmp_path, payload[: len(payload) // 2], sampled_test)

        message = str(exc_info.value)
        assert "s3://b/ts.parquet" in message
        assert "appears truncated" in message
        self._assert_no_outputs(tmp_path, sampled_test)

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_empty_parquet_object_rejected(self, tmp_path):
        """A zero-byte Parquet upload is rejected naming the empty file."""
        sampled_test = _make_test_artifact(tmp_path)
        with pytest.raises(ValueError, match="is empty \\(0 bytes\\)"):
            self._run_parquet_loader(tmp_path, b"", sampled_test)

        self._assert_no_outputs(tmp_path, sampled_test)

    @mock.patch.dict(os.environ, mocked_env_variables, clear=True)
    def test_corrupt_parquet_test_data_wrapped_as_test_dataset_error(self, tmp_path):
        """Corrupt Parquet test data fails with the distinguishable test-dataset error."""
        train = _panel_frame()
        payloads = {
            "train.parquet": _parquet_bytes(train),
            "test.parquet": b"definitely not parquet",
        }
        sampled_test = _make_test_artifact(tmp_path)

        with _mock_boto3_parquet(payloads):
            with pytest.raises(ValueError) as exc_info:
                timeseries_data_loader.python_func(
                    file_key="train.parquet",
                    bucket_name="b",
                    workspace_path=str(tmp_path),
                    target="target",
                    id_column="item_id",
                    timestamp_column="timestamp",
                    sampled_test_dataset=sampled_test,
                    test_data_bucket_name="test-bucket",
                    test_data_file_key="test.parquet",
                )

        message = str(exc_info.value)
        assert "Failed to load user-provided test dataset from s3://test-bucket/test.parquet" in message
        assert "is not a valid Parquet file" in message
        self._assert_no_outputs(tmp_path, sampled_test)
