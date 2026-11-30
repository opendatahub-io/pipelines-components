"""Shared input-source helpers for the AutoML data loaders: format detection and Parquet reading.

Both AutoML data loaders (tabular and timeseries) historically read CSV sources
from S3. Parquet input support needs the same pieces in both loaders, so they
live here instead of being duplicated (see ``user_test_data.py`` and
``parquet_utils.py`` for the same rationale):

* **Format detection** (`detect_input_source_format`): decide ``parquet``
  vs ``csv`` from the object key's extension, sniffing the leading magic bytes
  through a ranged GET when the extension is inconclusive. Detection never
  raises: an inconclusive probe falls back to CSV, the loaders' historical
  behavior.
* **Staging** (`staged_parquet_source`): The Parquet footer sits at the end
  of the file, so the reader needs seekable access. The loaders download the
  complete object to local storage before sampling.
* **Chunked reading** (`iter_parquet_batches`): yield bounded pandas
  batches from a staged Parquet file, mirroring ``pd.read_csv(..., chunksize=)``
  so the loaders' samplers can consume either format the same way. Corrupted or
  malformed files raise `ParquetSourceError` with a message that names
  the file and the underlying problem.

PyArrow is imported only when reading Parquet. S3 operations use the client
provided by the loader.
"""

from __future__ import annotations

import errno
import logging
import os
import shutil
import tempfile
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path
from types import SimpleNamespace

logger = logging.getLogger(__name__)

# The magic bytes identify Parquet files and distinguish encrypted footers.
PARQUET_MAGIC = b"PAR1"
_ENCRYPTED_PARQUET_MAGIC = b"PARE"
PARQUET_SUFFIXES = (".parquet", ".pq")
CSV_SUFFIXES = (".csv", ".tsv", ".txt")

FORMAT_PARQUET = "parquet"
FORMAT_CSV = "csv"

# Staging budgets for Parquet sources, mirroring the loaders' existing local
# download limits: node-local (container ephemeral) storage for moderate
# objects, the pipeline workspace PVC for larger ones.
NODE_LOCAL_STAGING_MAX_BYTES = 2 * 1024**3  # 2 GiB
WORKSPACE_STAGING_MAX_BYTES = 16 * 1024**3  # 16 GiB

# Smallest structurally possible Parquet file: header magic + footer length
# field (4 bytes) + footer magic.
_MINIMUM_PARQUET_BYTES = 2 * len(PARQUET_MAGIC) + 4


class ParquetSourceError(ValueError):
    """A Parquet input could not be read because it is corrupted or malformed.

    Subclasses `ValueError` so loaders treat it like any other invalid
    input (including the user-test-data error wrapper), while samplers re-raise
    it verbatim instead of wrapping it in a generic CSV read error.
    """


def is_parquet_object_key(file_key: str) -> bool:
    """Return True when the S3 object key's extension identifies a Parquet file.

    Case-insensitive: ``Data.PARQUET`` and ``data.parquet`` are both Parquet
    keys. Extensions are a *hint* consumed by :func:`detect_input_source_format`;
    the file's magic bytes remain the authority once it is staged.
    """
    return (file_key or "").lower().endswith(PARQUET_SUFFIXES)


def detect_input_source_format(s3_client, bucket_name: str, file_key: str, *, component_logger=None) -> str:
    """Return ``FORMAT_PARQUET`` or ``FORMAT_CSV`` for the referenced S3 object.

    The object key's extension decides when it is conclusive (``.parquet`` /
    ``.pq`` vs ``.csv`` / ``.tsv`` / ``.txt``); keys with any other extension
    are sniffed by reading the first bytes through a ranged GET, so a valid
    Parquet file uploaded without a Parquet extension is still detected and
    trained from rather than failing with an opaque CSV parse error.
    The encrypted magic is confirmed with a second probe at the end of the file.

    Known CSV extensions skip the probe entirely, keeping the CSV request
    pattern byte-for-byte identical to the pre-Parquet loaders. A failed or
    inconclusive probe (store without Range support, permissions error, empty
    object) falls back to ``FORMAT_CSV`` and never raises: format detection
    must not turn a working CSV load into a failure.

    Args:
        s3_client: boto3 S3 client used only for the ranged sniff.
        bucket_name: S3 bucket name.
        file_key: S3 object key.
        component_logger: Loader logger; defaults to this module's logger.

    Returns:
        str: ``FORMAT_PARQUET`` or ``FORMAT_CSV``.
    """
    log = component_logger or logger
    if is_parquet_object_key(file_key):
        return FORMAT_PARQUET
    if (file_key or "").lower().endswith(CSV_SUFFIXES):
        return FORMAT_CSV

    magic_size = len(PARQUET_MAGIC)

    def _probe(byte_range):
        """Read the signature and detect responses that exceed the requested range."""
        response = s3_client.get_object(Bucket=bucket_name, Key=file_key, Range=byte_range)
        body = response["Body"]
        try:
            return body.read(magic_size + 1)
        finally:
            close = getattr(body, "close", None)
            if callable(close):
                close()

    try:
        leading = _probe(f"bytes=0-{magic_size - 1}")[:magic_size]
        # A CSV header such as PARENT can start with the encrypted signature.
        if leading == PARQUET_MAGIC or (
            leading == _ENCRYPTED_PARQUET_MAGIC and _probe(f"bytes=-{magic_size}") == _ENCRYPTED_PARQUET_MAGIC
        ):
            log.info(
                "Object %s has no Parquet extension but starts with the Parquet magic bytes; reading it as Parquet.",
                file_key,
            )
            return FORMAT_PARQUET
    except Exception as exc:  # noqa: BLE001 - detection must not break CSV loads
        log.info("Could not sniff the leading bytes of %s; assuming CSV: %s", file_key, exc)
    return FORMAT_CSV


@contextmanager
def staged_parquet_source(
    s3_client, bucket_name: str, file_key: str, *, workspace_dir=None, source_label=None, component_logger=None
):
    """Download a Parquet object to readable local storage; clean up on exit.

    Objects up to `NODE_LOCAL_STAGING_MAX_BYTES` (2 GiB) are staged on
    node-local temporary storage. Larger objects are staged on ``workspace_dir``
    (the pipeline's PVC workspace) up to `WORKSPACE_STAGING_MAX_BYTES`
    (16 GiB), matching the timeseries sampler's spool budget. When the size
    cannot be determined the object is staged node-local. Known sizes are
    checked against available disk space before downloading. The selected byte
    budget is enforced during transfer.

    S3 client errors propagate to the caller for TLS and ClientError handling.
    The staged file is removed on exit, including when sampling raises.

    Args:
        s3_client: boto3 S3 client used for ``head_object`` and ``get_object``.
        bucket_name: S3 bucket name.
        file_key: S3 object key.
        workspace_dir: Optional workspace directory (Path or str) used to stage
            objects too large for node-local storage.
        source_label: URI shown in error messages; defaults to
            ``s3://bucket_name/file_key``.
        component_logger: Loader logger; defaults to this module's logger.

    Yields:
        SimpleNamespace with ``path`` (local file), ``source_bytes`` (bytes written by the transfer), and
        ``staged_on_workspace`` (bool).

    Raises:
        ValueError: If the object exceeds the staging budget or there is
            insufficient space to stage it.
    """
    log = component_logger or logger
    label = source_label or f"s3://{bucket_name}/{file_key}"
    source_bytes = None
    try:
        response = s3_client.head_object(Bucket=bucket_name, Key=file_key)
        content_length = response.get("ContentLength") if hasattr(response, "get") else None
        if isinstance(content_length, int) and content_length >= 0:
            source_bytes = content_length
    except Exception as exc:  # noqa: BLE001 - the size probe is best effort
        log.info("Could not determine the size of %s; applying the node-local limit during transfer: %s", label, exc)

    if source_bytes is not None and source_bytes > WORKSPACE_STAGING_MAX_BYTES:
        raise ValueError(
            f"The Parquet file {label} is {source_bytes} bytes, above the "
            f"{WORKSPACE_STAGING_MAX_BYTES}-byte staging limit. Reduce or partition the dataset."
        )

    staging_dir = None
    if source_bytes is not None and source_bytes > NODE_LOCAL_STAGING_MAX_BYTES:
        if workspace_dir is None:
            raise ValueError(
                f"The Parquet file {label} is {source_bytes} bytes, above the "
                f"{NODE_LOCAL_STAGING_MAX_BYTES}-byte node-local staging budget, and no workspace "
                "directory is available for larger files."
            )
        staging_dir = Path(workspace_dir)

    staged_on_workspace = staging_dir is not None
    staging_limit = WORKSPACE_STAGING_MAX_BYTES if staged_on_workspace else NODE_LOCAL_STAGING_MAX_BYTES
    staging_location = "the pipeline workspace" if staged_on_workspace else "node-local temporary storage"
    with ExitStack() as cleanup:
        try:
            if staging_dir is not None:
                staging_dir.mkdir(parents=True, exist_ok=True)
            if source_bytes is not None:
                free_bytes = shutil.disk_usage(staging_dir or tempfile.gettempdir()).free
                if source_bytes > free_bytes:
                    raise ValueError(
                        f"Insufficient space to stage the Parquet file {label} on {staging_location}: "
                        f"{source_bytes} bytes required, {free_bytes} bytes available. "
                        "Reduce or partition the dataset, or provide more staging space."
                    )
            descriptor, path = tempfile.mkstemp(prefix="automl-parquet-", suffix=".parquet", dir=staging_dir)
            cleanup.callback(Path(path).unlink, missing_ok=True)
            os.close(descriptor)
            response = s3_client.get_object(Bucket=bucket_name, Key=file_key)
            with closing(response["Body"]) as body, open(path, "wb") as staged_file:
                written = 0
                while chunk := body.read(1024 * 1024):
                    if written + len(chunk) > staging_limit:
                        raise ValueError(
                            f"The Parquet file {label} exceeds the {staging_limit}-byte staging limit. "
                            "Reduce or partition the dataset."
                        )
                    written += staged_file.write(chunk)
        except OSError as exc:
            if exc.errno != errno.ENOSPC:
                raise
            raise ValueError(
                f"Insufficient space to stage the Parquet file {label} on {staging_location}. "
                "Reduce or partition the dataset, or provide more staging space."
            ) from exc
        yield SimpleNamespace(path=path, source_bytes=written, staged_on_workspace=staged_on_workspace)


def iter_parquet_batches(path, batch_rows: int, *, source_label=None, reject_nested_columns: bool = False):
    """Open a local Parquet file eagerly and yield its rows as pandas DataFrames.

    The header and footer are validated when called, before sampling starts.
    Row batches mirror ``pd.read_csv(..., chunksize=batch_rows)``: bounded by
    ``batch_rows`` and decoded lazily, so budget-driven samplers that stop early
    do not decode the whole file.

    Both the leading and trailing Parquet magic bytes are checked for precise
    diagnostics, then pyarrow validates the footer metadata and decodes row
    groups. Any failure raises `ParquetSourceError` naming the file and
    the underlying problem, so users see *why* the file was rejected rather
    than a bare pyarrow stack trace.

    Args:
        path: Local path of the Parquet file (as staged by
            :func:`staged_parquet_source`).
        batch_rows: Maximum number of rows per yielded dataframe.
        source_label: URI shown in error messages; defaults to ``str(path)``.
        reject_nested_columns: Require a flat schema for consumers that need scalar columns.

    Returns:
        Generator yielding one pandas DataFrame per batch. A structurally valid
        file with zero data rows yields nothing, matching pandas' behavior for
        a header-only CSV.

    Raises:
        ParquetSourceError: If the file is empty, is not Parquet, is truncated,
            cannot be decoded, or has nested columns when a flat schema is required.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq  # lazy: heavy native dependency, mocked in unit tests

    label = source_label or str(path)
    parquet_path = Path(path)
    size = parquet_path.stat().st_size
    if size == 0:
        raise ParquetSourceError(
            f"The Parquet file {label} is empty (0 bytes). "
            "The upload may have failed or the source file has no content. "
            "Provide a Parquet file with data rows, or upload the data as CSV."
        )
    if size < _MINIMUM_PARQUET_BYTES:
        raise ParquetSourceError(
            f"The Parquet file {label} is only {size} byte(s) and is too small to be a valid "
            "Parquet file. The file is corrupted or was truncated during upload. "
            "Re-upload a valid Parquet file, or convert the data to CSV."
        )

    with parquet_path.open("rb") as handle:
        header = handle.read(len(PARQUET_MAGIC))
        handle.seek(-len(PARQUET_MAGIC), os.SEEK_END)
        footer = handle.read(len(PARQUET_MAGIC))
    if _ENCRYPTED_PARQUET_MAGIC in (header, footer):
        raise ParquetSourceError(
            f"The Parquet file {label} has an encrypted footer. Re-export and upload an unencrypted Parquet file."
        )
    if header != PARQUET_MAGIC:
        raise ParquetSourceError(
            f"The file {label} is not a valid Parquet file: it does not start with the Parquet "
            f"magic bytes ({PARQUET_MAGIC!r}). The file is corrupted, or it is not Parquet at all "
            "(for example a CSV or text file renamed to .parquet). Re-export the data as Parquet "
            "(for example with pandas DataFrame.to_parquet), or upload it as CSV."
        )
    if footer != PARQUET_MAGIC:
        raise ParquetSourceError(
            f"The Parquet file {label} appears truncated: its footer magic bytes are missing or "
            "damaged. A Parquet file must end with the same four bytes it starts with, so the "
            "upload or transfer was cut short. Re-upload the complete file, or convert the data to CSV."
        )

    try:
        parquet_file = pq.ParquetFile(parquet_path)
    except Exception as exc:  # noqa: BLE001 - surface every pyarrow open failure uniformly
        raise ParquetSourceError(
            f"Failed to read the Parquet file {label}: the file is corrupted or malformed "
            "(damaged footer, unsupported Parquet version, or unreadable schema). "
            f"Underlying error: {exc}. Re-upload a valid Parquet file, or convert the data to CSV."
        ) from exc

    def _batches():
        try:
            if reject_nested_columns:
                nested_columns = [
                    f"{field.name!r} ({field.type})"
                    for field in parquet_file.schema_arrow
                    if pa.types.is_nested(getattr(field.type, "storage_type", field.type))
                ]
                if nested_columns:
                    raise ParquetSourceError(
                        f"The Parquet file {label} contains unsupported nested columns: "
                        f"{', '.join(nested_columns)}. Flatten these columns before exporting the dataset."
                    )
            # Enter the cleanup block before returning the iterator to the caller.
            yield
            for record_batch in parquet_file.iter_batches(batch_size=batch_rows):
                yield record_batch.to_pandas()
        except ParquetSourceError:
            raise
        except Exception as exc:  # noqa: BLE001 - surface every decode failure uniformly
            raise ParquetSourceError(
                f"Failed to read the Parquet file {label}: the file is corrupted or malformed "
                f"(a row group could not be decoded). Underlying error: {exc}. "
                "Re-upload a valid Parquet file, or convert the data to CSV."
            ) from exc
        finally:
            close = getattr(parquet_file, "close", None)
            if callable(close):
                close()

    batches = _batches()
    next(batches)
    return batches
