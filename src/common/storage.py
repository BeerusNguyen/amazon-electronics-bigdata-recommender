"""Paths that work for both local folders and cloud URIs such as ``gs://bucket/prefix``.

``pathlib.Path`` cannot hold a URI: ``Path("gs://bucket/x")`` collapses to ``gs:/bucket/x``.
``as_path`` keeps local paths as ``pathlib.Path`` (so local behaviour is unchanged) and wraps
URIs in ``RemotePath``, which offers the small subset of the ``Path`` API the pipeline uses.

``RemotePath`` reads and writes small files (JSON configs, metrics, manifests) through the Hadoop
FileSystem of the active SparkSession, so it needs no extra Python packages: on Dataproc the GCS
connector is already on the classpath. Large tables are still read and written by Spark itself.
"""
import io
from pathlib import Path, PurePosixPath


def is_uri(value) -> bool:
    """True for ``scheme://...`` strings (gs://, hdfs://, file://), False for plain local paths."""
    return "://" in str(value)


def as_path(value):
    """``argparse`` type and general factory: ``RemotePath`` for URIs, ``pathlib.Path`` otherwise."""
    if isinstance(value, (Path, RemotePath)):
        return value
    return RemotePath(value) if is_uri(value) else Path(value)


def _hadoop(uri):
    from pyspark.sql import SparkSession

    spark = SparkSession.getActiveSession()
    if spark is None:
        raise RuntimeError(f"Accessing {uri} requires an active SparkSession")
    jvm = spark.sparkContext._jvm
    path = jvm.org.apache.hadoop.fs.Path(uri)
    return jvm, path.getFileSystem(spark.sparkContext._jsc.hadoopConfiguration()), path


class RemotePath:
    """Minimal ``pathlib``-style wrapper for a URI; the bucket is the first path component."""

    def __init__(self, uri):
        uri = str(uri)
        if not is_uri(uri):
            raise ValueError(f"Not a URI: {uri!r}")
        scheme, rest = uri.split("://", 1)
        self._scheme = scheme
        self._path = PurePosixPath("/" + rest.strip("/"))

    def _new(self, path):
        clone = object.__new__(RemotePath)
        clone._scheme, clone._path = self._scheme, path
        return clone

    # --- pure path operations -------------------------------------------------
    def __str__(self):
        return f"{self._scheme}:/{self._path}"

    def __repr__(self):
        return f"RemotePath({str(self)!r})"

    def __eq__(self, other):
        return isinstance(other, RemotePath) and str(self) == str(other)

    def __hash__(self):
        return hash(str(self))

    def __truediv__(self, other):
        return self._new(self._path / str(other))

    @property
    def parent(self):
        # never climb above the bucket
        return self if len(self._path.parts) <= 2 else self._new(self._path.parent)

    @property
    def name(self):
        return self._path.name

    @property
    def suffix(self):
        return self._path.suffix

    def with_suffix(self, suffix):
        return self._new(self._path.with_suffix(suffix))

    def relative_to(self, other):
        if not isinstance(other, RemotePath) or other._scheme != self._scheme:
            raise ValueError(f"{self} is not relative to {other}")
        return self._path.relative_to(other._path)

    # --- filesystem operations (need an active SparkSession) ------------------
    def mkdir(self, parents=False, exist_ok=False):
        """Object stores have no real directories; prefixes appear when objects are written."""

    def exists(self):
        _, fs, path = _hadoop(str(self))
        return bool(fs.exists(path))

    def is_file(self):
        _, fs, path = _hadoop(str(self))
        return bool(fs.exists(path)) and bool(fs.getFileStatus(path).isFile())

    def is_dir(self):
        _, fs, path = _hadoop(str(self))
        return bool(fs.exists(path)) and bool(fs.getFileStatus(path).isDirectory())

    def read_bytes(self):
        jvm, fs, path = _hadoop(str(self))
        stream = fs.open(path)
        try:
            return bytes(jvm.org.apache.commons.io.IOUtils.toByteArray(stream))
        finally:
            stream.close()

    def read_text(self, encoding="utf-8"):
        return self.read_bytes().decode(encoding)

    def write_bytes(self, data):
        _, fs, path = _hadoop(str(self))
        stream = fs.create(path, True)
        try:
            stream.write(bytearray(data))
        finally:
            stream.close()
        return len(data)

    def write_text(self, text, encoding="utf-8"):
        return self.write_bytes(text.encode(encoding))

    def open(self, mode="r", encoding="utf-8"):
        if mode not in ("r", "rt"):
            raise ValueError("RemotePath.open only supports reading; use write_text to write")
        return io.StringIO(self.read_text(encoding))
