"""Index persistence: a local directory, optionally mirrored to a Cloud Storage bucket so the index
survives Cloud Run instances scaling to zero."""

from __future__ import annotations

import logging
from pathlib import Path

from docmind.retrieval.index import DocumentIndex, EmbedderMismatchError

log = logging.getLogger(__name__)

INDEX_FILES = ("meta.json", "chunks.jsonl", "vectors.faiss")


class IndexStore:
    def __init__(self, local_dir: Path, gcs_bucket: str | None = None, prefix: str = "") -> None:
        self.local_dir = local_dir
        self.gcs_bucket = gcs_bucket
        self.prefix = prefix.strip("/")
        self._bucket = None

    def _gcs(self):
        if self._bucket is None:
            from google.cloud import storage  # optional extra: docmind[gcp]

            self._bucket = storage.Client().bucket(self.gcs_bucket)
        return self._bucket

    def _blob_name(self, filename: str) -> str:
        return f"{self.prefix}/{filename}" if self.prefix else filename

    def load(self, embedder_name: str) -> DocumentIndex | None:
        if self.gcs_bucket and not DocumentIndex.exists(self.local_dir):
            self._download()
        if not DocumentIndex.exists(self.local_dir):
            return None
        try:
            return DocumentIndex.load(self.local_dir, expected_embedder=embedder_name)
        except EmbedderMismatchError as exc:
            log.warning("ignoring saved index: %s", exc)
            return None

    def save(self, index: DocumentIndex) -> None:
        index.save(self.local_dir)
        if self.gcs_bucket:
            bucket = self._gcs()
            for name in INDEX_FILES:
                bucket.blob(self._blob_name(name)).upload_from_filename(str(self.local_dir / name))

    def _download(self) -> None:
        bucket = self._gcs()
        blobs = {name: bucket.blob(self._blob_name(name)) for name in INDEX_FILES}
        if not all(b.exists() for b in blobs.values()):
            return
        self.local_dir.mkdir(parents=True, exist_ok=True)
        for name, blob in blobs.items():
            blob.download_to_filename(str(self.local_dir / name))
        log.info("restored index from gs://%s/%s", self.gcs_bucket, self.prefix)

    def clear(self) -> None:
        for name in INDEX_FILES:
            (self.local_dir / name).unlink(missing_ok=True)
        if self.gcs_bucket:
            bucket = self._gcs()
            for name in INDEX_FILES:
                blob = bucket.blob(self._blob_name(name))
                if blob.exists():
                    blob.delete()
