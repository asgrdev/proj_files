from __future__ import annotations

import io
import os

from minio import Minio
from minio.error import S3Error


def _as_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


class MinioStorage:
    """Small MinIO adapter used by the upload API and Celery worker."""

    def __init__(self, client: Minio, bucket_name: str) -> None:
        if not bucket_name.strip():
            raise ValueError("MINIO_BUCKET is required")
        self.client = client
        self.bucket_name = bucket_name

    @classmethod
    def from_env(cls) -> "MinioStorage":
        endpoint = os.getenv("MINIO_ENDPOINT", "minio:9000")
        client = Minio(
            endpoint,
            access_key=os.environ["MINIO_ACCESS_KEY"],
            secret_key=os.environ["MINIO_SECRET_KEY"],
            secure=_as_bool(os.getenv("MINIO_SECURE", "false")),
        )
        return cls(client, os.getenv("MINIO_BUCKET", "rag-documents"))

    def ensure_bucket(self) -> None:
        if self.client.bucket_exists(self.bucket_name):
            return

        try:
            self.client.make_bucket(self.bucket_name)
        except S3Error as exc:
            # Another API replica may have created it after our bucket_exists check.
            if exc.code not in {"BucketAlreadyExists", "BucketAlreadyOwnedByYou"}:
                raise
            if not self.client.bucket_exists(self.bucket_name):
                raise

    def put_bytes(self, object_name: str, content: bytes, content_type: str) -> None:
        self.client.put_object(
            self.bucket_name,
            object_name,
            io.BytesIO(content),
            length=len(content),
            content_type=content_type or "application/octet-stream",
        )

    def delete(self, object_name: str) -> None:
        self.client.remove_object(self.bucket_name, object_name)

    def get_bytes(self, object_name: str) -> bytes:
        response = self.client.get_object(self.bucket_name, object_name)
        try:
            return response.read()
        finally:
            response.close()
            response.release_conn()

    def close(self) -> None:
        close = getattr(self.client, "close", None)
        if callable(close):
            close()
