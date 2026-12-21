from __future__ import annotations

import asyncio
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

    import faiss


class EmbeddingStorage:
    """Publish complete FAISS snapshots while searches use the last good one."""

    def __init__(self, dimension: int, path: str | None = None) -> None:
        try:
            import faiss
        except ImportError as exc:
            raise ImportError(
                "Install faiss-cpu or faiss-gpu to use vector search."
            ) from exc

        self.dimension = dimension
        self.path = path
        self._writer = asyncio.Lock()
        if path and os.path.exists(path):
            self.index = self._read_index(path)
            if self.index.d != dimension:
                raise ValueError(
                    "The stored index and embedding provider dimensions differ"
                )
        else:
            if dimension <= 0:
                raise ValueError(
                    f"无效的嵌入向量维度: {dimension}。请检查该知识库使用的 Embedding "
                    "Provider 是否正确配置了 embedding_dimensions。",
                )
            self.index = faiss.IndexIDMap(faiss.IndexFlatL2(dimension))

    @staticmethod
    def _read_index(path: str) -> faiss.Index:
        """Use Python file handles so Windows Unicode paths need no temporary bridge."""
        import faiss

        with open(path, "rb") as stream:
            return faiss.read_index(faiss.PyCallbackIOReader(stream.read))

    @staticmethod
    def _write_index(index: faiss.Index, path: str) -> None:
        """Flush a private staged file before making it eligible for publication."""
        import faiss

        with open(path, "wb") as stream:
            faiss.write_index(index, faiss.PyCallbackIOWriter(stream.write))
            stream.flush()
            os.fsync(stream.fileno())

    async def _publish(self, prepare: Callable[[], faiss.Index | None]) -> None:
        """Serialize writers, keep readers on the old snapshot, and drain cancellation."""
        staged: Path | None = None
        if self.path:
            folder = Path(self.path).parent
            folder.mkdir(parents=True, exist_ok=True)
            fd, name = tempfile.mkstemp(prefix=".faiss-", suffix=".tmp", dir=folder)
            os.close(fd)
            staged = Path(name)

        def build() -> faiss.Index | None:
            candidate = prepare()
            if candidate is not None and staged is not None:
                self._write_index(candidate, str(staged))
            return candidate

        try:
            worker = asyncio.create_task(asyncio.to_thread(build))
            try:
                candidate = await asyncio.shield(worker)
            except asyncio.CancelledError:
                # Wait for the file handle to close before cleanup, even on Windows.
                await asyncio.gather(worker, return_exceptions=True)
                raise
            if candidate is None:
                return
            if staged is not None and self.path:
                os.replace(staged, self.path)
                staged = None
            self.index = candidate
        finally:
            if staged is not None:
                staged.unlink(missing_ok=True)

    async def insert(self, vector: np.ndarray, id: int) -> None:
        """Insert one vector using the same checks and commit as a batch.

        Args:
            vector: A single embedding.
            id: The matching document store row ID.
        """
        await self._insert_vectors(vector.reshape(1, -1), [id])

    async def insert_batch(self, vectors: np.ndarray, ids: list[int]) -> None:
        """Append vectors without exposing a partially updated live index.

        Args:
            vectors: A two-dimensional matrix of finite embeddings.
            ids: The matching distinct document store row IDs.
        """
        await self._insert_vectors(vectors, ids)

    async def _insert_vectors(self, vectors: np.ndarray, ids: list[int]) -> None:
        # Plugins may serialize both public entry points with the same lock.
        import faiss

        if (
            vectors.shape != (len(ids), self.dimension)
            or not np.isfinite(vectors).all()
        ):
            raise ValueError("Invalid embedding matrix shape or non-finite value")
        if not ids:
            return
        row_ids = np.asarray(ids, dtype=np.int64)

        def append() -> faiss.Index:
            existing = faiss.vector_to_array(self.index.id_map)
            if len(set(ids)) != len(ids) or np.isin(row_ids, existing).any():
                raise ValueError("Duplicate vector ID")
            candidate = faiss.clone_index(self.index)
            candidate.add_with_ids(vectors, row_ids)
            return candidate

        async with self._writer:
            await self._publish(append)

    async def search(self, vector: np.ndarray, k: int) -> tuple:
        """Search one immutable snapshot without blocking the event loop.

        Args:
            vector: Query embedding.
            k: Number of nearest neighbors.

        Returns:
            Distances and document row IDs.
        """
        vector = np.asarray(vector, dtype=np.float32).ravel()
        if vector.size != self.dimension or not np.isfinite(vector).all():
            raise ValueError("Invalid query vector")
        return await asyncio.to_thread(self.index.search, vector.reshape(1, -1), k)

    @asynccontextmanager
    async def removing(self, ids: list[int]) -> AsyncIterator[None]:
        """Keep the original snapshot available until associated document deletion commits.

        Args:
            ids: Document store row IDs to remove.
        """
        import faiss

        if not ids:
            yield
            return

        async with self._writer:
            previous = self.index

            def remove() -> faiss.Index | None:
                row_ids = np.asarray(ids, dtype=np.int64)
                if not np.isin(row_ids, faiss.vector_to_array(previous.id_map)).any():
                    return None
                candidate = faiss.clone_index(previous)
                candidate.remove_ids(row_ids)
                return candidate

            await self._publish(remove)
            try:
                yield
            except (Exception, asyncio.CancelledError):
                if self.index is not previous:
                    await self._publish(lambda: previous)
                raise

    async def delete(self, ids: list[int]) -> None:
        """Remove existing vectors, ignoring IDs that are already absent.

        Args:
            ids: Document store row IDs.
        """
        async with self.removing(ids):
            pass

    async def save_index(self) -> None:
        """Atomically save the current snapshot on the destination filesystem."""
        if self.path:
            async with self._writer:
                await self._publish(lambda: self.index)
