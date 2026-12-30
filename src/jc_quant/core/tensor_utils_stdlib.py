"""tensor_utils_stdlib — stdlib trit-compute replacement for the
legacy tensor_utils.py (mlx + numpy + pandas + pyarrow).

Legacy defects removed:
  * random noise injected into every chunk "to prevent empty
    matrix SVD convergence faults" — nondeterministic, and the
    whole float-grid exists to feed SVD. JUNIOR_SVD=0: gone.
  * float32 grids as the working representation. Replacement:
    deterministic byte chunks trit-quantized by junior_absmean
    scaling into {-1,0,+1} with one float scale per chunk —
    the trit compute contract used across the ecosystem.
  * parquet read as a data path. Storage is JSONL/CSV/binary;
    parquet is transient-input only and is rejected here.

API: StreamIngestor.stream_file(path) yields TritChunk namedtuples
(trits: flat list of -1/0/+1 length CHUNK_BYTES, scale: float,
n_valid: int). CHUNK_DIM/CHUNK_BYTES kept at 512 / 512*512 so
thermal chunking behaviour is unchanged. Stdlib only.
"""
from __future__ import annotations
import csv, math
from collections import namedtuple

TritChunk = namedtuple("TritChunk", ["trits", "scale", "n_valid"])

class StreamIngestor:
    CHUNK_DIM = 512
    CHUNK_BYTES = CHUNK_DIM * CHUNK_DIM

    @staticmethod
    def _quantize(buf: bytes) -> TritChunk:
        """goldend junior_absmean semantics, verbatim: center on the
        chunk mean, Winsorize |dev| at p95, scale = mean|clipped|,
        threshold 0.5*scale, strict inequalities. Verified against
        goldend.core.junior_absmean by quant_monitor120."""
        n = len(buf)
        if n == 0:
            return TritChunk([0] * StreamIngestor.CHUNK_BYTES, 0.0, 0)
        mean = sum(buf) / n
        ws = [b - mean for b in buf]
        srt = sorted(abs(w) for w in ws)
        cap = srt[int((n - 1) * 0.95)]
        clipped = [max(-cap, min(cap, w)) for w in ws]
        scale = sum(abs(w) for w in clipped) / n
        if scale < 1e-12:
            return TritChunk([0] * StreamIngestor.CHUNK_BYTES, 0.0, n)
        th = 0.5 * scale
        trits = [1 if w > th else (-1 if w < -th else 0) for w in clipped]
        trits.extend([0] * (StreamIngestor.CHUNK_BYTES - n))
        return TritChunk(trits, float(scale), n)

    @staticmethod
    def stream_file(file_path: str):
        ext = file_path.rsplit(".", 1)[-1].lower()
        if ext in ("iso", "bin", "dat", "raw"):
            with open(file_path, "rb") as f:
                while True:
                    chunk = f.read(StreamIngestor.CHUNK_BYTES)
                    if not chunk:
                        break
                    yield StreamIngestor._quantize(chunk)
        elif ext in ("txt", "md", "jsonl"):
            with open(file_path, "rb") as f:
                while True:
                    chunk = f.read(StreamIngestor.CHUNK_BYTES)
                    if not chunk:
                        break
                    yield StreamIngestor._quantize(chunk)
        elif ext == "csv":
            vals = bytearray()
            with open(file_path, newline="", encoding="utf-8") as f:
                for row in csv.reader(f):
                    for cell in row:
                        try:
                            x = float(cell)
                        except ValueError:
                            continue
                        vals.extend(int(min(255, max(0, round(abs(x) % 256)))).to_bytes(1, "little"))
            for i in range(0, len(vals), StreamIngestor.CHUNK_BYTES):
                yield StreamIngestor._quantize(bytes(vals[i:i + StreamIngestor.CHUNK_BYTES]))
        elif ext == "parquet":
            raise ValueError("parquet is transient-input only; convert to JSONL/CSV first")
        else:
            raise ValueError(f"Unsupported stream format: {ext}")
