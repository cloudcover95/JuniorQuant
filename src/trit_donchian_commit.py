"""Close-only Donchian channel breakout trits, side-committed per port. Pure math, no I/O.

Next to src/trit_side_commit.py. Ports: Home, OSai, FieldCore, Flagstaff, JuniorLLM.
"""
from __future__ import annotations

import hashlib

RATE = 0.05
MINT = False
SOCKET = False
LAYER_ONE = False
GENESIS = "0" * 16
PORTS = ("Home", "OSai", "FieldCore", "Flagstaff", "JuniorLLM")


def donchian_trits(xs, period: int = 20) -> list[int]:
    """+1 if x exceeds the max of the prior `period` values, -1 if below their min, else 0. Warmup is 0."""
    if period < 1:
        raise ValueError("period must be >= 1")
    out = [0] * len(xs)
    for i in range(period, len(xs)):
        w = xs[i - period : i]
        hi, lo = max(w), min(w)
        out[i] = 1 if xs[i] > hi else (-1 if xs[i] < lo else 0)
    return out


def pack(trits) -> bytes:
    """Same layout as src.trit_side_commit.pack_bytes: 4-byte n || i2s bits (t+1), MSB first."""
    bits = n = 0
    for t in trits:
        bits = (bits << 2) | ((1 if t > 0 else (-1 if t < 0 else 0)) + 1)
        n += 1
    return n.to_bytes(4, "big") + bits.to_bytes((2 * n + 7) // 8 or 1, "big")


def side_commit(prev: str, pk: bytes, text: str) -> str:
    """sha256(prev || pack || text)[:16]."""
    return hashlib.sha256(prev.encode() + pk + text.encode()).hexdigest()[:16]


def donchian_commit(xs, period: int = 20, port: str = "Home", prev: str = GENESIS) -> dict:
    """One commit over the Donchian-trit vector: sha256(prev || pack || port:donchian)[:16]."""
    if port not in PORTS:
        raise ValueError("unknown port")
    tr = donchian_trits(xs, period)
    c = side_commit(prev, pack(tr), f"{port}:donchian")
    return {"port": port, "prev": prev, "trits": tr, "commit": c, "rate": RATE * sum(tr)}


def verify(rec: dict) -> bool:
    return side_commit(rec["prev"], pack(rec["trits"]), f"{rec['port']}:donchian") == rec["commit"]


if __name__ == "__main__":
    assert donchian_trits([5.0] * 6, 3) == [0] * 6
    xs = [10.0, 11.0, 10.0, 9.0, 12.0, 11.0, 8.0, 9.0, 13.0]
    tr = donchian_trits(xs, 3)
    assert tr == [0, 0, 0, -1, 1, 0, -1, 0, 1], tr
    prev = GENESIS
    tips = {}
    for p in PORTS:
        rec = donchian_commit(xs, 3, port=p, prev=prev)
        assert verify(rec) and len(rec["commit"]) == 16
        assert not verify(dict(rec, trits=[0] * len(rec["trits"])))
        tips[p] = rec["commit"]
        prev = rec["commit"]
    assert len(set(tips.values())) == len(PORTS)
    assert not (MINT or SOCKET or LAYER_ONE) and RATE == 0.05
    print({"trits": tr, "tips": tips, "ok": True})
