# Privilege Split Note

Protocol: goldend-osai-omega/1

JuniorQuant signals (CRT, Turtle Soup, ATML, etc.) emit structured TradeIntent only.

Deterministic risk gate and execution adapter live in:
**cloudcover95/JuniorHome** → `kernel/stock/privilege_split.py`

Paper default. Explicit toggle required for live. Own-capital via regulated broker API only.
