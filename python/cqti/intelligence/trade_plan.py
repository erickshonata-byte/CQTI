"""Quant trade plans: the decision gates of `forecasts.decide` laid out per market, with conditional levels and sizing.

No new rule is made here. The call is the one `forecasts.decide` made; this file shows which gate stopped it, and the
arithmetic a trade would use if every gate passed: entry at the next open, a stop of 2.5 average ranges, a target at
1.5 times the stop, volatility-targeted size, double costs, and the past share of target-first and stop-first paths.
Research and paper simulation only: nothing here is an order."""
from __future__ import annotations

from typing import Any

Row = dict[str, Any]
GATES = ("Enough data", "A model passed out-of-sample tests", "Expected move covers double costs", "Stop and target pay after costs",
         "Risk limits configured", "Risk engine approves")
FIX = {0: "More price history for this market.", 1: "A forecast model that passes its pre-registered out-of-sample tests at some horizon.",
       2: "An expected move larger than twice the round-trip cost.", 3: "A stop and target whose past payoff is positive after double costs.",
       4: "The owner's risk limits in config/risk_limits.yaml. Only the owner creates this file.", 5: "A proposed size inside the owner's risk limits."}


def gates(v: Row, configured: bool) -> list[bool | None]:
    """PASS (True), FAIL (False) or not reached (None) for each gate, in order. Gates after the first failure are not reached,
    except whether risk limits exist, which is a fact about the setup."""
    D, call = v["decision"], v["decision"]["call"]
    why = D.get("why", "")
    g: list[bool | None] = [None] * 6
    g[0] = not (call == "NO TRADE" and "too little data" in why.lower())
    g[1] = ("model" in D) if g[0] else None
    if g[1]:
        g[2] = D.get("expected_net", 0) > 0
    if g[2]:
        g[3] = "bracket_payoff" in D and D["bracket_payoff"] > 0 and "cannot be computed" not in why
    g[4] = configured
    if g[3]:
        g[5] = call in ("BUY", "SELL") and D.get("max_size", 0) > 0
    return g


def side_case(v: Row, side: str, K: Row, cost: float) -> Row:
    """Levels and the past payoff of a bracket on the traded instrument, for a position opened now on `side`."""
    px, stop, s = v["trade_price"], v["stop_pct"], 1 if side == "long" else -1
    target = K["reward_risk"] * stop
    hit = (v.get("bracket") or {}).get(side) or {}
    size = min(1.0, K["target_vol"] / v["trade_vol"], K["risk_per_trade"] / stop) if v.get("trade_vol") and stop else None
    pay = hit["target_first"] * target - hit["stop_first"] * stop + hit["rest"] - cost if hit else None
    return {"side": side, "entry": px, "stop": px * (1 - s * stop), "target": px * (1 + s * target), "stop_pct": stop, "target_pct": target,
            "size": size, "loss_if_stopped": size * (stop + cost / 2) if size is not None else None, "target_first": hit.get("target_first"),
            "stop_first": hit.get("stop_first"), "neither": 1 - hit["target_first"] - hit["stop_first"] if hit else None, "rest": hit.get("rest"), "payoff": pay}


def plans(fx: Row) -> list[Row]:
    """One plan per market: call, gates, what would change it, conditional long and short cases, breakout levels."""
    K, mult = fx["cfg"]["decision"], fx["cfg"]["support"]["cost_multiplier"]
    risk = fx.get("risk") or {}
    out = []
    for v in fx["views"]:
        g = gates(v, bool(risk.get("configured")))
        cost = mult * (fx.get("costs") or {}).get(v["symbol"], 0.0)
        first = next((i for i, x in enumerate(g) if x is False), None)
        out.append({"symbol": v["symbol"], "name": v["name"], "trade": v["meta"]["trade"], "call": v["decision"]["call"], "why": v["decision"].get("why", ""),
                    "existing": v["decision"].get("existing"), "gates": g, "passed": sum(x is True for x in g), "blocker": GATES[first] if first is not None else None,
                    "fix": [FIX[i] for i, x in enumerate(g) if x is False], "cost": cost, "horizon": v["decision"].get("horizon"),
                    "cases": [side_case(v, s, K, cost) for s in ("long", "short")] if v.get("stop_pct") and v.get("trade_price") else [],
                    "breakout": v.get("plan"), "decision": v["decision"], "unit": v["unit"], "spot": v["spot"], "dec": v["dec"]})
    return out
