"""Paper account: a persistent SIMULATED ledger. No broker, exchange or network code.

Files in the account folder (all append-only except `state.json`):
  orders.csv   order decided at a close, for the next open, with the risk decision behind it
  fills.csv    simulated fill of each order at the next open, with costs
  nav.csv      one row per processed bar: cash, positions value, NAV, exposure, drawdown
  journal.csv  one row per closed position (average-cost entry, exit, P&L net of costs)
  state.json   current positions and pending orders, rewritten atomically after each run

Accounting uses unadjusted-for-dividends prices: dividends are credited as cash on held units and
splits change units. Each bar is processed once. Orders decided after their fill bar had already
opened (the account was not run in time) are marked `late`, because they are a replay, not a
forward test."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backtesting.costs import CostModel, trailing_adv_notional

ORDERS = ["order_id", "decision_bar", "logged_utc", "symbol", "side", "units", "est_price",
          "target_weight", "risk_action", "risk_reasons", "late", "simulated"]
FILLS = ["order_id", "fill_bar", "symbol", "units", "price", "cost", "status", "late"]
NAV = ["bar", "cash", "positions_value", "nav", "gross_exposure", "drawdown", "n_positions",
       "costs", "dividends", "risk_action"]
JOURNAL = ["symbol", "entry_bar", "exit_bar", "units_closed", "avg_entry", "avg_exit", "dividends",
           "costs", "pnl_net", "return_net", "any_late"]


class PaperError(RuntimeError):
    """The ledger cannot be advanced safely."""


class PaperAccount:
    def __init__(self, folder: str | Path) -> None:
        self.dir = Path(folder)
        self.state_path = self.dir / "state.json"
        self.state: dict[str, Any] | None = None
        if self.state_path.exists():
            self.state = json.loads(self.state_path.read_text(encoding="utf-8"))

    @property
    def exists(self) -> bool:
        return self.state is not None

    def create(self, capital: float, since: str, symbols: list[str]) -> None:
        if self.exists:
            raise PaperError(f"paper account already exists in {self.dir}")
        self.state = {"capital": float(capital), "since": since, "symbols": list(symbols),
                      "cash": float(capital), "units": {}, "lots": {}, "last_bar": None,
                      "last_close": {}, "peak": float(capital), "next_id": 1, "pending": []}

    def advance(self, bars: dict[str, pd.DataFrame], decide, cost_model: CostModel, ppy: int,
                now: pd.Timestamp, next_open, *, adv_window: int = 20,
                max_adv: float | None = None, min_trade_weight: float = 0.0) -> dict[str, int]:
        """Process every unprocessed bar in order.

        bars: wide frames open / close / volume / dividends / splits (index = bar date).
        decide(bar, state) -> RiskDecision-like object for the close of `bar`; state = {nav:
        array, held_weights: Series, adv_notional: Series}. next_open(bar) -> UTC time after
        which an order decided at that close counts as late."""
        st = self.state
        if st is None:
            raise PaperError("create the account first")
        if bad := self.check():
            raise PaperError(f"ledger does not reconcile, not advancing: {bad}")
        close, sym = bars["close"][st["symbols"]], st["symbols"]
        idx = close.index
        start = pd.Timestamp(st["since"], tz="UTC")
        last = pd.Timestamp(st["last_bar"]) if st["last_bar"] else None
        todo = idx[idx > last] if last is not None else idx[idx >= start]
        out: dict[str, list[dict]] = {"orders": [], "fills": [], "nav": [], "journal": []}
        if len(todo) == 0:
            return {k: 0 for k in out}
        self._rebase_splits(bars["splits"][sym], close, last)
        adv = trailing_adv_notional(close, bars["volume"][sym], adv_window)
        sigma = close.pct_change(fill_method=None).rolling(adv_window).std().shift(1)
        navs = self._nav_history()
        for t in todo:
            o, c = bars["open"][sym].loc[t], close.loc[t]
            div = self._dividends(bars["dividends"][sym].loc[t])     # holders before the open
            day_cost = self._fill(t, o, adv.loc[t], sigma.loc[t], cost_model, max_adv, out)
            for s in sym:
                if np.isfinite(c[s]):
                    st["last_close"][s] = float(c[s])
            val = {s: u * st["last_close"][s] for s, u in st["units"].items()}
            hold = cost_model.holding_cost(np.array(list(val.values()) or [0.0]), st["cash"], ppy)
            st["cash"] -= hold
            pv = float(sum(val.values()))
            nav = st["cash"] + pv
            st["peak"] = max(st["peak"], nav)
            navs.append(nav)
            held = pd.Series({s: val.get(s, 0.0) / nav for s in sym}) if nav > 0 else \
                pd.Series(0.0, index=sym)
            dec = decide(t, {"nav": np.array(navs), "held_weights": held,
                             "adv_notional": adv.loc[t]})
            self._order(t, dec, held, nav, next_open(t) <= now, now, min_trade_weight, out)
            out["nav"].append(dict(zip(NAV, (
                str(t.date()), st["cash"], pv, nav, sum(abs(v) for v in val.values()) / nav
                if nav > 0 else 0.0, nav / st["peak"] - 1, len(val), day_cost + hold, div,
                dec.action))))
            st["last_bar"] = str(t)
        self._save(out)
        return {k: len(v) for k, v in out.items()}

    # ---- steps ------------------------------------------------------------------------
    def _rebase_splits(self, splits: pd.DataFrame, close: pd.DataFrame, last) -> None:
        """Vendor prices are always on the latest split basis, so holdings are moved to it once,
        using every split after the last processed bar. The stored mark must then agree with the
        vendor's price for that bar; if not, history was rewritten and the ledger stops."""
        st = self.state
        if last is None:
            return
        new = splits[splits.index > last]
        for s, px in list(st["last_close"].items()):
            k = float(new[s].where(new[s] > 0).dropna().prod())
            if k != 1.0:
                st["last_close"][s] = px = px / k
                if s in st["units"]:
                    st["units"][s] *= k
                    st["lots"][s]["units_bought"] *= k
                    st["lots"][s]["units_sold"] *= k
                for p in st["pending"]:
                    if p["symbol"] == s:
                        p["units"] *= k
            v = close[s].loc[last] if last in close.index else np.nan
            if s in st["units"] and np.isfinite(v) and abs(v / px - 1) > 0.005:
                raise PaperError(f"{s}: stored mark {px:.4f} for {last.date()} no longer matches "
                                 f"vendor close {v:.4f}; price history was revised. Review before "
                                 "continuing (nothing was written).")

    def _fill(self, t, o, adv, sigma, cm: CostModel, max_adv, out) -> float:
        st, total = self.state, 0.0
        for p in st["pending"]:
            s, units, px = p["symbol"], p["units"], float(o[p["symbol"]])
            row = {"order_id": p["order_id"], "fill_bar": str(t.date()), "symbol": s,
                   "late": p["late"]}
            if not np.isfinite(px):
                out["fills"].append({**row, "units": 0.0, "price": "", "cost": 0.0,
                                     "status": "cancelled: no open price"})
                continue
            status, cap = "filled", (max_adv or np.inf) * adv[s]
            if np.isfinite(cap) and abs(units * px) > cap:
                units, status = float(np.sign(units) * cap / px), "partial: ADV cap"
            if units == 0:
                out["fills"].append({**row, "units": 0.0, "price": px, "cost": 0.0,
                                     "status": "cancelled: no volume"})
                continue
            i = st["symbols"].index(s)
            one = CostModel(cm.fixed_bps[[i]], cm.impact_k, cm.short_borrow_bps_annual,
                            cm.cash_rate_annual, cm.multiplier)
            cost = float(one.trade_cost(np.array([units * px]), np.array([adv[s]]),
                                        np.array([sigma[s]]))[0])
            st["cash"] -= units * px + cost
            total += cost
            self._book(s, units, px, cost, t, p["late"], out)
            out["fills"].append({**row, "units": units, "price": px, "cost": cost,
                                 "status": status})
        st["pending"] = []
        return total

    def _book(self, s: str, units: float, px: float, cost: float, t, late: bool, out) -> None:
        """Update the position. A lot runs from flat to flat; a trade through zero closes one lot
        and opens another, splitting its cost pro rata."""
        st = self.state
        have = st["units"].get(s, 0.0)
        if have and np.sign(have + units) == -np.sign(have) and abs(have + units) > 1e-9:
            share = abs(have / units)
            self._book(s, -have, px, cost * share, t, late, out)
            self._book(s, have + units, px, cost * (1 - share), t, late, out)
            return
        if not have:
            st["lots"][s] = {"entry_bar": str(t.date()), "side": float(np.sign(units)),
                             "units_bought": 0.0, "units_sold": 0.0, "cash_in": 0.0,
                             "cash_out": 0.0, "costs": 0.0, "dividends": 0.0, "late": False}
        lot, now = st["lots"][s], have + units
        opening = np.sign(units) == lot["side"]
        lot["units_bought" if opening else "units_sold"] += abs(units)
        lot["cash_in" if opening else "cash_out"] += abs(units) * px
        lot["costs"] += cost
        lot["late"] = bool(lot["late"] or late)
        if abs(now * px) > 1e-6:
            st["units"][s] = now
            return
        st["units"].pop(s, None)
        lot = st["lots"].pop(s)
        pnl = lot["side"] * (lot["cash_out"] - lot["cash_in"]) + lot["dividends"] - lot["costs"]
        out["journal"].append(dict(zip(JOURNAL, (
            s, lot["entry_bar"], str(t.date()), lot["side"] * lot["units_bought"],
            lot["cash_in"] / lot["units_bought"], lot["cash_out"] / lot["units_sold"],
            lot["dividends"], lot["costs"], pnl, pnl / lot["cash_in"], lot["late"]))))

    def _dividends(self, d: pd.Series) -> float:
        """Credit (or charge, if short) ex-date dividends on units held before the open."""
        total = 0.0
        for s, u in self.state["units"].items():
            x = float(d[s]) if np.isfinite(d[s]) else 0.0
            total += u * x
            self.state["lots"][s]["dividends"] += u * x
        self.state["cash"] += total
        return total

    def _order(self, t, dec, held, nav, late: bool, now, min_w: float, out) -> None:
        st, late = self.state, bool(late)
        for s in st["symbols"]:
            tgt, px = float(dec.weights.get(s, 0.0)), st["last_close"].get(s)
            diff = tgt - float(held[s])
            if px is None or diff == 0 or (tgt != 0 and abs(diff) < min_w):
                continue
            units = -st["units"][s] if tgt == 0 else diff * nav / px
            oid = f"P{st['next_id']:06d}"
            st["next_id"] += 1
            st["pending"].append({"order_id": oid, "symbol": s, "units": units, "late": late})
            out["orders"].append(dict(zip(ORDERS, (
                oid, str(t.date()), now.strftime("%Y-%m-%dT%H:%M:%SZ"), s,
                "BUY" if units > 0 else "SELL", units, px, tgt, dec.action,
                " | ".join(dec.reasons), late, True))))

    # ---- persistence ------------------------------------------------------------------
    def _nav_history(self) -> list[float]:
        p = self.dir / "nav.csv"
        return pd.read_csv(p)["nav"].tolist() if p.exists() else []

    def _save(self, out: dict[str, list[dict]]) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        for name, head in (("orders", ORDERS), ("fills", FILLS), ("nav", NAV),
                           ("journal", JOURNAL)):
            p = self.dir / f"{name}.csv"
            new = not p.exists()
            with open(p, "a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=head)
                if new:
                    w.writeheader()
                w.writerows(out[name])
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1), encoding="utf-8")
        os.replace(tmp, self.state_path)

    def check(self) -> list[str]:
        """Reconcile the ledger: cash and positions implied by the append-only files must equal
        the state. Returns problems (empty = consistent). Splits after a fill are not replayed,
        so cash, not units, is the control total."""
        st = self.state
        if st is None or not (self.dir / "nav.csv").exists():
            return []
        nav, fills = (pd.read_csv(self.dir / f"{n}.csv") for n in ("nav", "fills"))
        done = fills[fills["units"] != 0]
        cash = (st["capital"] - (done["units"] * done["price"].astype(float)).sum()
                - nav["costs"].sum() + nav["dividends"].sum())
        bad = []
        if abs(cash - st["cash"]) > 1e-6 * st["capital"]:
            bad.append(f"cash from files {cash:.2f} != state {st['cash']:.2f}")
        if nav["bar"].duplicated().any():
            bad.append("a bar was processed twice")
        if str(pd.Timestamp(st["last_bar"]).date()) != nav["bar"].iloc[-1]:
            bad.append("state and nav.csv end on different bars")
        pv = sum(u * st["last_close"][s] for s, u in st["units"].items())
        if abs(st["cash"] + pv - nav["nav"].iloc[-1]) > 1e-6 * st["capital"]:
            bad.append("NAV from state does not match nav.csv")
        return bad
