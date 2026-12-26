"""Check the market notes of one day before the dashboard is built. Reads only; writes nothing.

    .venv/Scripts/python.exe .claude/skills/market-notes/check_notes.py 2026-12-21

ERROR: the build would stop, or the page would show something wrong. WARN: look at it. Exit code 1 if there is an error.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[3]
NOTES = ROOT / "research" / "market_reports"
MARK = re.compile(r"\{(\w+)\|((?:\+|abs)?\d)\}")


def strings(x, where=""):
    if isinstance(x, str):
        yield where, x
    elif isinstance(x, dict):
        for k, v in x.items():
            yield from strings(v, f"{where}.{k}".strip("."))
    elif isinstance(x, list):
        for i, v in enumerate(x, 1):
            yield from strings(v, f"{where}[{i}]")


def load(folder: Path) -> dict:
    return {n: yaml.safe_load((folder / f"{n}.yaml").read_text(encoding="utf-8")) or {} for n in ("analyst", "desk") if (folder / f"{n}.yaml").exists()}


def saved_names(dashboards: Path = ROOT / "reports" / "dashboard") -> tuple[set[str], set[str]]:
    """The number names analyst.yaml and desk.yaml may use, taken from the newest saved dashboard. Empty if there is none."""
    saved = sorted(dashboards.glob("20*/data.json"))
    if not saved:
        return set(), set()
    sys.path[:0] = [str(ROOT), str(ROOT / "python")]
    from cqti.intelligence import report
    d = json.loads(saved[-1].read_text(encoding="utf-8"))
    m = d["market"]
    return set(report.names(m["facts"], m["cross_asset"], m["relative"], pd.DataFrame(m["correlation"]))), set(d.get("note_names") or [])


def check(day: str, root: Path = NOTES, names: set[str] | None = None, desk_names: set[str] | None = None) -> tuple[list[str], list[str]]:
    errors, warns = [], []
    try:
        new = load(root / day)
    except yaml.YAMLError as e:
        return [f"not valid YAML: {e}"], []
    if "analyst" not in new:
        return [f"no analyst.yaml in {root / day}"], []
    if "desk" not in new:
        warns.append("no desk.yaml: the research desk will have no written part")
    older = [load(p) for p in sorted(root.glob("20*")) if p.name < day]
    known = {m[1] for o in older for d in o.values() for _, s in strings(d) for m in MARK.finditer(s)}
    old_text = {s for o in older for d in o.values() for w, s in strings(d) if len(s) > 60 and not w.startswith("sources")}
    sources, used, fresh, same = new["analyst"].get("sources") or {}, set(), set(), []
    if not sources:
        errors.append("analyst: `sources` is missing or empty")
    for k, v in sources.items():
        if not (isinstance(v, list) and len(v) >= 2 and str(v[1]).startswith("http")):
            errors.append(f"source {k}: needs [title, web address, kind]")
    for name, doc in new.items():
        last = next((o[name] for o in reversed(older) if name in o), {})
        for k in last:
            if k not in doc:
                warns.append(f"{name}: `{k}` is in the previous notes but not here")
        for where, s in strings({k: v for k, v in doc.items() if k != "sources"}):
            at = f"{name}.{where}"
            rest = MARK.sub("", s)
            if "{" in rest or "}" in rest:
                errors.append(f"{at}: broken number mark in: {s[:70]}")
            for m in MARK.finditer(s):
                if names and name == "analyst" and m[1] not in names:
                    errors.append(f"{at}: `{m[1]}` does not exist here. analyst.yaml knows macro figures and prices; breadth, flows, sectors and companies only work in desk.yaml")
                elif desk_names and name == "desk" and m[1] not in desk_names:
                    errors.append(f"{at}: `{m[1]}` is not in the newest dashboard, so the page would leave out desk.yaml")
                elif known and m[1] not in known | (names or set()) | (desk_names or set()):
                    fresh.add(m[1])
            for n in map(int, re.findall(r"\[(\d+)\]", s)):
                used.add(n)
                if n not in sources:
                    errors.append(f"{at}: source [{n}] is not listed")
            if s in old_text:
                same.append(where)
            if re.search(r"\d(?:\.\d+)?%", rest) and "[" not in s and not where.startswith("events["):  # an event names its source itself
                warns.append(f"{at}: a typed percentage without a source: {s[:70]}")
    for i, e in enumerate(new["analyst"].get("events") or [], 1):
        try:
            if pd.Timestamp(e["time"]) < pd.Timestamp(day):
                errors.append(f"analyst.events[{i}]: {e.get('name')} is before {day}")
        except (KeyError, ValueError, TypeError):
            errors.append(f"analyst.events[{i}]: needs a time like \"{day} 20:30\"")
        if not e.get("source"):
            errors.append(f"analyst.events[{i}]: no source")
    for i, c in enumerate((new.get("desk") or {}).get("catalysts") or [], 1):
        if not c.get("date") and not c.get("when"):
            errors.append(f"desk.catalysts[{i}]: needs `date`, or `when` if no date is confirmed")
        elif c.get("date") and str(c["date"]) < day:
            errors.append(f"desk.catalysts[{i}]: date is before {day}")
    if fresh:
        warns.append(f"number names never used before, the build will show if they exist: {', '.join(sorted(fresh))}")
    if same:
        warns.append(f"{len(same)} texts are the same as in earlier notes. Still true? {', '.join(same)}")
    idle = sorted(set(sources) - used - {x.get("source") for x in (new["analyst"].get("judged_risks") or {}).values()})
    if idle:
        warns.append(f"sources listed but not cited: {', '.join(map(str, idle))}")
    return errors, warns


if __name__ == "__main__":
    if len(sys.argv) != 2 or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", sys.argv[1]):
        raise SystemExit("usage: check_notes.py YYYY-MM-DD")
    bad, look = check(sys.argv[1], *(NOTES, *saved_names()))
    sys.stdout.reconfigure(encoding="utf-8")
    for x in bad:
        print("ERROR", x)
    for x in look:
        print("WARN ", x)
    print(f"{len(bad)} errors, {len(look)} warnings")
    raise SystemExit(bool(bad))
