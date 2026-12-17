"""Run the PDF structure lane over the generated corpus and score it.

Reads labels.json from the corpus directory, runs pdf_structure.analyze_pdf on
every file, and reports:

  * tampered files: which expected check fired, which did not, and what else fired
  * clean files: any medium or high finding here is a false alarm, and is listed
  * legit files: structural facts a real workflow produces, listed so a human
    knows what still needs reading

Usage:
    python tools/make_pdf_ground_truth.py /tmp/pdf_ground_truth
    python tools/run_pdf_lane_eval.py /tmp/pdf_ground_truth [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pdf_structure as ps  # noqa: E402

ALARM = {"high", "medium"}


def evaluate(corpus_dir: str) -> dict:
    labels_path = os.path.join(corpus_dir, "labels.json")
    with open(labels_path) as handle:
        entries = json.load(handle)["documents"]

    rows = []
    for entry in entries:
        path = os.path.join(corpus_dir, entry["file"])
        result = ps.analyze_pdf(path)
        findings = result["findings"]
        alarm_checks = sorted({f["check"] for f in findings if f["severity"] in ALARM})
        all_checks = sorted({f["check"] for f in findings})
        expected = list(entry.get("expected") or [])
        row = {
            "file": entry["file"],
            "label": entry["label"],
            "base": entry.get("base"),
            "edit": entry.get("edit"),
            "expected": expected,
            "alarm_checks": alarm_checks,
            "all_checks": all_checks,
            "highest": result["verdict"]["highest_severity"],
            "suspicious": result["verdict"]["suspicious"],
            "revisions": len(result["revisions"]),
            "bytes": result["bytes"],
        }
        if entry["label"] == "tampered":
            row["caught"] = any(check in alarm_checks for check in expected)
            row["missed"] = [check for check in expected if check not in alarm_checks]
        elif entry["label"] == "clean":
            row["false_alarm"] = bool(alarm_checks)
        rows.append(row)

    tampered = [r for r in rows if r["label"] == "tampered"]
    clean = [r for r in rows if r["label"] == "clean"]
    legit = [r for r in rows if r["label"] == "legit"]

    per_check = {}
    for row in tampered:
        for check in row["expected"]:
            slot = per_check.setdefault(check, {"expected": 0, "caught": 0})
            slot["expected"] += 1
            if check in row["alarm_checks"]:
                slot["caught"] += 1

    summary = {
        "files": len(rows),
        "tampered": {
            "count": len(tampered),
            "caught": sum(1 for r in tampered if r["caught"]),
            "missed_files": [r["file"] for r in tampered if not r["caught"]],
            "per_check": per_check,
        },
        "clean": {
            "count": len(clean),
            "false_alarms": sum(1 for r in clean if r["false_alarm"]),
            "false_alarm_files": [
                {"file": r["file"], "checks": r["alarm_checks"]} for r in clean if r["false_alarm"]
            ],
        },
        "legit": {
            "count": len(legit),
            "files": [
                {"file": r["file"], "alarm_checks": r["alarm_checks"], "edit": r["edit"]}
                for r in legit
            ],
        },
    }
    return {"summary": summary, "rows": rows}


def print_report(evaluation: dict) -> None:
    summary = evaluation["summary"]
    rows = evaluation["rows"]
    print("=" * 100)
    print("CLEAN CONTROLS (any medium/high finding here is a false alarm)")
    print("=" * 100)
    for row in rows:
        if row["label"] != "clean":
            continue
        status = "FALSE ALARM" if row["false_alarm"] else "ok"
        print(f"  {status:<12} {row['file']:<48} rev {row['revisions']:<2} {', '.join(row['alarm_checks']) or '-'}")
    print()
    print("=" * 100)
    print("LEGITIMATE WORKFLOW EDITS (facts a human still has to read)")
    print("=" * 100)
    for row in rows:
        if row["label"] != "legit":
            continue
        print(f"  {row['file']:<52} {', '.join(row['alarm_checks']) or 'nothing'}")
        print(f"      edit: {row['edit']}")
    print()
    print("=" * 100)
    print("TAMPERED FILES")
    print("=" * 100)
    for row in rows:
        if row["label"] != "tampered":
            continue
        mark = "CAUGHT " if row["caught"] else "MISSED "
        extra = [c for c in row["alarm_checks"] if c not in row["expected"]]
        print(f"  {mark} {row['file']:<46} expected {','.join(row['expected']) or '-'}")
        print(f"      fired: {', '.join(row['alarm_checks']) or 'nothing'}")
        if extra:
            print(f"      also:  {', '.join(extra)}")
    print()
    print("=" * 100)
    print("SUMMARY")
    print("=" * 100)
    tam = summary["tampered"]
    cln = summary["clean"]
    print(f"  tampered files caught: {tam['caught']}/{tam['count']}")
    for check, slot in sorted(tam["per_check"].items()):
        print(f"    {check:<34} {slot['caught']}/{slot['expected']}")
    print(f"  clean files with a false alarm: {cln['false_alarms']}/{cln['count']}")
    for item in cln["false_alarm_files"]:
        print(f"    {item['file']}: {', '.join(item['checks'])}")
    if tam["missed_files"]:
        print("  missed files:")
        for name in tam["missed_files"]:
            print(f"    {name}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", nargs="?", default="/tmp/pdf_ground_truth")
    parser.add_argument("--json", dest="json_out")
    parser.add_argument(
        "--unseen",
        help="directory of PDFs the lane has never seen; any medium or high finding is reported",
    )
    args = parser.parse_args(argv)
    evaluation = evaluate(args.corpus)
    print_report(evaluation)
    if args.unseen:
        print()
        print("=" * 100)
        print(f"UNSEEN FILES ({args.unseen})")
        print("=" * 100)
        unseen_rows = []
        for name in sorted(os.listdir(args.unseen)):
            if not name.lower().endswith(".pdf"):
                continue
            path = os.path.join(args.unseen, name)
            result = ps.analyze_pdf(path)
            alarm = sorted({f["check"] for f in result["findings"] if f["severity"] in ALARM})
            print(f"  {'ALARM' if alarm else 'ok':<6} {name:<40} rev {len(result['revisions']):<2} {', '.join(alarm) or '-'}")
            unseen_rows.append({"file": name, "alarm_checks": alarm})
        evaluation["unseen"] = unseen_rows
    if args.json_out:
        with open(args.json_out, "w") as handle:
            json.dump(evaluation, handle, indent=2)
        print(f"\nwrote {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
