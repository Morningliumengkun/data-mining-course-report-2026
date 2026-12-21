"""Rebuild and verify FinanceQA without a model service. Train data only."""
import argparse
import hashlib
import json
import sqlite3
import subprocess
import sys
import zipfile
from collections import Counter
from contextlib import closing
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE / "FinanceQA/agent_workspace"
sys.path.insert(0, str(WORK))

from agent import SYSTEM
from retrieval import DATA, open_index
from tools_qa import CompanyTools, FACT_SQL

RUNS = {
    "flat": ("train_flat_api_20261217_222259_469869", 269),
    "structured": ("train_structured_api_20261217_223732_726992", 263),
    "enhanced": ("train_enhanced_api_20261218_110928_241215", 259),
}


def digest(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def unpack(archive):
    # Only supply missing course inputs. Never replace local code, keys or results.
    with zipfile.ZipFile(archive, metadata_encoding="utf-8") as z:
        for item in z.infolist():
            name = item.filename
            if not name.startswith(("FinanceQA/agent_workspace/data/",
                                    "FinanceQA/agent_workspace/contracts/",
                                    "FinanceQA/agent_workspace/prompts/",
                                    "FinanceQA/agent_workspace/train/",
                                    "FinanceQA/agent_workspace/test/",
                                    "FinanceQA/evaluation_only/")):
                continue
            if item.is_dir() or (HERE / name).exists() or name.endswith(".DS_Store"):
                continue
            z.extract(item, HERE)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def invoke(*args):
    subprocess.run([sys.executable, "-B", *args], check=True, cwd=HERE)


def replay(mode, db, index):
    run, expected = RUNS[mode]
    history = HERE / "results" / run
    records = load(HERE / "train_replay.json")[mode]
    if history.exists():
        # In the report repository, also verify the portable fixture against the original logs.
        cfg = load(history / "config.json")
        if cfg["system"] != SYSTEM or cfg["fact_sql"] != FACT_SQL or cfg["tool_budget"] != 8:
            sys.exit(f"{mode}: historical configuration mismatch")
        rows = (history / "tools.jsonl").read_text(encoding="utf-8").splitlines()
        saved = {r["question_id"]: [[c["tool"], c["args"], digest(c["result"])]
                                    for c in r["calls"]] for r in map(json.loads, rows)}
        if saved != records:
            sys.exit(f"{mode}: replay fixture differs from train logs")

    questions = load(WORK / "train/questions.json")
    counts, mismatches, neighbors = Counter(), [], []
    for q in questions:
        qid = q["question_id"]
        tools = CompanyTools(db, index, q["company_cik"], mode)
        for step, (tool, args, checksum) in enumerate(records[qid], 1):
            result = tools.actions[tool](**args)
            counts[tool] += 1
            if digest(result) != checksum:
                mismatches.append((qid, step, tool))
            if tool == "search_filing" and any("neighbor_of" in hit for hit in result):
                neighbors.append(qid)
    print(f"{mode}: {counts.total()-len(mismatches)}/{expected} exact matches, "
          f"{dict(counts)}, neighbor calls/questions={len(neighbors)}/{len(set(neighbors))}", flush=True)
    if mismatches or counts.total() != expected or len(questions) != 37:
        sys.exit(f"Replay mismatch: {mismatches[:10]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Course FinanceQA.zip (needed once)")
    parser.add_argument("--rebuild", action="store_true", help="Ignore cached indexes")
    args = parser.parse_args()
    archive = args.archive or HERE / "FinanceQA.zip"
    if args.archive or archive.is_file():
        unpack(archive)
    if not (DATA / "finance.db").exists() or not (WORK.parent / "evaluation_only/evaluate.py").exists():
        parser.error("Supply --archive PATH/FinanceQA.zip or extract the course package first.")
    invoke("ds.py", "--help")
    with closing(sqlite3.connect((DATA / "finance.db").as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        for mode in RUNS:
            with closing(open_index(mode, args.rebuild)) as index:
                replay(mode, db, index)
            out = WORK / "outputs"
            pattern = f"train_{mode}_offline_*"
            before = set(out.glob(pattern))
            invoke(WORK / "run.py", "--offline", "--mode", mode)
            run, = set(out.glob(pattern)) - before
            invoke(WORK / "evaluate_run.py", run.name)
            report = next((WORK.parent / "evaluation_outputs" / run.name).glob("check_*.json"))
            checks = load(report)["results"]
            if len(checks) != 37 or any(r["status"] != "CHECKED_ONLY" for r in checks):
                sys.exit(f"Check failed: {report}")
    invoke(WORK / "test_flow.py", "-v")
    print("PASS: 791 historical tool calls and 3 x 37 offline answers. No live model calls.")


if __name__ == "__main__":
    main()
