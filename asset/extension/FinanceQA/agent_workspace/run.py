"""Run a FinanceQA batch. Outputs are relative to agent_workspace, regardless of cwd."""
import argparse
import json
import os
import platform
import sqlite3
import time
from datetime import datetime

import bs4

from agent import SYSTEM, answer, chat, load_env
from offline import simulate
from retrieval import DATA, ROOT, open_index
from tools_qa import FACT_SQL, CompanyTools


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Train-only smoke test with simulated model")
    parser.add_argument("--split", choices=["train", "test"], default="train")
    parser.add_argument("--mode", choices=["structured", "flat", "enhanced"], default="structured")
    parser.add_argument("--limit", type=int, help="First N train questions")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild the local filing index")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    if args.split == "test" and (args.offline or args.limit is not None):
        parser.error("Formal test uses a real model and all questions.")
    if not args.offline:
        load_env()
        if not os.getenv("LLM_MODEL") or not os.getenv("LLM_BASE_URL"):
            parser.error(f"Configure {ROOT.parents[1] / '.env'} or use --offline for the train smoke test.")
    model = "offline" if args.offline else os.environ["LLM_MODEL"]

    tasks = json.loads((ROOT / args.split / "questions.json").read_text(encoding="utf-8"))[:args.limit]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    name = f"{args.split}_{args.mode}_{'offline' if args.offline else 'api'}_{stamp}"
    output = ROOT / "outputs" / name
    output.mkdir(parents=True)
    print(f"Output: {output}", flush=True)

    start = time.perf_counter()
    index = open_index(args.mode, args.rebuild)
    db = sqlite3.connect((DATA / "finance.db").as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    config = dict(vars(args), model=model, python=platform.python_version(), sqlite=sqlite3.sqlite_version,
                  beautifulsoup4=bs4.__version__, system=SYSTEM, fact_sql=FACT_SQL, tool_budget=8,
                  preparation_seconds=round(time.perf_counter() - start, 3))
    save(output / "config.json", config)
    predictions, failed = [], 0
    with (output / "tools.jsonl").open("w", encoding="utf-8") as log:
        for i, task in enumerate(tasks, 1):
            started = time.perf_counter()
            tools = CompanyTools(db, index, task["company_cik"], args.mode)
            qid = task["question_id"]
            result, calls, usage, error = answer(task["question"], tools, simulate if args.offline else chat)
            failed += bool(error)
            seconds = round(time.perf_counter() - started, 3)
            log.write(json.dumps(dict(task, calls=calls, usage=usage, seconds=seconds,
                                      error=error), ensure_ascii=False) + "\n")
            log.flush()
            predictions.append({"question_id": qid, "answer": result})
            save(output / "predictions.json", predictions)
            print(f"{i}/{len(tasks)} {qid}  {len(calls)} tools  {seconds}s  {error or ''}", flush=True)
    db.close()
    index.close()
    print(f"Saved {len(predictions)} predictions, {failed} failures.")
    if failed:
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
