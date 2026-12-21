"""Separate entry point for the unmodified course evaluator."""
import argparse
import json
import os
import subprocess
import sys
from datetime import datetime

from agent import load_env
from retrieval import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="?", help="Run folder name under outputs (default: newest)")
    parser.add_argument("--judge", action="store_true", help="Send real predictions to the configured judge")
    args = parser.parse_args()
    outputs = ROOT / "outputs"
    if args.run:
        run = outputs / args.run
    else:
        latest = max(outputs.glob("*/config.json"), key=lambda p: p.stat().st_mtime, default=None)
        if not latest:
            parser.error("Run python run.py first.")
        run = latest.parent
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    command = [sys.executable, ROOT.parent / "evaluation_only/evaluate.py",
               "--split", config["split"], "--predictions", run / "predictions.json"]
    if config["limit"]:
        command += ["--limit", str(config["limit"])]
    if args.judge:
        if config["offline"]:
            parser.error("Offline runs are for format checks only.")
        load_env()
        url = os.getenv("JUDGE_BASE_URL") or os.environ["LLM_BASE_URL"]
        model = os.getenv("JUDGE_MODEL") or os.environ["LLM_MODEL"]
        if os.getenv("JUDGE_BASE_URL") or os.getenv("JUDGE_API_KEY"):
            os.environ["LLM_API_KEY"] = os.getenv("JUDGE_API_KEY", "")
        command += ["--judge-url", url.rstrip("/") + "/chat/completions", "--model", model]
    else:
        command += ["--check-only"]
    mode = "score" if args.judge else "check"
    report = ROOT.parent / "evaluation_outputs" / run.name / f"{mode}_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
    print(f"Report: {report}", flush=True)
    return subprocess.call([*command, "--output", report])


if __name__ == "__main__":
    raise SystemExit(main())
