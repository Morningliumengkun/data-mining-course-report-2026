"""Run FinanceQA with DeepSeek Flash. See --help for the experiment stages."""
import argparse
import getpass
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
WORK = HERE / "FinanceQA" / "agent_workspace"
OUT = WORK / "outputs"
REPORTS = WORK.parent / "evaluation_outputs"
sys.path.insert(0, str(WORK))
from agent import load_env

URL = "https://api.deepseek.com"
OPENROUTER = "https://openrouter.ai/api/v1"
MODELS = ("deepseek-flash", "deepseek-v4-flash", "deepseek-chat")


def normalize_key(raw):
    if raw is None:
        raise SystemExit("已取消输入，未调用 API。")
    # Ignore invisible formatting introduced when copying from a web page.
    key = raw.translate(str.maketrans("", "", "\ufeff\u200b\u200c\u200d\u2060")).strip()
    if len(key) >= 2 and (key[0], key[-1]) in [('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’")]:
        key = key[1:-1].strip()
    if not key:
        raise ValueError("输入框没有收到任何文字。")
    if key == "\x16":
        raise ValueError("终端只收到了 Ctrl+V 快捷键，没有收到剪贴板文字。")
    if "*" in key or "…" in key or "..." in key or "•" in key:
        raise ValueError("输入中有掩码或省略号，请使用完整的原始 Key。")
    if any(c.isspace() for c in key):
        raise ValueError("输入中间有空格或换行，请只复制单个 Key。")
    if not key.isprintable():
        raise ValueError("输入中有终端控制字符。")
    if not key.isascii():
        raise ValueError("输入中有非 ASCII 字符，请检查是否带了中文标点或说明文字。")
    return key


def prompt_key(dialog, provider="DeepSeek"):
    if not dialog:
        if not sys.stdin.isatty():
            raise SystemExit("请在交互式终端运行，或使用 --key-dialog。")
        return getpass.getpass(f"粘贴 {provider} API Key 后回车（不显示输入）: ")
    import tkinter as tk
    from tkinter import simpledialog
    root = tk.Tk()
    root.withdraw()
    try:
        return simpledialog.askstring(
            f"FinanceQA · {provider}", f"请粘贴完整的 {provider} API Key，看到星号后点击确定。\n仅用于本次运行，不保存到文件。",
            show="*", parent=root)
    finally:
        root.destroy()


def available_model(key, preferred, fixed=False):
    """Resolve the ID before creating a run. Never switch models within a batch."""
    request = Request(URL + "/models", headers={"Authorization": "Bearer " + key})
    try:
        with urlopen(request, timeout=20) as response:
            ids = {row["id"] for row in json.load(response)["data"]}
    except HTTPError as exc:
        raise SystemExit(f"DeepSeek /models 请求失败，HTTP {exc.code}") from None
    except (URLError, TimeoutError, KeyError, TypeError, ValueError) as exc:
        raise SystemExit(f"DeepSeek /models 查询失败（{type(exc).__name__}），尚未作答。") from None
    if preferred in ids:
        return preferred
    if not fixed:
        for candidate in MODELS:
            if candidate in ids:
                print(f"模型列表中没有 {preferred}，本次使用 {candidate}。", flush=True)
                return candidate
    raise SystemExit(f"未找到所需模型 {preferred}，已停止。接口列出的模型为 {sorted(ids)}")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def invoke(script, *args):
    code = subprocess.call([sys.executable, str(WORK / script), *args], cwd=WORK)
    if code:
        raise SystemExit("运行失败，已停止。请先查看上面的报错和本批工具日志。")


def evaluate(run, score):
    folder = REPORTS / run.name
    prefix = "score" if score else "check"
    previous = set(folder.glob(prefix + "_*.json"))
    invoke("evaluate_run.py", run.name, *(["--judge"] if score else []))
    created = set(folder.glob(prefix + "_*.json")) - previous
    if len(created) != 1:
        raise SystemExit("无法确定评测文件，请检查该批次的评测目录。")
    return read(created.pop())


def main():
    parser = argparse.ArgumentParser(description="DeepSeek / OpenRouter 作答与独立评测，均按 API 用量计费。")
    parser.add_argument("stage", choices=["pilot", "flat", "structured", "enhanced", "test", "score"],
                        help="pilot 试跑 3 题，flat/structured/enhanced 各跑 37 题，test 正式 19 题，score 仅重新评分")
    parser.add_argument("target", nargs="?", help="test 后指定 flat、structured 或 enhanced，score 后指定运行目录名")
    parser.add_argument("--key-dialog", action="store_true", help="在独立的密码输入框中粘贴 Key，忽略环境变量中的密钥")
    args = parser.parse_args()
    if args.stage == "test":
        if args.target not in ("flat", "structured", "enhanced"):
            parser.error("请先固定方法，再指定 test flat、test structured 或 test enhanced。")
        if any(OUT.glob("test_*_api_*")):
            parser.error("已有正式测试目录，请保留首轮结果。评测失败可用 score 加运行目录名。")
    elif args.stage == "score":
        if not args.target or Path(args.target).name != args.target:
            parser.error("score 后请填写 outputs 下的运行目录名。")
        run = OUT / args.target
        if not (run / "config.json").is_file() or read(run / "config.json")["offline"]:
            parser.error("找不到真实模型的运行记录。")
        if any(read(p)["evaluation_complete"] for p in (REPORTS / run.name).glob("score_*.json")):
            parser.error("该批次已完成评分，无需重复付费。")
    elif args.target:
        parser.error("本阶段不需要额外参数。")

    load_env()
    base = os.getenv("LLM_BASE_URL", URL).rstrip("/")
    if base not in (URL, OPENROUTER):
        parser.error("LLM_BASE_URL must be https://api.deepseek.com or https://openrouter.ai/api/v1")
    router = base == OPENROUTER
    provider = "OpenRouter" if router else "DeepSeek"
    model = os.getenv("LLM_MODEL", "" if router else MODELS[0])
    if not model or (not router and model not in MODELS):
        parser.error("Set LLM_MODEL for " + provider)
    fixed = args.stage in ("score", "test")
    if args.stage == "score":
        if router and model != read(run / "config.json")["model"]:
            parser.error("LLM_MODEL differs from the saved run")
        model = read(run / "config.json")["model"]
        if not router and model not in MODELS:
            parser.error("该批次不是当前脚本支持的 DeepSeek 模型。")
    elif not router and args.stage != "pilot":
        # Keep the same model as the last successfully evaluated train run.
        for report in sorted(REPORTS.glob("train_*_api_*/score_*.json"),
                             key=lambda p: p.stat().st_mtime, reverse=True):
            result = read(report)
            if result["evaluation_complete"] and result["judge_model"] in MODELS:
                model = result["judge_model"]
                fixed = True
                break
    print(f"{provider} 将收到提问和工具证据。独立评分会发送问题、参考答案及预测，按量计费。", flush=True)
    preset = os.getenv("LLM_API_KEY") or (None if router else os.getenv("DEEPSEEK_API_KEY"))
    dialog = args.key_dialog
    while True:
        try:
            key = normalize_key(prompt_key(dialog, provider) if dialog or not preset else preset)
            break
        except ValueError as exc:
            print(f"{exc} 未调用 API。", flush=True)
            if os.name != "nt" and not dialog:
                raise SystemExit("请检查密钥输入。") from None
            dialog = True
    if not router:
        model = available_model(key, model, fixed=fixed)
    print(f"作答及评测模型 {model}", flush=True)
    for role in ("LLM", "JUDGE"):
        os.environ.update({role + "_BASE_URL": base, role + "_MODEL": model, role + "_API_KEY": key})

    if args.stage != "score":
        split = "test" if args.stage == "test" else "train"
        mode = args.target or ("structured" if args.stage == "pilot" else args.stage)
        pattern = f"{split}_{mode}_api_*"
        before = set(OUT.glob(pattern))
        limit = ["--limit", "3"] if args.stage == "pilot" else []
        rebuild = [] if args.stage == "pilot" else ["--rebuild"]
        invoke("run.py", "--split", split, "--mode", mode, *rebuild, *limit)
        created = set(OUT.glob(pattern)) - before
        if len(created) != 1:
            raise SystemExit("无法确定本次运行目录，已停止评分。")
        run = created.pop()

    check = evaluate(run, False)
    if check["missing_predictions"] or check["empty_answers"]:
        raise SystemExit("有缺失或空白答案，已停止自动评分，请核查日志并保留此次结果。")
    logs = [json.loads(line) for line in (run / "tools.jsonl").read_text(encoding="utf-8").splitlines()]
    tokens = sum(u.get("total_tokens", 0) for row in logs for u in row["usage"])
    print(f"批次 {run.name}，建索引等准备耗时 {read(run / 'config.json')['preparation_seconds']} 秒")
    print(f"平均每题用时 {sum(r['seconds'] for r in logs)/len(logs):.2f} 秒，"
          f"平均工具调用 {sum(len(r['calls']) for r in logs)/len(logs):.2f} 次，"
          f"作答共 {tokens} tokens（不含评分）")
    for row in logs:
        if not row["calls"]:
            print("未调用工具，请核查", row["question_id"])
    print("格式检查通过，正在独立评分…", flush=True)
    result = evaluate(run, True)
    if not result["evaluation_complete"]:
        raise SystemExit(f"评分未完成，接口失败 {result['api_failed']} 题。排查后仅重评该批次："
                         f".\\.venv\\Scripts\\python.exe ds.py score {run.name}")
    print(f"支持 {result['correct_info']}/{result['expected_questions']}，"
          f"支持率 {result['support_percentage']:.2f}%，矛盾 {result['incorrect_info']}，"
          f"信息不足 {result['insufficient_info']}")
    for row in result["results"]:
        if row["context_quality"] != "CORRECT_INFO":
            print(row["question_id"], row["context_quality"])


if __name__ == "__main__":
    main()
