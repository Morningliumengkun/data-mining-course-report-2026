import argparse
import csv
import hashlib
import json
import os
import random
from pathlib import Path

# 缓存放在自己的项目中，避免使用共享主目录中的默认缓存。
PROJECT = Path(__file__).resolve().parent
os.environ["MPLCONFIGDIR"] = str(PROJECT / ".cache" / "matplotlib")

import numpy as np
import torch
import torchvision
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18
from tqdm import tqdm

torch.hub.set_dir(str(PROJECT / ".cache" / "torch"))


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def find_data_root(path):
    """兼容直接数据根目录、data 目录和多套一层的解压目录。"""
    path = Path(path).resolve()
    candidates = [
        path,
        path / "Image_Anomaly_Detection",
        path / "Image_Anomaly_Detection" / "Image_Anomaly_Detection",
    ]
    for root in candidates:
        if all(
            (root / c / "train" / "good").is_dir()
            for c in ("hazelnut", "zipper")
        ):
            return root
    raise FileNotFoundError(
        f"找不到数据：{path}\n"
        "请先解压，并指定同时包含 hazelnut 和 zipper 的目录。"
    )


def collect_train(root, category):
    """只读取 train，不读取测试标签。记录哈希用于续训时核对数据。"""
    rows = []
    hashes = set()
    for label, folder in enumerate(("good", "bad")):
        files = sorted((root / category / "train" / folder).glob("*.png"))
        if len(files) < 2:
            raise ValueError(f"{category}/train/{folder} 图片数量不足")
        for path in files:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in hashes:
                raise ValueError(
                    "训练集中发现完全重复图片，请先检查，避免划分后验证泄漏。"
                )
            hashes.add(digest)
            rows.append({
                "path": path.relative_to(root).as_posix(),
                "label": label,
                "sha256": digest,
            })
    return rows


def split_train(rows, seed):
    """每种标签独立划分 20% 验证集。"""
    rng = random.Random(seed)
    train_rows, val_rows = [], []
    for label in (0, 1):
        group = [r for r in rows if r["label"] == label]
        rng.shuffle(group)
        n = max(1, min(len(group) - 1, round(len(group) * 0.2)))
        val_rows.extend(group[:n])
        train_rows.extend(group[n:])
    return {"train": train_rows, "val": val_rows}


class ImageDataset(Dataset):
    def __init__(self, root, rows, size, augment=False):
        self.root = root
        self.rows = rows
        operations = [
            transforms.Resize((size, size), antialias=True)
        ]
        if augment:
            operations.append(transforms.RandomHorizontalFlip(p=0.5))
        operations.extend([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])
        self.transform = transforms.Compose(operations)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.root / row["path"]) as image:
            image = self.transform(image.convert("RGB"))
        label = torch.tensor(row["label"], dtype=torch.float32)
        return image, label, row["path"]


def make_loader(root, rows, size, batch_size, workers, augment=False):
    return DataLoader(
        ImageDataset(root, rows, size, augment),
        batch_size=batch_size,
        shuffle=augment,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def make_model(pretrained=False, weights_file=None):
    if weights_file:
        model = resnet18(weights=None)
        # 这里要求 TorchVision 官方 ResNet-18 ImageNet 原始权重。
        state = torch.load(
            weights_file, map_location="cpu", weights_only=True
        )
        model.load_state_dict(state)
    else:
        weights = (
            ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        )
        model = resnet18(weights=weights)

    model.fc = nn.Linear(model.fc.in_features, 1)
    return model


def make_optimizer(model, stage, cfg):
    for parameter in model.parameters():
        parameter.requires_grad = False

    for parameter in model.fc.parameters():
        parameter.requires_grad = True

    groups = [{
        "params": model.fc.parameters(),
        "lr": cfg["head_lr"] if stage == "head" else cfg["finetune_head_lr"],
    }]

    if stage == "finetune":
        for parameter in model.layer4.parameters():
            parameter.requires_grad = True
        groups.append({
            "params": model.layer4.parameters(),
            "lr": cfg["backbone_lr"],
        })

    return torch.optim.AdamW(
        groups, weight_decay=cfg["weight_decay"]
    )


def set_training_mode(model):
    model.train()
    # 小 batch 下固定所有 BatchNorm 的均值和方差。
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


def run_epoch(
    model, loader, criterion, device, amp,
    optimizer=None, scaler=None, max_batches=None,
):
    training = optimizer is not None
    if training:
        set_training_mode(model)
    else:
        model.eval()

    loss_sum, count = 0.0, 0
    labels, scores, paths = [], [], []

    progress = tqdm(loader, desc="train" if training else "validate")
    for batch_index, (images, targets, names) in enumerate(progress):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp,
            ):
                logits = model(images).squeeze(1)
                loss = criterion(logits, targets)

            if not torch.isfinite(loss):
                raise RuntimeError("损失出现 NaN/Inf，请检查输入或降低学习率。")

            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        n = len(targets)
        count += n
        loss_sum += loss.item() * n
        labels.extend(targets.detach().cpu().tolist())
        scores.extend(torch.sigmoid(logits.detach().float()).cpu().tolist())
        paths.extend(names)
        progress.set_postfix(loss=f"{loss.item():.4f}")

        if max_batches is not None and batch_index + 1 >= max_batches:
            break

    return loss_sum / count, np.array(labels), np.array(scores), paths


def choose_threshold(labels, scores):
    """只在验证集调用。相同 F1 时选择最接近 0.5 的阈值。"""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1 = (
        2 * precision[:-1] * recall[:-1]
        / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    )
    candidates = np.flatnonzero(
        np.isclose(f1, f1.max(), rtol=0, atol=1e-12)
    )
    best = candidates[
        np.argmin(np.abs(thresholds[candidates] - 0.5))
    ]
    return float(thresholds[best])


def calculate_metrics(labels, scores, threshold):
    predicted = (scores >= threshold).astype(int)
    return {
        "count": int(len(labels)),
        "threshold": float(threshold),
        "auroc": (
            float(roc_auc_score(labels, scores))
            if len(np.unique(labels)) == 2 else None
        ),
        "average_precision": (
            float(average_precision_score(labels, scores))
            if np.any(labels == 1) else None
        ),
        "accuracy": float(accuracy_score(labels, predicted)),
        "precision": float(
            precision_score(labels, predicted, zero_division=0)
        ),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        # 行是真实标签，列是预测标签；顺序 good=0, bad=1。
        "confusion_matrix": confusion_matrix(
            labels, predicted, labels=[0, 1]
        ).tolist(),
    }


def save_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    tmp.replace(path)


def save_checkpoint(path, value):
    # 先写临时文件，写完再替换，降低中断破坏检查点的风险。
    tmp = path.with_suffix(".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def write_predictions(path, paths, labels, scores, threshold):
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow([
            "path", "label", "anomaly_score", "prediction", "correct"
        ])
        for name, label, score in zip(paths, labels, scores):
            predicted = int(score >= threshold)
            writer.writerow([
                name, int(label), float(score),
                predicted, int(predicted == label),
            ])


def draw_history(history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(
        epochs, [row["train_loss"] for row in history], label="Train"
    )
    axes[0].plot(
        epochs, [row["val_loss"] for row in history], label="Validation"
    )
    axes[0].set(xlabel="Epoch", ylabel="Weighted BCE loss")
    axes[0].legend()
    axes[1].plot(epochs, [row["val_auroc"] for row in history])
    axes[1].set(xlabel="Epoch", ylabel="Validation AUROC", ylim=(0, 1.02))
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def check_data(root, category):
    rows = collect_train(root, category)
    splits = split_train(rows, 42)
    test_files = sorted((root / category / "test").glob("*.png"))

    # 检查图像完整性；不打开测试答案 JSON。
    files = [root / row["path"] for row in rows] + test_files
    for path in tqdm(files, desc="Checking images"):
        with Image.open(path) as image:
            image.verify()

    for part, items in splits.items():
        good = sum(row["label"] == 0 for row in items)
        bad = sum(row["label"] == 1 for row in items)
        print(f"{part}: good={good}, bad={bad}, total={len(items)}")
    print(f"test: {len(test_files)} images; labels not read")


def train(args, root, device):
    output = Path(args.output).resolve() / args.category
    last_path = output / "last.pt"
    best_path = output / "best.pt"
    resume = None

    if args.resume:
        resume = load_checkpoint(last_path)
        cfg = resume["config"]
        if cfg["category"] != args.category:
            raise ValueError("检查点类别与命令不一致")
        if resume["finished"]:
            print("这次训练已完成。可执行 eval，或换一个 output 目录做新实验。")
            return
    else:
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(
                f"{output} 已有文件。续训请加 --resume；新实验请换 --output。"
            )
        cfg = {
            "category": args.category,
            "size": args.size,
            "seed": args.seed,
            "head_epochs": args.head_epochs,
            "finetune_epochs": args.finetune_epochs,
            "patience": args.patience,
            "head_lr": 1e-3,
            "finetune_head_lr": 1e-4,
            "backbone_lr": 1e-5,
            "weight_decay": 1e-4,
            "amp": device.type == "cuda" and not args.no_amp,
            "initial_weights": args.weights or "IMAGENET1K_V1",
        }

    if cfg["amp"] and device.type != "cuda":
        raise ValueError("这个检查点启用了 CUDA AMP，请使用 GPU 续训")

    output.mkdir(parents=True, exist_ok=True)
    rows = collect_train(root, args.category)
    splits = split_train(rows, cfg["seed"])

    if resume and splits != resume["splits"]:
        raise ValueError("训练数据内容或划分已变化，拒绝直接续训")

    save_json(output / "config.json", cfg)
    save_json(output / "split.json", splits)
    save_json(output / "environment.json", {
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "batch_size": args.batch_size,
        "workers": args.workers,
    })

    seed_everything(cfg["seed"])
    model = make_model(
        pretrained=resume is None,
        weights_file=args.weights if resume is None else None,
    ).to(device)
    if resume:
        model.load_state_dict(resume["model"])

    train_loader = make_loader(
        root, splits["train"], cfg["size"],
        args.batch_size, args.workers, augment=True,
    )
    val_loader = make_loader(
        root, splits["val"], cfg["size"],
        args.batch_size, args.workers,
    )

    positive = sum(row["label"] for row in splits["train"])
    negative = len(splits["train"]) - positive
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([negative / positive], device=device)
    )

    history = resume["history"] if resume else []
    best_auc = resume["best_auc"] if resume else -1.0

    # 新版检查点需要同时记录最佳模型对应的验证 loss。
    if resume:
        if "best_val_loss" not in resume:
            raise ValueError(
                "这是旧版模型选择规则的检查点。"
                "本次对照实验请使用新的 --output 目录，从头训练，不加 --resume。"
            )
        best_val_loss = float(resume["best_val_loss"])
    else:
        best_val_loss = float("inf")

    bad_epochs = resume["bad_epochs"] if resume else 0
    start_epoch = resume["epoch"] + 1 if resume else 1
    total_epochs = cfg["head_epochs"] + cfg["finetune_epochs"]
    active_stage = None
    optimizer = scaler = None

    print(f"category={args.category}, device={device}, size={cfg['size']}")
    print(f"train={len(splits['train'])}, val={len(splits['val'])}")

    for epoch in range(start_epoch, total_epochs + 1):
        stage = "head" if epoch <= cfg["head_epochs"] else "finetune"

        if stage != active_stage:
            # 第二阶段从第一阶段验证效果最好的模型开始。
            if stage == "finetune" and epoch == cfg["head_epochs"] + 1:
                model.load_state_dict(load_checkpoint(best_path)["model"])
                bad_epochs = 0

            optimizer = make_optimizer(model, stage, cfg)
            scaler = torch.amp.GradScaler("cuda", enabled=cfg["amp"])

            # 只有仍在同一阶段续训时，才恢复该阶段优化器。
            if resume and stage == resume["stage"]:
                optimizer.load_state_dict(resume["optimizer"])
                scaler.load_state_dict(resume["scaler"])

            active_stage = stage

        # 每轮独立设种子，便于从完整 epoch 边界恢复。
        seed_everything(cfg["seed"] + epoch)
        print(f"\nEpoch {epoch}/{total_epochs}, stage={stage}", flush=True)

        train_loss, _, _, _ = run_epoch(
            model, train_loader, criterion, device, cfg["amp"],
            optimizer=optimizer, scaler=scaler,
        )
        val_loss, labels, scores, paths = run_epoch(
            model, val_loader, criterion, device, cfg["amp"]
        )
        val_auc = float(roc_auc_score(labels, scores))
        history.append({
            "epoch": epoch,
            "stage": stage,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_auroc": val_auc,
        })

        # 先比较 AUROC；AUROC 相同时，再比较验证 loss。
        auc_tolerance = 1e-8
        loss_min_delta = 1e-6

        auc_improved = val_auc > best_auc + auc_tolerance
        auc_tied = abs(val_auc - best_auc) <= auc_tolerance
        loss_improved = val_loss < best_val_loss - loss_min_delta

        should_save = auc_improved or (auc_tied and loss_improved)

        if should_save:
            reason = (
                "验证 AUROC 提高"
                if auc_improved
                else "验证 AUROC 相同，验证 loss 降低"
            )

            best_auc = val_auc
            best_val_loss = val_loss
            bad_epochs = 0

            # 模型参数改变后，必须重新根据验证集选择阈值。
            threshold = choose_threshold(labels, scores)
            result = calculate_metrics(labels, scores, threshold)
            result["val_loss"] = float(val_loss)
            result["best_epoch"] = epoch
            result["selection_rule"] = "auroc_then_val_loss"

            save_checkpoint(best_path, {
                "model": model.state_dict(),
                "config": cfg,
                "epoch": epoch,
                "threshold": threshold,
                "val_loss": float(val_loss),
                "val_metrics": result,
                "selection_rule": "auroc_then_val_loss",
            })

            save_json(output / "best_val_metrics.json", result)

            write_predictions(
                output / "val_predictions.csv",
                paths, labels, scores, threshold,
            )

            print(
                f"Saved best.pt: epoch={epoch}, "
                f"AUROC={best_auc:.6f}, "
                f"val_loss={best_val_loss:.6f}, "
                f"threshold={threshold:.6f}; "
                f"原因：{reason}",
                flush=True,
            )

        elif stage == "finetune":
            bad_epochs += 1
            print(
                f"本轮未改善：{bad_epochs}/{cfg['patience']}；"
                f"当前最佳 AUROC={best_auc:.6f}, "
                f"对应 val_loss={best_val_loss:.6f}",
                flush=True,
            )

        finished = (
            epoch == total_epochs
            or (stage == "finetune" and bad_epochs >= cfg["patience"])
        )

        save_checkpoint(last_path, {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "config": cfg,
            "splits": splits,
            "epoch": epoch,
            "stage": stage,
            "best_auc": best_auc,
            "best_val_loss": best_val_loss,
            "selection_rule": "auroc_then_val_loss",
            "bad_epochs": bad_epochs,
            "history": history,
            "finished": finished,
        })
        save_json(output / "history.json", history)
        print(
            f"train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, "
            f"val_AUROC={val_auc:.4f}", flush=True,
        )

        if finished:
            if epoch < total_epochs:
                print("Early stopping")
            break

    draw_history(history, output / "learning_curves.png")
    print(f"\n训练完成，最佳模型：{best_path}")
    print("尚未读取测试标签。确定实验方案后，再运行 eval。")


def evaluate(args, root, device):
    output = Path(args.output).resolve() / args.category
    checkpoint = load_checkpoint(output / "best.pt")
    cfg = checkpoint["config"]

    if cfg["category"] != args.category:
        raise ValueError("模型类别与测试类别不一致")

    # 测试答案只在此函数读取。
    labels_file = root / "image_anomaly_labels.json"
    mapping = json.loads(labels_file.read_text(encoding="utf-8"))
    paths = sorted((root / args.category / "test").glob("*.png"))
    if not paths:
        raise ValueError("没有找到测试图片")

    rows = []
    for path in paths:
        relative = path.relative_to(root).as_posix()
        item = mapping[relative]
        if item["label"] not in ("good", "bad"):
            raise ValueError(f"未知标签：{relative}")
        rows.append({
            "path": relative,
            "label": int(item["label"] == "bad"),
        })

    model = make_model(pretrained=False).to(device)
    model.load_state_dict(checkpoint["model"])
    loader = make_loader(
        root, rows, cfg["size"], args.batch_size, args.workers
    )
    amp = device.type == "cuda" and cfg["amp"]
    _, labels, scores, names = run_epoch(
        model, loader, nn.BCEWithLogitsLoss(), device, amp
    )

    threshold = checkpoint["threshold"]  # 使用验证阈值，不能在测试集重选
    result = calculate_metrics(labels, scores, threshold)
    result["best_epoch"] = checkpoint["epoch"]
    save_json(output / "test_metrics.json", result)
    write_predictions(
        output / "test_predictions.csv",
        names, labels, scores, threshold,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def smoke_test(args, root, device):
    """检查真实图片在两种训练阶段都能运行，不用于比较模型效果。"""
    rows = collect_train(root, args.category)
    splits = split_train(rows, args.seed)
    subset = []
    for label in (0, 1):
        subset.extend(
            [r for r in splits["train"] if r["label"] == label]
            [:args.batch_size * 3]
        )

    loader = make_loader(
        root, subset, args.size, args.batch_size,
        args.workers, augment=True,
    )
    # 不下载预训练权重；试跑只检验计算和显存。
    model = make_model(pretrained=False).to(device)
    cfg = {
        "head_lr": 1e-3,
        "finetune_head_lr": 1e-4,
        "backbone_lr": 1e-5,
        "weight_decay": 1e-4,
    }
    amp = device.type == "cuda" and not args.no_amp
    criterion = nn.BCEWithLogitsLoss()

    for stage in ("head", "finetune"):
        optimizer = make_optimizer(model, stage, cfg)
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        loss, _, _, _ = run_epoch(
            model, loader, criterion, device, amp,
            optimizer=optimizer, scaler=scaler, max_batches=3,
        )
        print(f"{stage}: smoke passed, loss={loss:.4f}")
        if device.type == "cuda":
            peak = torch.cuda.max_memory_allocated() / 1024**3
            print(f"PyTorch peak allocated memory: {peak:.2f} GiB")

    print("短试跑通过；未保存模型，没有使用验证或测试标签。")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["check", "smoke", "train", "eval"])
    parser.add_argument("--category", choices=["hazelnut", "zipper"], required=True)
    parser.add_argument("--data-root", default=str(PROJECT / "data"))
    parser.add_argument("--output", default=str(PROJECT / "outputs" / "resnet18_1024"))
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--head-epochs", type=int, default=5)
    parser.add_argument("--finetune-epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument(
        "--weights",
        help="可选：提前下载的官方 ResNet-18 ImageNet .pth 权重路径",
    )
    args = parser.parse_args()

    for name in ("size", "batch_size", "head_epochs", "finetune_epochs", "patience"):
        if getattr(args, name) < 1:
            parser.error(f"{name} 必须大于 0")
    if args.workers < 0:
        parser.error("workers 不能小于 0")

    root = find_data_root(args.data_root)
    if args.mode == "check":
        check_data(root, args.category)
        return

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "没有可用 GPU。请在 Crater 申请 GPU 作业；"
            "仅做 CPU 调试时可显式加 --device cpu。"
        )

    device = torch.device(args.device)
    seed_everything(args.seed)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    if args.mode == "smoke":
        smoke_test(args, root, device)
    elif args.mode == "train":
        train(args, root, device)
    else:
        evaluate(args, root, device)


if __name__ == "__main__":
    main()