"""One queued experiment per invocation. All model selection uses validation only."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    auc,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader, Dataset

from q1.common import DATA, digest, media, read, save
from q1.models import build
from q1.plan import grid, load_rows, partitions
from q1.probe import (
    PROBE,
    FrozenVideoFeatures,
    embedded_dataset,
    load_encoder,
    probe_head,
)
from q1.splits import REPORT, write_csv


def resize(image, geometry, size):
    w, h = size
    if geometry == "stretch":
        return cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
    if geometry not in ("ap_sar", "letterbox"):
        raise ValueError(geometry)
    oh, ow = image.shape[:2]
    scale = min(w / ow, h / oh)
    rw, rh = max(1, round(ow * scale)), max(1, round(oh * scale))
    resized = cv2.resize(image, (rw, rh), interpolation=cv2.INTER_AREA)
    left, top = (w - rw) // 2, (h - rh) // 2
    return cv2.copyMakeBorder(
        resized,
        top,
        h - rh - top,
        left,
        w - rw - left,
        cv2.BORDER_CONSTANT,
        value=(115,) * 3,
    )


class Clips(Dataset):
    def __init__(self, rows, job, n):
        self.rows, self.job, self.n = rows, job, n

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        path = media(row)
        cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
        frames = {}
        indices = np.rint(np.linspace(0, row["frames"] - 1, self.n)).astype(int)
        wanted = set(indices)
        try:
            for j in range(row["frames"]):
                if not cap.grab():
                    raise ValueError(f"Bad frame {path} {j}")
                if j in wanted:
                    ok, img = cap.retrieve()
                    if not ok:
                        raise ValueError(path)
                    frames[j] = resize(img, self.job["geometry"], self.job["size"])
        finally:
            cap.release()
        rgb = np.stack([frames[j] for j in indices])[:, :, :, ::-1].copy()
        x = torch.from_numpy(rgb).permute(3, 0, 1, 2).float() / 255
        if self.job["model"] == "r2plus1d_18":
            mean, std = [0.43216, 0.394666, 0.37645], [0.22803, 0.22145, 0.216989]
        elif self.job["model"] in ("swin3d_t", PROBE):
            mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        else:
            mean, std = [0.45] * 3, [0.225] * 3

        def channel(v):
            return torch.tensor(v).view(3, 1, 1, 1)

        return (x - channel(mean)) / channel(std), row["label"], row["video_id"]


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    rows = []
    for x, y, ids in loader:
        logits = model(x.to(device)).float().cpu()
        for v, label, score, p in zip(
            ids, y.tolist(), logits.tolist(), logits.softmax(1)[:, 1].tolist()
        ):
            rows.append(
                {
                    "video_id": v,
                    "label": label,
                    "logit0": score[0],
                    "logit1": score[1],
                    "probability": p,
                }
            )
    y = [r["label"] for r in rows]
    p = np.array([r["probability"] for r in rows])
    precision, recall, _ = precision_recall_curve(y, p)
    fp, tp, _ = roc_curve(y, p)
    return {
        "accuracy": accuracy_score(y, p >= 0.5),
        "macro_f1": f1_score(y, p >= 0.5, average="macro"),
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": auc(recall, precision),
        "fpr95": float(fp[tp >= 0.95][0]),
    }, rows


def checkpoint(path, content):
    tmp = path.with_suffix(".tmp")
    torch.save(content, tmp)
    tmp.replace(path)


def check_device(cfg, pilot):
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Select exactly one visible GPU")
    if not pilot and torch.cuda.get_device_name(0) != cfg["gpu"]:
        raise RuntimeError("Paper runs require exactly one visible " + cfg["gpu"])


def run(idx, output, resume=False, smoke=False, pilot=False):
    spec = read(DATA / "jobs.json")
    job, cfg = spec["jobs"][idx], spec["config"]
    probe = job["model"] == PROBE
    if not smoke:
        check_device(cfg, pilot)
    rows = load_rows(job["dataset"], job["protocol"], verify=True)
    split = read(REPORT)["datasets"][job["dataset"]]["files"][job["protocol"]]
    parts = partitions(rows, job["test"], job["val"])
    if (
        split["sha256"] != job["split_sha256"]
        or grid(parts["train"], job["geometry"], job["budget"]) != job["size"]
    ):
        raise ValueError("Stale job. Repeat plan.")
    torch.manual_seed(job["seed"])
    if smoke:
        torch.set_num_threads(3)
        sample = Clips(parts["train"], job, cfg["frames"])[0][0]
        model = (
            torch.nn.Sequential(FrozenVideoFeatures(load_encoder(False)), probe_head())
            if probe
            else build(job["model"], False)
        ).eval()
        with torch.no_grad():
            logits = model(sample[None])
            if logits.shape != (1, 2) or not torch.isfinite(logits).all():
                raise ValueError("Invalid logits")
        print(
            "CPU pipeline check passed",
            job["dataset"],
            job["model"],
            list(sample.shape),
        )
        return
    device = torch.device("cuda:0")
    code = {
        p.name: digest(p) for p in [Path("train.py"), *sorted(Path("q1").glob("*.py"))]
    }
    meta = {
        "job": job,
        "config": cfg,
        "code": code,
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(0),
        "mode": "pilot" if pilot else "paper",
    }
    key = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()[:16]
    folder = output / meta["mode"] / job["dataset"] / job["model"] / key
    folder.mkdir(parents=True, exist_ok=resume)
    save(folder / "run.json", meta)
    latest = folder / "last.pt"
    if (folder / ("pilot.json" if pilot else "metrics.json")).exists():
        return
    datasets = {
        part: Clips(part_rows, job, cfg["frames"])
        for part, part_rows in parts.items()
        if not pilot or part != "test"
    }
    if probe:
        encoder = FrozenVideoFeatures(load_encoder(True)).to(device).eval()
        # Deterministic, per-clip encoding. No statistics fitted across partitions.
        for part in ("train", "val"):
            datasets[part] = embedded_dataset(
                encoder, datasets[part], device, folder, part, cfg["workers"]
            )
        torch.manual_seed(job["seed"])
        model = probe_head().to(device)
    else:
        model = build(job["model"], not latest.exists()).to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"])
    scaler = torch.amp.GradScaler("cuda")
    history = []
    best = -1
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        scaler.load_state_dict(state["scaler"])
        history, best = state["history"], state["best"]
    batch = cfg["batch_size"]
    if cfg["effective_batch"] % batch:
        raise ValueError("Batch must divide effective batch")
    accum = cfg["effective_batch"] // batch

    def batches(part):
        return DataLoader(
            datasets[part],
            batch_size=batch,
            shuffle=part == "train",
            num_workers=0 if probe else cfg["workers"],
            pin_memory=True,
        )

    for epoch in range(len(history), 1 if pilot else cfg["epochs"]):
        torch.manual_seed(job["seed"] + epoch)
        model.train()
        opt.zero_grad(set_to_none=True)
        loader = batches("train")
        for i, (x, y, _) in enumerate(loader):
            group_start = (i // accum) * cfg["effective_batch"]
            denominator = min(cfg["effective_batch"], len(loader.dataset) - group_start)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = (
                    torch.nn.functional.cross_entropy(
                        model(x.to(device)), y.to(device), reduction="sum"
                    )
                    / denominator
                )
            scaler.scale(loss).backward()
            if (i + 1) % accum == 0 or i + 1 == len(loader):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
        sched.step()
        metrics, _ = evaluate(model, batches("val"), device)
        history.append(dict(epoch=epoch + 1, **metrics))
        if metrics["macro_f1"] > best:
            best = metrics["macro_f1"]
            checkpoint(folder / "best.pt", model.state_dict())
        write_csv(folder / "validation.csv", history, list(history[0]))
        checkpoint(
            latest,
            {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "scaler": scaler.state_dict(),
                "sched": sched.state_dict(),
                "history": history,
                "best": best,
            },
        )
        print(history[-1], flush=True)
    if pilot:
        save(folder / "pilot.json", {"gpu": meta["gpu"], "validation": history[-1]})
        return
    model.load_state_dict(
        torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    )
    if probe:
        datasets["test"] = embedded_dataset(
            encoder, datasets["test"], device, folder, "test", cfg["workers"]
        )
    metrics, results = evaluate(model, batches("test"), device)
    write_csv(folder / "test.csv", results, list(results[0]))
    save(folder / "metrics.json", metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", dest="idx", required=True, type=int)
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--resume", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument(
        "--pilot",
        action="store_true",
        help="One validation-only epoch on a single available GPU. Excluded from paper results.",
    )
    run(**vars(parser.parse_args()))
