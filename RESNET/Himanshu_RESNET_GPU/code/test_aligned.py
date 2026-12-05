"""Checks for the aligned CPU-comparison experiment. Run from code/:

    python test_aligned.py                 # all checks, incl. a tiny training run
    python test_aligned.py --no-run        # skip the tiny training run

Each check prints PASS or raises an AssertionError.
"""

import argparse
import csv
import inspect
import json
import math
import os
import shutil
import tempfile

import torch
from torch.utils.data import DataLoader, TensorDataset, random_split

import config
from dataset import get_cifar10_split_loaders
from model import build_resnet18
import train_aligned


def ok(msg):
    print("PASS |", msg)


def check_model():
    torch.manual_seed(config.RANDOM_SEED)
    m = build_resnet18(config.NUM_CLASSES)
    n = sum(p.numel() for p in m.parameters() if p.requires_grad)
    assert n == 11_173_962, n
    assert m.conv1.kernel_size == (3, 3) and m.conv1.stride == (1, 1) and m.conv1.bias is None
    assert isinstance(m.maxpool, torch.nn.Identity) and m.fc.in_features == 512
    with torch.no_grad():
        out = m(torch.randn(128, 3, 32, 32))
    assert tuple(out.shape) == (128, 10)
    ok(f"model: {n:,} trainable parameters, [128,3,32,32] -> {list(out.shape)}")


def check_split(data_dir, tmp):
    path = os.path.join(tmp, "split.json")
    tr, va, te, info = get_cifar10_split_loaders(
        data_dir=data_dir, batch_size=config.BATCH_SIZE, num_workers=0,
        split_indices_path=path)
    a, b = set(tr.dataset.indices), set(va.dataset.indices)
    assert (len(tr.dataset), len(va.dataset), len(te.dataset)) == (45_000, 5_000, 10_000)
    assert not (a & b) and len(a | b) == 50_000
    # a second call regenerates the same split and verifies it against the file
    _, _, _, info2 = get_cifar10_split_loaders(data_dir=data_dir, num_workers=0,
                                               split_indices_path=path)
    assert info2["train_sha256"] == info["train_sha256"]
    assert "verified_against_saved_file" in info2
    saved = json.load(open(path))
    assert len(saved["train_indices"]) == 45_000 and len(saved["val_indices"]) == 5_000
    # loaders: train shuffles with its own generator; val and test do not shuffle
    assert isinstance(tr.sampler, torch.utils.data.RandomSampler) and tr.generator is not None
    assert isinstance(va.sampler, torch.utils.data.SequentialSampler)
    assert isinstance(te.sampler, torch.utils.data.SequentialSampler)
    assert tr.batch_size == va.batch_size == te.batch_size == 128 and not tr.drop_last
    ok(f"split: 45,000 train / 5,000 val (disjoint, cover 50,000) / 10,000 test; "
       f"repeatable (train sha256 {info['train_sha256'][:12]}); val/test unshuffled; "
       f"final partial batch kept")
    return info


def _first_ids(nw, persistent, epochs=3):
    ds = TensorDataset(torch.arange(50_000))
    tr, _ = random_split(ds, [45_000, 5_000], generator=torch.Generator().manual_seed(42))
    dl = DataLoader(tr, batch_size=128, shuffle=True, num_workers=nw,
                    generator=torch.Generator().manual_seed(42),
                    persistent_workers=persistent and nw > 0)
    return [torch.cat([b[0] for b in dl]).tolist() for _ in range(epochs)]


def check_shuffle_order():
    cpu_like = _first_ids(0, False)
    nw = config.ALIGNED_NUM_WORKERS
    gpu_like = _first_ids(nw, config.ALIGNED_PERSISTENT_WORKERS)
    assert gpu_like == cpu_like, "GPU loader order differs from the CPU loader order"
    pers = _first_ids(2, True)
    differs = [pers[e] != cpu_like[e] for e in range(3)]
    ok(f"shuffle: workers={nw}, persistent={config.ALIGNED_PERSISTENT_WORKERS} gives the same "
       f"image order as the CPU loader (workers=0) in epochs 1-3; persistent_workers=True "
       f"would differ in epochs {[e + 1 for e, d in enumerate(differs) if d]}")


def check_rules_and_timing_source():
    f = train_aligned.is_strict_improvement
    assert f(0.5, float("inf")) and f(0.49, 0.5) and not f(0.5, 0.5) and not f(0.6, 0.5)
    nan, inf = float("nan"), float("inf")
    assert not f(nan, inf) and not f(nan, 0.5) and not f(inf, inf)   # non-finite never selected
    src = inspect.getsource(train_aligned.run_aligned)
    i_sync1 = src.index("sync(device)\n            t0 = time.perf_counter()")
    i_loop = src.index("for step, (images, labels) in enumerate(train_loader)")
    i_sync2 = src.index("sync(device)\n            train_time = time.perf_counter() - t0")
    i_val = src.index("evaluate(model, val_loader")
    i_test = src.index("evaluate(\n        test_model, test_loader")
    assert i_sync1 < i_loop < i_sync2 < i_val < i_test
    # the test loader is passed to evaluate() exactly once, after the epoch loop
    assert src.count("evaluate(") == 2 and src.count("test_model, test_loader") == 1
    assert src.index("for epoch in range(1, epochs + 1):") < i_val < i_test
    ok("checkpoint rule is strict (< only, ties and NaN/inf rejected); timer = sync -> start -> "
       "train loop -> sync -> stop; validation after the timer; test called once, after training")


def check_nonfinite_eval():
    """evaluate() must report a non-finite loss instead of crashing the run."""
    class Inf(torch.nn.Module):
        def forward(self, x):
            return torch.full((x.size(0), 10), float("inf"))
    dl = DataLoader(TensorDataset(torch.zeros(10, 3, 32, 32), torch.zeros(10, dtype=torch.long)),
                    batch_size=4)
    loss, acc, correct, seen = train_aligned.evaluate(
        Inf(), dl, torch.nn.CrossEntropyLoss(), torch.device("cpu"), False, None, False)
    assert not math.isfinite(loss) and seen == 10
    assert not train_aligned.is_strict_improvement(loss, float("inf"))
    ok(f"non-finite evaluation loss ({loss}) is returned and flagged, not raised, "
       f"and can never become the selected checkpoint")


def check_tiny_run(data_dir, tmp, device):
    for prec in config.ALIGNED_PRECISIONS:
        s = train_aligned.run_aligned(
            precision=prec, epochs=3, device_name=device, allow_cpu=True, smoke=True,
            max_steps=4, warmup_steps=2, data_dir=data_dir, results_dir=tmp)
        ev = s["events"]
        assert ev[-1][0] == "test" and sum(e[0] == "test" for e in ev) == 1
        for e in range(1, 4):
            assert ev.index(("train", e)) < ev.index(("val", e))
        rows = list(csv.DictReader(open(s["epoch_csv"])))
        best, saved = float("inf"), []
        for r in rows:
            v = float(r["val_loss"])                     # may be nan/inf in tiny runs
            assert (r["val_loss_finite"] == "True") == math.isfinite(v)
            assert (r["checkpoint_saved"] == "True") == (v < best)
            if v < best:
                best, saved = v, saved + [int(r["epoch"])]
        assert s["best_epoch"] == saved[-1]
        ck = torch.load(s["checkpoint"], map_location="cpu", weights_only=True)
        assert ck["best_epoch"] == s["best_epoch"]
        cfg = json.load(open(s["config_path"]))
        assert cfg["warmup"]["weights_restored_bit_identical"] is True
        assert cfg["grad_scaler_enabled"] == (prec == "AMP_FP16")
        flagged = [r["epoch"] for r in rows if r["val_loss_finite"] != "True"]
        ok(f"tiny {prec} run on {cfg['device']}: order {ev}; checkpoints at epochs {saved}; "
           f"best epoch {s['best_epoch']}; warm-up reset bit-identical"
           + (f"; non-finite val loss flagged (not selected) in epochs {flagged}" if flagged else ""))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=config.DATA_DIR)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-run", action="store_true")
    a = p.parse_args()
    tmp = tempfile.mkdtemp(prefix="aligned_test_")
    try:
        check_model()
        check_split(a.data_dir, tmp)
        check_shuffle_order()
        check_rules_and_timing_source()
        check_nonfinite_eval()
        if not a.no_run:
            check_tiny_run(a.data_dir, tmp, a.device)
        print("All aligned-experiment checks passed.")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
