"""Build the two-class P2 extension used in the v1.1 detector study.

Usage: python init_p2.py --source path/to/distance.pt [--test]
Requires Ultralytics 8.3.228. Existing files in this script's folder are
replaced. The source checkpoint remains read-only. CPU-only construction.
"""
from pathlib import Path
import argparse
from copy import deepcopy
import hashlib
import json
import math
import os

DIR = Path(__file__).resolve().parent
LAUNCH = Path.cwd()
os.environ.update(CUDA_VISIBLE_DEVICES="-1", YOLO_OFFLINE="true",
                  YOLO_AUTOINSTALL="false", WANDB_DISABLED="true",
                  PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2",
                  OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="2")
for key in ("YOLO_CONFIG_DIR", "MPLCONFIGDIR", "TORCH_HOME"):
    local = DIR / "cache" / key
    local.mkdir(parents=True, exist_ok=True)
    os.environ[key] = str(local)
os.chdir(DIR)

import torch
import yaml
import ultralytics
from ultralytics import YOLO
from ultralytics.nn.tasks import SegmentationModel

torch.set_num_threads(2)


def construct(path):
    if ultralytics.__version__ != "8.3.228":
        raise RuntimeError("The study uses ultralytics==8.3.228")
    torch.manual_seed(993)
    initial = YOLO(str(path))
    parent = initial.model.cpu().float().eval()
    cfg = deepcopy(parent.yaml)
    assert cfg["nc"] == 2 and cfg["scale"] == "n" and parent.names[1].lower() == "weed"
    assert len(parent.model) == 24 and cfg["head"][-1][0] == [16, 19, 22]
    assert cfg["head"][-1][2:] == ["Segment", ["nc", 32, 256]]
    # Preserve the three reference feature maps and the original P3-driven
    # prototype generator. The fourth detection level adds four P2 cells
    # per P3 cell with trainable fusion of P3 context and P2 image detail.
    cfg["yaml_file"] = "yolo11n-p2-seg.yaml"
    cfg["head"][-1:] = [
        [16, 1, "nn.Upsample", ["None", 2, "nearest"]],      # layer 23
        [[-1, 2], 1, "Concat", [1]],                          # layer 24
        [-1, 1, "Conv", [256, 1, 1]],                         # layer 25, 64 channels at n scale
        [[16, 19, 22, 25], 1, "Segment", ["nc", 32, 256]],   # layer 26
    ]
    yaml_path = DIR / cfg["yaml_file"]
    yaml_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    new = SegmentationModel(deepcopy(cfg), ch=3, nc=2, verbose=False).cpu().float().eval()
    assert new.stride.tolist() == [8, 16, 32, 4]
    new.names = {0: "crop", 1: "weed"}
    new.task = "segment"
    new.args = {"task": "segment", "imgsz": 608, "single_cls": False, "model": "p2-init.pt"}

    # Copy every original tensor into its matching module, including batch
    # normalization state, DFL projection, mask prototypes and all three heads.
    old = parent.state_dict()
    state = new.state_dict()
    transferred = {}
    for key, tensor in old.items():
        dest = key.replace("model.23.", "model.26.", 1)
        assert dest in state and state[dest].shape == tensor.shape
        transferred[dest] = tensor
    result = new.load_state_dict(transferred, strict=False)
    extra = ("model.25.", "model.26.cv2.3.", "model.26.cv3.3.", "model.26.cv4.3.")
    assert not result.unexpected_keys and all(n.startswith(extra) for n in result.missing_keys)
    for key, tensor in transferred.items():
        assert torch.equal(tensor, new.state_dict()[key]), key

    head = new.model[26]
    with torch.no_grad():
        # Start P2 from the learned P3 box/class/mask-coefficient branches.
        # New branches have independent weights and can diverge during fitting.
        for branches in (head.cv2, head.cv3, head.cv4):
            branches[3].load_state_dict(branches[0].state_dict(), strict=True)
        head.cv3[3][-1].bias.sub_(math.log(4.0))
        proj = new.model[25].conv.weight
        assert proj.shape == (64, 128, 1, 1)
        proj[:, :64, 0, 0].copy_(torch.eye(64))
        proj[:, 64:, 0, 0].copy_(0.1 * torch.eye(64))
    # Do not copy optimizer state, validation records or parent run arguments.
    target = DIR / "p2-init.pt"
    payload = {k: initial.ckpt[k] for k in ("version", "license", "docs")}
    payload.update(epoch=-1, ema=None, model=new, optimizer=None, updates=0,
                   train_args=new.args.copy())
    torch.save(payload, target)
    metadata = dict(
        source=path.name, source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        source_parameters=sum(t.numel() for t in parent.parameters()),
        all_source_tensors_transferred=len(transferred),
        added_tensors=len(result.missing_keys),
        p2_parameters=sum(t.numel() for t in new.parameters()),
        ultralytics=ultralytics.__version__, torch=str(torch.__version__),
        strides=new.stride.tolist(), prototype_stride=4,
        sources=head.f, fusion="Conv+BN+SiLU, 1x1 projection initialized [I, 0.1 I]",
        branch_init="P3 box, class and mask coefficient copies. Class biases reduced by log(4).",
        original_yolo11_license=initial.ckpt.get("license"),
    )
    model = YOLO(str(target)).model.eval()
    # Test the reconstruction path used by YOLO.train. It instantiates the
    # network from the embedded YAML, then copies the checkpoint tensors.
    train_net = SegmentationModel(deepcopy(model.yaml), ch=3, nc=2, verbose=False).eval()
    train_net.load(model, verbose=False)
    for key, tensor in state.items():
        assert torch.equal(train_net.state_dict()[key], tensor), key
    (DIR / "p2-init.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata), flush=True)
    return parent, target


def check(parent, target):
    import numpy as np
    import onnx
    import onnxruntime as ort
    from ultralytics.cfg import get_cfg
    loaded = YOLO(str(target))
    net = loaded.model.eval()
    # Original P3, P4, P5 proposal channels and the prototype plane must be
    # unchanged. Check before optimization, with P2 appended as the last level.
    with torch.no_grad():
        for dim in [160, 672]:
            x = torch.rand(1, 3, dim, dim)
            ref, (_, _, proto) = parent(x)
            pred, (_, _, out) = net(x)
            expected = sum((dim // int(s)) ** 2 for s in net.stride)
            assert pred.shape == (1, 38, expected)
            assert out.shape == (1, 32, dim // 4, dim // 4)
            assert torch.isfinite(pred).all() and torch.isfinite(out).all()
            torch.testing.assert_close(pred[:, :, :ref.shape[2]], ref, rtol=2e-5, atol=1e-4)
            torch.testing.assert_close(out, proto, rtol=0, atol=0)
            print("Forward", dim, pred.shape, out.shape, flush=True)

    # A dummy differentiable crop/weed segmentation batch tests the loss path.
    net.train()
    net.args = get_cfg(overrides={"task": "segment", "overlap_mask": False, "mask_ratio": 4})
    masks = torch.zeros(2, 40, 40)
    masks[0, 17:22, 17:22] = 1
    masks[1, 10:30, 10:30] = 1
    batch = {"img": torch.rand(2, 3, 160, 160), "batch_idx": torch.tensor([0., 1.]),
             "cls": torch.tensor([[1.], [0.]]),
             "bboxes": torch.tensor([[.49, .49, .125, .125], [.5, .5, .5, .5]]),
             "masks": masks}
    loss, parts = net(batch)
    loss.sum().backward()
    grad = net.model[25].conv.weight.grad
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    print("Loss", parts.tolist(), "new projection gradient", float(grad.abs().sum()), flush=True)

    clean = YOLO(str(target))
    exported = Path(clean.export(format="onnx", device="cpu", imgsz=160, opset=17,
                                 dynamic=False, nms=False, simplify=False))
    onnx.checker.check_model(str(exported))
    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = 2
    session_options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(exported), session_options, providers=["CPUExecutionProvider"])
    x = torch.rand(1, 3, 160, 160)
    with torch.no_grad():
        y, (_, _, m) = YOLO(str(target)).model.eval()(x)
    outputs = session.run(None, {session.get_inputs()[0].name: x.numpy()})
    assert len(outputs) == 2
    for exact, actual in zip([y, m], outputs):
        diff = np.abs(exact.numpy() - actual)
        print("ONNX", actual.shape, "max deltas", float(diff.max()), flush=True)
        np.testing.assert_allclose(actual, exact.numpy(), atol=.002, rtol=2e-4)
    print("P2 initialization checks passed", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=DIR.parent / "kit/work/distance/trained/distance.pt")
    cli.add_argument("--test", action="store_true")
    args = cli.parse_args()
    base, checkpoint = construct((LAUNCH / args.source).resolve())
    if args.test:
        check(base, checkpoint)
