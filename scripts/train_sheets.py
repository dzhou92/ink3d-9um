"""Train on hand-labelled sheets and 3D ink scribbles together.

    python scripts/train_sheets.py RUN --init runs/ft1/last.pt|stos|none --side 32 --steps 12000 [--resume]
A sheet label is compared with the strongest ink the 3D output shows within 4 voxels of the sheet (a smooth maximum).
Models are compared on the sheets of two scrolls that are not trained on here; PHerc. 0841 is never read.
"""
import argparse, copy, json, math, queue, threading, time
from pathlib import Path
import numpy as np, torch
from torch.nn import functional as F
from ink3d.augment import grey, orientation, turn, turn_points
from ink3d.data import Labels, coarse_volume, crop
from ink3d.flat import DEPTH, SIDE, sheet_crop
from ink3d.model import InkNet, standardize
from ink3d.sheets import CHOOSE, TRAIN, sheets
from ink3d.volume import DATA

a = argparse.ArgumentParser(); a.add_argument("run"); a.add_argument("--init", default="none"); a.add_argument("--steps", type=int, default=12000)
a.add_argument("--side", type=int, default=32); a.add_argument("--sheets", type=int, default=6, help="sheet crops per step"); a.add_argument("--voxels", type=int, default=2, help="scribble crops per step")
a.add_argument("--lr", type=float, default=1e-4); a.add_argument("--seed", type=int, default=0); a.add_argument("--resume", action="store_true"); a.add_argument("--flat", action="store_true", help="windows turned so the papyrus lies flat"); a.add_argument("--stop", type=int, help="stop early, for a trial"); a = a.parse_args()
torch.manual_seed(a.seed); torch.backends.cudnn.benchmark = True; torch.backends.cuda.matmul.allow_tf32 = True
out = Path("runs") / a.run; out.mkdir(parents=True, exist_ok=True); json.dump(vars(a), open(out / "args.json", "w"), indent=1)
S, N = a.side, a.side * 3 // 4
get = (lambda sh, vol, rng: sheet_crop(sh, vol, rng)) if a.flat else (lambda sh, vol, rng: sh.crop(vol, rng, S, N))
assert not (a.flat and a.voxels), 'scribble crops are not turned: use --voxels 0'
 D = torch.arange(-4, 5, device="cuda").float()
ALL = list(TRAIN) + list(CHOOSE); vols = {s: coarse_volume(s, 1.0) for s in {k[0] for k in ALL}}
SH = {k: sheets(*k) for k in ALL}; KEYS = list(TRAIN); PR = np.array(list(TRAIN.values())) / sum(TRAIN.values())
W = {s: np.array([k.weight for k in SH[s]], float) ** 0.5 for s in TRAIN}; W = {s: w / w.sum() for s, w in W.items()}
SCRIB = ("PHerc0139", "PHerc1667", "PHercParis4", "PHerc0009B", "PHerc0500P2"); lab = {s: Labels(s) for s in SCRIB} if a.voxels else {}
print({f"{s} {h}": (len(v), sum(k.weight for k in v)) for (s, h), v in SH.items()}, "(sheets, tiles)", flush=True)
qs, qv, stop, errs = queue.Queue(48), queue.Queue(24), threading.Event(), []
def put(q, v):
    while not stop.is_set():
        try: q.put(v, timeout=1); return
        except queue.Full: pass
def worker(k):
    rng = np.random.default_rng([a.seed, k, int(time.time()) if a.resume else 0])
    try:
        while not stop.is_set():
            if a.voxels and k % 4 == 0: s = SCRIB[rng.choice(5, p=[0.4, 0.2, 0.2, 0.1, 0.1])]; put(qv, crop(vols[s], lab[s], rng, S, rng.random() < 0.5))
            else: s = KEYS[rng.choice(len(KEYS), p=PR)]; put(qs, get(SH[s][rng.choice(len(SH[s]), p=W[s])], vols[s[0]], rng))
    except BaseException as e: errs.append(e); stop.set()
for k in range(12): threading.Thread(target=worker, args=(k,), daemon=True).start()
def take(q, n):
    b = []
    while len(b) < n:
        if errs: raise errs[0]
        try: b.append(q.get(timeout=5))
        except queue.Empty: pass
    return [torch.from_numpy(np.stack(c)).cuda(non_blocking=True) for c in zip(*b)]

if a.init == "none": net = InkNet().cuda(); prep = lambda x: standardize(x)[:, None]; extra = {"config": net.config}
else:
    from ink3d.transfer import from_stos, load
    net = (from_stos(DATA / "stos-25.57m-linear-fs4.pt").cuda() if a.init == "stos" else load(a.init)[0]).requires_grad_(True).train(); prep = lambda x: x * 255
    extra = {"settings": __import__("dataclasses").asdict(net.net.config)}
def through(l, p, n):
    """Smooth maximum of the logits along the sheet's normal. l: B,S,S,S; p, n: B,N,N,3 -> B,N,N"""
    g = (p[:, None] + n[:, None] * D[None, :, None, None, None]) / (torch.tensor(l.shape[1:], device=l.device) - 1) * 2 - 1
    v = F.grid_sample(l[:, None], g.flip(-1), align_corners=True, padding_mode="border")[:, 0]
    return torch.logsumexp(v, 1) - math.log(len(D))
def balanced(l, y):
    k = y >= 0; e = F.binary_cross_entropy_with_logits(l, y.clamp(min=0).float(), reduction="none"); p, n = k * y.clamp(min=0), k * (1 - y.clamp(min=0))
    return 0.5 * (e * p).sum() / p.sum().clamp(min=50) + 0.5 * (e * n).sum() / n.sum().clamp(min=50)
ema = copy.deepcopy(net).requires_grad_(False); opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=0.02, betas=(0.9, 0.98))
sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05, div_factor=20, final_div_factor=50); first = 0
if a.resume and (out / "resume.pt").exists():
    c = torch.load(out / "resume.pt", map_location="cuda", weights_only=True); net.load_state_dict(c["net"]); ema.load_state_dict(c["ema"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"]); first = c["step"]; print("resumed at", first, flush=True)
vr = np.random.default_rng(5); vs = {s[0]: [get(SH[s][i % len(SH[s])], vols[s[0]], vr) for i in range(240 if S <= 48 and not a.flat else 80)] for s in CHOOSE}
def auc(s, y):
    k = torch.empty_like(s, dtype=torch.float64); k[s.argsort()] = torch.arange(1, len(s) + 1, dtype=torch.float64, device=s.device); n = y.sum().double(); return float((k[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n)))
@torch.no_grad()
def validate():
    ema.eval(); r = {}
    for s, v in vs.items():
        L, Y = [], []
        for i in range(0, len(v), 8):
            x, p, n, y = [torch.from_numpy(np.stack(c)).cuda() for c in zip(*v[i:i + 8])]
            with torch.autocast("cuda", torch.bfloat16): l = ema(prep(x.float() / 255))
            t = through(l.float(), p, n); L.append(t[y >= 0]); Y.append(y[y >= 0] == 1)
        r[s] = round(auc(torch.cat(L), torch.cat(Y)), 3)
    return r | {"mean": round(sum(r.values()) / len(r), 4)}
def save(step):
    for f, o in (("last.pt", {"model": ema.state_dict(), **extra, "step": step, "args": vars(a)}), ("resume.pt", {"net": net.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step})):
        torch.save(o, out / (f + ".tmp")); (out / (f + ".tmp")).replace(out / f)
print(json.dumps({"step": first, "choose": validate()}), flush=True); t0, acc = time.time(), []
for step in range(first + 1, a.steps + 1):
    x, p, n, y = take(qs, a.sheets); m = len(x)
    if a.flat:  # already turned at random; mirror half of the steps
        x = grey(x.float())
        if torch.rand(()) < 0.5: s = torch.tensor([1, 1, -1], device="cuda"); x, p, n = x.flip(3), p * s + torch.tensor([0, 0, SIDE - 1], device="cuda"), n * s
    else: o = orientation(); x = grey(turn(x.float(), o)); p, n = turn_points(p, o, S), turn_points(n, o, S, True)
    if a.voxels:
        xv, yv = take(qv, a.voxels); o = orientation(); yv = turn(yv, o); xv = grey(turn(xv.float(), o)); yv = torch.where(xv > 0, yv, -1); x = torch.cat([x, xv])
    with torch.autocast("cuda", torch.bfloat16): l = net(prep(x))
    l = l.float(); ls = balanced(through(l[:m], p, n), y); lv = balanced(l[m:], yv) if a.voxels else ls * 0
    opt.zero_grad(set_to_none=True); (ls + 0.5 * lv).backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
    with torch.no_grad(): torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1 - min(0.999, step / (step + 10)))
    acc.append(torch.stack([ls.detach(), lv.detach()]))
    if step % 100 == 0: print(json.dumps({"step": step, "sheet_loss, voxel_loss": [round(v, 3) for v in torch.stack(acc).mean(0).tolist()], "queues": [qs.qsize(), qv.qsize()], "sec": round(time.time() - t0)}), flush=True); acc = []
    if step % 1000 == 0 or step == a.steps: print(json.dumps({"step": step, "choose": validate()}), flush=True); save(step)
    if a.stop and step >= a.stop: print(json.dumps({"stopped": step, "choose": validate(), "GB": round(torch.cuda.max_memory_allocated() / 1e9, 1)})); break
stop.set()
