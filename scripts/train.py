"""Train the coarse-scan 3D ink model.  python scripts/train.py RUN --steps 10000"""
import argparse, copy, json, queue, threading, time
from pathlib import Path
import numpy as np, torch
from torch.nn import functional as F
from ink3d.data import Labels, coarse_volume, crop
from ink3d.model import InkNet, standardize

a = argparse.ArgumentParser()
a.add_argument("run"); a.add_argument("--steps", type=int, default=10000); a.add_argument("--side", type=int, default=96)
a.add_argument("--batch", type=int, default=4); a.add_argument("--lr", type=float, default=6e-4); a.add_argument("--seed", type=int, default=0)
a.add_argument("--weights", default="PHerc0139=0.5,PHerc1667=0.35,PHercParis4=0.15")
a.add_argument("--init", choices=("none", "stos"), default="none")
a.add_argument("--resume", action="store_true")
a = a.parse_args()
VAL = (4700, 5000)  # PHerc0139 slab kept for validation, with a guard as wide as a crop on both sides
out = Path("runs") / a.run; out.mkdir(parents=True, exist_ok=True)
json.dump(vars(a) | {"val_z_PHerc0139": VAL}, open(out / "args.json", "w"), indent=1)
torch.manual_seed(a.seed); torch.backends.cudnn.benchmark = True
w = {k: float(v) for k, v in (x.split("=") for x in a.weights.split(","))}
names, probs = list(w), np.array(list(w.values())) / sum(w.values())
guard = a.side
sets = {s: (coarse_volume(s, 2.5), Labels(s, (lambda z: (z < VAL[0] - guard) | (z >= VAL[1] + guard)) if s == "PHerc0139" else None)) for s in names}
for s, (_, l) in sets.items(): print(s, len(l.zyx), "voxels, ink share", round(float(l.ink.mean()), 3), flush=True)

q, stop = queue.Queue(24), threading.Event()
def worker(k):
    rng = np.random.default_rng([a.seed, k, int(time.time()) if a.resume else 0])
    while not stop.is_set():
        s = names[rng.choice(len(names), p=probs)]
        item = crop(*sets[s], rng, a.side, rng.random() < 0.5)
        while not stop.is_set():
            try: q.put(item, timeout=1); break
            except queue.Full: pass
errs = []
def guarded(k):
    try: worker(k)
    except BaseException as e: errs.append(e); stop.set()
for k in range(8): threading.Thread(target=guarded, args=(k,), daemon=True).start()

def augment(x, y):
    perm = [0] + (1 + torch.randperm(3)).tolist(); x, y = x.permute(perm), y.permute(perm)
    f = [d for d in (1, 2, 3) if torch.rand(()) < 0.5]
    if f: x, y = x.flip(f), y.flip(f)
    B = len(x); r = lambda lo, hi: torch.empty(B, 1, 1, 1, device=x.device).uniform_(lo, hi)
    m = x > 0; z = x / 255
    if torch.rand(()) < 0.5:  # the coarse scans are blurrier than a pooled fine scan
        s = float(torch.empty(()).uniform_(0.3, 1.0)); t = torch.arange(-2, 3, device=x.device, dtype=torch.float32)
        k = torch.exp(-t**2 / (2 * s * s)); k = k / k.sum(); v = z[:, None]
        for sh in ((5, 1, 1), (1, 5, 1), (1, 1, 5)): v = F.conv3d(v, k.view(1, 1, *sh), padding=tuple(n // 2 for n in sh))
        z = v[:, 0]
    z = z.clamp(1e-3, 1) ** r(0.7, 1.4) * r(0.8, 1.25) + r(-0.08, 0.08)
    z = z + torch.randn_like(z) * r(0, 0.03)
    return torch.where(m, z.clamp(min=1e-3), 0), y

if a.init == "stos":
    from ink3d.transfer import from_stos
    from ink3d.volume import DATA
    net = from_stos(DATA / "stos-25.57m-linear-fs4.pt").cuda().requires_grad_(True); prep = lambda x: x * 255
    extra = {"settings": __import__("dataclasses").asdict(net.net.config)}
else:
    net = InkNet().cuda().to(memory_format=torch.channels_last_3d); prep = lambda x: standardize(x)[:, None]; extra = {"config": net.config}
ema = copy.deepcopy(net).requires_grad_(False)
opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=0.02, betas=(0.9, 0.98))
sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05, div_factor=20, final_div_factor=50)
first = 0
if a.resume and (out / "resume.pt").exists():
    c = torch.load(out / "resume.pt", map_location="cuda", weights_only=True)
    net.load_state_dict(c["net"]); ema.load_state_dict(c["ema"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"]); first = c["step"]
    print("resumed at", first, flush=True)
# fixed validation crops from the PHerc0139 slab no training crop can touch
vs = {}
if "PHerc0139" in sets:
    vl, vr = Labels("PHerc0139", lambda z: (z >= VAL[0]) & (z < VAL[1])), np.random.default_rng(123)
    vs = [crop(sets["PHerc0139"][0], vl, vr, a.side, i % 2 == 0) for i in range(96)]
def auc(s, y):
    o = s.argsort(); k = torch.empty_like(s, dtype=torch.float64); k[o] = torch.arange(1, len(s) + 1, dtype=torch.float64, device=s.device)
    n = y.sum().double(); return float((k[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n)))
@torch.no_grad()
def validate():
    ema.eval(); S, Y = [], []
    for i in range(0, len(vs), 8):
        x = torch.from_numpy(np.stack([v[0] for v in vs[i:i + 8]])).cuda().float() / 255; y = torch.from_numpy(np.stack([v[1] for v in vs[i:i + 8]])).cuda()
        with torch.autocast("cuda", torch.bfloat16): l = ema(prep(x)).float()
        k = (y >= 0) & (x > 0); S.append(l[k]); Y.append(y[k] > 0.5)
    return round(auc(torch.cat(S), torch.cat(Y)), 4)
if vs: print(json.dumps({"step": 0, "val_auc": validate()}), flush=True)
t0, acc = time.time(), []
for step in range(first + 1, a.steps + 1):
    b = []
    while len(b) < a.batch:
        if errs: raise errs[0]
        try: b.append(q.get(timeout=5))
        except queue.Empty: pass
    x = torch.from_numpy(np.stack([i[0] for i in b])).cuda(non_blocking=True).float(); y = torch.from_numpy(np.stack([i[1] for i in b])).cuda()
    x, y = augment(x, y); lab = (y >= 0) & (x > 0)
    with torch.autocast("cuda", torch.bfloat16): l = net(prep(x))
    l = l.float(); e = F.binary_cross_entropy_with_logits(l, y.clamp(min=0), reduction="none")
    pos, neg = lab * y.clamp(min=0), lab * (1 - y.clamp(min=0))
    loss = 0.5 * (e * pos).sum() / pos.sum().clamp(min=50) + 0.5 * (e * neg).sum() / neg.sum().clamp(min=50)
    opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
    with torch.no_grad(): torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1 - min(0.999, step / (step + 10)))
    acc.append(loss.detach())
    if step % 100 == 0:
        print(json.dumps({"step": step, "loss": round(float(torch.stack(acc).mean()), 4), "queue": q.qsize(), "sec": round(time.time() - t0)}), flush=True); acc = []
    if vs and step % 500 == 0: print(json.dumps({"step": step, "val_auc": validate()}), flush=True)
    if step % 1000 == 0 or step == a.steps:
        torch.save({"model": ema.state_dict(), **extra, "step": step, "args": vars(a)}, out / "last.pt.tmp"); (out / "last.pt.tmp").replace(out / "last.pt")
        torch.save({"net": net.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step}, out / "resume.pt.tmp"); (out / "resume.pt.tmp").replace(out / "resume.pt")
stop.set()
