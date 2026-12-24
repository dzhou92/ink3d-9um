import time, torch
from ink3d.model import InkNet
torch.backends.cudnn.benchmark = True
m = InkNet().cuda().train(); print(round(sum(p.numel() for p in m.parameters())/1e6, 2), "M params")
for side, bs in ((96, 2), (128, 2), (128, 3)):
    x = torch.randn(bs, 1, side, side, side, device="cuda"); torch.cuda.reset_peak_memory_stats()
    for i in range(6):
        if i == 2: torch.cuda.synchronize(); t = time.time()
        with torch.autocast("cuda", torch.bfloat16): l = m(x).float().square().mean()
        l.backward()
    torch.cuda.synchronize(); print(side, bs, round((time.time()-t)/4, 3), "s/step", round(torch.cuda.max_memory_allocated()/1e9, 2), "GB", flush=True)
