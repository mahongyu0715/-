import time
import torch
from torch.utils.data import DataLoader
from dataset import TrainSetLoader
from net import Net


def bench_loader(num_workers, steps=12):
    ds = TrainSetLoader('./datasets', 'IRDST-real', 256)
    loader = DataLoader(ds, batch_size=8, shuffle=False, num_workers=num_workers)
    it = iter(loader)
    next(it)
    t0 = time.time()
    for _ in range(steps):
        next(it)
    return (time.time() - t0) / steps


def bench_step(num_workers, batch_size, steps=12):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    net = torch.nn.DataParallel(Net('RDIAN', mode='train').cuda())
    opt = torch.optim.Adam(net.parameters(), lr=5e-4)
    ds = TrainSetLoader('./datasets', 'IRDST-real', 256)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    it = iter(loader)
    next(it)
    next(it)
    t0 = time.time()
    for _ in range(steps):
        img, mask = next(it)
        img, mask = img.cuda(), mask.cuda()
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            pred = net(img)
            loss = net.module.loss(pred, mask)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    peak = torch.cuda.max_memory_allocated() / 1024 / 1024
    return (time.time() - t0) / steps, peak


if __name__ == '__main__':
    print('torch', torch.__version__, 'cuda', torch.cuda.is_available())
    for bs in (8, 16, 32):
        ts, peak = bench_step(4, bs)
        iters = 32523 // bs
        print('batch=%2d  train=%.3fs/batch  peak=%4.0fMB  epoch(%d it)~%.1f min'
              % (bs, ts, peak, iters, ts * iters / 60))
