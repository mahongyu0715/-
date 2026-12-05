import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import argparse
import time
from torch.autograd import Variable
from torch.utils.data import DataLoader
from net import Net
from dataset import *
import matplotlib.pyplot as plt
from metrics import *
import numpy as np

parser = argparse.ArgumentParser(description="PyTorch BasicIRSTD train")
parser.add_argument("--model_names", default=['ACM', 'ALCNet'], nargs='+', 
                    help="model_name: 'ACM', 'ALCNet', 'DNANet', 'ISNet', 'UIUNet', 'RDIAN', 'ISTDU-Net', 'U-Net', 'RISTDnet'")              
parser.add_argument("--dataset_names", default=['NUAA-SIRST'], nargs='+', 
                    help="dataset_name: 'NUAA-SIRST', 'NUDT-SIRST', 'IRSTD-1K', 'SIRST3', 'NUDT-SIRST-Sea', 'IRDST-real'")
parser.add_argument("--img_norm_cfg", default=None, type=dict,
                    help="specific a img_norm_cfg, default=None (using img_norm_cfg values of each dataset)")
parser.add_argument("--img_norm_cfg_mean", default=None, type=float,
                    help="specific a mean value img_norm_cfg, default=None (using img_norm_cfg values of each dataset)")
parser.add_argument("--img_norm_cfg_std", default=None, type=float,
                    help="specific a std value img_norm_cfg, default=None (using img_norm_cfg values of each dataset)")

parser.add_argument("--dataset_dir", default='./datasets', type=str, help="train_dataset_dir")
parser.add_argument("--batchSize", type=int, default=None,
                    help="Training batch size; auto-selected per model for 4GB GPUs when not set")
parser.add_argument("--accumSteps", type=int, default=None,
                    help="Gradient accumulation steps; auto-selected to keep effective batch ~8 when not set")
parser.add_argument("--amp", dest='amp', action='store_true', default=True,
                    help="Use mixed precision (default: enabled)")
parser.add_argument("--no_amp", dest='amp', action='store_false',
                    help="Disable mixed precision")
parser.add_argument("--amp_dtype", type=str, default='bf16', choices=['bf16', 'fp16'],
                    help="Mixed precision dtype (default: bf16, safer than fp16)")
parser.add_argument("--patchSize", type=int, default=256, help="Training patch size")
parser.add_argument("--save", default='./log', type=str, help="Save path of checkpoints")
parser.add_argument("--resume", default=None, nargs='+', help="Resume from exisiting checkpoints (default: None)")
parser.add_argument("--pretrained", default=None, nargs='+', help="Load pretrained checkpoints (default: None)")
parser.add_argument("--nEpochs", type=int, default=400, help="Number of epochs")
parser.add_argument("--optimizer_name", default='Adam', type=str, help="optimizer name: Adam, Adagrad, SGD")
parser.add_argument("--optimizer_settings", default={'lr': 5e-4}, type=dict, help="optimizer settings")
parser.add_argument("--lr", type=float, default=None, help="Override learning rate")
parser.add_argument("--milestones", type=int, nargs='+', default=None,
                    help="Override MultiStepLR milestones, e.g. --milestones 60 85")
parser.add_argument("--scheduler_name", default='MultiStepLR', type=str, help="scheduler name: MultiStepLR")
parser.add_argument("--scheduler_settings", default={'step': [200, 300], 'gamma': 0.5}, type=dict, help="scheduler settings")
parser.add_argument("--threads", type=int, default=1, help="Number of threads for data loader to use")
parser.add_argument("--threshold", type=float, default=0.5, help="Threshold for test")
parser.add_argument("--intervals", type=int, default=10, help="Intervals for print loss")
parser.add_argument("--saveInterval", type=int, default=50, help="Save checkpoint and evaluate every N epochs")
parser.add_argument("--evalFrames", type=int, default=0,
                    help="Evaluate on the first N test frames (0 = full test set)")
parser.add_argument("--seed", type=int, default=42, help="Threshold for test")

global opt
opt = parser.parse_args()
## Set img_norm_cfg
if opt.img_norm_cfg_mean != None and opt.img_norm_cfg_std != None:
  opt.img_norm_cfg = dict()
  opt.img_norm_cfg['mean'] = opt.img_norm_cfg_mean
  opt.img_norm_cfg['std'] = opt.img_norm_cfg_std

seed_pytorch(opt.seed)

AMP_DTYPE = torch.bfloat16 if opt.amp_dtype == 'bf16' else torch.float16

HEAVY_MODELS = ('DNANet', 'ISNet', 'ISTDU-Net', 'U-Net', 'UIUNet')

def resolve_batch_size(model_name, batch_size):
    if batch_size is not None:
        return batch_size
    # Conservative defaults for ~4GB VRAM at 256x256 patches.
    return 2 if model_name in HEAVY_MODELS else 8

def resolve_accum_steps(batch_size, accum_steps):
    if accum_steps is not None:
        return max(1, accum_steps)
    return max(1, round(8 / batch_size))

def train():
    train_set = TrainSetLoader(dataset_dir=opt.dataset_dir, dataset_name=opt.dataset_name, patch_size=opt.patchSize, img_norm_cfg=opt.img_norm_cfg)
    train_loader = DataLoader(dataset=train_set, num_workers=opt.threads, batch_size=opt.batchSize, shuffle=True)
    
    net = Net(model_name=opt.model_name, mode='train').cuda()
    net.train()
    
    epoch_state = 0
    total_loss_list = []
    total_loss_epoch = []
    
    if opt.resume:
        for resume_pth in opt.resume:
            if opt.dataset_name in resume_pth and opt.model_name in resume_pth:
                ckpt = torch.load(resume_pth)
                net.load_state_dict(ckpt['state_dict'])
                epoch_state = ckpt['epoch']
                total_loss_list = ckpt['total_loss']
                for i in range(len(opt.scheduler_settings['step'])):
                    opt.scheduler_settings['step'][i] = opt.scheduler_settings['step'][i] - ckpt['epoch']
    if opt.pretrained:
        for pretrained_pth in opt.pretrained:
            if opt.dataset_name in pretrained_pth and opt.model_name in pretrained_pth:
                ckpt = torch.load(pretrained_pth)
                net.load_state_dict(ckpt['state_dict'])
    
    ### Default settings                
    if opt.optimizer_name == 'Adam':
        opt.optimizer_settings = {'lr': 5e-4}
        opt.scheduler_name = 'MultiStepLR'
        opt.scheduler_settings = {'epochs':400, 'step': [200, 300], 'gamma': 0.1}
        opt.scheduler_settings['epochs'] = opt.nEpochs
    
    ### Default settings of DNANet                
    if opt.optimizer_name == 'Adagrad':
        opt.optimizer_settings = {'lr': 0.05}
        opt.scheduler_name = 'CosineAnnealingLR'
        opt.scheduler_settings = {'epochs':1500, 'min_lr':1e-5}
        opt.scheduler_settings['epochs'] = opt.nEpochs

    if opt.lr is not None:
        opt.optimizer_settings['lr'] = opt.lr
    if opt.milestones is not None:
        opt.scheduler_settings['step'] = opt.milestones
        
    opt.nEpochs = opt.scheduler_settings['epochs']

    net = torch.nn.DataParallel(net)
    optimizer, scheduler = get_optimizer(net, opt.optimizer_name, opt.scheduler_name, opt.optimizer_settings, opt.scheduler_settings)
    scaler = torch.amp.GradScaler('cuda', enabled=opt.amp and AMP_DTYPE == torch.float16)
    print('batchSize=%d, accumSteps=%d, effectiveBatch=%d, amp=%s (%s)'
          % (opt.batchSize, opt.accumSteps, opt.batchSize * opt.accumSteps,
             opt.amp, opt.amp_dtype))
    
    for idx_epoch in range(epoch_state, opt.nEpochs):
        optimizer.zero_grad(set_to_none=True)
        accum_counter = 0
        for idx_iter, (img, gt_mask) in enumerate(train_loader):
            img, gt_mask = Variable(img).cuda(), Variable(gt_mask).cuda()
            if img.shape[0] == 1:
                continue
            with torch.amp.autocast('cuda', dtype=AMP_DTYPE, enabled=opt.amp):
                pred = net.forward(img)
                loss = net.module.loss(pred, gt_mask)
            total_loss_epoch.append(loss.detach().float().cpu())
            
            scaler.scale(loss / opt.accumSteps).backward()
            accum_counter += 1
            if accum_counter % opt.accumSteps == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
        if accum_counter % opt.accumSteps != 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        scheduler.step()
        if (idx_epoch + 1) % opt.intervals == 0:
            total_loss_list.append(float(np.array(total_loss_epoch).mean()))
            print(time.ctime()[4:-5] + ' Epoch---%d, total_loss---%f,' 
                  % (idx_epoch + 1, total_loss_list[-1]))
            opt.f.write(time.ctime()[4:-5] + ' Epoch---%d, total_loss---%f,\n' 
                  % (idx_epoch + 1, total_loss_list[-1]))
            opt.f.flush()
            total_loss_epoch = []
            
        if (idx_epoch + 1) % opt.saveInterval == 0:
            save_pth = opt.save + '/' + opt.dataset_name + '/' + opt.model_name + '_' + str(idx_epoch + 1) + '.pth.tar'
            save_checkpoint({
                'epoch': idx_epoch + 1,
                'state_dict': net.module.state_dict(),
                'total_loss': total_loss_list,
                }, save_pth)
            test(save_pth, opt.evalFrames)
            
        if (idx_epoch + 1) == opt.nEpochs and (idx_epoch + 1) % opt.saveInterval != 0:
            save_pth = opt.save + '/' + opt.dataset_name + '/' + opt.model_name + '_' + str(idx_epoch + 1) + '.pth.tar'
            save_checkpoint({
                'epoch': idx_epoch + 1,
                'state_dict': net.module.state_dict(),
                'total_loss': total_loss_list,
                }, save_pth)
            test(save_pth)

def test(save_pth, eval_frames=0):
    torch.cuda.empty_cache()
    test_set = TestSetLoader(opt.dataset_dir, opt.dataset_name, opt.dataset_name, img_norm_cfg=opt.img_norm_cfg)
    if eval_frames and eval_frames < len(test_set):
        test_set.test_list = test_set.test_list[:eval_frames]
    test_loader = DataLoader(dataset=test_set, num_workers=1, batch_size=1, shuffle=False)
    
    net = Net(model_name=opt.model_name, mode='test').cuda()
    ckpt = torch.load(save_pth)
    net.load_state_dict(ckpt['state_dict'])
    net.eval()
    
    eval_mIoU = mIoU() 
    eval_PD_FA = PD_FA()
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=AMP_DTYPE, enabled=opt.amp):
        for idx_iter, (img, gt_mask, size, _) in enumerate(test_loader):
            img = Variable(img).cuda()
            pred = net.forward(img)
            pred = pred[:,:,:size[0],:size[1]]
            gt_mask = gt_mask[:,:,:size[0],:size[1]]
            eval_mIoU.update((pred>opt.threshold).cpu(), gt_mask)
            eval_PD_FA.update((pred[0,0,:,:]>opt.threshold).cpu(), gt_mask[0,0,:,:], size)     
    
    results1 = eval_mIoU.get()
    results2 = eval_PD_FA.get()
    print("pixAcc, mIoU:\t" + str(results1))
    print("PD, FA:\t" + str(results2))
    opt.f.write("pixAcc, mIoU:\t" + str(results1) + '\n')
    opt.f.write("PD, FA:\t" + str(results2) + '\n')
    del net
    torch.cuda.empty_cache()
    
def save_checkpoint(state, save_path):
    if not os.path.exists(os.path.dirname(save_path)):
        os.makedirs(os.path.dirname(save_path))
    torch.save(state, save_path)
    return save_path

if __name__ == '__main__':
    for dataset_name in opt.dataset_names:
        opt.dataset_name = dataset_name
        for model_name in opt.model_names:
            opt.model_name = model_name
            opt.batchSize = resolve_batch_size(opt.model_name, opt.batchSize)
            opt.accumSteps = resolve_accum_steps(opt.batchSize, opt.accumSteps)
            if not os.path.exists(opt.save):
                os.makedirs(opt.save)
            opt.f = open(opt.save + '/' + opt.dataset_name + '_' + opt.model_name + '_' + (time.ctime()).replace(' ', '_').replace(':', '_') + '.txt', 'w')
            print(opt.dataset_name + '\t' + opt.model_name)
            train()
            print('\n')
            opt.f.close()
