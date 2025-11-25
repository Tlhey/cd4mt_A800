import os, sys, yaml, time
import torch
from pathlib import Path

# Dynamic project root
ROOT = str(Path(__file__).resolve().parent)
if ROOT not in sys.path: sys.path.append(ROOT)
if f"{ROOT}/ldm" not in sys.path: sys.path.append(f"{ROOT}/ldm")
if f"{ROOT}/src" not in sys.path: sys.path.append(f"{ROOT}/src")
# Make mt-musicldm's CLAP implementation importable if present
_mt_src = "/data1/yuchen/music/mt-musicldm/src"
if os.path.isdir(_mt_src) and _mt_src not in sys.path:
    sys.path.append(_mt_src)

import numpy as np
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, Callback

from src.music2latent.music2latent import EncoderDecoder
from ldm.models.diffusion.cd4mt_diffusion import ScoreDiffusionModel
from ldm.data.multitrack_datamodule import DataModuleFromConfig

# Default config for A800 multi-GPU
CFG_PATH = os.environ.get('CFG_PATH', f'{ROOT}/configs/cd4mt_3day_ddp.yaml')

def main():
    with open(CFG_PATH, 'r') as f:
        cfg = yaml.safe_load(f)

    # Respect env override for per-GPU batch size
    per_gpu_bsz = int(os.getenv('BATCH_SIZE', str(cfg['data']['params'].get('batch_size', 6))))
    cfg['data']['params']['batch_size'] = per_gpu_bsz

    dm = DataModuleFromConfig(**cfg['data']['params'])
    dm.prepare_data(); dm.setup(stage='fit')

    # Device pick for EncoderDecoder preview only
    preview_dev = 'cpu'
    ae = EncoderDecoder(device=preview_dev)

    train_model_config = cfg['model']['params'].copy()
    train_unet_config = train_model_config.pop('unet_')
    # Safe defaults for 2D UNet behavior
    p = train_unet_config.setdefault('params', {})
    p.setdefault('dims', 2)
    p.setdefault('use_scale_shift_norm', True)

    model = ScoreDiffusionModel(unet_config=train_unet_config, **train_model_config)
    model = model.to('cuda' if torch.cuda.is_available() else 'cpu')

    # Optional warm-start from EMA .pth (UNet weights only)
    resume_pth = os.getenv('RESUME_PTH', '').strip()
    if resume_pth and os.path.isfile(resume_pth):
        try:
            ck = torch.load(resume_pth, map_location='cpu')
            sd = ck.get('state_dict', ck)
            cur = model.audio_diffusion.unet.state_dict()
            fixed = {}
            for k, v in sd.items():
                if k in cur and isinstance(v, torch.Tensor) and isinstance(cur[k], torch.Tensor):
                    vv = v
                    if vv.shape != cur[k].shape:
                        # best-effort squeeze/unsqueeze conv dims
                        if vv.dim()==4 and vv.shape[-1]==1 and vv.shape[-2]==1 and cur[k].dim()==3 and cur[k].shape[-1]==1:
                            vv = vv.squeeze(-1).squeeze(-1)
                        elif vv.dim()==3 and vv.shape[-1]==1 and cur[k].dim()==4 and cur[k].shape[-1]==1 and cur[k].shape[-2]==1:
                            vv = vv.unsqueeze(-1).unsqueeze(-1)
                        else:
                            continue
                    fixed[k] = vv
            model.audio_diffusion.unet.load_state_dict(fixed, strict=False)
            print(f"Warm-started UNet from {resume_pth}")
        except Exception as e:
            print(f"[WARN] Warm-start failed: {e}")

    # Checkpoints
    ckpt_dir = f"{ROOT}/training_logs/checkpoints"
    Path(ckpt_dir).mkdir(parents=True, exist_ok=True)
    ckpt_cb = ModelCheckpoint(dirpath=ckpt_dir, filename='cd4mt-{epoch:02d}-{step:06d}', monitor='val/loss', mode='min', save_top_k=1, save_last=True, every_n_epochs=1, verbose=True)

    # Optional SwanLab logging (enable with SWAN=1)
    callbacks = [ckpt_cb]
    if os.getenv('SWAN', '0') == '1':
        try:
            import swanlab
            class SwanlabLoggerCallback(Callback):
                def __init__(self):
                    self.run = None
                def on_fit_start(self, trainer, pl_module):
                    expname = os.getenv('SWAN_EXPNAME', f"cd4mt_a800_{time.strftime('%m%d_%H%M%S')}")
                    cfg_preview = {
                        'per_gpu_bsz': per_gpu_bsz,
                        'max_epochs': int(cfg.get('trainer', {}).get('max_epochs', 60)),
                        'num_stems': int(cfg.get('model',{}).get('params',{}).get('num_stems', 4)),
                        'lr': float(cfg.get('model',{}).get('params',{}).get('base_learning_rate', 1e-4)),
                        'sigma_data': float(cfg.get('model',{}).get('params',{}).get('diffusion_sigma_data', 0.5)),
                    }
                    self.run = swanlab.init(project='cd4mt', experiment_name=expname, config=cfg_preview)
                def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
                    try:
                        cm = trainer.callback_metrics
                        for k in ('train/loss', 'train_loss', 'loss'):
                            if k in cm:
                                swanlab.log({k: float(cm[k])})
                                break
                    except Exception:
                        pass
                def on_validation_epoch_end(self, trainer, pl_module):
                    try:
                        cm = trainer.callback_metrics
                        payload = {}
                        for k, v in cm.items():
                            if isinstance(k, str) and (k.startswith('val/') or k.startswith('train/')):
                                try:
                                    payload[k] = float(v)
                                except Exception:
                                    continue
                        if payload:
                            swanlab.log(payload)
                    except Exception:
                        pass
                def on_fit_end(self, trainer, pl_module):
                    try:
                        swanlab.finish()
                    except Exception:
                        pass
            callbacks.append(SwanlabLoggerCallback())
            print('SwanLab enabled (SWAN=1)')
        except Exception as e:
            print('[WARN] SwanLab not available:', e)

    # Trainer
    precision = cfg.get('trainer', {}).get('precision', '16-mixed')
    trainer = pl.Trainer(
        accelerator=('gpu' if torch.cuda.is_available() else 'cpu'),
        devices=cfg.get('trainer', {}).get('devices', 'auto'),
        strategy=cfg.get('trainer', {}).get('strategy', 'ddp'),
        max_epochs=int(cfg.get('trainer', {}).get('max_epochs', 60)),
        limit_train_batches=cfg.get('trainer', {}).get('limit_train_batches', 1.0),
        limit_val_batches=cfg.get('trainer', {}).get('limit_val_batches', 1.0),
        num_sanity_val_steps=0,
        callbacks=callbacks,
        logger=False,
        precision=precision,
    )

    trainer.fit(model, dm)

if __name__ == '__main__':
    main()
