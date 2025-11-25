目的
- 为 cd4mt_a800 提供一键环境与模型权重下载脚本，均落在仓库内，不依赖仓库外 sys.path。
- 不包含大体积 ckpt/pt 的版本控制；下载脚本会把它们保存到仓库路径下。

主要路径
- 仓库根: /data1/yuchen/cd4mt_a800
- music2latent 权重: src/music2latent/music2latent/models/music2latent.pt
- 训练恢复(可选): checkpoints/snapshots/ct_unet_ema_best_val0.073735.pth
- CLAP(可选，若开启FiLM): checkpoints/clap-ckpt.pt

使用
1) bash scripts/setup_env.sh
   - 安装 micromamba 到仓库 .tools/
   - 创建虚拟环境 cd4mt 并安装依赖
   - 下载 cd4mt 需要的权重（支持国内镜像 hf-mirror）
2) 训练: micromamba run -n cd4mt python train.py --config configs/cd4mt_3day_ddp.yaml

环境变量
- HF_ENDPOINT: 默认 https://hf-mirror.com （国内镜像）
- PIP_INDEX_URL: 默认 https://pypi.tuna.tsinghua.edu.cn/simple

CLAP+FiLM（可选）
- 将 clap-ckpt.pt 放到 checkpoints/clap-ckpt.pt，或在下载时传入直链
- 在配置里设置：
  model.params.use_clap: true
  model.params.clap_pretrained_path: checkpoints/clap-ckpt.pt
  model.params.unet_.params.extra_film_condition_dim: 512
  model.params.unet_.params.extra_film_use_concat: true

