#!/usr/bin/env bash
# One-time setup on a fresh ece661 TPU VM (v6e-1, Ubuntu 22.04, Python 3.10). Run from ~/ece661-diffusion:
#   bash scripts/tpu_setup.sh
# Creates ~/venv with PyTorch + PyTorch/XLA (TPU) and downloads CIFAR-10.
set -euo pipefail
cd "$(dirname "$0")/.."
echo "== host info =="; uname -a; python3 --version; nproc; free -g | head -2; df -h / | tail -1
ls /mnt/group >/dev/null 2>&1 && echo "/mnt/group mounted" || echo "WARNING: /mnt/group not mounted"
TORCH_VER="${TORCH_VER:-2.8.0}"
TV_VER="${TV_VER:-0.23.0}"   # torchvision must match torch (0.23 <-> 2.8); an unpinned torchvision upgrades torch and breaks torch_xla
if [ ! -x "$HOME/venv/bin/pip" ]; then
  rm -rf "$HOME/venv"
  python3 -c "import ensurepip" 2>/dev/null || sudo -n DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3.10-venv python3-pip >/dev/null
  python3 -m venv "$HOME/venv"
fi
source "$HOME/venv/bin/activate"
source scripts/tpu_env.sh
pip install -q --upgrade pip
pip install -q "torch==${TORCH_VER}" "torchvision==${TV_VER}" "torch_xla[tpu]==${TORCH_VER}" \
  -f https://storage.googleapis.com/libtpu-releases/index.html \
  -f https://storage.googleapis.com/libtpu-wheels/index.html
pip install -q pyyaml numpy pillow tqdm pytest scipy matplotlib
pip list 2>/dev/null | grep -i -E "^torch|libtpu"
python - <<'PY'
import torch, torch_xla, torch_xla.core.xla_model as xm
d = xm.xla_device()
x = torch.randn(1024, 1024, device=d); y = (x @ x).sum(); xm.mark_step()
print("torch", torch.__version__, "torch_xla", torch_xla.__version__, "device", d, "ok", float(y) == float(y))
PY
# CIFAR-10: the VM's download from the Toronto server is slow (~120 kB/s), so keep a copy of the tarball on the bucket
CACHE=/mnt/group/kuo/data/cifar-10-python.tar.gz
mkdir -p data
if [ ! -d data/cifar-10-batches-py ] && [ -f "$CACHE" ]; then cp "$CACHE" data/ && echo "cifar tarball from bucket"; fi
python -c "import torchvision; torchvision.datasets.CIFAR10('data', train=True, download=True); torchvision.datasets.CIFAR10('data', train=False, download=True); print('cifar ok')"
if [ ! -f "$CACHE" ] && [ -f data/cifar-10-python.tar.gz ]; then mkdir -p "$(dirname "$CACHE")" && cp data/cifar-10-python.tar.gz "$CACHE" && echo "cifar tarball cached to bucket"; fi
echo "== setup done =="
