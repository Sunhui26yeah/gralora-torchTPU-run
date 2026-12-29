set -x
mkdir -p ~/gralora && cd ~/gralora
python3.12 -m venv venv && . venv/bin/activate
git clone -q https://github.com/Sunhui26yeah/gralora-torchTPU-run.git repo && cd repo && git rev-parse HEAD
pip install -q -U pip setuptools wheel || { echo SETUP_FAILED; exit 1; }
pip install -q torch_tpu==0.3.0 --extra-index-url https://download.pytorch.org/whl/cpu || { echo SETUP_FAILED; exit 1; }
pip install -q transformers==4.43.3 accelerate==0.33.0 datasets==2.18.0 numpy==1.26.4 "fsspec[http]==2023.9.2" fire tqdm sentencepiece protobuf wandb || { echo SETUP_FAILED; exit 1; }
pip install -q --no-deps -e ./peft --config-settings editable_mode=compat || { echo SETUP_FAILED; exit 1; }
python -c "import torch,transformers,accelerate,peft; print(torch.__version__,transformers.__version__,accelerate.__version__,peft.__file__); x=torch.ones(3,device='tpu'); print((x+1).cpu())" || { echo SETUP_FAILED; exit 1; }
pip freeze > ~/gralora/pip_freeze.txt; echo SETUP_OK
