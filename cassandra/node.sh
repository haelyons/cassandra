# Sets a machine up: a Python environment in ~/venv, and in ~/data, which outlives the machine, the
# model and the dataset. What is there already is not fetched again.
set -euo pipefail
curl -LsSf https://astral.sh/uv/install.sh | sh
~/.local/bin/uv venv ~/venv --python 3.12 --allow-existing
~/.local/bin/uv pip install -q -p ~/venv/bin/python torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
~/.local/bin/uv pip install -q -p ~/venv/bin/python "transformers==4.57.6" accelerate pandas pyarrow scikit-learn scipy httpx huggingface_hub hf_transfer
export HF_HOME=~/data/hf HF_HUB_ENABLE_HF_TRANSFER=1
~/venv/bin/hf download OpenOneRec/OneRec-8B-pro > /dev/null
~/venv/bin/hf download OpenOneRec/Explorer_LLM_Rec_Competition --repo-type dataset --include "data/OneReason_*/*" "SFT/*" --exclude "data/OneReason_General/*" > /dev/null
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
~/venv/bin/python -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"
du -sh ~/data/hf
