# Formatting experiment

1. Check for tokenizer:

```bash
module use /appl/local/csc/modulefiles; module load pytorch/2.5
export HUGGING_FACE_HUB_TOKEN=$(cat ~/.huggingface/token)
export HF_HOME="/scratch/project_465002530/cache/huggingface/"

python3 tokenizer-check.py
```

For the current experiments [openeurollm/tokenizer-256k-v2](https://huggingface.co/openeurollm/tokenizer-256k-v2) have been chosen.