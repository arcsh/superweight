from huggingface_hub import snapshot_download
snapshot_download('HuggingFaceTB/SmolLM2-1.7B',
 allow_patterns=['*.json','*.safetensors','tokenizer*','*.txt','*.model'])
from datasets import load_dataset
ds=load_dataset('allenai/c4','en',split='validation',streaming=True)
n=0
for _ in ds:
 n+=1
 if n>=50: break
print(n)