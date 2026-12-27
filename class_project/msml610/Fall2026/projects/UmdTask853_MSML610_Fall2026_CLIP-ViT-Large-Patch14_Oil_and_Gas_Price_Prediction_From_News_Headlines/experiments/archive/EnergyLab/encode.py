"""Optional GPU stage. Recompute BOTH headlines and prompts using one frozen checkpoint."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
import torch
from transformers import CLIPModel, CLIPProcessor

folder=Path(__file__).resolve().parent/'inputs'
checkpoint='openai/clip-vit-large-patch14'
device='cuda' if torch.cuda.is_available() else 'cpu'
model=CLIPModel.from_pretrained(checkpoint).eval().requires_grad_(False).to(device)
processor=CLIPProcessor.from_pretrained(checkpoint)
prompts={
 'WTI':['oil supply disruption','weak oil demand','OPEC production cut',
        'crude oil exports resume','US crude oil inventories rise','global oil demand grows'],
 'HenryHub':['US natural gas storage withdrawal','US natural gas storage injection',
             'cold weather increases US heating demand','US gas production rises',
             'US LNG export terminal outage','US LNG exports resume']}
@torch.inference_mode()
def encode(texts):
    batches=[]
    for start in range(0,len(texts),32):
        tokens=processor(text=texts[start:start+32],padding=True,truncation=True,
                         max_length=77,return_tensors='pt')
        out=model.get_text_features(**{k:v.to(device) for k,v in tokens.items()})
        if not torch.is_tensor(out):
            out=out.pooler_output
        batches.append(torch.nn.functional.normalize(out.float(),dim=-1).cpu().numpy())
    return np.vstack(batches)

news=pd.read_csv(folder/'news_manifest.csv')
np.savez_compressed(folder/'verified.npz',ids=news.headline_id.to_numpy(dtype=str),
                    vectors=encode(news.headline_text.tolist()),
                    **{asset:encode(texts) for asset,texts in prompts.items()})
(folder/'encoder.json').write_text(json.dumps(dict(checkpoint=checkpoint,
    revision=getattr(model.config,'_commit_hash',None),prompts=prompts),indent=2))
