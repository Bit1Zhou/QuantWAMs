"""One-shot script: generate empty_emb.pt for LatentLeRobotDataset.

Mirrors `VA_Server._encode_prompt` (wan_va_server.py) with prompt = "".
The output is saved to `<dataset_root>/empty_emb.pt` and consumed by
`LatentLeRobotDataset` during CFG dropout (cfg_prob controls probability
of using this as text_emb instead of the sample's real prompt).

Format: torch.Tensor of shape (max_seq_len=512, text_dim=4096), bf16.
"""

import sys
from pathlib import Path

import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from wan_va.modules.utils import load_text_encoder, load_tokenizer
from diffusers.pipelines.wan.pipeline_wan import prompt_clean


def main(
    checkpoint_root: str,
    output_path: str,
    max_seq_len: int = 512,
    device: str = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
) -> None:
    print(f"[gen_empty_emb] ckpt={checkpoint_root}")
    print(f"[gen_empty_emb] output={output_path}")

    tokenizer = load_tokenizer(str(Path(checkpoint_root) / "tokenizer"))
    text_encoder = load_text_encoder(
        str(Path(checkpoint_root) / "text_encoder"),
        torch_dtype=dtype,
        torch_device=device,
    ).eval()

    prompt = [prompt_clean("")]
    ti = tokenizer(
        prompt,
        padding="max_length",
        max_length=max_seq_len,
        truncation=True,
        add_special_tokens=True,
        return_attention_mask=True,
        return_tensors="pt",
    )
    ids, mask = ti.input_ids.to(device), ti.attention_mask.to(device)
    seq_lens = mask.gt(0).sum(dim=1).long()
    print(f"[gen_empty_emb] tokenized: seq_len={int(seq_lens[0])} of {max_seq_len}")

    with torch.no_grad():
        embeds = text_encoder(ids, mask).last_hidden_state.to(dtype)  # (1, L, D)

    # Trim to actual length, then re-pad to max_seq_len (matches server)
    trimmed = embeds[0, : seq_lens[0]]
    padded = torch.cat(
        [trimmed, trimmed.new_zeros(max_seq_len - trimmed.size(0), trimmed.size(1))],
        dim=0,
    )
    # Save on CPU so downstream fork-based DataLoader workers can load
    # without triggering CUDA re-init in the child process.
    padded = padded.cpu()
    print(f"[gen_empty_emb] final shape={tuple(padded.shape)} dtype={padded.dtype} device={padded.device}")

    torch.save(padded, output_path)
    print(f"[gen_empty_emb] saved to {output_path}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint-root", required=True,
                    help="lingbot-va checkpoint dir containing tokenizer/ + text_encoder/")
    ap.add_argument("--output", required=True, help="output path for empty_emb.pt")
    ap.add_argument("--max-seq-len", type=int, default=512)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    main(args.checkpoint_root, args.output, args.max_seq_len, args.device)
