"""Frozen t5-small text encoder + caption-embedding cache (PRD §3.8).

The encoder is frozen (no grads). Because the caption grammar is closed (§3.8),
every templated caption's embedding is cached, so text is effectively free at
train time. Returns padded `[B, L_text, text_dim]` embeddings + an attention mask.

The empty/null prompt ("") is the text-CFG unconditional embedding.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class FrozenT5Encoder(nn.Module):
    def __init__(
        self,
        name: str = "t5-small",
        max_tokens: int = 32,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        from transformers import T5EncoderModel, T5TokenizerFast

        self.max_tokens = max_tokens
        self.device_ = torch.device(device)
        self.tokenizer = T5TokenizerFast.from_pretrained(name)
        self.model = T5EncoderModel.from_pretrained(name).to(self.device_).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.text_dim = self.model.config.d_model
        self._cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    @torch.no_grad()
    def _encode_uncached(self, captions: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        tok = self.tokenizer(
            captions, padding="max_length", truncation=True,
            max_length=self.max_tokens, return_tensors="pt",
        ).to(self.device_)
        out = self.model(input_ids=tok.input_ids, attention_mask=tok.attention_mask)
        return out.last_hidden_state.float(), tok.attention_mask.float()

    @torch.no_grad()
    def encode(self, captions: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(emb [B,L,text_dim], mask [B,L])`, using the per-caption cache."""
        missing = [c for c in captions if c not in self._cache]
        if missing:
            uniq = list(dict.fromkeys(missing))
            emb, mask = self._encode_uncached(uniq)
            for i, c in enumerate(uniq):
                self._cache[c] = (emb[i].cpu(), mask[i].cpu())
        embs = torch.stack([self._cache[c][0] for c in captions]).to(self.device_)
        masks = torch.stack([self._cache[c][1] for c in captions]).to(self.device_)
        return embs, masks

    def precompute(self, captions: list[str], batch: int = 128) -> None:
        """Warm the cache for the whole closed caption set."""
        uniq = list(dict.fromkeys(captions))
        for i in range(0, len(uniq), batch):
            self.encode(uniq[i : i + batch])

    @torch.no_grad()
    def null_embedding(self, batch: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Empty-prompt embedding for text-CFG, broadcast to `batch`."""
        emb, mask = self.encode([""])
        return emb.expand(batch, -1, -1).contiguous(), mask.expand(batch, -1).contiguous()
