# Copyright (c) 2025 Resemble AI
# MIT License
"""T3: text tokens to speech tokens. A shortened version of upstream's t3.py: Llama backbone and
inference only, with the sampling loop written against transformers 5."""

import torch
from torch import nn
from transformers import LlamaConfig, LlamaModel

from .cond_enc import T3Cond, T3CondEnc
from .learned_pos_emb import LearnedPositionEmbeddings
from .llama_configs import LLAMA_CONFIGS
from .t3_config import T3Config


def sample_token(logits, seen, temperature, repetition_penalty, min_p):
    """One token id from a 1-D logits vector. Same order as upstream: penalty, temperature, min-p."""
    picked = logits[seen]
    logits = logits.index_put((seen,), torch.where(picked < 0, picked * repetition_penalty, picked / repetition_penalty))
    probs = torch.softmax(logits / temperature, dim=-1)
    probs = torch.where(probs < min_p * probs.max(), torch.zeros_like(probs), probs)
    return torch.multinomial(probs, 1)


class T3(nn.Module):
    def __init__(self, hp: T3Config):
        super().__init__()
        self.hp = hp
        config = {k: v for k, v in LLAMA_CONFIGS[hp.llama_config_name].items() if k != "torch_dtype"}
        self.cfg = LlamaConfig(**config)
        self.tfmr = LlamaModel(self.cfg)
        dim = self.cfg.hidden_size
        self.cond_enc = T3CondEnc(hp)
        self.text_emb = nn.Embedding(hp.text_tokens_dict_size, dim)
        self.speech_emb = nn.Embedding(hp.speech_tokens_dict_size, dim)
        self.text_pos_emb = LearnedPositionEmbeddings(hp.max_text_tokens + 2, dim)
        self.speech_pos_emb = LearnedPositionEmbeddings(hp.max_speech_tokens + 2 + 2, dim)
        self.text_head = nn.Linear(dim, hp.text_tokens_dict_size, bias=False)
        self.speech_head = nn.Linear(dim, hp.speech_tokens_dict_size, bias=False)

    @property
    def device(self):
        return self.speech_head.weight.device

    def _condition(self, cond: T3Cond):
        emb = self.speech_emb(cond.cond_prompt_speech_tokens) + self.speech_pos_emb(cond.cond_prompt_speech_tokens)
        return self.cond_enc(T3Cond(speaker_emb=cond.speaker_emb, cond_prompt_speech_tokens=cond.cond_prompt_speech_tokens,
                                    cond_prompt_speech_emb=emb, emotion_adv=cond.emotion_adv))

    @torch.inference_mode()
    def inference(self, *, t3_cond: T3Cond, text_tokens, max_new_tokens, temperature=0.8, min_p=0.05,
                  repetition_penalty=1.2, cfg_weight=0.5):
        """Speech token ids for one text (1, length), start and stop tokens included. Returns the ids
        without the stop token, and whether the model stopped by itself."""
        cond = self._condition(t3_cond).expand(2, -1, -1)
        # Row 0 is conditioned on the text. Row 1 has blank text, for classifier-free guidance.
        text = self.text_emb(text_tokens)
        text = torch.cat([text, torch.zeros_like(text)]) + self.text_pos_emb(text_tokens)
        start = torch.full((2, 1), self.hp.start_speech_token, dtype=torch.long, device=self.device)
        bos = self.speech_emb(start) + self.speech_pos_emb.get_fixed_embedding(0)
        # Upstream feeds the start token twice; the checkpoints are always run that way.
        embeds, past = torch.cat([cond, text, bos, bos], dim=1), None
        seen = start[:1, 0]
        for i in range(max_new_tokens):
            out = self.tfmr(inputs_embeds=embeds, past_key_values=past, use_cache=True)
            past = out.past_key_values
            logits = self.speech_head(out.last_hidden_state[:, -1]).float()
            token = sample_token(logits[0] + cfg_weight * (logits[0] - logits[1]), seen, temperature,
                                 repetition_penalty, min_p)
            if token.item() == self.hp.stop_speech_token:
                return seen[1:], True
            seen = torch.cat([seen, token])
            embeds = (self.speech_emb(token[None]) + self.speech_pos_emb.get_fixed_embedding(i + 1)).expand(2, -1, -1)
        return seen[1:], False
