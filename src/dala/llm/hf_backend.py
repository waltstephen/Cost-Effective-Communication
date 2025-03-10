"""HuggingFace `transformers` backend (optional).

Kept deliberately small — only chat-style models with ``apply_chat_template``
support are exercised. Enable with ``pip install dala[hf]``.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

from dala.llm.base import LLMBackend, LLMResponse, Message


class HFBackend(LLMBackend):
    name = "hf"

    def __init__(self, model_name: str = "Qwen/Qwen2-0.5B-Instruct", device: str = "cpu"):
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
        except ImportError as e:  # pragma: no cover
            raise ImportError("Install with `pip install dala[hf]`") from e
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
        self.device = device
        self.model_name = model_name

    def generate(
        self,
        messages: Sequence[Message],
        *,
        max_tokens: int = 256,
        temperature: float = 0.7,
        stop: Optional[List[str]] = None,
    ) -> LLMResponse:
        import torch  # local import — backend is optional

        chat = [{"role": m.role, "content": m.content} for m in messages]
        prompt_ids = self.tokenizer.apply_chat_template(
            chat, add_generation_prompt=True, return_tensors="pt"
        ).to(self.device)
        with torch.no_grad():
            out = self.model.generate(
                prompt_ids,
                max_new_tokens=max_tokens,
                do_sample=temperature > 0,
                temperature=max(temperature, 1e-5),
                pad_token_id=self.tokenizer.eos_token_id,
            )
        gen = out[0, prompt_ids.shape[1]:]
        text = self.tokenizer.decode(gen, skip_special_tokens=True)
        return LLMResponse(
            text=text,
            prompt_tokens=int(prompt_ids.shape[1]),
            completion_tokens=int(gen.shape[0]),
            meta={"backend": self.name, "model": self.model_name},
        )
