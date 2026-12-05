"""Target-only baseline engine, exactly as specified in the brief.

FIFO admission (max 8 active). Each step:
  1. decode one token for every request that was already decoding at step start (admission order)
  2. run ONE 128-token prefill chunk for the oldest request still in prefill
Every forward contains a single request. The final prefill chunk's logits give the first token.
"""
import torch
from transformers import DynamicCache

CHUNK = 128


class _Req:
    __slots__ = ("rid", "prompt", "budget", "cache", "pos", "emitted", "last")

    def __init__(self, a):
        self.rid = a["request_id"]
        self.prompt = list(a["prompt_ids"])
        self.budget = int(a["output_tokens"])
        self.cache = DynamicCache()
        self.pos = 0          # prompt tokens already prefilled
        self.emitted = 0
        self.last = None      # last committed token (input of next decode)


class BaselineEngine:
    def __init__(self, context, chunk=CHUNK):
        self.model = context.target
        self.device = context.device
        self.max_active = context.max_active
        self.chunk = chunk
        self.queue = []
        self.active = []
        vocab = self.model.config.vocab_size
        self._ar = torch.arange(vocab, device=self.device)
        self._vocab = vocab

    @torch.inference_mode()
    def _next_token(self, ids, cache):
        x = torch.tensor([ids], device=self.device)
        out = self.model(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=1)
        row = out.logits[0, -1]
        # lowest-ID argmax (torch.argmax does not promise lowest index on ties)
        return int(torch.where(row == row.max(), self._ar, self._vocab).min().item())

    @staticmethod
    def _commit(r, tok, emit):
        emit(r.rid, tok)
        r.emitted += 1
        r.last = tok

    def step(self, arrivals, emit):
        self.queue.extend(arrivals)
        while self.queue and len(self.active) < self.max_active:
            self.active.append(_Req(self.queue.pop(0)))

        decoding = [r for r in self.active if r.pos == len(r.prompt)]  # snapshot before prefill
        for r in decoding:
            self._commit(r, self._next_token([r.last], r.cache), emit)

        r = next((q for q in self.active if q.pos < len(q.prompt)), None)
        if r is not None:
            chunk = r.prompt[r.pos:r.pos + self.chunk]
            tok = self._next_token(chunk, r.cache)
            r.pos += len(chunk)
            if r.pos == len(r.prompt):
                self._commit(r, tok, emit)

        for q in self.active:
            if q.emitted >= q.budget:
                q.cache = None
        self.active = [q for q in self.active if q.emitted < q.budget]
