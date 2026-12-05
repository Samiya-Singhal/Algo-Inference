"""Optimized engine: preallocated KV slots + batched decode (one forward for all decoding streams).

Mechanism (toggle): `batched`. optimized -> batched=True (all decoding requests share ONE forward);
ablation -> batched=False (one forward per decoding request, same code path, same KV layout).
Tie guard (batched only): batched matmuls differ from HF's one-row matmuls in the last FP16 bit, which can
flip the argmax when the top-2 logits are nearly tied. If a row's top-2 gap <= tie_margin, that row is
recomputed alone on the exact one-row path (which also rewrites its K/V at this position) before committing.
Scheduling order is identical to the baseline: decode first, then one 128-token chunk for the oldest
request in prefill. Prefill chunk boundaries are the same as the baseline/oracle (multiples of 128).

KV cache ownership: each active request owns one slot in K/V buffers [slots, kv_heads, 832, head_dim]
per layer. A slot is written only by its owner (positions 0..len-1) and freed when the request finishes;
stale data is never read because attention masks keys beyond the request's own position.
"""
import torch
import torch.nn.functional as F
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

CHUNK = 128
MAX_LEN = 768 + 64


class _Req:
    __slots__ = ("rid", "prompt", "budget", "slot", "pos", "emitted", "last")

    def __init__(self, a, slot):
        self.rid = a["request_id"]
        self.prompt = list(a["prompt_ids"])
        self.budget = int(a["output_tokens"])
        self.slot = slot
        self.pos = 0
        self.emitted = 0
        self.last = None


class OptimizedEngine:
    def __init__(self, context, batched=True, chunk=CHUNK, tie_margin=0.1):
        self.lm = context.target
        self.dev = context.device
        self.batched = batched
        self.tie_margin = tie_margin
        self.chunk = chunk
        cfg = self.lm.config
        self.nh, self.nkv = cfg.num_attention_heads, cfg.num_key_value_heads
        self.hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // self.nh
        self.rep = self.nh // self.nkv
        self.scale = self.hd ** -0.5
        self.max_active = context.max_active
        dtype = next(self.lm.parameters()).dtype
        shape = (self.max_active, self.nkv, MAX_LEN, self.hd)
        n = cfg.num_hidden_layers
        self.K = [torch.zeros(shape, dtype=dtype, device=self.dev) for _ in range(n)]
        self.V = [torch.zeros(shape, dtype=dtype, device=self.dev) for _ in range(n)]
        self._kv_ar = torch.arange(MAX_LEN, device=self.dev)
        self._V = self.lm.lm_head.out_features
        self._ar = torch.arange(self._V, device=self.dev)
        self.queue, self.active = [], []
        self.free = list(range(self.max_active))
        self.stats = {"decode_forwards": 0, "decode_rows": 0, "prefill_forwards": 0, "tie_fallbacks": 0}

    @torch.inference_mode()
    def _forward(self, ids, pos, slots, slot_list, lens, start, head=True):
        """ids,pos: [B,T] long; slots: [B] long tensor; slot_list: same as python ints;
        lens[b] = number of valid keys for row b after this write; start = first position (prefill).
        Attention is invoked exactly the way HF's sdpa path does for B=1 so FP16 results match it:
          decode  (T==1): no mask, enable_gqa=True            (run per row when B>1)
          prefill start==0: is_causal=True, enable_gqa=True
          prefill start>0 : bool mask + expanded KV heads
        """
        m = self.lm.model
        B, T = ids.shape
        h = m.embed_tokens(ids)
        cos, sin = m.rotary_emb(h, pos)
        si = slots[:, None]
        for li, layer in enumerate(m.layers):
            a = layer.self_attn
            x = layer.input_layernorm(h)
            q = a.q_proj(x).view(B, T, self.nh, self.hd).transpose(1, 2)
            k = a.k_proj(x).view(B, T, self.nkv, self.hd).transpose(1, 2)
            v = a.v_proj(x).view(B, T, self.nkv, self.hd).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            self.K[li][si, :, pos] = k.transpose(1, 2)
            self.V[li][si, :, pos] = v.transpose(1, 2)
            if T == 1:
                outs = []
                for b in range(B):
                    s_, n_ = slot_list[b], lens[b]
                    kk = self.K[li][s_:s_ + 1, :, :n_].contiguous()
                    vv = self.V[li][s_:s_ + 1, :, :n_].contiguous()
                    outs.append(F.scaled_dot_product_attention(
                        q[b:b + 1], kk, vv, scale=self.scale, enable_gqa=True))
                o = outs[0] if B == 1 else torch.cat(outs, dim=0)
            else:                                   # prefill chunk, B == 1
                s_, n_ = slot_list[0], lens[0]
                kk = self.K[li][s_:s_ + 1, :, :n_].contiguous()
                vv = self.V[li][s_:s_ + 1, :, :n_].contiguous()
                if start == 0:
                    o = F.scaled_dot_product_attention(
                        q, kk, vv, scale=self.scale, is_causal=True, enable_gqa=True)
                else:
                    mask = (self._kv_ar[:n_][None, None, :] <= pos[:, :, None]).unsqueeze(1)
                    kk = kk.repeat_interleave(self.rep, dim=1)
                    vv = vv.repeat_interleave(self.rep, dim=1)
                    o = F.scaled_dot_product_attention(q, kk, vv, attn_mask=mask, scale=self.scale)
            h = h + a.o_proj(o.transpose(1, 2).reshape(B, T, self.nh * self.hd))
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        if not head:
            return None
        return self.lm.lm_head(m.norm(h[:, -1]))

    def _pick(self, logits, want_gap=False):
        """Lowest-ID argmax per row (one host sync). Optionally also the top-2 logit gap per row."""
        mx = logits.max(dim=1, keepdim=True).values
        idx = torch.where(logits == mx, self._ar, self._V).min(dim=1).values
        if not want_gap:
            return idx.tolist()
        top2 = logits.topk(2, dim=1).values.float()
        return idx.tolist(), (top2[:, 0] - top2[:, 1]).tolist()

    @staticmethod
    def _commit(r, tok, emit):
        emit(r.rid, tok)
        r.emitted += 1
        r.last = tok

    def step(self, arrivals, emit):
        self.queue.extend(arrivals)
        while self.queue and self.free:
            self.active.append(_Req(self.queue.pop(0), self.free.pop(0)))

        decoding = [r for r in self.active if r.pos == len(r.prompt)]
        groups = [decoding] if (self.batched and decoding) else [[r] for r in decoding]
        for g in groups:
            ids = torch.tensor([[r.last] for r in g], device=self.dev)
            p = [len(r.prompt) + r.emitted - 1 for r in g]
            pos = torch.tensor([[x] for x in p], device=self.dev)
            slots = torch.tensor([r.slot for r in g], device=self.dev)
            guard = self.batched and len(g) > 1 and self.tie_margin >= 0
            res = self._pick(self._forward(ids, pos, slots, [r.slot for r in g],
                                           [x + 1 for x in p], 1), want_gap=guard)
            toks, gaps = res if guard else (res, None)
            self.stats["decode_forwards"] += 1
            self.stats["decode_rows"] += len(g)
            risky = []
            for i, r in enumerate(g):
                if guard and gaps[i] <= self.tie_margin:
                    risky.append(i)                      # near-tie: do not trust the batched result
                else:
                    self._commit(r, toks[i], emit)
            for i in risky:                              # exact one-row recompute, commit after the others
                r = g[i]
                t = self._pick(self._forward(ids[i:i + 1], pos[i:i + 1], slots[i:i + 1],
                                             [r.slot], [p[i] + 1], 1))[0]
                self.stats["tie_fallbacks"] += 1
                self._commit(r, t, emit)

        r = next((q for q in self.active if q.pos < len(q.prompt)), None)
        if r is not None:
            chunk = r.prompt[r.pos:r.pos + self.chunk]
            end = r.pos + len(chunk)
            ids = torch.tensor([chunk], device=self.dev)
            pos = torch.arange(r.pos, end, device=self.dev)[None, :]
            slots = torch.tensor([r.slot], device=self.dev)
            final = end == len(r.prompt)
            logits = self._forward(ids, pos, slots, [r.slot], [end], r.pos, head=final)
            self.stats["prefill_forwards"] += 1
            r.pos = end
            if final:
                self._commit(r, self._pick(logits)[0], emit)

        for q in self.active:
            if q.emitted >= q.budget:
                self.free.append(q.slot)
        self.active = [q for q in self.active if q.emitted < q.budget]
