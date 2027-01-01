import torch
import torch.nn.functional as F

from engine import (
    OptimizedEngine,
    _Req,
    apply_rotary_pos_emb
)

class PartialGraphEngine(OptimizedEngine):

    def __init__(self, context, **kwargs):

        kwargs["batched"] = False
        super().__init__(context, **kwargs)

        self.layer_graphs = []

        self.stats.update({
            "graph_replays": 0,
            "graph_decode_forwards": 0
        })

        self._capture_graphs()

    @torch.inference_mode()
    def _capture(self, fn):

        stream = torch.cuda.Stream()

        stream.wait_stream(
            torch.cuda.current_stream()
        )

        with torch.cuda.stream(stream):
            for _ in range(3):
                fn()

        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()

        with torch.cuda.graph(graph):
            out = fn()

        return graph, out

    @torch.inference_mode()
    def _capture_graphs(self):

        m = self.lm.model

        dtype = next(self.lm.parameters()).dtype

        H = self.lm.config.hidden_size

        self.static_h = torch.zeros(
            1, 1, H,
            device=self.dev,
            dtype=dtype
        )

        pos = torch.zeros(
            1, 1,
            device=self.dev,
            dtype=torch.long
        )

        cos, sin = m.rotary_emb(self.static_h, pos)

        self.static_cos = torch.empty_like(cos)
        self.static_sin = torch.empty_like(sin)

        self.static_cos.copy_(cos)
        self.static_sin.copy_(sin)

        self.static_o = torch.zeros(
            1, self.nh, 1, self.hd,
            device=self.dev,
            dtype=dtype
        )

        for li, layer in enumerate(m.layers):

            def pre_block(layer=layer):

                x = layer.input_layernorm(self.static_h)

                a = layer.self_attn

                q = a.q_proj(x).view(
                    1, 1, self.nh, self.hd
                ).transpose(1, 2)

                k = a.k_proj(x).view(
                    1, 1, self.nkv, self.hd
                ).transpose(1, 2)

                v = a.v_proj(x).view(
                    1, 1, self.nkv, self.hd
                ).transpose(1, 2)

                q, k = apply_rotary_pos_emb(
                    q, k,
                    self.static_cos,
                    self.static_sin
                )

                return q, k, v

            def post_block(layer=layer):

                h = self.static_h + layer.self_attn.o_proj(
                    self.static_o.transpose(1, 2).reshape(
                        1, 1, self.nh * self.hd
                    )
                )

                h = h + layer.mlp(
                    layer.post_attention_layernorm(h)
                )

                return h

            pre_graph, qkv = self._capture(pre_block)

            post_graph, hidden = self._capture(post_block)

            self.layer_graphs.append(
                (pre_graph, qkv, post_graph, hidden)
            )

            if (li + 1) % 7 == 0:
                print(
                    f"Captured {li + 1}/{len(m.layers)} layers",
                    flush=True
                )

        self.head_graph, self.static_logits = self._capture(
            lambda: self.lm.lm_head(
                m.norm(self.static_h[:, -1])
            )
        )

    @torch.inference_mode()
    def _forward(self, ids, pos, slots, slot_list,
                 lens, start, head=True):

        # Preserve the original prefill path.
        if ids.shape != (1, 1) or start != 1:

            return super()._forward(
                ids, pos, slots, slot_list,
                lens, start, head=head
            )

        m = self.lm.model

        h = m.embed_tokens(ids)
        cos, sin = m.rotary_emb(h, pos)

        self.static_h.copy_(h)
        self.static_cos.copy_(cos)
        self.static_sin.copy_(sin)

        slot = slot_list[0]
        length = lens[0]

        si = slots[:, None]

        for li, graphs in enumerate(self.layer_graphs):

            pre_graph, qkv, post_graph, hidden = graphs

            pre_graph.replay()

            q, k, v = qkv

            # Original preallocated KV cache writes.
            self.K[li][si, :, pos] = k.transpose(1, 2)
            self.V[li][si, :, pos] = v.transpose(1, 2)

            # Preserve the actual cache length.
            kk = self.K[li][
                slot:slot + 1, :, :length
            ].contiguous()

            vv = self.V[li][
                slot:slot + 1, :, :length
            ].contiguous()

            o = F.scaled_dot_product_attention(
                q, kk, vv,
                scale=self.scale,
                enable_gqa=True
            )

            self.static_o.copy_(o)

            post_graph.replay()

            self.static_h.copy_(hidden)

            self.stats["graph_replays"] += 2

        self.stats["graph_decode_forwards"] += 1

        if not head:
            return None

        self.head_graph.replay()
        self.stats["graph_replays"] += 1

        return self.static_logits.clone()

class FastPickGraphEngine(PartialGraphEngine):

    @torch.inference_mode()
    def _pick(self, logits, want_gap=False):

        idx = logits.argmax(dim=1)

        if not want_gap:
            return idx.tolist()

        top2 = logits.topk(2, dim=1).values.float()

        gaps = top2[:, 0] - top2[:, 1]

        return idx.tolist(), gaps.tolist()

class AdaptiveGraphEngine(FastPickGraphEngine):

    def __init__(self, context, threshold=2):

        super().__init__(context, chunk=128)

        self.threshold = threshold

        self.stats.update({
            "chunks_128": 0,
            "chunks_256": 0
        })

    def step(self, arrivals, emit):

        self.queue.extend(arrivals)

        while self.queue and self.free:

            self.active.append(
                _Req(
                    self.queue.pop(0),
                    self.free.pop(0)
                )
            )

        # Sequential graph-accelerated decoding
        decoding = [
            r for r in self.active
            if r.pos == len(r.prompt)
        ]

        for r in decoding:

            ids = torch.tensor(
                [[r.last]], device=self.dev
            )

            p = len(r.prompt) + r.emitted - 1

            pos = torch.tensor(
                [[p]], device=self.dev
            )

            slots = torch.tensor(
                [r.slot], device=self.dev
            )

            logits = self._forward(
                ids, pos, slots,
                [r.slot], [p + 1], 1
            )

            tok = self._pick(logits)[0]

            self.stats["decode_forwards"] += 1
            self.stats["decode_rows"] += 1

            self._commit(r, tok, emit)

        # Count requests that still need decoding
        ongoing = sum(
            r.pos == len(r.prompt)
            and r.emitted < r.budget
            for r in self.active
        )

        # Dynamic prefill policy
        chunk_size = (
            256 if ongoing <= self.threshold
            else 128
        )

        r = next(
            (
                q for q in self.active
                if q.pos < len(q.prompt)
            ),
            None
        )

        if r is not None:

            chunk = r.prompt[
                r.pos:r.pos + chunk_size
            ]

            end = r.pos + len(chunk)

            ids = torch.tensor(
                [chunk], device=self.dev
            )

            pos = torch.arange(
                r.pos, end,
                device=self.dev
            )[None, :]

            slots = torch.tensor(
                [r.slot], device=self.dev
            )

            final = end == len(r.prompt)

            logits = self._forward(
                ids, pos, slots,
                [r.slot], [end],
                r.pos, head=final
            )

            self.stats["prefill_forwards"] += 1

            self.stats[
                f"chunks_{chunk_size}"
            ] += 1

            r.pos = end

            if final:

                self._commit(
                    r, self._pick(logits)[0], emit
                )

        # Release completed requests
        for q in self.active:

            if q.emitted >= q.budget:
                self.free.append(q.slot)

        self.active = [
            q for q in self.active
            if q.emitted < q.budget
        ]

@torch.inference_mode()
def dynamic_prefill(eng, ids, pos, slots,
                    start, end, head=True):

    m = eng.lm.model

    B, T = ids.shape

    h = m.embed_tokens(ids)
    cos, sin = m.rotary_emb(h, pos)

    si = slots[:, None]

    for li, layer in enumerate(m.layers):

        a = layer.self_attn

        x = layer.input_layernorm(h)

        q = a.q_proj(x).view(
            B, T, eng.nh, eng.hd
        ).transpose(1, 2)

        k = a.k_proj(x).view(
            B, T, eng.nkv, eng.hd
        ).transpose(1, 2)

        v = a.v_proj(x).view(
            B, T, eng.nkv, eng.hd
        ).transpose(1, 2)

        q, k = apply_rotary_pos_emb(
            q, k, cos, sin
        )

        eng.K[li][si, :, pos] = k.transpose(1, 2)
        eng.V[li][si, :, pos] = v.transpose(1, 2)

        # Dynamic slot selection
        kk = eng.K[li][:, :, :end].index_select(
            0, slots
        ).contiguous()

        vv = eng.V[li][:, :, :end].index_select(
            0, slots
        ).contiguous()

        if start == 0:

            o = F.scaled_dot_product_attention(
                q, kk, vv,
                scale=eng.scale,
                is_causal=True,
                enable_gqa=True
            )

        else:

            mask = (
                eng._kv_ar[:end][None, None, :]
                <= pos[:, :, None]
            ).unsqueeze(1)

            kk = kk.repeat_interleave(
                eng.rep, dim=1
            )

            vv = vv.repeat_interleave(
                eng.rep, dim=1
            )

            o = F.scaled_dot_product_attention(
                q, kk, vv,
                attn_mask=mask,
                scale=eng.scale
            )

        h = h + a.o_proj(
            o.transpose(1, 2).reshape(
                B, T, eng.nh * eng.hd
            )
        )

        h = h + layer.mlp(
            layer.post_attention_layernorm(h)
        )

    if not head:
        return None

    return eng.lm.lm_head(
        m.norm(h[:, -1])
    )

class PrefillGraphEngine(AdaptiveGraphEngine):

    def __init__(self, context, threshold=4,
                 capture_limit=768):

        super().__init__(
            context, threshold=threshold
        )

        self.prefill_graphs = {}

        self.stats.update({
            "prefill_graph_hits": 0,
            "prefill_graph_misses": 0
        })

        self._capture_prefill_graphs(
            capture_limit
        )

    @torch.inference_mode()
    def _capture_prefill_graphs(self, limit):

        T = 128

        max_len = self.K[0].shape[2]

        limit = min(limit, max_len)

        for start in range(0, limit, T):

            end = start + T

            if end > limit:
                break

            for head in [False, True]:

                ids = torch.zeros(
                    1, T,
                    device=self.dev,
                    dtype=torch.long
                )

                pos = torch.arange(
                    start, end,
                    device=self.dev
                )[None, :]

                slots = torch.zeros(
                    1,
                    device=self.dev,
                    dtype=torch.long
                )

                def fn(
                    ids=ids,
                    pos=pos,
                    slots=slots,
                    start=start,
                    end=end,
                    head=head
                ):

                    return dynamic_prefill(
                        self,
                        ids,
                        pos,
                        slots,
                        start,
                        end,
                        head=head
                    )

                graph, out = self._capture(fn)

                key = (start, T, end, head)

                # CHANGE 1: Retain the position tensor
                self.prefill_graphs[key] = (
                    graph,
                    ids,
                    pos,
                    slots,
                    out
                )

                print(
                    "Captured prefill:", key,
                    flush=True
                )

        # Clear synthetic cache values
        for k, v in zip(self.K, self.V):

            k[0].zero_()
            v[0].zero_()

        torch.cuda.synchronize()

    @torch.inference_mode()
    def _forward(self, ids, pos, slots, slot_list,
                 lens, start, head=True):

        T = ids.shape[1]

        key = (start, T, lens[0], head)

        if (
            ids.shape[0] == 1
            and key in self.prefill_graphs
        ):

            # CHANGE 2: Retrieve static_pos
            graph, static_ids, static_pos, static_slots, out = (
                self.prefill_graphs[key]
            )

            static_ids.copy_(ids)

            # CHANGE 3: Update static positions
            static_pos.copy_(pos)

            static_slots.copy_(slots)

            graph.replay()

            self.stats["prefill_graph_hits"] += 1

            if head:
                return out.clone()

            return None

        if not (T == 1 and start == 1):

            self.stats["prefill_graph_misses"] += 1

        return super()._forward(
            ids, pos, slots, slot_list,
            lens, start, head=head
        )

class FixedPrefillGraphEngine(PrefillGraphEngine):

    def __init__(self, context, capture_limit=768):

        super().__init__(
            context,
            threshold=-1,
            capture_limit=capture_limit
        )

class TailAwareEngine(FixedPrefillGraphEngine):

    def __init__(self, context, soft_limit=6,
                 tail_limit=1):

        super().__init__(context)

        self.soft_limit = soft_limit
        self.tail_limit = tail_limit

        self.reserved_slots = list(
            range(soft_limit, self.max_active)
        )

        self.free = list(range(soft_limit))

        self.stats["tail_admissions"] = 0

    def step(self, arrivals, emit):

        pending = len(self.queue) + len(arrivals)

        excess = max(0, pending - len(self.free))

        if (
            0 < excess <= self.tail_limit
            and self.reserved_slots
        ):

            for _ in range(min(
                excess, len(self.reserved_slots)
            )):

                self.free.append(
                    self.reserved_slots.pop(0)
                )

                self.stats["tail_admissions"] += 1

        super().step(arrivals, emit)

        for slot in self.free.copy():

            if slot >= self.soft_limit:

                self.free.remove(slot)
                self.reserved_slots.append(slot)