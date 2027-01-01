"""Standalone extraction of notebook-tested engine classes.
See README.md for provenance and kernel assumptions.
"""
import math
import time
from collections import OrderedDict
import torch
import torch.nn.functional as F
from engine import _Req, apply_rotary_pos_emb
from final_engine import TailAwareEngine, dynamic_prefill as prefill_fn
from cuda_kernels import load_head, load_mlp

# Same shape-specialized graph keys as the tested notebook; other shapes use
# the original exact-length eager prefill path.
safe_configs = [(0, 1), (0, 32), (0, 63), (0, 64), (0, 127),
                (128, 64), (128, 127), (384, 127)]

@torch.inference_mode()
def pack_head(weight):
    n, d = weight.shape
    if d != 1536 or n % 4 or weight.dtype != torch.float16:
        raise ValueError("Exact Head V3 requires the pinned FP16 Qwen2.5-1.5B head")
    return (weight.detach().view(n // 4, 4, 48, 4, 8)
            .permute(0, 2, 1, 4, 3).contiguous().view(n, d))


@torch.inference_mode()
def fused_bmm_linear(linear, x):

    B = x.shape[0]

    w = linear.weight

    wt = w.T.unsqueeze(0).expand(
        B, -1, -1
    )

    if linear.bias is None:

        return torch.bmm(x, wt)

    bias = linear.bias.view(
        1, 1, -1
    ).expand(B, 1, -1)

    return torch.baddbmm(
        bias,
        x,
        wt
    )

@torch.inference_mode()
def capture_safe_variable_prefill(
    engine, start, T
):

    end = start + T

    static_ids = torch.zeros(

        (1, T),

        device=engine.dev,

        dtype=torch.long

    )

    static_pos = torch.arange(

        start, end,

        device=engine.dev

    )[None, :]

    static_slots = torch.zeros(

        1,

        device=engine.dev,

        dtype=torch.long

    )

    def fn():

        return prefill_fn(

            engine,

            static_ids,

            static_pos,

            static_slots,

            start,

            end,

            head=True

        )

    graph, out = engine._capture(fn)

    torch.cuda.synchronize()

    return (

        graph,

        static_ids,

        static_pos,

        static_slots,

        out

    )

@torch.inference_mode()
def custom_gate_up_v2(mlp, x, fp32=False):

    if fp32:
        x = x.float()

    out = load_mlp().exact_projection_v2(

        x.contiguous(),

        mlp.gate_proj.weight,

        mlp.up_proj.weight

    )

    return out.chunk(2, dim=-1)

class PrefixCacheEngineV1(TailAwareEngine):

    def __init__(
        self,
        context,
        max_blocks=32,
        cache_enabled=True
    ):

        super().__init__(context)

        self.max_blocks = max_blocks
        self.cache_enabled = cache_enabled

        self.prefix_cache = OrderedDict()

        self.stats.update({
            "prefix_cache_hits": 0,
            "prefix_tokens_reused": 0,
            "prefix_blocks_saved": 0,
            "prefix_evictions": 0
        })


    @torch.inference_mode()
    def _save_block(self, r, start, end):

        if not self.cache_enabled:
            return

        if self.max_blocks <= 0:
            return

        # Store only complete aligned blocks.
        if end - start != 128 or start % 128 != 0:
            return

        key = tuple(r.prompt[:end])

        if key in self.prefix_cache:

            self.prefix_cache.move_to_end(key)

            return

        # Evict the least recently used block.
        if len(self.prefix_cache) >= self.max_blocks:

            self.prefix_cache.popitem(last=False)

            self.stats["prefix_evictions"] += 1

        k = torch.stack([
            layer[r.slot, :, start:end, :]
            for layer in self.K
        ])

        v = torch.stack([
            layer[r.slot, :, start:end, :]
            for layer in self.V
        ])

        self.prefix_cache[key] = (k, v)

        self.stats["prefix_blocks_saved"] += 1


    @torch.inference_mode()
    def _restore_cached_prefix(self, r):

        if not self.cache_enabled or r.pos != 0:
            return

        # Never skip the final prefill chunk.
        max_reuse = (
            (len(r.prompt) - 1) // 128
        ) * 128

        restored = 0

        for end in range(128, max_reuse + 1, 128):

            start = end - 128

            key = tuple(r.prompt[:end])

            if key not in self.prefix_cache:

                # A missing earlier block prevents
                # restoration of a contiguous prefix.
                break

            k, v = self.prefix_cache[key]

            for li in range(len(self.K)):

                self.K[li][
                    r.slot, :, start:end, :
                ].copy_(k[li])

                self.V[li][
                    r.slot, :, start:end, :
                ].copy_(v[li])

            self.prefix_cache.move_to_end(key)

            restored = end

        if restored > 0:

            r.pos = restored

            self.stats["prefix_cache_hits"] += 1

            self.stats["prefix_tokens_reused"] += restored


    @torch.inference_mode()
    def step(self, arrivals, emit):

        # Original Tail 1 admission policy.

        pending = len(self.queue) + len(arrivals)

        excess = max(
            0, pending - len(self.free)
        )

        if (
            0 < excess <= self.tail_limit
            and self.reserved_slots
        ):

            for _ in range(min(
                excess,
                len(self.reserved_slots)
            )):

                self.free.append(
                    self.reserved_slots.pop(0)
                )

                self.stats["tail_admissions"] += 1

        self.queue.extend(arrivals)

        while self.queue and self.free:

            self.active.append(
                _Req(
                    self.queue.pop(0),
                    self.free.pop(0)
                )
            )

        # Original sequential decoding.

        decoding = [
            r for r in self.active
            if r.pos == len(r.prompt)
        ]

        for r in decoding:

            ids = torch.tensor(
                [[r.last]],
                device=self.dev
            )

            p = len(r.prompt) + r.emitted - 1

            pos = torch.tensor(
                [[p]],
                device=self.dev
            )

            slots = torch.tensor(
                [r.slot],
                device=self.dev
            )

            logits = self._forward(
                ids, pos, slots,
                [r.slot],
                [p + 1],
                1
            )

            tok = self._pick(logits)[0]

            self.stats["decode_forwards"] += 1
            self.stats["decode_rows"] += 1

            self._commit(r, tok, emit)

        # Select the next prefill request.

        r = next(
            (
                q for q in self.active
                if q.pos < len(q.prompt)
            ),
            None
        )

        if r is not None:

            # NEW: restore previously computed prefix.
            self._restore_cached_prefix(r)

            start = r.pos

            chunk = r.prompt[start:start + 128]

            end = start + len(chunk)

            ids = torch.tensor(
                [chunk],
                device=self.dev
            )

            pos = torch.arange(
                start, end,
                device=self.dev
            )[None, :]

            slots = torch.tensor(
                [r.slot],
                device=self.dev
            )

            final = end == len(r.prompt)

            logits = self._forward(
                ids,
                pos,
                slots,
                [r.slot],
                [end],
                start,
                head=final
            )

            self.stats["prefill_forwards"] += 1
            self.stats["chunks_128"] += 1

            r.pos = end

            if final:

                self._commit(
                    r,
                    self._pick(logits)[0],
                    emit
                )

            # NEW: save the computed block after
            # committing any ready output token.
            self._save_block(r, start, end)

        # Original request completion and slot release.

        for q in self.active:

            if q.emitted >= q.budget:

                self.free.append(q.slot)

        self.active = [
            q for q in self.active
            if q.emitted < q.budget
        ]

        for slot in self.free.copy():

            if slot >= self.soft_limit:

                self.free.remove(slot)
                self.reserved_slots.append(slot)

class PrefixCacheEngineV2(PrefixCacheEngineV1):

    def __init__(
        self,
        context,
        max_blocks=32,
        cache_enabled=True
    ):

        super().__init__(
            context,
            max_blocks=max_blocks,
            cache_enabled=cache_enabled
        )

        self.full_logits = OrderedDict()

        self.stats["full_prompt_hits"] = 0


    @torch.inference_mode()
    def _save_full_logits(self, r, logits):

        if (
            not self.cache_enabled
            or self.max_blocks <= 0
            or len(r.prompt) % 128 != 0
        ):
            return

        key = tuple(r.prompt)

        if key in self.full_logits:

            self.full_logits.move_to_end(key)

            return

        if len(self.full_logits) >= self.max_blocks:

            self.full_logits.popitem(last=False)

        self.full_logits[key] = logits.detach().clone()


    @torch.inference_mode()
    def _try_full_prompt(self, r, emit):

        if not self.cache_enabled or r.pos != 0:
            return False

        length = len(r.prompt)

        if length % 128 != 0:
            return False

        key = tuple(r.prompt)

        if key not in self.full_logits:
            return False

        blocks = [
            tuple(r.prompt[:end])

            for end in range(
                128, length + 1, 128
            )
        ]

        # Logits alone are insufficient:
        # every KV block must still be cached.

        if not all(
            key in self.prefix_cache
            for key in blocks
        ):
            return False

        # Restore complete prompt KV state.

        for i, block_key in enumerate(blocks):

            start = i * 128
            end = start + 128

            k, v = self.prefix_cache[block_key]

            for li in range(len(self.K)):

                self.K[li][
                    r.slot, :, start:end, :
                ].copy_(k[li])

                self.V[li][
                    r.slot, :, start:end, :
                ].copy_(v[li])

            self.prefix_cache.move_to_end(block_key)

        r.pos = length

        logits = self.full_logits[key]

        self.full_logits.move_to_end(key)

        tok = self._pick(logits)[0]

        self._commit(r, tok, emit)

        self.stats["full_prompt_hits"] += 1

        self.stats["prefix_cache_hits"] += 1

        self.stats["prefix_tokens_reused"] += length

        return True


    @torch.inference_mode()
    def step(self, arrivals, emit):

        # Original Tail 1 admission.

        pending = len(self.queue) + len(arrivals)

        excess = max(
            0, pending - len(self.free)
        )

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

        self.queue.extend(arrivals)

        while self.queue and self.free:

            self.active.append(
                _Req(
                    self.queue.pop(0),
                    self.free.pop(0)
                )
            )

        # Sequential decoding remains unchanged.

        decoding = [
            r for r in self.active
            if r.pos == len(r.prompt)
        ]

        for r in decoding:

            ids = torch.tensor(
                [[r.last]],
                device=self.dev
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

        # Prefill selection.

        r = next(
            (
                q for q in self.active
                if q.pos < len(q.prompt)
            ),
            None
        )

        if r is not None:

            # NEW: try complete prompt reuse first.

            full_hit = self._try_full_prompt(
                r, emit
            )

            if not full_hit:

                # Otherwise use partial-prefix caching.

                self._restore_cached_prefix(r)

                start = r.pos

                chunk = r.prompt[start:start + 128]

                end = start + len(chunk)

                ids = torch.tensor(
                    [chunk], device=self.dev
                )

                pos = torch.arange(
                    start, end, device=self.dev
                )[None, :]

                slots = torch.tensor(
                    [r.slot], device=self.dev
                )

                final = end == len(r.prompt)

                logits = self._forward(
                    ids, pos, slots,
                    [r.slot], [end],
                    start, head=final
                )

                self.stats["prefill_forwards"] += 1
                self.stats["chunks_128"] += 1

                r.pos = end

                if final:

                    self._commit(
                        r,
                        self._pick(logits)[0],
                        emit
                    )

                self._save_block(r, start, end)

                if final:

                    self._save_full_logits(
                        r, logits
                    )

        # Release completed requests.

        for q in self.active:

            if q.emitted >= q.budget:

                self.free.append(q.slot)

        self.active = [
            q for q in self.active
            if q.emitted < q.budget
        ]

        for slot in self.free.copy():

            if slot >= self.soft_limit:

                self.free.remove(slot)
                self.reserved_slots.append(slot)

class BatchedHeadEngine(PrefixCacheEngineV2):

    def __init__(
        self,
        context,
        max_blocks=32,
        head_margin=0.2
    ):

        super().__init__(
            context,
            max_blocks=max_blocks
        )

        self.head_margin = head_margin

        self.stats.update({

            "head_batch_calls": 0,
            "head_batch_rows": 0,
            "head_single_calls": 0,
            "head_fallbacks": 0

        })

    @torch.inference_mode()
    def _decode_group(self, decoding, emit):

        B = len(decoding)

        if B == 0:
            return

        # Preserve original graph path
        # for single-request decoding.

        if B == 1:

            r = decoding[0]

            p = len(r.prompt) + r.emitted - 1

            ids = torch.tensor(
                [[r.last]], device=self.dev
            )

            pos = torch.tensor(
                [[p]], device=self.dev
            )

            slots = torch.tensor(
                [r.slot], device=self.dev
            )

            logits = self._forward(

                ids, pos, slots,

                [r.slot], [p + 1],

                1, head=True
            )

            self.stats["decode_forwards"] += 1
            self.stats["decode_rows"] += 1

            self.stats["head_single_calls"] += 1

            self._commit(
                r,
                self._pick(logits)[0],
                emit
            )

            return

        # Sequential transformer computation,
        # but skip the individual LM heads.

        raw_hidden = []
        normalized_hidden = []

        for r in decoding:

            p = len(r.prompt) + r.emitted - 1

            ids = torch.tensor(
                [[r.last]], device=self.dev
            )

            pos = torch.tensor(
                [[p]], device=self.dev
            )

            slots = torch.tensor(
                [r.slot], device=self.dev
            )

            self._forward(

                ids, pos, slots,

                [r.slot], [p + 1],

                1, head=False
            )

            h = self.static_h.clone()

            raw_hidden.append(h)

            # Keep normalization sequential.

            normalized_hidden.append(

                self.lm.model.norm(
                    h[:, -1]
                )
            )

            self.stats["decode_forwards"] += 1
            self.stats["decode_rows"] += 1

        # Single batched LM head computation.

        hidden = torch.cat(
            normalized_hidden,
            dim=0
        )

        logits = self.lm.lm_head(hidden)

        tokens = logits.argmax(
            dim=1
        ).tolist()

        top2 = logits.topk(
            2, dim=1
        ).values.float()

        gaps = (
            top2[:, 0] - top2[:, 1]
        ).tolist()

        self.stats["head_batch_calls"] += 1
        self.stats["head_batch_rows"] += B

        risky = []

        # Commit confident rows immediately.

        for i, r in enumerate(decoding):

            if gaps[i] <= self.head_margin:

                risky.append(i)

            else:

                self._commit(
                    r,
                    tokens[i],
                    emit
                )

        # Recompute ONLY the original LM head
        # for uncertain rows.
        # No transformer or KV recomputation.

        for i in risky:

            r = decoding[i]

            self.static_h.copy_(
                raw_hidden[i]
            )

            self.head_graph.replay()

            tok = self._pick(
                self.static_logits
            )[0]

            self.stats["graph_replays"] += 1
            self.stats["head_fallbacks"] += 1

            self._commit(r, tok, emit)

    @torch.inference_mode()
    def step(self, arrivals, emit):

        # Original Tail 1 admission policy.

        pending = len(self.queue) + len(arrivals)

        excess = max(
            0, pending - len(self.free)
        )

        if (
            0 < excess <= self.tail_limit
            and self.reserved_slots
        ):

            for _ in range(min(

                excess,

                len(self.reserved_slots)

            )):

                self.free.append(
                    self.reserved_slots.pop(0)
                )

                self.stats["tail_admissions"] += 1

        self.queue.extend(arrivals)

        while self.queue and self.free:

            self.active.append(

                _Req(
                    self.queue.pop(0),
                    self.free.pop(0)
                )
            )

        # NEW: grouped LM head decoding.

        decoding = [

            r for r in self.active

            if r.pos == len(r.prompt)
        ]

        self._decode_group(
            decoding, emit
        )

        # Original Prefix V2 prefill selection.

        r = next(

            (
                q for q in self.active

                if q.pos < len(q.prompt)
            ),

            None
        )

        if r is not None:

            full_hit = self._try_full_prompt(
                r, emit
            )

            if not full_hit:

                self._restore_cached_prefix(r)

                start = r.pos

                chunk = r.prompt[
                    start:start + 128
                ]

                end = start + len(chunk)

                ids = torch.tensor(
                    [chunk],
                    device=self.dev
                )

                pos = torch.arange(
                    start, end,
                    device=self.dev
                )[None, :]

                slots = torch.tensor(
                    [r.slot], device=self.dev
                )

                final = end == len(r.prompt)

                logits = self._forward(

                    ids, pos, slots,

                    [r.slot], [end],

                    start, head=final
                )

                self.stats["prefill_forwards"] += 1

                self.stats["chunks_128"] += 1

                r.pos = end

                if final:

                    self._commit(

                        r,

                        self._pick(logits)[0],

                        emit
                    )

                self._save_block(
                    r, start, end
                )

                if final:

                    self._save_full_logits(
                        r, logits
                    )

        # Original slot release.

        for q in self.active:

            if q.emitted >= q.budget:

                self.free.append(q.slot)

        self.active = [

            q for q in self.active

            if q.emitted < q.budget
        ]

        for slot in self.free.copy():

            if slot >= self.soft_limit:

                self.free.remove(slot)

                self.reserved_slots.append(slot)

class MicrobatchedHeadEngine(BatchedHeadEngine):

    def __init__(
        self,
        context,
        group_size=3,
        head_margin=0.2,
        max_blocks=32
    ):

        super().__init__(
            context,
            max_blocks=max_blocks,
            head_margin=head_margin
        )

        assert group_size >= 1

        self.group_size = group_size

        self.stats.update({

            "microbatch_groups": 0,

            "maximum_head_group": 0

        })

    @torch.inference_mode()
    def _decode_group(self, decoding, emit):

        if not decoding:
            return

        for start in range(

            0,

            len(decoding),

            self.group_size

        ):

            group = decoding[
                start:start + self.group_size
            ]

            self.stats["microbatch_groups"] += 1

            self.stats["maximum_head_group"] = max(

                self.stats["maximum_head_group"],

                len(group)
            )

            # Process each group independently
            # and emit its tokens before processing
            # the next group.

            super()._decode_group(
                group,
                emit
            )

class GraphHeadEngine(MicrobatchedHeadEngine):

    def __init__(
        self,
        context,
        group_size=4,
        head_margin=0.2,
        max_blocks=32
    ):

        super().__init__(

            context,

            group_size=group_size,

            head_margin=head_margin,

            max_blocks=max_blocks
        )

        assert 2 <= group_size <= self.max_active
        assert head_margin >= 0

        self.batched_head_graphs = {}

        self.stats.update({

            "head_graph_replays": 0,
            "head_graph_rows": 0

        })

        self._capture_batched_heads()


    @torch.inference_mode()
    def _capture_batched_heads(self):

        m = self.lm.model

        for B in range(
            2, self.group_size + 1
        ):

            static_hidden = torch.zeros(

                (
                    B,
                    *self.static_h.shape[1:]
                ),

                device=self.dev,

                dtype=self.static_h.dtype
            )

            def fn(
                B=B,
                static_hidden=static_hidden
            ):

                # Retain sequential normalization
                # to preserve reference behaviour.

                normalized = torch.cat([

                    m.norm(
                        static_hidden[i:i + 1, -1]
                    )

                    for i in range(B)

                ], dim=0)

                logits = self.lm.lm_head(
                    normalized
                )

                top2 = logits.topk(
                    2, dim=1
                )

                values = top2.values.float()

                gaps = (
                    values[:, 0] - values[:, 1]
                )

                # FP32 represents all of our
                # vocabulary token IDs exactly.

                tokens = top2.indices[:, 0].float()

                packed = torch.stack(

                    [tokens, gaps],

                    dim=1
                )

                return packed

            graph, packed = self._capture(fn)

            self.batched_head_graphs[B] = (

                graph,

                static_hidden,

                packed
            )

            print(
                "Captured batched head:", B
            )

        torch.cuda.synchronize()


    @torch.inference_mode()
    def _decode_graph_group(
        self,
        group,
        emit
    ):

        B = len(group)

        if B == 1:

            # Original single-request path.

            BatchedHeadEngine._decode_group(

                self,

                group,

                emit
            )

            return

        graph, hidden, packed = (

            self.batched_head_graphs[B]
        )

        for i, r in enumerate(group):

            p = len(r.prompt) + r.emitted - 1

            ids = torch.tensor(

                [[r.last]],

                device=self.dev
            )

            pos = torch.tensor(

                [[p]],

                device=self.dev
            )

            slots = torch.tensor(

                [r.slot],

                device=self.dev
            )

            # Original sequential transformer
            # computation without LM head.

            self._forward(

                ids, pos, slots,

                [r.slot], [p + 1],

                1, head=False
            )

            hidden[i:i + 1].copy_(
                self.static_h
            )

            self.stats["decode_forwards"] += 1
            self.stats["decode_rows"] += 1

        # One batched head graph replay.

        graph.replay()

        self.stats["head_graph_replays"] += 1
        self.stats["head_graph_rows"] += B

        self.stats["head_batch_calls"] += 1
        self.stats["head_batch_rows"] += B

        self.stats["graph_replays"] += 1

        # One host synchronization.

        decisions = packed.tolist()

        risky = []

        for i, r in enumerate(group):

            token, gap = decisions[i]

            if (
                not math.isfinite(gap)
                or gap <= self.head_margin
            ):

                risky.append(i)

            else:

                self._commit(

                    r,

                    int(token),

                    emit
                )

        # Original exact head fallback.
        # No transformer recomputation.

        for i in risky:

            self.static_h.copy_(
                hidden[i:i + 1]
            )

            self.head_graph.replay()

            tok = self._pick(
                self.static_logits
            )[0]

            self.stats["head_fallbacks"] += 1

            self.stats["graph_replays"] += 1

            self._commit(

                group[i],

                tok,

                emit
            )


    @torch.inference_mode()
    def _decode_group(self, decoding, emit):

        for start in range(

            0,

            len(decoding),

            self.group_size
        ):

            group = decoding[
                start:start + self.group_size
            ]

            self.stats["microbatch_groups"] += 1

            self.stats["maximum_head_group"] = max(

                self.stats["maximum_head_group"],

                len(group)
            )

            self._decode_graph_group(

                group,

                emit
            )

class CombinedGraphEngine(GraphHeadEngine):

    def __init__(
        self,
        context,
        group_size=4,
        head_margin=0.2,
        max_blocks=32
    ):

        super().__init__(

            context,

            group_size=group_size,

            head_margin=head_margin,

            max_blocks=max_blocks
        )

        self.transformer_groups = {}

        self.stats.update({

            "grouped_transformer_calls": 0,

            "grouped_transformer_rows": 0,

            "grouped_transformer_replays": 0

        })

        for B in range(
            2, group_size + 1
        ):

            self._capture_transformer_group(B)

        torch.cuda.synchronize()


    @torch.inference_mode()
    def _capture_transformer_group(self, B):

        def allocate(x):

            return torch.zeros(

                (B, *x.shape[1:]),

                device=x.device,

                dtype=x.dtype
            )

        h_buf = allocate(self.static_h)

        cos_buf = allocate(self.static_cos)

        sin_buf = allocate(self.static_sin)

        o_buf = allocate(self.static_o)

        layer_graphs = []

        for li, layer in enumerate(
            self.lm.model.layers
        ):

            def pre_fn(layer=layer):

                a = layer.self_attn

                x = torch.cat([

                    layer.input_layernorm(
                        h_buf[i:i + 1]
                    )

                    for i in range(B)

                ], dim=0)

                # Selective batched Q.

                q = fused_bmm_linear(

                    a.q_proj, x

                ).view(

                    B, 1, self.nh, self.hd

                ).transpose(1, 2)

                qs, ks, vs = [], [], []

                for i in range(B):

                    # Sequential K/V.

                    k = a.k_proj(

                        x[i:i + 1]

                    ).view(

                        1, 1, self.nkv, self.hd

                    ).transpose(1, 2)

                    v = a.v_proj(

                        x[i:i + 1]

                    ).view(

                        1, 1, self.nkv, self.hd

                    ).transpose(1, 2)

                    qr, kr = apply_rotary_pos_emb(

                        q[i:i + 1],

                        k,

                        cos_buf[i:i + 1],

                        sin_buf[i:i + 1]
                    )

                    qs.append(qr)
                    ks.append(kr)
                    vs.append(v)

                return (

                    torch.cat(qs, dim=0),

                    torch.cat(ks, dim=0),

                    torch.cat(vs, dim=0)
                )


            def post_fn(layer=layer):

                mlp = layer.mlp

                o = o_buf.transpose(
                    1, 2
                ).reshape(

                    B, 1, self.nh * self.hd
                )

                # Selective batched O.

                projected = fused_bmm_linear(

                    layer.self_attn.o_proj,

                    o
                )

                residuals = []
                intermediates = []

                for i in range(B):

                    h = (

                        h_buf[i:i + 1]

                        + projected[i:i + 1]
                    )

                    x = (
                        layer.post_attention_layernorm(h)
                    )

                    # Sequential Gate and Up.

                    gate = mlp.gate_proj(x)

                    up = mlp.up_proj(x)

                    z = mlp.act_fn(gate) * up

                    residuals.append(h)

                    intermediates.append(z)

                # Selective batched Down.

                down = fused_bmm_linear(

                    mlp.down_proj,

                    torch.cat(
                        intermediates, dim=0
                    )
                )

                outputs = [

                    residuals[i] + down[i:i + 1]

                    for i in range(B)
                ]

                return torch.cat(

                    outputs, dim=0
                )


            pre_graph, qkv = self._capture(
                pre_fn
            )

            post_graph, hidden = self._capture(
                post_fn
            )

            layer_graphs.append((

                pre_graph,

                qkv,

                post_graph,

                hidden
            ))

        self.transformer_groups[B] = (

            h_buf,

            cos_buf,

            sin_buf,

            o_buf,

            layer_graphs
        )

        print(

            "Captured selective transformer group:",

            B,

            "| Layers:", len(layer_graphs)
        )


    @torch.inference_mode()
    def _grouped_transformer_forward(
        self,
        ids,
        pos,
        slots,
        slot_list,
        lens
    ):

        B = ids.shape[0]

        (
            h_buf,
            cos_buf,
            sin_buf,
            o_buf,
            graphs
        ) = self.transformer_groups[B]

        m = self.lm.model

        for i in range(B):

            h = m.embed_tokens(

                ids[i:i + 1]
            )

            c, s = m.rotary_emb(

                h,

                pos[i:i + 1]
            )

            h_buf[i:i + 1].copy_(h)

            cos_buf[i:i + 1].copy_(c)

            sin_buf[i:i + 1].copy_(s)

        si = slots[:, None]

        for li, entry in enumerate(graphs):

            pre_graph, qkv, post_graph, hidden = entry

            pre_graph.replay()

            q, k, v = qkv

            self.K[li][si, :, pos] = (
                k.transpose(1, 2)
            )

            self.V[li][si, :, pos] = (
                v.transpose(1, 2)
            )

            # Independent attention computations.

            for i in range(B):

                slot = slot_list[i]

                length = lens[i]

                kk = self.K[li][

                    slot:slot + 1,

                    :, :length

                ].contiguous()

                vv = self.V[li][

                    slot:slot + 1,

                    :, :length

                ].contiguous()

                o = F.scaled_dot_product_attention(

                    q[i:i + 1],

                    kk,

                    vv,

                    scale=self.scale,

                    enable_gqa=True
                )

                o_buf[i:i + 1].copy_(o)

            post_graph.replay()

            h_buf.copy_(hidden)

        self.stats["grouped_transformer_calls"] += 1

        self.stats["grouped_transformer_rows"] += B

        self.stats["grouped_transformer_replays"] += (

            2 * len(graphs)
        )

        self.stats["graph_replays"] += (
            2 * len(graphs)
        )

        return h_buf


    @torch.inference_mode()
    def _decode_graph_group(self, group, emit):

        B = len(group)

        if B == 1:

            return super()._decode_graph_group(

                group, emit
            )

        positions = [

            len(r.prompt) + r.emitted - 1

            for r in group
        ]

        slot_list = [

            r.slot for r in group
        ]

        ids = torch.tensor(

            [[r.last] for r in group],

            device=self.dev
        )

        pos = torch.tensor(

            [[p] for p in positions],

            device=self.dev
        )

        slots = torch.tensor(

            slot_list,

            device=self.dev
        )

        lens = [

            p + 1 for p in positions
        ]

        # NEW: grouped transformer execution.

        hidden = self._grouped_transformer_forward(

            ids,

            pos,

            slots,

            slot_list,

            lens
        )

        self.stats["decode_forwards"] += 1

        self.stats["decode_rows"] += B

        # Existing batched LM head graph.

        graph, static_hidden, packed = (

            self.batched_head_graphs[B]
        )

        static_hidden.copy_(hidden)

        graph.replay()

        self.stats["head_graph_replays"] += 1

        self.stats["head_graph_rows"] += B

        self.stats["head_batch_calls"] += 1

        self.stats["head_batch_rows"] += B

        self.stats["graph_replays"] += 1

        decisions = packed.tolist()

        risky = []

        for i, r in enumerate(group):

            token, gap = decisions[i]

            if (

                not math.isfinite(gap)

                or gap <= self.head_margin

            ):

                risky.append(i)

            else:

                self._commit(

                    r,

                    int(token),

                    emit
                )

        # Original sequential LM head fallback.

        for i in risky:

            self.static_h.copy_(

                static_hidden[i:i + 1]
            )

            self.head_graph.replay()

            tok = self._pick(
                self.static_logits
            )[0]

            self.stats["head_fallbacks"] += 1

            self.stats["graph_replays"] += 1

            self._commit(

                group[i],

                tok,

                emit
            )

class VariablePrefillEngine(CombinedGraphEngine):

    def __init__(self, context, **kwargs):

        super().__init__(context, **kwargs)

        self.extra_prefill_keys = set()

        self.stats["extra_prefill_hits"] = 0

        torch.cuda.synchronize()

        before_allocated = (
            torch.cuda.memory_allocated()
        )

        before_reserved = (
            torch.cuda.memory_reserved()
        )

        t0 = time.perf_counter()

        for start, T in safe_configs:

            end = start + T

            if end > self.K[0].shape[2]:

                continue

            key = (

                start,

                T,

                end,

                True
            )

            if key in self.prefill_graphs:

                continue

            entry = capture_safe_variable_prefill(

                self,

                start,

                T
            )

            # Same tuple structure as the original
            # PrefillGraphEngine implementation.

            self.prefill_graphs[key] = entry

            self.extra_prefill_keys.add(key)

        # Clear synthetic cache state created during
        # initialization and graph capture.

        for k, v in zip(self.K, self.V):

            k.zero_()

            v.zero_()

        torch.cuda.synchronize()

        self.extra_capture_ms = (

            time.perf_counter() - t0

        ) * 1000

        self.extra_allocated_mib = (

            torch.cuda.memory_allocated()

            - before_allocated

        ) / 2**20

        self.extra_reserved_mib = (

            torch.cuda.memory_reserved()

            - before_reserved

        ) / 2**20

        self.stats["extra_prefill_graphs"] = (

            len(self.extra_prefill_keys)
        )

        print(

            "Extra prefill graphs:",

            len(self.extra_prefill_keys)
        )

        print(

            "Extra capture time:",

            round(self.extra_capture_ms, 3),

            "ms"
        )

        print(

            "Extra allocated memory:",

            round(self.extra_allocated_mib, 3),

            "MiB"
        )


    @torch.inference_mode()
    def _forward(
        self,
        ids,
        pos,
        slots,
        slot_list,
        lens,
        start,
        head=True
    ):

        key = (

            start,

            ids.shape[1],

            lens[0],

            head
        )

        extra_hit = (

            ids.shape[0] == 1

            and key in self.extra_prefill_keys
        )

        result = super()._forward(

            ids,

            pos,

            slots,

            slot_list,

            lens,

            start,

            head=head
        )

        if extra_hit:

            self.stats["extra_prefill_hits"] += 1

        return result

class RemainderGraphEngine(VariablePrefillEngine):

    def __init__(self, context, **kwargs):

        super().__init__(context, **kwargs)

        self.stats["remainder_graph_hits"] = 0


    @torch.inference_mode()
    def _forward(
        self,
        ids,
        pos,
        slots,
        slot_list,
        lens,
        start,
        head=True
    ):

        # Only redirect single-token final chunks
        # starting at a valid 128-token boundary.

        is_single_remainder = (

            ids.shape == (1, 1)

            and start >= 128

            and start % 128 == 0

            and lens[0] == start + 1

            and head
        )

        if is_single_remainder:

            result = super()._forward(

                ids,

                pos,

                slots,

                slot_list,

                lens,

                1,

                head=head
            )

            self.stats["remainder_graph_hits"] += 1

            return result


        return super()._forward(

            ids,

            pos,

            slots,

            slot_list,

            lens,

            start,

            head=head
        )

class NonAlignedPrefixEngine(RemainderGraphEngine):

    def __init__(
        self,
        context,
        max_tail_entries=16,
        **kwargs
    ):

        super().__init__(context, **kwargs)

        self.max_tail_entries = max_tail_entries

        self.tail_cache = OrderedDict()

        self.stats.update({

            "tail_cache_saves": 0,

            "tail_cache_hits": 0,

            "tail_tokens_reused": 0,

            "tail_cache_evictions": 0
        })


    @torch.inference_mode()
    def _save_full_logits(self, r, logits):

        length = len(r.prompt)

        if length % 128 == 0:

            return super()._save_full_logits(
                r, logits
            )

        if (

            not self.cache_enabled

            or self.max_blocks <= 0

            or self.max_tail_entries <= 0

            or r.pos != length

            or r.emitted != 1
        ):

            return

        key = tuple(r.prompt)

        tail_start = (

            length // 128

        ) * 128

        if key in self.tail_cache:

            self.tail_cache.move_to_end(key)

            return

        if len(self.tail_cache) >= self.max_tail_entries:

            self.tail_cache.popitem(last=False)

            self.stats["tail_cache_evictions"] += 1

        # Save only the final partial KV block.

        keys = torch.stack([

            layer[r.slot, :, tail_start:length, :]

            for layer in self.K
        ])

        values = torch.stack([

            layer[r.slot, :, tail_start:length, :]

            for layer in self.V
        ])

        # The first greedy token was just committed.

        first_token = int(r.last)

        self.tail_cache[key] = (

            keys,

            values,

            first_token
        )

        self.stats["tail_cache_saves"] += 1


    @torch.inference_mode()
    def _try_full_prompt(self, r, emit):

        length = len(r.prompt)

        if length % 128 == 0:

            return super()._try_full_prompt(
                r, emit
            )

        if (

            not self.cache_enabled

            or r.pos != 0

            or r.emitted != 0
        ):

            return False

        key = tuple(r.prompt)

        if key not in self.tail_cache:

            return False

        tail_start = (

            length // 128

        ) * 128

        block_keys = [

            tuple(r.prompt[:end])

            for end in range(

                128,

                tail_start + 1,

                128
            )
        ]

        # Complete contiguous prefix must exist.

        if not all(

            block_key in self.prefix_cache

            for block_key in block_keys
        ):

            return False

        # Restore the complete aligned blocks.

        for i, block_key in enumerate(block_keys):

            start = i * 128

            end = start + 128

            k, v = self.prefix_cache[block_key]

            for li in range(len(self.K)):

                self.K[li][

                    r.slot, :, start:end, :

                ].copy_(k[li])

                self.V[li][

                    r.slot, :, start:end, :

                ].copy_(v[li])

            self.prefix_cache.move_to_end(

                block_key
            )

        # Restore the final partial block.

        k, v, first_token = self.tail_cache[key]

        for li in range(len(self.K)):

            self.K[li][

                r.slot, :, tail_start:length, :

            ].copy_(k[li])

            self.V[li][

                r.slot, :, tail_start:length, :

            ].copy_(v[li])


        self.tail_cache.move_to_end(key)

        r.pos = length

        # Commit immediately. No additional LM head
        # computation is necessary.

        self._commit(

            r,

            first_token,

            emit
        )

        self.stats["tail_cache_hits"] += 1

        self.stats["full_prompt_hits"] += 1

        self.stats["prefix_cache_hits"] += 1

        self.stats["prefix_tokens_reused"] += length

        self.stats["tail_tokens_reused"] += (

            length - tail_start
        )

        return True

class ExactMLPEngine(NonAlignedPrefixEngine):

    def __init__(self, context, **kwargs):
        # Compile before any CUDA graph capture.
        load_mlp()
        super().__init__(context, **kwargs)


    @torch.inference_mode()
    def _capture_transformer_group(self, B):

        def allocate(x):

            return torch.zeros(

                (B, *x.shape[1:]),

                device=x.device,

                dtype=x.dtype
            )

        h_buf = allocate(self.static_h)
        cos_buf = allocate(self.static_cos)
        sin_buf = allocate(self.static_sin)
        o_buf = allocate(self.static_o)

        layer_graphs = []

        for li, layer in enumerate(
            self.lm.model.layers
        ):

            # -----------------------------------
            # Existing pre-attention computation
            # -----------------------------------

            def pre_fn(layer=layer):

                a = layer.self_attn

                x = torch.cat([

                    layer.input_layernorm(
                        h_buf[i:i+1]
                    )

                    for i in range(B)

                ], dim=0)

                q = fused_bmm_linear(

                    a.q_proj, x

                ).view(

                    B, 1, self.nh, self.hd

                ).transpose(1, 2)

                qs, ks, vs = [], [], []

                for i in range(B):

                    k = a.k_proj(

                        x[i:i+1]

                    ).view(

                        1, 1, self.nkv, self.hd

                    ).transpose(1, 2)

                    v = a.v_proj(

                        x[i:i+1]

                    ).view(

                        1, 1, self.nkv, self.hd

                    ).transpose(1, 2)

                    qr, kr = apply_rotary_pos_emb(

                        q[i:i+1],

                        k,

                        cos_buf[i:i+1],

                        sin_buf[i:i+1]
                    )

                    qs.append(qr)
                    ks.append(kr)
                    vs.append(v)

                return (

                    torch.cat(qs, dim=0),

                    torch.cat(ks, dim=0),

                    torch.cat(vs, dim=0)
                )


            # -----------------------------------
            # New exact batched MLP computation
            # -----------------------------------

            def post_fn(layer=layer):

                mlp = layer.mlp

                o = o_buf.transpose(

                    1, 2

                ).reshape(

                    B, 1, self.nh * self.hd
                )

                # Existing selective O projection.

                projected = fused_bmm_linear(

                    layer.self_attn.o_proj,

                    o
                )

                residuals = []
                normalized = []

                for i in range(B):

                    h = (

                        h_buf[i:i+1]

                        + projected[i:i+1]
                    )

                    residuals.append(h)

                    normalized.append(

                        layer.post_attention_layernorm(h)
                    )

                x = torch.cat(
                    normalized, dim=0
                )

                # NEW: Exact custom CUDA projection.

                gate, up = custom_gate_up_v2(

                    mlp,

                    x,

                    fp32=True
                )

                intermediates = []

                for i in range(B):

                    z = (

                        mlp.act_fn(gate[i:i+1])

                        * up[i:i+1]
                    )

                    intermediates.append(z)

                # Existing selective Down projection.

                down = fused_bmm_linear(

                    mlp.down_proj,

                    torch.cat(
                        intermediates, dim=0
                    )
                )

                return torch.cat([

                    residuals[i] + down[i:i+1]

                    for i in range(B)

                ], dim=0)


            pre_graph, qkv = self._capture(
                pre_fn
            )

            post_graph, hidden = self._capture(
                post_fn
            )

            layer_graphs.append((

                pre_graph,

                qkv,

                post_graph,

                hidden
            ))


        self.transformer_groups[B] = (

            h_buf,

            cos_buf,

            sin_buf,

            o_buf,

            layer_graphs
        )

        print(

            "Exact MLP group captured:",

            B,

            "| Layers:", len(layer_graphs),

            flush=True
        )

class ExactHeadEngine(ExactMLPEngine):

    def __init__(
        self,
        context,
        exact_sizes=(1, 2, 3, 4),
        **kwargs
    ):

        self.exact_sizes = frozenset(exact_sizes)

        # Pack the fixed model weights independently for this engine.
        # No GPU weight copy remains resident during baseline/ablation.
        self._head_cuda = load_head()
        self.vector_head_weight = pack_head(context.target.lm_head.weight)

        self.exact_head_graphs = {}

        super().__init__(
            context,
            **kwargs
        )

        self.stats.update({

            "exact_head_calls": 0,

            "exact_head_rows": 0,

            "exact_single_calls": 0

        })


    @torch.inference_mode()
    def _capture_batched_heads(self):

        m = self.lm.model

        # Hybrid engine retains the original
        # guarded batched graphs for larger groups.

        if any(

            B not in self.exact_sizes

            for B in range(
                2, self.group_size + 1
            )

        ):

            super()._capture_batched_heads()


        for B in range(
            1, self.group_size + 1
        ):

            if B not in self.exact_sizes:
                continue

            static_hidden = torch.zeros(

                (B, *self.static_h.shape[1:]),

                device=self.dev,

                dtype=self.static_h.dtype

            )


            def fn(

                B=B,

                static_hidden=static_hidden

            ):

                # Preserve sequential normalization.

                normalized = torch.cat([

                    m.norm(

                        static_hidden[i:i+1, -1]

                    )

                    for i in range(B)

                ], dim=0).unsqueeze(1)


                logits = (

                    self._head_cuda.exact_head_forward(

                        normalized.contiguous(),

                        self.vector_head_weight

                    )

                )


                # argmax selects the first index
                # when multiple logits tie.

                return logits.argmax(dim=-1)


            graph, tokens = self._capture(fn)


            self.exact_head_graphs[B] = (

                graph,

                static_hidden,

                tokens

            )

            print(

                "Captured Exact Head V3:", B,

                flush=True

            )


        torch.cuda.synchronize()


    @torch.inference_mode()
    def _decode_graph_group(
        self,
        group,
        emit
    ):

        B = len(group)

        if B not in self.exact_sizes:

            return super()._decode_graph_group(

                group,

                emit

            )


        positions = [

            len(r.prompt) + r.emitted - 1

            for r in group

        ]

        slot_list = [
            r.slot for r in group
        ]

        ids = torch.tensor(

            [[r.last] for r in group],

            device=self.dev

        )

        pos = torch.tensor(

            [[p] for p in positions],

            device=self.dev

        )

        slots = torch.tensor(

            slot_list,

            device=self.dev

        )

        lens = [
            p + 1 for p in positions
        ]


        if B == 1:

            self._forward(

                ids,

                pos,

                slots,

                slot_list,

                lens,

                1,

                head=False

            )

            hidden = self.static_h

            self.stats["head_single_calls"] += 1

            self.stats["exact_single_calls"] += 1

        else:

            hidden = (

                self._grouped_transformer_forward(

                    ids,

                    pos,

                    slots,

                    slot_list,

                    lens

                )

            )

            self.stats["head_batch_calls"] += 1

            self.stats["head_batch_rows"] += B


        graph, static_hidden, tokens = (

            self.exact_head_graphs[B]

        )

        static_hidden.copy_(hidden)

        graph.replay()


        self.stats["decode_forwards"] += 1

        self.stats["decode_rows"] += B

        self.stats["graph_replays"] += 1

        self.stats["head_graph_replays"] += 1

        self.stats["head_graph_rows"] += B

        self.stats["exact_head_calls"] += 1

        self.stats["exact_head_rows"] += B


        # One synchronization for all token decisions.

        decisions = tokens.tolist()


        for r, token in zip(group, decisions):

            self._commit(

                r,

                int(token),

                emit

            )
