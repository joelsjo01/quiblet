"""Last-block LoRA for Bonsai. Optional query factors are for supervised policies only."""

from collections import deque
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.activations import swiglu
from mlx_lm.sample_utils import apply_top_k, apply_top_p, categorical_sampling

from ..investigator import BONSAI_FILES, read, sha
from . import validate_sampling

PROJECTIONS = ("gate", "up", "down")


def save_training_tensors(path, tensors):
    """Same-shaped adapters, moments and residuals can belong to different frozen weights."""
    mx.save_safetensors(str(path), tensors, metadata={"base_sha256": BONSAI_FILES["model.safetensors"]})


def load_training_tensors(path):
    tensors, metadata = mx.load(str(path), return_metadata=True)
    if not metadata or metadata.get("base_sha256") != BONSAI_FILES["model.safetensors"]:
        raise ValueError(f"Training tensors require the current base model: {path}")
    return tensors


def factors(hidden, intermediate, rank, seed, *, query_rank=0, query_width=0):
    if type(rank) is not int or rank < 1 or rank > min(hidden, intermediate):
        raise ValueError("Invalid LoRA rank")
    if type(query_rank) is not int or not 0 <= query_rank <= min(hidden, query_width):
        raise ValueError("Invalid query LoRA rank")
    params = {}
    for name, key in zip(PROJECTIONS, mx.random.split(mx.random.key(seed), 3), strict=True):
        width, rows = (intermediate, hidden) if name == "down" else (hidden, intermediate)
        bound = width**-0.5
        params[name + "_a"] = mx.random.uniform(-bound, bound, (width, rank), key=key)
        params[name + "_b"] = mx.zeros((rank, rows))
    if query_rank:
        bound = hidden**-0.5
        params["query_a"] = mx.random.uniform(
            -bound, bound, (hidden, query_rank), key=mx.random.key(seed + 1)
        )
        params["query_b"] = mx.zeros((query_rank, query_width))
    return params


def load_factors(policy, args):
    path = Path(policy["adapter"])
    if sha(path) != policy["sha256"]:
        raise ValueError("Adapter identity changed")
    params = load_training_tensors(path)
    query = policy.get("query_rank", 0)
    expected = factors(
        args.hidden_size,
        args.intermediate_size,
        policy["rank"],
        0,
        query_rank=query,
        query_width=args.num_attention_heads * args.head_dim if query else 0,
    )
    if set(params) != set(expected) or any(
        p.shape != expected[key].shape or p.dtype != mx.float32 or not mx.isfinite(p).all().item()
        for key, p in params.items()
    ):
        raise ValueError("Unexpected LoRA tensors")
    return params


def _delta(x, params, name):
    """Apply the low-rank branch in the original basis. Scaling alpha/rank = 1."""
    return (x.astype(mx.float32) @ params[name + "_a"]) @ params[name + "_b"]


def project(base, x, params, name):
    y = base(x)
    if params is None:
        return y
    return y + _delta(x, params, name).astype(y.dtype)


def project_queries(base, x, params, heads):
    """The packed projection interleaves query and gate *within each head*."""
    q, gate = mx.split(base(x).reshape(*x.shape[:-1], heads, -1), 2, axis=-1)
    if params is not None and "query_a" in params:
        q = q + _delta(x, params, "query").reshape(q.shape).astype(q.dtype)
    return q, gate


class AdaptedQueries(nn.Module):
    def __init__(self, base, params, heads):
        super().__init__()
        self.base, self.factors, self.heads = base, params, heads

    def __call__(self, x):
        pair = project_queries(self.base, x, self.factors, self.heads)
        return mx.concatenate(pair, axis=-1).reshape(*x.shape[:-1], -1)


class AdaptedProjection(nn.Module):
    def __init__(self, base, params, name):
        super().__init__()
        self.base, self.factors, self.name = base, params, name

    def __call__(self, x):
        return project(self.base, x, self.factors, self.name)


class ResidualTap(nn.Module):
    """Record the residual entering a normalization without changing its computation."""

    def __init__(self, norm):
        super().__init__()
        self.norm = norm
        self.last = None

    def __call__(self, h):
        self.last = h
        return self.norm(h)


def attach(model, params=None):
    layer = model.layers[-1]
    if isinstance(layer.post_attention_layernorm, ResidualTap):
        raise ValueError("Adapter already installed")
    tap = ResidualTap(layer.post_attention_layernorm)
    layer.post_attention_layernorm = tap
    if params is not None:
        if "query_a" in params:
            attn = layer.self_attn
            attn.q_proj = AdaptedQueries(attn.q_proj, params, attn.num_attention_heads)
        for name in PROJECTIONS:
            key = name + "_proj"
            setattr(layer.mlp, key, AdaptedProjection(getattr(layer.mlp, key), params, name))
    return tap


class Tail:
    """Hold only the immutable final FFN, norms and vocabulary projection."""

    def __init__(self, post_norm, projections, norm, head):
        self.post_norm, self.projections = post_norm, projections
        self.norm, self.head = norm, head

    @classmethod
    def load(cls, directory):
        from ..bonsai import RotatedMatrix

        directory = Path(directory)
        config = read(directory / "config.json")
        args = config["text_config"]
        hidden = args["hidden_size"]
        intermediate = args["intermediate_size"]
        prefix = f"model.layers.{args['num_hidden_layers'] - 1}."
        specs = {spec["path"]: spec for spec in config["modules"]}
        weights = {
            k.removeprefix("language_model."): v
            for k, v in mx.load(str(directory / "model.safetensors")).items()
            if k.startswith("language_model.")
        }

        def norm(key):
            layer = nn.RMSNorm(hidden, eps=args["rms_norm_eps"])
            layer.weight = weights[key + ".weight"]
            return layer

        def matrix(path, width, rows):
            return RotatedMatrix(specs[path], weights, nn.Linear(width, rows, bias=False))

        projections = {
            name: matrix(prefix + "mlp." + name + "_proj", width, rows)
            for name, width, rows in (
                ("gate", hidden, intermediate),
                ("up", hidden, intermediate),
                ("down", intermediate, hidden),
            )
        }
        return cls(
            norm(prefix + "post_attention_layernorm"),
            projections,
            norm("model.norm"),
            matrix("lm_head", hidden, args["vocab_size"]),
        )

    def __call__(self, params, h):
        if params is not None and "query_a" in params:
            raise ValueError("A query adapter needs pre-attention inputs and the causal KV history")
        return self.forward_mlp(params, h)

    def forward_mlp(self, params, h):
        x = self.post_norm(h)
        gate, up = (project(self.projections[name], x, params, name) for name in ("gate", "up"))
        return self.head(self.norm(h + project(self.projections["down"], swiglu(gate, up), params, "down")))


def filtered(logprobs, sampling):
    """Match the pinned mlx-lm processor order and temperature, including ties."""
    validate_sampling(sampling)
    p, k = sampling["top_p"], sampling["top_k"]
    if p < 1:
        logprobs = apply_top_p(logprobs, p)
    return apply_top_k(logprobs, k)


def token_logp(scaled, ids):
    return mx.take_along_axis(nn.log_softmax(scaled.astype(mx.float32)), ids[:, None], -1)[:, 0]


def policy_logp(logits, ids, sampling, suppressed):
    """Differentiate the sampled distribution on its realized, locally constant support."""
    if suppressed:
        logits = logits.at[..., mx.array(suppressed)].add(-float("inf"))
    logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    mask = mx.isfinite(filtered(mx.stop_gradient(logp), sampling))
    scaled = mx.where(mask, logp, -float("inf")) * (1.0 / sampling["temp"])
    return token_logp(scaled, ids)


class Recorder:
    """MLX-LM decodes one token ahead. Retain only tokens yielded by the stream."""

    def __init__(self, tap, sampling):
        self.tap, self.sampling = tap, sampling
        self.pending = deque()
        self.rows = []

    def sample(self, logprobs):
        allowed = filtered(logprobs, self.sampling)
        token = categorical_sampling(allowed, self.sampling["temp"])
        logp = token_logp(allowed * (1.0 / self.sampling["temp"]), token)
        h = self.tap.last
        if h.shape[:2] != (1, 1):
            raise ValueError("Expected one final decode position")
        mx.async_eval(logp, h)
        self.pending.append((h[0], token, logp))
        return token

    def accept(self, token):
        row = self.pending.popleft()
        if row[1].item() != token:
            raise ValueError("Token/sample mismatch")
        self.rows.append(row)

    def save(self, path):
        h, ids, logp = (mx.concatenate(xs) for xs in zip(*self.rows, strict=True))
        if not mx.isfinite(logp).all().item():
            raise ValueError("Non-finite behavior likelihood")
        save_training_tensors(path, {"h": h, "tokens": ids, "logp": logp})
        return sha(path)
