"""Text-only MLX inference for the PrismML rotated Qwen3.8 checkpoint."""

from pathlib import Path
from threading import local

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.qwen3_5 import TextModel, TextModelArgs
from mlx_lm.tokenizer_utils import load as load_tokenizer

from .investigator import read


def text_tokenizer(directory):
    directory = Path(directory)
    eos = read(directory / "generation_config.json")["eos_token_id"]
    # The pack contains the publisher's Qwen tokenizer. Transformers' local
    # checkpoint heuristic can misidentify it as an older Mistral tokenizer.
    return load_tokenizer(
        directory,
        {"local_files_only": True, "trust_remote_code": False, "fix_mistral_regex": False},
        eos_token_ids=eos,
    )


class RotatedMatrix(nn.Module):
    """Apply the pack's forward projection or inverse embedding basis change."""

    _rotation = None

    def __init__(self, spec, weights, original):
        super().__init__()
        self.embedding = spec["embedding"]
        self.block = spec["block"]
        rows, width = original.weight.shape
        if (
            spec["dtype"] != "float16"
            or self.embedding != isinstance(original, nn.Embedding)
            or self.block not in (0, 512, 1024, 2048, 4096)
            or width % (self.block or 128)
        ):
            raise ValueError("Unsupported Bonsai matrix layout")
        prefix = spec["path"] + "."
        self.weight, self.scales, self.biases = (
            weights[prefix + key] for key in ("weight", "scales", "biases")
        )
        if (
            self.weight.shape != (rows, width // 16)
            or self.weight.dtype != mx.uint32
            or self.scales.shape != (rows, width // 128)
            or self.biases.shape != self.scales.shape
        ):
            raise ValueError("Bonsai matrix does not match the uncompressed layer")
        if self.block:
            self.signs = weights[prefix + "signs"]
            if self.signs.shape != (width,):
                raise ValueError("Bonsai rotation has the wrong width")

    def _transform(self, x, *, inverse):
        if not self.block:
            return x
        values = x.astype(mx.float32)
        if not inverse:
            values = values * self.signs
        values = mx.hadamard_transform(values.reshape(-1, self.block), scale=self.block**-0.5).reshape(
            x.shape
        )
        if inverse:
            values = values * self.signs
        return values.astype(x.dtype)

    def rotate(self, x, *, inverse):
        state = self._rotation
        if state is None:
            return self._transform(x, inverse=inverse)
        # A producer may be followed by one or two consumers on the same thread.
        # Consume the slot even on a miss, so an unrelated call cannot inherit it.
        pending = getattr(state, "pending", None)
        state.pending = None
        if inverse:
            return self._transform(x, inverse=True)
        if self._position == 0:
            rotated = self._transform(x, inverse=False)
        elif pending is not None and pending[0] is x and pending[1] == self._position:
            rotated = pending[2]
        else:
            return self._transform(x, inverse=False)
        if not self._last:
            state.pending = (x, self._position + 1, rotated)
        return rotated

    def __call__(self, x):
        if self.embedding:
            ids = x.reshape(-1)
            values = mx.dequantize(
                self.weight[ids], self.scales[ids], self.biases[ids], group_size=128, bits=2
            )
            return self.rotate(values.reshape(*x.shape, -1).astype(mx.float16), inverse=True)
        return mx.quantized_matmul(
            self.rotate(x, inverse=False),
            self.weight,
            self.scales,
            self.biases,
            transpose=True,
            group_size=128,
            bits=2,
        )


def _link_rotations(model):
    """Share only verified identical forward rotations in the frozen 2.5 text layers."""
    groups = []
    for layer in model.layers:
        if layer.is_linear:
            attn = layer.linear_attn
            groups.append((attn.in_proj_qkv, attn.in_proj_z))
        else:
            attn = layer.self_attn
            groups.append((attn.q_proj, attn.k_proj, attn.v_proj))
        groups.append((layer.mlp.gate_proj, layer.mlp.up_proj))

    candidates, checks = [], []
    for group in groups:
        first = group[0]
        if not all(
            isinstance(p, RotatedMatrix)
            and not p.embedding
            and p.block
            and p.block == first.block
            and p.signs.shape == first.signs.shape
            and p.signs.dtype == first.signs.dtype
            for p in group
        ):
            continue
        candidates.append(group)
        checks.append(mx.stack([mx.array_equal(first.signs, p.signs) for p in group[1:]]).all())
    # Resolve all comparisons together to avoid a device synchronization per projection.
    for group, equal in zip(candidates, mx.stack(checks).tolist() if checks else (), strict=True):
        if equal:
            state = local()
            for index, projection in enumerate(group):
                projection._rotation = state
                projection._position = index
                projection._last = index == len(group) - 1


def load_text(directory):
    """Use the saved language tensors directly. The vision tower has no role in a text tool call."""
    directory = Path(directory)
    config = read(directory / "config.json")
    if (
        config["model_type"] != "prism_hadamard_qwen35"
        or config["gdn_activation_layout"] != "grouped"
        or config["tensor_namespace"] != "mlx-vlm-qwen3_5"
        or config["schema_version"] != 2
        or config["quantization"] != {"group_size": 128, "bits": 2, "mode": "affine"}
    ):
        raise ValueError("Unsupported Bonsai text checkpoint")
    model = TextModel(TextModelArgs.from_dict(config["text_config"]))
    weights = {
        name.removeprefix("language_model."): value
        for name, value in mx.load(str(directory / "model.safetensors")).items()
        if name.startswith("language_model.")
    }
    modules = dict(model.named_modules())
    for spec in config["modules"]:
        path = spec["path"]
        parent, name = path.rsplit(".", 1) if "." in path else ("", path)
        setattr(modules[parent], name, RotatedMatrix(spec, weights, modules.pop(path)))
    model.load_weights(list(weights.items()), strict=True)
    model.eval()
    mx.eval(model.parameters())
    _link_rotations(model)
    return model, text_tokenizer(directory)


def check_first_prompt(directory, protocol):
    """Verify both worker tokenization and the publisher's raw vocabulary without loading weights."""
    from tokenizers import Tokenizer

    from .investigator import template_options
    from .team_memory import token_ids_sha256

    tokenizer = text_tokenizer(directory)
    options = template_options(protocol, "qwen")
    messages = protocol["messages"]
    tokens = tokenizer.apply_chat_template(messages, **options)
    rendered = tokenizer.apply_chat_template(messages, **{**options, "tokenize": False})
    publisher = Tokenizer.from_file(str(Path(directory) / "tokenizer.json"))
    if publisher.encode(rendered, add_special_tokens=False).ids != tokens:
        raise ValueError("Worker tokenizer differs from the publisher tokenizer on the initial prompt")
    return token_ids_sha256(tokens)


if __name__ == "__main__":
    import argparse
    import json
    import sys

    parser = argparse.ArgumentParser(description="Check a Bonsai tool prompt with the tokenizer only")
    parser.add_argument("--check-tokenizer", type=Path, required=True)
    print(check_first_prompt(parser.parse_args().check_tokenizer, json.load(sys.stdin)))
