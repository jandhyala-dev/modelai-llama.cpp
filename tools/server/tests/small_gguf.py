"""Small GGUF files for the tests, made from parts of another one: a model with random weights, an adapter with random weights."""
import re
import struct
import numpy as np

UINT32, FLOAT32, STRING, ARRAY = 4, 6, 8, 9
SIZES = {0: 1, 1: 1, 2: 2, 3: 2, UINT32: 4, 5: 4, FLOAT32: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def string(s: str) -> bytes:
    data = s.encode()
    return struct.pack("<Q", len(data)) + data


def value(x: str | float | int | list[int]) -> bytes:
    """a value of the metadata, with its type in front of it"""
    if isinstance(x, str):
        return struct.pack("<I", STRING) + string(x)
    if isinstance(x, float):
        return struct.pack("<If", FLOAT32, x)
    if isinstance(x, list):
        return struct.pack(f"<IIQ{len(x)}I", ARRAY, UINT32, len(x), *x)
    return struct.pack("<II", UINT32, x)


def read_gguf(path: str) -> tuple[dict[str, bytes], dict[str, list[int]]]:
    """the metadata, as value() gives it, and the shapes of the tensors in the order of numpy"""
    with open(path, "rb") as f:
        data = f.read()

    def number(i: int, size: int = 8) -> int:
        return int.from_bytes(data[i:i + size], "little")

    def end_of(type: int, i: int) -> int:
        if type == STRING:
            return i + 8 + number(i)
        if type != ARRAY:
            return i + SIZES[type]
        item, n, i = number(i, 4), number(i + 4), i + 12
        if item in SIZES:
            return i + n * SIZES[item]
        for _ in range(n):
            i = end_of(item, i)
        return i

    values, shapes, i = {}, {}, 24
    for _ in range(number(16)):
        begin, i = i + 8, end_of(STRING, i)
        key, begin = data[begin:i].decode(), i
        i = end_of(number(i, 4), i + 4)
        values[key] = data[begin:i]
    for _ in range(number(8)):
        begin, i = i + 8, end_of(STRING, i)
        n_dims = number(i, 4)
        shapes[data[begin:i].decode()] = [number(i + 4 + 8 * k) for k in reversed(range(n_dims))]
        i += 4 + 8 * n_dims + 4 + 8  # the type and the place of the data
    return values, shapes


def make_gguf(values: dict[str, bytes], tensors: dict[str, np.ndarray]) -> bytes:
    infos, data = b"", b""
    for name, x in tensors.items():
        infos += string(name) + struct.pack(f"<I{x.ndim}QIQ", x.ndim, *reversed(x.shape), 0, len(data))
        data += x.astype(np.float32).tobytes()
        data += bytes(-len(data) % 32)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(values)) + b"".join(string(key) + x for key, x in values.items()) + infos
    return head + bytes(-len(head) % 32) + data


def narrow_model(path: str) -> bytes:
    """a model with the vocabulary of another one. Its embeddings have only 32 values"""
    values = {key: x for key, x in read_gguf(path)[0].items() if key.startswith("tokenizer.")}
    n_vocab = int.from_bytes(values["tokenizer.ggml.tokens"][8:16], "little")
    values["general.architecture"] = value("llama")
    values["llama.attention.layer_norm_rms_epsilon"] = value(1e-5)
    for key, x in {"context_length": 1024, "embedding_length": 32, "feed_forward_length": 64, "block_count": 1,
                   "attention.head_count": 2, "rope.dimension_count": 16}.items():
        values[f"llama.{key}"] = value(x)

    shapes = {"token_embd": [n_vocab, 32], "output_norm": [32], "blk.0.attn_norm": [32], "blk.0.ffn_norm": [32],
              "blk.0.attn_q": [32, 32], "blk.0.attn_k": [32, 32], "blk.0.attn_v": [32, 32], "blk.0.attn_output": [32, 32],
              "blk.0.ffn_gate": [64, 32], "blk.0.ffn_up": [64, 32], "blk.0.ffn_down": [32, 64]}
    rng = np.random.default_rng(0)
    return make_gguf(values, {f"{name}.weight": rng.standard_normal(shape) for name, shape in shapes.items()})


def make_lora(path: str, strength: float, invocation: list[int] | None = None) -> bytes:
    """an adapter for a model. With an invocation (tokens), it starts inside the prompt, where they are"""
    values, shapes = read_gguf(path)
    lora = {"general.type": value("adapter"), "general.architecture": values["general.architecture"], "adapter.type": value("lora")}
    rng, rank, tensors = np.random.default_rng(0), 4, {}
    for name, shape in shapes.items():
        if re.fullmatch(r"blk\.\d+\.(attn_(q|v|output)|ffn_(up|down))\.weight", name) and len(shape) == 2:
            n_out, n_in = shape
            tensors[f"{name}.lora_a"] = rng.standard_normal((rank, n_in)) / n_in ** 0.5
            tensors[f"{name}.lora_b"] = rng.standard_normal((n_out, rank)) * strength
    assert tensors, path
    lora["adapter.lora.alpha"] = value(float(rank))
    if invocation:
        lora["adapter.alora.invocation_tokens"] = value(invocation)
    return make_gguf(lora, tensors)
