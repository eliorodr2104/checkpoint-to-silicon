#!/usr/bin/env python3
"""Export a four-layer Qwen4 text checkpoint and independent Transformers CPU logits for C2Si."""
import argparse
import hashlib
import json
import tempfile
from unittest.mock import patch
from pathlib import Path

import torch
import transformers
from safetensors.torch import save_file
from transformers.models.qwen4_moe import modeling_qwen4_moe as vendor

from make_tiny_inkling import write_tokenizer


def fixture_config(indexer_budget, ngram_vocab_base=61):
    return dict(model_type="qwen4_moe_text", vocab_size=320, hidden_size=128, num_hidden_layers=4,
                layer_types=["linear_attention"] * 3 + ["full_attention"], num_attention_heads=4,
                num_key_value_heads=2, head_dim=32, hidden_act="silu", rms_norm_eps=1e-6,
                attention_bias=False, output_gate_type="sigmoid", mamba_ssm_dtype="float32",
                linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=32, linear_value_head_dim=32,
                linear_conv_kernel_dim=4, hc_count=4, hc_lowrank=16, num_experts=4, num_experts_per_tok=2,
                moe_intermediate_size=64, shared_expert_intermediate_size=128, norm_topk_prob=True,
                partial_rotary_factor=0.25, rope_parameters=dict(rope_type="default", rope_theta=10000000,
                partial_rotary_factor=0.25, mrope_section=[2, 1, 1], mrope_interleaved=True),
                indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=32, indexer_budget=indexer_budget,
                indexer_compress_ratio=4, max_position_embeddings=max(256, indexer_budget), ple_layer_ids=[2], ple_embed_dim=128,
                ple_conv_kernel_size=4, ngram_size=3, heads_per_ngram=2, ngram_vocab_size_base=ngram_vocab_base,
                make_ngram_vocab_size_divisible_by=8, split_ngram_parts=4,
                bos_token_id=1, eos_token_id=1, tie_word_embeddings=False)


def export_weights(model, text, directory):
    shards = [{}, {}]
    for key, tensor in model.state_dict().items():
        name = "model.language_model." + key[6:] if key.startswith("model.") else key
        weight = tensor.to(torch.bfloat16) if tensor.is_floating_point() else tensor
        if name.endswith("ngram_embedding.weight"):
            for i, part in enumerate(weight.chunk(text["split_ngram_parts"])):
                shards[i % 2][name[:-6] + f"shard_{i}.weight"] = part.contiguous()
        else:
            shards[int(".layers.2." in name or ".layers.3." in name)][name] = weight.contiguous()
    index = {}
    size = 0
    for i, tensors in enumerate(shards, start=1):
        name = f"model-{i:05}-of-00002.safetensors"
        size += sum(t.numel() * t.element_size() for t in tensors.values())
        save_file(tensors, directory / name)
        index.update(dict.fromkeys(tensors, name))
    (directory / "model.safetensors.index.json").write_text(json.dumps(dict(metadata=dict(total_size=size), weight_map=index)))


@torch.inference_mode()
def sparse_oracle(model, directory, text):
    budget = text["indexer_budget"]
    group = text["indexer_compress_ratio"]
    length = budget + 8 * group + 3
    if length > text["max_position_embeddings"]:
        raise ValueError("the fixture must support positions beyond the indexer budget")
    ids = torch.randint(2, text["vocab_size"], (1, length), generator=torch.Generator().manual_seed(41))
    ordinary = model(ids, use_cache=False).logits[0]
    # The vendor offers stable selection as well as torch.topk, whose tie order is unspecified.
    # Record which positions actually change their selection and prove each has an exact cutoff tie.
    select = vendor.select_topk_indices
    different_masks = set()

    def stable_selection(scores, budget, deterministic=False):
        stable = select(scores, budget, deterministic=True)
        default = select(scores, budget, deterministic=False)
        different = (stable.sort(-1).values != default.sort(-1).values).any(-1)
        if different.any():
            ranks = scores.sort(-1, descending=True).values
            assert scores.size(-1) > budget
            assert (ranks[..., budget - 1][different] == ranks[..., budget][different]).all()
            different_masks.update(torch.where(different)[-1].tolist())
        return stable

    with patch.object(vendor, "select_topk_indices", stable_selection):
        sparse = model(ids, use_cache=False).logits[0]
    unchanged = [i for i in range(length) if i not in different_masks]
    torch.testing.assert_close(ordinary[unchanged], sparse[unchanged], rtol=0, atol=2e-6)
    indexers = [m for m in model.modules() if isinstance(m, vendor.Qwen4MoeTextQSAIndexer)]
    assert indexers
    for m in indexers:
        m.token_budget = length + group
    try:
        dense = model(ids, use_cache=False).logits[0]
    finally:
        for m in indexers:
            m.token_budget = budget
    # Until a whole extra group is available, both masks attend to the same causal prefix.
    first_sparse = budget + group - 1
    torch.testing.assert_close(sparse[:first_sparse], dense[:first_sparse], rtol=0, atol=2e-6)
    delta = (sparse[first_sparse:] - dense[first_sparse:]).abs().max().item()
    assert delta > 1e-4, "fixture did not distinguish sparse selection from dense attention"
    (directory / "indexed-oracle.f32").write_bytes(sparse.contiguous().numpy().tobytes())
    (directory / "indexed-oracle.json").write_text(json.dumps(dict(ids=ids[0].tolist(), budget=budget,
        group=group, first_sparse_row=first_sparse, dense_ablation_max_delta=delta,
        vendor_default_tie_rows=sorted(different_masks),
        vendor_default_max_delta=(sparse - ordinary).abs().max().item(),
        vendor_sha256=hashlib.sha256(Path(vendor.__file__).read_bytes()).hexdigest()), indent=2))


@torch.inference_mode()
def generate(directory, indexer_budget, indexed_oracle=False, ngram_vocab_base=61):
    torch.manual_seed(20261208)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    text = fixture_config(indexer_budget, ngram_vocab_base)
    config = vendor.Qwen4MoeTextConfig.from_dict(text)
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    model = vendor.Qwen4MoeForCausalLM(config).cpu().float().eval()
    for name, parameter in model.named_parameters():
        if name.endswith(("ple.conv1d.weight", "hc_norm.weight", "q_norm.weight", "k_norm.weight")):
            parameter.normal_(0, 0.02)
        parameter.copy_(parameter.to(torch.bfloat16))
    ids = torch.tensor([[19, 51, 37, 1, 19, 51, 68, 23]])
    carries = []
    def record_carry(_module, _inputs, output):
        carries.append(output[0].detach().contiguous())
    hooks = [layer.register_forward_hook(record_carry) for layer in model.model.layers]
    try:
        rows = model(ids, use_cache=False).logits[0]
    finally:
        for hook in hooks:
            hook.remove()
    cached = []
    cache = None
    for token in ids[0]:
        one = model(token.reshape(1, 1), cache=cache, use_cache=True)
        cached.append(one.logits[0, 0])
        cache = one.cache
    decoded = torch.stack(cached)
    torch.testing.assert_close(rows, decoded, rtol=2e-4, atol=2e-5)
    trace = torch.stack(carries)
    (directory / "oracle-carries.f32").write_bytes(trace.numpy().tobytes())
    if indexed_oracle:
        sparse_oracle(model, directory, text)
    export_weights(model, text, directory)
    (directory / "config.json").write_text(json.dumps(dict(model_type="qwen4_moe", architectures=["Qwen4MoeForConditionalGeneration"],
                                                        text_config=text), indent=2))
    (directory / "generation_config.json").write_text(json.dumps(dict(eos_token_id=1, bos_token_id=1)))
    write_tokenizer(directory)
    (directory / "oracle.json").write_text(json.dumps(dict(torch=torch.__version__, transformers=transformers.__version__,
            vendor_sha256=hashlib.sha256(Path(vendor.__file__).read_bytes()).hexdigest(), ids=ids[0].tolist(),
            arithmetic="FP32 CPU, BF16 checkpoint weights", carry_shape=list(trace.shape),
            prefill=rows.tolist(), decode=decoded.tolist(),
            prefix_decode_max_abs=(rows-decoded).abs().max().item())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--indexer-budget", type=int, choices=(64, 512), default=64,
                        help="512 admits the standard compile search panels; 64 preserves the original fixture")
    parser.add_argument("--indexed-oracle", action="store_true",
                        help="also save sparse vendor logits and a dense ablation beyond the 64-token budget")
    parser.add_argument("--ngram-vocab-base", type=int, default=61,
                        help="n-gram table size parameter; 61 is the original 272-row fixture, 4001 gives a multi-block table")
    args = parser.parse_args()
    dest = args.output.resolve()
    if dest.exists():
        parser.error(f"output already exists: {dest}")
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp) / "checkpoint"
        stage.mkdir()
        generate(stage, args.indexer_budget, args.indexed_oracle, args.ngram_vocab_base)
        stage.rename(dest)
