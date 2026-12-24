# Test data of `ertlm`

## `deepseek4.logits.bin`

llama.cpp's logits for the small random `deepseek4` model that
`tests/deepseek4.rs` builds, at every position of its `TOKENS`:
`u32 positions, u32 vocabulary`, then `positions x vocabulary` f32, little
endian (the format of `tools/llama_logits.cpp`).

To make it again (after changing the model in the test), with a llama.cpp
checkout built as `tools/llama_logits.cpp` describes:

```bash
ERTLM_DEEPSEEK4_GGUF=/tmp/dsv4.gguf cargo test -p ertlm --test deepseek4 write_model -- --ignored
llama_logits /tmp/dsv4.gguf 4 crates/ertlm/tests/data/deepseek4.logits.bin < /tmp/dsv4.gguf.ids
```

Made with llama.cpp at commit `6e57182` (2026-12-19). Two things about the
test model are there for llama.cpp's sake (see "Problems found in llama.cpp"
in `.docs/testing.md`): its indexer key size (64) differs from its head size
(32), because llama.cpp's cache constructor hangs when they are equal; and
the indexer has 16 heads, so that blocks rarely score exactly 0, where
llama.cpp and ErtLM break ties differently.

## `deepseek41.logits.bin`

The same for `tests/deepseek41.rs` (`ERTLM_DEEPSEEK41_GGUF`, `write_model`),
with the same llama.cpp commit. Its candidate blocks and Engram were checked
to matter: disabling either in ErtLM makes the test fail.

## `nemochonk-score.logits.bin` and `nemochonk-logit.logits.bin`

The CPU logits from llama.cpp commit `de66854b32405bd7a174e32a4b7f6782cc960ed9`
for the synthetic models in `tests/nemochonk.rs`. The two GGUFs exercise
score-space and logit-space routing bias, with a decay bound in the latter.
They include wide residuals, three-update Gated DeltaProduct, token-sparse
MQA, dense feed-forward and latent shortcut MoE. The crate compares every
position during prefill and checks split prefill, decoding and snapshots.

To regenerate both fixtures with the reference program:

```bash
reference_dir="$(mktemp -d)"
ERTLM_NEMOCHONK_REFERENCE="$reference_dir" cargo test -p ertlm --test nemochonk export_reference_inputs -- --ignored
for bias in score logit; do
  llama_logits "$reference_dir/$bias.gguf" 2 "crates/ertlm/tests/data/nemochonk-$bias.logits.bin" < "$reference_dir/ids"
done
```
