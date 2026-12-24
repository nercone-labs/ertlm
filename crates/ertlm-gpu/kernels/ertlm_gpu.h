// ErtLM's GPU kernels: one source for HIP (AMD) and CUDA (NVIDIA).
//
// This header is the C interface the Rust crate binds to. Every function
// returns 0 on success or an error code (see ertlm_gpu_error_string). Kernel
// launches are asynchronous on the context's stream; transfers to the host
// and ertlm_gpu_synchronize wait for them.

#ifndef ERTLM_GPU_H
#define ERTLM_GPU_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ErtlmGpu ErtlmGpu;

// Errors of ErtLM's own (the platform's error codes are passed through).
#define ERTLM_GPU_ERROR_UNSUPPORTED_TYPE 100000
#define ERTLM_GPU_ERROR_ARGUMENT 100001

// The gating of a mixture of experts' router (ertlm_gpu_moe_route).
#define ERTLM_GPU_GATING_SOFTMAX 0
#define ERTLM_GPU_GATING_SIGMOID 1
#define ERTLM_GPU_GATING_SQRT_SOFTPLUS 2

const char *ertlm_gpu_error_string(int code);
// "hip" or "cuda".
const char *ertlm_gpu_platform(void);

int ertlm_gpu_device_count(int *count);
int ertlm_gpu_device_name(int device, char *name, size_t length);
int ertlm_gpu_create(int device, ErtlmGpu **context);
void ertlm_gpu_destroy(ErtlmGpu *context);
int ertlm_gpu_memory(ErtlmGpu *context, size_t *free_bytes, size_t *total_bytes);

// Device memory. A free takes effect once the host has next waited for the
// main stream (a download, ertlm_gpu_synchronize), after the work queued
// before it.
int ertlm_gpu_alloc(ErtlmGpu *context, size_t bytes, void **pointer);
int ertlm_gpu_free(ErtlmGpu *context, void *pointer);
// Uploads are queued: the host data is first copied into the context's pinned
// staging memory, so `host` may be reused as soon as the call returns.
int ertlm_gpu_upload(ErtlmGpu *context, void *device, const void *host, size_t bytes);
int ertlm_gpu_download(ErtlmGpu *context, void *host, const void *device, size_t bytes);
// `count` (at most ERTLM_GPU_DOWNLOADS) downloads after everything queued,
// waiting for the GPU once.
#define ERTLM_GPU_DOWNLOADS 16
int ertlm_gpu_download_many(ErtlmGpu *context, int count, void *const *hosts, const void *const *devices,
                            const size_t *bytes);
int ertlm_gpu_copy(ErtlmGpu *context, void *destination, const void *source, size_t bytes);
int ertlm_gpu_zero(ErtlmGpu *context, void *device, size_t bytes);
int ertlm_gpu_synchronize(ErtlmGpu *context);
// Wait for the stream, then give back to the device the memory whose frees
// waited for it and the blocks kept for reuse (see ertlm_gpu_alloc).
int ertlm_gpu_release_pool(ErtlmGpu *context);

// Pinned (page-locked) host memory, which the GPU copies from directly.
int ertlm_gpu_host_alloc(ErtlmGpu *context, size_t bytes, void **pointer);
void ertlm_gpu_host_free(ErtlmGpu *context, void *pointer);
// Pin existing host memory (such as a read-only mapping of a file) so that
// the GPU copies from it directly; unregistering waits for the copies.
int ertlm_gpu_host_register(ErtlmGpu *context, void *pointer, size_t bytes);
int ertlm_gpu_host_unregister(ErtlmGpu *context, void *pointer);
// Wait for the copies alongside the main stream and the work queued on it.
int ertlm_gpu_synchronize_copies(ErtlmGpu *context);
typedef struct ErtlmPinnedTransfer {
    void *device;
    const void *pinned;
    size_t bytes;
} ErtlmPinnedTransfer;
// Copy the whole list on the side stream, waiting for `after` once and
// recording `done` after the last copy (either event may be NULL).
int ertlm_gpu_copy_pinned_batch(ErtlmGpu *context, const ErtlmPinnedTransfer *transfers, size_t count,
                               void *after, void *done);
// The main stream waits for `event` before the work queued after this call.
int ertlm_gpu_wait_event(ErtlmGpu *context, void *event);
// The host waits for `event`.
int ertlm_gpu_event_synchronize(ErtlmGpu *context, void *event);

// Events. A recorded event completes once the work queued before it on the
// main stream has run.
int ertlm_gpu_event_create(ErtlmGpu *context, void **event);
void ertlm_gpu_event_destroy(ErtlmGpu *context, void *event);
int ertlm_gpu_event_record(ErtlmGpu *context, void *event);
// Record `event` after the copies queued alongside the main stream so far
// (ertlm_gpu_upload_behind, ertlm_gpu_copy_pinned_batch).
int ertlm_gpu_event_record_behind(ErtlmGpu *context, void *event);
// *done = 1 if the event has completed (or was never recorded), else 0.
int ertlm_gpu_event_query(ErtlmGpu *context, void *event, int *done);
// Copy `bytes` from the host to `device` on a stream of its own, which does
// not wait for the main stream: it starts once `after` (if not NULL) has
// completed, and records `done` (if not NULL) when the copy is done. `host`
// may be reused when the call returns. For moving weights while the model
// runs: the caller orders the copy against the work that reads `device`.
int ertlm_gpu_upload_behind(ErtlmGpu *context, void *device, const void *host, size_t bytes, void *after,
                            void *done);

// Whether ertlm_gpu_matmul and ertlm_gpu_dequantize handle a ggml type id.
int ertlm_gpu_supports_type(int type);

// The block size of a supported type: elements per block and bytes per block.
int ertlm_gpu_type_layout(int type, int *elements, int *bytes);

// First maximum in each row, or UINT32_MAX if all scores are NaN/-inf.
// For groups > 1, partial holds rows * groups pairs of 32-bit values.
int ertlm_gpu_greedy(ErtlmGpu *context, const float *logits, int rows, int columns, int groups,
                     void *partial, uint32_t *ids);

// Decode `blocks` blocks of ggml type `type` to f32.
int ertlm_gpu_dequantize(ErtlmGpu *context, int type, const void *weights, size_t blocks, float *out);

// out[t * rows + r] = weights[r] . x[t * columns ..] for t < n. Each row of
// `weights` is `row_bytes` bytes of type `type`.
int ertlm_gpu_matmul(ErtlmGpu *context, int type, const void *weights, int rows, int columns, size_t row_bytes,
                     const float *x, int n, float *out);

// Dense Q8_0 weights arranged in tiles of sixteen rows. See ertlm_q8_tiles.cuh.
int ertlm_gpu_q8_tiles(ErtlmGpu *c, int count, const void *const *weights, const int *rows, float *const *out,
                       int columns, const float *x, int n);

// As above, with rows [0, first) at front and [first, rows) at back.
// With all rows at front, back is null. Optional scales are one float per
// row, either read back from a prior product of the same weights or saved
// on this pass. The caller owns both allocations for their full use.
// Unsupported shapes and insufficient scratch space leave *done zero
// and the output untouched. All other errors are reported normally.
int ertlm_gpu_split_matmul(ErtlmGpu *context, int type, const void *front, int first, const void *back, int rows,
                           int columns, size_t row_bytes, const float *x, int n, float *out,
                           const float *scales, float *save_scales, int *done);

// Several products of one input (at most 8, of one type and row size), in
// one launch when n is small: out[k][t * rows[k] + r] = weights[k][r] . x[t].
int ertlm_gpu_matmuls(ErtlmGpu *context, int type, int count, const void *const *weights, const int *rows,
                      float *const *out, int columns, size_t row_bytes, const float *x, int n);

// For n tokens, low = silu(down * x / streams) and weights = inject * x / streams.
// Both matrices use Q8_0. Leaves outputs untouched and sets *done to zero
// when this shape needs the regular matmuls and activations.
int ertlm_gpu_hyper_down_q8(ErtlmGpu *c, const float *x, int n, int columns, size_t row_bytes,
                            const void *down, int rank, float *low, const void *inject, int streams,
                            float *weights, int *done);

// For each of `rows` rows of `width`: out = x / sqrt(mean(x^2) + eps) * weight.
int ertlm_gpu_rms_norm(ErtlmGpu *context, const float *x, const float *weight, float eps, int rows, int width,
                       float *out);
// rows groups of `width` values, a row being `groups` groups: group g of a
// row is normalized with weight[g * width ..].
int ertlm_gpu_group_rms_norm(ErtlmGpu *context, const float *x, const float *weight, float eps, int rows, int width,
                             int groups, float *out);
int ertlm_gpu_add(ErtlmGpu *context, float *x, const float *y, size_t length);
// x = f(scale * x); f: 0 identity, 1 silu, 2 sigmoid.
int ertlm_gpu_activate(ErtlmGpu *context, float *x, size_t length, float scale, int f);
// x[r * width + i] *= s[r].
int ertlm_gpu_scale_rows(ErtlmGpu *context, float *x, const float *s, size_t rows, size_t width);
// Hyper-connections (see the Rust Backend::hyper_mix and hyper_combine).
int ertlm_gpu_hyper_mix(ErtlmGpu *context, const float *normed, const float *gate, int n, int streams, int width,
                        float *out);
int ertlm_gpu_hyper_combine(ErtlmGpu *context, float *residual, const float *block, const float *weights, int n,
                            int streams, int width);
// A hyper-connection's mix after its up product: out[t, h] =
// mean_s(normed[t, s, h] * sigmoid(gate[t, s, h])) with gate[t] = `up`
// (streams * width rows of `columns`, ggml type `type`) times x[t], without
// storing the gate. *done = 0 (nothing queued) where no kernel takes these
// arguments: the caller then makes the product and the mix itself.
int ertlm_gpu_hyper_up_mix(ErtlmGpu *context, int type, const void *up, int width, int columns, size_t row_bytes,
                           const float *x, int n, int streams, const float *normed, float *out, int *done);
// ertlm_gpu_hyper_combine, then out = the residual's rows of `width` (one
// per token and stream) RMS-normalized with their part of `norm`
// (streams * width values), in one pass.
int ertlm_gpu_hyper_combine_norm(ErtlmGpu *context, float *residual, const float *block, const float *weights, int n,
                                 int streams, int width, const float *norm, float eps, float *out);
// An n-gram embedding added to a hyper-connected residual (see the Rust
// Backend::ngram_mix). `history` holds (taps - 1) * dilation rows of
// streams * width; `gated` n rows and `inputs` (taps - 1) * dilation + n
// rows of scratch.
int ertlm_gpu_ngram_mix(ErtlmGpu *context, int n, int streams, int width, int taps, int dilation, float eps,
                        const float *key, const float *value, const float *key_norm, const float *query_norm,
                        const float *conv_norm, const float *conv, float *history, float *gated, float *inputs,
                        float *hidden);
// out[i] = x[rows[i]] and out[rows[i]] = y[i], for `count` rows of `width`.
int ertlm_gpu_gather_rows(ErtlmGpu *context, const float *x, const int *rows, int count, int width, float *out);
int ertlm_gpu_scatter_rows(ErtlmGpu *context, const float *y, const int *rows, int count, int width, float *out);
// out[t] = sum_s weights[t * k + s] * slots[t * k + s], s in order, skipping
// the slots of weight 0 (which may be unwritten); then, with `shared`,
// + weights[n * k + t] * slots[n * k + t]; then, with `host`, + the next row
// (slots[n * k + n + t], or slots[n * k + t] without `shared`).
int ertlm_gpu_moe_combine(ErtlmGpu *context, const float *slots, const float *weights, int shared, int host, int n,
                          int k, int width, float *out);
// As above, with n*k one-based 32-bit indices after the weights,
// then a packed array of host rows. A zero index selects the device slot.
int ertlm_gpu_moe_combine_rows(ErtlmGpu *context, const float *slots, const float *weights, int shared, int n,
                               int k, int width, float *out);
// One routed expert applied to up to ERTLM_GPU_EXPERT_TOKENS rows of an
// input: the expert's three matrices, and for each of its `count` tokens the
// input row and the output row.
#define ERTLM_GPU_EXPERT_TOKENS 8
typedef struct ErtlmGpuExpertJob {
    uint64_t gate;
    uint64_t up;
    uint64_t down;
    int32_t count;
    int32_t rows[ERTLM_GPU_EXPERT_TOKENS];
    int32_t targets[ERTLM_GPU_EXPERT_TOKENS];
    int32_t reserved;
} ErtlmGpuExpertJob;
// For each of `jobs` jobs (an array in device memory) and each of its tokens t:
// out[targets[t]] = down(swiglu(gate x[rows[t]], up x[rows[t]])). gate and up
// are `ff` rows of `hidden` values of type `gate_type`, down `hidden` rows of
// `ff` values of type `down_type`. `scratch` holds jobs * 8 * ff values;
// `max_count` is the largest count of a job. limit as ertlm_gpu_swiglu.
int ertlm_gpu_moe_experts(ErtlmGpu *context, int gate_type, int down_type, const ErtlmGpuExpertJob *jobs, int count,
                          int max_count, const float *x, int hidden, int ff, size_t gate_row_bytes,
                          size_t down_row_bytes, float limit, float *scratch, float *out);
// Whether the device has the matrix instructions the kernels for many
// tokens use (RDNA 4 or CUDA SM80 and up, after checking the compiled kernel).
int ertlm_gpu_matrix_cores(ErtlmGpu *context, int *available);
// Whether ertlm_gpu_moe_experts_tiled takes experts of these types here: on
// RDNA 4 any type it decodes, on CUDA devices of compute capability 8.0 or
// later Q8_0 (gate, up and down).
int ertlm_gpu_tiled_experts(ErtlmGpu *context, int gate_type, int down_type, int *available);
// As ertlm_gpu_moe_experts on matrix cores, for experts with many tokens:
// tokens sorted by expert, sorted token i reading x row rows[i] and writing
// out row targets[i]; `tiles` holds tile_count triples (expert, first sorted
// token, count of at most 64); `experts` three weight pointers per expert;
// x has x_rows rows; `scratch` one row of `ff` values per sorted token
// (scratch_rows). hidden and ff must be multiples of 32. Q8_0 experts run on
// the int8 matrix cores, with x and scratch quantized to 8 bits per 32
// values (as the CPU's products); other types with f16.
// `experts` holds expert_count experts; out has out_rows rows; with `live`
// (an int on the GPU, as ertlm_gpu_expert_lists makes) the first *live of
// the tile_count tiles run, else all of them. Tiles that name no such
// expert, hold no tokens or reach past the scratch_rows sorted tokens are
// skipped, rows past x_rows read as zeros and targets past out_rows are not
// written (the host does not see a list made on the GPU).
int ertlm_gpu_moe_experts_tiled(ErtlmGpu *context, int gate_type, int down_type, const uint64_t *experts,
                                int expert_count, const int *tiles, int tile_count, const int *live, const int *rows,
                                const int *targets, const float *x, int x_rows, int hidden, int ff,
                                size_t gate_row_bytes, size_t down_row_bytes, float limit, float *scratch,
                                int scratch_rows, float *out, int out_rows);
// Routes of n tokens from their router logits (n rows of `experts`, at most
// 1024) as the CPU's Routing::route: scores by `gating` (an
// ERTLM_GPU_GATING_ value), the top_k (at most 32 and `experts`) best by
// score plus bias[e] (NULL: none; ties to the lower expert, NaN last), their
// scores as weights, divided by their sum (with `normalize`: plus epsilon
// with has_epsilon, else at least 2^-14) and times `scale`. ids and weights
// get n rows of top_k, best first; with `shared`, weights[n * top_k + t]
// gets the sigmoid of shared_logits[t] (1 with shared_logits NULL), the
// layout ertlm_gpu_moe_combine reads.
int ertlm_gpu_moe_route(ErtlmGpu *context, const float *logits, int n, int experts, int top_k, int gating,
                        int normalize, float epsilon, int has_epsilon, float scale, const float *bias,
                        const float *shared_logits, int shared, int *ids, float *weights);
// The n * k slots of ids (n rows of k experts below `experts`, at most 1024)
// sorted by expert for ertlm_gpu_moe_experts_tiled: sorted slot p reads
// token rows[p] (its row of ids) and writes targets[p] (the slot); `tiles`
// gets the experts' tiles (expert, first sorted slot, count of at most 64)
// in order of expert, and *live their number. max_tiles must be at least
// ertlm_gpu_expert_lists_max(n * k, experts). The slots of one expert are in
// no particular order. Slots naming no expert are left out.
int ertlm_gpu_expert_lists(ErtlmGpu *context, const int *ids, int n, int k, int experts, int max_tiles, int *rows,
                           int *targets, int *tiles, int *live);
// The most tiles ertlm_gpu_expert_lists can make of `items` slots.
int ertlm_gpu_expert_lists_max(int items, int experts);
// gate = silu(gate) * up; with limit > 0, silu(min(gate, limit)) * clamp(up, -limit, limit).
int ertlm_gpu_swiglu(ErtlmGpu *context, float *gate, const float *up, size_t length, float limit);
// out[t] = sum_s w[t, s] * x[t, s] (rows of `width`).
int ertlm_gpu_stream_mix(ErtlmGpu *context, const float *x, const float *w, int n, int streams, int width, float *out);
// out[t, d] = post[t, d] * block[t] + sum_s comb[t, d, s] * x[t, s].
int ertlm_gpu_stream_post(ErtlmGpu *context, const float *block, const float *x, const float *post, const float *comb,
                          int n, int streams, int width, float *out);
// dst[t * dst_row + dst_at + k] = src[t * src_row + src_at + k] for t < n, k < width.
int ertlm_gpu_copy_columns(ErtlmGpu *context, const float *src, size_t src_row, size_t src_at, float *dst,
                           size_t dst_row, size_t dst_at, int n, int width);

// Head h of token t is the `width` values at x[t * row + h * stride + offset]:
// normalize it (norm 0: no, 1: x / rms(x), 2: also times weight[width]), then
// rotate rope_pairs pairs from rope_offset (pairs i, i + rope_pairs, or 2i,
// 2i + 1 when interleaved) for position start + t with
// inverse_frequencies[rope_pairs] and scale the rotated values by magnitude
// (positive; YaRN's attention factor, else 1), or undo both when inverse.
int ertlm_gpu_heads(ErtlmGpu *context, float *x, int n, int heads, int row, int stride, int offset, int width, int norm,
                    const float *weight, float eps, const float *inverse_frequencies, int rope_pairs, int rope_offset,
                    int interleaved, float magnitude, int inverse, int start);

// Paged key/value caches. A cache of `width` values per position (key/value
// heads times head size) is a table of pages: `pages` is an array in device
// memory of pointers the GPU can read and write (device memory or pinned
// host memory), page i holding positions i * ERTLM_GPU_KV_PAGE ..
// + ERTLM_GPU_KV_PAGE. Pointers must be 16-byte aligned.
#define ERTLM_GPU_KV_PAGE 256
// Keys and values as f16.
#define ERTLM_GPU_KV_F16 0
// Keys and values as int8 with an f16 scale per 32 values (ggml's Q8_0);
// width must be a multiple of 32.
#define ERTLM_GPU_KV_Q8 1
// Bytes of one page, or 0 for an unsupported type or width.
size_t ertlm_gpu_kv_page_bytes(int kv_type, int width);
// Store n rows of keys and values (f32, `width` each) at positions
// start .. start + n, whose pages must be in the table.
int ertlm_gpu_kv_write(ErtlmGpu *context, int kv_type, int width, const uint64_t *pages, int start, int n,
                       const float *keys, const float *values);
// Copy `bytes` (a multiple of 16, both pointers 16-byte aligned) between
// any memory the GPU can access, device or pinned host, by a kernel.
int ertlm_gpu_copy_any(ErtlmGpu *context, void *destination, const void *source, size_t bytes);

// Causal attention with an output gate over a paged cache that holds
// positions 0 .. start + n. query_gate holds per token and head the query then
// the gate (2 * head_dim). out[t, h] = softmax(q K / sqrt(d)) V * sigmoid(gate).
// head_dim is 8, 16, 32, 64, 80, 96, 128, 192, 256 or 512.
// With `counts` (n values) and `blocks` (n lists of `blocks_width` block
// numbers, ascending), token t at position p attends only to the counts[t]
// blocks of `block` positions in its list (all complete: below
// (p + 1) / block) and to its own incomplete block, (p + 1) / block * block
// ..= p.
int ertlm_gpu_paged_attention(ErtlmGpu *context, const float *query_gate, int kv_type, const uint64_t *pages, int n,
                              int start, int heads, int kv_heads, int head_dim, const int *counts, const int *blocks,
                              int blocks_width, int block, float *out);

// Block-sparse attention's choice of blocks (Qwen4's QSA). Block keys are
// `dim` f32 values in pages of ERTLM_GPU_INDEX_PAGE keys (a table of
// pointers, as for key/value caches).
#define ERTLM_GPU_INDEX_PAGE 1024
// The keys of blocks first_block .. first_block + count: the mean of the raw
// keys of the block's `block` positions (`raw` holds rows of dim values,
// row i for position raw_from + i), RMS-normalized with `norm` and rotated
// to the block's first position (rope as ertlm_gpu_heads).
int ertlm_gpu_index_blocks(ErtlmGpu *context, const float *raw, int raw_from, int first_block, int count, int dim,
                           int block, const float *norm, float eps, const float *inverse_frequencies, int rope_pairs,
                           int rope_offset, int interleaved, float magnitude, const uint64_t *pages);
// For n tokens (token t at position start + t, whose `heads` queries of
// `dim` values are normalized and rotated): score each visible complete
// block (b < (start + t + 1) / block) as sum_h relu(q_h . key_b) / sqrt(dim)
// and keep the `top` best, ties going to the earlier block; a token with no
// more than `top` visible blocks keeps them all. `selection` receives n
// counts, then n lists of `top` block numbers in ascending order (as
// ertlm_gpu_paged_attention reads them). With more than 64 heads,
// heads * dim * 16 bytes must be at most 48 KiB.
int ertlm_gpu_index_select(ErtlmGpu *context, const float *queries, int n, int start, int heads, int dim, int block,
                           int top, const uint64_t *pages, int *selection);

// One Gated DeltaNet step over n tokens (see the Rust Backend::delta_net).
// `history` holds conv_kernel - 1 rows of channels (time-major) and is
// updated; `state` holds value_heads * key_dim * value_dim and is updated;
// `scratch` holds n * channels values. gate: 0 = silu, 1 = sigmoid.
int ertlm_gpu_delta_net(ErtlmGpu *context, int n, int key_heads, int value_heads, int key_dim, int value_dim,
                        int conv_kernel, float eps, int gate, const float *qkv, const float *z, const float *alpha,
                        const float *beta, const float *conv, const float *a, const float *dt_bias,
                        const float *norm, float *history, float *state, float *scratch, float *out);

// Also save the history and state after one step of a two-token pass.
// Both optional buffers must be present together and have the same extents
// as the history and state, respectively.
int ertlm_gpu_delta_net_checkpoint(ErtlmGpu *c, int n, int key_heads, int value_heads, int key_dim, int value_dim,
                        int conv_kernel, float eps, int gate, const float *qkv, const float *z, const float *alpha,
                        const float *beta, const float *conv, const float *a, const float *dt_bias, const float *norm,
                        float *history, float *state, float *scratch, float *out,
                        float *first_history, float *first_state);

#ifdef __cplusplus
}
#endif

#endif
