// Reference logits from llama.cpp, for checking ErtLM's numbers.
//
// Runs the given token ids through a GGUF model with libllama (CPU only) and
// writes, for every position, the logits that predict the next token:
//
//   u32 positions, u32 vocabulary, then positions x vocabulary f32 (little endian)
//
// Build against a llama.cpp checkout (built with cmake into build/):
//
//   clang++ -O2 -std=c++17 -Wno-deprecated-declarations tools/llama_logits.cpp \
//     -I LLAMA/include -I LLAMA/ggml/include -L LLAMA/build/bin -lllama -lggml -lggml-base \
//     -Wl,-rpath,LLAMA/build/bin -o llama_logits
//
// Usage: llama_logits MODEL.gguf THREADS OUT.bin < ids.txt   (ids separated by whitespace)

#include <cstdint>
#include <cstdio>
#include <iostream>
#include <vector>

#include "llama.h"

int main(int argc, char ** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: %s MODEL.gguf THREADS OUT.bin < ids.txt\n", argv[0]);
        return 2;
    }
    std::vector<llama_token> ids;
    for (long id; std::cin >> id;) {
        ids.push_back(static_cast<llama_token>(id));
    }
    if (ids.empty()) {
        std::fprintf(stderr, "no token ids on standard input\n");
        return 2;
    }
    llama_backend_init();
    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], model_params);
    if (model == nullptr) {
        std::fprintf(stderr, "cannot load %s\n", argv[1]);
        return 1;
    }
    llama_context_params context_params = llama_context_default_params();
    context_params.n_ctx = static_cast<uint32_t>(ids.size() + 16);
    context_params.n_batch = static_cast<uint32_t>(ids.size());
    context_params.n_ubatch = static_cast<uint32_t>(ids.size());
    context_params.n_threads = std::atoi(argv[2]);
    context_params.n_threads_batch = context_params.n_threads;
    llama_context * context = llama_init_from_model(model, context_params);
    if (context == nullptr) {
        std::fprintf(stderr, "cannot create a context\n");
        return 1;
    }
    llama_batch batch = llama_batch_init(static_cast<int32_t>(ids.size()), 0, 1);
    for (size_t i = 0; i < ids.size(); ++i) {
        batch.token[i] = ids[i];
        batch.pos[i] = static_cast<llama_pos>(i);
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = 1;
    }
    batch.n_tokens = static_cast<int32_t>(ids.size());
    if (llama_decode(context, batch) != 0) {
        std::fprintf(stderr, "decode failed\n");
        return 1;
    }
    const uint32_t positions = static_cast<uint32_t>(ids.size());
    const uint32_t vocabulary = static_cast<uint32_t>(llama_vocab_n_tokens(llama_model_get_vocab(model)));
    std::FILE * out = std::fopen(argv[3], "wb");
    if (out == nullptr) {
        std::fprintf(stderr, "cannot write %s\n", argv[3]);
        return 1;
    }
    std::fwrite(&positions, 4, 1, out);
    std::fwrite(&vocabulary, 4, 1, out);
    for (uint32_t i = 0; i < positions; ++i) {
        std::fwrite(llama_get_logits_ith(context, static_cast<int32_t>(i)), 4, vocabulary, out);
    }
    std::fclose(out);
    llama_batch_free(batch);
    llama_free(context);
    llama_model_free(model);
    return 0;
}
