// Fuzzes the model file loader and evaluation: rwkv_init_from_file parses the
// ggml-style model file (rwkv_file_format.inc / rwkv_model_loading.inc), builds the
// compute graph for the detected architecture (v4/5.1/5.2/6/7), and the eval calls
// run the CPU ggml ops including the quantized matmuls (Q4/Q5/Q8).
#include "rwkv.h"
#include "fuzz_tmpfile.h"
#include <vector>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t * data, size_t size) {
    // Process-global setting; set to the same value every input (no state carried across).
    rwkv_set_print_errors(NULL, false);

    std::string path = fuzz_write_tmp("model", data, size);
    if (path.empty()) return 0;

    struct rwkv_context * ctx = rwkv_init_from_file(path.c_str(), 1, 0);
    unlink(path.c_str());
    if (!ctx) return 0;

    const size_t state_len = rwkv_get_state_len(ctx);
    const size_t logits_len = rwkv_get_logits_len(ctx);
    const size_t n_vocab = rwkv_get_n_vocab(ctx);
    // Buffer sizes come from the model header; the caller owns these buffers (rwkv.h),
    // so cap what this harness allocates rather than OOM the fuzzer on its own malloc.
    if (n_vocab > 0 && state_len > 0 && state_len < (1u << 24) && logits_len < (1u << 24)) {
        std::vector<float> state(state_len), logits(logits_len);
        rwkv_init_state(ctx, state.data());
        // Tokens must be < n_vocab (rwkv.h contract).
        uint32_t tokens[3] = { 0, (uint32_t) (size % n_vocab), (uint32_t) (n_vocab - 1) };
        rwkv_eval(ctx, tokens[1], state.data(), state.data(), logits.data());
        rwkv_eval_sequence(ctx, tokens, 3, state.data(), state.data(), logits.data());
        rwkv_eval_sequence_in_chunks(ctx, tokens, 3, 2, state.data(), state.data(), NULL);
    }
    rwkv_free(ctx);
    return 0;
}
