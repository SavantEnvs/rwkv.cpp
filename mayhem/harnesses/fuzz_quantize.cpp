// Fuzzes rwkv_quantize_model_file (rwkv_quantize.inc), the same code the
// extras/quantize CLI runs: a separate two-pass header/tensor scan of the input model,
// fp16->fp32 conversion and ggml quantizers. The first byte selects the target format.
#include "rwkv.h"
#include "fuzz_tmpfile.h"

static const char * const kFormats[] = { "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0" };

extern "C" int LLVMFuzzerTestOneInput(const uint8_t * data, size_t size) {
    if (size < 1) return 0;
    rwkv_set_print_errors(NULL, false);
    const char * format = kFormats[data[0] % (sizeof(kFormats) / sizeof(kFormats[0]))];

    std::string in = fuzz_write_tmp("qin", data + 1, size - 1);
    if (in.empty()) return 0;
    std::string out = fuzz_tmp_template("qout");
    int fd = mkstemp(&out[0]);
    if (fd < 0) { unlink(in.c_str()); return 0; }
    close(fd);

    rwkv_quantize_model_file(in.c_str(), out.c_str(), format);

    unlink(in.c_str());
    unlink(out.c_str());
    return 0;
}
