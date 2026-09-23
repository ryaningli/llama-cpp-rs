#include "llama.cpp/include/llama.h"
#include "llama.cpp/ggml/include/gguf.h"

// Intermediate-layer hidden states extraction (LatentGate routing).
// The C wrappers live in llama.cpp src/llama-context.cpp and are declared only
// in the internal header src/llama-context.h — llama.h does not expose them,
// so we re-declare here for bindgen. `llama_get_embeddings_layer_inp` returns
// the per-token representation matrix of layer `lid` ([n_outputs x n_embd],
// row-major); callers must mean-pool it themselves.
#ifdef __cplusplus
extern "C" {
#endif
LLAMA_API void llama_set_embeddings_layer_inp(struct llama_context * ctx, uint32_t lid, bool value);
LLAMA_API float * llama_get_embeddings_layer_inp(struct llama_context * ctx, uint32_t lid);
#ifdef __cplusplus
}
#endif

#ifdef LLAMA_RS_BUILD_COMMON
#include "wrapper_common.h"
#endif
