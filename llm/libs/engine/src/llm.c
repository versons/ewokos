/*
 * llm.c - generic GGUF dense-transformer inference engine on libkuda.
 * Lineage of qwen_llm / llama_llm, unified: every dimension is read from
 * GGUF metadata and an architecture table selects the graph variant:
 *
 *   arch      rope        extras
 *   llama     interleaved llama3 freq scaling when rope_freqs.weight exists
 *   mistral   interleaved sliding window caps the KV cache
 *   qwen2     neox        q/k/v bias
 *   qwen3     neox        per-head Q/K RMSNorm
 *   gemma     neox        (1+w) norms, embd*sqrt(E), final logit softcap
 *   gemma2    neox        gemma + post norms + attention logit softcap
 *   phi3      neox        fused attn_qkv and ffn gate_up projections
 *
 * Decode graph per token:
 *   emb row [*sqrt(E)] -> [rmsnorm -> q/k/v gemv [+bias] [-> QK-norm]
 *   -> rope(pos) -> attention_decode_gqa[_sc](plen=pos+1) -> o gemv
 *   [-> post norm] -> residual -> rmsnorm -> gate/up gemv -> silu -> mul
 *   -> down gemv [-> post norm] -> residual] x L -> rmsnorm
 *   -> lm_head gemv (output.weight or tied token_embd) -> [final softcap].
 *
 * Quantized weights stay in ggml Q4_K/Q6_K blocks on device; GEMV
 * dequantizes on the fly.  fp32 KV cache [L, ctx, n_head_kv, head_dim].
 */
#include <llm.h>
#include <kuda.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <inttypes.h>
#include <time.h>

#define CHECK(call) do { \
    CUresult _r = (call); \
    if (_r != KUDA_SUCCESS) { \
        const char *_s = NULL; \
        kuGetErrorString(_r, &_s); \
        printf("llm: %s:%d: %s -> %s\n", __FILE__, __LINE__, #call, \
               _s ? _s : "?"); \
        exit(1); \
    } \
} while (0)

/* End-to-end integration seam: when the host build sets LLM_KUBLAS, route the
 * FP32 projection GEMVs through libkublas (cuBLAS-compatible thin shell over
 * the same gemm_ex kernel) instead of the dedicated gemv kernel, proving the
 * library path is live inside the real engine.  Guarded by LLM_HOST so the
 * EwokOS/target build never references libkublas (it is not linked there), and
 * every failure falls back to the direct kernel launch so behavior is never
 * worse than the default path. */
#ifdef LLM_HOST
#include <cublas_v2.h>
static cublasHandle_t g_cublas;
static int use_kublas;
#endif

/* ---------------- architecture dispatch ---------------- */

enum { ROPE_PAIR = 0, ROPE_NEOX = 1 };

typedef struct {
    const char *arch;
    int rope;
    int qk_norm;
    int qkv_bias;
    int fused_qkv;
    int fused_gate_up;
    int norm_plus_one;
    int embd_scale;
    int post_norms;
    int softcaps;          /* read final/attn logit softcap KVs */
    int chat;
    const char *eos_marks[4];   /* end-token strings resolved via the vocab */
} arch_def;

static const arch_def archs[] = {
    { "llama",   ROPE_PAIR, 0, 0, 0, 0, 0, 0, 0, 0, TOK_CHAT_LLAMA3,
      { "<|eot_id|>", "<|end_of_text|>", NULL } },
    { "mistral", ROPE_PAIR, 0, 0, 0, 0, 0, 0, 0, 0, TOK_CHAT_MISTRAL,
      { "</s>", NULL, NULL } },
    { "qwen2",   ROPE_NEOX, 0, 1, 0, 0, 0, 0, 0, 0, TOK_CHAT_CHATML,
      { "<|im_end|>", "<|endoftext|>", NULL } },
    { "qwen3",   ROPE_NEOX, 1, 0, 0, 0, 0, 0, 0, 0, TOK_CHAT_CHATML,
      { "<|im_end|>", "<|endoftext|>", NULL } },
    { "gemma",   ROPE_NEOX, 0, 0, 0, 0, 1, 1, 0, 1, TOK_CHAT_GEMMA,
      { "<eos>", "<end_of_turn>", NULL } },
    { "gemma2",  ROPE_NEOX, 0, 0, 0, 0, 1, 1, 1, 1, TOK_CHAT_GEMMA,
      { "<eos>", "<end_of_turn>", NULL } },
    { "gemma4",  ROPE_NEOX, 1, 0, 0, 0, 0, 1, 0, 1, TOK_CHAT_GEMMA4,
      { "<eos>", "<turn|>", "<|tool_response>", NULL } },
    { "phi3",    ROPE_NEOX, 0, 0, 1, 1, 0, 0, 0, 0, TOK_CHAT_PHI3,
      { "<|end|>", "<|endoftext|>", NULL } },
};

/* ---------------- engine state ---------------- */

typedef struct {
    const gguf_tensor_info *ti;
    CUdeviceptr ptr;
    int row0;        /* first row inside a fused tensor (reference path) */
    uint8_t *host;   /* lazy host copy for the double reference */
} weight;

struct llm_engine {
    gguf_context *gguf;
    const arch_def *ad;
    llm_cfg cfg;
    int ctx_max;
    float att_scale;
    float final_softcap, attn_softcap;
    int sliding_window;
    int has_rope_freqs;
    int chat_style;
    tok *tok;
    int32_t eos_ids[8];
    int n_eos;
};

static struct llm_engine E;
static int e_loaded;

static gguf_context *gguf;
static llm_cfg *cfg;
static const arch_def *ad;

static int ctx_max;
static float att_scale;

static weight w_emb, w_out_norm, w_output, w_rope_freqs;
static weight *w_attn_norm, *w_q, *w_k, *w_v, *w_o, *w_qkv,
              *w_qb, *w_kb, *w_vb, *w_q_norm, *w_k_norm,
              *w_ffn_norm, *w_gate, *w_up, *w_down, *w_gate_up,
              *w_attn_post_norm, *w_ffn_post_norm;
static weight w_ple_emb, w_ple_proj, w_ple_norm;
static weight *w_inp_gate, *w_proj, *w_ple_post_norm, *w_layer_scale;
typedef struct {
    int swa, hd, kv_source;
    float rope_base;
} g4_layer;
static g4_layer g4_layers[64];
static int g4_ple, g4_producer;
static CUdeviceptr g4ple, g4u, d_ple_scale, d_ones4;
static CUdeviceptr d_emb_src, d_ple_src;
static int q4_packed, q6_packed;

/* ---------------- config ---------------- */

static int cfg_read(void)
{
    char key[96];
    uint64_t v;
    float f;
#define KEY(suf) (snprintf(key, sizeof(key), "%s.%s", ad->arch, suf), key)
#define CFG_U(suf, field, def) do { \
        if (gguf_u64(gguf, KEY(suf), &v)) cfg->field = (int)v; \
        else if ((def) >= 0) cfg->field = (def); \
        else { printf("llm: missing %s\n", key); return 0; } \
    } while (0)
    CFG_U("block_count", n_layers, -1);
    CFG_U("embedding_length", n_embd, -1);
    CFG_U("feed_forward_length", n_ff, -1);
    CFG_U("attention.head_count", n_head, -1);
    CFG_U("attention.head_count_kv", n_head_kv, cfg->n_head);
    CFG_U("attention.key_length", head_dim, cfg->n_embd / cfg->n_head);
    CFG_U("context_length", ctx_len, -1);
#undef CFG_U
    if (gguf_u64(gguf, KEY("attention.value_length"), &v) &&
        (int)v != cfg->head_dim) {
        printf("llm: value_length != key_length unsupported\n");
        return 0;
    }
    cfg->rope_theta = 10000.0f;
    if (gguf_f32(gguf, KEY("rope.freq_base"), &f))
        cfg->rope_theta = f;
    cfg->rms_eps = 1e-6f;
    if (gguf_f32(gguf, KEY("attention.layer_norm_rms_epsilon"), &f))
        cfg->rms_eps = f;
    const gguf_kv *toks = gguf_kv_find(gguf, "tokenizer.ggml.tokens");
    cfg->n_vocab = toks && toks->type == GGUF_TYPE_ARRAY ?
                  (int)toks->v.arr.count : 0;
    if (cfg->n_vocab == 0) {
        const gguf_tensor_info *ti = gguf_tensor_find(gguf, "token_embd.weight");
        if (ti && ti->n_dims == 2)
            cfg->n_vocab = (int)ti->dims[1];
    }
    E.final_softcap = E.attn_softcap = 0;
    if (ad->softcaps) {
        if (gguf_f32(gguf, KEY("final_logit_softcapping"), &f))
            E.final_softcap = f;
        if (gguf_f32(gguf, KEY("attn_logit_softcapping"), &f))
            E.attn_softcap = f;
    }
    E.sliding_window = 0;
    if (gguf_u64(gguf, KEY("attention.sliding_window"), &v) && v > 0)
        E.sliding_window = (int)v;
    /* Gemma-2 scales attention by 1/sqrt(query_pre_attn_scalar), not hd */
    float qpas = 0;
    if (!gguf_f32(gguf, KEY("attention.query_pre_attn_scalar"), &f) &&
        !gguf_f32(gguf, KEY("query_pre_attn_scalar"), &f))
        f = 0;
    qpas = f;
    att_scale = 1.0f / sqrtf(qpas > 0 ? qpas : (float)cfg->head_dim);
    const char *rsc = gguf_str(gguf, KEY("rope.scaling.type"));
    E.has_rope_freqs = gguf_tensor_find(gguf, "rope_freqs.weight") != NULL;
    if (rsc && strcmp(rsc, "none") != 0 && !E.has_rope_freqs) {
        printf("llm: rope scaling '%s' unsupported (need rope_freqs.weight)\n",
               rsc);
        return 0;
    }
    if (cfg->n_layers <= 0 || cfg->n_embd <= 0 || cfg->n_head_kv <= 0 ||
        cfg->n_head % cfg->n_head_kv != 0 || cfg->n_vocab <= 0 ||
        cfg->n_embd % 256 != 0 || cfg->n_ff % 256 != 0 ||
        (cfg->n_head * cfg->head_dim) % 256 != 0) {
        printf("llm: unsupported config (dims must be multiples of 256 "
               "for quantized GEMV)\n");
        return 0;
    }
    return 1;
#undef KEY
}

static int is_g4(void)
{
    return strcmp(ad->arch, "gemma4") == 0;
}

static int g4_config(void)
{
    if (!is_g4())
        return 1;
    uint64_t v;
    float f;
    g4_ple = 0;
    if (gguf_u64(gguf, "gemma4.embedding_length_per_layer_input", &v))
        g4_ple = (int)v;
    int shared = 0;
    if (gguf_u64(gguf, "gemma4.attention.shared_kv_layers", &v))
        shared = (int)v;
    g4_producer = cfg->n_layers - shared;
    int swa_hd = cfg->head_dim / 2;
    if (gguf_u64(gguf, "gemma4.attention.key_length_swa", &v))
        swa_hd = (int)v;
    float swa_base = 10000.0f;
    if (gguf_f32(gguf, "gemma4.rope.freq_base_swa", &f))
        swa_base = f;
    const gguf_kv *pat = gguf_kv_find(gguf, "gemma4.attention.sliding_window_pattern");
    const uint8_t *pb = pat && pat->type == GGUF_TYPE_ARRAY &&
                        pat->v.arr.elem_type == GGUF_TYPE_BOOL &&
                        pat->v.arr.count == (uint64_t)cfg->n_layers ?
                        (const uint8_t *)pat->v.arr.data : NULL;
    if (g4_ple <= 0 || g4_producer < 2 || swa_hd <= 0)
        return 0;
    for (int l = 0; l < cfg->n_layers; l++) {
        int swa = pb ? pb[l] != 0 : (l % 6) != 5;
        g4_layers[l].swa = swa;
        g4_layers[l].hd = swa ? swa_hd : cfg->head_dim;
        g4_layers[l].rope_base = swa ? swa_base : cfg->rope_theta;
        g4_layers[l].kv_source = l < g4_producer ? l :
                                 swa ? g4_producer - 2 : g4_producer - 1;
        if (g4_layers[l].kv_source < 0 ||
            g4_layers[l].kv_source >= g4_producer)
            return 0;
    }
    return 1;
}

/* ---------------- weight binding ---------------- */

static int weight_bind(weight *w, const char *name, int optional)
{
    w->ti = gguf_tensor_find(gguf, name);
    w->host = NULL;
    w->row0 = 0;
    w->ptr = 0;
    if (!w->ti) {
        if (!optional)
            printf("llm: missing tensor %s\n", name);
        return optional;
    }
    uint32_t t = w->ti->type;
    if (t != GGML_TYPE_F32 && t != GGML_TYPE_BF16 &&
        t != GGML_TYPE_Q4_K && t != GGML_TYPE_Q5_K && t != GGML_TYPE_Q6_K) {
        printf("llm: tensor %s: unsupported type %s\n", name, ggml_type_name(t));
        return 0;
    }
    return 1;
}

static size_t row_bytes(const weight *w, int K)
{
    if (w->ti->type == GGML_TYPE_F32 || w->ti->type == GGML_TYPE_BF16)
        return (size_t)K * 4;
    return (size_t)(K / 256) * ggml_type_size(w->ti->type);
}

static int weights_bind4(void);

static int weights_bind(void)
{
    if (is_g4())
        return weights_bind4();
    char name[64];
    if (!weight_bind(&w_emb, "token_embd.weight", 0) ||
        !weight_bind(&w_out_norm, "output_norm.weight", 0))
        return 0;
    weight_bind(&w_output, "output.weight", 1);
    if (E.has_rope_freqs && !weight_bind(&w_rope_freqs, "rope_freqs.weight", 0))
        return 0;
    int L = cfg->n_layers;
#define ALLOC(arr) arr = calloc((size_t)L, sizeof(weight))
    ALLOC(w_attn_norm); ALLOC(w_q); ALLOC(w_k); ALLOC(w_v); ALLOC(w_o);
    ALLOC(w_qkv); ALLOC(w_qb); ALLOC(w_kb); ALLOC(w_vb);
    ALLOC(w_q_norm); ALLOC(w_k_norm);
    ALLOC(w_ffn_norm); ALLOC(w_gate); ALLOC(w_up); ALLOC(w_down);
    ALLOC(w_gate_up); ALLOC(w_attn_post_norm); ALLOC(w_ffn_post_norm);
    /* gemma4-only slots stay unbound (ti NULL) on other architectures, but
     * weights_upload walks every slot: allocate so the walk stays valid. */
    ALLOC(w_inp_gate); ALLOC(w_proj); ALLOC(w_ple_post_norm); ALLOC(w_layer_scale);
#undef ALLOC
    for (int l = 0; l < L; l++) {
#define BIND(arr, suf, opt) do { \
        snprintf(name, sizeof(name), "blk.%d.%s", l, suf); \
        if (!weight_bind(&arr[l], name, opt)) return 0; \
    } while (0)
        BIND(w_attn_norm, "attn_norm.weight", 0);
        if (ad->fused_qkv) {
            BIND(w_qkv, "attn_qkv.weight", 0);
            /* q/k/v are row slices of the fused tensor */
            w_q[l].ti = w_k[l].ti = w_v[l].ti = w_qkv[l].ti;
        } else {
            BIND(w_q, "attn_q.weight", 0);
            BIND(w_k, "attn_k.weight", 0);
            BIND(w_v, "attn_v.weight", 0);
        }
        BIND(w_o, "attn_output.weight", 0);
        if (ad->qkv_bias) {
            BIND(w_qb, "attn_q.bias", 0);
            BIND(w_kb, "attn_k.bias", 0);
            BIND(w_vb, "attn_v.bias", 0);
        }
        if (ad->qk_norm) {
            BIND(w_q_norm, "attn_q_norm.weight", 0);
            BIND(w_k_norm, "attn_k_norm.weight", 0);
        }
        BIND(w_ffn_norm, "ffn_norm.weight", 0);
        if (ad->fused_gate_up) {
            BIND(w_gate_up, "ffn_up.weight", 0);
            w_gate[l].ti = w_up[l].ti = w_gate_up[l].ti;
        } else {
            BIND(w_gate, "ffn_gate.weight", 0);
            BIND(w_up, "ffn_up.weight", 0);
        }
        BIND(w_down, "ffn_down.weight", 0);
        if (ad->post_norms) {
            BIND(w_attn_post_norm, "attn_post_norm.weight", 0);
            BIND(w_ffn_post_norm, "ffn_post_norm.weight", 0);
        }
#undef BIND
    }
    /* fused slice row offsets (device ptrs set after upload) */
    int QD = cfg->n_head * cfg->head_dim, KD = cfg->n_head_kv * cfg->head_dim;
    for (int l = 0; l < L; l++) {
        if (ad->fused_qkv) {
            w_k[l].row0 = QD;
            w_v[l].row0 = QD + KD;
        }
        if (ad->fused_gate_up)
            w_up[l].row0 = cfg->n_ff;
    }
    return 1;
}

static int weights_bind4(void)
{
    char name[64];
    if (!weight_bind(&w_emb, "token_embd.weight", 0) ||
        !weight_bind(&w_out_norm, "output_norm.weight", 0) ||
        !weight_bind(&w_ple_emb, "per_layer_token_embd.weight", 0) ||
        !weight_bind(&w_ple_proj, "per_layer_model_proj.weight", 0) ||
        !weight_bind(&w_ple_norm, "per_layer_proj_norm.weight", 0))
        return 0;
    weight_bind(&w_output, "output.weight", 1);
    if (!weight_bind(&w_rope_freqs, "rope_freqs.weight", 0))
        return 0;
    int L = cfg->n_layers;
#define ALLOC(arr) arr = calloc((size_t)L, sizeof(weight))
    ALLOC(w_attn_norm); ALLOC(w_q); ALLOC(w_k); ALLOC(w_v); ALLOC(w_o);
    ALLOC(w_qkv); ALLOC(w_qb); ALLOC(w_kb); ALLOC(w_vb);
    ALLOC(w_q_norm); ALLOC(w_k_norm);
    ALLOC(w_ffn_norm); ALLOC(w_gate); ALLOC(w_up); ALLOC(w_down);
    ALLOC(w_gate_up); ALLOC(w_attn_post_norm); ALLOC(w_ffn_post_norm);
    ALLOC(w_inp_gate); ALLOC(w_proj); ALLOC(w_ple_post_norm); ALLOC(w_layer_scale);
#undef ALLOC
    if (!w_attn_norm || !w_q || !w_k || !w_v || !w_o || !w_qkv ||
        !w_qb || !w_kb || !w_vb || !w_q_norm || !w_k_norm ||
        !w_ffn_norm || !w_gate || !w_up || !w_down || !w_gate_up ||
        !w_attn_post_norm || !w_ffn_post_norm || !w_inp_gate || !w_proj ||
        !w_ple_post_norm || !w_layer_scale)
        return 0;
    for (int l = 0; l < L; l++) {
#define BIND(arr, suf, opt) do { \
        snprintf(name, sizeof(name), "blk.%d.%s", l, suf); \
        if (!weight_bind(&arr[l], name, opt)) return 0; \
    } while (0)
        BIND(w_attn_norm, "attn_norm.weight", 0);
        BIND(w_q, "attn_q.weight", 0);
        BIND(w_q_norm, "attn_q_norm.weight", 0);
        BIND(w_o, "attn_output.weight", 0);
        if (l < g4_producer) {
            BIND(w_k, "attn_k.weight", 0);
            BIND(w_k_norm, "attn_k_norm.weight", 0);
            BIND(w_v, "attn_v.weight", 0);
        }
        BIND(w_attn_post_norm, "post_attention_norm.weight", 0);
        BIND(w_ffn_norm, "ffn_norm.weight", 0);
        BIND(w_gate, "ffn_gate.weight", 0);
        BIND(w_up, "ffn_up.weight", 0);
        BIND(w_down, "ffn_down.weight", 0);
        BIND(w_ffn_post_norm, "post_ffw_norm.weight", 0);
        BIND(w_inp_gate, "inp_gate.weight", 0);
        BIND(w_proj, "proj.weight", 0);
        BIND(w_ple_post_norm, "post_norm.weight", 0);
        BIND(w_layer_scale, "layer_output_scale.weight", 0);
#undef BIND
    }
    return 1;
}

static int is_norm_weight(const char *name)
{
    return strstr(name, "_norm.weight") != NULL;
}

static void q4k_repack(uint8_t *dst, const uint8_t *src, int N, int K)
{
    int nb = K / 256;
    for (int rg = 0; rg < (N + 15) / 16; rg++) {
        for (int b = 0; b < nb; b++) {
            uint8_t *G = dst + ((size_t)rg * nb + b) * 2304;
            for (int g = 0; g < 16; g++) {
                int r = rg * 16 + g;
                if (r >= N)
                    r = N - 1;
                const uint8_t *s = src + ((size_t)r * nb + b) * 144;
                *(uint64_t *)(G + g * 16) = *(const uint64_t *)s;
                *(uint64_t *)(G + g * 16 + 8) = *(const uint64_t *)(s + 8);
            }
            for (int p = 0; p < 4; p++)
                for (int half = 0; half < 2; half++)
                    for (int g = 0; g < 8; g++)
                        for (int t = 0; t < 4; t++) {
                            int r = rg * 16 + half * 8 + g;
                            if (r >= N)
                                r = N - 1;
                            int lane = g * 4 + t;
                            *(uint64_t *)(G + 256 + p * 512 + half * 256 + lane * 8) =
                                *(const uint64_t *)(src + ((size_t)r * nb + b) * 144 +
                                                    16 + p * 32 + t * 8);
                        }
        }
    }
}

static uint64_t q6k_read64(const uint8_t *s)
{
    return (uint64_t)*(const uint16_t *)s |
           ((uint64_t)*(const uint16_t *)(s + 2) << 16) |
           ((uint64_t)*(const uint16_t *)(s + 4) << 32) |
           ((uint64_t)*(const uint16_t *)(s + 6) << 48);
}

static void q6k_repack(uint8_t *dst, const uint8_t *src, int N, int K)
{
    int nb = K / 256;
    for (int rg = 0; rg < (N + 15) / 16; rg++) {
        for (int b = 0; b < nb; b++) {
            uint8_t *G = dst + ((size_t)rg * nb + b) * 3360;
            for (int g = 0; g < 16; g++) {
                int r = rg * 16 + g;
                if (r >= N)
                    r = N - 1;
                const uint8_t *s = src + ((size_t)r * nb + b) * 210;
                *(uint64_t *)(G + g * 16) = q6k_read64(s + 192);
                *(uint64_t *)(G + g * 16 + 8) = q6k_read64(s + 200);
                *(uint16_t *)(G + 256 + g * 2) = *(const uint16_t *)(s + 208);
            }
            for (int nh = 0; nh < 2; nh++)
                for (int part = 0; part < 2; part++)
                    for (int half = 0; half < 2; half++)
                        for (int g = 0; g < 8; g++)
                            for (int t = 0; t < 4; t++) {
                                int r = rg * 16 + half * 8 + g;
                                if (r >= N)
                                    r = N - 1;
                                int lane = g * 4 + t;
                                const uint8_t *s = src + ((size_t)r * nb + b) * 210 +
                                                   nh * 64 + part * 32 + t * 8;
                                *(uint64_t *)(G + 288 + (nh * 2 + part) * 512 +
                                              half * 256 + lane * 8) = q6k_read64(s);
                            }
            for (int nh = 0; nh < 2; nh++)
                for (int half = 0; half < 2; half++)
                    for (int g = 0; g < 8; g++)
                        for (int t = 0; t < 4; t++) {
                            int r = rg * 16 + half * 8 + g;
                            if (r >= N)
                                r = N - 1;
                            int lane = g * 4 + t;
                            const uint8_t *s = src + ((size_t)r * nb + b) * 210 +
                                               128 + nh * 32 + t * 8;
                            *(uint64_t *)(G + 2336 + nh * 512 + half * 256 +
                                          lane * 8) = q6k_read64(s);
                        }
        }
    }
}

static size_t weight_row_offset(const weight *w, int rows, int K)
{
    if (q4_packed && w->ti->type == GGML_TYPE_Q4_K)
        return (size_t)(rows / 16) * (K / 256) * 2304;
    if (q6_packed && w->ti->type == GGML_TYPE_Q6_K)
        return (size_t)(rows / 16) * (K / 256) * 3360;
    return (size_t)rows * row_bytes(w, K);
}

static int weights_upload(void)
{
    uint64_t total = 0;
    int n_up = 0;
    for (uint64_t i = 0; i < gguf->n_tensors; i++) {
        const gguf_tensor_info *ti = &gguf->tensors[i];
        /* upload only bound primary tensors */
        weight *primaries[] = { &w_emb, &w_out_norm, &w_output, &w_rope_freqs,
                                &w_ple_emb, &w_ple_proj, &w_ple_norm };
        int bound = 0;
        for (size_t k = 0; k < sizeof(primaries) / sizeof(primaries[0]); k++)
            if (primaries[k]->ti == ti)
                bound = 1;
        for (int l = 0; l < cfg->n_layers && !bound; l++) {
            weight *arr[] = { &w_attn_norm[l], &w_qkv[l], &w_q[l], &w_k[l],
                &w_v[l], &w_o[l], &w_qb[l], &w_kb[l], &w_vb[l],
                &w_q_norm[l], &w_k_norm[l], &w_ffn_norm[l], &w_gate_up[l],
                &w_gate[l], &w_up[l], &w_down[l],
                &w_attn_post_norm[l], &w_ffn_post_norm[l],
                &w_inp_gate[l], &w_proj[l], &w_ple_post_norm[l],
                &w_layer_scale[l] };
            for (size_t k = 0; k < sizeof(arr) / sizeof(arr[0]); k++)
                if (arr[k]->ti == ti &&
                    !(ad->fused_qkv && (arr[k] == &w_k[l] || arr[k] == &w_v[l])) &&
                    !(ad->fused_gate_up && arr[k] == &w_up[l]))
                    bound = 1;
        }
        if (!bound)
            continue;
        uint64_t nb = gguf_tensor_nbytes(ti);
        uint8_t *buf = malloc((size_t)nb);
        if (!buf) {
            printf("llm: oom hosting %s (%" PRIu64 " B)\n", ti->name, nb);
            return 0;
        }
        if (gguf_tensor_read(gguf, ti, 0, buf, nb)) {
            printf("llm: read failed %s\n", ti->name);
            free(buf);
            return 0;
        }
        /* Gemma norms carry (weight - 1); fold the +1 at upload time */
        if (ad->norm_plus_one && ti->type == GGML_TYPE_F32 &&
            is_norm_weight(ti->name)) {
            float *fp = (float *)buf;
            for (uint64_t k = 0; k < nb / 4; k++)
                fp[k] += 1.0f;
        }
        if (is_g4() && strcmp(ti->name, "per_layer_proj_norm.weight") == 0) {
            float *fp = (float *)buf;
            for (uint64_t k = 0; k < nb / 4; k++)
                fp[k] *= 0.7071067811865475244f;
        }
        if (ti->type == GGML_TYPE_BF16) {
            size_t nf = (size_t)nb / 2;
            uint16_t *src = (uint16_t *)buf;
            uint32_t *dst = malloc((size_t)nb * 2);
            if (!dst) {
                printf("llm: oom converting %s to F32\n", ti->name);
                free(buf);
                return 0;
            }
            for (size_t k = 0; k < nf; k++)
                dst[k] = (uint32_t)src[k] << 16;
            free(buf);
            buf = (uint8_t *)dst;
            nb *= 2;
        }
        /* LLM_Q4F=1: shrink the gemma4 F32 PLE/gate tensors to Q4_K on
         * upload; =2 also re-quantizes the Q6_K down/v tensors.  Real-model
         * runs only; the double reference reads the original file, so
         * selftest must keep the knob off. */
        const char *q4f = getenv("LLM_Q4F");
        int q4f_lvl = q4f ? atoi(q4f) : 0;
        int shrink = 0;
        if (q4f_lvl >= 1 && is_g4() &&
            (ti->type == GGML_TYPE_F32 || ti->type == GGML_TYPE_BF16) &&
            (strcmp(ti->name, "per_layer_model_proj.weight") == 0 ||
             strstr(ti->name, ".inp_gate.weight") != NULL ||
             strstr(ti->name, ".proj.weight") != NULL))
            shrink = 1;
        if (q4f_lvl >= 2 && is_g4() && ti->type == GGML_TYPE_Q6_K)
            shrink = 1;
        if (shrink) {
            int64_t nf;
            const float *xf;
            float *fbuf = NULL;
            if (ti->type == GGML_TYPE_Q6_K) {
                nf = (int64_t)(nb / 210) * 256;
                fbuf = malloc((size_t)nf * 4);
                if (!fbuf || ggml_dequantize(GGML_TYPE_Q6_K, buf, fbuf,
                                             (uint64_t)nf)) {
                    printf("llm: oom/dequant %s\n", ti->name);
                    free(fbuf);
                    free(buf);
                    return 0;
                }
                xf = fbuf;
            } else {
                nf = (int64_t)(nb / 4);
                xf = (const float *)buf;
            }
            size_t qnb = (size_t)(nf / 256) * 144;
            uint8_t *q = malloc(qnb);
            if (!q) {
                printf("llm: oom quantizing %s\n", ti->name);
                free(fbuf);
                free(buf);
                return 0;
            }
            ggml_quantize_q4_K(xf, q, nf);
            free(fbuf);
            free(buf);
            buf = q;
            nb = qnb;
            ((gguf_tensor_info *)ti)->type = GGML_TYPE_Q4_K;
            printf("llm: q4f %s -> Q4_K (%" PRIu64 " B)\n", ti->name, nb);
        }
        int is_q4 = q4_packed && ti->type == GGML_TYPE_Q4_K;
        int is_q6 = q6_packed && ti->type == GGML_TYPE_Q6_K;
        if (is_q4 || is_q6) {
            int N = (int)ti->dims[1], K = (int)ti->dims[0];
            size_t pnb = (size_t)((N + 15) / 16) * (K / 256) *
                         (is_q4 ? 2304 : 3360);
            uint8_t *packed = malloc(pnb);
            if (!packed) {
                printf("llm: oom repacking %s\n", ti->name);
                free(buf);
                return 0;
            }
            if (is_q4)
                q4k_repack(packed, buf, N, K);
            else
                q6k_repack(packed, buf, N, K);
            free(buf);
            buf = packed;
            nb = pnb;
        }
        CUdeviceptr p;
        CUresult alloc_rc = kuMemAlloc(&p, (size_t)nb);
        if (alloc_rc != KUDA_SUCCESS) {
            printf("llm: device alloc failed %s (%" PRIu64 " B), rc=%d\n",
                   ti->name, nb, alloc_rc);
            free(buf);
            return 0;
        }
        CHECK(kuMemcpyHtoD(p, buf, (size_t)nb));
        free(buf);
        total += nb;
        n_up++;
        for (size_t k = 0; k < sizeof(primaries) / sizeof(primaries[0]); k++)
            if (primaries[k]->ti == ti)
                primaries[k]->ptr = p;
        for (int l = 0; l < cfg->n_layers; l++) {
            weight *arr[] = { &w_attn_norm[l], &w_qkv[l], &w_q[l], &w_k[l],
                &w_v[l], &w_o[l], &w_qb[l], &w_kb[l], &w_vb[l],
                &w_q_norm[l], &w_k_norm[l], &w_ffn_norm[l], &w_gate_up[l],
                &w_gate[l], &w_up[l], &w_down[l],
                &w_attn_post_norm[l], &w_ffn_post_norm[l],
                &w_inp_gate[l], &w_proj[l], &w_ple_post_norm[l],
                &w_layer_scale[l] };
            for (size_t k = 0; k < sizeof(arr) / sizeof(arr[0]); k++)
                if (arr[k]->ti == ti)
                    arr[k]->ptr = p;
        }
    }
    /* fused slices: offset the device pointers by whole rows */
    int E_ = cfg->n_embd, QD = cfg->n_head * cfg->head_dim,
        KD = cfg->n_head_kv * cfg->head_dim;
    for (int l = 0; l < cfg->n_layers; l++) {
        if (ad->fused_qkv) {
            w_q[l].ptr = w_qkv[l].ptr;
            w_k[l].ptr = w_qkv[l].ptr + weight_row_offset(&w_qkv[l], QD, E_);
            w_v[l].ptr = w_qkv[l].ptr + weight_row_offset(&w_qkv[l], QD + KD, E_);
        }
        if (ad->fused_gate_up) {
            w_gate[l].ptr = w_gate_up[l].ptr;
            w_up[l].ptr = w_gate_up[l].ptr +
                          weight_row_offset(&w_gate_up[l], cfg->n_ff, E_);
        }
    }
    printf("llm: %d tensors, %.2f GiB on device\n",
           n_up, (double)total / (1024.0 * 1024.0 * 1024.0));
    return 1;
}

/* ---------------- device state + launch wrappers ---------------- */

static CUstream stream;
static CUcontext ctx_handle;
static CUmodule mod_handle;
static CUfunction f_rms, f_gemv, f_silu, f_add, f_mul, f_rope, f_rope_plain,
                  f_gqa, f_gqa_sc,
                  f_q4k_gemv, f_q6k_gemv, f_q4k_row, f_q6k_row,
                  f_q5k_row, f_gelu, f_scale;
/* two-token step kernels (two x columns / one row per workgroup); NULL with a
 * cubin that lacks them */
static CUfunction f_q4k_gemv2, f_q6k_gemv2, f_q4k_gemv3x2, f_add_rms_rows,
                  f_gqa_rows, f_q4k_gemvc3, f_q4k_gemvc3s1, f_q6k_gemvc3,
                  f_q4k_gemv2r, f_q4k_gemvc3r, f_q4k_gemvc6r,
                  f_q4k_gemvc7r, f_q4k_gemvc8r,
                  f_q6k_gemv2r, f_q6k_gemvc3r, f_q6k_gemvc6r,
                  f_q6k_gemvc7r, f_q6k_gemvc8r;

/* fused decode-step kernels; NULL with an older cubin (plain ops are used) */
static CUfunction f_add_rms, f_silu_mul, f_rope_qk, f_q4k_gemv3, f_q6k_gemv3,
                  f_gqa2, f_q4k_gemvr, f_q4k_gemv3r, f_q4k_rowr,
                  f_q6k_gemvr, f_q6k_gemv3r, f_q6k_rowr, f_q4q6k_gemv3r,
                  f_q4q6k_gemv3r_rope, f_q4k_gemv3r_rope, f_argmax, f_gqa3,
                  f_qkv_an, f_qkv46_an, f_ffn_an,
                  f_qkv_an_2560, f_qkv46_an_2560, f_ffn_an_2560,
                  f_gelu_mul, f_rms_add, f_rms_add_scale, f_q4k_r8s1,
                  f_gqa4_rows, f_rms_add_scale_norm, f_gelu_mul_rows;
/* greedy decode on device: argmax over dlogits, 4-byte read-back */
static int gpu_greedy, greedy_tok;
/* 256 measured best for the multi-x prefill path (78 ms vs 80 at 128 and
 * 83 at 512, same-boot A/B) with decode unchanged; N=8192 shapes were
 * previously capped at 128 of 512 row-groups. */
static int gemv_warp_cap = 256;
static CUdeviceptr dK, dV;   /* [L, ctx_max, n_head_kv, hd] each */
static CUdeviceptr dx, dxn, dq, dqkv, dao, dao2, dx2, dxn2,
                   dgate, dup, dgu, dhid, dff, dxa, dxb, dlogits, d_greedy,
                   d_greedy2;
static CUdeviceptr d_ff_ones, d_escale, d_rope_cs;
/* batch scratch (verification only) */
static CUdeviceptr bx, bxn, bq, bqkv, bao, bx2, bxn2, bg, bu, bgu, bh, bf, bl,
                   bxm;

static CUdeviceptr allocf(size_t nfloats)
{
    CUdeviceptr p;
    CHECK(kuMemAlloc(&p, nfloats * sizeof(float)));
    return p;
}

static CUdeviceptr upload_const(float val, int n)
{
    float *h = malloc((size_t)n * 4);
    for (int i = 0; i < n; i++)
        h[i] = val;
    CUdeviceptr p = allocf((size_t)n);
    CHECK(kuMemcpyHtoD(p, h, (size_t)n * 4));
    free(h);
    return p;
}

/* --prof: wall time per kernel class (each launch is waited for) */
enum { P_RMS, P_ELT, P_ROPE, P_GQA, P_F32, P_Q4K, P_Q6K, P_HEAD, P_EMB,
       P_D2H, P_ARG, P_SMP, P_N };
static const char *const prof_name[P_N] = { "rmsnorm", "add/mul/silu", "rope",
    "attention", "gemv f32", "gemv q4k", "gemv q6k", "lm_head", "emb row",
    "logits d2h", "argmax", "emit" };
static int prof_on, prof_cat;
static double prof_ms[P_N], prof_bytes[P_N];
static long prof_cnt[P_N];

void llm_set_prof(int on)
{
    prof_on = on;
    memset(prof_ms, 0, sizeof(prof_ms));
    memset(prof_bytes, 0, sizeof(prof_bytes));
    memset(prof_cnt, 0, sizeof(prof_cnt));
}

/* benchmarking: keep generating to max_tokens through end tokens */
static int ignore_eos;

void llm_set_ignore_eos(int on)
{
    ignore_eos = on;
}

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static void prof_report(void)
{
    double tot = 0;
    for (int i = 0; i < P_N; i++)
        tot += prof_ms[i];
    printf("profile (%.1f ms in kernels):\n", tot);
    for (int i = 0; i < P_N; i++) {
        if (!prof_cnt[i])
            continue;
        printf("  %-13s %7ld calls %9.1f ms %5.1f%% %7.2f us/call",
               prof_name[i], prof_cnt[i], prof_ms[i],
               100.0 * prof_ms[i] / tot, 1e3 * prof_ms[i] / (double)prof_cnt[i]);
        if (prof_bytes[i] > 0)
            printf(" %6.2f GB/s", prof_bytes[i] / prof_ms[i] * 1e-6);
        printf("\n");
    }
}

static void launch1d(CUfunction f, int n, int block, void **p)
{
    double t0 = prof_on ? now_ms() : 0;
    CHECK(kuLaunchKernel(f, (n + block - 1) / block, 1, 1,
                         block, 1, 1, 0, stream, p, NULL));
    if (prof_on) {
        /* launches are queued: wait for this one so its time lands here */
        CHECK(kuStreamSynchronize(stream));
        prof_ms[prof_cat] += now_ms() - t0;
        prof_cnt[prof_cat]++;
    }
}

static void k_rms_eps(CUdeviceptr x, CUdeviceptr g, CUdeviceptr y,
                      int rows, int cols, float eps)
{
    void *p[6] = { &x, &g, &y, &rows, &cols, &eps };
    prof_cat = P_RMS;
    launch1d(f_rms, rows * 64, 64, p);
}

static void k_rms(CUdeviceptr x, CUdeviceptr g, CUdeviceptr y,
                  int rows, int cols)
{
    k_rms_eps(x, g, y, rows, cols, cfg->rms_eps);
}

static void k_add(CUdeviceptr a, CUdeviceptr b, CUdeviceptr c, int n)
{
    void *p[4] = { &a, &b, &c, &n };
    prof_cat = P_ELT;
    launch1d(f_add, n, 128, p);
}

static void k_mul(CUdeviceptr a, CUdeviceptr b, CUdeviceptr c, int n)
{
    void *p[4] = { &a, &b, &c, &n };
    prof_cat = P_ELT;
    launch1d(f_mul, n, 128, p);
}

static void k_silu(CUdeviceptr x, int n)
{
    void *p[2] = { &x, &n };
    prof_cat = P_ELT;
    launch1d(f_silu, n, 128, p);
}

static void k_gelu(CUdeviceptr x, int n)
{
    void *p[2] = { &x, &n };
    prof_cat = P_ELT;
    launch1d(f_gelu, n, 128, p);
}

static void k_scale(CUdeviceptr x, CUdeviceptr scale, int n);

static void k_gelu_mul(CUdeviceptr g, CUdeviceptr u, CUdeviceptr h, int n)
{
    if (!f_gelu_mul) {
        k_gelu(g, n);
        k_mul(g, u, h, n);
        return;
    }
    void *p[4] = { &g, &u, &h, &n };
    prof_cat = P_ELT;
    launch1d(f_gelu_mul, n, 128, p);
}

/* y[t*cols+c] = gelu(a[t*cols+c]) * b[t*bstride+c], one launch for T rows */
static void k_gelu_mul_rows(CUdeviceptr a, CUdeviceptr b, CUdeviceptr y,
                            int rows, int cols, int bstride)
{
    if (!f_gelu_mul_rows) {
        for (int t = 0; t < rows; t++)
            k_gelu_mul(a + (size_t)t * cols * 4, b + (size_t)t * bstride * 4,
                       y + (size_t)t * cols * 4, cols);
        return;
    }
    void *p[6] = { &a, &b, &y, &rows, &cols, &bstride };
    prof_cat = P_ELT;
    launch1d(f_gelu_mul_rows, rows * cols, 128, p);
}

/* y = residual + rmsnorm(x) * gain, T rows sharing the gain row */
static void k_rms_add(CUdeviceptr x, CUdeviceptr g, CUdeviceptr r,
                      CUdeviceptr y, int rows, int cols)
{
    if (!f_rms_add) {
        k_rms(x, g, y, rows, cols);
        k_add(r, y, y, rows * cols);
        return;
    }
    float eps = cfg->rms_eps;
    void *p[7] = { &x, &g, &r, &y, &rows, &cols, &eps };
    prof_cat = P_RMS;
    launch1d(f_rms_add, rows * 64, 64, p);
}

/* y = (residual + rmsnorm(x) * gain) * scale[0] */
static void k_rms_add_scale(CUdeviceptr x, CUdeviceptr g, CUdeviceptr r,
                            CUdeviceptr s, CUdeviceptr y, int rows, int cols)
{
    if (!f_rms_add_scale) {
        k_rms_add(x, g, r, y, rows, cols);
        k_scale(y, s, rows * cols);
        return;
    }
    float eps = cfg->rms_eps;
    void *p[8] = { &x, &g, &r, &s, &y, &rows, &cols, &eps };
    prof_cat = P_RMS;
    launch1d(f_rms_add_scale, rows * 64, 64, p);
}

/* y = (residual + rmsnorm(x) * gain) * scale[0]; y2 = rmsnorm(y) * gain2 */
static void k_rms_add_scale_norm(CUdeviceptr x, CUdeviceptr g, CUdeviceptr r,
                                 CUdeviceptr s, CUdeviceptr y,
                                 CUdeviceptr g2, CUdeviceptr y2,
                                 int rows, int cols)
{
    if (!f_rms_add_scale_norm) {
        k_rms_add_scale(x, g, r, s, y, rows, cols);
        k_rms(y, g2, y2, rows, cols);
        return;
    }
    float eps = cfg->rms_eps;
    void *p[10] = { &x, &g, &r, &s, &y, &g2, &y2, &rows, &cols, &eps };
    prof_cat = P_RMS;
    launch1d(f_rms_add_scale_norm, rows * 64, 64, p);
}

static void k_scale(CUdeviceptr x, CUdeviceptr scale, int n)
{
#ifdef LLM_HOST
    float *xp = (float *)(uintptr_t)x;
    float s = *(const float *)(uintptr_t)scale;
    for (int i = 0; i < n; i++)
        xp[i] *= s;
#else
    void *p[3] = { &x, &scale, &n };
    prof_cat = P_ELT;
    launch1d(f_scale, n, 128, p);
#endif
}

static void k_rope(CUdeviceptr x, int rows, int heads, int pos0)
{
    int cols = cfg->head_dim;
    float base = cfg->rope_theta;
    prof_cat = P_ROPE;
    if (ad->rope == ROPE_PAIR) {
        /* interleaved pairs; llama3 scaling divides pair j by ff[j]
         * (all-ones buffer when the model has no rope_freqs tensor) */
        CUdeviceptr ff = E.has_rope_freqs ? w_rope_freqs.ptr : d_ff_ones;
        void *p[7] = { &x, &rows, &cols, &heads, &pos0, &base, &ff };
        launch1d(f_rope, rows * (cols / 2), 64, p);
    } else if (E.has_rope_freqs) {
        CUdeviceptr ff = w_rope_freqs.ptr;
        void *p[7] = { &x, &rows, &cols, &heads, &pos0, &base, &ff };
        launch1d(f_rope, rows * (cols / 2), 64, p);
    } else {
        void *p[6] = { &x, &rows, &cols, &heads, &pos0, &base };
        launch1d(f_rope, rows * (cols / 2), 64, p);
    }
}

static void k_rope4(CUdeviceptr x, int rows, int heads, int pos0,
                    int cols, float base, CUdeviceptr ff)
{
    prof_cat = P_ROPE;
    if (ff) {
        void *p[7] = { &x, &rows, &cols, &heads, &pos0, &base, &ff };
        launch1d(f_rope, rows * (cols / 2), 64, p);
    } else {
        void *p[6] = { &x, &rows, &cols, &heads, &pos0, &base };
        launch1d(f_rope_plain, rows * (cols / 2), 64, p);
    }
}

static void k_gqa4(CUdeviceptr q, CUdeviceptr Kc, CUdeviceptr Vc,
                   CUdeviceptr out, int hd, int plen)
{
    int heads = cfg->n_head, kv = cfg->n_head_kv;
    float scale = 1.0f;
    void *p[10] = { &q, &Kc, &Vc, &out, &heads, &kv, &hd, &plen,
                    &ctx_max, &scale };
    prof_cat = P_GQA;
    launch1d(f_gqa, heads * 256, 256, p);
}

static size_t g4_kv_offset(int l)
{
    size_t off = 0;
    for (int i = 0; i < l; i++)
        off += (size_t)ctx_max * cfg->n_head_kv * g4_layers[i].hd;
    return off;
}

static void k_gqa(CUdeviceptr q, CUdeviceptr Kc, CUdeviceptr Vc,
                  CUdeviceptr out, int plen)
{
    int heads = cfg->n_head, kv = cfg->n_head_kv, hd = cfg->head_dim;
    float scale = att_scale;
    prof_cat = P_GQA;
    if (E.attn_softcap > 0) {
        float cap = E.attn_softcap;
        void *p[11] = { &q, &Kc, &Vc, &out, &heads, &kv, &hd, &plen,
                        &ctx_max, &scale, &cap };
        launch1d(f_gqa_sc, heads * 256, 256, p);
    } else {
        void *p[10] = { &q, &Kc, &Vc, &out, &heads, &kv, &hd, &plen,
                        &ctx_max, &scale };
        int G = kv > 0 && heads % kv == 0 ? heads / kv : 0;
        if (f_gqa3 && (G == 1 || G == 2 || G == 4) && hd <= 128 &&
            (hd & 3) == 0) {
            /* block-per-KV-head: each K/V row is fetched once for its whole
             * query group.  Warps are bounded by the kernel's merge scratch
             * (GQA3_SMEM floats in attention_decode_gqa.cu). */
            int w = (8192 - 3) / (G * (hd + 3));
            if (w > 16)
                w = 16;
            launch1d(f_gqa3, kv * w * 32, w * 32, p);
        } else if (f_gqa2 && hd <= 128 && (hd & 3) == 0) {
            /* block-per-head online softmax: one pass, 4.6 KB smem */
            launch1d(f_gqa2, heads * 256, 256, p);
        } else {
            /* grid == heads, block 256: block-per-head path when hd <= 128 */
            launch1d(f_gqa, heads * 256, 256, p);
        }
    }
}

/* type-dispatched weight GEMV: y[N] = W[N,K] * x[K] */
static void w_gemv(const weight *w, CUdeviceptr x, CUdeviceptr y, int N, int K)
{
    CUdeviceptr wp = w->ptr;
    prof_cat = w == &w_emb || w == &w_output ? P_HEAD :
               w->ti->type == GGML_TYPE_F32 ? P_F32 :
               w->ti->type == GGML_TYPE_Q4_K ? P_Q4K : P_Q6K;
    if (prof_on)
        prof_bytes[prof_cat] += (double)gguf_tensor_nbytes(w->ti);
    if (w->ti->type == GGML_TYPE_F32 || w->ti->type == GGML_TYPE_BF16) {
#ifdef LLM_HOST
        /* Real cublas call site: a row-major y[N]=W[N,K]x is the column-major
         * gemv y = A^T x with A the same buffer viewed as K x N (lda=K), so
         * trans=OP_T, m=N, n=K.  BF16 stays on the kernel (kublas is FP32). */
        if (use_kublas && w->ti->type == GGML_TYPE_F32) {
            float one = 1.0f, zero = 0.0f;
            if (cublasSgemv(g_cublas, CUBLAS_OP_T, N, K, &one,
                            (const float *)(uintptr_t)wp, K,
                            (const float *)(uintptr_t)x, 1, &zero,
                            (float *)(uintptr_t)y, 1) == CUBLAS_STATUS_SUCCESS)
                return;
            /* library rejected it: fall through to the dedicated kernel */
        }
#endif
        CUdeviceptr nb = 0;
        void *p[6] = { &wp, &x, &nb, &y, &N, &K };
        launch1d(f_gemv, N * 32, 256, p);
    } else {
        /* Keep large vocabulary launches within the Q4_K kernel's tested row range. */
        int chunk = w->ti->type == GGML_TYPE_Q4_K && N > 65536 ? 65536 : N;
        for (int row = 0; row < N; row += chunk) {
            int nr = N - row < chunk ? N - row : chunk;
            CUdeviceptr wr = wp + (size_t)row * (K / 256) * 144;
            CUdeviceptr yr = y + (size_t)row * 4;
            int warps = (nr + 15) / 16;
            if (warps > gemv_warp_cap)
                warps = gemv_warp_cap;
            void *p[5] = { &wr, &x, &yr, &nr, &K };
            /* R8S1 wins on large-N short-K Q4_K rows (gemma gate/up/q, head
             * chunks); long-K down and small N keep the R4S2 baseline */
            CUfunction f = w->ti->type == GGML_TYPE_Q4_K ?
                     (q4_packed ? f_q4k_gemvr :
                      (K <= 2560 && nr >= 4096 && f_q4k_r8s1 ?
                       f_q4k_r8s1 : f_q4k_gemv)) :
                     (q6_packed ? f_q6k_gemvr : f_q6k_gemv);
            launch1d(f, warps * 32, warps == 128 ? 512 : 256, p);
        }
    }
}

/* up to three consecutive same-type quantized weights against one x share a
 * launch (and its digit tables): q/k/v, gate/up */
static int w_gemv_n(const weight *const *w, const CUdeviceptr *y, const int *N,
                    int n, CUdeviceptr x, int K, int rope_pos)
{
    if (!prof_on && n == 3 && f_q4q6k_gemv3r && q4_packed && q6_packed &&
        w[0]->ti->type == GGML_TYPE_Q4_K && w[1]->ti->type == GGML_TYPE_Q4_K &&
        w[2]->ti->type == GGML_TYPE_Q6_K) {
        int g4 = (N[0] + 15) / 16 + (N[1] + 15) / 16;
        int warps = ((g4 + 7) & ~7) + (N[2] + 15) / 16;
        if (warps <= 192) {
            CUdeviceptr W[3] = { w[0]->ptr, w[1]->ptr, w[2]->ptr };
            CUdeviceptr Y[3] = { y[0], y[1], y[2] };
            int NN[3] = { N[0], N[1], N[2] };
            if (rope_pos >= 0 && f_q4q6k_gemv3r_rope && d_rope_cs &&
                !ad->qkv_bias && !ad->qk_norm) {
                CUdeviceptr cs = d_rope_cs +
                                 (size_t)rope_pos * cfg->head_dim * 4;
                int hd = cfg->head_dim;
                void *p[13] = { &W[0], &Y[0], &NN[0], &W[1], &Y[1], &NN[1],
                                &W[2], &Y[2], &NN[2], &x, &K, &cs, &hd };
                launch1d(f_q4q6k_gemv3r_rope, warps * 32, 256, p);
                return 1;
            }
            void *p[11] = { &W[0], &Y[0], &NN[0], &W[1], &Y[1], &NN[1],
                            &W[2], &Y[2], &NN[2], &x, &K };
            launch1d(f_q4q6k_gemv3r, warps * 32, 256, p);
            return 0;
        }
    }
    int i = 0;
    while (i < n) {
        int t = w[i]->ti->type, j = i + 1;
        int fuse_rope = rope_pos >= 0 && n == 3 && t == GGML_TYPE_Q4_K &&
                        q4_packed && f_q4k_gemv3r_rope && d_rope_cs &&
                        !ad->qkv_bias && !ad->qk_norm;
        CUfunction f3 = t == GGML_TYPE_Q4_K ?
                        (q4_packed ? f_q4k_gemv3r : f_q4k_gemv3) :
                        t == GGML_TYPE_Q6_K ?
                        (q6_packed ? f_q6k_gemv3r : f_q6k_gemv3) : NULL;
        while (f3 && j < n && j - i < 3 && (int)w[j]->ti->type == t)
            j++;
        if (fuse_rope && j == n) {
            CUdeviceptr W[3] = { w[0]->ptr, w[1]->ptr, w[2]->ptr };
            CUdeviceptr Y[3] = { y[0], y[1], y[2] };
            int NN[3] = { N[0], N[1], N[2] };
            CUdeviceptr cs = d_rope_cs + (size_t)rope_pos * cfg->head_dim * 4;
            int hd = cfg->head_dim;
            void *p[13] = { &W[0], &Y[0], &NN[0], &W[1], &Y[1], &NN[1],
                            &W[2], &Y[2], &NN[2], &x, &K, &cs, &hd };
            int warps = (NN[0] + 15) / 16 + (NN[1] + 15) / 16 +
                        (NN[2] + 15) / 16;
            if (warps > 192)
                warps = 128;
            launch1d(f_q4k_gemv3r_rope, warps * 32, 256, p);
            return 1;
        }
        if (j - i < 2) {
            w_gemv(w[i], x, y[i], N[i], K);
            i++;
            continue;
        }
        CUdeviceptr W[3] = { 0, 0, 0 }, Y[3] = { 0, 0, 0 };
        int NN[3] = { 0, 0, 0 }, warps = 0;
        prof_cat = t == GGML_TYPE_Q4_K ? P_Q4K : P_Q6K;
        for (int m = i; m < j; m++) {
            W[m - i] = w[m]->ptr;
            Y[m - i] = y[m];
            NN[m - i] = N[m];
            warps += (N[m] + 15) / 16;
            if (prof_on)
                prof_bytes[prof_cat] += (double)gguf_tensor_nbytes(w[m]->ti);
        }
        /* Q/K/V and Q/K need 192/160 groups: one warp each avoids a second
         * half-empty wave.  Larger launches keep the 16-block table amortization. */
        if (gemv_warp_cap > 192) {
            if (warps > gemv_warp_cap)
                warps = gemv_warp_cap;
        } else if (warps > 192) {
            warps = 128;
        }
        void *p[11] = { &W[0], &Y[0], &NN[0], &W[1], &Y[1], &NN[1],
                        &W[2], &Y[2], &NN[2], &x, &K };
        launch1d(f3, warps * 32, warps == 128 ? 512 : 256, p);
        i = j;
    }
    return 0;
}

/* s = a + b;  y = rmsnorm(s) * g   (one row) */
static void k_add_rms(CUdeviceptr a, CUdeviceptr b, CUdeviceptr s_,
                      CUdeviceptr g, CUdeviceptr y, int cols)
{
    if (!f_add_rms) {
        k_add(a, b, s_, cols);
        k_rms(s_, g, y, 1, cols);
        return;
    }
    float eps = cfg->rms_eps;
    void *p[7] = { &a, &b, &s_, &g, &y, &cols, &eps };
    prof_cat = P_RMS;
    launch1d(f_add_rms, 256, 256, p);
}

/* the residual add + norm can ride in the GEMV launch that consumes it */
static int an_ok(CUdeviceptr a, CUdeviceptr b, CUdeviceptr s_, CUdeviceptr g,
                 int K, int kmax)
{
    return !prof_on && K <= kmax && (K & 255) == 0 &&
           ((a | b | s_ | g) & 15) == 0;
}

/* q/k/v launch of layer l that takes the add + norm, NULL when it has none.
 * qk_norm models run the fused GEMV without rope (cs = NULL) and keep their
 * separate per-head norm + rope_qk launches afterwards. */
static CUfunction qkv_an_func(int l, int *warps)
{
    if (ad->fused_qkv || ad->qkv_bias || !q4_packed ||
        w_q[l].ti->type != GGML_TYPE_Q4_K ||
        w_k[l].ti->type != GGML_TYPE_Q4_K)
        return NULL;
    if (!ad->qk_norm && !d_rope_cs)
        return NULL;
    int big = cfg->n_embd > 2048;
    CUfunction fq4 = big ? f_qkv_an_2560 : f_qkv_an;
    CUfunction fq46 = big ? f_qkv46_an_2560 : f_qkv46_an;
    int gq = (cfg->n_head * cfg->head_dim + 15) / 16;
    int gk = (cfg->n_head_kv * cfg->head_dim + 15) / 16;
    if (w_v[l].ti->type == GGML_TYPE_Q4_K) {
        *warps = gq + 2 * gk > 192 ? 128 : gq + 2 * gk;
        return fq4;
    }
    if (w_v[l].ti->type != GGML_TYPE_Q6_K || !q6_packed)
        return NULL;
    /* the mixed kernel splits blocks statically between Q/K and V: it needs
     * all warps resident (grid-stride covers the Q/K part within its blocks) */
    *warps = ((gq + gk + 7) & ~7) + gk;
    return fq46;
}

/* h = silu(g) * u */
static void k_silu_mul(CUdeviceptr g, CUdeviceptr u, CUdeviceptr h, int n)
{
    if (!f_silu_mul) {
        k_silu(g, n);
        k_mul(g, u, h, n);
        return;
    }
    void *p[4] = { &g, &u, &h, &n };
    prof_cat = P_ELT;
    launch1d(f_silu_mul, n, 128, p);
}

/* rope of the query rows and the key rows of one position */
static void k_rope_qk(CUdeviceptr q, CUdeviceptr k, int pos0)
{
    int hq = cfg->n_head, hk = cfg->n_head_kv;
    if (!f_rope_qk) {
        k_rope(q, hq, hq, pos0);
        k_rope(k, hk, hk, pos0);
        return;
    }
    int cols = cfg->head_dim, neox = ad->rope != ROPE_PAIR;
    float base = cfg->rope_theta;
    CUdeviceptr ff = E.has_rope_freqs ? w_rope_freqs.ptr : 0;
    void *p[11] = { &q, &hq, &hq, &k, &hk, &hk, &cols, &pos0, &base, &ff,
                    &neox };
    prof_cat = P_ROPE;
    launch1d(f_rope_qk, (hq + hk) * (cols / 2), 64, p);
}

/* embedding row lookup: y[K] = emb[tok, :] */
static void emb_row(int tok, CUdeviceptr y)
{
    int K = cfg->n_embd;
    if (w_emb.ti->type == GGML_TYPE_F32) {
        CHECK(kuMemcpyDtoD(y, w_emb.ptr + (CUdeviceptr)tok * K * 4,
                           (size_t)K * 4));
    } else if (d_emb_src && !q4_packed && !q6_packed) {
        int rb = (K / 256) * (w_emb.ti->type == GGML_TYPE_Q4_K ? 144 : 210);
        CHECK(kuMemcpyDtoD(d_emb_src, w_emb.ptr + (size_t)tok * rb,
                           (size_t)rb));
        int row = 0;
        void *p[4] = { &d_emb_src, &y, &row, &K };
        prof_cat = P_EMB;
        /* q4k_row decodes with 64 lanes per block; q6k_row is still serial */
        if (w_emb.ti->type == GGML_TYPE_Q4_K)
            launch1d(f_q4k_row, (K / 256) * 64, 64, p);
        else
            launch1d(f_q6k_row, K / 256, 64, p);
    } else {
        void *p[4] = { &w_emb.ptr, &y, &tok, &K };
        prof_cat = P_EMB;
        launch1d(w_emb.ti->type == GGML_TYPE_Q4_K ?
                 (q4_packed ? f_q4k_rowr : f_q4k_row) :
                 (q6_packed ? f_q6k_rowr : f_q6k_row),
                 K / 256, 64, p);
    }
}

static size_t kv_layer_stride(void)
{
    return (size_t)ctx_max * cfg->n_head_kv * cfg->head_dim;
}

static void post_final_softcap(float *logits)
{
    if (E.final_softcap <= 0)
        return;
    float cap = E.final_softcap;
    for (int i = 0; i < cfg->n_vocab; i++)
        logits[i] = cap * tanhf(logits[i] / cap);
}

/* ---------------- incremental decode ---------------- */

/* logits == NULL: only the KV cache is wanted (a prompt token that is not the
 * last one), the output projection and the read-back are skipped */
static void step4(int tok, int pos, float *logits);

static void step(int tok, int pos, float *logits)
{
    if (is_g4()) {
        step4(tok, pos, logits);
        return;
    }
    int E_ = cfg->n_embd, FF = cfg->n_ff;
    int QD = cfg->n_head * cfg->head_dim, KD = cfg->n_head_kv * cfg->head_dim;
    emb_row(tok, dx);
    if (ad->embd_scale)
        k_mul(dx, d_escale, dx, E_);
    CUdeviceptr xs = dx;
    int rope_done = 0, an_warps = 0;
    float eps = cfg->rms_eps;
    /* add + norm left to the next layer's q/k/v launch */
    CUfunction an_f = NULL;
    CUdeviceptr an_a = 0, an_b = 0, an_s = 0, an_g = 0;
    /* each residual add is fused with the norm that consumes its sum: the
     * FFN norm inside the layer, the next layer's (or the output) norm at
     * its end.  Only the first attention norm stands alone. */
    k_rms(xs, w_attn_norm[0].ptr, dxn, 1, E_);
    for (int l = 0; l < cfg->n_layers; l++) {
        CUdeviceptr dk = dK + ((size_t)l * kv_layer_stride() +
                               (size_t)pos * KD) * 4;
        CUdeviceptr dv = dV + ((size_t)l * kv_layer_stride() +
                               (size_t)pos * KD) * 4;
        if (ad->fused_qkv) {
            w_gemv(&w_qkv[l], dxn, dqkv, QD + 2 * KD, E_);
            if (ad->qkv_bias) {
                k_add(dqkv, w_qb[l].ptr, dqkv, QD);
                k_add(dqkv + (size_t)QD * 4, w_kb[l].ptr,
                      dqkv + (size_t)QD * 4, KD);
                k_add(dqkv + (size_t)(QD + KD) * 4, w_vb[l].ptr,
                      dqkv + (size_t)(QD + KD) * 4, KD);
            }
            CHECK(kuMemcpyDtoD(dk, dqkv + (size_t)QD * 4, (size_t)KD * 4));
            CHECK(kuMemcpyDtoD(dv, dqkv + (size_t)(QD + KD) * 4,
                               (size_t)KD * 4));
            CHECK(kuMemcpyDtoD(dq, dqkv, (size_t)QD * 4));
        } else if (an_f) {
            CUdeviceptr W[3] = { w_q[l].ptr, w_k[l].ptr, w_v[l].ptr };
            CUdeviceptr Y[3] = { dq, dk, dv };
            int NN[3] = { QD, KD, KD }, hd = cfg->head_dim;
            /* qk_norm: rope must follow the per-head norm, so the fused
             * launch skips it (cs = NULL) and rope_qk runs afterwards */
            CUdeviceptr cs = ad->qk_norm ? 0 :
                             d_rope_cs + (size_t)pos * hd * 4;
            void *p[17] = { &W[0], &Y[0], &NN[0], &W[1], &Y[1], &NN[1],
                            &W[2], &Y[2], &NN[2], &an_a, &an_b, &an_s, &an_g,
                            &E_, &eps, &cs, &hd };
            prof_cat = P_Q4K;
            launch1d(an_f, an_warps * 32, 256, p);
            an_f = NULL;
            rope_done = !ad->qk_norm;
        } else {
            /* k/v are produced straight into their KV-cache slot */
            const weight *wq[3] = { &w_q[l], &w_k[l], &w_v[l] };
            CUdeviceptr yq[3] = { dq, dk, dv };
            int nq[3] = { QD, KD, KD };
            rope_done = w_gemv_n(wq, yq, nq, 3, dxn, E_, pos);
            if (ad->qkv_bias) {
                k_add(dq, w_qb[l].ptr, dq, QD);
                k_add(dk, w_kb[l].ptr, dk, KD);
                k_add(dv, w_vb[l].ptr, dv, KD);
            }
        }
        if (ad->qk_norm) {
            k_rms(dq, w_q_norm[l].ptr, dq, cfg->n_head, cfg->head_dim);
            k_rms(dk, w_k_norm[l].ptr, dk, cfg->n_head_kv, cfg->head_dim);
        }
        if (!rope_done)
            k_rope_qk(dq, dk, pos);
        k_gqa(dq, dK + (size_t)l * kv_layer_stride() * 4,
              dV + (size_t)l * kv_layer_stride() * 4, dao, pos + 1);
        w_gemv(&w_o[l], dao, dao2, E_, QD);
        if (ad->post_norms)
            k_rms(dao2, w_attn_post_norm[l].ptr, dao2, 1, E_);
        int ffg = (FF + 15) / 16;
        CUfunction ffn_an = E_ <= 2048 ? f_ffn_an : f_ffn_an_2560;
        if (!ad->fused_gate_up && ffn_an && q4_packed && ffg >= 8 &&
            w_gate[l].ti->type == GGML_TYPE_Q4_K &&
            w_up[l].ti->type == GGML_TYPE_Q4_K &&
            an_ok(xs, dao2, dx2, w_ffn_norm[l].ptr, E_,
                  E_ <= 2048 ? 2048 : 2560)) {
            /* add + norm, gate/up and silu*mul in one launch */
            CUdeviceptr wg = w_gate[l].ptr, wu = w_up[l].ptr;
            CUdeviceptr gn = w_ffn_norm[l].ptr;
            int warps = ffg > 128 ? 128 : ffg;
            void *p[10] = { &wg, &wu, &dhid, &FF, &xs, &dao2, &dx2, &gn,
                            &E_, &eps };
            prof_cat = P_Q4K;
            launch1d(ffn_an, warps * 32, warps == 128 ? 512 : 256, p);
        } else {
            k_add_rms(xs, dao2, dx2, w_ffn_norm[l].ptr, dxn2, E_);
            if (ad->fused_gate_up) {
                w_gemv(&w_gate_up[l], dxn2, dgu, 2 * FF, E_);
                k_silu_mul(dgu, dgu + (size_t)FF * 4, dhid, FF);
            } else {
                const weight *wg[2] = { &w_gate[l], &w_up[l] };
                CUdeviceptr yg[2] = { dgate, dup };
                int ng[2] = { FF, FF };
                w_gemv_n(wg, yg, ng, 2, dxn2, E_, -1);
                k_silu_mul(dgate, dup, dhid, FF);
            }
        }
        w_gemv(&w_down[l], dhid, dff, E_, FF);
        if (ad->post_norms)
            k_rms(dff, w_ffn_post_norm[l].ptr, dff, 1, E_);
        CUdeviceptr xo = (l & 1) ? dxb : dxa;
        const weight *nn = l + 1 < cfg->n_layers ? &w_attn_norm[l + 1]
                                                 : &w_out_norm;
        if (l + 1 < cfg->n_layers &&
            an_ok(dx2, dff, xo, nn->ptr, E_, E_ <= 2048 ? 2048 : 2560) &&
            (an_f = qkv_an_func(l + 1, &an_warps)) != NULL) {
            an_a = dx2;
            an_b = dff;
            an_s = xo;
            an_g = nn->ptr;
        } else {
            k_add_rms(dx2, dff, xo, nn->ptr, dxn, E_);
        }
        xs = xo;
    }
    if (!logits)
        return;
    const weight *head = w_output.ti ? &w_output : &w_emb;
    w_gemv(head, dxn, dlogits, cfg->n_vocab, E_);
    if (gpu_greedy) {
        /* the optional final softcap is cap*tanh(logit/cap): monotone, so the
         * device argmax over the raw logits picks the same token */
        int nv = cfg->n_vocab;
        void *pa[3] = { &dlogits, &nv, &d_greedy };
        prof_cat = P_ARG;
        launch1d(f_argmax, 1024, 1024, pa);
        CHECK(kuMemcpyDtoH(&greedy_tok, d_greedy, sizeof(int)));
        return;
    }
    /* the read-back collects the queued launches itself: one round trip */
    double t0 = prof_on ? now_ms() : 0;
    CHECK(kuMemcpyDtoH(logits, dlogits, (size_t)cfg->n_vocab * 4));
    if (prof_on) {
        prof_ms[P_D2H] += now_ms() - t0;
        prof_cnt[P_D2H]++;
    }
    post_final_softcap(logits);
}

/* ---------------- batch recompute (verification) ---------------- */

/* T x columns against one weight read: x holds T*K floats, y T*N.  Falls back
 * to T single-column launches when the cubin lacks the T-column kernel or the
 * weight is F32. */
static void w_gemvN(const weight *w, CUdeviceptr x, CUdeviceptr y, int N, int K,
                    int T)
{
    /* Single-column large-vocab Q4_K stays within the tested 65536-row
     * chunks; the multi-column kernels grid-stride over all N, so T columns
     * share one weight read instead of T chunked passes. */
    if (w->ti->type == GGML_TYPE_Q4_K && N > 65536 && T == 1) {
        w_gemv(w, x, y, N, K);
        return;
    }
    CUfunction f = NULL;
    int is4 = w->ti->type == GGML_TYPE_Q4_K;
    int is6 = w->ti->type == GGML_TYPE_Q6_K;
    /* multi-x kernels share one weight read across T x-columns; LLM_MX=0
     * forces the per-column fallback */
    static int mx = -1;
    if (mx < 0) {
        const char *e = getenv("LLM_MX");
        mx = e ? atoi(e) : 1;
    }
    if (mx) {
        if (T == 2) {
            if (is4)
                f = q4_packed && f_q4k_gemv2r ? f_q4k_gemv2r : f_q4k_gemv2;
            else if (is6)
                f = q6_packed && f_q6k_gemv2r ? f_q6k_gemv2r : f_q6k_gemv2;
        } else if (T == 3) {
            if (is4)
                f = q4_packed && f_q4k_gemvc3r ? f_q4k_gemvc3r :
                    (N >= 8192 && K <= 2560 && f_q4k_gemvc3s1 ?
                     f_q4k_gemvc3s1 : f_q4k_gemvc3);
            else if (is6)
                f = q6_packed && f_q6k_gemvc3r ? f_q6k_gemvc3r : f_q6k_gemvc3;
        } else if (T == 6 || T == 7 || T == 8) {
            if (is4)
                f = T == 6 ? f_q4k_gemvc6r :
                    T == 7 ? f_q4k_gemvc7r : f_q4k_gemvc8r;
            else if (is6)
                f = T == 6 ? f_q6k_gemvc6r :
                    T == 7 ? f_q6k_gemvc7r : f_q6k_gemvc8r;
        }
    }
    if (!f) {
        for (int t = 0; t < T; t++)
            w_gemv(w, x + (size_t)t * K * 4, y + (size_t)t * N * 4, N, K);
        return;
    }
    CUdeviceptr wp = w->ptr;
    prof_cat = w == &w_emb || w == &w_output ? P_HEAD :
               w->ti->type == GGML_TYPE_Q4_K ? P_Q4K : P_Q6K;
    if (prof_on)
        prof_bytes[prof_cat] += (double)gguf_tensor_nbytes(w->ti);
    int warps = (N + 15) / 16;
    if (warps > gemv_warp_cap)
        warps = gemv_warp_cap;
    void *p[5] = { &wp, &x, &y, &N, &K };
    /* The register file is 64K per SM.  q6k_gemvc5r/6r need 130/136 registers,
     * so a 512-thread block would ask for 66.5K/69.6K and fail to launch; 256
     * threads keeps every multi-x kernel inside the budget. */
    int block = (warps == 128 && T <= 3) ? 512 : 256;
    launch1d(f, warps * 32, block, p);
}
static void w_gemv2(const weight *w, CUdeviceptr x, CUdeviceptr y, int N, int K)
{
    w_gemvN(w, x, y, N, K, 2);
}

/* q/k/v of two tokens: consecutive Q4_K weights share one launch (the
 * signature of the single column gemv3; x holds 2*K floats and each y 2*N).
 * Only these small launches gain from sharing: gate/up and Q6_K weights are
 * faster one two-column launch each. */
static void w_gemv2_qkv(const weight *const *w, const CUdeviceptr *y,
                        const int *N, CUdeviceptr x, int K)
{
    int i = 0;
    while (i < 3) {
        int j = i + 1;
        if (f_q4k_gemv3x2 && w[i]->ti->type == GGML_TYPE_Q4_K)
            while (j < 3 && w[j]->ti->type == GGML_TYPE_Q4_K)
                j++;
        if (j - i < 2) {
            w_gemv2(w[i], x, y[i], N[i], K);
            i++;
            continue;
        }
        CUdeviceptr W[3] = { 0, 0, 0 }, Y[3] = { 0, 0, 0 };
        int NN[3] = { 0, 0, 0 }, warps = 0;
        prof_cat = P_Q4K;
        for (int m = i; m < j; m++) {
            W[m - i] = w[m]->ptr;
            Y[m - i] = y[m];
            NN[m - i] = N[m];
            warps += (N[m] + 15) / 16;
            if (prof_on)
                prof_bytes[prof_cat] += (double)gguf_tensor_nbytes(w[m]->ti);
        }
        void *p[11] = { &W[0], &Y[0], &NN[0], &W[1], &Y[1], &NN[1],
                        &W[2], &Y[2], &NN[2], &x, &K };
        launch1d(f_q4k_gemv3x2, warps * 32, 256, p);
        i = j;
    }
}

/* rope of the query and key rows of T consecutive positions from pos0 */
static void k_rope_qk_rows(CUdeviceptr q, CUdeviceptr k, int T, int pos0)
{
    int hq = cfg->n_head, hk = cfg->n_head_kv;
    int rq = T * hq, rk = T * hk;
    if (!f_rope_qk) {
        k_rope(q, rq, hq, pos0);
        k_rope(k, rk, hk, pos0);
        return;
    }
    int cols = cfg->head_dim, neox = ad->rope != ROPE_PAIR;
    float base = cfg->rope_theta;
    CUdeviceptr ff = E.has_rope_freqs ? w_rope_freqs.ptr : 0;
    void *p[11] = { &q, &rq, &hq, &k, &rk, &hk, &cols, &pos0, &base, &ff,
                    &neox };
    prof_cat = P_ROPE;
    launch1d(f_rope_qk, (rq + rk) * (cols / 2), 64, p);
}

/* attention of T consecutive query rows: row t sees the KV rows up to
 * pos0 + t, all of them already in the cache */
static void k_gqa_rows(CUdeviceptr q, CUdeviceptr Kc, CUdeviceptr Vc,
                       CUdeviceptr out, int T, int pos0)
{
    int heads = cfg->n_head, kv = cfg->n_head_kv, hd = cfg->head_dim;
    if (!f_gqa_rows || E.attn_softcap > 0 || pos0 + T > 2048) {
        size_t QD = (size_t)heads * hd;
        for (int t = 0; t < T; t++)
            k_gqa(q + t * QD * 4, Kc, Vc, out + t * QD * 4, pos0 + t + 1);
        return;
    }
    int plen = pos0 + 1;
    float scale = att_scale;
    void *p[10] = { &q, &Kc, &Vc, &out, &heads, &kv, &hd, &plen,
                    &ctx_max, &scale };
    prof_cat = P_GQA;
    /* one 64-lane workgroup per (row, head) */
    launch1d(f_gqa_rows, T * heads * 64, 64, p);
}

/* s = a + b;  y = rmsnorm(s) * g   for T rows sharing the gain row.
 * s must not alias a or b: the fused kernel reads them again for y. */
static void k_add_rms_rows(CUdeviceptr a, CUdeviceptr b, CUdeviceptr s_,
                           CUdeviceptr g, CUdeviceptr y, int T, int cols)
{
    if (!f_add_rms_rows) {
        k_add(a, b, s_, T * cols);
        k_rms(s_, g, y, T, cols);
        return;
    }
    float eps = cfg->rms_eps;
    void *p[7] = { &a, &b, &s_, &g, &y, &cols, &eps };
    prof_cat = P_RMS;
    launch1d(f_add_rms_rows, T * 256, 256, p);
}

/* T embedding rows: copy all quantized rows into contiguous scratch first
 * (the D2D syncs then only wait on real prior work), decode in one launch */
static void emb_rows4(const int *toks, int T, CUdeviceptr y)
{
    int K = cfg->n_embd;
    int rb = (K / 256) * (w_emb.ti->type == GGML_TYPE_Q4_K ? 144 : 210);
    for (int t = 0; t < T; t++)
        CHECK(kuMemcpyDtoD(d_emb_src + (size_t)t * rb,
                           w_emb.ptr + (size_t)toks[t] * rb, (size_t)rb));
    int row = 0, nk = T * K;
    void *p[4] = { &d_emb_src, &y, &row, &nk };
    prof_cat = P_EMB;
    if (w_emb.ti->type == GGML_TYPE_Q4_K)
        launch1d(f_q4k_row, (T * K / 256) * 64, 64, p);
    else
        launch1d(f_q6k_row, T * K / 256, 64, p);
    k_mul(y, d_escale, y, T * K);
}

static void g4_ple_prepare(const int *toks, CUdeviceptr x, int T)
{
    int L = cfg->n_layers, P = g4_ple, LP = L * P, E_ = cfg->n_embd;
#ifdef LLM_HOST
    for (int t = 0; t < T; t++) {
        CUdeviceptr dst = g4ple + (size_t)t * LP * 4;
        const uint8_t *src = (const uint8_t *)(uintptr_t)w_ple_emb.ptr +
                             (size_t)toks[t] * (LP / 256) * 176;
        if (ggml_dequantize(GGML_TYPE_Q5_K, src, (float *)(uintptr_t)dst, LP) != 0)
            exit(1);
        k_mul(dst, d_ple_scale, dst, LP);
    }
#else
    size_t rb = (size_t)(LP / 256) * 176;
    for (int t = 0; t < T; t++)
        CHECK(kuMemcpyDtoD(d_ple_src + (size_t)t * rb,
                           w_ple_emb.ptr + (size_t)toks[t] * rb, rb));
    int row = 0, nk = T * LP;
    void *p[4] = { &d_ple_src, &g4ple, &row, &nk };
    prof_cat = P_EMB;
    launch1d(f_q5k_row, (T * LP / 256) * 64, 64, p);
    k_mul(g4ple, d_ple_scale, g4ple, T * LP);
#endif
    w_gemvN(&w_ple_proj, x, g4u, LP, E_, T);
    /* all T*L rows share the gain and eps; g4u/g4ple are [t][l][P] contiguous */
    k_rms_eps(g4u, w_ple_norm.ptr, g4u, T * L, P, cfg->rms_eps * E_);
    k_add(g4u, g4ple, g4u, T * LP);
}

/* g4 decode: fuse two same-type, same-x quantized GEMVs (k+v, gate+up) into
 * one 3-column launch; the third column is null (N2 == 0 keeps its group
 * count at 0, so that branch is never taken).  Falls back to two launches
 * when the types differ, the 3-column kernel is absent, or T > 1. */
static void w_gemv2_fused(const weight *wa, const weight *wb, CUdeviceptr x,
                          CUdeviceptr ya, CUdeviceptr yb, int N, int K, int T)
{
    if (T == 1 && N > 0 && wa->ti->type == wb->ti->type &&
        (wa->ti->type == GGML_TYPE_Q4_K || wa->ti->type == GGML_TYPE_Q6_K)) {
        int q4 = wa->ti->type == GGML_TYPE_Q4_K;
        int packed = q4 ? q4_packed : q6_packed;
        CUfunction f = q4 ? f_q4k_gemv3r : f_q6k_gemv3r;
        if (packed && f) {
            CUdeviceptr wpa = wa->ptr, wpb = wb->ptr, wnull = 0, ynull = 0;
            int n0 = N, n1 = N, n2 = 0;
            void *p[11] = { &wpa, &ya, &n0, &wpb, &yb, &n1,
                            &wnull, &ynull, &n2, &x, &K };
            prof_cat = q4 ? P_Q4K : P_Q6K;
            if (prof_on)
                prof_bytes[prof_cat] += 2.0 * (double)gguf_tensor_nbytes(wa->ti);
            int warps = (2 * N + 15) / 16;
            if (warps > gemv_warp_cap)
                warps = gemv_warp_cap;
            launch1d(f, warps * 32, 256, p);
            return;
        }
    }
    w_gemvN(wa, x, ya, N, K, T);
    w_gemvN(wb, x, yb, N, K, T);
}

/* g4 decode: fuse three same-type, same-x quantized GEMVs (q+k+v) into one
 * 3-column launch.  Falls back to separate launches when the types differ,
 * the 3-column kernel is absent, or T > 1. */
static void w_gemv3_fused(const weight *wa, const weight *wb,
                          const weight *wc, CUdeviceptr x,
                          CUdeviceptr ya, CUdeviceptr yb, CUdeviceptr yc,
                          int na, int nb, int K, int T)
{
    if (T == 1 && na > 0 && nb > 0 &&
        wa->ti->type == wb->ti->type && wa->ti->type == wc->ti->type &&
        (wa->ti->type == GGML_TYPE_Q4_K || wa->ti->type == GGML_TYPE_Q6_K)) {
        int q4 = wa->ti->type == GGML_TYPE_Q4_K;
        int packed = q4 ? q4_packed : q6_packed;
        CUfunction f = q4 ? f_q4k_gemv3r : f_q6k_gemv3r;
        if (packed && f) {
            CUdeviceptr wpa = wa->ptr, wpb = wb->ptr, wpc = wc->ptr;
            int n0 = na, n1 = nb, n2 = nb;
            void *p[11] = { &wpa, &ya, &n0, &wpb, &yb, &n1,
                            &wpc, &yc, &n2, &x, &K };
            prof_cat = q4 ? P_Q4K : P_Q6K;
            if (prof_on)
                prof_bytes[prof_cat] += (double)(gguf_tensor_nbytes(wa->ti) +
                                                 gguf_tensor_nbytes(wb->ti) +
                                                 gguf_tensor_nbytes(wc->ti));
            int warps = (na + 15) / 16 + 2 * ((nb + 15) / 16);
            if (warps > gemv_warp_cap)
                warps = gemv_warp_cap;
            launch1d(f, warps * 32, 256, p);
            return;
        }
    }
    w_gemvN(wa, x, ya, na, K, T);
    w_gemvN(wb, x, yb, nb, K, T);
    w_gemvN(wc, x, yc, nb, K, T);
}

static void g4_forward_device(const int *toks, int T, int pos0, int *out,
                              float *logitsN)
{
    int E_ = cfg->n_embd, FF = cfg->n_ff, L = cfg->n_layers, P = g4_ple;
    int nv = cfg->n_vocab, nh = cfg->n_head, nkv = cfg->n_head_kv;
    if (d_emb_src)
        emb_rows4(toks, T, bx);
    else
        for (int t = 0; t < T; t++) {
            emb_row(toks[t], bx + (size_t)t * E_ * 4);
            CUdeviceptr r = bx + (size_t)t * E_ * 4;
            k_mul(r, d_escale, r, E_);
        }
    g4_ple_prepare(toks, bx, T);
    CUdeviceptr xs = bx;
    k_rms(xs, w_attn_norm[0].ptr, bxn, T, E_);
    for (int l = 0; l < L; l++) {
        int hd = g4_layers[l].hd, QD = nh * hd, KD = nkv * hd;
        if (l < g4_producer) {
            CUdeviceptr bk = dK + (g4_kv_offset(l) + (size_t)pos0 * KD) * 4;
            CUdeviceptr bv = dV + (g4_kv_offset(l) + (size_t)pos0 * KD) * 4;
            w_gemv3_fused(&w_q[l], &w_k[l], &w_v[l], bxn, bq, bk, bv,
                          QD, KD, E_, T);
            k_rms(bq, w_q_norm[l].ptr, bq, T * nh, hd);
            k_rms(bk, w_k_norm[l].ptr, bk, T * nkv, hd);
            k_rms(bv, d_ones4, bv, T * nkv, hd);
            CUdeviceptr ff = g4_layers[l].swa ? 0 : w_rope_freqs.ptr;
            k_rope4(bk, T * nkv, nkv, pos0, hd, g4_layers[l].rope_base, ff);
        } else {
            w_gemvN(&w_q[l], bxn, bq, QD, E_, T);
            k_rms(bq, w_q_norm[l].ptr, bq, T * nh, hd);
        }
        CUdeviceptr ff = g4_layers[l].swa ? 0 : w_rope_freqs.ptr;
        k_rope4(bq, T * nh, nh, pos0, hd, g4_layers[l].rope_base, ff);
        int src = g4_layers[l].kv_source;
        if (f_gqa4_rows && T > 1 && pos0 + T <= 2048) {
            /* one launch for all T rows; the kernel clips each row's KV
             * range by the sliding window itself */
            CUdeviceptr kc = dK + g4_kv_offset(src) * 4;
            CUdeviceptr vc = dV + g4_kv_offset(src) * 4;
            int win = g4_layers[l].swa ? E.sliding_window : 0;
            float scale = 1.0f;
            void *p[11] = { &bq, &kc, &vc, &bao, &nh, &nkv, &hd, &pos0,
                            &ctx_max, &scale, &win };
            prof_cat = P_GQA;
            launch1d(f_gqa4_rows, T * nh * 64, 64, p);
        } else {
            for (int t = 0; t < T; t++) {
                int pos = pos0 + t;
                int start = g4_layers[l].swa && E.sliding_window > 0 &&
                            pos >= E.sliding_window ? pos - E.sliding_window + 1 : 0;
                CUdeviceptr kc = dK + (g4_kv_offset(src) + (size_t)start * KD) * 4;
                CUdeviceptr vc = dV + (g4_kv_offset(src) + (size_t)start * KD) * 4;
                k_gqa4(bq + (size_t)t * QD * 4, kc, vc,
                       bao + (size_t)t * QD * 4, hd, pos - start + 1);
            }
        }
        w_gemvN(&w_o[l], bao, bx2, E_, QD, T);
        k_rms_add(bx2, w_attn_post_norm[l].ptr, xs, bx2, T, E_);
        k_rms(bx2, w_ffn_norm[l].ptr, bxn2, T, E_);
        w_gemv2_fused(&w_gate[l], &w_up[l], bxn2, bg, bu, FF, E_, T);
        k_gelu_mul(bg, bu, bh, T * FF);
        w_gemvN(&w_down[l], bh, bf, E_, FF, T);
        CUdeviceptr xo = xs == bx ? bxm : bx;
        k_rms_add(bf, w_ffn_post_norm[l].ptr, bx2, xo, T, E_);
        w_gemvN(&w_inp_gate[l], xo, bg, P, E_, T);
        k_gelu_mul_rows(bg, g4u + (size_t)l * P * 4, bg, T, P, L * P);
        w_gemvN(&w_proj[l], bg, bxn, E_, P, T);
        /* the layer-end scale also produces the next layer's input norm
         * (out_norm after the last layer), saving one launch per layer */
        const weight *nn = l + 1 < L ? &w_attn_norm[l + 1] : &w_out_norm;
        k_rms_add_scale_norm(bxn, w_ple_post_norm[l].ptr, xo,
                             w_layer_scale[l].ptr, xo, nn->ptr, bxn, T, E_);
        xs = xo;
    }
    if (!out && !logitsN)
        return;
    const weight *head = w_output.ti ? &w_output : &w_emb;
    w_gemvN(head, bxn, bl, nv, E_, T);
    if (logitsN) {
        CHECK(kuMemcpyDtoH(logitsN, bl, (size_t)T * nv * 4));
        for (int t = 0; t < T; t++)
            post_final_softcap(logitsN + (size_t)t * nv);
        return;
    }
    for (int t = 0; t < T; t++) {
        CUdeviceptr lg = bl + (size_t)t * nv * 4;
        CUdeviceptr og = d_greedy2 + (size_t)t * sizeof(int);
        void *pa[3] = { &lg, &nv, &og };
        prof_cat = P_ARG;
        launch1d(f_argmax, 1024, 1024, pa);
    }
    CHECK(kuMemcpyDtoH(out, d_greedy2, (size_t)T * sizeof(int)));
}

static void step4(int tok, int pos, float *logits)
{
    int greedy = gpu_greedy && logits != NULL;
    g4_forward_device(&tok, 1, pos, greedy ? &greedy_tok : NULL,
                      greedy ? NULL : logits);
}

static void step4T(const int *toks, int T, int pos0, int *out, float *logitsN)
{
    g4_forward_device(toks, T, pos0, out, logitsN);
}

static void forward_batch4(const int *toks, int T, int pos0, float *logits)
{
    /* chunked multi-token steps share one weight read across up to 3 prompt
     * tokens; the last token stays single so logits keeps its one-row
     * contract and the greedy/sampling path is unchanged */
    int t = 0;
    while (t + 1 < T) {
        int n = T - 1 - t < 3 ? T - 1 - t : 3;
        step4T(toks + t, n, pos0 + t, NULL, NULL);
        t += n;
    }
    step4(toks[t], pos0 + t, logits);
}

/* T tokens through one weight read.  KV lands at pos0..pos0+T-1; the device
 * argmax of each column's logits goes to out[0..T-1].  The graph follows
 * step(): each residual add rides with the norm that consumes it. */
static void stepT(const int *toks, int T, int pos0, int *out, float *logitsN,
                 int want_head)
{
    if (is_g4()) {
        step4T(toks, T, pos0, out, logitsN);
        return;
    }
    int E_ = cfg->n_embd, FF = cfg->n_ff;
    int QD = cfg->n_head * cfg->head_dim, KD = cfg->n_head_kv * cfg->head_dim;
    for (int t = 0; t < T; t++)
        emb_row(toks[t], bx + (size_t)t * E_ * 4);
    if (ad->embd_scale) {
        /* d_escale holds one row: scaling T*E_ at once would read past it */
        for (int t = 0; t < T; t++) {
            CUdeviceptr r = bx + (size_t)t * E_ * 4;
            k_mul(r, d_escale, r, E_);
        }
    }
    k_rms(bx, w_attn_norm[0].ptr, bxn, T, E_);
    for (int l = 0; l < cfg->n_layers; l++) {
        CUdeviceptr bk = dK + ((size_t)l * kv_layer_stride() +
                               (size_t)pos0 * KD) * 4;
        CUdeviceptr bv = dV + ((size_t)l * kv_layer_stride() +
                               (size_t)pos0 * KD) * 4;
        if (ad->fused_qkv) {
            /* one packed weight: each column holds its q, k, v in a row */
            w_gemvN(&w_qkv[l], bxn, bqkv, QD + 2 * KD, E_, T);
            int R = QD + 2 * KD;
            for (int t = 0; t < T; t++) {
                CUdeviceptr src = bqkv + (size_t)t * R * 4;
                CHECK(kuMemcpyDtoD(bq + (size_t)t * QD * 4, src,
                                   (size_t)QD * 4));
                CHECK(kuMemcpyDtoD(bk + (size_t)t * KD * 4,
                                   src + (size_t)QD * 4, (size_t)KD * 4));
                CHECK(kuMemcpyDtoD(bv + (size_t)t * KD * 4,
                                   src + (size_t)(QD + KD) * 4,
                                   (size_t)KD * 4));
            }
        } else {
            /* k/v are produced straight into their two KV-cache slots */
            const weight *wq[3] = { &w_q[l], &w_k[l], &w_v[l] };
            CUdeviceptr yq[3] = { bq, bk, bv };
            int nq[3] = { QD, KD, KD };
            if (T == 2)
                w_gemv2_qkv(wq, yq, nq, bxn, E_);
            else
                for (int t = 0; t < 3; t++)
                    w_gemvN(wq[t], bxn, yq[t], nq[t], E_, T);
        }
        if (ad->qkv_bias) {
            for (int t = 0; t < T; t++) {
                k_add(bq + (size_t)t * QD * 4, w_qb[l].ptr,
                      bq + (size_t)t * QD * 4, QD);
                k_add(bk + (size_t)t * KD * 4, w_kb[l].ptr,
                      bk + (size_t)t * KD * 4, KD);
                k_add(bv + (size_t)t * KD * 4, w_vb[l].ptr,
                      bv + (size_t)t * KD * 4, KD);
            }
        }
        if (ad->qk_norm) {
            k_rms(bq, w_q_norm[l].ptr, bq, T * cfg->n_head, cfg->head_dim);
            k_rms(bk, w_k_norm[l].ptr, bk, T * cfg->n_head_kv, cfg->head_dim);
        }
        k_rope_qk_rows(bq, bk, T, pos0);
        k_gqa_rows(bq, dK + (size_t)l * kv_layer_stride() * 4,
                   dV + (size_t)l * kv_layer_stride() * 4, bao, T, pos0);
    w_gemvN(&w_o[l], bao, bx2, E_, QD, T);
        if (ad->post_norms)
            k_rms(bx2, w_attn_post_norm[l].ptr, bx2, T, E_);
        k_add_rms_rows(bx, bx2, bxm, w_ffn_norm[l].ptr, bxn2, T, E_);
        if (ad->fused_gate_up) {
            w_gemvN(&w_gate_up[l], bxn2, bgu, 2 * FF, E_, T);
            for (int t = 0; t < T; t++) {
                CUdeviceptr gx = bgu + (size_t)t * 2 * FF * 4;
                k_silu_mul(gx, gx + (size_t)FF * 4,
                           bh + (size_t)t * FF * 4, FF);
            }
        } else {
            w_gemvN(&w_gate[l], bxn2, bg, FF, E_, T);
            w_gemvN(&w_up[l], bxn2, bu, FF, E_, T);
            k_silu_mul(bg, bu, bh, T * FF);
        }
    w_gemvN(&w_down[l], bh, bf, E_, FF, T);
        if (ad->post_norms)
            k_rms(bf, w_ffn_post_norm[l].ptr, bf, T, E_);
        const weight *nn = l + 1 < cfg->n_layers ? &w_attn_norm[l + 1]
                                                 : &w_out_norm;
        k_add_rms_rows(bxm, bf, bx, nn->ptr, bxn, T, E_);
    }
    /* a prefill batch that is not the prompt's last token only fills the KV
     * cache: the output projection and the read-back are skipped, exactly as
     * step(tok, pos, NULL) does for a single token */
    if (!want_head)
        return;
    const weight *head = w_output.ti ? &w_output : &w_emb;
    w_gemvN(head, bxn, bl, cfg->n_vocab, E_, T);
    int nv = cfg->n_vocab;
    if (logitsN) {
        CHECK(kuMemcpyDtoH(logitsN, bl, (size_t)T * nv * 4));
        for (int t = 0; t < T; t++)
            post_final_softcap(logitsN + (size_t)t * nv);
        return;
    }
    for (int t = 0; t < T; t++) {
        CUdeviceptr lg = bl + (size_t)t * nv * 4;
        CUdeviceptr og = d_greedy2 + (size_t)t * sizeof(int);
        void *pa[3] = { &lg, &nv, &og };
        prof_cat = P_ARG;
        launch1d(f_argmax, 1024, 1024, pa);
    }
    CHECK(kuMemcpyDtoH(out, d_greedy2, (size_t)T * sizeof(int)));
}
static void step2(int tokA, int tokB, int pos0, int *out, float *logits2)
{
    int toks[2] = { tokA, tokB };
    stepT(toks, 2, pos0, out, logits2, 1);
}

/* Prompt-lookup draft: the token that followed the longest earlier copy of
 * the current suffix.  A multi-token step costs more than a single step, so a
 * proposal has to be right often enough to pay; the source reviews its record
 * every 8 proposals and asks for a longer match when too few were right.
 * The number of drafts is capped by the match length (best - 1): a weak
 * two-token match proposes one draft (the cheaper two-token verify), a longer
 * match proposes more.  This keeps the cost of a likely-wrong draft low. */
int llm_draft_lookup(void *user, const int *hist, int n, int *toks, int max_toks)
{
    llm_lookup *s = user;
    if (s->min_len < 2)
        s->min_len = 2;
    if (s->at > 0 && s->at < n) {
        s->tries++;
        s->hits += hist[s->at] == s->tok;
        if (s->tries >= 8) {
            if (s->hits * 3 < s->tries && s->min_len < LLM_LOOKUP_MAX)
                s->min_len++;
            s->tries = s->hits = 0;
        }
    }
    s->at = 0;
    int best = 0, at = -1;
    for (int i = n - 2; i >= s->min_len - 1; i--) {
        int len = 0;
        while (len < LLM_LOOKUP_MAX && len <= i &&
               hist[i - len] == hist[n - 1 - len])
            len++;
        if (len > best) {
            best = len;
            at = i + 1;
            if (len == LLM_LOOKUP_MAX)
                break;
        }
    }
    if (best < s->min_len)
        return 0;
    int cap = best - 1;
    if (cap > max_toks)
        cap = max_toks;
    int m = 0;
    while (m < cap && at + m < n)
        toks[m] = hist[at + m], m++;
    s->at = n;
    s->tok = toks[0];
    return m;
}

static void forward_batch(const int *toks, int T, float *logits)
{
    if (is_g4()) {
        forward_batch4(toks, T, 0, logits);
        return;
    }
    int E_ = cfg->n_embd, FF = cfg->n_ff;
    int QD = cfg->n_head * cfg->head_dim, KD = cfg->n_head_kv * cfg->head_dim;
    for (int t = 0; t < T; t++) {
        emb_row(toks[t], bx + (size_t)t * E_ * 4);
        if (ad->embd_scale)
            k_mul(bx + (size_t)t * E_ * 4, d_escale, bx + (size_t)t * E_ * 4, E_);
    }
    for (int l = 0; l < cfg->n_layers; l++) {
        k_rms(bx, w_attn_norm[l].ptr, bxn, T, E_);
        CUdeviceptr bk = dK + (size_t)l * kv_layer_stride() * 4;
        CUdeviceptr bv = dV + (size_t)l * kv_layer_stride() * 4;
        for (int t = 0; t < T; t++) {
            CUdeviceptr off = (size_t)t * E_ * 4;
            if (ad->fused_qkv) {
                w_gemv(&w_qkv[l], bxn + off, bqkv, QD + 2 * KD, E_);
                CHECK(kuMemcpyDtoD(bq + (size_t)t * QD * 4, bqkv,
                                   (size_t)QD * 4));
                CHECK(kuMemcpyDtoD(bk + (size_t)t * KD * 4,
                                   bqkv + (size_t)QD * 4, (size_t)KD * 4));
                CHECK(kuMemcpyDtoD(bv + (size_t)t * KD * 4,
                                   bqkv + (size_t)(QD + KD) * 4,
                                   (size_t)KD * 4));
            } else {
                w_gemv(&w_q[l], bxn + off, bq + (size_t)t * QD * 4, QD, E_);
                w_gemv(&w_k[l], bxn + off, bk + (size_t)t * KD * 4, KD, E_);
                w_gemv(&w_v[l], bxn + off, bv + (size_t)t * KD * 4, KD, E_);
            }
            if (ad->qkv_bias) {
                k_add(bq + (size_t)t * QD * 4, w_qb[l].ptr,
                      bq + (size_t)t * QD * 4, QD);
                k_add(bk + (size_t)t * KD * 4, w_kb[l].ptr,
                      bk + (size_t)t * KD * 4, KD);
                k_add(bv + (size_t)t * KD * 4, w_vb[l].ptr,
                      bv + (size_t)t * KD * 4, KD);
            }
        }
        if (ad->qk_norm) {
            k_rms(bq, w_q_norm[l].ptr, bq, T * cfg->n_head, cfg->head_dim);
            k_rms(bk, w_k_norm[l].ptr, bk, T * cfg->n_head_kv, cfg->head_dim);
        }
        k_rope(bq, T * cfg->n_head, cfg->n_head, 0);
        k_rope(bk, T * cfg->n_head_kv, cfg->n_head_kv, 0);
        for (int t = 0; t < T; t++) {
            k_gqa(bq + (size_t)t * QD * 4,
                  dK + (size_t)l * kv_layer_stride() * 4,
                  dV + (size_t)l * kv_layer_stride() * 4,
                  bao + (size_t)t * QD * 4, t + 1);
            w_gemv(&w_o[l], bao + (size_t)t * QD * 4,
                   bx2 + (size_t)t * E_ * 4, E_, QD);
        }
        if (ad->post_norms)
            k_rms(bx2, w_attn_post_norm[l].ptr, bx2, T, E_);
        k_add(bx, bx2, bx, T * E_);
        k_rms(bx, w_ffn_norm[l].ptr, bxn2, T, E_);
        for (int t = 0; t < T; t++) {
            CUdeviceptr ix = (size_t)t * E_ * 4, fx = (size_t)t * FF * 4;
            if (ad->fused_gate_up) {
                w_gemv(&w_gate_up[l], bxn2 + ix, bgu + (size_t)t * 2 * FF * 4,
                       2 * FF, E_);
            } else {
                w_gemv(&w_gate[l], bxn2 + ix, bg + fx, FF, E_);
                w_gemv(&w_up[l], bxn2 + ix, bu + fx, FF, E_);
            }
        }
        if (ad->fused_gate_up) {
            for (int t = 0; t < T; t++) {
                CUdeviceptr gx = bgu + (size_t)t * 2 * FF * 4;
                k_silu(gx, FF);
                k_mul(gx, gx + (size_t)FF * 4, bh + (size_t)t * FF * 4, FF);
            }
        } else {
            k_silu(bg, T * FF);
            k_mul(bg, bu, bh, T * FF);
        }
        for (int t = 0; t < T; t++) {
            CUdeviceptr ix = (size_t)t * E_ * 4, fx = (size_t)t * FF * 4;
            w_gemv(&w_down[l], bh + fx, bf + ix, E_, FF);
        }
        if (ad->post_norms)
            k_rms(bf, w_ffn_post_norm[l].ptr, bf, T, E_);
        k_add(bx, bf, bx, T * E_);
    }
    k_rms(bx, w_out_norm.ptr, bxn, T, E_);
    const weight *head = w_output.ti ? &w_output : &w_emb;
    for (int t = 0; t < T; t++)
        w_gemv(head, bxn + (size_t)t * E_ * 4,
               bl + (size_t)t * cfg->n_vocab * 4, cfg->n_vocab, E_);
    CHECK(kuMemcpyDtoH(logits, bl + (size_t)(T - 1) * cfg->n_vocab * 4,
                       (size_t)cfg->n_vocab * 4));
    post_final_softcap(logits);
}

/* ---------------- double-precision reference ----------------
 * Quantized weights are dequantized block-by-block from a lazy host cache;
 * accumulation is double.  All architecture flags mirror the device graph. */

static uint8_t *weight_host(weight *w)
{
    if (!w->host) {
        uint64_t nb = gguf_tensor_nbytes(w->ti);
        w->host = malloc((size_t)nb);
        if (!w->host || gguf_tensor_read(gguf, w->ti, 0, w->host, nb)) {
            printf("llm ref: cannot host %s\n", w->ti->name);
            exit(1);
        }
    }
    return w->host;
}

static void ref_w_gemv(weight *w, const double *x, double *y, int N, int K)
{
    const uint8_t *bytes = weight_host(w);
    uint32_t ts = ggml_type_size(w->ti->type);
    uint32_t bs = ggml_block_size(w->ti->type);
    int nb = K / (int)bs;
    float blk[256];
    for (int i = 0; i < N; i++) {
        double acc = 0;
        const uint8_t *row = bytes + (size_t)(i + w->row0) * nb * ts;
        for (int b = 0; b < nb; b++) {
            if (w->ti->type == GGML_TYPE_F32) {
                const float *f = (const float *)(row + (size_t)b * ts);
                for (uint32_t l = 0; l < bs; l++)
                    acc += (double)f[l] * x[b * bs + l];
            } else {
                ggml_dequantize(w->ti->type, row + (size_t)b * ts, blk, bs);
                for (uint32_t l = 0; l < bs; l++)
                    acc += (double)blk[l] * x[b * bs + l];
            }
        }
        y[i] = acc;
    }
}

static void ref_bias(weight *w, double *y, int N)
{
    const float *b = (const float *)weight_host(w);
    for (int i = 0; i < N; i++)
        y[i] += b[i];
}

static void ref_emb_row(int tok, double *y)
{
    int K = cfg->n_embd;
    const uint8_t *bytes = weight_host(&w_emb);
    uint32_t ts = ggml_type_size(w_emb.ti->type);
    uint32_t bs = ggml_block_size(w_emb.ti->type);
    int nb = K / (int)bs;
    const uint8_t *row = bytes + (size_t)tok * nb * ts;
    float blk[256];
    for (int b = 0; b < nb; b++) {
        if (w_emb.ti->type == GGML_TYPE_F32)
            memcpy(blk, row + (size_t)b * ts, (size_t)bs * 4);
        else
            ggml_dequantize(w_emb.ti->type, row + (size_t)b * ts, blk, bs);
        for (uint32_t l = 0; l < bs; l++)
            y[b * bs + l] = blk[l];
    }
    if (ad->embd_scale) {
        double s = sqrt((double)K);
        for (int j = 0; j < K; j++)
            y[j] *= s;
    }
}

static void ref_rms_eps(const double *x, weight *g, double *y,
                        int rows, int cols, double eps)
{
    const float *gamma = (const float *)weight_host(g);
    for (int r = 0; r < rows; r++) {
        double ss = 0;
        for (int j = 0; j < cols; j++)
            ss += x[r * cols + j] * x[r * cols + j];
        double inv = 1.0 / sqrt(ss / cols + eps);
        for (int j = 0; j < cols; j++) {
            double gm = gamma[j] + (ad->norm_plus_one ? 1.0 : 0.0);
            y[r * cols + j] = gm * x[r * cols + j] * inv;
        }
    }
}

static void ref_rms(const double *x, weight *g, double *y, int rows, int cols)
{
    ref_rms_eps(x, g, y, rows, cols, cfg->rms_eps);
}

static void ref_rope(double *x, int rows, int heads, int pos0)
{
    int cols = cfg->head_dim, half = cols / 2;
    const float *ff = E.has_rope_freqs ?
                      (const float *)weight_host(&w_rope_freqs) : NULL;
    for (int r = 0; r < rows; r++) {
        int pos = pos0 + r / heads;
        for (int j = 0; j < half; j++) {
            double freq = pow((double)cfg->rope_theta, -(double)(2 * j) / cols);
            if (ff)
                freq /= (double)ff[j];
            double ang = pos * freq;
            double c = cos(ang), s = sin(ang);
            int i0 = ad->rope == ROPE_PAIR ? 2 * j : j;
            int i1 = ad->rope == ROPE_PAIR ? 2 * j + 1 : j + half;
            double x0 = x[r * cols + i0], x1 = x[r * cols + i1];
            x[r * cols + i0] = x0 * c - x1 * s;
            x[r * cols + i1] = x0 * s + x1 * c;
        }
    }
}

static void ref_gqa(const double *q, const double *Kc, const double *Vc,
                    double *out, int plen)
{
    int hd = cfg->head_dim, kv = cfg->n_head_kv;
    double cap = E.attn_softcap;
    for (int h = 0; h < cfg->n_head; h++) {
        int kvh = h * kv / cfg->n_head;
        const double *qh = q + h * hd;
        double *scores = malloc((size_t)plen * sizeof(double));
        double m = -1e300, sum = 0;
        for (int p = 0; p < plen; p++) {
            const double *kp = Kc + ((size_t)p * kv + kvh) * hd;
            double s = 0;
            for (int d = 0; d < hd; d++)
                s += kp[d] * qh[d];
            s *= (double)att_scale;
            if (cap > 0)
                s = cap * tanh(s / cap);
            scores[p] = s;
            if (s > m)
                m = s;
        }
        for (int p = 0; p < plen; p++) {
            scores[p] = exp(scores[p] - m);
            sum += scores[p];
        }
        for (int d = 0; d < hd; d++) {
            double acc = 0;
            for (int p = 0; p < plen; p++)
                acc += scores[p] / sum * Vc[((size_t)p * kv + kvh) * hd + d];
            out[h * hd + d] = acc;
        }
        free(scores);
    }
}

static void ref_rms_one(const double *x, double *y, int rows, int cols)
{
    for (int r = 0; r < rows; r++) {
        double ss = 0;
        for (int j = 0; j < cols; j++)
            ss += x[r * cols + j] * x[r * cols + j];
        double inv = 1.0 / sqrt(ss / cols + (double)cfg->rms_eps);
        for (int j = 0; j < cols; j++)
            y[r * cols + j] = x[r * cols + j] * inv;
    }
}

static void ref_rope4(double *x, int rows, int heads, int pos0, int cols,
                      float base, const float *ff)
{
    int half = cols / 2;
    for (int r = 0; r < rows; r++) {
        int pos = pos0 + r / heads;
        for (int j = 0; j < half; j++) {
            double freq = pow((double)base, -(double)(2 * j) / cols);
            if (ff)
                freq /= ff[j];
            double ang = (float)pos * freq;
            double c = cos(ang), s = sin(ang);
            int row = r * cols;
            int i0 = row + j, i1 = row + j + half;
            double x0 = x[i0], x1 = x[i1];
            x[i0] = x0 * c - x1 * s;
            x[i1] = x0 * s + x1 * c;
        }
    }
}

static void ref_gqa4(const double *q, const double *Kc, const double *Vc,
                     double *out, int plen, int heads, int kv, int hd)
{
    for (int h = 0; h < heads; h++) {
        int kvh = h * kv / heads;
        const double *qh = q + h * hd;
        double *scores = malloc((size_t)plen * sizeof(double));
        double m = -1e300, sum = 0.0;
        for (int p = 0; p < plen; p++) {
            const double *kp = Kc + ((size_t)p * kv + kvh) * hd;
            double s = 0.0;
            for (int d = 0; d < hd; d++)
                s += kp[d] * qh[d];
            scores[p] = s;
            if (s > m)
                m = s;
        }
        for (int p = 0; p < plen; p++) {
            scores[p] = exp(scores[p] - m);
            sum += scores[p];
        }
        for (int d = 0; d < hd; d++) {
            double acc = 0.0;
            for (int p = 0; p < plen; p++)
                acc += scores[p] / sum * Vc[((size_t)p * kv + kvh) * hd + d];
            out[h * hd + d] = acc;
        }
        free(scores);
    }
}

static size_t g4_ref_kv_offset(int l, int T)
{
    size_t off = 0;
    for (int i = 0; i < l; i++)
        off += (size_t)T * cfg->n_head_kv * g4_layers[i].hd;
    return off;
}

static void ref_forward4(const int *toks, int T, double *logits)
{
    int E_ = cfg->n_embd, FF = cfg->n_ff, L = cfg->n_layers, P = g4_ple;
    int LP = L * P, nh = cfg->n_head, nkv = cfg->n_head_kv;
    int maxqd = nh * cfg->head_dim, maxkd = nkv * cfg->head_dim;
    double *rx = malloc((size_t)T * E_ * 8);
    double *rn = malloc((size_t)T * E_ * 8);
    double *rq = malloc((size_t)T * maxqd * 8);
    double *ra = malloc((size_t)T * maxqd * 8);
    double *rg = malloc((size_t)T * FF * 8);
    double *rh = malloc((size_t)T * FF * 8);
    double *rK = calloc((size_t)g4_producer * T * maxkd, sizeof(double));
    double *rV = calloc((size_t)g4_producer * T * maxkd, sizeof(double));
    double *ple = malloc((size_t)T * LP * 8);
    double *u = malloc((size_t)T * LP * 8);
    float *pf = malloc((size_t)LP * 4);
    if (!rx || !rn || !rq || !ra || !rg || !rh || !rK || !rV || !ple || !u || !pf)
        exit(1);
    for (int t = 0; t < T; t++) {
        ref_emb_row(toks[t], rx + (size_t)t * E_);
        const uint8_t *bytes = weight_host(&w_ple_emb);
        int nb = LP / 256;
        const uint8_t *row = bytes + (size_t)toks[t] * nb * 176;
        if (ggml_dequantize(GGML_TYPE_Q5_K, row, pf, LP) != 0)
            exit(1);
        for (int i = 0; i < LP; i++)
            ple[(size_t)t * LP + i] = pf[i] * sqrt((double)g4_ple / 2.0);
        ref_w_gemv(&w_ple_proj, rx + (size_t)t * E_, u + (size_t)t * LP, LP, E_);
        for (int l = 0; l < L; l++) {
            size_t off = (size_t)t * LP + l * P;
            ref_rms_eps(u + off, &w_ple_norm, u + off, 1, P,
                        (double)cfg->rms_eps * E_);
            for (int j = 0; j < P; j++)
                u[off + j] = u[off + j] * 0.7071067811865475244 + ple[off + j];
        }
    }
    for (int l = 0; l < L; l++) {
        int hd = g4_layers[l].hd, QD = nh * hd, KD = nkv * hd;
        ref_rms(rx, &w_attn_norm[l], rn, T, E_);
        for (int t = 0; t < T; t++) {
            double *x = rx + (size_t)t * E_;
            double *q = rq + (size_t)t * QD;
            double *a = ra + (size_t)t * QD;
            double *g = rg + (size_t)t * FF;
            double *h = rh + (size_t)t * FF;
            ref_w_gemv(&w_q[l], rn + (size_t)t * E_, q, QD, E_);
            ref_rms(q, &w_q_norm[l], q, nh, hd);
            if (l < g4_producer) {
                double *rk = rK + g4_ref_kv_offset(l, T) + (size_t)t * KD;
                double *rv = rV + g4_ref_kv_offset(l, T) + (size_t)t * KD;
                ref_w_gemv(&w_k[l], rn + (size_t)t * E_, rk, KD, E_);
                ref_w_gemv(&w_v[l], rn + (size_t)t * E_, rv, KD, E_);
                ref_rms(rk, &w_k_norm[l], rk, nkv, hd);
                ref_rms_one(rv, rv, nkv, hd);
                const float *ff = g4_layers[l].swa ? NULL :
                                  (const float *)weight_host(&w_rope_freqs);
                ref_rope4(rk, nkv, nkv, t, hd, g4_layers[l].rope_base, ff);
            }
            const float *ff = g4_layers[l].swa ? NULL :
                              (const float *)weight_host(&w_rope_freqs);
            ref_rope4(q, nh, nh, t, hd, g4_layers[l].rope_base, ff);
            int src = g4_layers[l].kv_source;
            int start = g4_layers[l].swa && E.sliding_window > 0 &&
                        t >= E.sliding_window ? t - E.sliding_window + 1 : 0;
            const double *kc = rK + g4_ref_kv_offset(src, T) + (size_t)start * KD;
            const double *vc = rV + g4_ref_kv_offset(src, T) + (size_t)start * KD;
            ref_gqa4(q, kc, vc, a, t - start + 1, nh, nkv, hd);
            ref_w_gemv(&w_o[l], a, rn + (size_t)t * E_, E_, QD);
            ref_rms(rn + (size_t)t * E_, &w_attn_post_norm[l],
                    rn + (size_t)t * E_, 1, E_);
            for (int j = 0; j < E_; j++)
                x[j] += rn[(size_t)t * E_ + j];
            ref_rms(x, &w_ffn_norm[l], rn + (size_t)t * E_, 1, E_);
            ref_w_gemv(&w_gate[l], rn + (size_t)t * E_, g, FF, E_);
            ref_w_gemv(&w_up[l], rn + (size_t)t * E_, h, FF, E_);
            for (int j = 0; j < FF; j++) {
                double v = g[j];
                g[j] = 0.5 * v * (1.0 + tanh(0.7978845608 * (v + 0.044715 * v * v * v))) * h[j];
            }
            ref_w_gemv(&w_down[l], g, rn + (size_t)t * E_, E_, FF);
            ref_rms(rn + (size_t)t * E_, &w_ffn_post_norm[l],
                    rn + (size_t)t * E_, 1, E_);
            for (int j = 0; j < E_; j++)
                x[j] += rn[(size_t)t * E_ + j];
            ref_w_gemv(&w_inp_gate[l], x, rn + (size_t)t * E_, P, E_);
            for (int j = 0; j < P; j++) {
                double v = rn[(size_t)t * E_ + j];
                rn[(size_t)t * E_ + j] = 0.5 * v *
                    (1.0 + tanh(0.7978845608 * (v + 0.044715 * v * v * v))) *
                    u[(size_t)t * LP + l * P + j];
            }
            ref_w_gemv(&w_proj[l], rn + (size_t)t * E_, g, E_, P);
            ref_rms(g, &w_ple_post_norm[l], g, 1, E_);
            const float *ls = (const float *)weight_host(&w_layer_scale[l]);
            for (int j = 0; j < E_; j++)
                x[j] = (x[j] + g[j]) * ls[0];
        }
    }
    ref_rms(rx, &w_out_norm, rn, T, E_);
    weight *head = w_output.ti ? &w_output : &w_emb;
    ref_w_gemv(head, rn + (size_t)(T - 1) * E_, logits, cfg->n_vocab, E_);
    if (E.final_softcap > 0) {
        float cap = E.final_softcap;
        for (int i = 0; i < cfg->n_vocab; i++)
            logits[i] = cap * tanh(logits[i] / cap);
    }
    free(rx); free(rn); free(rq); free(ra); free(rg); free(rh);
    free(rK); free(rV); free(ple); free(u); free(pf);
}

static void ref_forward(const int *toks, int T, double *logits)
{
    if (is_g4()) {
        ref_forward4(toks, T, logits);
        return;
    }
    int E_ = cfg->n_embd, FF = cfg->n_ff;
    int QD = cfg->n_head * cfg->head_dim, KD = cfg->n_head_kv * cfg->head_dim;
    int L = cfg->n_layers;
    double *rx = malloc((size_t)T * E_ * 8);
    double *rn = malloc((size_t)T * E_ * 8);
    double *rq = malloc((size_t)T * QD * 8);
    double *rk = malloc((size_t)T * KD * 8);
    double *rv = malloc((size_t)T * KD * 8);
    double *ra = malloc((size_t)T * QD * 8);
    double *rg = malloc((size_t)T * FF * 8);
    double *rh = malloc((size_t)T * FF * 8);
    double *rK = malloc((size_t)L * T * KD * 8);
    double *rV = malloc((size_t)L * T * KD * 8);
    for (int t = 0; t < T; t++)
        ref_emb_row(toks[t], rx + (size_t)t * E_);
    for (int l = 0; l < L; l++) {
        ref_rms(rx, &w_attn_norm[l], rn, T, E_);
        for (int t = 0; t < T; t++) {
            ref_w_gemv(&w_q[l], rn + (size_t)t * E_, rq + (size_t)t * QD, QD, E_);
            ref_w_gemv(&w_k[l], rn + (size_t)t * E_, rk + (size_t)t * KD, KD, E_);
            ref_w_gemv(&w_v[l], rn + (size_t)t * E_, rv + (size_t)t * KD, KD, E_);
            if (ad->qkv_bias) {
                ref_bias(&w_qb[l], rq + (size_t)t * QD, QD);
                ref_bias(&w_kb[l], rk + (size_t)t * KD, KD);
                ref_bias(&w_vb[l], rv + (size_t)t * KD, KD);
            }
        }
        if (ad->qk_norm) {
            ref_rms(rq, &w_q_norm[l], rq, T * cfg->n_head, cfg->head_dim);
            ref_rms(rk, &w_k_norm[l], rk, T * cfg->n_head_kv, cfg->head_dim);
        }
        ref_rope(rq, T * cfg->n_head, cfg->n_head, 0);
        ref_rope(rk, T * cfg->n_head_kv, cfg->n_head_kv, 0);
        memcpy(rK + (size_t)l * T * KD, rk, (size_t)T * KD * 8);
        memcpy(rV + (size_t)l * T * KD, rv, (size_t)T * KD * 8);
        for (int t = 0; t < T; t++) {
            ref_gqa(rq + (size_t)t * QD, rK + (size_t)l * T * KD,
                    rV + (size_t)l * T * KD, ra + (size_t)t * QD, t + 1);
            ref_w_gemv(&w_o[l], ra + (size_t)t * QD, rn + (size_t)t * E_, E_, QD);
            if (ad->post_norms)
                ref_rms(rn + (size_t)t * E_, &w_attn_post_norm[l],
                        rn + (size_t)t * E_, 1, E_);
            for (int j = 0; j < E_; j++)
                rx[(size_t)t * E_ + j] += rn[(size_t)t * E_ + j];
        }
        ref_rms(rx, &w_ffn_norm[l], rn, T, E_);
        for (int t = 0; t < T; t++) {
            ref_w_gemv(&w_gate[l], rn + (size_t)t * E_, rg + (size_t)t * FF, FF, E_);
            ref_w_gemv(&w_up[l], rn + (size_t)t * E_, rh + (size_t)t * FF, FF, E_);
            for (int j = 0; j < FF; j++) {
                double g = rg[(size_t)t * FF + j];
                rg[(size_t)t * FF + j] = g / (1.0 + exp(-g)) * rh[(size_t)t * FF + j];
            }
            ref_w_gemv(&w_down[l], rg + (size_t)t * FF, rn + (size_t)t * E_, E_, FF);
            if (ad->post_norms)
                ref_rms(rn + (size_t)t * E_, &w_ffn_post_norm[l],
                        rn + (size_t)t * E_, 1, E_);
            for (int j = 0; j < E_; j++)
                rx[(size_t)t * E_ + j] += rn[(size_t)t * E_ + j];
        }
    }
    ref_rms(rx, &w_out_norm, rn, T, E_);
    weight *head = w_output.ti ? &w_output : &w_emb;
    ref_w_gemv(head, rn + (size_t)(T - 1) * E_, logits, cfg->n_vocab, E_);
    if (E.final_softcap > 0) {
        double cap = E.final_softcap;
        for (int i = 0; i < cfg->n_vocab; i++)
            logits[i] = cap * tanh(logits[i] / cap);
    }
    free(rx); free(rn); free(rq); free(rk); free(rv); free(ra);
    free(rg); free(rh); free(rK); free(rV);
}

/* ---------------- device alloc / free ---------------- */

static int kv_alloc(int with_batch, int T)
{
    size_t kvn = (size_t)cfg->n_layers * kv_layer_stride();
    dK = allocf(kvn);
    dV = allocf(kvn);
    CHECK(kuMemsetD32(dK, 0, kvn));
    CHECK(kuMemsetD32(dV, 0, kvn));
    int E_ = cfg->n_embd, FF = cfg->n_ff;
    int QD = cfg->n_head * cfg->head_dim, KD = cfg->n_head_kv * cfg->head_dim;
    dx = allocf(E_); dxn = allocf(E_); dq = allocf(QD);
    dqkv = allocf(QD + 2 * KD);
    dao = allocf(QD); dao2 = allocf(E_); dx2 = allocf(E_);
    dxn2 = allocf(E_); dgate = allocf(FF); dup = allocf(FF);
    dgu = allocf(2 * FF); dhid = allocf(FF);
    dff = allocf(E_); dxa = allocf(E_); dxb = allocf(E_);
    dlogits = allocf(cfg->n_vocab);
    CHECK(kuMemAlloc(&d_greedy, sizeof(int)));
    CHECK(kuMemAlloc(&d_greedy2, 8 * sizeof(int)));
    d_ff_ones = upload_const(1.0f, cfg->head_dim / 2);
    /* scale rows tiled 8x so a flat T-row mul stays in bounds */
    d_escale = upload_const(sqrtf((float)E_), 8 * E_);
    /* row-lookup scratch: 8 contiguous rows so a T-token step copies all
     * rows first and decodes them in one launch; the huge embd/PLE
     * segments would otherwise pay a multi-ms attach per launch */
    if (!q4_packed && !q6_packed) {
        size_t rb = 0;
        if (w_emb.ti->type == GGML_TYPE_Q4_K)
            rb = (size_t)(E_ / 256) * 144;
        else if (w_emb.ti->type == GGML_TYPE_Q6_K)
            rb = (size_t)(E_ / 256) * 210;
        if (rb)
            CHECK(kuMemAlloc(&d_emb_src, (rb * 8 + 15) & ~(size_t)15));
    }
    if (is_g4()) {
        size_t pleb = (size_t)(cfg->n_layers * g4_ple / 256) * 176;
        CHECK(kuMemAlloc(&d_ple_src, (pleb * 8 + 15) & ~(size_t)15));
    }
    if (ad->rope == ROPE_PAIR && f_q4q6k_gemv3r_rope && q4_packed && q6_packed &&
        !ad->fused_qkv && !ad->qkv_bias && !ad->qk_norm) {
        int hd = cfg->head_dim, n = ctx_max * hd;
        const float *ff = E.has_rope_freqs ?
                          (const float *)weight_host(&w_rope_freqs) : NULL;
        float *h = malloc((size_t)n * 4);
        for (int pos = 0; pos < ctx_max; pos++) {
            for (int j = 0; j < hd / 2; j++) {
                float freq = powf(cfg->rope_theta, -(float)(2 * j) / hd);
                if (ff)
                    freq /= ff[j];
                float ang = (float)pos * freq;
                h[pos * hd + 2 * j] = cosf(ang);
                h[pos * hd + 2 * j + 1] = sinf(ang);
            }
        }
        d_rope_cs = allocf(n);
        CHECK(kuMemcpyHtoD(d_rope_cs, h, (size_t)n * 4));
        free(h);
    }
    if (with_batch) {
        bx = allocf((size_t)T * E_); bxn = allocf((size_t)T * E_);
        bq = allocf((size_t)T * QD);
        /* two-token verification writes T packed q/k/v rows at once */
        bqkv = allocf((size_t)T * (QD + 2 * KD));
        bao = allocf((size_t)T * QD);
        bx2 = allocf((size_t)T * E_); bxn2 = allocf((size_t)T * E_);
        bg = allocf((size_t)T * FF); bu = allocf((size_t)T * FF);
        bgu = allocf((size_t)T * 2 * FF);
        bh = allocf((size_t)T * FF); bf = allocf((size_t)T * E_);
        bl = allocf((size_t)T * cfg->n_vocab);
        bxm = allocf((size_t)T * E_);
    }
    if (is_g4()) {
        int LP = cfg->n_layers * g4_ple;
        g4ple = allocf((size_t)8 * LP);
        g4u = allocf((size_t)8 * LP);
        d_ple_scale = upload_const(sqrtf((float)g4_ple / 2.0f), 8 * LP);
        d_ones4 = upload_const(1.0f, cfg->n_head_kv * cfg->head_dim);
    }
    return 1;
}

static void dev_free(int with_batch)
{
    CUdeviceptr ps[] = { dK, dV, dx, dxn, dq, dqkv, dao, dao2, dx2, dxn2,
        dgate, dup, dgu, dhid, dff, dxa, dxb, dlogits, d_ff_ones, d_escale };
    for (size_t i = 0; i < sizeof(ps) / sizeof(ps[0]); i++)
        CHECK(kuMemFree(ps[i]));
    if (d_rope_cs) {
        CHECK(kuMemFree(d_rope_cs));
        d_rope_cs = 0;
    }
    if (d_emb_src) {
        CHECK(kuMemFree(d_emb_src));
        d_emb_src = 0;
    }
    if (d_ple_src) {
        CHECK(kuMemFree(d_ple_src));
        d_ple_src = 0;
    }
    if (with_batch) {
        CUdeviceptr bs[] = { bx, bxn, bq, bqkv, bao, bx2, bxn2, bg, bu,
            bgu, bh, bf, bl, bxm };
        for (size_t i = 0; i < sizeof(bs) / sizeof(bs[0]); i++)
            CHECK(kuMemFree(bs[i]));
    }
    if (is_g4()) {
        CHECK(kuMemFree(g4ple));
        CHECK(kuMemFree(g4u));
        CHECK(kuMemFree(d_ple_scale));
        CHECK(kuMemFree(d_ones4));
    }
}

static int kuda_setup(const char *cubin_path)
{
    const char *cap = getenv("KUDA_GEMV_WARPS");
    if (cap && *cap) {
        int v = atoi(cap);
        if (v < 16 || v > 2048) {
            printf("llm: KUDA_GEMV_WARPS must be 16..2048\n");
            return 0;
        }
        gemv_warp_cap = v;
        printf("llm: GEMV warp cap %d\n", v);
    }
    CHECK(kuInit(0));
    int ndev = 0;
    CHECK(kuDeviceGetCount(&ndev));
    if (ndev == 0) {
        printf("llm: no device\n");
        return 0;
    }
    CUdevice dev;
    CHECK(kuDeviceGet(&dev, 0));
    char name[128];
    CHECK(kuDeviceGetName(name, sizeof(name), dev));
    printf("llm: device 0: %s\n", name);
    if (!cap || !*cap) {
        int warp_size = 0;
        if (kuDeviceGetAttribute(&warp_size, KU_DEVICE_ATTRIBUTE_WARP_SIZE, dev) == KUDA_SUCCESS &&
            warp_size == 64)
            gemv_warp_cap = 1024;
    }
    CHECK(kuCtxCreate(&ctx_handle, 0, dev));
    CHECK(kuStreamCreate(&stream, KU_STREAM_DEFAULT));
    CHECK(kuModuleLoad(&mod_handle, cubin_path));
    CUmodule mod = mod_handle;
    CHECK(kuModuleGetFunction(&f_rms, mod, "rmsnorm"));
    CHECK(kuModuleGetFunction(&f_gemv, mod, "gemv"));
    CHECK(kuModuleGetFunction(&f_silu, mod, "silu"));
    CHECK(kuModuleGetFunction(&f_add, mod, "vec_add"));
    CHECK(kuModuleGetFunction(&f_mul, mod, "vec_mul"));
    const char *rope_name = ad->rope == ROPE_PAIR ? "rope_scaled" :
                            E.has_rope_freqs ? "rope_neox_scaled" : "rope_neox";
    CHECK(kuModuleGetFunction(&f_rope, mod, rope_name));
    CHECK(kuModuleGetFunction(&f_gqa, mod, "attention_decode_gqa"));
    if (E.attn_softcap > 0)
        CHECK(kuModuleGetFunction(&f_gqa_sc, mod, "attention_decode_gqa_sc"));
    static const struct { CUfunction *f; const char *name; } opt[] = {
        { &f_add_rms, "add_rmsnorm" }, { &f_silu_mul, "silu_mul" },
        { &f_rope_qk, "rope_qk" }, { &f_rope_plain, "rope_neox" },
        { &f_q4k_gemv3, "q4k_gemv3" },
        { &f_q6k_gemv3, "q6k_gemv3" }, { &f_gqa2, "attention_decode_gqa2" },
        { &f_q4k_gemvr, "q4k_gemvr" }, { &f_q4k_gemv3r, "q4k_gemv3r" },
        { &f_q4k_rowr, "q4k_rowr" }, { &f_q6k_gemvr, "q6k_gemvr" },
        { &f_q6k_gemv3r, "q6k_gemv3r" }, { &f_q6k_rowr, "q6k_rowr" },
        { &f_q4q6k_gemv3r, "q4q6k_gemv3r" },
        { &f_q4q6k_gemv3r_rope, "q4q6k_gemv3r_rope" },
        { &f_q4k_gemv3r_rope, "q4k_gemv3r_rope" },
        { &f_argmax, "argmax_f32" },
        { &f_q5k_row, "q5k_row" }, { &f_gelu, "gelu" },
        { &f_scale, "scale_f32" },
        { &f_gelu_mul, "gelu_mul" }, { &f_rms_add, "rms_add" },
        { &f_rms_add_scale, "rms_add_scale" },
        { &f_q4k_r8s1, "q4k_gemvr8s1" },
        { &f_gqa4_rows, "attention_decode_gqa4_rows" },
        { &f_rms_add_scale_norm, "rms_add_scale_norm" },
        { &f_gelu_mul_rows, "gelu_mul_rows" },
        { &f_gqa3, "attention_decode_gqa3" },
        { &f_qkv_an, "q4k_gemv3r_rope_an" },
        { &f_qkv46_an, "q4q6k_gemv3r_rope_an" },
        { &f_ffn_an, "q4k_ffn_an" },
        { &f_qkv_an_2560, "q4k_gemv3r_rope_an_2560" },
        { &f_qkv46_an_2560, "q4q6k_gemv3r_rope_an_2560" },
        { &f_ffn_an_2560, "q4k_ffn_an_2560" },
        { &f_q4k_gemv2, "q4k_gemv2" }, { &f_q6k_gemv2, "q6k_gemv2" },
        { &f_q4k_gemv3x2, "q4k_gemv3x2" },
        { &f_q4k_gemvc3, "q4k_gemvc3" }, { &f_q4k_gemvc3s1, "q4k_gemvc3s1" },
        { &f_q4k_gemv2r, "q4k_gemv2r" }, { &f_q4k_gemvc3r, "q4k_gemvc3r" },
        { &f_q4k_gemvc8r, "q4k_gemvc8r" },
        { &f_q6k_gemv2r, "q6k_gemv2r" }, { &f_q6k_gemvc3r, "q6k_gemvc3r" },
        { &f_q6k_gemvc8r, "q6k_gemvc8r" },
        { &f_q4k_gemvc6r, "q4k_gemvc6r" }, { &f_q4k_gemvc7r, "q4k_gemvc7r" },
        { &f_q4k_gemvc8r, "q4k_gemvc8r" },
        { &f_q6k_gemvc6r, "q6k_gemvc6r" }, { &f_q6k_gemvc7r, "q6k_gemvc7r" },
        { &f_q6k_gemvc8r, "q6k_gemvc8r" },
        { &f_q6k_gemvc3, "q6k_gemvc3" },
        { &f_add_rms_rows, "add_rmsnorm_rows" },
        { &f_gqa_rows, "attention_decode_gqa_rows" },
    };
    for (unsigned i = 0; i < sizeof(opt) / sizeof(opt[0]); i++)
        if (kuModuleGetFunction(opt[i].f, mod, opt[i].name) != KUDA_SUCCESS)
            *opt[i].f = NULL;
    q4_packed = f_q4k_gemvr && f_q4k_gemv3r && f_q4k_rowr;
    q6_packed = f_q6k_gemvr && f_q6k_gemv3r && f_q6k_rowr;
    CHECK(kuModuleGetFunction(&f_q4k_gemv, mod, "q4k_gemv"));
    CHECK(kuModuleGetFunction(&f_q6k_gemv, mod, "q6k_gemv"));
    CHECK(kuModuleGetFunction(&f_q4k_row, mod, "q4k_row"));
    CHECK(kuModuleGetFunction(&f_q6k_row, mod, "q6k_row"));
#ifdef LLM_HOST
    if (getenv("LLM_KUBLAS")) {
        if (cublasCreate(&g_cublas) == CUBLAS_STATUS_SUCCESS) {
            cublasSetStream(g_cublas, stream);
            use_kublas = 1;
            printf("llm: FP32 GEMV routed through libkublas\n");
        } else {
            printf("llm: LLM_KUBLAS set but cublas init failed; "
                   "using direct kernels\n");
        }
    }
#endif
    return 1;
}

/* ---------------- sampling ---------------- */

static uint64_t rng_state;

static double rng_next(void)
{
    uint64_t x = rng_state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng_state = x;
    return (double)(x * 0x2545F4914F6CDD1DULL >> 11) / 9007199254740992.0;
}

static int argmax(const float *x, int n)
{
    int best = 0;
    for (int i = 1; i < n; i++)
        if (x[i] > x[best])
            best = i;
    return best;
}

static const float *sort_logits;
static int idx_cmp(const void *a, const void *b)
{
    float x = sort_logits[*(const int *)a], y = sort_logits[*(const int *)b];
    return x > y ? -1 : x < y ? 1 : 0;
}

static int sample_token(float *logits, int n, const llm_params *p)
{
    if (p->temperature <= 0)
        return argmax(logits, n);
    float T = p->temperature;
    for (int i = 0; i < n; i++)
        logits[i] /= T;
    int *idx = NULL;
    int m = n;
    int need_sort = (p->top_k > 0 && p->top_k < n) ||
                    (p->top_p > 0 && p->top_p < 1.0f);
    if (need_sort) {
        idx = malloc((size_t)n * sizeof(int));
        for (int i = 0; i < n; i++)
            idx[i] = i;
        sort_logits = logits;
        qsort(idx, (size_t)n, sizeof(int), idx_cmp);
        if (p->top_k > 0 && p->top_k < m)
            m = p->top_k;
        if (p->top_p > 0 && p->top_p < 1.0f) {
            float mx = logits[idx[0]];
            double sum = 0;
            for (int i = 0; i < m; i++)
                sum += exp((double)(logits[idx[i]] - mx));
            double acc = 0;
            int keep = m;
            for (int i = 0; i < m; i++) {
                acc += exp((double)(logits[idx[i]] - mx)) / sum;
                if (acc >= (double)p->top_p) {
                    keep = i + 1;
                    break;
                }
            }
            m = keep;
        }
    }
    float mx = logits[idx ? idx[0] : argmax(logits, n)];
    double sum = 0;
    for (int i = 0; i < m; i++)
        sum += exp((double)(logits[idx ? idx[i] : i] - mx));
    double r = rng_next() * sum, acc = 0;
    int pick = idx ? idx[m - 1] : m - 1;
    for (int i = 0; i < m; i++) {
        int id = idx ? idx[i] : i;
        acc += exp((double)(logits[id] - mx));
        if (acc >= r) {
            pick = id;
            break;
        }
    }
    free(idx);
    return pick;
}

/* ---------------- generation ---------------- */

static int is_eos(int32_t id)
{
    for (int i = 0; i < E.n_eos; i++)
        if (E.eos_ids[i] == id)
            return 1;
    return 0;
}

static void resolve_eos(void)
{
    E.n_eos = 0;
    int eos = tok_eos(E.tok);
    if (eos >= 0)
        E.eos_ids[E.n_eos++] = eos;
    /* specials match atomically in tok_encode, so a marker alone yields
     * exactly one id when it exists in the vocab */
    for (int k = 0; ad->eos_marks[k] && E.n_eos < 8; k++) {
        int32_t id;
        if (tok_encode(E.tok, ad->eos_marks[k], &id, 1) == 1 && !is_eos(id))
            E.eos_ids[E.n_eos++] = id;
    }
}

static int generate_ids(const int32_t *ids, int n_ids, const llm_params *p,
                        llm_token_cb cb, void *user, llm_stats *st)
{
    memset(st, 0, sizeof(*st));
    st->prompt_tokens = n_ids;
    int max_new = p->max_tokens > 0 ? p->max_tokens : 64;
    if (n_ids <= 0 || n_ids + max_new > ctx_max) {
        printf("llm: prompt %d tokens + %d new > ctx %d\n",
               n_ids, max_new, ctx_max);
        return -1;
    }
    rng_state = p->seed ? p->seed : 0x9E3779B97F4A7C15ULL;
    gpu_greedy = p->temperature <= 0 && f_argmax != NULL;
    float *logits = malloc((size_t)cfg->n_vocab * 4);
    if (!logits)
        return -1;
    int pos = 0;
    double t0 = now_ms();
    if (is_g4()) {
        /* every prompt token except the last rides a multi-token step;
         * only the final token needs the single-column logits path */
        const char *pb4 = getenv("LLM_PB");
        int cap4 = pb4 ? atoi(pb4) : 8;
        if (cap4 < 1) cap4 = 1;
        if (cap4 > 8) cap4 = 8;
        int i = 0;
        while (i + 1 < n_ids) {
            int n = n_ids - 1 - i < cap4 ? n_ids - 1 - i : cap4;
            step4T(ids + i, n, i, NULL, NULL);
            i += n;
        }
        step4(ids[i], i, logits);
        pos = n_ids;
    } else {
        /* LLM_PB>1 rides every prompt token but the last on a multi-token
         * step so a whole chunk shares one weight read.  LLM_PB=1 (default)
         * keeps the single-token loop, whose graph fuses q/k/v and rope. */
        const char *pb = getenv("LLM_PB");
        int cap = pb ? atoi(pb) : 8;
        if (cap < 1) cap = 1;
        if (cap > 8) cap = 8;
        if (cap == 1) {
            for (int i = 0; i < n_ids; i++)
                step(ids[i], pos++, i + 1 < n_ids ? NULL : logits);
        } else {
            int i = 0;
            while (i + 1 < n_ids) {
                int n = n_ids - 1 - i < cap ? n_ids - 1 - i : cap;
                stepT(ids + i, n, pos + i, NULL, NULL, 0);
                i += n;
            }
            step(ids[i], pos + i, logits);
            pos = n_ids;
        }
    }
    st->prefill_ms = now_ms() - t0;
    /* speculative decode: a drafted next token is verified in the same weight
     * read as the token being emitted.  Greedy only - sampling needs the
     * logits. */
    int spec_on = p->draft && gpu_greedy && f_q4k_gemv2 && f_q6k_gemv2;
    /* LLM_SPEC_K drafts per step: 1 -> two-token verify, 2 -> three-token */
    const char *sk = getenv("LLM_SPEC_K");
    int spec_k = sk ? atoi(sk) : 1;
    if (spec_k < 1) spec_k = 1;
    if (spec_k > 2 || !f_q4k_gemvc3 || !f_q6k_gemvc3) spec_k = 1;
    int *hist = malloc((size_t)(n_ids + max_new + 2) * sizeof(int));
    int nh = 0;
    if (hist)
        for (int i = 0; i < n_ids; i++)
            hist[nh++] = ids[i];
    else
        spec_on = 0;
    int pend[4], npend = 0;   /* tokens already verified, not yet emitted */

    /* accumulated output for stop-string matching; with stop strings we
     * hold back max_stop-1 bytes so a stop spanning tokens is caught
     * before its tail is emitted */
    size_t out_cap = 4096, out_len = 0, sent = 0;
    char *out = malloc(out_cap);
    out[0] = 0;
    size_t max_stop = 0;
    for (int i = 0; i < p->n_stop; i++) {
        size_t l = strlen(p->stop[i]);
        if (l > max_stop)
            max_stop = l;
    }
    int first_piece = 1;
    st->finish = LLM_FINISH_LENGTH;
    double t_dec = 0;
    for (int t = 0; t < max_new; t++) {
        double ts0 = prof_on ? now_ms() : 0;
        int tok;
        if (npend > 0) {
            tok = pend[0];
            for (int i = 1; i < npend; i++)
                pend[i - 1] = pend[i];
            npend--;
        } else {
            tok = gpu_greedy ? greedy_tok
                             : sample_token(logits, cfg->n_vocab, p);
        }
        if (hist)
            hist[nh++] = tok;
        if (p->out_ids && p->n_out_ids &&
            *p->n_out_ids < p->out_ids_cap)
            p->out_ids[(*p->n_out_ids)++] = tok;
        double ts1 = prof_on ? now_ms() : 0;
        if (!ignore_eos && is_eos(tok)) {
            st->finish = LLM_FINISH_STOP;
            break;
        }
        char piece[512];
        int32_t tid = tok;
        int pl = E.tok ? tok_decode(E.tok, &tid, 1, piece, sizeof(piece)) : 0;
        if (pl < 0)
            pl = 0;
        /* SPM completions start with an escaped leading space */
        char *emit = piece;
        if (first_piece && E.tok && tok_is_spm(E.tok) && pl > 0 && piece[0] == ' ') {
            emit++;
            pl--;
        }
        first_piece = 0;
        if (out_len + (size_t)pl + 1 > out_cap) {
            while (out_len + (size_t)pl + 1 > out_cap)
                out_cap *= 2;
            out = realloc(out, out_cap);
        }
        memcpy(out + out_len, emit, (size_t)pl);
        out_len += (size_t)pl;
        out[out_len] = 0;
        st->gen_tokens++;
        int done = 0;
        if (max_stop) {
            for (int i = 0; i < p->n_stop; i++) {
                char *hit = strstr(out, p->stop[i]);
                if (hit) {
                    size_t h = (size_t)(hit - out);
                    if (cb && h > sent) {
                        char save = out[h];
                        out[h] = 0;
                        cb(out + sent, tok, user);
                        out[h] = save;
                    }
                    out_len = h;
                    out[h] = 0;
                    sent = h;
                    st->finish = LLM_FINISH_STOP;
                    done = 1;
                    break;
                }
            }
        }
        if (done)
            break;
        size_t safe = max_stop && out_len >= max_stop ?
                      out_len - (max_stop - 1) : out_len;
        if (cb && safe > sent) {
            char save = out[safe];
            out[safe] = 0;
            int ab = cb(out + sent, tok, user);
            out[safe] = save;
            sent = safe;
            if (ab) {
                st->finish = LLM_FINISH_ABORT;
                done = 1;
            }
        }
        if (done)
            break;
        if (t + 1 < max_new) {
            if (prof_on) {
                prof_ms[P_ARG] += ts1 - ts0;
                prof_cnt[P_ARG]++;
                prof_ms[P_SMP] += now_ms() - ts1;
                prof_cnt[P_SMP]++;
            }
            double ts = now_ms();
            if (npend > 0) {
                /* successors already verified by an earlier multi-token step */
                st->decode_steps++;
                continue;
            }
            int d[2], toks[3], r[3];
            int m = spec_on ? p->draft(p->draft_user, hist, nh, d, spec_k) : 0;
            if (m > spec_k) m = spec_k;
            if (m >= 1 && pos + m + 1 <= ctx_max) {
                toks[0] = tok;
                for (int i = 0; i < m; i++)
                    toks[i + 1] = d[i];
                st->spec_drafts += m;
                stepT(toks, m + 1, pos, r, NULL, 1);
                /* accept the longest correct prefix of drafts; r[j] is the
                 * bonus (all accepted) or the correction (first mismatch) */
                int j = 0;
                while (j < m && r[j] == d[j])
                    j++;
                st->spec_accepted += j;
                for (int i = 0; i < j; i++)
                    pend[npend++] = d[i];
                pend[npend++] = r[j];
                /* KV of columns 0..j is correct; later slots are stale and
                 * the next step overwrites them */
                pos += j + 1;
            } else {
                step(tok, pos++, logits);
            }
            t_dec += now_ms() - ts;
            st->decode_steps++;
        }
    }
    free(hist);
    if (st->finish != LLM_FINISH_ABORT && cb && out_len > sent)
        cb(out + sent, -1, user);
    st->decode_ms = t_dec;
    free(out);
    free(logits);
    if (prof_on)
        prof_report();
    return 0;
}

/* ---------------- public API ---------------- */

const llm_cfg *llm_config(const llm_engine *e)
{
    (void)e;
    return &E.cfg;
}

const char *llm_arch(const llm_engine *e)
{
    (void)e;
    return ad ? ad->arch : "?";
}

const char *llm_name(const llm_engine *e)
{
    (void)e;
    const char *n = gguf ? gguf_str(gguf, "general.name") : NULL;
    return n ? n : "?";
}

int llm_ctx(const llm_engine *e)
{
    (void)e;
    return ctx_max;
}

int llm_chat_style(const llm_engine *e)
{
    (void)e;
    return E.chat_style;
}

tok *llm_tokenizer(llm_engine *e)
{
    (void)e;
    if (!E.tok && gguf) {
        E.tok = tok_load(gguf);
        if (E.tok)
            resolve_eos();
    }
    return E.tok;
}

static int chat_style_detect(void)
{
    if (strcmp(ad->arch, "llama") == 0) {
        /* Llama-3 header format vs Llama-2/TinyLlama ChatML */
        const gguf_kv *kt = gguf_kv_find(gguf, "tokenizer.ggml.tokens");
        if (kt && kt->type == GGUF_TYPE_ARRAY) {
            char **toks = (char **)kt->v.arr.data;
            for (uint64_t i = 0; i < kt->v.arr.count; i++)
                if (strcmp(toks[i], "<|start_header_id|>") == 0)
                    return TOK_CHAT_LLAMA3;
        }
        return TOK_CHAT_CHATML;
    }
    return ad->chat;
}

/* Compare the multi-x kernel against the known-good single-column kernel on
 * the same weights and x, per column.  Diagnostic only (LLM_MXCHECK=1). */
static void mx_check(void)
{
    const weight *w = NULL;
    int N = 0, K = cfg->n_embd;
    for (int l = 0; l < cfg->n_layers && !w; l++)
        if (w_q[l].ti && w_q[l].ti->type == GGML_TYPE_Q4_K) {
            w = &w_q[l];
            N = cfg->n_head * cfg->head_dim;
        }
    if (!w || !f_q4k_gemvc3r || !f_q4k_gemvr) {
        printf("mxcheck: unavailable (w=%p c3r=%p gemvr=%p)\n",
               (void *)w, (void *)f_q4k_gemvc3r, (void *)f_q4k_gemvr);
        return;
    }
    const int T = 3;
    size_t nx = (size_t)T * K, ny = (size_t)T * N;
    float *hx = malloc(nx * 4), *ha = malloc(ny * 4), *hb = malloc(ny * 4);
    CUdeviceptr dx = allocf(nx), ya = allocf(ny), yb = allocf(ny);
    if (!hx || !ha || !hb || !dx || !ya || !yb) {
        printf("mxcheck: alloc failed\n");
        return;
    }
    for (size_t i = 0; i < nx; i++)
        hx[i] = 0.5f * sinf(0.013f * (float)i) + 0.25f * cosf(0.0071f * (float)i);
    CHECK(kuMemcpyHtoD(dx, hx, nx * 4));
    CUdeviceptr wp = w->ptr;
    int warps = (N + 15) / 16;
    if (warps > gemv_warp_cap)
        warps = gemv_warp_cap;
    int block = warps == 128 ? 512 : 256;
    void *p[5] = { &wp, &dx, &ya, &N, &K };
    prof_cat = P_Q4K;
    launch1d(f_q4k_gemvc3r, warps * 32, block, p);
    for (int c = 0; c < T; c++) {
        CUdeviceptr xc = dx + (size_t)c * K * 4;
        CUdeviceptr yc = yb + (size_t)c * N * 4;
        void *q[5] = { &wp, &xc, &yc, &N, &K };
        launch1d(f_q4k_gemvr, warps * 32, block, q);
    }
    CHECK(kuMemcpyDtoH(ha, ya, ny * 4));
    CHECK(kuMemcpyDtoH(hb, yb, ny * 4));
    for (int c = 0; c < T; c++) {
        double worst = 0.0, ref = 0.0;
        int wi = -1, nz = 0;
        for (int i = 0; i < N; i++) {
            double a = ha[(size_t)c * N + i], b = hb[(size_t)c * N + i];
            double d = a > b ? a - b : b - a;
            if (d > worst) { worst = d; wi = i; }
            if (a != 0.0f) nz++;
            if (b > ref) ref = b;
            if (-b > ref) ref = -b;
        }
        printf("mxcheck: col %d  N=%d K=%d  maxdiff=%.6g (row %d)  "
               "rel=%.3g  nonzero=%d  refmax=%.6g\n",
               c, N, K, worst, wi, ref > 0 ? worst / ref : 0.0, nz, ref);
    }
    if (f_q4k_gemvc8r) {
        const int T8 = 8;
        size_t nx8 = (size_t)T8 * K, ny8 = (size_t)T8 * N;
        float *h8 = malloc(ny8 * 4);
        float *hx8 = malloc(nx8 * 4);
        CUdeviceptr x8 = allocf(nx8), y8 = allocf(ny8);
        if (h8 && hx8 && x8 && y8) {
            for (size_t i = 0; i < nx8; i++)
                hx8[i] = 0.5f * sinf(0.013f * (float)i) + 0.25f * cosf(0.0071f * (float)i);
            CHECK(kuMemcpyHtoD(x8, hx8, nx8 * 4));
            float *hr8 = malloc(ny8 * 4);
            CUdeviceptr yr8 = allocf(ny8);
            void *p8[5] = { &wp, &x8, &y8, &N, &K };
            launch1d(f_q4k_gemvc8r, warps * 32, 256, p8);
            for (int c = 0; c < T8; c++) {
                CUdeviceptr xc = x8 + (size_t)c * K * 4;
                CUdeviceptr yc = yr8 + (size_t)c * N * 4;
                void *q8[5] = { &wp, &xc, &yc, &N, &K };
                launch1d(f_q4k_gemvr, warps * 32, block, q8);
            }
            CHECK(kuMemcpyDtoH(h8, y8, ny8 * 4));
            if (hr8 && yr8)
                CHECK(kuMemcpyDtoH(hr8, yr8, ny8 * 4));
            for (int c = 0; c < T8; c++) {
                double worst = 0.0;
                int wi = -1;
                for (int i = 0; i < N; i++) {
                    double a = h8[(size_t)c * N + i];
                    double b = hr8 ? hr8[(size_t)c * N + i] : 0.0;
                    double d = a > b ? a - b : b - a;
                    if (d > worst) { worst = d; wi = i; }
                }
                printf("mxcheck: T=8 col %d  maxdiff=%.6g (row %d)\n", c, worst, wi);
            }
            if (hr8) free(hr8);
            if (yr8) kuMemFree(yr8);
        }
        if (h8) free(h8);
        if (hx8) free(hx8);
        if (x8) kuMemFree(x8);
        if (y8) kuMemFree(y8);
    }
    /* the same check on a Q6_K weight (packed), against f_q6k_gemvr */
    if (f_q6k_gemvc3r && f_q6k_gemvr) {
        const weight *w6 = NULL;
        int N6 = 0, K6 = cfg->n_embd;
        for (int l = 0; l < cfg->n_layers && !w6; l++)
            if (w_down[l].ti && w_down[l].ti->type == GGML_TYPE_Q6_K) {
                w6 = &w_down[l];
                N6 = cfg->n_embd;
                K6 = cfg->n_ff;
            }
        if (w6) {
            size_t nx6 = (size_t)3 * K6, ny6 = (size_t)3 * N6;
            float *h6 = malloc(ny6 * 4), *hr6 = malloc(ny6 * 4);
            float *hx6 = malloc(nx6 * 4);
            CUdeviceptr x6 = allocf(nx6), y6 = allocf(ny6), yr6 = allocf(ny6);
            if (h6 && hr6 && hx6 && x6 && y6 && yr6) {
                for (size_t i = 0; i < nx6; i++)
                    hx6[i] = 0.5f * sinf(0.013f * (float)i) +
                             0.25f * cosf(0.0071f * (float)i);
                CHECK(kuMemcpyHtoD(x6, hx6, nx6 * 4));
                CUdeviceptr wp6 = w6->ptr;
                int w6w = (N6 + 15) / 16;
                if (w6w > gemv_warp_cap) w6w = gemv_warp_cap;
                int b6 = w6w == 128 ? 512 : 256;
                void *p6[5] = { &wp6, &x6, &y6, &N6, &K6 };
                launch1d(f_q6k_gemvc3r, w6w * 32, b6, p6);
                for (int c = 0; c < 3; c++) {
                    CUdeviceptr xc = x6 + (size_t)c * K6 * 4;
                    CUdeviceptr yc = yr6 + (size_t)c * N6 * 4;
                    void *q6[5] = { &wp6, &xc, &yc, &N6, &K6 };
                    launch1d(f_q6k_gemvr, w6w * 32, b6, q6);
                }
                CHECK(kuMemcpyDtoH(h6, y6, ny6 * 4));
                CHECK(kuMemcpyDtoH(hr6, yr6, ny6 * 4));
                for (int c = 0; c < 3; c++) {
                    double worst = 0.0;
                    int wi = -1;
                    for (int i = 0; i < N6; i++) {
                        double a = h6[(size_t)c * N6 + i];
                        double b = hr6[(size_t)c * N6 + i];
                        double d = a > b ? a - b : b - a;
                        if (d > worst) { worst = d; wi = i; }
                    }
                    printf("mxcheck: Q6K T=3 col %d  N=%d K=%d  maxdiff=%.6g (row %d)\n",
                           c, N6, K6, worst, wi);
                }
            }
            if (h6) free(h6);
            if (hr6) free(hr6);
            if (hx6) free(hx6);
            if (x6) kuMemFree(x6);
            if (y6) kuMemFree(y6);
            if (yr6) kuMemFree(yr6);
        } else {
            printf("mxcheck: no Q6_K weight found\n");
        }
    }
    /* the same template at T=1 against the same reference: isolates a defect
     * in t4_runT's structure from one in the multi-column loop */
    free(hx); free(ha); free(hb);
    kuMemFree(dx); kuMemFree(ya); kuMemFree(yb);
}

llm_engine *llm_load(const char *gguf_path, const char *cubin_path, int ctx)
{
    if (e_loaded) {
        printf("llm: one model per process (call llm_free first)\n");
        return NULL;
    }
    memset(&E, 0, sizeof(E));
    gpu_greedy = 0;
    greedy_tok = 0;
    gguf = gguf_open(gguf_path);
    if (!gguf) {
        printf("llm: cannot parse GGUF: %s\n", gguf_path);
        return NULL;
    }
    E.gguf = gguf;
    const char *arch = gguf_str(gguf, "general.architecture");
    ad = NULL;
    if (arch)
        for (size_t i = 0; i < sizeof(archs) / sizeof(archs[0]); i++)
            if (strcmp(arch, archs[i].arch) == 0)
                ad = &archs[i];
    if (!ad) {
        printf("llm: unsupported architecture '%s'\n", arch ? arch : "?");
        gguf_close(gguf);
        gguf = NULL;
        return NULL;
    }
    E.ad = ad;
    cfg = &E.cfg;
    if (!cfg_read() || !g4_config() || !weights_bind()) {
        gguf_close(gguf);
        gguf = NULL;
        return NULL;
    }
    E.chat_style = chat_style_detect();
    ctx_max = ctx > 0 ? ctx : cfg->ctx_len;
    if (ctx_max > cfg->ctx_len)
        ctx_max = cfg->ctx_len;
    if (ctx <= 0 && ctx_max > 2048)
        ctx_max = 2048;   /* fp32 KV default cap; explicit ctx overrides */
    if (!is_g4() && E.sliding_window > 0 && ctx_max > E.sliding_window)
        ctx_max = E.sliding_window;
    E.ctx_max = ctx_max;
    E.att_scale = att_scale;
    printf("llm: %s | arch %s | %d layers | embd %d | heads %d/%d hd %d | "
           "vocab %d | ctx %d\n",
           llm_name(NULL), ad->arch, cfg->n_layers, cfg->n_embd,
           cfg->n_head, cfg->n_head_kv, cfg->head_dim, cfg->n_vocab, ctx_max);
    if (!kuda_setup(cubin_path)) {
        gguf_close(gguf);
        gguf = NULL;
        return NULL;
    }
#ifndef LLM_HOST
    if (is_g4() && (!f_q5k_row || !f_gelu || !f_scale || !f_rope_plain)) {
        printf("llm: gemma4 requires q5k_row, gelu, scale_f32 and rope_neox kernels\n");
        gguf_close(gguf);
        gguf = NULL;
        return NULL;
    }
#endif
    if (!kv_alloc(1, 8) || !weights_upload()) {
        gguf_close(gguf);
        gguf = NULL;
        return NULL;
    }
    if (getenv("LLM_MXCHECK"))
        mx_check();
    e_loaded = 1;
    return &E;
}

void llm_free(llm_engine *e)
{
    (void)e;
    if (!e_loaded)
        return;
    dev_free(1);
    CHECK(kuStreamDestroy(stream));
    CHECK(kuModuleUnload(mod_handle));
    CHECK(kuCtxDestroy(ctx_handle));
#define FREEW(arr) do { \
        if (arr) { \
            for (int l = 0; l < cfg->n_layers; l++) \
                free(arr[l].host); \
            free(arr); \
            arr = NULL; \
        } \
    } while (0)
    FREEW(w_attn_norm); FREEW(w_q); FREEW(w_k); FREEW(w_v); FREEW(w_o);
    FREEW(w_qkv); FREEW(w_qb); FREEW(w_kb); FREEW(w_vb);
    FREEW(w_q_norm); FREEW(w_k_norm);
    FREEW(w_ffn_norm); FREEW(w_gate); FREEW(w_up); FREEW(w_down);
    FREEW(w_gate_up); FREEW(w_attn_post_norm); FREEW(w_ffn_post_norm);
    FREEW(w_inp_gate); FREEW(w_proj); FREEW(w_ple_post_norm); FREEW(w_layer_scale);
#undef FREEW
    free(w_emb.host); free(w_out_norm.host);
    free(w_output.host); free(w_rope_freqs.host);
    free(w_ple_emb.host); free(w_ple_proj.host); free(w_ple_norm.host);
    w_emb.host = w_out_norm.host = w_output.host = w_rope_freqs.host = NULL;
    w_ple_emb.host = w_ple_proj.host = w_ple_norm.host = NULL;
    if (E.tok)
        tok_free(E.tok);
    gguf_close(gguf);
    gguf = NULL;
    memset(&E, 0, sizeof(E));
    e_loaded = 0;
}

int llm_chat(llm_engine *e, const tok_msg *msgs, int n,
             const llm_params *p, llm_token_cb cb, void *user, llm_stats *st)
{
    (void)e;
    tok *t = llm_tokenizer(NULL);
    if (!t) {
        printf("llm: no tokenizer metadata in GGUF\n");
        return -1;
    }
    static char text[65536];
    if (tok_chat(t, E.chat_style, msgs, n, 1, text, sizeof(text)) < 0) {
        printf("llm: chat render overflow\n");
        return -1;
    }
    static int32_t ids[65536];
    int n_ids = tok_encode(t, text, ids, 65536);
    if (n_ids <= 0) {
        printf("llm: encode failed\n");
        return -1;
    }
    /* ChatML / Phi-3 templates carry no literal BOS */
    int bos = tok_bos(t);
    if (bos >= 0 && (E.chat_style == TOK_CHAT_CHATML ||
                     E.chat_style == TOK_CHAT_PHI3)) {
        if (n_ids >= 65536)
            return -1;
        memmove(ids + 1, ids, (size_t)n_ids * 4);
        ids[0] = bos;
        n_ids++;
    }
    return generate_ids(ids, n_ids, p, cb, user, st);
}

int llm_complete(llm_engine *e, const char *prompt, int add_bos,
                 const llm_params *p, llm_token_cb cb, void *user, llm_stats *st)
{
    (void)e;
    tok *t = llm_tokenizer(NULL);
    if (!t) {
        printf("llm: no tokenizer metadata in GGUF\n");
        return -1;
    }
    static int32_t ids[65536];
    int n_ids = tok_encode(t, prompt, ids + 1, 65535);
    if (n_ids < 0) {
        printf("llm: encode failed\n");
        return -1;
    }
    int bos = tok_bos(t);
    if (add_bos && bos >= 0) {
        ids[0] = bos;
        n_ids++;
        return generate_ids(ids, n_ids, p, cb, user, st);
    }
    return generate_ids(ids + 1, n_ids, p, cb, user, st);
}

int llm_step(llm_engine *e, int tok, int pos, float *logits)
{
    (void)e;
    if (pos < 0 || pos >= ctx_max)
        return -1;
    step(tok, pos, logits);
    return 0;
}

int llm_generate_ids(llm_engine *e, const int *ids, int n_ids,
                     const llm_params *p, llm_stats *st)
{
    (void)e;
    return generate_ids((const int32_t *)ids, n_ids, p, NULL, NULL, st);
}

int llm_pair(llm_engine *e, int tokA, int tokB, int pos0, float *logits2)
{
    (void)e;
    if (pos0 < 0 || pos0 + 1 >= ctx_max)
        return -1;
    step2(tokA, tokB, pos0, NULL, logits2);
    return 0;
}

int llm_triple(llm_engine *e, int tokA, int tokB, int tokC, int pos0,
               float *logits3)
{
    (void)e;
    if (pos0 < 0 || pos0 + 2 >= ctx_max)
        return -1;
    int toks[3] = { tokA, tokB, tokC };
    stepT(toks, 3, pos0, NULL, logits3, 1);
    return 0;
}

int llm_batch(llm_engine *e, const int *toks, int T, float *logits)
{
    (void)e;
    if (T <= 0 || T > 8)   /* batch scratch sized for 8 positions */
        return -1;
    forward_batch(toks, T, logits);
    return 0;
}

int llm_ref_forward(llm_engine *e, const int *toks, int T, double *logits)
{
    (void)e;
    ref_forward(toks, T, logits);
    return 0;
}