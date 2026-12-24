// JNI bridge between Kotlin (dev.offlineflow.llm.Lfm3AudioEngine) and llama.cpp + libmtmd
// for single-model LFM3-Audio-2B audio-to-clean-text inference.
//
// Supports two paths sharing the same greedy decode loop:
//   v1 whole-clip fallback (nativeTranscribe):
//     mtmd_bitmap_init_from_audio -> mtmd_tokenize -> mtmd_helper_eval_chunks -> greedy decode.
//   v2 live streaming prefill (nativeStreamStart / nativeStreamPush / nativeStreamFinish / nativeStreamCancel):
//     Uses mtmd_audio_stream_init with params.n_prompt == 0 (chat-turn embedding mode, compatible
//     with any system prompt):
//       1. Clear seq 0 KV/recurrent memory and prefill ChatML system + user prefix.
//       2. While speaking, push 16 kHz mono PCM hops into mtmd_audio_stream_lfm3a, drain ready
//          embedding rows (including automatic <|audio_start|> on first emission), and prefill
//          them directly into llama_context's KV cache.
//       3. On mic release, flush(end=true), drain remaining tail + <|audio_end|>, prefill
//          "<|im_end|>\n<|im_start|>assistant\n" with logits on the last token, and greedy decode.
#include <jni.h>
#include <sched.h>
#include <android/log.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <mutex>
#include <string>
#include <vector>
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#define TAG "hearsay-lfm3-audio"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

namespace {

std::once_flag g_backend_once;

struct FullPrefixEntry {
    std::string key;
    llama_pos pos = 0;
    std::vector<uint8_t> state;
};

constexpr size_t kMaxPrefixSnapshotBytes = 64u * 1024u * 1024u;
constexpr size_t kMaxFullPrefixEntries = 4u;

struct Lfm3Audio {
    llama_model *model = nullptr;
    llama_context *ctx = nullptr;
    const llama_vocab *vocab = nullptr;
    llama_sampler *sampler = nullptr;
    llama_batch_ext *batch = nullptr;
    mtmd_context *mctx = nullptr;
    int n_ctx = 0;
    int n_batch = 0;
    int n_embd = 0;
    // Active backend descriptor (e.g. "cpu", "vulkan (Mali-G715)", "vulkan-dec+cpu-enc (Mali-G715)").
    std::string backend_label = "cpu";
    bool using_gpu = false;
    // Active streaming prefill session (null when idle).
    mtmd_audio_stream *stream = nullptr;
    uint64_t stream_seq = 0;
    uint64_t active_stream_id = 0;
    llama_pos stream_pos = 0;
    int64_t prefix_ms = 0;
    int64_t stream_push_ms = 0;
    int64_t flush_ms = 0;
    int64_t decode_ms = 0;
    int64_t stream_samples = 0;
    int64_t first_token_ms = -1;
    int prefix_cache_hit = 0;
    // Last whole-clip run stats: {encodeAndPromptMs, decodeMs, tokens, audioSamples, firstTokenMs}.
    int last[5] = {0, 0, 0, 0, -1};
    // Last streaming run stats: {prefixMs, streamPushMs, flushMs, decodeMs, tokens, audioSamples, firstTokenMs, prefixCacheHit}.
    int last_stream[8] = {0, 0, 0, 0, 0, 0, -1, 0};
    // Core pinning, matching llama_jni.cpp (-1 not tried, 0 refused, 1 applied).
    bool pin_on = false;
    cpu_set_t pin;
    std::atomic<int> pin_ok{-1};
    // Persistent CPU threadpool sharing the big-core mask (non-strict, poll=0 to avoid barrier livelock & busy-spin).
    ggml_threadpool_t threadpool = nullptr;
    decltype(ggml_threadpool_free) *threadpool_free_fn = nullptr;
    // In-RAM prefix snapshot for instant seq 0 restore across dictations with the same system prompt.
    std::string cached_sys;
    llama_pos cached_prefix_pos = 0;
    std::vector<uint8_t> cached_prefix_state;
    // Level-2 in-RAM full prefix LRU cache (static + dynamic tail + user turn boundary), MRU at back.
    std::vector<FullPrefixEntry> full_prefix_cache;
};

ggml_backend_dev_t find_gpu_device() {
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!dev) dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
    return dev;
}

std::string short_gpu_name(ggml_backend_dev_t dev) {
    if (!dev) return "gpu";
    const char *desc = ggml_backend_dev_description(dev);
    const char *name = (desc && desc[0] != '\0') ? desc : ggml_backend_dev_name(dev);
    if (!name || name[0] == '\0') return "gpu";
    std::string s(name);
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.erase(s.begin());
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.pop_back();
    if (s.size() > 48) s.resize(48);
    return s.empty() ? "gpu" : s;
}

struct ScopedPin {
    cpu_set_t old;
    bool restore = false;
    explicit ScopedPin(Lfm3Audio &e) {
        if (!e.pin_on) return;
        CPU_ZERO(&old);
        if (sched_getaffinity(0, sizeof(old), &old) != 0) { e.pin_ok = 0; return; }
        if (sched_setaffinity(0, sizeof(e.pin), &e.pin) == 0) { restore = true; e.pin_ok = 1; }
        else { e.pin_ok = 0; LOGE("sched_setaffinity refused; running unpinned"); }
    }
    ~ScopedPin() { if (restore) sched_setaffinity(0, sizeof(old), &old); }
};

std::string jstr(JNIEnv *env, jstring s) {
    if (!s) return {};
    const char *c = env->GetStringUTFChars(s, nullptr);
    if (!c) return {};
    std::string out(c);
    env->ReleaseStringUTFChars(s, c);
    return out;
}

jstring to_jstring(JNIEnv *env, const std::string &out) {
    // Build via String(byte[], "UTF-8"): token pieces may not be valid modified UTF-8.
    jbyteArray bytes = env->NewByteArray((jsize) out.size());
    if (!bytes) return nullptr;
    env->SetByteArrayRegion(bytes, 0, (jsize) out.size(), reinterpret_cast<const jbyte *>(out.data()));
    jclass cls = env->FindClass("java/lang/String");
    if (!cls) { env->DeleteLocalRef(bytes); return nullptr; }
    jmethodID ctor = env->GetMethodID(cls, "<init>", "([BLjava/lang/String;)V");
    jstring enc = env->NewStringUTF("UTF-8");
    jstring result = nullptr;
    if (ctor && enc) {
        result = (jstring) env->NewObject(cls, ctor, bytes, enc);
    }
    env->DeleteLocalRef(bytes);
    if (enc) env->DeleteLocalRef(enc);
    env->DeleteLocalRef(cls);
    return result;
}

// Returns the prefix length of [s] ending on a complete UTF-8 codepoint boundary so streamed
// token pieces never split a multi-byte UTF-8 character across two listener callbacks.
size_t utf8_complete_len(const std::string &s) {
    const size_t len = s.size();
    if (len == 0) return 0;
    size_t i = len;
    while (i > 0 && i > len - 4 && (static_cast<unsigned char>(s[i - 1]) & 0xC0) == 0x80) {
        --i;
    }
    if (i == 0) return len;
    const unsigned char lead = static_cast<unsigned char>(s[i - 1]);
    size_t expected = 1;
    if ((lead & 0x80) == 0) expected = 1;
    else if ((lead & 0xE0) == 0xC0) expected = 2;
    else if ((lead & 0xF0) == 0xE0) expected = 3;
    else if ((lead & 0xF8) == 0xF0) expected = 4;
    else return len;
    return (len - (i - 1) < expected) ? (i - 1) : len;
}

bool tokenize_text(
    const llama_vocab *vocab,
    const std::string &text,
    bool add_special,
    bool parse_special,
    std::vector<llama_token> &out) {
    int32_t cap = (int32_t) text.size() + (add_special ? 2 : 0) + 8;
    out.resize((size_t) cap);
    int32_t n = llama_tokenize(vocab, text.data(), (int32_t) text.size(), out.data(), cap, add_special, parse_special);
    if (n == INT32_MIN) return false;
    if (n < 0) {
        out.resize((size_t) (-n));
        n = llama_tokenize(vocab, text.data(), (int32_t) text.size(), out.data(), (int32_t) out.size(), add_special, parse_special);
        if (n < 0) return false;
    }
    out.resize((size_t) n);
    return true;
}

bool prefill_tokens(
    Lfm3Audio &e,
    const std::vector<llama_token> &toks,
    int margin,
    llama_pos &n_past,
    bool logits_last) {
    if (toks.empty()) return true;
    if ((int) n_past + (int) toks.size() >= e.n_ctx - margin) {
        LOGE("token prefill context overflow: n_past=%d add=%zu n_ctx=%d", (int) n_past, toks.size(), e.n_ctx);
        return false;
    }
    size_t i = 0;
    while (i < toks.size()) {
        llama_batch_ext_clear(e.batch);
        int32_t added = 0;
        int32_t last_idx = -1;
        for (; i < toks.size() && added < e.n_batch; ++i, ++added) {
            last_idx = llama_batch_ext_add_token(e.batch, 0, toks[i]);
            if (last_idx < 0) return false;
            llama_pos pos = n_past++;
            llama_batch_ext_set_pos(e.batch, last_idx, &pos);
        }
        if (logits_last && i == toks.size() && last_idx >= 0) {
            llama_batch_ext_set_output_logits(e.batch, last_idx, true);
        }
        if (llama_process(e.ctx, LLAMA_PROCESS_TYPE_DECODE, e.batch) != 0) {
            LOGE("token prefill decode failed (n_past=%d)", (int) n_past);
            return false;
        }
    }
    return true;
}

bool prefill_embd_rows(Lfm3Audio &e, const float *embd, int32_t n_rows, llama_pos &n_past) {
    if (n_rows <= 0) return true;
    if ((int) n_past + n_rows >= e.n_ctx - 32) {
        LOGE("audio stream context overflow: n_past=%d add_rows=%d n_ctx=%d", (int) n_past, n_rows, e.n_ctx);
        return false;
    }
    int32_t off = 0;
    while (off < n_rows) {
        const int32_t chunk = std::min(e.n_batch, n_rows - off);
        llama_batch_ext_clear(e.batch);
        for (int32_t k = 0; k < chunk; ++k) {
            const llama_embd row = { embd + (size_t) (off + k) * (size_t) e.n_embd, 1, (size_t) e.n_embd };
            const int32_t idx = llama_batch_ext_add_embd(e.batch, 0, row);
            if (idx < 0) return false;
            const llama_pos p = n_past++;
            const llama_pos pos[4] = { p, p, p, p };
            llama_batch_ext_set_pos(e.batch, idx, pos);
        }
        if (llama_process(e.ctx, LLAMA_PROCESS_TYPE_DECODE, e.batch) != 0) {
            LOGE("embedding prefill decode failed (n_past=%d chunk=%d)", (int) n_past, chunk);
            return false;
        }
        off += chunk;
    }
    return true;
}

bool greedy_decode(
    Lfm3Audio &e,
    llama_pos &n_past,
    int max_tokens,
    std::string &out,
    int &tokens,
    std::chrono::steady_clock::time_point t_origin,
    int64_t &first_token_ms,
    JNIEnv *env,
    jobject listener) {
    const int budget = std::min<int>(std::max<int>(1, max_tokens), e.n_ctx - (int) n_past - 1);
    out.clear();
    tokens = 0;
    first_token_ms = -1;
    llama_sampler_reset(e.sampler);

    jmethodID on_token_mid = nullptr;
    if (env && listener) {
        jclass listener_cls = env->GetObjectClass(listener);
        if (listener_cls) {
            on_token_mid = env->GetMethodID(listener_cls, "onToken", "(Ljava/lang/String;)V");
            env->DeleteLocalRef(listener_cls);
        }
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
            on_token_mid = nullptr;
        }
    }

    auto emit_piece = [&](const std::string &chunk) {
        if (chunk.empty()) return;
        if (first_token_ms < 0) {
            first_token_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t_origin).count();
        }
        if (env && listener && on_token_mid) {
            jstring jpiece = to_jstring(env, chunk);
            if (jpiece) {
                env->CallVoidMethod(listener, on_token_mid, jpiece);
                env->DeleteLocalRef(jpiece);
            }
            if (env->ExceptionCheck()) {
                LOGE("TokenListener.onToken threw; disabling listener for remainder of decode");
                env->ExceptionClear();
                on_token_mid = nullptr;
            }
        }
    };

    char piece[256];
    std::string pending_utf8;
    for (int i = 0; i < budget; ++i) {
        const llama_token tok = llama_sampler_sample(e.sampler, e.ctx, -1);
        if (llama_vocab_is_eog(e.vocab, tok)) break;
        const int n = llama_token_to_piece(e.vocab, tok, piece, sizeof(piece), 0, false);
        if (n > 0) {
            out.append(piece, n);
            pending_utf8.append(piece, n);
            const size_t ready = utf8_complete_len(pending_utf8);
            if (ready > 0) {
                emit_piece(pending_utf8.substr(0, ready));
                pending_utf8.erase(0, ready);
            }
        }
        ++tokens;
        if (i + 1 >= budget) break;

        llama_batch_ext_clear(e.batch);
        const int32_t idx = llama_batch_ext_add_token(e.batch, 0, tok);
        if (idx < 0) break;
        const llama_pos pos = n_past++;
        llama_batch_ext_set_pos(e.batch, idx, &pos);
        llama_batch_ext_set_output_logits(e.batch, idx, true);
        if (llama_process(e.ctx, LLAMA_PROCESS_TYPE_DECODE, e.batch) != 0) {
            LOGE("decode failed at token %d (n_past=%d)", i, (int) n_past);
            return false;
        }
    }
    if (!pending_utf8.empty()) {
        emit_piece(pending_utf8);
    }
    return true;
}

// Loads or prefills ONLY the cacheable static prefix ("<|im_start|>system\n" + static_sys),
// leaving the system turn open so dynamic per-screen names can be appended without busting the snapshot.
bool load_or_prefill_static_prefix(Lfm3Audio &e, const std::string &static_sys, llama_pos &pos, bool &hit) {
    hit = false;
    if (static_sys == e.cached_sys && !e.cached_prefix_state.empty()) {
        llama_memory_seq_rm(llama_get_memory(e.ctx), 0, -1, -1);
        const size_t restored = llama_state_seq_set_data(
            e.ctx, e.cached_prefix_state.data(), e.cached_prefix_state.size(), 0);
        if (restored > 0) {
            pos = e.cached_prefix_pos;
            hit = true;
            return true;
        }
        LOGE("prefix snapshot restore failed (size=%zu); invalidating cache", e.cached_prefix_state.size());
        e.cached_sys.clear();
        e.cached_prefix_pos = 0;
        e.cached_prefix_state.clear();
        e.full_prefix_cache.clear();
    }

    if (static_sys != e.cached_sys) {
        e.full_prefix_cache.clear();
    }

    llama_memory_seq_rm(llama_get_memory(e.ctx), 0, -1, -1);
    pos = 0;
    std::string prefix;
    prefix.reserve(static_sys.size() + 32);
    prefix += "<|im_start|>system\n";
    prefix += static_sys;

    std::vector<llama_token> toks;
    if (!tokenize_text(e.vocab, prefix, /*add_special=*/true, /*parse_special=*/true, toks) ||
        !prefill_tokens(e, toks, /*margin=*/32, pos, /*logits_last=*/false)) {
        return false;
    }

    const size_t state_size = llama_state_seq_get_size(e.ctx, 0);
    if (state_size > 0 && state_size <= kMaxPrefixSnapshotBytes) {
        std::vector<uint8_t> buf(state_size);
        const size_t written = llama_state_seq_get_data(e.ctx, buf.data(), buf.size(), 0);
        if (written > 0) {
            buf.resize(written);
            e.cached_sys = static_sys;
            e.cached_prefix_pos = pos;
            e.cached_prefix_state = std::move(buf);
        }
    }
    return true;
}

// Appends the tiny per-dictation dynamic tail (screen names + turn boundary) onto seq 0.
bool prefill_dynamic_tail(Lfm3Audio &e, const std::string &dynamic_sys, llama_pos &pos) {
    std::string tail;
    tail.reserve(dynamic_sys.size() + 32);
    tail += dynamic_sys;
    tail += "<|im_end|>\n<|im_start|>user\n";

    std::vector<llama_token> toks;
    if (!tokenize_text(e.vocab, tail, /*add_special=*/false, /*parse_special=*/true, toks) ||
        !prefill_tokens(e, toks, /*margin=*/32, pos, /*logits_last=*/false)) {
        return false;
    }
    return true;
}

std::string make_full_prefix_key(const std::string &static_sys, const std::string &dynamic_sys) {
    std::string key;
    key.reserve(static_sys.size() + 1 + dynamic_sys.size());
    key.append(static_sys);
    key.push_back('\0');
    key.append(dynamic_sys);
    return key;
}

bool key_matches_static(const std::string &key, const std::string &static_sys) {
    return key.size() > static_sys.size() &&
           key[static_sys.size()] == '\0' &&
           key.compare(0, static_sys.size(), static_sys) == 0;
}

void save_full_prefix_snapshot(Lfm3Audio &e, const std::string &full_key, llama_pos pos) {
    const size_t state_size = llama_state_seq_get_size(e.ctx, 0);
    if (state_size > 0 && state_size <= kMaxPrefixSnapshotBytes) {
        std::vector<uint8_t> buf(state_size);
        const size_t written = llama_state_seq_get_data(e.ctx, buf.data(), buf.size(), 0);
        if (written > 0) {
            buf.resize(written);
            for (auto it = e.full_prefix_cache.begin(); it != e.full_prefix_cache.end(); ++it) {
                if (it->key == full_key) {
                    e.full_prefix_cache.erase(it);
                    break;
                }
            }
            while (e.full_prefix_cache.size() >= kMaxFullPrefixEntries) {
                e.full_prefix_cache.erase(e.full_prefix_cache.begin());
            }
            e.full_prefix_cache.push_back(FullPrefixEntry{ full_key, pos, std::move(buf) });
        }
    }
}

void reset_stream_state(Lfm3Audio *e) {
    e->active_stream_id = 0;
    e->stream_pos = 0;
    e->prefix_ms = 0;
    e->stream_push_ms = 0;
    e->flush_ms = 0;
    e->decode_ms = 0;
    e->stream_samples = 0;
    e->first_token_ms = -1;
    e->prefix_cache_hit = 0;
}

// Idempotent: frees any active stream, resets stream accumulators, and clears seq 0 memory
// when an active stream was torn down. Preserves last_stream so callers can read finished stats.
void cancel_stream(Lfm3Audio *e) {
    if (!e) return;
    const bool had_stream = (e->stream != nullptr);
    if (e->stream) {
        mtmd_audio_stream_free(e->stream);
        e->stream = nullptr;
    }
    reset_stream_state(e);
    if (had_stream && e->ctx) {
        llama_memory_seq_rm(llama_get_memory(e->ctx), 0, -1, -1);
    }
}

void free_engine(Lfm3Audio *e) {
    if (!e) return;
    cancel_stream(e);
    e->cached_sys.clear();
    e->cached_prefix_pos = 0;
    e->cached_prefix_state.clear();
    e->full_prefix_cache.clear();
    if (e->mctx) mtmd_free(e->mctx);
    if (e->batch) llama_batch_ext_free(e->batch);
    if (e->sampler) llama_sampler_free(e->sampler);
    if (e->ctx) {
        if (e->threadpool) llama_detach_threadpool(e->ctx);
        llama_free(e->ctx);
    }
    if (e->threadpool && e->threadpool_free_fn) {
        e->threadpool_free_fn(e->threadpool);
    }
    if (e->model) llama_model_free(e->model);
    delete e;
}

} // namespace

extern "C" JNIEXPORT jboolean JNICALL
Java_dev_offlineflow_llm_Lfm3AudioEngine_nativeHasVulkanGpu(JNIEnv *, jclass) {
    std::call_once(g_backend_once, [] { llama_backend_init(); });
    return find_gpu_device() != nullptr ? JNI_TRUE : JNI_FALSE;
}

extern "C" JNIEXPORT jlong JNICALL
Java_dev_offlineflow_llm_Lfm3AudioEngine_nativeInit(
    JNIEnv *env, jclass, jstring jmodel_path, jstring jmmproj_path, jint threads, jintArray jcpus, jboolean juse_gpu) {
    std::call_once(g_backend_once, [] { llama_backend_init(); });

    auto *e = new Lfm3Audio();
    const std::string model_path = jstr(env, jmodel_path);
    const std::string mmproj_path = jstr(env, jmmproj_path);

    CPU_ZERO(&e->pin);
    std::vector<jint> cpus;
    if (jcpus && env->GetArrayLength(jcpus) > 0) {
        jsize n = env->GetArrayLength(jcpus);
        cpus.resize((size_t) n);
        env->GetIntArrayRegion(jcpus, 0, n, cpus.data());
        for (jint c : cpus) {
            if (c >= 0 && c < CPU_SETSIZE) {
                CPU_SET(c, &e->pin);
                e->pin_on = true;
            }
        }
    }
    ScopedPin pin(*e);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 4096;
    cp.n_batch = 512;
    cp.n_ubatch = 512;
    cp.n_seq_max = 1;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;

    bool decoder_on_gpu = false;
    std::string gpu_name;
    std::string fallback_reason;

    if (juse_gpu == JNI_TRUE) {
        ggml_backend_dev_t gpu_dev = find_gpu_device();
        if (gpu_dev != nullptr) {
            gpu_name = short_gpu_name(gpu_dev);
            try {
                llama_model_params mp_gpu = llama_model_default_params();
                mp_gpu.n_gpu_layers = 99;
                e->model = llama_model_load_from_file(model_path.c_str(), mp_gpu);
                if (e->model) {
                    e->ctx = llama_init_from_model(e->model, cp);
                    if (e->ctx) {
                        decoder_on_gpu = true;
                    } else {
                        LOGE("GPU context init failed (%s); falling back to CPU", gpu_name.c_str());
                        llama_model_free(e->model);
                        e->model = nullptr;
                        fallback_reason = "cpu (vulkan init fallback)";
                    }
                } else {
                    LOGE("GPU model load failed (%s); falling back to CPU", gpu_name.c_str());
                    fallback_reason = "cpu (vulkan init fallback)";
                }
            } catch (const std::exception &ex) {
                LOGE("GPU init threw (%s): %s; falling back to CPU", gpu_name.c_str(), ex.what());
                if (e->ctx) { llama_free(e->ctx); e->ctx = nullptr; }
                if (e->model) { llama_model_free(e->model); e->model = nullptr; }
                fallback_reason = "cpu (vulkan init fallback)";
            } catch (...) {
                LOGE("GPU init threw unknown exception (%s); falling back to CPU", gpu_name.c_str());
                if (e->ctx) { llama_free(e->ctx); e->ctx = nullptr; }
                if (e->model) { llama_model_free(e->model); e->model = nullptr; }
                fallback_reason = "cpu (vulkan init fallback)";
            }
        } else {
            LOGI("GPU requested but no Vulkan GPU device available; using CPU");
            fallback_reason = "cpu (no vulkan gpu)";
        }
    }

    if (!e->model) {
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        e->model = llama_model_load_from_file(model_path.c_str(), mp);
        if (!e->model) {
            LOGE("model load failed: %s", model_path.c_str());
            free_engine(e);
            return 0;
        }
        e->ctx = llama_init_from_model(e->model, cp);
        if (!e->ctx) {
            LOGE("context init failed");
            free_engine(e);
            return 0;
        }
    }

    e->vocab = llama_model_get_vocab(e->model);
    e->n_embd = (int) llama_model_n_embd_inp(e->model);
    e->n_ctx = (int) llama_n_ctx(e->ctx);
    e->n_batch = (int) cp.n_batch;

    if (e->pin_on && threads > 0) {
        if (auto *reg = ggml_backend_reg_by_name("CPU")) {
            auto *new_fn = (decltype(ggml_threadpool_new) *) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_new");
            auto *free_fn = (decltype(ggml_threadpool_free) *) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_free");
            if (new_fn && free_fn) {
                ggml_threadpool_params tpp = ggml_threadpool_params_default(threads);
                tpp.strict_cpu = false;
                tpp.poll = 0;
                bool any_cpu = false;
                for (jint c : cpus) {
                    if (c >= 0 && c < GGML_MAX_N_THREADS) {
                        tpp.cpumask[c] = true;
                        any_cpu = true;
                    }
                }
                if (any_cpu) {
                    e->threadpool = new_fn(&tpp);
                    e->threadpool_free_fn = free_fn;
                    if (e->threadpool) {
                        llama_attach_threadpool(e->ctx, e->threadpool, e->threadpool);
                    } else {
                        LOGE("ggml_threadpool_new failed (threads=%d)", threads);
                    }
                }
            }
        }
    }

    e->batch = llama_batch_ext_init(e->ctx);
    if (!e->batch) {
        LOGE("batch init failed");
        free_engine(e);
        return 0;
    }

    e->sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(e->sampler, llama_sampler_init_greedy());

    bool mmproj_on_gpu = false;
    if (decoder_on_gpu) {
        try {
            mtmd_context_params mtp_gpu = mtmd_context_params_default();
            mtp_gpu.use_gpu = true;
            mtp_gpu.print_timings = false;
            mtp_gpu.n_threads = threads;
            mtp_gpu.warmup = false;
            e->mctx = mtmd_init_from_file(mmproj_path.c_str(), e->model, mtp_gpu);
            if (e->mctx) {
                mmproj_on_gpu = true;
            } else {
                LOGE("mmproj GPU load failed (%s); retrying mmproj on CPU", gpu_name.c_str());
            }
        } catch (const std::exception &ex) {
            LOGE("mmproj GPU init threw (%s): %s; retrying on CPU", gpu_name.c_str(), ex.what());
            e->mctx = nullptr;
        } catch (...) {
            LOGE("mmproj GPU init threw unknown exception (%s); retrying on CPU", gpu_name.c_str());
            e->mctx = nullptr;
        }
    }
    if (!e->mctx) {
        mtmd_context_params mtp = mtmd_context_params_default();
        mtp.use_gpu = false;
        mtp.print_timings = false;
        mtp.n_threads = threads;
        mtp.warmup = false;
        e->mctx = mtmd_init_from_file(mmproj_path.c_str(), e->model, mtp);
    }
    if (!e->mctx) {
        LOGE("mmproj load failed: %s", mmproj_path.c_str());
        free_engine(e);
        return 0;
    }
    if (!mtmd_support_audio(e->mctx)) {
        LOGE("mmproj does not support audio: %s", mmproj_path.c_str());
        free_engine(e);
        return 0;
    }

    e->using_gpu = decoder_on_gpu;
    if (decoder_on_gpu) {
        e->backend_label = (mmproj_on_gpu ? "vulkan (" : "vulkan-dec+cpu-enc (") + gpu_name + ")";
    } else if (!fallback_reason.empty()) {
        e->backend_label = fallback_reason;
    } else {
        e->backend_label = "cpu";
    }

    LOGI("lfm3 audio loaded: backend=%s threads=%d n_ctx=%d n_embd=%d audio_rate=%d stream=%d pinned=%d threadpool=%d",
         e->backend_label.c_str(), threads, e->n_ctx, e->n_embd, mtmd_get_audio_sample_rate(e->mctx),
         mtmd_support_audio_stream(e->mctx) ? 1 : 0,
         e->pin_on ? (int) e->pin_ok.load() : -1,
         e->threadpool ? 1 : 0);
    return reinterpret_cast<jlong>(e);
}

extern "C" JNIEXPORT jboolean JNICALL
Java_dev_offlineflow_llm_Lfm3AudioEngine_nativeWarmPrefix(
    JNIEnv *env, jobject, jlong handle, jstring jstatic_system) {
    auto *e = reinterpret_cast<Lfm3Audio *>(handle);
    if (!e || !e->ctx || !e->vocab || e->stream != nullptr) return JNI_FALSE;

    const std::string static_sys = jstr(env, jstatic_system);
    const std::string empty_full_key = make_full_prefix_key(static_sys, "");
    const bool has_static = (static_sys == e->cached_sys && !e->cached_prefix_state.empty());
    bool has_full_for_static = false;
    for (const auto &entry : e->full_prefix_cache) {
        if (!entry.state.empty() && key_matches_static(entry.key, static_sys)) {
            has_full_for_static = true;
            break;
        }
    }
    if (has_static && has_full_for_static) return JNI_TRUE;

    ScopedPin pin(*e);
    const auto t0 = std::chrono::steady_clock::now();
    llama_pos pos = 0;
    bool cache_hit = false;
    if (!load_or_prefill_static_prefix(*e, static_sys, pos, cache_hit) ||
        !prefill_dynamic_tail(*e, "", pos)) {
        llama_memory_seq_rm(llama_get_memory(e->ctx), 0, -1, -1);
        return JNI_FALSE;
    }
    save_full_prefix_snapshot(*e, empty_full_key, pos);
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    const size_t full_bytes = e->full_prefix_cache.empty() ? 0u : e->full_prefix_cache.back().state.size();
    LOGI("warm prefix: cache_hit=%d pos=%d static_bytes=%zu full_entries=%zu full_bytes=%zu ms=%lld",
         cache_hit ? 1 : 0, (int) pos, e->cached_prefix_state.size(),
         e->full_prefix_cache.size(), full_bytes, (long long) ms);
    return JNI_TRUE;
}

extern "C" JNIEXPORT jlong JNICALL
Java_dev_offlineflow_llm_Lfm3AudioEngine_nativeStreamStart(
    JNIEnv *env, jobject, jlong handle, jstring jstatic_system, jstring jdynamic_system, jint step_ms) {
    auto *e = reinterpret_cast<Lfm3Audio *>(handle);
    if (!e || !e->mctx || !mtmd_support_audio_stream(e->mctx) || e->n_embd <= 0) {
        return 0;
    }

    const std::string static_sys = jstr(env, jstatic_system);
    const std::string dynamic_sys = jstr(env, jdynamic_system);
    const std::string full_key = make_full_prefix_key(static_sys, dynamic_sys);
    ScopedPin pin(*e);
    cancel_stream(e);

    mtmd_audio_stream_params sp = mtmd_audio_stream_params_default();
    sp.n_prompt = 0;
    sp.prompt = nullptr;
    sp.step_ms = step_ms > 0 ? (int32_t) step_ms : 480;
    e->stream = mtmd_audio_stream_init(e->mctx, sp);
    if (!e->stream) {
        LOGE("mtmd_audio_stream_init failed");
        cancel_stream(e);
        return 0;
    }
    e->active_stream_id = ++e->stream_seq;

    const auto t0 = std::chrono::steady_clock::now();
    bool cache_hit = false;
    bool full_hit = false;
    for (size_t i = e->full_prefix_cache.size(); i > 0; --i) {
        auto it = e->full_prefix_cache.begin() + (ptrdiff_t) (i - 1);
        if (it->key == full_key && !it->state.empty()) {
            llama_memory_seq_rm(llama_get_memory(e->ctx), 0, -1, -1);
            const size_t restored = llama_state_seq_set_data(
                e->ctx, it->state.data(), it->state.size(), 0);
            if (restored > 0) {
                e->stream_pos = it->pos;
                cache_hit = true;
                full_hit = true;
                if (it + 1 != e->full_prefix_cache.end()) {
                    FullPrefixEntry hit_entry = std::move(*it);
                    e->full_prefix_cache.erase(it);
                    e->full_prefix_cache.push_back(std::move(hit_entry));
                }
            } else {
                LOGE("full prefix snapshot restore failed (size=%zu); evicting entry",
                     it->state.size());
                e->full_prefix_cache.erase(it);
            }
            break;
        }
    }

    if (!full_hit) {
        if (!load_or_prefill_static_prefix(*e, static_sys, e->stream_pos, cache_hit) ||
            !prefill_dynamic_tail(*e, dynamic_sys, e->stream_pos)) {
            LOGE("stream prefix prefill failed");
            cancel_stream(e);
            return 0;
        }
        save_full_prefix_snapshot(*e, full_key, e->stream_pos);
    }

    e->prefix_cache_hit = cache_hit ? 1 : 0;
    e->prefix_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    LOGI("stream start: id=%llu cache_hit=%d full_hit=%d lru=%zu pos=%d prefix_ms=%lld dyn_bytes=%zu",
         (unsigned long long) e->active_stream_id, e->prefix_cache_hit, full_hit ? 1 : 0,
         e->full_prefix_cache.size(), (int) e->stream_pos, (long long) e->prefix_ms, dynamic_sys.size());
    return static_cast<jlong>(e->active_stream_id);
}

extern "C" JNIEXPORT jint JNICALL
Java_dev_offlineflow_llm_Lfm3AudioEngine_nativeStreamPush(
    JNIEnv *env, jobject, jlong handle, jfloatArray jpcm) {
    auto *e = reinterpret_cast<Lfm3Audio *>(handle);
    if (!e || !e->stream || !jpcm) return -1;

    const jsize n_samples = env->GetArrayLength(jpcm);
    if (n_samples <= 0) return 0;

    std::vector<float> pcm((size_t) n_samples);
    env->GetFloatArrayRegion(jpcm, 0, n_samples, pcm.data());

    ScopedPin pin(*e);
    const auto t0 = std::chrono::steady_clock::now();
    e->stream_samples += n_samples;

    if (mtmd_audio_stream_push(e->stream, pcm.data(), pcm.size()) != 0) {
        LOGE("mtmd_audio_stream_push failed (%zu samples)", pcm.size());
        cancel_stream(e);
        return -1;
    }

    int32_t total_rows = 0;
    while (true) {
        const int32_t n_rows = mtmd_audio_stream_step(e->stream, LLAMA_TOKEN_NULL);
        if (n_rows < 0) {
            if (n_rows == -1) break;
            LOGE("mtmd_audio_stream_step failed: rc=%d", n_rows);
            cancel_stream(e);
            return -1;
        }
        if (n_rows == 0) break;
        const float *embd = mtmd_audio_stream_get_output_embd(e->stream);
        if (!embd || !prefill_embd_rows(*e, embd, n_rows, e->stream_pos)) {
            cancel_stream(e);
            return -1;
        }
        total_rows += n_rows;
    }

    e->stream_push_ms += std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    return (jint) total_rows;
}

extern "C" JNIEXPORT jstring JNICALL
Java_dev_offlineflow_llm_Lfm3AudioEngine_nativeStreamFinish(
    JNIEnv *env, jobject, jlong handle, jint max_tokens, jobject listener) {
    auto *e = reinterpret_cast<Lfm3Audio *>(handle);
    if (!e || !e->stream) return nullptr;

    ScopedPin pin(*e);
    const auto t_flush = std::chrono::steady_clock::now();

    if (mtmd_audio_stream_flush(e->stream, /*end=*/true) != 0) {
        LOGE("mtmd_audio_stream_flush failed");
        cancel_stream(e);
        return nullptr;
    }

    while (true) {
        const int32_t n_rows = mtmd_audio_stream_step(e->stream, LLAMA_TOKEN_NULL);
        if (n_rows < 0) {
            if (n_rows == -1) break;
            LOGE("mtmd_audio_stream_step flush failed: rc=%d", n_rows);
            cancel_stream(e);
            return nullptr;
        }
        if (n_rows == 0) break;
        const float *embd = mtmd_audio_stream_get_output_embd(e->stream);
        if (!embd || !prefill_embd_rows(*e, embd, n_rows, e->stream_pos)) {
            cancel_stream(e);
            return nullptr;
        }
    }

    const std::string suffix = "<|im_end|>\n<|im_start|>assistant\n";
    std::vector<llama_token> suffix_toks;
    if (!tokenize_text(e->vocab, suffix, /*add_special=*/false, /*parse_special=*/true, suffix_toks) ||
        !prefill_tokens(*e, suffix_toks, /*margin=*/1, e->stream_pos, /*logits_last=*/true)) {
        LOGE("stream suffix prefill failed");
        cancel_stream(e);
        return nullptr;
    }

    e->flush_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t_flush).count();
    const llama_pos prompt_end = e->stream_pos;

    std::string out;
    int tokens = 0;
    const auto t_dec = std::chrono::steady_clock::now();
    if (!greedy_decode(*e, e->stream_pos, max_tokens, out, tokens, t_flush, e->first_token_ms, env, listener)) {
        cancel_stream(e);
        return nullptr;
    }
    e->decode_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t_dec).count();

    e->last_stream[0] = (int) e->prefix_ms;
    e->last_stream[1] = (int) e->stream_push_ms;
    e->last_stream[2] = (int) e->flush_ms;
    e->last_stream[3] = (int) e->decode_ms;
    e->last_stream[4] = tokens;
    e->last_stream[5] = (int) e->stream_samples;
    e->last_stream[6] = (int) e->first_token_ms;
    e->last_stream[7] = e->prefix_cache_hit;

    LOGI("stream finish: samples=%lld prompt_toks=%d cache_hit=%d prefix=%lldms push=%lldms flush=%lldms first_tok=%lldms dec=%lldms post_release=%lldms toks=%d",
         (long long) e->stream_samples, (int) prompt_end, e->prefix_cache_hit,
         (long long) e->prefix_ms, (long long) e->stream_push_ms,
         (long long) e->flush_ms, (long long) e->first_token_ms, (long long) e->decode_ms,
         (long long) (e->flush_ms + e->decode_ms), tokens);

    mtmd_audio_stream_free(e->stream);
    e->stream = nullptr;
    reset_stream_state(e);

    return to_jstring(env, out);
}

extern "C" JNIEXPORT void JNICALL
Java_dev_offlineflow_llm_Lfm3AudioEngine_nativeStreamCancelIf(
    JNIEnv *, jobject, jlong handle, jlong expected_stream_id) {
    auto *e = reinterpret_cast<Lfm3Audio *>(handle);
    if (!e) return;
    if (expected_stream_id != 0 && e->active_stream_id != static_cast<uint64_t>(expected_stream_id)) {
        LOGI("stream cancel ignored (stale stream_id=%lld, active=%llu)",
             (long long) expected_stream_id, (unsigned long long) e->active_stream_id);
        return;
    }
    cancel_stream(e);
}

extern "C" JNIEXPORT void JNICALL
Java_dev_offlineflow_llm_Lfm3AudioEngine_nativeStreamCancel(JNIEnv *, jobject, jlong handle) {
    auto *e = reinterpret_cast<Lfm3Audio *>(handle);
    if (e) cancel_stream(e);
}

extern "C" JNIEXPORT jstring JNICALL
Java_dev_offlineflow_llm_Lfm3AudioEngine_nativeTranscribe(
    JNIEnv *env, jobject, jlong handle, jstring jsystem_prompt, jfloatArray jpcm, jint max_tokens, jobject listener) {
    auto *e = reinterpret_cast<Lfm3Audio *>(handle);
    if (!e || !jpcm) return env->NewStringUTF("");

    const jsize n_samples = env->GetArrayLength(jpcm);
    e->last[0] = 0; e->last[1] = 0; e->last[2] = 0; e->last[3] = (int) n_samples; e->last[4] = -1;
    if (n_samples <= 0) return env->NewStringUTF("");

    const std::string sys = jstr(env, jsystem_prompt);
    std::vector<float> pcm((size_t) n_samples);
    env->GetFloatArrayRegion(jpcm, 0, n_samples, pcm.data());

    ScopedPin pin(*e);
    cancel_stream(e);
    llama_memory_seq_rm(llama_get_memory(e->ctx), 0, -1, -1);

    const auto t_enc = std::chrono::steady_clock::now();

    std::string prompt;
    prompt.reserve(sys.size() + 96);
    prompt += "<|im_start|>system\n";
    prompt += sys;
    prompt += "<|im_end|>\n<|im_start|>user\n";
    prompt += mtmd_default_marker();
    prompt += "<|im_end|>\n<|im_start|>assistant\n";

    mtmd::bitmap_ptr bmp(mtmd_bitmap_init_from_audio(pcm.size(), pcm.data()));
    if (!bmp) {
        LOGE("mtmd_bitmap_init_from_audio failed (%zu samples)", pcm.size());
        return env->NewStringUTF("");
    }

    mtmd::input_chunks_ptr chunks(mtmd_input_chunks_init());
    if (!chunks) {
        LOGE("mtmd_input_chunks_init failed");
        return env->NewStringUTF("");
    }

    const mtmd_input_text text{ prompt.c_str(), prompt.size(), /*add_special=*/true, /*parse_special=*/true };
    const mtmd_bitmap *bmps[1] = { bmp.get() };
    const int32_t tok_rc = mtmd_tokenize(e->mctx, chunks.get(), &text, bmps, 1);
    if (tok_rc != 0) {
        LOGE("mtmd_tokenize failed: rc=%d", tok_rc);
        return env->NewStringUTF("");
    }

    const size_t n_prompt_tokens = mtmd_helper_get_n_tokens(chunks.get());
    if ((int) n_prompt_tokens >= e->n_ctx - 8) {
        LOGE("audio + prompt too long for context (%zu >= %d)", n_prompt_tokens, e->n_ctx - 8);
        return env->NewStringUTF("");
    }

    llama_pos n_past = 0;
    const int32_t eval_rc = mtmd_helper_eval_chunks(
        e->mctx, e->ctx, chunks.get(),
        /*n_past=*/0, /*seq_id=*/0, /*n_batch=*/e->n_batch, /*logits_last=*/true, &n_past);
    if (eval_rc != 0) {
        LOGE("mtmd_helper_eval_chunks failed: rc=%d", eval_rc);
        return env->NewStringUTF("");
    }

    const int encode_prompt_ms = (int) std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t_enc).count();

    std::string out;
    int tokens = 0;
    int64_t first_token_ms = -1;
    const auto t_dec = std::chrono::steady_clock::now();
    if (!greedy_decode(*e, n_past, max_tokens, out, tokens, t_enc, first_token_ms, env, listener)) {
        e->last[0] = 0; e->last[1] = 0; e->last[2] = 0; e->last[4] = -1;
        return env->NewStringUTF("");
    }
    const int decode_ms = (int) std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t_dec).count();

    e->last[0] = encode_prompt_ms;
    e->last[1] = decode_ms;
    e->last[2] = tokens;
    e->last[3] = (int) n_samples;
    e->last[4] = (int) first_token_ms;

    LOGI("transcribe: samples=%d prompt_toks=%zu enc_prompt=%dms first_tok=%lldms dec=%dms toks=%d",
         (int) n_samples, n_prompt_tokens, encode_prompt_ms, (long long) first_token_ms, decode_ms, tokens);
    return to_jstring(env, out);
}

extern "C" JNIEXPORT jintArray JNICALL
Java_dev_offlineflow_llm_Lfm3AudioEngine_nativeLastRun(JNIEnv *env, jobject, jlong handle) {
    auto *e = reinterpret_cast<Lfm3Audio *>(handle);
    jintArray a = env->NewIntArray(5);
    if (e && a) env->SetIntArrayRegion(a, 0, 5, e->last);
    return a;
}

extern "C" JNIEXPORT jintArray JNICALL
Java_dev_offlineflow_llm_Lfm3AudioEngine_nativeLastStreamRun(JNIEnv *env, jobject, jlong handle) {
    auto *e = reinterpret_cast<Lfm3Audio *>(handle);
    jintArray a = env->NewIntArray(8);
    if (e && a) env->SetIntArrayRegion(a, 0, 8, e->last_stream);
    return a;
}

extern "C" JNIEXPORT jstring JNICALL
Java_dev_offlineflow_llm_Lfm3AudioEngine_nativeBackend(JNIEnv *env, jobject, jlong handle) {
    auto *e = reinterpret_cast<Lfm3Audio *>(handle);
    if (!e) return env->NewStringUTF("cpu");
    return to_jstring(env, e->backend_label);
}

extern "C" JNIEXPORT jboolean JNICALL
Java_dev_offlineflow_llm_Lfm3AudioEngine_nativeSupportsAudioStream(JNIEnv *, jobject, jlong handle) {
    auto *e = reinterpret_cast<Lfm3Audio *>(handle);
    return (e && e->mctx && mtmd_support_audio_stream(e->mctx)) ? JNI_TRUE : JNI_FALSE;
}

// -1 not pinned (no cores given, or not tried yet), 0 the kernel refused, 1 pinned.
extern "C" JNIEXPORT jint JNICALL
Java_dev_offlineflow_llm_Lfm3AudioEngine_nativePinned(JNIEnv *, jobject, jlong handle) {
    auto *e = reinterpret_cast<Lfm3Audio *>(handle);
    return e && e->pin_on ? (jint) e->pin_ok.load() : -1;
}

extern "C" JNIEXPORT void JNICALL
Java_dev_offlineflow_llm_Lfm3AudioEngine_nativeFree(JNIEnv *, jobject, jlong handle) {
    auto *e = reinterpret_cast<Lfm3Audio *>(handle);
    if (e) free_engine(e);
}
