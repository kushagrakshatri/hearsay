// Desktop smoke test exercising both:
//   (1) Whole-clip flow: mtmd_bitmap_init_from_audio + mtmd_tokenize + mtmd_helper_eval_chunks + greedy decode
//   (2) Streaming prefill flow (--stream [hop_ms]): mtmd_audio_stream_init (n_prompt = 0) + incremental
//       push/step + KV embedding prefill + flush(true) + suffix + greedy decode
// matching llm/src/main/cpp/lfm3_audio_jni.cpp.
//
// Usage:
//   lfm3_audio_smoke [--stream [hop_ms]] [--repeat N] [--split-test] [--dynamic1 STR] [--dynamic2 STR] <model.gguf> <mmproj.gguf> <wav_16k_mono> [system_prompt] [threads] [max_tokens]
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

namespace {

bool read_wav_16k_mono(const char *path, std::vector<float> &pcm, int &sample_rate) {
    FILE *f = std::fopen(path, "rb");
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path); return false; }

    char riff[4];
    uint32_t riff_size = 0;
    char wave[4];
    if (std::fread(riff, 1, 4, f) != 4 || std::memcmp(riff, "RIFF", 4) != 0 ||
        std::fread(&riff_size, 4, 1, f) != 1 ||
        std::fread(wave, 1, 4, f) != 4 || std::memcmp(wave, "WAVE", 4) != 0) {
        std::fprintf(stderr, "not a RIFF/WAVE file: %s\n", path);
        std::fclose(f);
        return false;
    }

    uint16_t audio_fmt = 0, channels = 0, bits = 0;
    uint32_t rate = 0;
    std::vector<uint8_t> data;
    while (true) {
        char id[4];
        uint32_t sz = 0;
        if (std::fread(id, 1, 4, f) != 4 || std::fread(&sz, 4, 1, f) != 1) break;
        if (std::memcmp(id, "fmt ", 4) == 0 && sz >= 16) {
            std::vector<uint8_t> fmt(sz);
            if (std::fread(fmt.data(), 1, sz, f) != sz) break;
            std::memcpy(&audio_fmt, fmt.data() + 0, 2);
            std::memcpy(&channels, fmt.data() + 2, 2);
            std::memcpy(&rate, fmt.data() + 4, 4);
            std::memcpy(&bits, fmt.data() + 14, 2);
        } else if (std::memcmp(id, "data", 4) == 0) {
            data.resize(sz);
            if (std::fread(data.data(), 1, sz, f) != sz) { std::fclose(f); return false; }
        } else {
            std::fseek(f, (long) sz, SEEK_CUR);
        }
        if (sz & 1) std::fseek(f, 1, SEEK_CUR);
    }
    std::fclose(f);

    if (channels != 1 || rate == 0 || data.empty()) {
        std::fprintf(stderr, "unsupported WAV format: fmt=%u ch=%u rate=%u bits=%u\n", audio_fmt, channels, rate, bits);
        return false;
    }
    sample_rate = (int) rate;
    if (audio_fmt == 1 && bits == 16) {
        const size_t n = data.size() / 2;
        pcm.resize(n);
        const int16_t *s = reinterpret_cast<const int16_t *>(data.data());
        for (size_t i = 0; i < n; ++i) pcm[i] = s[i] / 32768.0f;
        return true;
    }
    if (audio_fmt == 3 && bits == 32) {
        const size_t n = data.size() / 4;
        pcm.resize(n);
        std::memcpy(pcm.data(), data.data(), n * sizeof(float));
        return true;
    }
    std::fprintf(stderr, "unsupported sample format: fmt=%u bits=%u\n", audio_fmt, bits);
    return false;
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
    llama_context *ctx,
    llama_batch_ext *batch,
    const std::vector<llama_token> &toks,
    int n_batch,
    int n_ctx,
    int margin,
    llama_pos &n_past,
    bool logits_last) {
    if (toks.empty()) return true;
    if ((int) n_past + (int) toks.size() >= n_ctx - margin) return false;
    size_t i = 0;
    while (i < toks.size()) {
        llama_batch_ext_clear(batch);
        int32_t added = 0;
        int32_t last_idx = -1;
        for (; i < toks.size() && added < n_batch; ++i, ++added) {
            last_idx = llama_batch_ext_add_token(batch, 0, toks[i]);
            if (last_idx < 0) return false;
            llama_pos pos = n_past++;
            llama_batch_ext_set_pos(batch, last_idx, &pos);
        }
        if (logits_last && i == toks.size() && last_idx >= 0) {
            llama_batch_ext_set_output_logits(batch, last_idx, true);
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) return false;
    }
    return true;
}

bool prefill_embd_rows(
    llama_context *ctx,
    llama_batch_ext *batch,
    const float *embd,
    int32_t n_rows,
    int n_embd,
    int n_batch,
    int n_ctx,
    llama_pos &n_past) {
    if (n_rows <= 0) return true;
    if ((int) n_past + n_rows >= n_ctx - 32) return false;
    int32_t off = 0;
    while (off < n_rows) {
        const int32_t chunk = std::min(n_batch, n_rows - off);
        llama_batch_ext_clear(batch);
        for (int32_t k = 0; k < chunk; ++k) {
            const llama_embd e = { embd + (size_t) (off + k) * (size_t) n_embd, 1, (size_t) n_embd };
            const int32_t idx = llama_batch_ext_add_embd(batch, 0, e);
            if (idx < 0) return false;
            const llama_pos p = n_past++;
            const llama_pos pos[4] = { p, p, p, p };
            llama_batch_ext_set_pos(batch, idx, pos);
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) return false;
        off += chunk;
    }
    return true;
}

bool greedy_decode(
    llama_context *ctx,
    const llama_vocab *vocab,
    llama_sampler *sampler,
    llama_batch_ext *batch,
    llama_pos &n_past,
    int max_tokens,
    std::string &out,
    int &tokens,
    std::chrono::steady_clock::time_point t_origin,
    int &first_token_ms) {
    const int budget = std::min<int>(std::max<int>(1, max_tokens), (int) llama_n_ctx(ctx) - (int) n_past - 1);
    out.clear();
    tokens = 0;
    first_token_ms = -1;
    llama_sampler_reset(sampler);
    char piece[256];
    for (int i = 0; i < budget; ++i) {
        llama_token tok = llama_sampler_sample(sampler, ctx, -1);
        if (llama_vocab_is_eog(vocab, tok)) break;
        int n = llama_token_to_piece(vocab, tok, piece, sizeof(piece), 0, false);
        if (n > 0) {
            if (first_token_ms < 0) {
                first_token_ms = (int) std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t_origin).count();
            }
            out.append(piece, n);
        }
        ++tokens;
        if (i + 1 >= budget) break;
        llama_batch_ext_clear(batch);
        int32_t idx = llama_batch_ext_add_token(batch, 0, tok);
        if (idx < 0) break;
        llama_pos pos = n_past++;
        llama_batch_ext_set_pos(batch, idx, &pos);
        llama_batch_ext_set_output_logits(batch, idx, true);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            std::fprintf(stderr, "decode failed at %d\n", i);
            return false;
        }
    }
    return true;
}

} // namespace

int main(int argc, char **argv) {
    bool stream_mode = false;
    bool split_test = false;
    int hop_ms = 480;
    int repeat = 1;
    std::string dynamic1 = "\nOn-screen names: Sutter, Splitwise.";
    std::string dynamic2 = "\nOn-screen names: Emile, Claus, Jenny, Montigny.";
    std::vector<const char *> pos_args;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--stream") == 0) {
            stream_mode = true;
            if (i + 1 < argc) {
                char *end = nullptr;
                long v = std::strtol(argv[i + 1], &end, 10);
                if (end && *end == '\0' && v > 0) {
                    hop_ms = (int) v;
                    ++i;
                }
            }
        } else if (std::strcmp(argv[i], "--split-test") == 0) {
            split_test = true;
            stream_mode = true;
            repeat = std::max(repeat, 2);
        } else if (std::strcmp(argv[i], "--dynamic1") == 0 && i + 1 < argc) {
            dynamic1 = argv[++i];
        } else if (std::strcmp(argv[i], "--dynamic2") == 0 && i + 1 < argc) {
            dynamic2 = argv[++i];
        } else if (std::strcmp(argv[i], "--repeat") == 0 && i + 1 < argc) {
            repeat = std::max(1, std::atoi(argv[++i]));
        } else {
            pos_args.push_back(argv[i]);
        }
    }

    if (pos_args.size() < 3) {
        std::fprintf(stderr, "usage: %s [--stream [hop_ms]] [--repeat N] [--split-test] [--dynamic1 STR] [--dynamic2 STR] <model.gguf> <mmproj.gguf> <wav_16k_mono> [system_prompt] [threads] [max_tokens]\n", argv[0]);
        return 2;
    }
    const char *model_path = pos_args[0];
    const char *mmproj_path = pos_args[1];
    const char *wav_path = pos_args[2];
    const std::string sys = pos_args.size() > 3 ? pos_args[3] : "Perform ASR in English.";
    const int threads = pos_args.size() > 4 ? std::atoi(pos_args[4]) : 4;
    const int max_tokens = pos_args.size() > 5 ? std::atoi(pos_args[5]) : 256;

    std::vector<float> pcm;
    int sr = 0;
    if (!read_wav_16k_mono(wav_path, pcm, sr)) return 1;

    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    mtmd_helper_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    if (const char *bp = std::getenv("GGML_BACKEND_PATH")) {
        ggml_backend_load_all_from_path(bp);
    } else {
        ggml_backend_load_all();
    }
    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    ggml_backend_dev_t cpu_devs[2] = { ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr };
    if (cpu_devs[0]) mp.devices = cpu_devs;
    llama_model *model = llama_model_load_from_file(model_path, mp);
    if (!model) { std::fprintf(stderr, "failed to load model: %s\n", model_path); return 1; }
    const llama_vocab *vocab = llama_model_get_vocab(model);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 2048;
    cp.n_batch = 512;
    cp.n_ubatch = 512;
    cp.n_seq_max = 1;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) { std::fprintf(stderr, "failed to init context\n"); return 1; }

    mtmd_context_params mtp = mtmd_context_params_default();
    mtp.use_gpu = false;
    mtp.print_timings = false;
    mtp.n_threads = threads;
    mtp.warmup = false;
    mtmd_context *mctx = mtmd_init_from_file(mmproj_path, model, mtp);
    if (!mctx) { std::fprintf(stderr, "failed to load mmproj: %s\n", mmproj_path); return 1; }

    const int n_ctx = (int) llama_n_ctx(ctx);
    const int n_batch = (int) cp.n_batch;
    const int n_embd = (int) llama_model_n_embd_inp(model);

    std::fprintf(stderr, "loaded: mode=%s hop_ms=%d sr=%d expected_sr=%d samples=%zu (%.2fs) n_embd=%d supports_audio=%d supports_stream=%d\n",
                 stream_mode ? "stream" : "whole", hop_ms,
                 sr, mtmd_get_audio_sample_rate(mctx), pcm.size(), (double) pcm.size() / sr,
                 n_embd, mtmd_support_audio(mctx) ? 1 : 0, mtmd_support_audio_stream(mctx) ? 1 : 0);

    llama_sampler *sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(sampler, llama_sampler_init_greedy());
    llama_batch_ext *batch = llama_batch_ext_init(ctx);

    llama_memory_seq_rm(llama_get_memory(ctx), 0, -1, -1);

    std::string out;
    int tokens = 0;

    if (!stream_mode) {
        const auto t_enc = std::chrono::steady_clock::now();
        std::string prompt = "<|im_start|>system\n" + sys +
                             "<|im_end|>\n<|im_start|>user\n" +
                             mtmd_default_marker() +
                             "<|im_end|>\n<|im_start|>assistant\n";

        mtmd::bitmap_ptr bmp(mtmd_bitmap_init_from_audio(pcm.size(), pcm.data()));
        mtmd::input_chunks_ptr chunks(mtmd_input_chunks_init());
        const mtmd_input_text text{ prompt.c_str(), prompt.size(), true, true };
        const mtmd_bitmap *bmps[1] = { bmp.get() };
        int32_t tok_rc = mtmd_tokenize(mctx, chunks.get(), &text, bmps, 1);
        if (tok_rc != 0) { std::fprintf(stderr, "mtmd_tokenize failed: %d\n", tok_rc); return 1; }

        llama_pos n_past = 0;
        int32_t eval_rc = mtmd_helper_eval_chunks(mctx, ctx, chunks.get(), 0, 0, n_batch, true, &n_past);
        if (eval_rc != 0) { std::fprintf(stderr, "mtmd_helper_eval_chunks failed: %d\n", eval_rc); return 1; }
        const int enc_ms = (int) std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t_enc).count();

        const auto t_dec = std::chrono::steady_clock::now();
        int first_token_ms = -1;
        if (!greedy_decode(ctx, vocab, sampler, batch, n_past, max_tokens, out, tokens, t_enc, first_token_ms)) return 1;
        const int dec_ms = (int) std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t_dec).count();

        std::fprintf(stderr, "stats: mode=whole prompt_toks=%zu n_past=%d enc_prompt_ms=%d first_token_ms=%d dec_ms=%d total_ms=%d tokens=%d\n",
                     mtmd_helper_get_n_tokens(chunks.get()), (int) n_past, enc_ms, first_token_ms, dec_ms, enc_ms + dec_ms, tokens);
    } else {
        if (!mtmd_support_audio_stream(mctx)) {
            std::fprintf(stderr, "mmproj does not support audio streaming\n");
            return 1;
        }
        constexpr size_t kMaxPrefixSnapshotBytes = 64u * 1024u * 1024u;
        std::string cached_sys;
        llama_pos cached_prefix_pos = 0;
        std::vector<uint8_t> cached_prefix_state;
        std::string first_out;
        std::string first_dyn;

        for (int pass = 1; pass <= repeat; ++pass) {
            const std::string dyn_sys = split_test ? ((pass == 1) ? dynamic1 : dynamic2) : "";
            mtmd_audio_stream_params sp = mtmd_audio_stream_params_default();
            sp.n_prompt = 0;
            sp.prompt = nullptr;
            sp.step_ms = hop_ms;
            mtmd_audio_stream *stream = mtmd_audio_stream_init(mctx, sp);
            if (!stream) { std::fprintf(stderr, "mtmd_audio_stream_init failed\n"); return 1; }

            llama_pos n_past = 0;
            bool cache_hit = false;
            size_t static_tok_count = 0;
            size_t dyn_tok_count = 0;
            const auto t_prefix = std::chrono::steady_clock::now();
            if (sys == cached_sys && !cached_prefix_state.empty()) {
                llama_memory_seq_rm(llama_get_memory(ctx), 0, -1, -1);
                const size_t restored = llama_state_seq_set_data(
                    ctx, cached_prefix_state.data(), cached_prefix_state.size(), 0);
                if (restored > 0) {
                    n_past = cached_prefix_pos;
                    static_tok_count = (size_t) n_past;
                    cache_hit = true;
                } else {
                    std::fprintf(stderr, "prefix snapshot restore failed; falling back to prefill\n");
                    cached_sys.clear();
                    cached_prefix_pos = 0;
                    cached_prefix_state.clear();
                }
            }
            if (!cache_hit) {
                llama_memory_seq_rm(llama_get_memory(ctx), 0, -1, -1);
                const std::string static_prefix = "<|im_start|>system\n" + sys;
                std::vector<llama_token> static_toks;
                if (!tokenize_text(vocab, static_prefix, /*add_special=*/true, /*parse_special=*/true, static_toks) ||
                    !prefill_tokens(ctx, batch, static_toks, n_batch, n_ctx, 32, n_past, /*logits_last=*/false)) {
                    std::fprintf(stderr, "static prefix prefill failed\n");
                    mtmd_audio_stream_free(stream);
                    return 1;
                }
                static_tok_count = static_toks.size();
                const size_t state_size = llama_state_seq_get_size(ctx, 0);
                if (state_size > 0 && state_size <= kMaxPrefixSnapshotBytes) {
                    std::vector<uint8_t> buf(state_size);
                    const size_t written = llama_state_seq_get_data(ctx, buf.data(), buf.size(), 0);
                    if (written > 0) {
                        buf.resize(written);
                        cached_sys = sys;
                        cached_prefix_pos = n_past;
                        cached_prefix_state = std::move(buf);
                    }
                }
            }
            {
                const std::string tail = dyn_sys + "<|im_end|>\n<|im_start|>user\n";
                std::vector<llama_token> dyn_toks;
                if (!tokenize_text(vocab, tail, /*add_special=*/false, /*parse_special=*/true, dyn_toks) ||
                    !prefill_tokens(ctx, batch, dyn_toks, n_batch, n_ctx, 32, n_past, /*logits_last=*/false)) {
                    std::fprintf(stderr, "dynamic tail prefill failed\n");
                    mtmd_audio_stream_free(stream);
                    return 1;
                }
                dyn_tok_count = dyn_toks.size();
            }
            const int prefix_ms = (int) std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t_prefix).count();

            if (split_test && pass >= 2 && !cache_hit) {
                std::fprintf(stderr, "ERROR: expected cache_hit=1 on split-test pass %d!\n", pass);
                mtmd_audio_stream_free(stream);
                return 1;
            }

            const size_t hop_samples = (size_t) std::max(1, hop_ms * sr / 1000);
            int64_t stream_push_ms = 0;
            int total_rows_pushed = 0;
            for (size_t off = 0; off < pcm.size(); off += hop_samples) {
                const size_t n = std::min(hop_samples, pcm.size() - off);
                const auto t_p = std::chrono::steady_clock::now();
                if (mtmd_audio_stream_push(stream, pcm.data() + off, n) != 0) {
                    std::fprintf(stderr, "mtmd_audio_stream_push failed\n");
                    mtmd_audio_stream_free(stream);
                    return 1;
                }
                while (true) {
                    const int32_t n_rows = mtmd_audio_stream_step(stream, LLAMA_TOKEN_NULL);
                    if (n_rows < 0) {
                        if (n_rows == -1) break;
                        std::fprintf(stderr, "mtmd_audio_stream_step error: %d\n", n_rows);
                        mtmd_audio_stream_free(stream);
                        return 1;
                    }
                    if (n_rows == 0) break;
                    const float *embd = mtmd_audio_stream_get_output_embd(stream);
                    if (!prefill_embd_rows(ctx, batch, embd, n_rows, n_embd, n_batch, n_ctx, n_past)) {
                        std::fprintf(stderr, "prefill_embd_rows failed during push\n");
                        mtmd_audio_stream_free(stream);
                        return 1;
                    }
                    total_rows_pushed += n_rows;
                }
                stream_push_ms += std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t_p).count();
            }

            const auto t_flush = std::chrono::steady_clock::now();
            if (mtmd_audio_stream_flush(stream, /*end=*/true) != 0) {
                std::fprintf(stderr, "mtmd_audio_stream_flush failed\n");
                mtmd_audio_stream_free(stream);
                return 1;
            }
            int flush_rows = 0;
            while (true) {
                const int32_t n_rows = mtmd_audio_stream_step(stream, LLAMA_TOKEN_NULL);
                if (n_rows < 0) {
                    if (n_rows == -1) break;
                    std::fprintf(stderr, "mtmd_audio_stream_step flush error: %d\n", n_rows);
                    mtmd_audio_stream_free(stream);
                    return 1;
                }
                if (n_rows == 0) break;
                const float *embd = mtmd_audio_stream_get_output_embd(stream);
                if (!prefill_embd_rows(ctx, batch, embd, n_rows, n_embd, n_batch, n_ctx, n_past)) {
                    std::fprintf(stderr, "prefill_embd_rows failed during flush\n");
                    mtmd_audio_stream_free(stream);
                    return 1;
                }
                flush_rows += n_rows;
            }
            const std::string suffix = "<|im_end|>\n<|im_start|>assistant\n";
            std::vector<llama_token> suffix_toks;
            if (!tokenize_text(vocab, suffix, /*add_special=*/false, /*parse_special=*/true, suffix_toks) ||
                !prefill_tokens(ctx, batch, suffix_toks, n_batch, n_ctx, 1, n_past, /*logits_last=*/true)) {
                std::fprintf(stderr, "suffix prefill failed\n");
                mtmd_audio_stream_free(stream);
                return 1;
            }
            const int flush_ms = (int) std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t_flush).count();
            const llama_pos prompt_end_pos = n_past;

            const auto t_dec = std::chrono::steady_clock::now();
            int first_token_ms = -1;
            if (!greedy_decode(ctx, vocab, sampler, batch, n_past, max_tokens, out, tokens, t_flush, first_token_ms)) {
                mtmd_audio_stream_free(stream);
                return 1;
            }
            const int dec_ms = (int) std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t_dec).count();

            mtmd_audio_stream_free(stream);

            std::fprintf(stderr, "stats: mode=stream pass=%d/%d cache_hit=%d snapshot_bytes=%zu hop_ms=%d static_toks=%zu dyn_toks=%zu push_rows=%d flush_rows=%d prompt_toks=%d prefix_ms=%d stream_push_ms=%lld flush_ms=%d first_token_ms=%d decode_ms=%d post_release_ms=%d tokens=%d\n",
                         pass, repeat, cache_hit ? 1 : 0, cached_prefix_state.size(),
                         hop_ms, static_tok_count, dyn_tok_count, total_rows_pushed, flush_rows, (int) prompt_end_pos,
                         prefix_ms, (long long) stream_push_ms, flush_ms, first_token_ms, dec_ms, flush_ms + dec_ms, tokens);
            std::fprintf(stderr, "pass %d/%d out: %s\n", pass, repeat, out.c_str());

            if (pass == 1) {
                first_out = out;
                first_dyn = dyn_sys;
            } else if (dyn_sys == first_dyn && out != first_out) {
                std::fprintf(stderr, "ERROR: pass %d output mismatch!\n  pass 1: %s\n  pass %d: %s\n",
                             pass, first_out.c_str(), pass, out.c_str());
                return 1;
            }
        }
    }

    std::printf("%s\n", out.c_str());

    mtmd_free(mctx);
    llama_batch_ext_free(batch);
    llama_sampler_free(sampler);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
