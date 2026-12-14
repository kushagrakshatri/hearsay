// JNI for dev.offlineflow.asr.NativeParakeet: the app's own Parakeet runner (parakeet_core.cc) on the
// ONNX Runtime the sherpa-onnx AAR ships. Every entry point catches C++ exceptions and turns them into a
// Java RuntimeException, so a failure falls back to sherpa instead of crashing the process.
#include <android/log.h>
#include <jni.h>
#include <sched.h>

#include <algorithm>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <vector>

#include "parakeet_core.h"

#define LOG_TAG "HearsayParakeet"

namespace {

// Core pinning (test-102, llm/CpuCores): the calling thread runs pinned for each native call and gets its old
// affinity back after. ONNX Runtime creates its intra-op pool when the session is made, so the pool's threads
// inherit the pinned mask from the init call; the run call pins the thread that joins the pool's work.
struct Pin {
  bool on = false;
  cpu_set_t set;
  int ok = -1;  // -1 not tried, 0 the kernel refused, 1 applied
};

struct ScopedPin {
  cpu_set_t old;
  bool restore = false;
  explicit ScopedPin(Pin &p) {
    if (!p.on) return;
    CPU_ZERO(&old);
    if (sched_getaffinity(0, sizeof(old), &old) != 0) { p.ok = 0; return; }
    if (sched_setaffinity(0, sizeof(p.set), &p.set) == 0) { restore = true; p.ok = 1; }
    else { p.ok = 0; __android_log_print(ANDROID_LOG_WARN, LOG_TAG, "sched_setaffinity refused; running unpinned"); }
  }
  ~ScopedPin() { if (restore) sched_setaffinity(0, sizeof(old), &old); }
};

struct Handle {
  Pin pin;
  std::unique_ptr<hearsay::Parakeet> pk;
  std::vector<float> layer11;  // last run's layer-11 rows (frames x 1024), kept only when asked for
  int32_t layer11_frames = 0;
};

std::string Str(JNIEnv *env, jstring s) {
  const char *c = env->GetStringUTFChars(s, nullptr);
  std::string r(c ? c : "");
  if (c) env->ReleaseStringUTFChars(s, c);
  return r;
}

void Throw(JNIEnv *env, const char *what) {
  __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, "%s", what);
  if (env->ExceptionCheck()) return;
  jclass c = env->FindClass("java/lang/RuntimeException");
  if (c) env->ThrowNew(c, what);
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL Java_dev_offlineflow_asr_NativeParakeet_nativeInit(
    JNIEnv *env, jclass, jstring encoder, jstring decoder, jstring joiner, jint vocab, jint threads, jintArray jcpus, jint ep) {
  try {
    auto h = std::make_unique<Handle>();
    CPU_ZERO(&h->pin.set);
    if (jcpus && env->GetArrayLength(jcpus) > 0) {
      jsize n = env->GetArrayLength(jcpus);
      std::vector<jint> cpus(n);
      env->GetIntArrayRegion(jcpus, 0, n, cpus.data());
      for (jint c : cpus) if (c >= 0 && c < CPU_SETSIZE) { CPU_SET(c, &h->pin.set); h->pin.on = true; }
    }
    {
      ScopedPin pin(h->pin);
      h->pk = std::make_unique<hearsay::Parakeet>(Str(env, encoder), Str(env, decoder), Str(env, joiner), vocab, threads, ep);
    }
    __android_log_print(ANDROID_LOG_INFO, LOG_TAG, "loaded, %d threads, pinned %d, encoder ep %d (asked %d), layer-11 output %s",
                        threads, h->pin.on ? h->pin.ok : -1, h->pk->AppliedEp(), ep, h->pk->HasLayer11() ? "yes" : "no");
    return reinterpret_cast<jlong>(h.release());
  } catch (const std::exception &e) {
    Throw(env, (std::string("Parakeet load failed: ") + e.what()).c_str());
  } catch (...) {
    Throw(env, "Parakeet load failed");
  }
  return 0;
}

JNIEXPORT jboolean JNICALL Java_dev_offlineflow_asr_NativeParakeet_nativeHasLayer11(JNIEnv *, jclass, jlong handle) {
  auto *h = reinterpret_cast<Handle *>(handle);
  return h && h->pk->HasLayer11() ? JNI_TRUE : JNI_FALSE;
}

// Returns [numFrames, n, tokens[n], frames[n], durations[n], hasLayer11, fbankUs, encoderUs, decodeUs].
JNIEXPORT jintArray JNICALL Java_dev_offlineflow_asr_NativeParakeet_nativeRun(
    JNIEnv *env, jclass, jlong handle, jfloatArray samples, jboolean wantLayer11) {
  auto *h = reinterpret_cast<Handle *>(handle);
  if (!h) { Throw(env, "Parakeet is closed"); return nullptr; }
  try {
    jsize n = env->GetArrayLength(samples);
    std::vector<float> a(n);
    env->GetFloatArrayRegion(samples, 0, n, a.data());
    h->layer11.clear();
    h->layer11_frames = 0;
    ScopedPin pin(h->pin);
    auto r = h->pk->Run(a.data(), n, wantLayer11 == JNI_TRUE);
    if (r.has_layer11) {
      h->layer11 = std::move(r.layer11);
      h->layer11_frames = r.num_frames;
    }
    const int32_t k = static_cast<int32_t>(r.tokens.size());
    std::vector<jint> out;
    out.reserve(2 + 3 * k + 4);
    out.push_back(r.num_frames);
    out.push_back(k);
    out.insert(out.end(), r.tokens.begin(), r.tokens.end());
    out.insert(out.end(), r.frames.begin(), r.frames.end());
    out.insert(out.end(), r.durations.begin(), r.durations.end());
    out.push_back(r.has_layer11 ? 1 : 0);
    out.push_back(static_cast<jint>(r.ms_fbank * 1000));
    out.push_back(static_cast<jint>(r.ms_encoder * 1000));
    out.push_back(static_cast<jint>(r.ms_decode * 1000));
    jintArray j = env->NewIntArray(static_cast<jsize>(out.size()));
    if (j) env->SetIntArrayRegion(j, 0, static_cast<jsize>(out.size()), out.data());
    return j;
  } catch (const std::exception &e) {
    Throw(env, (std::string("Parakeet run failed: ") + e.what()).c_str());
  } catch (...) {
    Throw(env, "Parakeet run failed");
  }
  return nullptr;
}

// Layer-11 rows [from, to) of the last run (clipped to its frames), row-major x 1024; null when none were kept.
JNIEXPORT jfloatArray JNICALL Java_dev_offlineflow_asr_NativeParakeet_nativeLayer11Rows(
    JNIEnv *env, jclass, jlong handle, jint from, jint to) {
  auto *h = reinterpret_cast<Handle *>(handle);
  if (!h || h->layer11_frames == 0) return nullptr;
  int32_t a = std::max<int32_t>(0, from), b = std::min<int32_t>(to, h->layer11_frames);
  if (b <= a) return env->NewFloatArray(0);
  const jsize len = static_cast<jsize>((b - a) * hearsay::Parakeet::kLayer11Dim);
  jfloatArray j = env->NewFloatArray(len);
  if (j) env->SetFloatArrayRegion(j, 0, len, h->layer11.data() + static_cast<size_t>(a) * hearsay::Parakeet::kLayer11Dim);
  return j;
}

// -1 not pinned (no cores given), 0 the kernel refused, 1 pinned (as of the last native call).
JNIEXPORT jint JNICALL Java_dev_offlineflow_asr_NativeParakeet_nativePinned(JNIEnv *, jclass, jlong handle) {
  auto *h = reinterpret_cast<Handle *>(handle);
  return h && h->pin.on ? h->pin.ok : -1;
}

// The encoder's execution provider as it runs (Parakeet::kEp*), or -1 when the one asked for fell back to the CPU.
JNIEXPORT jint JNICALL Java_dev_offlineflow_asr_NativeParakeet_nativeEp(JNIEnv *, jclass, jlong handle) {
  auto *h = reinterpret_cast<Handle *>(handle);
  return h ? h->pk->AppliedEp() : 0;
}

JNIEXPORT void JNICALL Java_dev_offlineflow_asr_NativeParakeet_nativeFree(JNIEnv *, jclass, jlong handle) {
  delete reinterpret_cast<Handle *>(handle);
}

}  // extern "C"
