# Parakeet encoder on GPU / fp16: findings and the test-102 benchmark hook

## What test-102 adds (debug, Settings → Testing → "Speech encoder runs on")

Choices: Processor (default) · XNNPACK · NNAPI · NNAPI, fp16 allowed. Applies when speech reloads (the switch
releases it). Only the encoder changes provider; decoder and joiner stay on the CPU. Testing builds only (public
builds always run the CPU path). Any provider that fails to set up or to create the session falls back to the plain
CPU session, and the test logs say what really ran:

- Sentry `cores.encoder_ep`: `cpu`, `xnnpack`, `nnapi`, `nnapi_fp16`, or `fell_back_to_cpu`.
- Sentry `cores.encoder_ms_per_audio_s`: encoder ms per second of audio for the final speech run (the yardstick:
  ~200 on the phone today, 64 on the desktop twin).
- `speech.encoder_ms`, `speech.run_audio_ms` as before.

How: `parakeet_core.cc` appends the provider to the encoder's SessionOptions. NNAPI goes through
`OrtSessionOptionsAppendExecutionProvider_Nnapi`, looked up with dlsym (the sherpa-onnx 2.0.1 AAR's
libonnxruntime.so exports it; checked with pyelftools on the arm64 .so). XNNPACK goes through the generic
`AppendExecutionProvider("XNNPACK")`; the AAR's ORT may not be built with it, in which case it falls back and the
log says `fell_back_to_cpu`.

## Expectations (honest)

- **NNAPI on int8 Parakeet is likely a loss.** The int8 export is dynamic quantization: 223 `DynamicQuantizeLinear` +
  217 `MatMulInteger` (tools/eval/encoder_on_phone/RESULTS.md). NNAPI doesn't take those, so ORT splits the graph
  into many small NNAPI partitions with CPU ops in between, paying copies at every boundary. The fp16 flag only
  relaxes fp32 ops (layer norms, softmax, convolutions), which are a minority of the time. NNAPI is also deprecated
  from Android 15 (the Pixel's driver still exists). Measure, don't assume.
- **XNNPACK**: if present, it takes fp32 conv/gemm; int8 dynamic-quant ops stay on the default CPU EP. Small or no win.
- **The real GPU/fp16 win needs a different model file**, not a provider switch:
  1. **fp16 (or fp32) ONNX export** of Parakeet TDT 0.6B v2 encoder (~1.2 GB fp16). With NNAPI fp16 or a GPU EP the
     whole encoder could run on the Mali-G715, and it also removes the int8 accuracy loss (spot check 0.082 vs 0.091
     WER fp32 vs int8, audit §2.5). Cost: download size doubles, RAM ~1.2 GB while loaded, next to the LLM.
  2. **Static int8 (QDQ) export** calibrated on real speech: QDQ is what NNAPI / QNN delegates accept; dynamic quant
     isn't. Needs calibration audio, which test-102's labeled recordings now provide.
  3. **LiteRT (TFLite) GPU delegate** via a PyTorch → LiteRT conversion of the FastConformer encoder; the most likely
     path to real GPU speed on Tensor (it is what Google's own on-device ASR uses), but the biggest port.

## Plan

1. test-102: Kush runs ~5 dictations on each provider setting (or 1 per setting is enough to see the order of
   magnitude); read `encoder_ms_per_audio_s` and `encoder_ep` in Sentry. If NNAPI fp16 is already < 100 ms/s, keep
   going on that path; otherwise drop NNAPI.
2. Desktop: export fp16 and QDQ-int8 encoders (NeMo → ONNX, same graph as sherpa's), check WER on the real labeled
   clips vs today's int8.
3. Phone: ship the best one behind the same switch as a separate download, measure, then decide. Note this may be
   superseded by the streaming model (STREAMING.md); the same three options apply to its encoder.
