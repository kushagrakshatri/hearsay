package dev.offlineflow.cleanup

import java.io.DataInputStream
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale

/**
 * Picks which of the user's names and terms to show the "Hearsay Clean + names" model for one stretch of speech: the learned
 * character-CNN retriever its training used (fine-tune runs 3-4, tools/eval/finetune/retriever.py on ft/qwen3-cleanup), run
 * here in plain Kotlin from its weights (assets/retriever/names_retriever_v1.bin, 178k parameters; packed and checked against
 * the torch model and its ONNX export by tools/retriever/make_app_retriever.py).
 *
 * The transcript is encoded once; every 1-4 word window is pooled from the characters it covers. Each candidate is encoded on
 * its own (cached by spelling). A candidate's score is its best cosine against any window; [pick] keeps the top 4 that score
 * at least 0.45 (run 4's setting). Featurization matches retriever.py exactly: the transcript is split on whitespace, each
 * word lowercased and stripped to a-z0-9, words joined by one space; a candidate is lowercased (’ as ') character by character.
 * Pure JVM (no Android types), so the parity test runs in CI's unit tests.
 */
class NameRetriever private constructor(
    private val emb: FloatArray,
    private val c1: Conv, private val c2: Conv, private val c3: Conv,
    /** proj.weight transposed (2*HID x DIM), row-major, and its bias. */
    private val projWT: FloatArray, private val projB: FloatArray,
) {
    /** Weights of one Conv1d, kept as [tap][in][out] so the inner loop runs over output channels. */
    private class Conv(val outC: Int, val inC: Int, val k: Int, val w: FloatArray, val b: FloatArray)

    private val entryCache = object : LinkedHashMap<String, FloatArray>(64, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, FloatArray>?) = size > 1024
    }

    /** Every candidate's score against [transcript], in the order given (0 for all when the transcript has no words). */
    fun scores(transcript: String, entries: List<String>): FloatArray {
        val toks = normTokens(transcript)
        val out = FloatArray(entries.size)
        if (toks.isEmpty() || entries.isEmpty()) return out
        val starts = IntArray(toks.size); val ends = IntArray(toks.size)
        val sb = StringBuilder()
        for ((i, t) in toks.withIndex()) {
            if (i > 0) sb.append(' ')
            starts[i] = sb.length; sb.append(t); ends[i] = sb.length
        }
        val f = feats(encChars(sb.toString()))
        val ev = entries.map { entryVec(it) }
        for (i in toks.indices) for (j in i + 1..minOf(toks.size, i + MAXW)) {
            val w = pool(f, starts[i], ends[j - 1])
            for ((n, e) in ev.withIndex()) {
                var dot = 0f
                for (d in 0 until DIM) dot += w[d] * e[d]
                // First window sets it; then the best (torch: max over windows).
                if ((i == 0 && j == 1) || dot > out[n]) out[n] = dot
            }
        }
        return out
    }

    /**
     * The candidates to show, best first: of [entries] (no duplicates), the top [k] that score at least [minScore]
     * (retriever.py gate(); ties keep the given order, like Python's stable sort).
     */
    fun pick(transcript: String, entries: List<String>, k: Int = K, minScore: Double = MIN_SCORE): List<String> {
        val pool = entries.filter { it.isNotBlank() }
        if (pool.isEmpty()) return emptyList()
        val s = scores(transcript, pool)
        return pool.indices.sortedWith(compareByDescending<Int> { s[it] }).take(k)
            .filter { s[it].toDouble() >= minScore }.map { pool[it] }
    }

    @Synchronized private fun entryVec(term: String): FloatArray =
        entryCache[term] ?: encChars(term).let { ids ->
            if (ids.isEmpty()) FloatArray(DIM) else { val f = feats(ids); pool(f, 0, ids.size) }
        }.also { entryCache[term] = it }

    /** Per-character features (L x HID, row-major) of one text with no padding: retriever.py Enc.feats. */
    private fun feats(ids: IntArray): FloatArray {
        val n = ids.size
        val x0 = FloatArray(n * EMB)
        for (t in 0 until n) System.arraycopy(emb, ids[t] * EMB, x0, t * EMB, EMB)
        val x1 = conv(c1, x0, n)
        relu(x1)
        val r2 = conv(c2, x1, n); relu(r2)
        for (i in x1.indices) x1[i] += r2[i]
        val r3 = conv(c3, x1, n); relu(r3)
        for (i in x1.indices) x1[i] += r3[i]
        return x1
    }

    private fun relu(a: FloatArray) { for (i in a.indices) if (a[i] < 0f) a[i] = 0f }

    /**
     * Conv1d with zero padding k/2 over a time-major input (L x inC) -> (L x outC). Written as row updates over output
     * channels (weights kept [tap][in][out]) so the compiler can vectorize the inner loop.
     */
    private fun conv(c: Conv, x: FloatArray, n: Int): FloatArray {
        val outC = c.outC; val inC = c.inC
        val out = FloatArray(n * outC)
        val pad = c.k / 2
        for (t in 0 until n) {
            val ob = t * outC
            System.arraycopy(c.b, 0, out, ob, outC)
            for (j in 0 until c.k) {
                val s = t + j - pad
                if (s < 0 || s >= n) continue
                val xb = s * inC
                for (i in 0 until inC) {
                    val a = x[xb + i]
                    if (a == 0f) continue // most features after relu are zero
                    val wb = (j * inC + i) * outC
                    for (o in 0 until outC) out[ob + o] += c.w[wb + o] * a
                }
            }
        }
        return out
    }

    /** Max and mean over characters [from, to) of [f], projected and normalized: retriever.py Enc.pool. */
    private fun pool(f: FloatArray, from: Int, to: Int): FloatArray {
        val v = FloatArray(2 * HID)
        for (c in 0 until HID) v[c] = Float.NEGATIVE_INFINITY
        for (t in from until to) {
            val b = t * HID
            for (c in 0 until HID) {
                val x = f[b + c]
                if (x > v[c]) v[c] = x
                v[HID + c] += x
            }
        }
        val cnt = maxOf(1, to - from).toFloat()
        for (c in 0 until HID) v[HID + c] /= cnt
        val y = projB.copyOf()
        for (i in 0 until 2 * HID) {
            val a = v[i]
            if (a == 0f) continue
            val rb = i * DIM
            for (d in 0 until DIM) y[d] += projWT[rb + d] * a
        }
        var norm = 0.0
        for (d in 0 until DIM) norm += y[d].toDouble() * y[d]
        val s = (1.0 / maxOf(Math.sqrt(norm), 1e-12)).toFloat()
        for (d in 0 until DIM) y[d] *= s
        return y
    }

    companion object {
        /** Run 4's gate (tools/eval/finetune/RESULTS.md, threshold sweep): top 4, score >= 0.45. */
        const val K = 4
        const val MIN_SCORE = 0.45
        const val ASSET = "retriever/names_retriever_v1.bin"

        private const val CHARS = " abcdefghijklmnopqrstuvwxyz0123456789'.-&+"
        private const val MAXW = 4
        private const val EMB = 32
        private const val HID = 128
        private const val DIM = 128

        /** retriever.py enc_chars: lowercase, ’ as ', each code point to its id (0 pad, 1 unknown). */
        fun encChars(s: String): IntArray {
            val t = s.lowercase(Locale.ROOT).replace('\u2019', '\'')
            return t.codePoints().map { cp -> val i = if (cp < 0x10000) CHARS.indexOf(cp.toChar()) else -1; if (i >= 0) i + 2 else 1 }
                .toArray()
        }

        /** retriever.py norm_tokens: whitespace-split words, lowercased, ’ as ', stripped to a-z0-9; empty words dropped. */
        fun normTokens(text: String): List<String> {
            val out = ArrayList<String>()
            val cur = StringBuilder()
            fun flush() {
                if (cur.isEmpty()) return
                val w = cur.toString().lowercase(Locale.ROOT).replace('\u2019', '\'').filter { it in 'a'..'z' || it in '0'..'9' }
                if (w.isNotEmpty()) out += w
                cur.setLength(0)
            }
            for (ch in text) if (isPySpace(ch)) flush() else cur.append(ch)
            flush()
            return out
        }

        /** Python's str.isspace() for one character (str.split() with no argument splits on these). */
        private fun isPySpace(c: Char): Boolean =
            c in '\u0009'..'\u000d' || c in '\u001c'..'\u0020' || c == '\u0085' || c == '\u00a0' || c == '\u1680' ||
                c in '\u2000'..'\u200a' || c == '\u2028' || c == '\u2029' || c == '\u202f' || c == '\u205f' || c == '\u3000'

        /** Reads the packed weights (tools/retriever/make_app_retriever.py). */
        fun load(input: InputStream): NameRetriever {
            val d = DataInputStream(input.buffered())
            val head = ByteArray(4); d.readFully(head)
            check(String(head, Charsets.US_ASCII) == "HSNR") { "not a names retriever file" }
            fun int(): Int { val b = ByteArray(4); d.readFully(b); return ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN).int }
            check(int() == 1) { "unknown names retriever version" }
            val count = int()
            val tensors = ArrayList<Pair<IntArray, FloatArray>>()
            repeat(count) {
                val shape = IntArray(int()) { int() }
                val n = shape.fold(1) { a, b -> a * b }
                val bytes = ByteArray(n * 4); d.readFully(bytes)
                val fl = FloatArray(n); ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(fl)
                tensors += shape to fl
            }
            check(tensors.size == 9) { "names retriever file has ${tensors.size} tensors" }
            fun conv(w: Pair<IntArray, FloatArray>, b: Pair<IntArray, FloatArray>): Conv {
                val (o, i, k) = w.first.let { Triple(it[0], it[1], it[2]) }
                // torch (out, in, k) -> (k, in, out)
                val t = FloatArray(o * i * k)
                for (oo in 0 until o) for (ii in 0 until i) for (kk in 0 until k) t[(kk * i + ii) * o + oo] = w.second[(oo * i + ii) * k + kk]
                return Conv(o, i, k, t, b.second)
            }
            val emb = tensors[0]
            check(emb.first.contentEquals(intArrayOf(CHARS.length + 2, EMB))) { "unexpected embedding shape" }
            val proj = tensors[7]
            check(proj.first.contentEquals(intArrayOf(DIM, 2 * HID))) { "unexpected projection shape" }
            val projT = FloatArray(DIM * 2 * HID)
            for (d in 0 until DIM) for (i in 0 until 2 * HID) projT[i * DIM + d] = proj.second[d * 2 * HID + i]
            return NameRetriever(emb.second, conv(tensors[1], tensors[2]), conv(tensors[3], tensors[4]), conv(tensors[5], tensors[6]),
                projT, tensors[8].second)
        }
    }
}
