package com.oryon.ai.runtime

import com.oryon.ai.crypto.OryonPqcEnvelopeCipher
import java.nio.charset.StandardCharsets
import java.util.Locale
import kotlin.math.ceil

data class BenchmarkSample(
    val elapsedSec: Long,
    val ttftMs: Long,
    val decodeTokPerSec: Double,
    val thermalTier: SiliconThermalTier,
    val batteryTempC: Float,
    val rssMb: Long,
    val pqcEncryptMicros: Long,
)

data class BenchmarkSummary(
    val deviceProfile: String,
    val durationSec: Long,
    val sampleCount: Int,
    val p50TtftMs: Long,
    val p95TtftMs: Long,
    val peakDecodeTokPerSec: Double,
    val sustainedDecodeTokPerSec: Double,
    val sustainedRetentionPct: Double,
    val thermalThrottlePct: Double,
    val peakBatteryTempC: Float,
    val peakRssMb: Long,
    val avgPqcEncryptMicros: Long,
    val passedUltraGate: Boolean,
)

/**
 * Tracks 10-minute sustained silicon benchmarks (TTFT p50/p95, decode tok/s retention,
 * thermal throttle fraction, RSS, and ML-KEM-768 latency) and runs instant 0-token micro-benches.
 */
class SiliconBenchmarkHarness(
    private val deviceProfile: String = "SM8750_HTP_V79",
) {
    private val samples = mutableListOf<BenchmarkSample>()

    @Synchronized
    fun record(sample: BenchmarkSample) {
        samples += sample
    }

    @Synchronized
    fun clear() {
        samples.clear()
    }

    @Synchronized
    fun sampleCount(): Int = samples.size

    @Synchronized
    fun summarize(): BenchmarkSummary {
        if (samples.isEmpty()) {
            return BenchmarkSummary(
                deviceProfile = deviceProfile,
                durationSec = 0L,
                sampleCount = 0,
                p50TtftMs = 0L,
                p95TtftMs = 0L,
                peakDecodeTokPerSec = 0.0,
                sustainedDecodeTokPerSec = 0.0,
                sustainedRetentionPct = 0.0,
                thermalThrottlePct = 0.0,
                peakBatteryTempC = 0f,
                peakRssMb = 0L,
                avgPqcEncryptMicros = 0L,
                passedUltraGate = false,
            )
        }

        val count = samples.size
        val minElapsed = samples.minOf { it.elapsedSec }
        val maxElapsed = samples.maxOf { it.elapsedSec }
        val durationSec = if (count > 1 && minElapsed > 0L) {
            (maxElapsed - minElapsed).coerceAtLeast(0L)
        } else {
            maxElapsed.coerceAtLeast(0L)
        }

        val sortedTtft = samples.map { it.ttftMs }.sorted()
        val p50TtftMs = nearestRankPercentile(sortedTtft, 50.0)
        val p95TtftMs = nearestRankPercentile(sortedTtft, 95.0)

        val peakDecode = samples.maxOf { it.decodeTokPerSec }.coerceAtLeast(0.0)
        val tailCount = maxOf(1, ceil(count * 0.30).toInt())
        val sustainedDecode = samples.takeLast(tailCount)
            .map { it.decodeTokPerSec }
            .average()
            .coerceAtLeast(0.0)
        val retentionPct = if (peakDecode > 0.0) {
            ((sustainedDecode / peakDecode) * 100.0).coerceIn(0.0, 100.0)
        } else {
            0.0
        }

        val throttledCount = samples.count {
            it.thermalTier == SiliconThermalTier.THROTTLED || it.thermalTier == SiliconThermalTier.CRITICAL
        }
        val throttlePct = (throttledCount.toDouble() / count.toDouble()) * 100.0
        val peakTempC = samples.maxOf { it.batteryTempC }
        val peakRssMb = samples.maxOf { it.rssMb }
        val avgPqcMicros = samples.map { it.pqcEncryptMicros }.average().toLong()

        val passedGate = count > 0 &&
            retentionPct >= 75.0 &&
            throttlePct <= 15.0 &&
            avgPqcMicros < 2_000L

        return BenchmarkSummary(
            deviceProfile = deviceProfile,
            durationSec = durationSec,
            sampleCount = count,
            p50TtftMs = p50TtftMs,
            p95TtftMs = p95TtftMs,
            peakDecodeTokPerSec = peakDecode,
            sustainedDecodeTokPerSec = sustainedDecode,
            sustainedRetentionPct = retentionPct,
            thermalThrottlePct = throttlePct,
            peakBatteryTempC = peakTempC,
            peakRssMb = peakRssMb,
            avgPqcEncryptMicros = avgPqcMicros,
            passedUltraGate = passedGate,
        )
    }

    fun formatMarkdownReport(): String {
        val s = summarize()
        val verdict = if (s.passedUltraGate) "PASS" else "FAIL"
        return buildString {
            appendLine("### Oryon Silicon Sustained Benchmark ($deviceProfile)")
            appendLine()
            appendLine("| Metric | Measured | Target |")
            appendLine("| --- | --- | --- |")
            appendLine("| Profile | `${s.deviceProfile}` | SM8750 / Arm64 |")
            appendLine("| Samples / Duration | `${s.sampleCount}` · `${s.durationSec}s` | Sustained run |")
            appendLine("| TTFT p50 / p95 | `${s.p50TtftMs} ms` / `${s.p95TtftMs} ms` | Low TTFT |")
            appendLine(
                String.format(
                    Locale.US,
                    "| Peak / Sustained Decode | `%.1f` / `%.1f tok/s` | - |",
                    s.peakDecodeTokPerSec,
                    s.sustainedDecodeTokPerSec,
                ),
            )
            appendLine(
                String.format(
                    Locale.US,
                    "| Sustained Retention | `%.1f%%` | >= 75.0%% |",
                    s.sustainedRetentionPct,
                ),
            )
            appendLine(
                String.format(
                    Locale.US,
                    "| Thermal Throttled | `%.1f%%` (peak `%.1f°C`) | <= 15.0%% |",
                    s.thermalThrottlePct,
                    s.peakBatteryTempC,
                ),
            )
            appendLine("| Peak RSS Memory | `${s.peakRssMb} MB` | <= 7500 MB |")
            appendLine("| Avg ML-KEM-768 Encrypt | `${s.avgPqcEncryptMicros} us` | < 2000 us |")
            append("| Ultra Gate | **$verdict** | All thresholds |")
        }
    }

    fun runInstantMicroBench(
        pqcCipher: OryonPqcEnvelopeCipher,
        thermalConductor: ThermalSiliconConductor,
    ): String {
        val payload = "oryon-ultra-v1-sm8750-bench-payload".repeat(6).toByteArray(StandardCharsets.UTF_8)
        val domain = "oryon:bench:v1"
        val iterations = 10

        var totalEncNs = 0L
        var totalDecNs = 0L
        val wallStartNs = System.nanoTime()

        repeat(iterations) {
            val t0 = System.nanoTime()
            val env = pqcCipher.encrypt(payload, domain)
            val t1 = System.nanoTime()
            val pt = pqcCipher.decrypt(env, domain)
            val t2 = System.nanoTime()
            check(pt.contentEquals(payload)) { "PQC round-trip integrity mismatch during micro-bench" }
            totalEncNs += (t1 - t0)
            totalDecNs += (t2 - t1)
        }

        val totalMs = ((System.nanoTime() - wallStartNs) / 1_000_000L).coerceAtLeast(1L)
        val avgEncMicros = (totalEncNs / iterations) / 1_000L
        val avgDecMicros = (totalDecNs / iterations) / 1_000L
        val budget = thermalConductor.currentBudget()
        val rt = Runtime.getRuntime()
        val heapMb = ((rt.totalMemory() - rt.freeMemory()) / (1024L * 1024L)).coerceAtLeast(1L)
        val summary = summarize()

        return buildString {
            appendLine("**Silicon Micro-Benchmark** (`$deviceProfile` · 0 LLM tokens)")
            appendLine("- **ML-KEM-768 + AES-256-GCM ($iterations×)**: `${avgEncMicros} us` enc · `${avgDecMicros} us` dec (${totalMs} ms total)")
            appendLine("- **Thermal Budget**: `${budget.statusBadge}` (tier `${budget.tier.name}`, cap `${budget.maxOutputTokensCap} tok`)")
            append("- **JVM Heap / Session Samples**: `${heapMb} MB` · `${summary.sampleCount}` recorded turns")
        }
    }

    private fun nearestRankPercentile(sorted: List<Long>, percentile: Double): Long {
        if (sorted.isEmpty()) return 0L
        val rank = ceil((percentile / 100.0) * sorted.size).toInt().coerceIn(1, sorted.size)
        return sorted[rank - 1]
    }
}
