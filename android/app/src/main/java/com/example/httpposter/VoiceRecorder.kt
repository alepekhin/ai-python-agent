package com.example.httpposter

import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.concurrent.thread
import kotlin.math.exp
import kotlin.math.sqrt

/**
 * Records the microphone into a mono 16-bit PCM WAV held in memory and gives
 * the bytes back on stop. The recording is 16 kHz, the rate the agent's model
 * transcribes. Every block from the first one is kept: gating the WAV by a
 * speech threshold cut off the beginning of a prompt spoken right after
 * tapping Voice and dropped soft words in a noisy room, which the model could
 * only guess at. The speech detector is used only to end the recording after
 * [PAUSE_MS] of silence and to trim the closing silence.
 *
 * [arm] adds hands-free activation: while the app is in front, the same
 * microphone is watched without keeping any audio, and once the first spoken
 * word is over [onSpeech] is called so the caller can start [start]. The
 * trigger word is never part of that WAV, while the VOICE button still records
 * every word from the first one.
 */
object VoiceRecorder {

    const val SAMPLE_RATE = 16_000

    /** A pause this long ends the dictated prompt without pressing Stop. */
    const val PAUSE_MS = 3_000

    private const val BLOCK_MS = 100
    private const val TAIL_MS = 300 // a little silence after the last word
    private const val NOISE_BLOCKS = 4 // time to learn the room level
    private const val NOISE_FACTOR = 2.0f
    private const val SPEECH_RMS = 0.003f
    private const val NOISE_FALL = 0.1f
    private const val SILENCE_RMS = 0.001f
    private const val HIGH_PASS_HZ = 80.0
    private const val WORD_GAP_MS = 180 // a gap this long ends the trigger word
    private const val MAX_FIRST_WORD_MS = 600 // give up waiting for the gap

    private val lock = Any()

    private class State(val record: AudioRecord) {
        val samples = ByteArrayOutputStream()
        var drain: Thread? = null
        var lastAudibleEnd = 0 // byte offset just after the last audible block
        var spoken = false
    }

    private class ArmedState(val record: AudioRecord) {
        var watcher: Thread? = null
    }

    private var state: State? = null
    private var armed: ArmedState? = null

    /** Whether the microphone is open and recording right now. */
    fun isRecording(): Boolean = synchronized(lock) { state != null }

    /** Watch the microphone for the first spoken word without recording it. */
    fun arm(onSpeech: () -> Unit) {
        synchronized(lock) {
            if (state != null || armed != null) return
            val minBuffer = AudioRecord.getMinBufferSize(
                SAMPLE_RATE,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT
            )
            if (minBuffer <= 0) {
                throw IllegalStateException("the microphone is not available")
            }
            val record = openRecord(minBuffer)
            val next = ArmedState(record)
            armed = next
            record.startRecording()
            next.watcher = thread(name = "voice-wake") {
                watchForSpeech(record, minBuffer, onSpeech)
            }
        }
    }

    /** Stop watching for the first spoken word. Safe when not armed. */
    fun disarm() {
        val held = synchronized(lock) {
            val held = armed ?: return
            armed = null
            held
        }
        try {
            held.record.stop()
        } catch (e: IllegalStateException) {
            // The watcher thread may already have stopped it.
        }
        if (held.watcher !== Thread.currentThread()) held.watcher?.join()
    }

    /** Open the microphone and start collecting samples. */
    fun start(onPaused: () -> Unit = {}) {
        disarm()
        synchronized(lock) {
            if (state != null) return
            val minBuffer = AudioRecord.getMinBufferSize(
                SAMPLE_RATE,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT
            )
            if (minBuffer <= 0) {
                throw IllegalStateException("the microphone is not available")
            }
            val record = openRecord(minBuffer)
            val next = State(record)
            state = next
            record.startRecording()
            next.drain = thread(name = "voice-record") {
                drain(record, next, minBuffer, onPaused)
            }
        }
    }

    /**
     * VOICE_RECOGNITION is the platform's speech-input source: no automatic
     * gain control pumping room noise up between words, and noise suppression
     * where the device provides it. Some phones refuse it, so MIC is a
     * fallback.
     */
    private fun openRecord(minBuffer: Int): AudioRecord {
        val bufferSize = maxOf(minBuffer, SAMPLE_RATE * BLOCK_MS / 1000 * 2 * 2)
        for (source in intArrayOf(
            MediaRecorder.AudioSource.VOICE_RECOGNITION,
            MediaRecorder.AudioSource.MIC
        )) {
            val record = try {
                AudioRecord(
                    source,
                    SAMPLE_RATE,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT,
                    bufferSize
                )
            } catch (e: IllegalArgumentException) {
                continue
            }
            if (record.state == AudioRecord.STATE_INITIALIZED) return record
            record.release()
        }
        throw IllegalStateException("cannot open the microphone")
    }

    /** Stop recording and return the recording as a WAV file. */
    fun stop(): ByteArray {
        val held = synchronized(lock) {
            val held = state
            state = null
            held
        }
        if (held == null) return byteArrayOf()
        try {
            held.record.stop()
        } catch (e: IllegalStateException) {
            // Not recording after all; the samples are returned anyway.
        }
        // A pause calls onPaused from the drain thread, whose writing is done.
        if (held.drain !== Thread.currentThread()) held.drain?.join()
        held.record.release()
        val trimmed = synchronized(held.samples) {
            val pcm = held.samples.toByteArray()
            val end = if (held.spoken) {
                minOf(pcm.size, held.lastAudibleEnd + TAIL_MS * SAMPLE_RATE / 1000 * 2)
            } else {
                pcm.size
            }
            pcm.copyOfRange(0, end)
        }
        // Room tone alone is not sent: the model would guess a word out of it.
        if (trimmed.isEmpty() || rms(trimmed, trimmed.size) < SILENCE_RMS) {
            return byteArrayOf()
        }
        return wavFromPcm(trimmed)
    }

    /**
     * Listen for the first word and hand over before the next one starts.
     * The room-adaptive detector ignores silence before the word and waits for
     * a short gap after it, so the trigger word is dropped from the recording
     * that follows. The microphone is released before [onSpeech] runs, since
     * [start] opens it again.
     */
    private fun watchForSpeech(
        record: AudioRecord,
        minBuffer: Int,
        onSpeech: () -> Unit
    ) {
        val blockBytes = SAMPLE_RATE * BLOCK_MS / 1000 * 2 // 16-bit mono
        val buffer = ByteArray(maxOf(minBuffer, blockBytes))
        val filter = HighPassFilter()
        val watcher = PauseWatcher()
        var pending = 0
        var wordMs = 0 // time since the first word began
        var triggered = false
        try {
            while (synchronized(lock) { armed?.record === record }) {
                val read = record.read(buffer, pending, blockBytes - pending)
                if (read <= 0) break
                pending += read
                if (pending < blockBytes) continue
                pending = 0
                filter.apply(buffer, blockBytes)
                watcher.add(rms(buffer, blockBytes))
                if (watcher.spoken) {
                    wordMs += BLOCK_MS
                    if (watcher.silentMs >= WORD_GAP_MS || wordMs >= MAX_FIRST_WORD_MS) {
                        triggered = true
                        break
                    }
                }
            }
        } finally {
            try {
                record.stop()
            } catch (e: IllegalStateException) {
                // Already stopped by disarm.
            }
            record.release()
        }
        if (triggered && synchronized(lock) {
                if (armed?.record === record) {
                    armed = null
                    true
                } else {
                    false
                }
            }
        ) {
            onSpeech()
        }
    }

    private fun drain(
        record: AudioRecord,
        held: State,
        minBuffer: Int,
        onPaused: () -> Unit
    ) {
        val blockBytes = SAMPLE_RATE * BLOCK_MS / 1000 * 2 // 16-bit mono
        val buffer = ByteArray(maxOf(minBuffer, blockBytes))
        val filter = HighPassFilter()
        val watcher = PauseWatcher()
        var pending = 0
        var paused = false
        while (synchronized(lock) { state?.record === record }) {
            val read = record.read(buffer, pending, blockBytes - pending)
            if (read <= 0) break
            pending += read
            if (pending < blockBytes) continue
            pending = 0
            filter.apply(buffer, blockBytes)
            val level = rms(buffer, blockBytes)
            val speech = watcher.add(level)
            synchronized(held.samples) {
                held.samples.write(buffer, 0, blockBytes)
                if (speech || watcher.isAudible(level)) {
                    held.lastAudibleEnd = held.samples.size()
                }
                if (speech) held.spoken = true
            }
            if (watcher.paused) {
                paused = true
                break
            }
        }
        if (paused) onPaused()
    }

    /** Root-mean-square level of one 16-bit PCM block, normalized to 0..1. */
    private fun rms(buffer: ByteArray, length: Int): Float {
        var sum = 0.0
        var i = 0
        while (i + 1 < length) {
            val unsigned = (buffer[i].toInt() and 0xFF) or ((buffer[i + 1].toInt() and 0xFF) shl 8)
            val sample = (unsigned shl 16 shr 16) / 32768.0
            sum += sample * sample
            i += 2
        }
        return sqrt(sum / (length / 2)).toFloat()
    }

    /**
     * One-pole high-pass filter, removing DC offset and low-frequency rumble
     * or wind handled by the phone, which confuses the speech recognizer.
     */
    private class HighPassFilter {
        private val alpha = exp(-2.0 * Math.PI * HIGH_PASS_HZ / SAMPLE_RATE).toFloat()
        private var previousIn = 0f
        private var previousOut = 0f

        fun apply(buffer: ByteArray, length: Int) {
            var i = 0
            while (i + 1 < length) {
                val unsigned = (buffer[i].toInt() and 0xFF) or ((buffer[i + 1].toInt() and 0xFF) shl 8)
                val input = (unsigned shl 16 shr 16) / 32768.0f
                val output = alpha * (previousOut + input - previousIn)
                previousIn = input
                previousOut = output
                val sample = (output * 32767.0f).toInt().coerceIn(-32768, 32767)
                buffer[i] = (sample and 0xFF).toByte()
                buffer[i + 1] = ((sample shr 8) and 0xFF).toByte()
                i += 2
            }
        }
    }

    /**
     * Notices the pause that ends a dictated prompt. Whether a block is speech
     * is decided against the room, not against a fixed level: the quietest of
     * the last NOISE_BLOCKS blocks is the noise the microphone hears, and only
     * what is NOISE_FACTOR times louder than that counts as a word. The pause
     * clock starts at the first word, so silence before speaking ends nothing.
     * Unlike before, a block that fails this test is still recorded — only
     * auto-stop and the trailing trim depend on it.
     */
    private class PauseWatcher {
        private val levels = ArrayDeque<Float>()
        private var blocks = 0
        var spoken = false
            private set
        /** Silence since the last speech block, in milliseconds. */
        val silentMs: Int get() = _silentMs
        private var _silentMs = 0
        private var threshold = SPEECH_RMS

        private val noise: Float
            get() {
                if (levels.isEmpty()) return 0f
                val sorted = levels.sorted()
                return sorted[sorted.size / 5]
            }

        /** Whether a block is above the room tone (for trimming the tail). */
        fun isAudible(level: Float): Boolean = level > maxOf(SILENCE_RMS, noise * 1.3f)

        /** Account one block and return whether it belongs to speech. */
        fun add(level: Float): Boolean {
            blocks++
            levels.addLast(level)
            if (levels.size > NOISE_BLOCKS) levels.removeFirst()
            // The level is judged against the bar the previous blocks left
            // behind, and the opening blocks only measure the room.
            val loud = blocks > NOISE_BLOCKS && level > threshold
            val speech: Boolean
            if (loud) {
                spoken = true
                _silentMs = 0
                speech = true
            } else {
                if (spoken) _silentMs += BLOCK_MS
                speech = false
            }
            val wanted = maxOf(SPEECH_RMS, noise * NOISE_FACTOR)
            threshold = if (wanted > threshold) {
                wanted
            } else {
                threshold + (wanted - threshold) * NOISE_FALL
            }
            return speech
        }

        val paused: Boolean get() = spoken && _silentMs >= PAUSE_MS
    }

    private fun wavFromPcm(pcm: ByteArray): ByteArray {
        val header = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN).apply {
            put("RIFF".toByteArray(Charsets.US_ASCII))
            putInt(36 + pcm.size)
            put("WAVE".toByteArray(Charsets.US_ASCII))
            put("fmt ".toByteArray(Charsets.US_ASCII))
            putInt(16) // PCM chunk size
            putShort(1) // PCM format
            putShort(1) // mono
            putInt(SAMPLE_RATE)
            putInt(SAMPLE_RATE * 2) // byte rate
            putShort(2) // block align
            putShort(16) // bits per sample
            put("data".toByteArray(Charsets.US_ASCII))
            putInt(pcm.size)
        }
        return header.array() + pcm
    }
}
