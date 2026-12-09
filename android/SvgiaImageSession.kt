package org.svgia.runtime

import android.content.Context
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import java.io.Closeable
import java.io.File
import java.nio.LongBuffer

/** Runs the float32 SVGIA Image ONNX graph on the Android CPU. */
class SvgiaImageSession(
    context: Context,
    assetName: String = "svgia-image.onnx",
    private val maxContext: Int = 256,
    intraOpThreads: Int = 2,
) : Closeable {
    private val environment = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val vocabularySize: Int

    init {
        require(maxContext > 0) { "maxContext must be positive" }
        require(intraOpThreads > 0) { "intraOpThreads must be positive" }
        val modelFile = File(context.filesDir, assetName.substringAfterLast('/'))
        context.assets.open(assetName).use { source ->
            modelFile.outputStream().use { destination -> source.copyTo(destination) }
        }
        val options = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(intraOpThreads)
            setInterOpNumThreads(1)
        }
        session = environment.createSession(modelFile.absolutePath, options)
        options.close()
        val outputInfo = session.outputInfo["logits"]?.info as? TensorInfo
            ?: error("ONNX graph must expose a float logits output")
        vocabularySize = outputInfo.shape.last().toInt()
    }

    /** Returns the logits for the last token in the supplied prefix. */
    fun nextLogits(tokenIds: LongArray): FloatArray {
        require(tokenIds.isNotEmpty()) { "tokenIds must contain at least one token" }
        require(tokenIds.size <= maxContext) { "token prefix exceeds the model context" }
        require(tokenIds.all { it >= 0L && it < vocabularySize.toLong() }) {
            "token id is outside the model vocabulary"
        }
        val shape = longArrayOf(1, tokenIds.size.toLong())
        OnnxTensor.createTensor(environment, LongBuffer.wrap(tokenIds), shape).use { input ->
            session.run(mapOf("tokens" to input)).use { result ->
                val logits = result["logits"] as? OnnxTensor
                    ?: error("ONNX graph did not return logits")
                val values = logits.floatBuffer
                val start = (tokenIds.size - 1) * vocabularySize
                return FloatArray(vocabularySize) { index -> values.get(start + index) }
            }
        }
    }

    override fun close() {
        session.close()
    }
}
