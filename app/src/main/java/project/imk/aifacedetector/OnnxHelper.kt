package project.imk.aifacedetector

import android.content.Context
import ai.onnxruntime.*
import android.graphics.Bitmap

//menyimpan hasil prediksi
data class PredictionResult(
    val label: String,
    val confidence: Float
)

//penghubung
class OnnxHelper(context: Context) {

    private val ortEnvironment = OrtEnvironment.getEnvironment()
    private val ortSession: OrtSession

    //memuat file .onnx
    init {
        val modelBytes =
            context.assets.open("se_resnet18.onnx")
                .readBytes()

        //proses inferensi pada aplikasi Android
        ortSession =
            ortEnvironment.createSession(
                modelBytes
            )
    }

    //memotong gambar menjadi persegi di bagian tengah
    private fun centerCrop(bitmap: Bitmap): Bitmap {

        val width = bitmap.width
        val height = bitmap.height

        val newSize = minOf(width, height)

        val xOffset = (width - newSize) / 2
        val yOffset = (height - newSize) / 2

        return Bitmap.createBitmap(
            bitmap,
            xOffset,
            yOffset,
            newSize,
            newSize
        )
    }

    //preprocessing
    private fun preprocess(bitmap: Bitmap): FloatArray {

        val cropped = centerCrop(bitmap)

        //resize
        val resized =
            Bitmap.createScaledBitmap(
                cropped,
                224,
                224,
                true
            )

        val floatValues =
            FloatArray(1 * 3 * 224 * 224)

        val pixels =
            IntArray(224 * 224)

        resized.getPixels(
            pixels,
            0,
            224,
            0,
            0,
            224,
            224
        )

        val mean =
            floatArrayOf(
                0.485f,
                0.456f,
                0.406f
            )

        val std =
            floatArrayOf(
                0.229f,
                0.224f,
                0.225f
            )

        var pixelIndex = 0

        for (y in 0 until 224) {

            for (x in 0 until 224) {

                val pixel = pixels[pixelIndex++]

                //mengambil komponen warna dari setiap pixel
                val r = ((pixel shr 16) and 0xFF) / 255f
                val g = ((pixel shr 8) and 0xFF) / 255f
                val b = (pixel and 0xFF) / 255f

                val index = y * 224 + x

               floatValues[index] =
                       //normalisasi (menggunakan mean dan standard deviation ImageNet agar distribusi data pada aplikasi Android konsisten dengan data yang digunakan saat pelatihan model di PyTorch.)
                   (r - mean[0]) / std[0]

                floatValues[224 * 224 + index] =
                    (g - mean[1]) / std[1]

                floatValues[2 * 224 * 224 + index] =
                    (b - mean[2]) / std[2]
            }
        }

        return floatValues
    }

    //inferensi
    fun predict(bitmap: Bitmap): PredictionResult {
        //Mengubah gambar menjadi array float siap masuk model.
        val inputData =
            preprocess(bitmap)

        val tensor =
            //Membungkus data menjadi tensor dengan bentuk
            OnnxTensor.createTensor(
                ortEnvironment,
                java.nio.FloatBuffer.wrap(inputData),
                longArrayOf(
                    1,
                    3,
                    224,
                    224
                )
            )

        val result =
            //Melakukan inferensi menggunakan model ONNX
            ortSession.run(
                mapOf(
                    ortSession.inputNames.first()
                            to tensor
                )
            )

        val output =
            result[0].value as Array<FloatArray>

        //baca output model
        val fakeLogit = output[0][0]
        val realLogit = output[0][1]
        //Mengubah skor mentah menjadi probabilitas
        val expFake = kotlin.math.exp(fakeLogit)
        val expReal = kotlin.math.exp(realLogit)

        val sum = expFake + expReal

        val fakeProb = expFake / sum
        val realProb = expReal / sum

        //Menentukan label akhir
        return if (fakeProb > realProb) {

            PredictionResult(
                "FAKE",
                fakeProb * 100f
            )

        } else {

            PredictionResult(
                "REAL",
                realProb * 100f
            )

        }
    }

    fun close() {
        ortSession.close()
    }
}