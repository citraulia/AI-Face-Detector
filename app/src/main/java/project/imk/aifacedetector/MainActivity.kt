package project.imk.aifacedetector

import android.os.Bundle
import androidx.activity.enableEdgeToEdge
import androidx.appcompat.app.AppCompatActivity
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import android.net.Uri
import android.widget.ImageView
import com.google.android.material.button.MaterialButton
import androidx.activity.result.contract.ActivityResultContracts
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.os.Build
import android.provider.MediaStore
import android.widget.TextView

//mengatur tampilan dan interaksi pengguna.
class MainActivity : AppCompatActivity() {
    private lateinit var imageView: ImageView
    private lateinit var btnSelect: MaterialButton

    //Menyimpan gambar yang dipilih
    private var selectedImageUri: Uri? = null
    //Membuka galeri dan menampilkan gambar
    private val galleryLauncher =
        registerForActivityResult(
            ActivityResultContracts.GetContent()
        ) { uri ->

            if (uri != null) {
                selectedImageUri = uri
                imageView.setPadding(0,0,0,0)
                imageView.scaleType = ImageView.ScaleType.FIT_CENTER
                imageView.setImageURI(uri)
                txtResult.text = "Gambar ditambahkan"
                txtConfidence.text = ""
            }
        }
    private lateinit var btnDetect: MaterialButton
    private lateinit var txtResult: TextView
    private lateinit var txtConfidence: TextView

    private lateinit var onnxHelper: OnnxHelper

    //ubah gambar menjadi objek Bitmap
    private fun getBitmapFromUri(uri: Uri): Bitmap {

        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {

            val source =
                ImageDecoder.createSource(
                    contentResolver,
                    uri
                )

            ImageDecoder.decodeBitmap(source) { decoder, _, _ ->
                decoder.isMutableRequired = true
            }

        } else {

            MediaStore.Images.Media.getBitmap(
                contentResolver,
                uri
            )
        }
    }

    //inisialisasi aplikasi
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        //Menampilkan layout
        setContentView(R.layout.activity_main)
        imageView = findViewById(R.id.imageView)
        btnSelect = findViewById(R.id.btnSelect)
        //tombol pilih gambar
        btnSelect.setOnClickListener {
            galleryLauncher.launch("image/*")
        }

        btnDetect = findViewById(R.id.btnDetect)
        txtResult = findViewById(R.id.txtResult)
        txtConfidence = findViewById(R.id.txtConfidence)

        //inisialisasi kelas OnnxHelper
        onnxHelper = OnnxHelper(this)

        //tombol deteksi
        btnDetect.setOnClickListener {

            //cek ada gambar
            if (selectedImageUri != null) {
                //ubah gambar jadi bitmap
                val bitmap =
                    getBitmapFromUri(
                        selectedImageUri!!
                    )

                //kirim ke model
                val result =
                    onnxHelper.predict(bitmap)

                txtResult.alpha = 0f
                txtConfidence.alpha = 0f

                //tampil hasil prediksi
                txtResult.text = result.label

                txtConfidence.text =
                    "Confidence: %.2f%%"
                        .format(result.confidence)
                txtResult.animate()
                    .alpha(1f)
                    .setDuration(300)
                    .start()
                txtConfidence.animate()
                    .alpha(1f)
                    .setDuration(300)
                    .start()
            }
        }

        ViewCompat.setOnApplyWindowInsetsListener(findViewById(R.id.main)) { v, insets ->
            val systemBars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            v.setPadding(systemBars.left, systemBars.top, systemBars.right, systemBars.bottom)
            insets
        }
    }
}