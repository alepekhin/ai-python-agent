package com.example.httpposter

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Bundle
import android.view.View
import android.view.inputmethod.InputMethodManager
import android.widget.Button
import android.widget.CheckBox
import android.widget.EditText
import android.widget.ImageView
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import kotlin.concurrent.thread

/**
 * One screen: a server URL, a multiline box for arbitrary text, and the
 * response of the server below it. Text is typed or dictated with the
 * microphone, which is transcribed by the server. While the app is in front
 * and idle, the first spoken word switches on listening on its own and is
 * omitted from the prompt; the Voice button still starts a recording of
 * everything that follows the tap. An image can be attached and sent together
 * with the prompt. Replies are read out loud unless the Speak box is unchecked.
 */
class MainActivity : AppCompatActivity() {

    private lateinit var serverUrl: EditText
    private lateinit var prompt: EditText
    private lateinit var response: TextView
    private lateinit var sendButton: Button
    private lateinit var voiceButton: Button
    private lateinit var attachButton: Button
    private lateinit var removeImageButton: Button
    private lateinit var imagePreview: ImageView
    private lateinit var imageStatus: TextView
    private lateinit var speakCheck: CheckBox
    private lateinit var speaker: Speaker

    private var timeoutSeconds: Int = ServerConfig.DEFAULT_TIMEOUT_SECONDS
    private var session: String? = null
    @Volatile private var transcribing = false
    private var permissionAsked = false
    private var selectedImageBytes: ByteArray? = null
    private var selectedImageMime: String? = null

    private val pickImage = registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri != null) {
            loadSelectedImage(uri)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        serverUrl = findViewById(R.id.serverUrl)
        prompt = findViewById(R.id.prompt)
        response = findViewById(R.id.response)
        sendButton = findViewById(R.id.sendButton)
        voiceButton = findViewById(R.id.voiceButton)
        attachButton = findViewById(R.id.attachButton)
        removeImageButton = findViewById(R.id.removeImageButton)
        imagePreview = findViewById(R.id.imagePreview)
        imageStatus = findViewById(R.id.imageStatus)
        speakCheck = findViewById(R.id.speakCheck)

        speaker = Speaker(this)
        speaker.onSpeakingChanged = { runOnUiThread { updateArmed() } }
        speakCheck.setOnCheckedChangeListener { _, checked ->
            if (!checked) speaker.stop()
            updateArmed()
        }

        val config = ServerConfig.load(this)
        serverUrl.setText(config.url)
        timeoutSeconds = config.timeoutSeconds

        findViewById<Button>(R.id.saveButton).setOnClickListener {
            val url = serverUrl.text.toString().trim()
            if (url.isEmpty()) {
                toast("Enter a server URL")
                return@setOnClickListener
            }
            ServerConfig.saveUrl(this, url)
            toast("Saved")
        }

        sendButton.setOnClickListener { send() }
        voiceButton.setOnClickListener { onVoiceClick() }
        attachButton.setOnClickListener { pickImage.launch("image/*") }
        removeImageButton.setOnClickListener { clearSelectedImage() }

        findViewById<Button>(R.id.clearButton).setOnClickListener {
            speaker.stop()
            prompt.text.clear()
            response.text = ""
            session = null
            clearSelectedImage()
        }
    }

    private fun send() {
        val url = serverUrl.text.toString().trim()
        val text = prompt.text.toString().trim()
        val imageBytes = selectedImageBytes
        val imageMime = selectedImageMime

        if (url.isEmpty()) {
            toast("Enter a server URL")
            voiceButton.isEnabled = true
            transcribing = false
            updateArmed()
            return
        }
        if (text.isEmpty() && imageBytes == null) {
            toast("Type something or attach an image")
            voiceButton.isEnabled = true
            transcribing = false
            updateArmed()
            return
        }

        hideKeyboard()
        prompt.clearFocus()
        speaker.stop()
        sendButton.isEnabled = false
        response.text = getString(R.string.thinking)

        thread {
            try {
                val result = if (imageBytes != null && imageMime != null) {
                    HttpPoster.postWithImage(url, text, imageBytes, imageMime, session, timeoutSeconds)
                } else {
                    HttpPoster.post(url, text, session, timeoutSeconds)
                }
                session = result.session
                runOnUiThread {
                    hideKeyboard()
                    response.text = result.reply
                    prompt.text.clear()
                    clearSelectedImage()
                    sendButton.isEnabled = true
                    voiceButton.isEnabled = true
                    transcribing = false
                    if (speakCheck.isChecked) speaker.speak(result.reply)
                    updateArmed()
                }
            } catch (e: Exception) {
                runOnUiThread {
                    response.text = "Error: ${e.message ?: e.javaClass.simpleName}"
                    sendButton.isEnabled = true
                    voiceButton.isEnabled = true
                    transcribing = false
                    updateArmed()
                }
            }
        }
    }

    private fun hideKeyboard() {
        val imm = getSystemService(Context.INPUT_METHOD_SERVICE) as InputMethodManager
        imm.hideSoftInputFromWindow(serverUrl.windowToken, 0)
    }

    private fun toast(message: String) {
        Toast.makeText(this, message, Toast.LENGTH_SHORT).show()
    }

    private fun onVoiceClick() {
        if (transcribing) return
        if (VoiceRecorder.isRecording()) {
            stopAndTranscribe()
        } else if (ContextCompat.checkSelfPermission(
                this, Manifest.permission.RECORD_AUDIO
            ) == PackageManager.PERMISSION_GRANTED
        ) {
            VoiceRecorder.disarm()
            startRecording()
        } else {
            requestPermissions(
                arrayOf(Manifest.permission.RECORD_AUDIO), REQUEST_RECORD_AUDIO_VOICE
            )
        }
    }

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<out String>,
        grantResults: IntArray
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == REQUEST_RECORD_AUDIO || requestCode == REQUEST_RECORD_AUDIO_VOICE) {
            if (grantResults.isNotEmpty() && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
                if (requestCode == REQUEST_RECORD_AUDIO_VOICE) {
                    startRecording()
                } else {
                    updateArmed()
                }
            } else {
                toast("The microphone is needed for voice input")
            }
        }
    }

    override fun onResume() {
        super.onResume()
        if (ContextCompat.checkSelfPermission(
                this, Manifest.permission.RECORD_AUDIO
            ) == PackageManager.PERMISSION_GRANTED
        ) {
            updateArmed()
        } else if (!permissionAsked) {
            permissionAsked = true
            requestPermissions(
                arrayOf(Manifest.permission.RECORD_AUDIO), REQUEST_RECORD_AUDIO
            )
        }
    }

    override fun onPause() {
        VoiceRecorder.disarm()
        super.onPause()
    }

    /**
     * Watch the microphone for the first spoken word whenever the app is idle
     * in the foreground. The watcher stops while recording, transcribing,
     * sending or speaking a reply, so the phone never hears itself and starts
     * a new prompt on its own.
     */
    private fun updateArmed() {
        val canArm = !isFinishing && !isDestroyed &&
            !VoiceRecorder.isRecording() && !transcribing && sendButton.isEnabled &&
            !(speakCheck.isChecked && speaker.isSpeaking) &&
            ContextCompat.checkSelfPermission(
                this, Manifest.permission.RECORD_AUDIO
            ) == PackageManager.PERMISSION_GRANTED
        if (!canArm) {
            VoiceRecorder.disarm()
            return
        }
        try {
            VoiceRecorder.arm { runOnUiThread { onFirstWord() } }
        } catch (e: Exception) {
            toast("Cannot listen: ${e.message ?: e.javaClass.simpleName}")
        }
    }

    /** The first word woke the app; record everything after it. */
    private fun onFirstWord() {
        if (isFinishing || isDestroyed ||
            VoiceRecorder.isRecording() || transcribing || !sendButton.isEnabled
        ) return
        startRecording()
    }

    private fun startRecording() {
        speaker.stop()
        try {
            // A 3-second pause stops the recording and sends the prompt to the
            // server on its own, without tapping Stop or Send.
            VoiceRecorder.start { stopAndTranscribe(autoSend = true) }
        } catch (e: Exception) {
            toast("Cannot record: ${e.message ?: e.javaClass.simpleName}")
            updateArmed()
            return
        }
        voiceButton.text = getString(R.string.stop)
        sendButton.isEnabled = false
        response.text = getString(R.string.listening)
    }

    private fun stopAndTranscribe(autoSend: Boolean = false) {
        if (transcribing) return
        transcribing = true
        if (isFinishing || isDestroyed) {
            VoiceRecorder.stop()
            transcribing = false
            return
        }
        val wav = VoiceRecorder.stop()
        if (wav.isEmpty()) {
            runOnUiThread {
                voiceButton.text = getString(R.string.voice)
                voiceButton.isEnabled = true
                sendButton.isEnabled = true
                transcribing = false
                toast("Nothing was recorded")
                updateArmed()
            }
            return
        }

        val url = transcribeUrl(serverUrl.text.toString().trim())
        runOnUiThread {
            voiceButton.text = getString(R.string.voice)
            voiceButton.isEnabled = false
            response.text = getString(R.string.transcribing)
        }

        thread {
            try {
                val transcript = HttpPoster.transcribe(url, wav, timeoutSeconds)
                runOnUiThread {
                    if (prompt.text.isNotEmpty()) prompt.append(" ")
                    prompt.append(transcript)
                    if (autoSend) {
                        send()
                    } else {
                        hideKeyboard()
                        response.text = ""
                        sendButton.isEnabled = true
                        voiceButton.isEnabled = true
                        transcribing = false
                        updateArmed()
                    }
                }
            } catch (e: Exception) {
                runOnUiThread {
                    response.text = "Error: ${e.message ?: e.javaClass.simpleName}"
                    sendButton.isEnabled = true
                    voiceButton.isEnabled = true
                    transcribing = false
                    updateArmed()
                }
            }
        }
    }

    private fun transcribeUrl(chatUrl: String): String {
        val base = if (chatUrl.endsWith("/chat")) {
            chatUrl.dropLast("/chat".length)
        } else {
            chatUrl.trimEnd('/')
        }
        return "$base/transcribe"
    }

    private fun loadSelectedImage(uri: Uri) {
        try {
            val mime = contentResolver.getType(uri) ?: "image/jpeg"
            val bytes = contentResolver.openInputStream(uri)?.use { it.readBytes() }
                ?: throw IllegalArgumentException("Cannot read the selected image")
            val bitmap = BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
                ?: throw IllegalArgumentException("Unsupported image format")
            selectedImageBytes = bytes
            selectedImageMime = mime
            imagePreview.setImageBitmap(bitmap)
            imagePreview.visibility = View.VISIBLE
            imageStatus.text = getString(R.string.image_attached)
            imageStatus.visibility = View.VISIBLE
            removeImageButton.visibility = View.VISIBLE
        } catch (e: Exception) {
            clearSelectedImage()
            toast("Cannot attach image: ${e.message ?: e.javaClass.simpleName}")
        }
    }

    private fun clearSelectedImage() {
        selectedImageBytes = null
        selectedImageMime = null
        imagePreview.setImageDrawable(null)
        imagePreview.visibility = View.GONE
        imageStatus.visibility = View.GONE
        removeImageButton.visibility = View.GONE
    }

    override fun onDestroy() {
        VoiceRecorder.disarm()
        VoiceRecorder.stop()
        speaker.shutdown()
        super.onDestroy()
    }

    companion object {
        private const val REQUEST_RECORD_AUDIO = 1
        private const val REQUEST_RECORD_AUDIO_VOICE = 2
    }
}
