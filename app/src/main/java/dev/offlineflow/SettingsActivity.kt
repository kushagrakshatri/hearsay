package dev.offlineflow

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.graphics.Color
import android.graphics.Typeface
import android.net.Uri
import android.os.Bundle
import android.os.SystemClock
import android.provider.Settings
import android.text.InputType
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.InputMethodManager
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.RadioGroup
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.lifecycle.lifecycleScope
import com.google.android.material.button.MaterialButton
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import com.google.android.material.materialswitch.MaterialSwitch
import com.google.android.material.progressindicator.LinearProgressIndicator
import com.google.android.material.radiobutton.MaterialRadioButton
import dev.offlineflow.cleanup.Dictionary
import dev.offlineflow.cleanup.Snippets
import dev.offlineflow.cleanup.Style
import dev.offlineflow.cloud.ChatGptPlan
import dev.offlineflow.cloud.CloudClient
import dev.offlineflow.cloud.CloudText
import dev.offlineflow.core.Readiness
import dev.offlineflow.ime.MicDock
import dev.offlineflow.model.ModelManager
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * Home and Settings, two tabs. Home: a status pill, the next missing setup step (only when something is
 * missing) and a practice box with the Hearsay key. Settings: dictation, your words and the voice model.
 * Lab and recording switches sit behind five taps on the version line. First launch goes through
 * [SetupActivity].
 */
class SettingsActivity : AppCompatActivity() {
    private lateinit var ui: Ui
    private lateinit var models: ModelManager

    private lateinit var homePage: ScrollView
    private lateinit var settingsPage: ScrollView
    private lateinit var homePill: FrameLayout
    private lateinit var banner: LinearLayout
    private lateinit var homeFoot: TextView
    private lateinit var settingsBox: LinearLayout
    private lateinit var tabs: List<View>
    private lateinit var sandbox: SandboxDictation
    private var tab = TAB_HOME

    /** Models downloading now, with percent done; [blocks] redraw the buttons and bars that show them. */
    private val downloads = mutableMapOf<ModelManager.Model, Int>()
    private val blocks = mutableSetOf<() -> Unit>()

    private var versionTaps = 0
    private var lastVersionTap = 0L

    // Only while their sheet is open.
    private var dictField: EditText? = null
    private var planBox: LinearLayout? = null
    private var storageBox: LinearLayout? = null
    private var recCount: TextView? = null
    private var signingIn = false
    // Back up to my Google Drive (testing builds only; DriveBackend is a no-op twin with -PnoTelemetry).
    private var driveSwitch: MaterialSwitch? = null
    private var driveNow: MaterialButton? = null
    private var driveStatus: TextView? = null
    private var driveQuiet = false
    private val driveSignIn = registerForActivityResult(androidx.activity.result.contract.ActivityResultContracts.StartIntentSenderForResult()) { r ->
        dev.offlineflow.recordings.DriveBackend.onSignInResult(this, r.data) { err -> driveSignedIn(err) }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        ui = Ui(this)
        models = ModelManager(this)
        if (savedInstanceState == null && !Prefs.setupDone(this) && !allSet()) {
            startActivity(Intent(this, SetupActivity::class.java))
        }

        homePage = page(home())
        settingsBox = pageColumn()
        settingsPage = page(settingsBox)
        val pages = FrameLayout(this).apply { addView(homePage); addView(settingsPage) }

        val home = tabView(R.drawable.ic_home, "Home") { select(TAB_HOME) }
        val settings = tabView(R.drawable.ic_settings, "Settings") { select(TAB_SETTINGS) }
        tabs = listOf(home, settings)
        val nav = ui.column().apply {
            setBackgroundColor(ui.surface)
            addView(View(context).apply { setBackgroundColor(ui.hairline) },
                LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, maxOf(1, ui.dp(1))))
            addView(ui.row().apply {
                tabs.forEach { addView(it, LinearLayout.LayoutParams(0, ui.dp(60), 1f)) }
            })
        }
        val root = ui.column().apply {
            setBackgroundColor(ui.canvas)
            addView(pages, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f))
            addView(nav, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT))
        }
        WindowCompat.setDecorFitsSystemWindows(window, false)
        ViewCompat.setOnApplyWindowInsetsListener(root) { v, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            val ime = insets.getInsets(WindowInsetsCompat.Type.ime()).bottom
            // With the keyboard up the tabs step aside, so the practice box keeps its room.
            nav.visibility = if (ime > 0) View.GONE else View.VISIBLE
            nav.setPadding(0, 0, 0, bars.bottom)
            v.setPadding(bars.left, bars.top, bars.right, ime)
            insets
        }
        setContentView(root)
        select(savedInstanceState?.getInt(EXTRA_TAB) ?: intent.getIntExtra(EXTRA_TAB, TAB_HOME))
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        outState.putInt(EXTRA_TAB, tab)
    }

    override fun onResume() {
        super.onResume()
        // Words learned while away show up in the dictionary box (unless it's being edited).
        dictField?.let { f -> if (!f.hasFocus()) Dictionary.text(this).let { if (f.text.toString() != it) f.setText(it) } }
        refresh()
    }

    override fun onPause() {
        sandbox.stop()
        super.onPause()
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        if (intent.hasExtra(EXTRA_TAB)) select(intent.getIntExtra(EXTRA_TAB, TAB_HOME))
        refresh()
    }

    override fun onWindowFocusChanged(hasFocus: Boolean) {
        super.onWindowFocusChanged(hasFocus)
        if (hasFocus) refresh()
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        refresh()
    }

    // ------------------------------------------------------------------ pages and tabs

    private fun pageColumn() = ui.column().apply { setPadding(ui.dp(16), ui.dp(16), ui.dp(16), ui.dp(24)) }

    private fun page(content: View) = ScrollView(this).apply { isFillViewport = true; addView(content) }

    private fun tabView(icon: Int, label: String, pick: () -> Unit) = ui.column().apply {
        gravity = Gravity.CENTER
        isClickable = true; isFocusable = true; contentDescription = label
        val tv = android.util.TypedValue()
        theme.resolveAttribute(android.R.attr.selectableItemBackground, tv, true)
        setBackgroundResource(tv.resourceId)
        addView(ui.icon(icon, ui.onSurfaceVariant, 22))
        // Sized to its words, so the column's centering puts it under the icon.
        addView(TextView(context).apply { text = label; textSize = 12f; setPadding(0, ui.dp(2), 0, 0) },
            LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT))
        setOnClickListener { pick() }
    }

    private fun select(which: Int) {
        tab = which
        if (which != TAB_HOME) sandbox.stop()
        homePage.visibility = if (which == TAB_HOME) View.VISIBLE else View.GONE
        settingsPage.visibility = if (which == TAB_SETTINGS) View.VISIBLE else View.GONE
        tabs.forEachIndexed { i, v ->
            val on = i == which
            v.isSelected = on
            val column = v as LinearLayout
            val color = if (on) ui.onSurface else ui.onSurfaceVariant
            (column.getChildAt(0) as android.widget.ImageView).imageTintList = ColorStateList.valueOf(color)
            (column.getChildAt(1) as TextView).apply {
                setTextColor(color)
                typeface = Typeface.create(if (on) "sans-serif-medium" else "sans-serif", Typeface.NORMAL)
            }
        }
    }

    // ------------------------------------------------------------------ state

    private fun micOk() = checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED
    private fun speechReady() = models.isReady(models.selected) || CloudClient.speechOn(this)
    private fun enabledOk() = getSystemService(InputMethodManager::class.java).enabledInputMethodList.any { it.packageName == packageName }
    private fun currentOk() = Settings.Secure.getString(contentResolver, Settings.Secure.DEFAULT_INPUT_METHOD)?.startsWith("$packageName/") == true
    private fun bubbleOk() = dev.offlineflow.bubble.BubbleService.enabled(this)
    /** Ready once something can dictate right now; set up but with nothing active is Paused. */
    private fun readiness() = Readiness.of(micOk(), speechReady(), enabledOk(), currentOk(), bubbleOk(), Prefs.bubbleOn(this))
    private fun allSet() = readiness() != Readiness.SETUP
    /** Audio goes to a cloud service, or (with a lab engine) the text does. */
    private fun cloudInUse() = CloudClient.speechOn(this) || (!models.selected.singlePassCleanup && CloudText.on(this))

    private fun refresh() {
        refreshHome()
        refreshSettings()
        updateDownloads()
    }

    /** A status pill: a dot and a few words. */
    private fun pill(text: String, dot: Int) = ui.row().apply {
        background = ui.box(ui.surface, 9, ui.hairline)
        setPadding(ui.dp(10), ui.dp(6), ui.dp(10), ui.dp(6))
        addView(View(context).apply { background = ui.box(dot, 4) },
            LinearLayout.LayoutParams(ui.dp(8), ui.dp(8)).apply { marginEnd = ui.dp(6) })
        addView(TextView(context).apply { this.text = text; textSize = 12f; setTextColor(ui.onSurface) })
    }

    // ------------------------------------------------------------------ Home

    private fun home(): View {
        homePill = FrameLayout(this)
        banner = ui.column()
        homeFoot = ui.hint("").apply { textSize = 12f; gravity = Gravity.CENTER; setPadding(ui.dp(8), ui.dp(16), ui.dp(8), 0) }

        val box = EditText(this).apply {
            id = R.id.home_sandbox
            hint = "Your words land here. Nothing here is saved or sent."
            // Not kept across restarts, not offered to autofill or content capture, and keyboards are asked not to learn it.
            isSaveEnabled = false
            importantForAutofill = View.IMPORTANT_FOR_AUTOFILL_NO_EXCLUDE_DESCENDANTS
            if (android.os.Build.VERSION.SDK_INT >= 30) importantForContentCapture = View.IMPORTANT_FOR_CONTENT_CAPTURE_NO_EXCLUDE_DESCENDANTS
            imeOptions = EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING
            privateImeOptions = SandboxDictation.IME_OPTION
            textSize = 16f; setTextColor(ui.onSurface); setHintTextColor(ui.onSurfaceVariant)
            gravity = Gravity.TOP or Gravity.START
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_MULTI_LINE or InputType.TYPE_TEXT_FLAG_CAP_SENTENCES
            minLines = 5; maxLines = 12
            background = ui.box(ui.canvas, 9, ui.hairline)
            setPadding(ui.dp(12), ui.dp(12), ui.dp(12), ui.dp(12))
        }
        val status = ui.hint("").apply {
            textSize = 13f; gravity = Gravity.CENTER; visibility = View.GONE
            setPadding(0, ui.dp(8), 0, 0)
            accessibilityLiveRegion = View.ACCESSIBILITY_LIVE_REGION_POLITE
        }
        val undo = ui.outlined("Undo cleanup") {}.apply { minHeight = ui.dp(48); visibility = View.GONE }
        val dock = MicDock(this)
        sandbox = SandboxDictation(this, lifecycleScope, models, box, dock,
            status = { status.text = it; status.visibility = if (it.isEmpty()) View.GONE else View.VISIBLE },
            offerUndo = { action ->
                undo.visibility = if (action == null) View.GONE else View.VISIBLE
                undo.setOnClickListener { action?.invoke() }
            })

        val card = ui.flatCard().apply {
            addView(ui.column(ui.dp(14), ui.dp(14)).apply {
                addView(ui.overline("Try it here").apply { setPadding(0, 0, 0, ui.dp(8)) })
                addView(box, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT))
                addView(status)
                addView(undo, LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT)
                    .apply { gravity = Gravity.CENTER_HORIZONTAL; topMargin = ui.dp(8) })
                addView(dock, LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ui.dp(Hardware.HOUSING_DP))
                    .apply { gravity = Gravity.CENTER_HORIZONTAL; topMargin = ui.dp(12) })
                addView(ui.hint("Tap for hands-free \u00b7 Hold to speak").apply {
                    textSize = 12f; gravity = Gravity.CENTER; setPadding(0, ui.dp(8), 0, 0)
                })
            })
        }

        return pageColumn().apply {
            // Keeps the keyboard down until the box is tapped.
            isFocusableInTouchMode = true
            addView(ui.row().apply {
                minimumHeight = ui.dp(40)
                addView(ui.mark(12))
                addView(ui.title("Hearsay", 22f).apply { setPadding(ui.dp(8), 0, 0, 0) })
                addView(View(context), LinearLayout.LayoutParams(0, 1, 1f))
                addView(homePill)
            })
            addView(ui.space(16))
            addView(banner)
            addView(card)
            addView(homeFoot)
        }
    }

    private fun refreshHome() {
        val ready = ContextCompat.getColor(this, R.color.fr_ready)
        val amber = ContextCompat.getColor(this, R.color.fr_paused)
        homePill.removeAllViews()
        homePill.addView(when (readiness()) {
            Readiness.SETUP -> pill("Setup needed", amber)
            Readiness.PAUSED -> pill("Paused", amber)
            Readiness.READY -> pill("Ready \u00b7 " + if (cloudInUse()) "Cloud" else "On-device", ready)
        })
        refreshBanner()
        homeFoot.text = privacyLine()
    }

    /** Only what is true for the switches as they are set now. */
    private fun privacyLine(): String {
        val testLogs = dev.offlineflow.telemetry.Telemetry.available && Prefs.sendTestLogs(this)
        val lines = mutableListOf(if (CloudClient.speechOn(this)) "Cloud speech is on: audio from other apps goes to your service. This box stays on the phone."
            else if (dev.offlineflow.recordings.DriveBackend.COMPILED_IN && Prefs.driveBackup(this) && Prefs.keepRecordings(this))
                "Drive backup is on: kept clips are uploaded to your Google Drive."
            else "Audio stays on this phone.")
        if (Prefs.keepRecordings(this)) lines += "Recordings of dictation in other apps are being kept."
        else if (!testLogs) lines += "No transcript history stored."
        if (testLogs) lines += "Testing build: text dictated in other apps is sent to the developer."
        return lines.joinToString(" ")
    }

    /** The next missing step, or nothing. */
    private fun refreshBanner() {
        banner.removeAllViews()
        if (allSet()) return
        val content = ui.column()
        fun step(title: String, line: String) {
            content.addView(ui.title(title, 16f))
            content.addView(ui.hint(line).apply { textSize = 13f; setPadding(0, ui.dp(4), 0, 0) })
        }
        fun button(label: String, action: () -> Unit) =
            content.addView(ui.filled(label, action).withTopMargin(12))
        when {
            !micOk() -> {
                step("Allow the microphone", "Hearsay only listens while you hold or tap the mic.")
                button("Allow") { requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), 1) }
                content.addView(ui.text("Open app settings") { openAppInfo() })
            }
            !speechReady() -> {
                step("Download the voice model", "One download of ${models.selected.size}. After that dictation works offline.")
                content.addView(downloadBlock(models.selected).withTopMargin(12))
            }
            else -> {
                step("Enable floating mic", "Turn on Accessibility so Hearsay types at your cursor.")
                button("Turn on") { openAccessibility(this) }
                content.addView(ui.text("Use the Hearsay keyboard instead") {
                    startActivity(Intent(Settings.ACTION_INPUT_METHOD_SETTINGS))
                })
            }
        }
        banner.addView(ui.card(content))
    }

    private fun openAppInfo() =
        startActivity(Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.parse("package:$packageName")))

    // ------------------------------------------------------------------ Settings

    private fun refreshSettings() {
        val box = settingsBox
        box.removeAllViews()
        val cloud = cloudInUse()

        box.addView(ui.row().apply {
            minimumHeight = ui.dp(40)
            addView(ui.title("Settings", 22f), LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
            addView(pill(if (cloud) "Cloud on" else "On-device",
                ContextCompat.getColor(context, if (cloud) R.color.fr_paused else R.color.fr_ready)))
        })

        box.addView(ui.overline("Dictation"))
        box.addView(ui.group(
            floatingMicRow(),
            ui.switchRow("Spell names on screen", "Reads visible names when you stop talking, never saved",
                ui.switch(Prefs.screenContext(this)) { Prefs.setScreenContext(this, it) }),
            ui.switchRow("Haptic feedback", "A tick when the mic starts and stops",
                ui.switch(Prefs.haptics(this)) { Prefs.setHaptics(this, it) }),
            ui.segmentedRow("Hands-free pause",
                ui.segmented(Prefs.PAUSES, Prefs.pauseMs(this)) { Prefs.setPauseMs(this, it) }),
            ui.segmentedRow("Default writing style",
                ui.segmented(Style.entries.map { it to it.label }, Style.fallback(this)) { Style.setFallback(this, it) }),
        ))
        val overrides = Prefs.styleOverrides(this)
        if (overrides > 0) box.addView(ui.text("Reset the style in $overrides app${if (overrides == 1) "" else "s"} you changed") {
            Prefs.resetStyleOverrides(this); refresh(); toast("Styles reset")
        })

        val d = Dictionary.load(this)
        val snippets = Snippets.load(this).entries.size
        box.addView(ui.overline("Your words"))
        box.addView(ui.group(
            ui.listRow(R.drawable.ic_book, "Dictionary", TextView(this).apply {
                text = if (d.terms.isEmpty() && d.fixes.isEmpty()) "Teach Hearsay names and jargon"
                else listOfNotNull(d.terms.size.takeIf { it > 0 }?.let { "$it word${if (it == 1) "" else "s"}" },
                    d.fixes.size.takeIf { it > 0 }?.let { "$it fix${if (it == 1) "" else "es"}" }).joinToString(" \u00b7 ")
            }) { dictionarySheet() },
            ui.listRow(R.drawable.ic_bolt, "Snippets", TextView(this).apply {
                text = if (snippets == 0) "Say a short phrase, get the full text" else "$snippets snippet${if (snippets == 1) "" else "s"}"
            }) { snippetSheet() },
        ))

        val bytes = ModelManager.Model.entries.sumOf { models.bytesOnDisk(it) }
        val modelReady = models.isReady(models.selected)
        box.addView(ui.overline("Voice model"))
        box.addView(ui.group(ui.listRow(R.drawable.ic_storage, "Voice model storage", TextView(this).apply {
            val used = if (bytes == 0L) "" else "%.1f GB".format(bytes / 1e9)
            text = when {
                modelReady -> "$used \u00b7 Ready offline"
                bytes > 0 -> "$used \u00b7 Voice model not downloaded"
                else -> "Not downloaded yet"
            }
        }) { storageSheet() }))

        if (cloud) {
            box.addView(ui.overline("Cloud"))
            box.addView(ui.group(ui.listRow(R.drawable.ic_key, "Cloud is on", TextView(this).apply {
                text = if (CloudClient.speechOn(context)) "Audio is sent to your service" else "Text is sent for cleanup"
            }) { cloudSheet() }))
        }

        box.addView(ui.hint("Version ${packageManager.getPackageInfo(packageName, 0).versionName} \u00b7 Tap 5\u00d7 for Diagnostics").apply {
            textSize = 12f; gravity = Gravity.CENTER; minHeight = ui.dp(56)
            isClickable = true
            setOnClickListener { versionTap() }
        }, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
            .apply { topMargin = ui.dp(8) })
    }

    private fun floatingMicRow(): View =
        if (bubbleOk()) ui.switchRow("Floating mic", "Appears above any keyboard",
            ui.switch(Prefs.bubbleOn(this)) { Prefs.setBubbleOn(this, it); refreshHome() })
        else ui.listRow(R.drawable.ic_mic, "Floating mic", TextView(this).apply { text = "Off \u00b7 turn on in Accessibility" }) {
            sheet("Floating mic", ui.column().apply {
                addView(ui.hint("A mic that floats above whatever keyboard you use. In the list, tap Hearsay floating mic " +
                    "and switch it on. Android will warn you about accessibility. Hearsay reads the text box you're " +
                    "dictating into (and names on screen, if you allow it)."))
                addView(ui.filled("Turn on floating mic") { openAccessibility(this@SettingsActivity) }.withTopMargin())
                addView(ui.hint("Switch greyed out? Open App info, tap \u22ee at the top, then Allow restricted settings.")
                    .apply { setPadding(0, ui.dp(8), 0, 0) })
                addView(ui.text("Open App info") { openAppInfo() })
            })
        }

    private fun versionTap() {
        val now = SystemClock.elapsedRealtime()
        versionTaps = if (now - lastVersionTap < 2_000) versionTaps + 1 else 1
        lastVersionTap = now
        if (versionTaps >= 5) { versionTaps = 0; diagnosticsSheet() }
    }

    // ------------------------------------------------------------------ sheets

    /** Opens [body] in a bottom sheet under [title]. */
    private fun sheet(title: String, body: View, onClose: () -> Unit = {}) {
        val dialog = com.google.android.material.bottomsheet.BottomSheetDialog(this)
        dialog.setContentView(ScrollView(this).apply {
            addView(ui.column().apply {
                setPadding(ui.dp(24), ui.dp(20), ui.dp(24), ui.dp(32))
                addView(ui.title(title, 20f).apply { setPadding(0, 0, 0, ui.dp(8)) })
                addView(body)
            })
        })
        dialog.behavior.state = com.google.android.material.bottomsheet.BottomSheetBehavior.STATE_EXPANDED
        dialog.behavior.skipCollapsed = true
        dialog.setOnDismissListener { onClose(); refresh() }
        dialog.show()
    }

    private fun dictionarySheet() {
        val (box, field) = ui.field(Dictionary.text(this), "One per line", multiline = 5)
        dictField = field
        sheet("Dictionary", ui.column().apply {
            addView(ui.hint("Names and jargon Hearsay should spell your way. If it keeps mishearing something, " +
                "teach it: hear say -> Hearsay"))
            addView(switch("Learn from my fixes", Prefs.learnWords(context)) { Prefs.setLearnWords(context, it) })
            addView(ui.hint("Fix a name Hearsay got wrong and it adds it here by itself. Everyday words are never learned."))
            addView(box)
            addView(ui.filled("Save") {
                Dictionary.save(this@SettingsActivity, field.text.toString())
                val d = Dictionary.load(this@SettingsActivity)
                toast("Saved ${d.terms.size} words, ${d.fixes.size} fixes")
            }.withTopMargin())
        }) { dictField = null }
    }

    private fun snippetSheet() {
        val (box, field) = ui.field(Snippets.text(this), "One per line", multiline = 4)
        sheet("Snippets", ui.column().apply {
            addView(ui.hint("Say a short phrase, get the full text. For example: my email = you@example.com"))
            addView(box)
            addView(ui.filled("Save") {
                Snippets.save(this@SettingsActivity, field.text.toString())
                toast("Saved ${Snippets.load(this@SettingsActivity).entries.size} snippets")
            }.withTopMargin())
        })
    }

    private fun storageSheet() {
        val list = ui.column()
        storageBox = list
        refreshStorage()
        sheet("Voice model storage", ui.column().apply {
            addView(ui.hint("Models downloaded to this phone."))
            addView(downloadBlock(models.selected).withTopMargin())
            addView(list)
        }) { storageBox = null }
    }

    private fun refreshStorage() {
        val box = storageBox ?: return
        box.removeAllViews()
        val inUse = setOfNotNull(models.selected,
            models.selectedCleanup.takeUnless { models.selected.singlePassCleanup }, models.streaming)
        val onDisk = ModelManager.Model.entries.filter { it !in downloads && models.bytesOnDisk(it) > 0 }
        if (onDisk.isEmpty()) { box.addView(ui.body("Nothing downloaded yet.").apply { setPadding(0, ui.dp(8), 0, 0) }); return }
        for (m in onDisk) {
            val mb = models.bytesOnDisk(m) / 1_000_000
            val partial = if (models.isReady(m)) "" else " \u00b7 partial"
            box.addView(ui.row().apply {
                minimumHeight = ui.dp(56)
                addView(ui.column().apply {
                    addView(ui.body(m.shortName))
                    addView(ui.hint("$mb MB$partial" + if (m in inUse) " \u00b7 in use" else ""))
                }, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
                if (m !in inUse) addView(ui.text("Remove") {
                    MaterialAlertDialogBuilder(this@SettingsActivity)
                        .setMessage("Remove ${m.shortName}? You can download it again later.")
                        .setPositiveButton("Remove") { _, _ -> models.delete(m); refreshStorage(); refresh() }
                        .setNegativeButton("Cancel", null)
                        .show()
                })
            })
        }
    }

    // ------------------------------------------------------------------ downloads

    /** The download button and progress bar for [m]; nothing once it is on the phone. */
    private fun downloadBlock(m: ModelManager.Model): View {
        val bar = LinearProgressIndicator(this).apply { max = 100; trackCornerRadius = ui.dp(4) }
        val button = ui.filled("") { download(m) }
        val update = {
            val pct = downloads[m]
            bar.visibility = if (pct != null) View.VISIBLE else View.GONE
            bar.setProgressCompat(pct ?: 0, false)
            button.visibility = if (pct == null && models.isReady(m)) View.GONE else View.VISIBLE
            button.isEnabled = pct == null
            button.text = if (pct != null) "Downloading\u2026 $pct%" else "Download \u00b7 ${m.size}"
        }
        update()
        return ui.column().apply {
            addView(bar)
            addView(button, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT))
            addOnAttachStateChangeListener(object : View.OnAttachStateChangeListener {
                override fun onViewAttachedToWindow(v: View) { blocks += update; update() }
                override fun onViewDetachedFromWindow(v: View) { blocks -= update }
            })
        }
    }

    private fun updateDownloads() = blocks.toList().forEach { it() }

    private fun download(m: ModelManager.Model) {
        if (m in downloads || models.isReady(m)) return
        downloads[m] = 0
        updateDownloads()
        lifecycleScope.launch {
            val result = withContext(Dispatchers.IO) {
                runCatching {
                    models.download(m) { pct -> runOnUiThread { if (m in downloads) { downloads[m] = pct; updateDownloads() } } }
                }
            }
            downloads.remove(m)
            refreshStorage()
            refresh()
            result.onFailure {
                dev.offlineflow.telemetry.Telemetry.problem("model download failed", it, mapOf("model" to m.name), dev.offlineflow.telemetry.Telemetry.Level.ERROR)
                toast("Download failed: ${it.message}")
            }
        }
    }

    // ------------------------------------------------------------------ Diagnostics & Labs

    private fun diagnosticsSheet() {
        val engine = ui.column()
        fun fillEngine() {
            engine.removeAllViews()
            labEngine(engine) { fillEngine() }
        }
        fillEngine()
        sheet("Diagnostics & Labs", ui.column().apply {
            addView(ui.hint("For testing. The defaults are what Hearsay ships with."))

            addView(ui.overline("Last dictation"))
            addView(ui.hint(lastRun()).apply { textSize = 13f; setTextIsSelectable(true) })

            addView(ui.overline("Recordings"))
            recordings(this)

            addView(ui.overline("Floating mic"))
            addView(ui.text("Reset position") { Prefs.resetBubblePos(this@SettingsActivity); toast("Back to its spot above the keyboard") })
            addView(ui.text("Accessibility settings") { openAccessibility(this@SettingsActivity) })
            // Why it did or didn't show in the last app where a keyboard was up.
            Prefs.bubbleWhy(context).split('|', limit = 2).takeIf { it.size == 2 }?.let { (pkg, why) ->
                val app = runCatching { packageManager.getApplicationLabel(packageManager.getApplicationInfo(pkg, 0)).toString() }.getOrDefault(pkg)
                addView(ui.hint(if (why.isEmpty()) "Last seen: showing in $app." else "Last seen in $app: hidden because $why."))
            }

            addView(ui.overline("Speech engine"))
            addView(engine)

            if (BuildConfig.CLOUD) {
                addView(ui.overline("Cloud (opt-in)"))
                addView(ui.text("Cloud services") { cloudSheet() })
            }

            // Testing builds only (a developer DSN compiled in); public builds compile this out (-PnoTelemetry).
            if (dev.offlineflow.telemetry.Telemetry.available) {
                addView(ui.overline("Testing"))
                testing(this)
            }
        }) { recCount = null; driveSwitch = null; driveNow = null; driveStatus = null }
        refreshRecordings()
    }

    private fun lastRun(): String {
        val last = Prefs.lastCleanup(this)
        val gpu = Prefs.gpuRenderer(this)
        val timing = Prefs.lastTiming(this)
        return (if (last.isEmpty()) "Nothing yet. Dictate something to see what ran." else "Last cleanup: $last") +
            (if (gpu.isNotEmpty()) "\nGraphics chip: $gpu" else "") +
            if (timing.isNotEmpty()) "\nLast dictation: $timing" else ""
    }

    /** Which engine runs, for comparing against the shipped one, and the older two-step engines' own switches. */
    private fun labEngine(into: LinearLayout, changed: () -> Unit) {
        val speech = listOf(models.recommended, ModelManager.Model.PARAKEET_V2, ModelManager.Model.WHISPER_BASE_EN)
        into.addView(RadioGroup(this).apply {
            speech.forEachIndexed { i, m ->
                addView(MaterialRadioButton(context).apply {
                    id = 1000 + i; isChecked = m == models.selected
                    text = m.tier + (if (m == models.recommended) " (default)" else "") + " \u00b7 ${m.size}"
                })
            }
            setOnCheckedChangeListener { _, id ->
                val m = speech.getOrNull(id - 1000) ?: return@setOnCheckedChangeListener
                if (m == models.selected) return@setOnCheckedChangeListener
                // Switched models: free the old one now rather than at the next dictation.
                lifecycleScope.launch { dev.offlineflow.core.Brain.releaseAsr() }
                models.selected = m
                changed(); refresh()
            }
        })
        into.addView(downloadBlock(models.selected))
        into.addView(switch("Fuzzy name respelling after LFM3 (experimental)", Prefs.lfm3SoundAlike(this)) {
            Prefs.setLfm3SoundAlike(this, it)
        })
        into.addView(ui.hint("Off by default. When on, leftover near-misses of dictionary or on-screen names may be rewritten."))
        if (models.selected.singlePassCleanup) return

        into.addView(switch("Accurate (Parakeet): use the old sherpa-onnx engine", models.speechOnSherpa) {
            models.speechOnSherpa = it
            lifecycleScope.launch { dev.offlineflow.core.Brain.releaseAsr() }
        })
        val cleanup = ModelManager.Model.entries.filter { it.kind == ModelManager.Kind.CLEANUP }.sortedBy { it.approxMb }
        into.addView(ui.overline("Cleanup model for this engine"))
        into.addView(RadioGroup(this).apply {
            cleanup.forEachIndexed { i, m ->
                addView(MaterialRadioButton(context).apply {
                    id = 2000 + i; isChecked = m == models.selectedCleanup
                    text = "${m.tier} \u00b7 ${m.size} \u00b7 ${m.shortName}"
                })
            }
            addView(MaterialRadioButton(context).apply { id = 2999; isChecked = models.selectedCleanup == null; text = "Off" })
            setOnCheckedChangeListener { _, id ->
                val m = cleanup.getOrNull(id - 2000)
                if (m == models.selectedCleanup) return@setOnCheckedChangeListener
                lifecycleScope.launch { dev.offlineflow.core.Brain.releaseLlm() }
                models.selectedCleanup = m
                changed(); refresh()
            }
        })
        models.selectedCleanup?.let { into.addView(downloadBlock(it)) }
        into.addView(switch("Faster cleanup", Prefs.fastDecoding(this)) { Prefs.setFastDecoding(this, it) })
        into.addView(switch("Best (Gemma): multi-token prediction on the processor", Prefs.mtpOnCpu(this)) {
            Prefs.setMtpOnCpu(this, it)
            // Applies when the model loads: reload it now if Gemma is running on the processor.
            if (dev.offlineflow.core.Brain.cleanerBackend == "LiteRT-LM CPU") lifecycleScope.launch { dev.offlineflow.core.Brain.releaseLlm() }
        })
    }

    private fun testing(into: LinearLayout) = with(into) {
        addView(switch("Send test logs to developer (testing builds)", Prefs.sendTestLogs(context)) { Prefs.setSendTestLogs(context, it) })
        addView(ui.hint("Sends crash reports, engine fallbacks and, for each dictation, its timings, what you said and " +
            "what Hearsay typed, so the developer can fix mistakes. Public builds don't include this."))
        addView(switch("Sentence-by-sentence live cleanup", Prefs.openTailCleanup(context)) { Prefs.setOpenTailCleanup(context, it) })
        addView(ui.hint("With Best on the graphics chip: cleans what you've said so far as whole sentences while you talk."))
        addView(switch("Split cores between speech and cleanup", Prefs.splitCores(context)) {
            Prefs.setSplitCores(context, it)
            lifecycleScope.launch { dev.offlineflow.core.Brain.releaseAsr(); dev.offlineflow.core.Brain.releaseLlm() }
        })
        addView(ui.hint("Speech and cleanup each run on their own fast cores (" +
            (dev.offlineflow.llm.CpuCores.detected?.toString() ?: "not available on this phone") + "). Off by default."))
        addView(ui.hint("Speech encoder runs on (benchmark):").apply { setPadding(0, ui.dp(12), 0, 0) })
        addView(RadioGroup(context).apply {
            val eps = listOf(
                dev.offlineflow.asr.NativeParakeet.EP_CPU to "Processor (default)",
                dev.offlineflow.asr.NativeParakeet.EP_XNNPACK to "XNNPACK",
                dev.offlineflow.asr.NativeParakeet.EP_NNAPI to "NNAPI",
                dev.offlineflow.asr.NativeParakeet.EP_NNAPI_FP16 to "NNAPI, fp16 allowed",
            )
            val current = Prefs.encoderEp(context)
            eps.forEach { (ep, label) ->
                addView(MaterialRadioButton(context).apply { id = 3000 + ep; text = label; isChecked = ep == current })
            }
            setOnCheckedChangeListener { _, id ->
                Prefs.setEncoderEp(context, id - 3000)
                lifecycleScope.launch { dev.offlineflow.core.Brain.releaseAsr() }
            }
        })
        addView(ui.hint("Speech engine:").apply { setPadding(0, ui.dp(12), 0, 0) })
        val stream = ui.column()
        fun fillStream() {
            stream.removeAllViews()
            models.streaming?.let { stream.addView(downloadBlock(it)) }
        }
        addView(RadioGroup(context).apply {
            // test-104. The first choice is the engine picked above. Streaming transcribes while you talk.
            val engines = listOf(
                null to "As picked above (default)",
                ModelManager.Model.NEMOTRON_STREAM_560 to "Streaming (Nemotron, beta)",
                ModelManager.Model.NEMOTRON_STREAM_160 to "Streaming (Nemotron, beta), 160 ms chunks",
            )
            val current = models.streaming
            engines.forEachIndexed { i, (m, label) ->
                addView(MaterialRadioButton(context).apply {
                    id = 3100 + i; isChecked = m == current
                    text = if (m == null) label else "$label \u00b7 ${m.size}"
                })
            }
            setOnCheckedChangeListener { _, id ->
                models.streaming = engines.getOrNull(id - 3100)?.first
                lifecycleScope.launch { dev.offlineflow.core.Brain.releaseAsr() }
                fillStream()
            }
        })
        fillStream()
        addView(stream)
    }

    // ------------------------------------------------------------------ recordings

    private fun recordings(into: LinearLayout) = with(into) {
        addView(switch("Keep recordings", Prefs.keepRecordings(context)) {
            Prefs.setKeepRecordings(context, it)
            if (it) dev.offlineflow.recordings.DriveBackend.schedule(context) else dev.offlineflow.recordings.DriveBackend.stop(context)
            refreshRecordings(); refreshHome()
        })
        addView(ui.hint("Hearsay keeps your last ${dev.offlineflow.recordings.RecordingStore.MAX} dictations (the audio, what " +
            "it heard and what it typed) in its private storage. Fix what you actually said on any of them, then export " +
            "the labeled ones and send the zip yourself. Turn this off to stop keeping new ones; delete them any time." +
            if (dev.offlineflow.recordings.DriveBackend.COMPILED_IN) " Never uploaded unless you turn on Drive backup below." else " Never uploaded."))
        val count = ui.hint("").apply { setPadding(0, ui.dp(8), 0, 0) }
        recCount = count
        addView(count)
        addView(ui.tonal("Review and label clips") {
            startActivity(Intent(this@SettingsActivity, RecordingsActivity::class.java))
        }.withTopMargin())
        if (dev.offlineflow.recordings.DriveBackend.COMPILED_IN) {
            val sw = switch("Back up to my Google Drive", Prefs.driveBackup(context)) { onDriveSwitch(it) }
            driveSwitch = sw
            addView(sw)
            addView(ui.hint("Testing builds: also uploads each kept clip to a folder named \u201c${dev.offlineflow.recordings.DriveSync.FOLDER}\u201d " +
                "in your own Google Drive: its audio, plus a small file with what Hearsay heard and typed, your label, timings and " +
                "models. Only on Wi-Fi, in the background, never while you're dictating. Hearsay can only see the files it puts " +
                "there. Labels you fix later are updated in Drive. Deleting a clip on this phone doesn't delete it from Drive."))
            val line = ui.hint("").apply { setTextIsSelectable(true); setPadding(0, ui.dp(4), 0, 0) }
            driveStatus = line
            addView(line)
            val now = ui.text("Back up now") { dev.offlineflow.recordings.DriveBackend.schedule(context, now = true); toast("Backing up on Wi-Fi") }
            driveNow = now
            addView(now)
        }
    }

    /** How many clips are kept and labeled, and where Drive backup stands. */
    private fun refreshRecordings() {
        if (recCount == null) return
        val on = Prefs.keepRecordings(this)
        lifecycleScope.launch {
            val clips = withContext(Dispatchers.IO) { runCatching { dev.offlineflow.recordings.Recordings.store(this@SettingsActivity).list() }.getOrDefault(emptyList()) }
            val labeled = clips.count { it.labeled }
            recCount?.text = "${clips.size} kept \u00b7 $labeled labeled, ready to export"
            if (dev.offlineflow.recordings.DriveBackend.COMPILED_IN) {
                val backup = Prefs.driveBackup(this@SettingsActivity)
                val line = withContext(Dispatchers.IO) {
                    runCatching {
                        val st = dev.offlineflow.recordings.DriveBackend.state(this@SettingsActivity)
                        st.statusLine(dev.offlineflow.recordings.DriveSync.backedUp(clips, st), clips.size) {
                            android.text.format.DateUtils.getRelativeTimeSpanString(it, System.currentTimeMillis(),
                                android.text.format.DateUtils.MINUTE_IN_MILLIS).toString()
                        }
                    }.getOrDefault("")
                }
                driveSwitch?.isEnabled = on || backup
                driveNow?.visibility = if (backup && on) View.VISIBLE else View.GONE
                driveStatus?.text = when {
                    !on -> "Turn on Keep recordings to use Drive backup."
                    !backup -> "Off. Turn it on to sign in with Google."
                    else -> line
                }
            }
        }
    }

    /** The Drive backup switch: on signs in with Google (drive.file only), then queues a backup; off stops uploading. */
    private fun onDriveSwitch(on: Boolean) {
        if (driveQuiet) return
        val c = this
        if (!on) {
            Prefs.setDriveBackup(c, false)
            dev.offlineflow.recordings.DriveBackend.stop(c)
            refreshRecordings()
            return
        }
        if (!Prefs.keepRecordings(c)) { setDriveChecked(false); toast("Turn on Keep recordings first"); return }
        driveStatus?.text = "Signing in to Google\u2026"
        dev.offlineflow.recordings.DriveBackend.signIn(c,
            launch = { sender -> driveSignIn.launch(androidx.activity.result.IntentSenderRequest.Builder(sender).build()) },
            done = { err -> driveSignedIn(err) })
    }

    private fun driveSignedIn(err: String?) {
        if (err != null) {
            setDriveChecked(false)
            Prefs.setDriveBackup(this, false)
            driveStatus?.text = err
            return
        }
        Prefs.setDriveBackup(this, true)
        setDriveChecked(true)
        lifecycleScope.launch {
            withContext(Dispatchers.IO) {
                runCatching { dev.offlineflow.recordings.DriveBackend.state(this@SettingsActivity).apply { lastError = null; save() } }
                dev.offlineflow.recordings.DriveBackend.schedule(this@SettingsActivity, now = true)
            }
            toast("Backing up to Google Drive on Wi-Fi")
            refreshRecordings()
        }
    }

    private fun setDriveChecked(on: Boolean) {
        driveQuiet = true
        driveSwitch?.isChecked = on
        driveQuiet = false
    }

    // ------------------------------------------------------------------ cloud (opt-in)

    private fun cloudSheet() {
        if (!BuildConfig.CLOUD) return
        val plan = ui.column()
        planBox = plan
        refreshPlan()
        sheet("Cloud services", ui.column().apply {
            addView(ui.hint("Off unless you turn it on. The default voice model cleans up on this phone, so ChatGPT is used " +
                "only with a lab speech engine. Your own API key can also transcribe."))
            addView(ui.overline("Boost with ChatGPT"))
            addView(plan)
            addView(ui.overline("Your own API key"))
            addView(ownKey())
        }) { planBox = null }
    }

    private fun refreshPlan() {
        val box = planBox ?: return
        box.removeAllViews()
        val account = ChatGptPlan.account(this)
        if (account == null) {
            if (!signingIn) ChatGptPlan.lastError(this)?.let { err ->
                box.addView(ui.hint("Sign-in didn't finish: $err").apply { setTextColor(ui.error); setPadding(0, 0, 0, ui.dp(10)) })
            }
            box.addView(MaterialButton(this).apply {
                text = if (signingIn) "Waiting for ChatGPT\u2026" else "Continue with ChatGPT"
                isAllCaps = false; isEnabled = !signingIn; minHeight = ui.dp(48); cornerRadius = ui.dp(9)
                backgroundTintList = ColorStateList.valueOf(if (ui.dark) Color.WHITE else Color.BLACK)
                setTextColor(if (ui.dark) Color.BLACK else Color.WHITE)
                setOnClickListener { signInWithChatGpt() }
            })
            return
        }
        val on = Prefs.chatGptCleanup(this)
        box.addView(ui.body(account.email.ifEmpty { "Your ChatGPT account" }).apply { setTypeface(typeface, Typeface.BOLD) })
        box.addView(ui.hint(if (on) "Cleanup uses ChatGPT (${Prefs.chatGptModel(this)})" else "Paused \u00b7 cleanup runs on this phone"))
        box.addView(switch("Use ChatGPT for cleanup", on) { Prefs.setChatGptCleanup(this, it); refreshPlan(); refresh() })
        box.addView(ui.row().apply {
            addView(ui.text("Model") {
                val (modelBox, model) = ui.field(Prefs.chatGptModel(this@SettingsActivity), "Model")
                MaterialAlertDialogBuilder(this@SettingsActivity)
                    .setTitle("ChatGPT model")
                    .setView(ui.column(ui.dp(24), ui.dp(8)).apply { addView(modelBox) })
                    .setPositiveButton("Save") { _, _ -> Prefs.setChatGptModel(this@SettingsActivity, model.text.toString().trim()); refreshPlan() }
                    .setNegativeButton("Cancel", null)
                    .show()
            })
            addView(ui.text("Usage") { startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(ChatGptPlan.USAGE_URL))) })
            addView(ui.text("Sign out") {
                lifecycleScope.launch {
                    val revoked = withContext(Dispatchers.IO) { ChatGptPlan.signOut(this@SettingsActivity) }
                    toast(if (revoked) "Signed out" else "Signed out here. You can also disconnect Hearsay in ChatGPT settings.")
                    refreshPlan(); refresh()
                }
            }.apply { setTextColor(ui.error) })
        })
    }

    private fun signInWithChatGpt() {
        if (signingIn) return
        signingIn = true; ChatGptPlan.setLastError(this, null); refreshPlan()
        // App-wide scope: the activity sits in the background while the browser is open.
        @Suppress("OPT_IN_USAGE")
        kotlinx.coroutines.GlobalScope.launch(Dispatchers.IO) {
            val result = runCatching { ChatGptPlan.signIn(this@SettingsActivity) }
            ChatGptPlan.setLastError(this@SettingsActivity, result.exceptionOrNull()?.let { it.message ?: it.javaClass.simpleName })
            runOnUiThread {
                signingIn = false
                result.onSuccess {
                    if (!Prefs.chatGptWelcomed(this@SettingsActivity)) {
                        Prefs.setChatGptWelcomed(this@SettingsActivity)
                        if (!isFinishing) MaterialAlertDialogBuilder(this@SettingsActivity)
                            .setTitle("You're using your ChatGPT plan")
                            .setMessage("Cloud cleanup in Hearsay now uses your ChatGPT plan. You can manage usage in ChatGPT settings.")
                            .setPositiveButton("Got it", null)
                            .show()
                    }
                }
                refreshPlan(); refresh()
            }
        }
    }

    private fun ownKey(): View {
        val details = ui.column()
        val (urlBox, url) = ui.field(Prefs.cloudUrl(this), "Base URL (https)")
        val (keyBox, key) = ui.field(Prefs.cloudKey(this), "API key", secret = true)
        val (asrBox, asrModel) = ui.field(Prefs.cloudSpeechModel(this), "Speech model")
        val (llmBox, llmModel) = ui.field(Prefs.cloudCleanupModel(this), "Cleanup model")
        var speech = Prefs.cloudSpeech(this); var cleanup = Prefs.cloudCleanup(this)
        details.addView(ui.hint("For developers with an OpenAI-compatible service. When on, your audio or text goes there. " +
            "ChatGPT, when signed in, comes first for cleanup."))
        listOf(urlBox, keyBox, asrBox, llmBox).forEach { details.addView(it) }
        details.addView(switch("Send audio for transcription", speech) { speech = it })
        details.addView(switch("Use for cleanup", cleanup) { cleanup = it })
        details.addView(ui.filled("Save") {
            val u = url.text.toString().trim()
            if ((speech || cleanup) && !u.startsWith("https://")) { toast("The address must start with https://"); return@filled }
            if ((speech || cleanup) && key.text.isNullOrBlank()) { toast("Add your API key first"); return@filled }
            Prefs.saveCloud(this, u, key.text.toString(), asrModel.text.toString(), llmModel.text.toString(), speech, cleanup)
            toast(if (speech || cleanup) "Own-key cloud on" else "Saved \u00b7 fully on-device")
            refresh()
        }.withTopMargin())
        return details
    }

    // ------------------------------------------------------------------ builders

    private fun switch(label: String, on: Boolean, change: (Boolean) -> Unit) = MaterialSwitch(this).apply {
        text = label; isChecked = on; textSize = 15f; minHeight = ui.dp(52)
        setOnCheckedChangeListener { _, checked -> change(checked) }
    }

    private fun <T : View> T.withTopMargin(dp: Int = 12): T = apply {
        layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
            .apply { topMargin = ui.dp(dp) }
    }

    private fun toast(msg: String) = Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()

    companion object {
        const val EXTRA_TAB = "tab"
        const val TAB_HOME = 0
        const val TAB_SETTINGS = 1

        /** Opens Accessibility settings, scrolled to Hearsay where the system supports it. */
        fun openAccessibility(a: android.app.Activity) {
            val name = android.content.ComponentName(a, dev.offlineflow.bubble.BubbleService::class.java).flattenToString()
            a.startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS).apply {
                putExtra(":settings:fragment_args_key", name)
                putExtra(":settings:show_fragment_args", Bundle().apply { putString(":settings:fragment_args_key", name) })
            })
        }
    }
}
