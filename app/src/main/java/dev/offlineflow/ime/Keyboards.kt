package dev.offlineflow.ime

import android.content.ComponentName
import android.content.Context
import android.os.Build
import android.provider.Settings
import android.view.inputmethod.InputMethodManager

/** Whether the Hearsay keyboard is the one selected now. */
object Keyboards {
    /**
     * Apps targeting Android 14 can no longer read Settings.Secure.DEFAULT_INPUT_METHOD (it throws or comes back
     * empty), which made Home say "Paused" with the Hearsay keyboard selected. On 14+ ask InputMethodManager.
     */
    fun hearsaySelected(ctx: Context): Boolean {
        if (Build.VERSION.SDK_INT >= 34) {
            val info = runCatching { ctx.getSystemService(InputMethodManager::class.java)?.currentInputMethodInfo }.getOrNull()
            if (dev.offlineflow.BuildConfig.DEBUG) android.util.Log.d("HearsayIme", "current IME: ${info?.id}")
            if (info != null) return info.packageName == ctx.packageName
        }
        val id = runCatching { Settings.Secure.getString(ctx.contentResolver, Settings.Secure.DEFAULT_INPUT_METHOD) }.getOrNull()
            ?: return false
        return ComponentName.unflattenFromString(id)?.packageName == ctx.packageName || id.startsWith("${ctx.packageName}/")
    }
}
