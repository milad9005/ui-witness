package lab.ledger

import android.app.Application
import android.content.ContentProvider
import android.content.ContentValues
import android.content.pm.ApplicationInfo
import android.database.Cursor
import android.net.Uri
import java.io.File

class LedgerProvider : ContentProvider() {
    override fun onCreate(): Boolean {
        // (the recorder must never take the app down: not even its start)
        try {
            val app = context?.applicationContext as? Application ?: return false
            if (app.applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE != 0 &&
                !File(app.filesDir, "ledger.disabled").exists()) {
                Recorder.start(app)
            }
        } catch (error: Throwable) {
            android.util.Log.e(TAG, "recorder could not start (the app goes on without it)", error)
        }
        return true
    }

    override fun query(uri: Uri, projection: Array<out String>?, selection: String?,
                       selectionArgs: Array<out String>?, sortOrder: String?): Cursor? = null
    override fun getType(uri: Uri): String? = null
    override fun insert(uri: Uri, values: ContentValues?): Uri? = null
    override fun delete(uri: Uri, selection: String?, args: Array<out String>?): Int = 0
    override fun update(uri: Uri, values: ContentValues?, selection: String?, args: Array<out String>?): Int = 0
}
