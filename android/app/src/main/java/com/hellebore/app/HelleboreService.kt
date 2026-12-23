package com.hellebore.app

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Build
import android.os.IBinder
import androidx.core.app.NotificationCompat
import com.chaquo.python.Python
import com.chaquo.python.android.AndroidPlatform
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.net.Inet4Address
import java.net.NetworkInterface
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

class HelleboreService : Service() {

    private val scheduler = Executors.newSingleThreadScheduledExecutor()
    private lateinit var baseDir: File
    private lateinit var telemetryFile: File

    override fun onCreate() {
        super.onCreate()
        baseDir = File(filesDir, "hellebore")
        baseDir.mkdirs()
        telemetryFile = File(baseDir, "android_telemetry.json")

        syncAssetsGui()
        writeTelemetrySnapshot()
        startForegroundNotification()
        startPythonNode()

        scheduler.scheduleAtFixedRate(
            { runCatching { writeTelemetrySnapshot() } },
            15L, 15L, TimeUnit.SECONDS
        )
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        return START_STICKY
    }

    override fun onDestroy() {
        scheduler.shutdownNow()
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null

    private fun startForegroundNotification() {
        val channelId = "hellebore_node"
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val mgr = getSystemService(NotificationManager::class.java)
            val channel = NotificationChannel(
                channelId,
                "Hellebore Hive Node",
                NotificationManager.IMPORTANCE_LOW
            )
            mgr.createNotificationChannel(channel)
        }
        val openIntent = PendingIntent.getActivity(
            this, 0, Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        val notif: Notification = NotificationCompat.Builder(this, channelId)
            .setContentTitle("Hellebore Hive Node")
            .setContentText("Running locally on 127.0.0.1:5000")
            .setSmallIcon(android.R.drawable.ic_menu_compass)
            .setContentIntent(openIntent)
            .setOngoing(true)
            .build()
        startForeground(101, notif)
    }

    private fun syncAssetsGui() {
        val targetGui = File(baseDir, "gui")
        val updatedMarker = File(baseDir, "state/update_version.json")
        val targetIndex = File(targetGui, "orbital.html")
        // Keep self-updated gui/ intact across restarts; only unpack APK assets on fresh install.
        if (updatedMarker.exists() && targetIndex.exists()) {
            return
        }
        copyAssetTree("gui", targetGui)
    }

    private fun copyAssetTree(assetPath: String, destDir: File) {
        val entries = assets.list(assetPath) ?: return
        if (entries.isEmpty()) {
            destDir.parentFile?.mkdirs()
            assets.open(assetPath).use { input ->
                destDir.outputStream().use { output -> input.copyTo(output) }
            }
            return
        }
        destDir.mkdirs()
        for (entry in entries) {
            copyAssetTree("$assetPath/$entry", File(destDir, entry))
        }
    }

    private fun writeTelemetrySnapshot() {
        val batIntent = registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val level = batIntent?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) ?: -1
        val scale = batIntent?.getIntExtra(BatteryManager.EXTRA_SCALE, 100) ?: 100
        val pct = if (level >= 0 && scale > 0) (level * 100) / scale else -1
        val statusInt = batIntent?.getIntExtra(BatteryManager.EXTRA_STATUS, -1) ?: -1
        val status = when (statusInt) {
            BatteryManager.BATTERY_STATUS_CHARGING -> "CHARGING"
            BatteryManager.BATTERY_STATUS_FULL -> "FULL"
            BatteryManager.BATTERY_STATUS_DISCHARGING -> "DISCHARGING"
            else -> "UNKNOWN"
        }
        val tempTenths = batIntent?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, -1) ?: -1
        val tempC = if (tempTenths > 0) tempTenths / 10.0 else null

        val ips = JSONArray()
        runCatching {
            val ifaces = NetworkInterface.getNetworkInterfaces()
            while (ifaces != null && ifaces.hasMoreElements()) {
                val iface = ifaces.nextElement()
                if (!iface.isUp || iface.isLoopback) continue
                val addrs = iface.inetAddresses
                while (addrs.hasMoreElements()) {
                    val addr = addrs.nextElement()
                    if (addr is Inet4Address && !addr.isLoopbackAddress) {
                        ips.put(addr.hostAddress)
                    }
                }
            }
        }

        val battery = JSONObject().apply {
            if (pct >= 0) put("pct", pct)
            put("status", status)
            if (tempC != null) put("temp_c", tempC)
        }

        val payload = JSONObject().apply {
            put("manufacturer", Build.MANUFACTURER ?: "")
            put("model", Build.MODEL ?: "")
            put("device", Build.DEVICE ?: "")
            put("android_version", Build.VERSION.RELEASE ?: "")
            put("android_sdk", Build.VERSION.SDK_INT.toString())
            put("battery", battery)
            put("ips", ips)
        }

        val tmp = File(baseDir, "android_telemetry.json.tmp")
        tmp.writeText(payload.toString())
        tmp.renameTo(telemetryFile)
    }

    private fun startPythonNode() {
        if (!Python.isStarted()) {
            Python.start(AndroidPlatform(this))
        }
        val prefs = getSharedPreferences("hellebore_prefs", MODE_PRIVATE)
        val nodeId = prefs.getString("node_id", null)
            ?: "${Build.MANUFACTURER}-${Build.MODEL}".lowercase().replace(" ", "-")
        val hivePeers = prefs.getString("hive_peers", "http://100.106.101.72:5000") ?: ""
        val meshSecret = prefs.getString("mesh_secret", "") ?: ""
        val ollamaUrl = prefs.getString("ollama_url", "http://100.106.101.72:11434") ?: ""
        val comfyUrl = prefs.getString("comfy_url", "http://100.106.101.72:8188") ?: ""

        val py = Python.getInstance()
        py.getModule("hellebore_android").callAttr(
            "start_node",
            baseDir.absolutePath,
            telemetryFile.absolutePath,
            nodeId,
            hivePeers,
            meshSecret,
            ollamaUrl,
            comfyUrl,
            5000,
            8765
        )
    }
}
