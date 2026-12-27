package com.mteama.laserguide

import android.app.PendingIntent
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.graphics.SurfaceTexture
import android.hardware.usb.UsbDevice
import android.hardware.usb.UsbManager
import android.os.Build
import android.view.Surface
import androidx.core.content.ContextCompat
import com.herohan.uvcapp.CameraHelper
import com.herohan.uvcapp.ICameraHelper
import com.serenegiant.usb.UVCCamera
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.imgproc.Imgproc
import java.nio.ByteBuffer

/**
 * Manages USB OTG (UVC) cameras ("Auto G") automatically using
 * com.herohan:UVCAndroid:1.0.13 (CameraHelper API) + explicit Android 12/13/14
 * UsbManager permission handling with FLAG_MUTABLE PendingIntent.
 */
class OtgCameraManager(
    private val context: Context,
    private val surfaceTextureProvider: () -> SurfaceTexture?,
    private val onDevicesChanged: (List<UsbDevice>) -> Unit,
    private val onFrameBgr: (Mat) -> Unit,
    private val onDisconnected: () -> Unit,
    private val onStatus: (String) -> Unit
) {
    private val usbManager = context.getSystemService(Context.USB_SERVICE) as UsbManager
    private var cameraHelper: CameraHelper? = null
    private var previewSurface: Surface? = null
    private var attachedTexture: SurfaceTexture? = null
    private var receiverRegistered = false

    @Volatile
    private var isOpen = false
    private var currentDevice: UsbDevice? = null
    private var currentWidth = 640
    private var currentHeight = 480

    companion object {
        private const val ACTION_USB_PERMISSION = "com.mteama.laserguide.USB_PERMISSION"
    }

    /**
     * Combine UsbManager system device list and CameraHelper device list
     * so already-attached OTG cameras are always discovered.
     */
    val connectedDevices: List<UsbDevice>
        get() {
            val map = LinkedHashMap<Int, UsbDevice>()
            try {
                usbManager.deviceList.values.forEach { d ->
                    if (isUvcDevice(d)) map[d.deviceId] = d
                }
            } catch (_: Exception) {
            }
            try {
                cameraHelper?.deviceList?.forEach { d ->
                    if (isUvcDevice(d)) map[d.deviceId] = d
                }
            } catch (_: Exception) {
            }
            return map.values.toList()
        }

    private fun isUvcDevice(device: UsbDevice): Boolean {
        if (device.deviceClass == 239 && device.deviceSubclass == 2) return true
        for (i in 0 until device.interfaceCount) {
            if (device.getInterface(i).interfaceClass == 14) return true
        }
        return false
    }

    private val usbReceiver = object : BroadcastReceiver() {
        override fun onReceive(ctx: Context, intent: Intent) {
            val device = getUsbDeviceFromIntent(intent)
            when (intent.action) {
                ACTION_USB_PERMISSION -> {
                    val granted = intent.getBooleanExtra(UsbManager.EXTRA_PERMISSION_GRANTED, false)
                    if (granted && device != null) {
                        onStatus("USB permission granted")
                        selectWithHelper(device)
                    } else {
                        onStatus("USB permission denied")
                        onDisconnected()
                    }
                }
                UsbManager.ACTION_USB_DEVICE_ATTACHED -> {
                    if (device != null && isUvcDevice(device)) {
                        onStatus("OTG camera attached")
                        onDevicesChanged(connectedDevices)
                        requestPermissionOrOpen(device)
                    }
                }
                UsbManager.ACTION_USB_DEVICE_DETACHED -> {
                    if (device != null && isUvcDevice(device)) {
                        closeCamera()
                        onDevicesChanged(connectedDevices)
                        onStatus("OTG camera detached")
                        onDisconnected()
                    }
                }
            }
        }
    }

    @Suppress("DEPRECATION")
    private fun getUsbDeviceFromIntent(intent: Intent): UsbDevice? {
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            intent.getParcelableExtra(UsbManager.EXTRA_DEVICE, UsbDevice::class.java)
        } else {
            intent.getParcelableExtra(UsbManager.EXTRA_DEVICE)
        }
    }

    private val stateCallback = object : ICameraHelper.StateCallback {
        override fun onAttach(device: UsbDevice) {
            if (!isUvcDevice(device)) return
            onDevicesChanged(connectedDevices)
            requestPermissionOrOpen(device)
        }

        override fun onDeviceOpen(device: UsbDevice, isFirstOpen: Boolean) {
            if (!isUvcDevice(device)) return
            currentDevice = device
            onStatus("Opening OTG camera...")
            try {
                cameraHelper?.openCamera()
            } catch (e: Exception) {
                onStatus("openCamera error: ${e.message ?: "unknown"}")
                onDisconnected()
            }
        }

        override fun onCameraOpen(device: UsbDevice) {
            val helper = cameraHelper ?: return
            try {
                val list = helper.supportedSizeList ?: emptyList()
                val target = list.firstOrNull {
                    it.width == LaserSettings.W && it.height == LaserSettings.H
                } ?: list.firstOrNull {
                    it.width == 640 && it.height == 480 && it.type == UVCCamera.FRAME_FORMAT_MJPEG
                } ?: list.firstOrNull {
                    it.type == UVCCamera.FRAME_FORMAT_MJPEG
                } ?: list.firstOrNull {
                    it.width == 640 && it.height == 480
                } ?: list.firstOrNull()

                if (target != null) {
                    helper.previewSize = target
                    currentWidth = target.width
                    currentHeight = target.height
                } else {
                    val ps = helper.previewSize
                    if (ps != null) {
                        currentWidth = ps.width
                        currentHeight = ps.height
                    }
                }

                // Attach real hardware SurfaceTexture from TextureView (required by libuvc)
                attachSurfaceIfAvailable(helper, currentWidth, currentHeight)

                helper.setFrameCallback({ buffer: ByteBuffer ->
                    handleRawBuffer(buffer, currentWidth, currentHeight)
                }, UVCCamera.PIXEL_FORMAT_NV21)

                helper.startPreview()
                isOpen = true
                onStatus("Streaming ${currentWidth}x${currentHeight}")
            } catch (e: Exception) {
                isOpen = false
                onStatus("Start error: ${e.message ?: "unknown"}")
                onDisconnected()
            }
        }

        override fun onCameraClose(device: UsbDevice) {
            isOpen = false
            detachSurface()
        }

        override fun onDeviceClose(device: UsbDevice) {
            isOpen = false
            currentDevice = null
            detachSurface()
            onStatus("OTG camera closed")
            onDisconnected()
        }

        override fun onDetach(device: UsbDevice) {
            isOpen = false
            currentDevice = null
            detachSurface()
            onDevicesChanged(connectedDevices)
            onStatus("OTG camera detached")
            onDisconnected()
        }

        override fun onCancel(device: UsbDevice) {
            isOpen = false
            onStatus("USB permission cancelled")
            onDisconnected()
        }
    }

    private fun handleRawBuffer(raw: ByteBuffer, pw: Int, ph: Int) {
        val buffer = raw.duplicate()
        val remaining = buffer.remaining()
        val nv21Size = pw * ph * 3 / 2
        val rgbaSize = pw * ph * 4

        when {
            remaining >= nv21Size && remaining < rgbaSize -> {
                val bytes = ByteArray(nv21Size)
                buffer.get(bytes, 0, nv21Size)
                val nv21 = Mat(ph + ph / 2, pw, CvType.CV_8UC1)
                nv21.put(0, 0, bytes)
                val bgr = Mat()
                try {
                    Imgproc.cvtColor(nv21, bgr, Imgproc.COLOR_YUV2BGR_NV21)
                    onFrameBgr(bgr)
                } finally {
                    nv21.release()
                    bgr.release()
                }
            }
            remaining >= rgbaSize -> {
                val bytes = ByteArray(rgbaSize)
                buffer.get(bytes, 0, rgbaSize)
                val rgba = Mat(ph, pw, CvType.CV_8UC4)
                rgba.put(0, 0, bytes)
                val bgr = Mat()
                try {
                    Imgproc.cvtColor(rgba, bgr, Imgproc.COLOR_RGBA2BGR)
                    onFrameBgr(bgr)
                } finally {
                    rgba.release()
                    bgr.release()
                }
            }
        }
    }

    private fun attachSurfaceIfAvailable(helper: CameraHelper, w: Int, h: Int) {
        detachSurface()
        val tex = surfaceTextureProvider() ?: return
        tex.setDefaultBufferSize(w, h)
        val surf = Surface(tex)
        helper.addSurface(surf, false)
        previewSurface = surf
        attachedTexture = tex
    }

    private fun detachSurface() {
        try {
            previewSurface?.let { cameraHelper?.removeSurface(it) }
        } catch (_: Exception) {
        }
        try {
            previewSurface?.release()
        } catch (_: Exception) {
        }
        previewSurface = null
        attachedTexture = null
    }

    private fun requestPermissionOrOpen(device: UsbDevice) {
        if (usbManager.hasPermission(device)) {
            onStatus("Permission OK — connecting...")
            selectWithHelper(device)
        } else {
            onStatus("Requesting USB permission...")
            val flags = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_MUTABLE
            } else {
                PendingIntent.FLAG_UPDATE_CURRENT
            }
            val intent = Intent(ACTION_USB_PERMISSION).apply {
                setPackage(context.packageName)
            }
            val pi = PendingIntent.getBroadcast(context, 0, intent, flags)
            usbManager.requestPermission(device, pi)
        }
    }

    private fun selectWithHelper(device: UsbDevice) {
        try {
            cameraHelper?.selectDevice(device)
        } catch (e: Exception) {
            onStatus("selectDevice error: ${e.message ?: "unknown"}")
            onDisconnected()
        }
    }

    fun onUsbAttachedIntent(device: UsbDevice) {
        if (!isUvcDevice(device)) return
        onDevicesChanged(connectedDevices)
        requestPermissionOrOpen(device)
    }

    fun start() {
        if (!receiverRegistered) {
            val filter = IntentFilter().apply {
                addAction(ACTION_USB_PERMISSION)
                addAction(UsbManager.ACTION_USB_DEVICE_ATTACHED)
                addAction(UsbManager.ACTION_USB_DEVICE_DETACHED)
            }
            ContextCompat.registerReceiver(
                context,
                usbReceiver,
                filter,
                ContextCompat.RECEIVER_NOT_EXPORTED
            )
            receiverRegistered = true
        }
        if (cameraHelper == null) {
            cameraHelper = CameraHelper().apply {
                setStateCallback(stateCallback)
            }
        }
        refresh()
    }

    fun refresh() {
        val list = connectedDevices
        onDevicesChanged(list)
        if (list.isEmpty()) {
            onStatus("No OTG (UVC) camera found")
            return
        }
        if (!isOpen) {
            requestPermissionOrOpen(list.first())
        }
    }

    fun selectDevice(index: Int) {
        val list = connectedDevices
        if (index !in list.indices) return
        val target = list[index]
        if (isOpen && currentDevice?.deviceId == target.deviceId) return
        closeCamera()
        requestPermissionOrOpen(target)
    }

    fun closeCamera() {
        try {
            cameraHelper?.stopPreview()
            detachSurface()
            cameraHelper?.closeCamera()
        } catch (_: Exception) {
        }
        isOpen = false
        currentDevice = null
    }

    fun release() {
        closeCamera()
        if (receiverRegistered) {
            try {
                context.unregisterReceiver(usbReceiver)
            } catch (_: Exception) {
            }
            receiverRegistered = false
        }
        try {
            cameraHelper?.release()
        } catch (_: Exception) {
        }
        cameraHelper = null
    }
}
