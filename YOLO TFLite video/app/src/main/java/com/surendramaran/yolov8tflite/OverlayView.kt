package com.surendramaran.yolov8tflite

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View
import androidx.core.content.ContextCompat
import java.util.LinkedList
import kotlin.collections.addAll
import kotlin.math.max

class OverlayView(context: Context?, attrs: AttributeSet?) : View(context, attrs) {

    private var results: MutableList<BoundingBox> = mutableListOf()

    private var boxPaint = Paint()
    private var textBackgroundPaint = Paint()
    private var textPaint = Paint()
    private var bounds = Rect()

    private var overlayWidth = 0
    private var overlayHeight = 0

    init {
        initPaints()
    }

    private fun initPaints() {
        textBackgroundPaint.color = Color.BLACK
        textBackgroundPaint.style = Paint.Style.FILL
        textBackgroundPaint.textSize = 25f

        textPaint.color = Color.WHITE
        textPaint.style = Paint.Style.FILL
        textPaint.textSize = 25f

        boxPaint.color = ContextCompat.getColor(context!!, R.color.bounding_box_color)
        boxPaint.strokeWidth = 8F
        boxPaint.style = Paint.Style.STROKE
    }

    fun clear() {
        results.clear()

        invalidate()
    }

    fun setOverlaySize(width: Int, height: Int) {
        overlayWidth = width
        overlayHeight = height
    }

    fun setResults(boundingBoxes: List<BoundingBox>) {
        results.clear()
        results.addAll(boundingBoxes)
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)

        // If no results, just return — ensures no leftover boxes drawn
        if (results.isEmpty()) return

        val widthUsed = overlayWidth.takeIf { it > 0 } ?: width
        val heightUsed = overlayHeight.takeIf { it > 0 } ?: height

        results.forEach { box ->
            val left = box.x1 * widthUsed
            val top = box.y1 * heightUsed
            val right = box.x2 * widthUsed
            val bottom = box.y2 * heightUsed

            // Draw bounding box
            canvas.drawRect(left, top, right, bottom, boxPaint)

            // Draw label background
            val drawableText = box.clsName
            textBackgroundPaint.getTextBounds(drawableText, 0, drawableText.length, bounds)
            val textWidth = bounds.width()
            val textHeight = bounds.height()

            canvas.drawRect(
                left,
                top,
                left + textWidth + BOUNDING_RECT_TEXT_PADDING,
                top + textHeight + BOUNDING_RECT_TEXT_PADDING,
                textBackgroundPaint
            )

            // Draw label text
            canvas.drawText(drawableText, left, top + textHeight, textPaint)
        }
    }


    companion object {
        private const val BOUNDING_RECT_TEXT_PADDING = 8
    }
}
