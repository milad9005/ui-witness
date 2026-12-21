package lab.ledger

import android.graphics.Matrix
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

internal data class Box(val x: Double, val y: Double, val w: Double, val h: Double,
                        val s: Double?, val r: Double?)

/**
 * Where a node's own space lies on the screen. Nearly every node sits at a plain offset, which is kept as two
 * numbers; anything scaled, turned or flipped keeps a full matrix. Every operation does what
 * android.graphics.Matrix does for a matrix of that kind (Skia adds a pure translation's offsets in floats),
 * so a place gives the same numbers as the matrix it stands for, without allocating a native matrix and
 * crossing into native code for every node of every frame.
 */
internal class Place private constructor(@JvmField val tx: Float, @JvmField val ty: Float, @JvmField val matrix: Matrix?) {
    companion object {
        fun offset(tx: Float, ty: Float) = Place(tx, ty, null)

        /** The place a matrix of these values describes (as Matrix.setValues takes them, the last row 0, 0, 1). */
        fun of(scaleX: Float, skewX: Float, transX: Float, skewY: Float, scaleY: Float, transY: Float): Place =
            if (scaleX == 1f && scaleY == 1f && skewX == 0f && skewY == 0f) Place(transX, transY, null)
            else Place(0f, 0f, Matrix().apply { setValues(floatArrayOf(scaleX, skewX, transX, skewY, scaleY, transY, 0f, 0f, 1f)) })
    }

    /** As a matrix (for the rare node that is not at a plain offset). */
    fun toMatrix(): Matrix = Matrix(matrix ?: Matrix().apply { setTranslate(tx, ty) })

    /** This place moved by an offset in its own space (Matrix.preTranslate). */
    fun translated(dx: Float, dy: Float): Place =
        if (matrix == null) Place(tx + dx, ty + dy, null)
        else Place(0f, 0f, Matrix(matrix).apply { preTranslate(dx, dy) })

    /** This place followed by another transform in its own space (Matrix.preConcat). */
    fun concat(other: Matrix): Place = Place(0f, 0f, toMatrix().apply { preConcat(other) })

    /** A point of its own space on the screen (Matrix.mapPoints). */
    fun map(point: androidx.compose.ui.geometry.Offset): androidx.compose.ui.geometry.Offset {
        if (matrix == null) return androidx.compose.ui.geometry.Offset(point.x + tx, point.y + ty)
        val xy = floatArrayOf(point.x, point.y)
        matrix.mapPoints(xy)
        return androidx.compose.ui.geometry.Offset(xy[0], xy[1])
    }
}

/** Convex screen-space clip. The common axis-aligned case uses only four edges. */
internal class Clip private constructor(
    private val left: Float, private val top: Float, private val right: Float, private val bottom: Float,
    private val points: FloatArray? = null,
    private val original: FloatArray? = points,
    private val sourceWidth: Float = right - left
) {
    companion object {
        fun rectangle(l: Float, t: Float, r: Float, b: Float) = Clip(l, t, max(l, r), max(t, b))

        fun mapped(matrix: Matrix, l: Float, t: Float, r: Float, b: Float): Clip {
            if (matrix.isIdentity) return rectangle(l, t, r, b)
            val points = floatArrayOf(l, t, r, t, r, b, l, b)
            matrix.mapPoints(points)
            val clip = polygon(points)
            val unrotated = points[0] <= points[2] && points[1] <= points[7] &&
                points[1] == points[3] && points[0] == points[6]
            return Clip(clip.left, clip.top, clip.right, clip.bottom,
                if (unrotated) null else points, if (unrotated) null else points, r - l)
        }

        /** The same as mapped(matrix, ...) for the matrix a place stands for. */
        fun mapped(place: Place, l: Float, t: Float, r: Float, b: Float): Clip {
            place.matrix?.let { return mapped(it, l, t, r, b) }
            val tx = place.tx
            val ty = place.ty
            // (Skia takes a translation of 0, 0 for the identity)
            if (tx == 0f && ty == 0f) return rectangle(l, t, r, b)
            val x0 = l + tx
            val y0 = t + ty
            val x1 = r + tx
            val y1 = b + ty
            if (x0 <= x1 && y0 <= y1) return Clip(x0, y0, x1, y1, null, null, r - l)
            val points = floatArrayOf(x0, y0, x1, y0, x1, y1, x0, y1)
            val clip = polygon(points)
            return Clip(clip.left, clip.top, clip.right, clip.bottom, points, points, r - l)
        }

        private fun polygon(points: FloatArray): Clip {
            if (points.size < 6) return rectangle(0f, 0f, 0f, 0f)
            var l = points[0]
            var r = l
            var t = points[1]
            var b = t
            for (i in points.indices step 2) {
                l = min(l, points[i])
                r = max(r, points[i])
                t = min(t, points[i + 1])
                b = max(b, points[i + 1])
            }
            return Clip(l, t, r, b, points)
        }
    }

    private fun vertices() = points ?: floatArrayOf(left, top, right, top, right, bottom, left, bottom)

    private fun signedArea(vertices: FloatArray): Float {
        var sum = 0f
        for (i in vertices.indices step 2) {
            val j = (i + 2) % vertices.size
            sum += vertices[i] * vertices[j + 1] - vertices[j] * vertices[i + 1]
        }
        return sum / 2
    }

    private fun area() = if (points == null) (right - left) * (bottom - top) else abs(signedArea(points))

    fun intersect(other: Clip): Clip {
        val l = max(left, other.left)
        val t = max(top, other.top)
        val r = min(right, other.right)
        val b = min(bottom, other.bottom)
        if (l >= r || t >= b || (points == null && other.points == null)) return rectangle(l, t, r, b)
        if (other.points == null && l == left && t == top && r == right && b == bottom) return this
        var subject = vertices()
        val edges = other.vertices()
        val sign = if (signedArea(edges) >= 0) 1 else -1
        for (i in edges.indices step 2) {
            if (subject.isEmpty()) break
            val j = (i + 2) % edges.size
            val x = edges[i]
            val y = edges[i + 1]
            val dx = edges[j] - x
            val dy = edges[j + 1] - y
            fun side(px: Float, py: Float) = sign * (dx * (py - y) - dy * (px - x))
            val clipped = ArrayList<Float>(subject.size + 2)
            var sx = subject[subject.size - 2]
            var sy = subject.last()
            var start = side(sx, sy)
            for (p in subject.indices step 2) {
                val ex = subject[p]
                val ey = subject[p + 1]
                val end = side(ex, ey)
                if ((start >= 0) != (end >= 0)) {
                    val u = start / (start - end)
                    clipped += sx + (ex - sx) * u
                    clipped += sy + (ey - sy) * u
                }
                if (end >= 0) { clipped += ex; clipped += ey }
                sx = ex
                sy = ey
                start = end
            }
            subject = clipped.toFloatArray()
        }
        return polygon(subject)
    }

    fun fractionIn(clip: Clip): Double {
        if (points == null && clip.points == null) {
            // two plain boxes: what intersect(clip).area() works out, without making the box
            val area = (right - left) * (bottom - top)
            if (area <= 0) return 1.0
            val l = max(left, clip.left)
            val t = max(top, clip.top)
            val shared = (max(l, min(right, clip.right)) - l) * (max(t, min(bottom, clip.bottom)) - t)
            return rounded((shared / area).coerceIn(0f, 1f), 1000)
        }
        val area = area()
        // (a box of no area has nothing that could be clipped away)
        return if (area <= 0) 1.0 else rounded((intersect(clip).area() / area).coerceIn(0f, 1f), 1000)
    }

    fun box(density: Float): Box {
        val p = original
        val w = if (p == null) right - left else hypot(p[2] - p[0], p[3] - p[1])
        val h = if (p == null) bottom - top else hypot(p[6] - p[0], p[7] - p[1])
        val cx = if (p == null) (left + right) / 2 else p.filterIndexed { i, _ -> i % 2 == 0 }.sum() / 4
        val cy = if (p == null) (top + bottom) / 2 else p.filterIndexed { i, _ -> i % 2 == 1 }.sum() / 4
        val theta = if (p == null) 0f else Math.toDegrees(atan2(p[3] - p[1], p[2] - p[0]).toDouble()).toFloat()
        val rotation = rounded(if (theta < -0.05f) theta + 360f else theta)
        return Box(rounded((cx - w / 2) / density), rounded((cy - h / 2) / density),
            rounded(w / density), rounded(h / density),
            if (sourceWidth == 0f) 1.0 else rounded(w / sourceWidth, 1000), rotation)
    }

    fun boundingArea() = (right - left) * (bottom - top)

    /** True when this box lies more than its own size away from the other one. */
    fun farFrom(other: Clip): Boolean {
        val w = right - left
        val h = bottom - top
        return left - w >= other.right || right + w <= other.left || top - h >= other.bottom || bottom + h <= other.top
    }
}
