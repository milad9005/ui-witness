// Reads the text drawn in a picture. For each picture given, writes "<picture minus .png>.ocr.json":
//   {"size": [W, H], "lines": [{"txt", "conf", "x", "y", "w", "h", "ink", "bg"}, ...]}
// in the picture's pixels (origin top-left), top to bottom. "ink" is the colour of the glyphs and
// "bg" the colour around them (rrggbb), so that a change of text colour between two pictures of
// the same screen can be told without knowing anything about the app.
// Built once with:  swiftc -O tools/ocr.swift -o build/ocr        Usage: build/ocr <a.png> [<b.png> ...]
// Used by the pixel witness: what a runtime does not expose (glyphs in SwiftUI, hints, canvases,
// system prompts) is still on the screen, and this reads it there.
import Foundation
import Vision
import AppKit

func hex(_ c: (Double, Double, Double)) -> String {
    String(format: "%02x%02x%02x", Int(c.0.rounded()), Int(c.1.rounded()), Int(c.2.rounded()))
}

func median(_ values: [Double]) -> Double {
    if values.isEmpty { return 0 }
    let sorted = values.sorted()
    return sorted[sorted.count / 2]
}

func read(_ path: String) -> [String: Any]? {
    guard let image = NSImage(contentsOfFile: path),
          let cg = image.cgImage(forProposedRect: nil, context: nil, hints: nil) else { return nil }
    let width = cg.width, height = cg.height
    // the pixels, as RGBA bytes, to measure colours
    var pixels = [UInt8](repeating: 0, count: width * height * 4)
    let space = CGColorSpace(name: CGColorSpace.sRGB)!
    guard let context = CGContext(data: &pixels, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
                                  space: space, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return nil }
    context.draw(cg, in: CGRect(x: 0, y: 0, width: width, height: height))
    func pixel(_ x: Int, _ y: Int) -> (Double, Double, Double) {
        let i = (min(max(y, 0), height - 1) * width + min(max(x, 0), width - 1)) * 4
        return (Double(pixels[i]), Double(pixels[i + 1]), Double(pixels[i + 2]))
    }
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.usesLanguageCorrection = false   // read what is drawn, do not improve it
    request.minimumTextHeight = 0.006
    let handler = VNImageRequestHandler(cgImage: cg, options: [:])
    do { try handler.perform([request]) } catch { return nil }
    var lines: [[String: Any]] = []
    for observation in request.results ?? [] {
        guard let best = observation.topCandidates(1).first else { continue }
        let box = observation.boundingBox  // normalised, origin bottom-left
        let x = Int((box.minX * Double(width)).rounded()), y = Int(((1 - box.maxY) * Double(height)).rounded())
        let w = max(1, Int((box.width * Double(width)).rounded())), h = max(1, Int((box.height * Double(height)).rounded()))
        // background: the median colour of a ring just outside the box
        var ring: [(Double, Double, Double)] = []
        let pad = max(2, h / 6)
        for px in stride(from: x - pad, through: x + w + pad, by: max(1, w / 24)) { ring.append(pixel(px, y - pad)); ring.append(pixel(px, y + h + pad)) }
        for py in stride(from: y - pad, through: y + h + pad, by: max(1, h / 8)) { ring.append(pixel(x - pad, py)); ring.append(pixel(x + w + pad, py)) }
        let bg = (median(ring.map { $0.0 }), median(ring.map { $0.1 }), median(ring.map { $0.2 }))
        // ink: the pixels inside the box that differ most from the background
        var inside: [(Double, (Double, Double, Double))] = []
        for py in stride(from: y, to: y + h, by: max(1, h / 24)) {
            for px in stride(from: x, to: x + w, by: max(1, w / 96)) {
                let c = pixel(px, py)
                inside.append((abs(c.0 - bg.0) + abs(c.1 - bg.1) + abs(c.2 - bg.2), c))
            }
        }
        let far = inside.map { $0.0 }.max() ?? 0
        let glyphs = inside.filter { $0.0 >= 0.7 * far && far > 24 }.map { $0.1 }
        let ink = glyphs.isEmpty ? bg : (median(glyphs.map { $0.0 }), median(glyphs.map { $0.1 }), median(glyphs.map { $0.2 }))
        lines.append(["txt": best.string, "conf": (Double(best.confidence) * 100).rounded() / 100,
                      "x": x, "y": y, "w": w, "h": h, "ink": hex(ink), "bg": hex(bg)])
    }
    lines.sort { (($0["y"] as! Int), ($0["x"] as! Int)) < (($1["y"] as! Int), ($1["x"] as! Int)) }
    return ["size": [width, height], "lines": lines]
}

for path in CommandLine.arguments.dropFirst() {
    guard let result = read(path), let data = try? JSONSerialization.data(withJSONObject: result, options: [.sortedKeys]) else {
        FileHandle.standardError.write("could not read \(path)\n".data(using: .utf8)!)
        continue
    }
    let out = (path as NSString).deletingPathExtension + ".ocr.json"
    try? data.write(to: URL(fileURLWithPath: out))
    print("\(out): \((result["lines"] as! [Any]).count) lines")
}
