# -*- coding: utf-8 -*-
"""
将旧仿真（Explicit）与新仿真（LPM v3 光滑齿面）两份 15 页 A4 竖版五步分析图集 PDF
逐页左右无损矢量拼接（左：旧仿真，右：新仿真，单页宽度翻倍为 16.54×11.69 英寸 / A3 横版）。

保留原始 PDF 全部矢量曲线、文字可复制性与内嵌中文字体，不经栅格化转图片损失清晰度。

产出：
  分析/结果/报告/新旧仿真五步分析图集.pdf
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = PROJECT_ROOT / "分析" / "结果" / "报告"

LEFT_PDF = REPORT_DIR / "仿真健康与缺齿分析图集.pdf"
RIGHT_PDF = REPORT_DIR / "LPM健康与缺齿分析图集.pdf"
OUT_PDF = REPORT_DIR / "新旧仿真五步分析图集.pdf"
SAMPLE_PREVIEW_DIR = PROJECT_ROOT / "分析" / "结果" / "图形" / "左右双页对照预览"

SWIFT_MERGE_SRC = r"""
import Foundation
import CoreGraphics
import PDFKit
import AppKit

let args = CommandLine.arguments
guard args.count >= 4 else {
    fputs("Usage: merge.swift <left.pdf> <right.pdf> <out.pdf> [preview_dir]\n", stderr)
    exit(1)
}

let leftURL = URL(fileURLWithPath: args[1])
let rightURL = URL(fileURLWithPath: args[2])
let outURL = URL(fileURLWithPath: args[3])
let previewDir: URL? = args.count >= 5 ? URL(fileURLWithPath: args[4]) : nil

guard let leftDoc = CGPDFDocument(leftURL as CFURL) else {
    fputs("无法打开左侧 PDF: \(leftURL.path)\n", stderr)
    exit(2)
}
guard let rightDoc = CGPDFDocument(rightURL as CFURL) else {
    fputs("无法打开右侧 PDF: \(rightURL.path)\n", stderr)
    exit(3)
}

let nLeft = leftDoc.numberOfPages
let nRight = rightDoc.numberOfPages
guard nLeft == nRight && nLeft > 0 else {
    fputs("左右 PDF 页数不一致: 左=\(nLeft), 右=\(nRight)\n", stderr)
    exit(4)
}

guard let firstPage = leftDoc.page(at: 1) else {
    fputs("左侧 PDF 第 1 页读取失败\n", stderr)
    exit(5)
}
let firstBox = firstPage.getBoxRect(.mediaBox)
var defaultMediaBox = CGRect(x: 0, y: 0, width: firstBox.width * 2.0, height: firstBox.height)

guard let pdfCtx = CGContext(outURL as CFURL, mediaBox: &defaultMediaBox, nil) else {
    fputs("无法创建输出 PDF 上下文: \(outURL.path)\n", stderr)
    exit(6)
}

for pageIdx in 1...nLeft {
    guard let lp = leftDoc.page(at: pageIdx),
          let rp = rightDoc.page(at: pageIdx) else {
        fputs("第 \(pageIdx) 页读取失败\n", stderr)
        exit(7)
    }

    let lBox = lp.getBoxRect(.mediaBox)
    let rBox = rp.getBoxRect(.mediaBox)
    let outW = lBox.width + rBox.width
    let outH = max(lBox.height, rBox.height)
    let pageRect = CGRect(x: 0, y: 0, width: outW, height: outH)

    let pageInfo: [CFString: Any] = [
        kCGPDFContextMediaBox: NSValue(rect: NSRectFromCGRect(pageRect))
    ]
    pdfCtx.beginPDFPage(pageInfo as CFDictionary)

    // 白色背景垫底
    pdfCtx.saveGState()
    pdfCtx.setFillColor(CGColor(red: 1.0, green: 1.0, blue: 1.0, alpha: 1.0))
    pdfCtx.fill(pageRect)
    pdfCtx.restoreGState()

    // 左侧绘制旧仿真页
    pdfCtx.saveGState()
    pdfCtx.translateBy(x: -lBox.origin.x, y: (outH - lBox.height) * 0.5 - lBox.origin.y)
    pdfCtx.drawPDFPage(lp)
    pdfCtx.restoreGState()

    // 右侧绘制新仿真页
    pdfCtx.saveGState()
    pdfCtx.translateBy(x: lBox.width - rBox.origin.x, y: (outH - rBox.height) * 0.5 - rBox.origin.y)
    pdfCtx.drawPDFPage(rp)
    pdfCtx.restoreGState()

    // 中缝浅灰分隔线，便于宽屏左右对照阅读
    pdfCtx.saveGState()
    pdfCtx.setStrokeColor(CGColor(red: 0.796, green: 0.835, blue: 0.882, alpha: 1.0))
    pdfCtx.setLineWidth(0.75)
    pdfCtx.move(to: CGPoint(x: lBox.width, y: 18.0))
    pdfCtx.addLine(to: CGPoint(x: lBox.width, y: outH - 18.0))
    pdfCtx.strokePath()
    pdfCtx.restoreGState()

    pdfCtx.endPDFPage()
}

pdfCtx.closePDF()
print("成功合并 \(nLeft) 页双倍宽左右对照 PDF -> \(outURL.path)")

// 可选：导出若干抽检预览图核验排版尺寸
if let pDir = previewDir, let mergedDoc = PDFDocument(url: outURL) {
    try? FileManager.default.createDirectory(at: pDir, withIntermediateDirectories: true)
    for pno in [1, 2, 3, 9, 14, 15] where pno <= mergedDoc.pageCount {
        guard let page = mergedDoc.page(at: pno - 1) else { continue }
        let bounds = page.bounds(for: .mediaBox)
        let scale: CGFloat = 1.8
        let imgSize = NSSize(width: bounds.width * scale, height: bounds.height * scale)
        let img = NSImage(size: imgSize)
        img.lockFocus()
        if let ctx = NSGraphicsContext.current?.cgContext {
            ctx.setFillColor(NSColor.white.cgColor)
            ctx.fill(CGRect(origin: .zero, size: imgSize))
            ctx.scaleBy(x: scale, y: scale)
            page.draw(with: .mediaBox, to: ctx)
        }
        img.unlockFocus()
        if let tiff = img.tiffRepresentation,
           let rep = NSBitmapImageRep(data: tiff),
           let png = rep.representation(using: .png, properties: [:]) {
            let outPng = pDir.appendingPathComponent(String(format: "双页对照_P%02d.png", pno))
            try? png.write(to: outPng)
        }
    }
}
"""


def main() -> None:
    if not LEFT_PDF.is_file():
        raise FileNotFoundError(f"未找到旧仿真 PDF: {LEFT_PDF}")
    if not RIGHT_PDF.is_file():
        raise FileNotFoundError(f"未找到新仿真 PDF: {RIGHT_PDF}")

    with tempfile.NamedTemporaryFile("w", suffix=".swift", encoding="utf-8", delete=False) as tf:
        tf.write(SWIFT_MERGE_SRC)
        swift_path = Path(tf.name)

    try:
        subprocess.run(
            [
                "/usr/bin/swift",
                str(swift_path),
                str(LEFT_PDF),
                str(RIGHT_PDF),
                str(OUT_PDF),
            ],
            check=True,
        )
    finally:
        swift_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
