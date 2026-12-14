"""用简化视频标签版组会汇报生成本地草稿，保留页面排版及嵌入媒体。"""

import argparse
from pathlib import Path
from posixpath import join, normpath
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
RESULT = ROOT / "分析" / "结果"
REPORTS = RESULT / "报告"
TITLE = "第一级齿轮副缺齿故障仿真与机理分析_组会汇报"
TEMPLATE = REPORTS / (TITLE + "_简化视频标签.pptx")
DRAFT = REPORTS / (TITLE + "_草稿.pptx")
STATIC_IMAGES = ROOT / "数据" / "仿真数据" / "可视化" / "图片"
GRAPHS = RESULT / "汇报配图"

# 页码是正式汇报中的显示顺序。第 7 页的定稿图没有替代文字。
FIGURES = {
    2: [STATIC_IMAGES / "02_啮合区网格放大.png", STATIC_IMAGES / "06_缺齿应力放大.png"],
    3: [GRAPHS / "PPT_01_稳态波形与四通道时域指标.png"],
    5: [GRAPHS / "PPT_02_局部单齿接触力与振动对照.png"],
    6: [GRAPHS / "PPT_03_频谱与2fm1边频带对比.png"],
    7: [STATIC_IMAGES / "优选带包络滤波与包络谱.png"],
    8: [GRAPHS / "PPT_05_STFT时频与载波凹陷双轨图.png"],
}
NS = {
    "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}
REL = "{" + NS["r"] + "}"


def relationships(package: ZipFile, part: str) -> dict[str, str]:
    folder, name = part.rsplit("/", 1)
    links = ET.fromstring(package.read(join(folder, "_rels", name + ".rels")))
    return {
        link.attrib["Id"]: normpath(join(folder, link.attrib["Target"])).lstrip("/")
        for link in links if link.get("TargetMode") != "External"
    }


def rebuild_slides_2_to_8(output_path: Path = DRAFT) -> Path:
    """更新草稿里的图表，沿用正式版封面、视频页和编辑过的文字。"""
    output_path = Path(output_path).resolve()
    if output_path == TEMPLATE.resolve() or (output_path.exists() and output_path.samefile(TEMPLATE)):
        raise ValueError("草稿需要与正式版使用不同的文件。")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_path.parent) as tmp:
        draft = Path(tmp) / "draft.pptx"
        with ZipFile(TEMPLATE) as original:
            pres = "ppt/presentation.xml"
            ids = ET.fromstring(original.read(pres)).findall("p:sldIdLst/p:sldId", NS)
            links = relationships(original, pres)
            slides = [links[item.attrib[REL + "id"]] for item in ids]
            if len(slides) != 8:
                raise ValueError("简化视频标签版应有 8 页。")
            protected = set(relationships(original, slides[0]).values())
            protected.update(relationships(original, slides[3]).values())
            replacements = {}
            for number, files in FIGURES.items():
                slide = slides[number - 1]
                pictures = ET.fromstring(original.read(slide)).findall(".//p:pic", NS)
                if len(pictures) != len(files):
                    raise ValueError(f"第 {number} 页的配图数与正式版不同。")
                rels = relationships(original, slide)
                by_name = {p.name: p for p in files}
                # 正式 PPT 中保留的是旧英文图片描述，需兼容映射到中文文件名。
                for old_name, new_name in {
                    "02_mesh_engagement_zoom.png": "02_啮合区网格放大.png",
                    "06_missing_mises_zoom.png": "06_缺齿应力放大.png",
                }.items():
                    if new_name in by_name:
                        by_name[old_name] = by_name[new_name]
                for pic in pictures:
                    props = pic.find("p:nvPicPr/p:cNvPr", NS)
                    path = files[0] if len(files) == 1 else by_name[props.attrib["descr"]]
                    blip = pic.find("p:blipFill/a:blip", NS)
                    target = rels[blip.attrib[REL + "embed"]]
                    if target in protected or target in replacements:
                        raise ValueError(f"第 {number} 页共用了其他页的媒体 {target}")
                    replacements[target] = path
            with ZipFile(draft, "w") as dest:
                for entry in original.infolist():
                    path = replacements.get(entry.filename)
                    content = original.read(entry) if path is None else path.read_bytes()
                    dest.writestr(entry, content)
        draft.replace(output_path)
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DRAFT, help="草稿的保存位置")
    print(rebuild_slides_2_to_8(parser.parse_args().output))
