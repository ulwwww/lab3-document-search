import json
import re
from html.parser import HTMLParser
from pathlib import Path
from xml.etree.ElementTree import TreeBuilder
from zipfile import Path as ArchivePath


ROOT = Path(__file__).resolve().parent
RAW = ArchivePath(ROOT / "postgresql-16.15.zip")
CHAPTER_FILES = ("ddl.html", "queries.html", "indexes.html")
SECTIONS = {"chapter", "sect1", "sect2", "sect3"}
BLOCKS = {"p", "li", "dt", "dd", "pre", "tr", "h3", "h4", "br", "hr"}
SKIP = {"toc", "titlepage", "id_link", "indexterm"}


class XHTMLTree(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tree = TreeBuilder()

    def handle_starttag(self, tag, attrs):
        self.tree.start(tag, dict(attrs))

    def handle_endtag(self, tag):
        self.tree.end(tag)

    def handle_data(self, data):
        self.tree.data(data)


def load_page(name):
    parser = XHTMLTree()
    parser.feed((RAW / name).read_text(encoding="utf-8"))
    parser.close()
    root = parser.tree.close()
    return next(node for node in root.find("body") if node.get("class") in SECTIONS)


def text_parts(node):
    if node.get("class") in SKIP | SECTIONS:
        return
    boundary = "\x1e" if node.tag in BLOCKS else " " if node.tag in {"td", "th"} else ""
    yield boundary
    yield node.text or ""
    for child in node:
        yield from text_parts(child)
        yield child.tail or ""
    yield boundary


def extract(node, filename, page_root):
    titlepage = node.find("div[@class='titlepage']")
    heading = next(el for el in titlepage.iter() if el.tag in {"h2", "h3", "h4", "h5"})
    label = " ".join("".join(text_parts(heading)).split())
    match = re.fullmatch(r"(?:Chapter )?(\d+(?:\.\d+)*)\.\s+(.+)", label)
    if not match:
        raise ValueError(f"Unrecognized heading in {filename}: {label}")
    section_id, title = match.groups()

    parts = []
    for child in node:
        parts.extend(text_parts(child))
        parts.append(child.tail or "")
    paragraphs = (" ".join(part.split()) for part in "".join(parts).split("\x1e"))
    yield {
        "section_id": section_id,
        "parent_id": section_id.rpartition(".")[0] or None,
        "title": title,
        "text": "\n".join(p for p in paragraphs if p),
        "source": filename if page_root else f"{filename}#{node.attrib['id']}",
    }
    for child in node:
        if child.get("class") in SECTIONS:
            yield from extract(child, filename, False)


def main():
    records = []
    pages = []
    for filename in CHAPTER_FILES:
        chapter = load_page(filename)
        pages.append(filename)
        records.extend(extract(chapter, filename, True))
        for item in chapter.findall(".//div[@class='toc']//span[@class='sect1']/a"):
            page = item.attrib["href"]
            pages.append(page)
            records.extend(extract(load_page(page), page, True))

    identifiers = set()
    for record in records:
        section_id = record["section_id"]
        parent = record["parent_id"]
        if section_id in identifiers or (parent is not None and parent not in identifiers):
            raise ValueError(f"Unexpected position in document tree: {section_id}")
        if not record["text"]:
            raise ValueError(f"Missing body: {section_id}")
        identifiers.add(section_id)
    if len(set(pages)) != 37 or len(identifiers) != 96:
        raise ValueError("The snapshot must contain 37 different pages and 96 sections.")

    output = ROOT / "sections.json"
    output.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(pages)} HTML pages, {len(records)} sections -> {output.name}")


if __name__ == "__main__":
    main()
