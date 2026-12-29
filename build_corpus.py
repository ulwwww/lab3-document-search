import json
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent
HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
BLOCKS = {"div", "p", "li", "tr", "td", "th", "dt", "dd", "pre", "br", "hr"}


class BookPage(HTMLParser):
    def __init__(self, page, url):
        super().__init__()
        self.page = page
        self.chapter, self.number = page.split(".")
        self.url = url
        self.stack = [(1, self.chapter)]
        self.count = Counter()
        self.sections = []
        self.heading = None
        self.body = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag in HEADINGS:
            self.finish_body()
            self.heading = []
            self.anchor = attrs.get("id", "")
        elif tag in BLOCKS:
            self.body.append(" ")
        elif tag == "a" and self.sections:
            href = attrs.get("href", "")
            if href.startswith("/book/ru/v2/ch00/"):
                self.sections[-1]["links"].append(href)

    def handle_data(self, text):
        if self.heading is not None:
            self.heading.append(text)
        else:
            self.body.append(text)

    def handle_endtag(self, tag):
        if tag in BLOCKS:
            self.body.append(" ")
        if tag not in HEADINGS:
            return

        level = int(tag[1])
        title = " ".join("".join(self.heading).split())
        self.heading = None
        if level == 1:
            if self.number != "1":
                return
            sid, parent = self.chapter, None
            title = title.removeprefix(self.page + " ").split(" - ", 1)[0]
        else:
            while self.stack[-1][0] >= level:
                self.stack.pop()
            parent = self.stack[-1][1]
            self.count[parent] += 1
            sid = self.page if level == 2 else f"{parent}.{self.count[parent]}"
            self.stack.append((level, sid))

        suffix = "#" + self.anchor if self.anchor else ""
        self.sections.append(dict(section_id=sid, parent_id=parent, title=title,
                                  source=self.page + ".html" + suffix,
                                  url=self.url + suffix, links=[]))

    def finish_body(self):
        if self.sections:
            self.sections[-1]["text"] = " ".join("".join(self.body).split())
        self.body.clear()


def collect_sections():
    records = []
    with ZipFile(ROOT / "progit-ru.zip") as archive:
        pages = json.loads(archive.read("pages.json"))
        if len(set(pages.values())) != 36:
            raise ValueError("Ожидалось 36 разных страниц Pro Git")
        for page, url in pages.items():
            parser = BookPage(page, url)
            parser.feed(archive.read(page + ".html").decode("utf-8"))
            parser.close()
            parser.finish_body()
            if page not in {s["section_id"] for s in parser.sections}:
                raise ValueError(f"Нет заголовка страницы {page}")
            records.extend(parser.sections)

    seen = set()
    for section in records:
        sid, parent = section["section_id"], section["parent_id"]
        if sid in seen or (parent and parent not in seen) or not section["title"]:
            raise ValueError(f"Ошибка структуры в разделе {sid}")
        seen.add(sid)
    return records


if __name__ == "__main__":
    sections = collect_sections()
    output = ROOT / "sections.json"
    output.write_text(json.dumps(sections, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Pro Git на русском языке, 36 страниц, {len(sections)} разделов")
