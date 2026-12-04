"""Extract visible text without exposing Stack Overflow's duplicate notices."""

import re
import unicodedata
from html.parser import HTMLParser

WORD_PATTERN = r"[a-z]\+\+|[a-z]#|[\w]+(?:[.-][\w]+)*"
TOKEN = re.compile(WORD_PATTERN)
SQL_TOKEN = re.compile(WORD_PATTERN + r"|<=>|<>|!=|<=|>=|:=|&&|\|\||[=<>]")
TECHNICAL_STOPWORD_EXCEPTIONS = frozenset({
    "after", "before", "between", "except", "like", "no", "nor", "not", "only", "or", "where", "without",
})
SQL_PHRASES = re.compile(
    r"\b(?:add\s+column|alter\s+table|delete\s+from|drop\s+column|group\s+by|insert\s+into|"
    r"is\s+not\s+null|is\s+null|left\s+join|not\s+exists|not\s+in|on\s+duplicate\s+key\s+update|"
    r"order\s+by|rename\s+column|select\s+distinct|union\s+all)\b"
)
SQL_CALLS = re.compile(
    r"\b(coalesce|concat|count|date|date_format|group_concat|ifnull|last_insert_id|now|row_number)\s*\("
)
DUPLICATE_NOTICE = re.compile(
    r"^(?:possible|potential) duplicate(?: of)?\b|^this question (?:already has answers|was closed as a duplicate)\b",
    re.I,
)
_LEGACY_NOTICE = re.compile(
    r"<blockquote\b[^>]*>\s*(?:<(?:p|strong|b)\b[^>]*>\s*)*"
    r"(?:(?:possible|potential)\s+)?duplicate(?:\s+of)?\s*:[\s\S]*?</blockquote>", re.I,
)
VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "wbr"}
BLOCK = {"p", "div", "li", "blockquote", "pre", "br", "hr", "ul", "ol", "td", "tr", "h1", "h2", "h3"}
HIDDEN = {"script", "style"}


class VisibleHTML(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.frames = [(None, [], False)]

    def handle_starttag(self, tag, attrs):
        if tag == "br":
            self.frames[-1][1].append(" ")
        if tag in VOID:
            return
        attrs = dict(attrs)
        classes = (attrs.get("class") or "").lower().split()
        skip = (
            tag in HIDDEN
            or attrs.get("id") in {"duplicate-banner", "duplicate-preview"}
            or any(name in {"duplicate-originals", "duplicate-banner"} for name in classes)
        )
        self.frames.append((tag, [], skip))

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        match = next((i for i in range(len(self.frames) - 1, 0, -1) if self.frames[i][0] == tag), 0)
        if match:
            while len(self.frames) > match:
                self.finish_frame()

    def handle_data(self, data):
        self.frames[-1][1].append(data)

    def finish_frame(self):
        tag, pieces, skip = self.frames.pop()
        visible = "".join(pieces)
        if tag not in {"p", "div", "li", "blockquote"} or not DUPLICATE_NOTICE.match(visible.lstrip()):
            if not skip:
                self.frames[-1][1].append(f" {visible} " if tag in BLOCK else visible)

    def text(self):
        self.close()
        while len(self.frames) > 1:
            self.finish_frame()
        return " ".join("".join(self.frames[0][1]).split())


def body_text(value):
    parser = VisibleHTML()
    parser.feed(value or "")
    return parser.text()


def visible_body(html):
    return body_text(_LEGACY_NOTICE.sub("", html or ""))


def tokens(value):
    value = unicodedata.normalize("NFKC", value or "").casefold()
    return TOKEN.findall(value)


def technical_tokens(value):
    """Keep SQL operators and add explicit phrase and function tokens."""
    value = unicodedata.normalize("NFKC", value or "").casefold()
    words = SQL_TOKEN.findall(value)
    words += ["sql_phrase_" + "_".join(match.split()) for match in SQL_PHRASES.findall(value)]
    words += ["sql_func_" + name for name in SQL_CALLS.findall(value)]
    return words
