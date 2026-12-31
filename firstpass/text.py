"""Turn a raw GitHub issue body into text worth indexing.

Issue bodies are mostly template: HTML comments, a system-info table, a list of installed
extensions. Left in, that boilerplate makes unrelated issues look alike. Everything here is
deterministic so it can be tested and re-run without a model.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_COMMENT = re.compile(r"<!--.*?-->", re.S)
_DETAILS = re.compile(r"<details>.*?(</details>|\Z)", re.S | re.I)
_MD_IMG = re.compile(r"!\[[^\]]*\]\((https?://[^)\s]+)[^)]*\)")
_HTML_IMG = re.compile(r"<img\b[^>]*?src=[\"']([^\"']+)[\"'][^>]*>", re.I)
_VIDEO = re.compile(r"https?://\S+\.(?:mp4|mov|webm)\b", re.I)
_FENCE = re.compile(r"```[^\n]*\n(.*?)(?:```|\Z)", re.S)
_TAG = re.compile(r"</?(?:b|i|br|p|summary|sub|sup|kbd|strong|em|div|span|details)\b[^>]*>", re.I)
_URL = re.compile(r"https?://\S+")
_EXT_LIST = re.compile(r"^\W*(?:Extensions|Installed Extensions)\W*[:(].*$", re.I | re.M)
_TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$", re.M)
# Lines that belong to the reporting template, not to this bug.
_TEMPLATE = re.compile(
    r"^\W*(?:"
    r"(?:vs ?code|vscode|os|remote os|extension|electron|chromium|node\.js|v8|commit|date|version)\s*(?:version)?\s*:.*"
    r"|issue type\s*:.*|type\s*:\s*(?:<b>)?bug.*|modes\s*:.*|sandboxed\s*:.*|(?:restricted|unsupported) mode\s*:.*"
    r"|does this issue occur when all extensions are disabled.*"
    r"|steps to reproduce\W*|reproduces (?:only )?with(?:out)? extensions.*"
    r")$",
    re.I | re.M,
)
_ERROR = re.compile(
    r"^.*(?:\b\w*(?:Error|Exception)\b\s*:|\b(?:ENOENT|EACCES|EPERM|ECONNREFUSED|ETIMEDOUT|SIGSEGV)\b"
    r"|\b(?:fatal|panic)\s*:|Traceback \(most recent).*$",
    re.M,
)
_FRAME = re.compile(r"^\s*at .+[:(]\d+.*$|^\s*File \".+\", line \d+.*$", re.M)
_REF = re.compile(r"(?:https?://github\.com/[\w.-]+/[\w.-]+/issues/|(?<![\w&])#)(\d{2,7})\b")


@dataclass
class CleanIssue:
    text: str
    errors: list[str] = field(default_factory=list)
    frames: list[str] = field(default_factory=list)
    images: list[str] = field(default_factory=list)
    has_video: bool = False
    refs: list[int] = field(default_factory=list)


def clean(body: str | None, max_code_lines: int = 12) -> CleanIssue:
    raw = (body or "").replace("\r\n", "\n")
    body = _COMMENT.sub(" ", raw)
    images = _MD_IMG.findall(body) + _HTML_IMG.findall(body)
    refs = sorted({int(n) for n in _REF.findall(body)})
    errors = _dedupe(m.group(0).strip()[:300] for m in _ERROR.finditer(body))[:8]
    frames = _dedupe(m.group(0).strip()[:200] for m in _FRAME.finditer(body))[:12]
    has_video = bool(_VIDEO.search(body))

    text = _DETAILS.sub(" ", body)
    text = _HTML_IMG.sub(" ", _MD_IMG.sub(" ", text))
    text = _FENCE.sub(lambda m: "\n" + "\n".join(m.group(1).splitlines()[:max_code_lines]) + "\n", text)
    text = _TAG.sub(" ", text)
    text = _FRAME.sub("", _TABLE_ROW.sub("", _EXT_LIST.sub("", _TEMPLATE.sub("", text))))
    text = _URL.sub(" ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s*\n\s*\n\s*", "\n", text).strip()
    return CleanIssue(text, errors, frames, images, has_video, refs)


def mask_refs(text: str, ids: set[int]) -> str:
    """Remove references to specific issues. Evals use this so a query cannot cite its own answer."""
    return _REF.sub(lambda m: " " if int(m.group(1)) in ids else m.group(0), text)


_SPLIT = re.compile(r"[^\w]+|_")
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
STOP = frozenset(
    "a an and are as at be but by can do does for from had has have i if in into is it its just me my no not of "
    "on or so that the then there this to up was we when where which will with you your code vscode vs".split()
)


def tokenize(text: str) -> list[str]:
    """Words, plus identifiers kept whole *and* split: `splitCwd` -> splitcwd, split, cwd."""
    out: list[str] = []
    for word in _SPLIT.split(text):
        if not word:
            continue
        low = word.lower()
        parts = [p.lower() for p in _CAMEL.split(word) if p]
        for tok in [low, *(parts if len(parts) > 1 else [])]:
            if len(tok) > 1 and len(tok) < 40 and tok not in STOP:
                out.append(_stem(tok))
    return out


def _stem(tok: str) -> str:
    """Tiny suffix stripper. Enough to join crash/crashes/crashing without a dependency."""
    if len(tok) <= 4 or not tok.isalpha():
        return tok
    for suf in ("ings", "ing", "ies", "ed", "es", "s"):
        if tok.endswith(suf) and len(tok) - len(suf) >= 3 and not tok.endswith("ss"):
            stem = tok[: -len(suf)]
            if suf == "ies":
                return stem + "y"
            if suf in ("ing", "ings", "ed") and len(stem) > 3 and stem[-1] == stem[-2] and stem[-1] not in "ls":
                stem = stem[:-1]
            return stem.rstrip("e") if len(stem) > 3 else stem
    return tok.rstrip("e") if len(tok) > 4 else tok


def _dedupe(items) -> list[str]:
    return list(dict.fromkeys(i for i in items if i))
