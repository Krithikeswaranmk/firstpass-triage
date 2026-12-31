from firstpass.text import clean, mask_refs, tokenize

BODY = """<!-- Please search existing issues -->
- VS Code Version: 1.85.0
- OS Version: Windows 11

Steps to Reproduce:

1. Open a terminal
2. Run `code .`

```
TypeError: Cannot read properties of undefined (reading 'root')
    at foo (bar.js:10:5)
```
![shot](https://user-images.githubusercontent.com/1/a.png)
<details><summary>System Info</summary>
|CPUs|Intel|
</details>
See #123 and https://github.com/microsoft/vscode/issues/456
"""


def test_clean_drops_template_and_keeps_the_bug():
    c = clean(BODY)
    assert "Open a terminal" in c.text and "TypeError" in c.text
    for junk in ("Please search", "Intel", "1.85.0", "bar.js", "user-images"):
        assert junk not in c.text
    assert c.errors == ["TypeError: Cannot read properties of undefined (reading 'root')"]
    assert c.images == ["https://user-images.githubusercontent.com/1/a.png"]
    assert c.refs == [123, 456]


def test_clean_survives_empty_and_unclosed():
    assert clean(None).text == ""
    assert "left open" in clean("```js\nleft open").text


def test_mask_refs_only_hides_named_issues():
    assert mask_refs("see #123 and #456", {123}) == "see   and #456"


def test_identifiers_match_whole_and_in_parts():
    toks = tokenize("terminal.integrated.splitCwd")
    assert {"terminal", "splitcwd", "split", "cwd"} <= set(toks)


def test_word_forms_join():
    assert tokenize("crashes") == tokenize("crashing") == tokenize("crash")
