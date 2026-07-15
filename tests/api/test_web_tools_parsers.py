from types import SimpleNamespace

import pytest

from api.web_tools.parsers import (
    HTMLTextParser,
    SearchResultParser,
    content_text,
    extract_query,
    extract_url,
)


def test_search_result_parser_extracts_decodes_and_deduplicates_results() -> None:
    parser = SearchResultParser()

    parser.feed(
        """
        <a href="/not-a-result">ignored</a>
        <a href="/l/?uddg=https%3A%2F%2Fexample.com%2Fdocs">
          Example &amp; Docs
        </a>
        <a href="/l/?uddg=https%3A%2F%2Fexample.com%2Fdocs">duplicate</a>
        <a href="/l/?other=value">missing redirect target</a>
        <a href="/l/?uddg=">empty redirect target</a>
        """
    )

    assert parser.results == [
        {"title": "Example & Docs", "url": "https://example.com/docs"}
    ]


def test_search_result_parser_ignores_empty_titles() -> None:
    parser = SearchResultParser()

    parser.feed('<a href="/l/?uddg=https%3A%2F%2Fexample.com"></a>')

    assert parser.results == []


def test_html_text_parser_collects_title_and_visible_text() -> None:
    parser = HTMLTextParser()

    parser.feed(
        """
        <html>
          <head>
            <title> Example   Page </title>
            <style>.hidden { display: none; }</style>
            <script>window.secret = "hidden";</script>
          </head>
          <body>
            Visible text
            <noscript>hidden fallback</noscript>
            <p>More <strong>content</strong></p>
          </body>
        </html>
        """
    )

    assert parser.title == "Example Page"
    assert parser.text_parts == ["Visible text", "More", "content"]


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("plain", "plain"),
        (
            [
                {"text": "first"},
                SimpleNamespace(text="second"),
                {"other": "ignored"},
                SimpleNamespace(other="ignored"),
            ],
            "first\nsecond",
        ),
        (42, "42"),
    ],
)
def test_content_text_normalizes_supported_content(
    content: object, expected: str
) -> None:
    assert content_text(content) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('Query: "python coverage"', "python coverage"),
        ("query: 'multi\nline'", "multi\nline"),
        ("  raw search terms  ", "raw search terms"),
    ],
)
def test_extract_query_handles_prefixed_and_raw_text(text: str, expected: str) -> None:
    assert extract_query(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Fetch https://example.com/docs?q=coverage).",
            "https://example.com/docs?q=coverage",
        ),
        ("  example.com/docs  ", "example.com/docs"),
    ],
)
def test_extract_url_handles_embedded_and_raw_urls(text: str, expected: str) -> None:
    assert extract_url(text) == expected
