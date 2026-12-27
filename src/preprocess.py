"""Text processing for Mohler answers. No vocabulary is learned here."""

import html
import re


_BREAK = re.compile(r"<br\s*/?>", re.IGNORECASE)
_QUOTES = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"'})

# Match technical terms before ordinary words. Keep single-letter variables.
_TOKEN = re.compile(
    r"c\+\+|c#|o\([^()]+\)"       # C++, C#, simple Big-O expressions
    r"|\d+(?:\.\d+)+"             # decimal numbers
    r"|\w+(?:'\w+)*"              # words, identifiers and contractions
    r"|==|!=|<=|>=|->|::|\+\+|--|&&|\|\||[<>+=*/%^&!|~\-]"
)


def clean_text(text: str) -> str:
    """Return the common cleaned text, ready for a sentence encoder."""
    if not isinstance(text, str):
        raise TypeError("Expected a text string")
    # A line break separates words. Do not strip arbitrary <...> code.
    text = _BREAK.sub(" ", text)
    text = html.unescape(text).translate(_QUOTES)
    return " ".join(text.split())


def tokenize_tfidf(text: str) -> list[str]:
    """Map a raw answer to case-insensitive lexical tokens for TF-IDF."""
    tokens = _TOKEN.findall(clean_text(text).casefold())
    return [token.replace(" ", "") if token.startswith("o(") else token
            for token in tokens]
