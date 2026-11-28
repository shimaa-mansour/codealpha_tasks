"""Translation logic: Google Translate first, MyMemory as an automatic backup."""
import re

from deep_translator import GoogleTranslator, MyMemoryTranslator

MAX_CHARS = 5000
CHUNK = 450  # MyMemory accepts at most 500 characters per request


def get_languages() -> dict:
    """Return {language name: language code}, e.g. {'english': 'en'}."""
    return GoogleTranslator().get_supported_languages(as_dict=True)


def _chunks(text: str, size: int = CHUNK):
    """Split long text into pieces below `size`, preferring sentence ends."""
    parts, current = [], ""
    for piece in re.split(r"(?<=[.!?؟])\s+|\n", text):
        if not piece:
            continue
        while len(piece) > size:
            cut = piece.rfind(" ", 0, size)
            cut = cut if cut > 0 else size
            if current:
                parts.append(current)
                current = ""
            parts.append(piece[:cut])
            piece = piece[cut:].lstrip()
        if len(current) + len(piece) + 1 > size and current:
            parts.append(current)
            current = piece
        else:
            current = f"{current} {piece}".strip()
    if current:
        parts.append(current)
    return parts


def _mymemory_code(google_code: str) -> str:
    """Convert a Google language code (e.g. 'fr') to a MyMemory one (e.g. 'fr-FR')."""
    if google_code == "auto":
        return "auto"
    names = {code: name for name, code in get_languages().items()}
    mm = MyMemoryTranslator(source="english", target="french").get_supported_languages(as_dict=True)
    return mm[names[google_code]]


def _translate_backup(text: str, source: str, target: str) -> str:
    src, tgt = _mymemory_code(source), _mymemory_code(target)
    translator = MyMemoryTranslator(source=src, target=tgt)
    return " ".join(translator.translate(part) for part in _chunks(text))


def translate_text(text: str, source: str, target: str) -> str:
    """Translate text with Google Translate; fall back to MyMemory if Google refuses."""
    text = text.strip()
    if not text:
        raise ValueError("Please enter some text to translate.")
    if len(text) > MAX_CHARS:
        raise ValueError(f"Text is too long (max {MAX_CHARS} characters).")
    if source == target:
        return text
    try:
        return GoogleTranslator(source=source, target=target).translate(text)
    except Exception as google_error:
        try:
            return _translate_backup(text, source, target)
        except Exception:
            raise google_error
