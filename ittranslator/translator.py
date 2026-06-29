"""Translate recognised text into a target language.

Backends, tried in order by :func:`translate`:

1. ``deep-translator`` Google backend — free, no API key, needs network.
2. ``argostranslate`` — fully offline neural translation, if installed.
3. A tiny built-in phrase dictionary — last-resort offline fallback so the
   end-to-end demo always produces *something* without external services.

Language codes are ISO-639-1 (e.g. ``es`` Spanish, ``fr`` French, ``de``
German, ``ja`` Japanese).
"""

from __future__ import annotations

# Minimal offline dictionary covering the words used in the sample training
# data. Real translation should use one of the backends above; this only keeps
# the demo functional with no network and no extra packages installed.
_OFFLINE_DICT = {
    "es": {
        "stop": "alto", "exit": "salida", "open": "abierto", "closed": "cerrado",
        "push": "empujar", "pull": "tirar", "sale": "rebajas", "welcome": "bienvenido",
        "coffee": "café", "bakery": "panadería", "pharmacy": "farmacia",
        "station": "estación", "airport": "aeropuerto", "parking": "estacionamiento",
        "danger": "peligro", "caution": "precaución", "no entry": "prohibido el paso",
        "one way": "sentido único", "for sale": "en venta", "hello": "hola",
        "thank you": "gracias", "good morning": "buenos días",
        "fresh fruit": "fruta fresca", "market": "mercado", "hospital": "hospital",
        "library": "biblioteca", "school": "escuela", "police": "policía",
        "hotel": "hotel", "restaurant": "restaurante", "museum": "museo",
        "departure": "salida", "arrival": "llegada", "keep left": "mantenga la izquierda",
        "slow down": "reduzca la velocidad", "cash only": "solo efectivo",
        "free wifi": "wifi gratis",
    }
}


class TranslationResult:
    def __init__(self, source_text: str, translated_text: str, target_language: str, backend: str):
        self.source_text = source_text
        self.translated_text = translated_text
        self.target_language = target_language
        self.backend = backend

    def __repr__(self) -> str:
        return (
            f"TranslationResult(source={self.source_text!r}, "
            f"translated={self.translated_text!r}, lang={self.target_language!r}, "
            f"backend={self.backend!r})"
        )


def _translate_deep(text: str, target: str, source: str) -> str | None:
    try:
        from deep_translator import GoogleTranslator
    except Exception:
        return None
    try:
        return GoogleTranslator(source=source, target=target).translate(text)
    except Exception:
        return None


def _translate_argos(text: str, target: str, source: str) -> str | None:
    try:
        import argostranslate.translate as at
    except Exception:
        return None
    try:
        src = "en" if source == "auto" else source
        return at.translate(text, src, target)
    except Exception:
        return None


def _translate_offline(text: str, target: str) -> str | None:
    table = _OFFLINE_DICT.get(target)
    if not table:
        return None
    out_lines = []
    for line in text.splitlines() or [text]:
        key = line.strip().lower()
        out_lines.append(table.get(key, line))
    return "\n".join(out_lines)


def translate(
    text: str,
    target_language: str,
    source_language: str = "auto",
    prefer: str = "auto",
) -> TranslationResult:
    """Translate ``text`` into ``target_language``.

    ``prefer`` may force a backend (``"deep"``, ``"argos"``, ``"offline"``) or
    be ``"auto"`` to try them in order of quality.
    """
    text = (text or "").strip()
    if not text:
        return TranslationResult(text, "", target_language, backend="none")

    backends = {
        "deep": [("deep", _translate_deep)],
        "argos": [("argos", _translate_argos)],
        "offline": [("offline", lambda t, tl, sl: _translate_offline(t, tl))],
        "auto": [
            ("deep", _translate_deep),
            ("argos", _translate_argos),
            ("offline", lambda t, tl, sl: _translate_offline(t, tl)),
        ],
    }.get(prefer)
    if backends is None:
        raise ValueError(f"unknown translation backend: {prefer!r}")

    for name, fn in backends:
        result = fn(text, target_language, source_language)
        if result:
            return TranslationResult(text, result, target_language, backend=name)

    # Nothing worked (e.g. offline with an unsupported language): echo source.
    return TranslationResult(text, text, target_language, backend="passthrough")
