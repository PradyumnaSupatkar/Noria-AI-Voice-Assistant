"""Desktop-only Kokoro pronunciation fallback using the pinned Flite helper."""
from itertools import groupby
from pathlib import Path
import subprocess
import unicodedata

from anyascii import anyascii

from .engines import VoiceError
from .phonemes import KokoroPhonemizer, _TOKEN


_PHONE_MAP = {
    "AA": "ɑ", "AE": "æ", "AH": "ʌ", "AO": "ɔ", "AW": "W", "AY": "I",
    "B": "b", "CH": "ʧ", "D": "d", "DH": "ð", "EH": "ɛ", "ER": "ɜɹ",
    "EY": "A", "F": "f", "G": "ɡ", "HH": "h", "IH": "ɪ", "IY": "i",
    "JH": "ʤ", "K": "k", "L": "l", "M": "m", "N": "n", "NG": "ŋ",
    "OW": "O", "OY": "Y", "P": "p", "R": "ɹ", "S": "s", "SH": "ʃ",
    "T": "t", "TH": "θ", "UH": "ʊ", "UW": "u", "V": "v", "W": "w",
    "Y": "j", "Z": "z", "ZH": "ʒ", "AX": "ə", "AXR": "əɹ",
    "EL": "əl", "EM": "əm", "EN": "ən", "DX": "t", "NX": "n",
    "WH": "w",
}
_VOWELS = frozenset({
    "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY",
    "OW", "OY", "UH", "UW", "AX", "AXR",
})


def flite_to_misaki(phones: str, *, british: bool = False) -> str:
    """Convert Flite's lower-case ARPABET segments to Kokoro/Misaki codepoints."""
    converted = []
    for source in phones.split():
        if source == "|":
            converted.append(" ")
            continue
        # Flite's LTS rule table includes compound phones. The segmenter normally
        # expands them, but this split keeps compound spellings lossless too.
        for atom in source.split("-"):
            if atom in {"pau", "sil", "epsilon", "_epsilon_"}:
                continue
            stress = atom[-1] if atom[-1:] in "012" else ""
            base = atom[:-1] if stress else atom
            base = base.upper()
            if base not in _PHONE_MAP:
                raise ValueError(f"Unsupported Flite phone {atom!r}")
            symbol = _PHONE_MAP[base]
            if base == "AH":
                symbol = "ə" if stress == "0" else "ʌ"
            elif base in {"ER", "AXR"}:
                symbol = "əɹ" if stress == "0" else "ɜɹ"
            elif base == "OW" and british:
                symbol = "Q"
            if base in _VOWELS and stress in {"1", "2"}:
                converted.append("ˈ" if stress == "1" else "ˌ")
            converted.append(symbol)
    return "".join(converted)


_HELPER = Path(__file__).resolve().with_name("native") / "flite-bridge.exe"


def _word_character(character: str) -> bool:
    return (character.isalnum() or unicodedata.category(character).startswith("M")
            or character in "'\u2019")


def _transliterate(word: str) -> str:
    parts = []
    for character in word:
        rendered = anyascii(character)
        if rendered:
            parts.append(rendered)
        elif character.isalnum():
            name = unicodedata.name(character, f"Unicode {ord(character):X}")
            parts.append(f" {name} ")
    result = "".join(parts).strip()
    if not result or not any(character.isalnum() for character in result):
        raise VoiceError(f"Cannot transliterate this word for Flite: {word!r}.")
    return result


class FliteKokoroPhonemizer(KokoroPhonemizer):
    def __init__(self, lexicon_path: Path, tokens_path: Path, *, british: bool):
        self.british = british
        super().__init__(lexicon_path, tokens_path, "en" if british else "en-us", fallback=self._fallback)

    def _tokens(self, text: str):
        # Use the original tokenizer on ASCII spans, including dotted names and numbers.
        text = unicodedata.normalize("NFC", text)
        start = 0
        cursor = 0
        for is_word, characters in groupby(text, _word_character):
            span = "".join(characters)
            word = span.strip("'\u2019")
            if is_word and word and not word.isascii() and word[0].isalnum():
                yield from _TOKEN.findall(text[start:cursor])
                yield word
                start = cursor + len(span)
            cursor += len(span)
        yield from _TOKEN.findall(text[start:])

    def _fallback(self, word: str) -> str:
        spelling = word if word.isascii() else _transliterate(word)
        if len(spelling) > 4094 or "\n" in spelling or "\r" in spelling:
            raise VoiceError("The Flite pronunciation input exceeds the helper's line protocol.")
        try:
            result = subprocess.run(
                [str(_HELPER)], input=spelling + "\n", capture_output=True, encoding="ascii",
                cwd=_HELPER.parent, creationflags=subprocess.CREATE_NO_WINDOW,
                check=True, timeout=3,
            )
            phones = flite_to_misaki(result.stdout.strip(), british=self.british)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            raise VoiceError(f"Flite could not pronounce {word!r}.") from exc
        if not phones.strip() or any(character not in self.tokens for character in phones):
            raise VoiceError(f"Kokoro cannot render Flite's pronunciation for {word!r}.")
        return phones
