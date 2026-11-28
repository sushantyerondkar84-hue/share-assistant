"""भाषा / Language: L("मराठी मजकूर", "English text")"""
LANG = {"v": "mr"}


def set_lang(code: str):
    LANG["v"] = "en" if code == "en" else "mr"


def L(mr: str, en: str) -> str:
    return en if LANG["v"] == "en" else mr
