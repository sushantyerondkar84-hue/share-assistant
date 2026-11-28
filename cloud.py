"""Streamlit Cloud साठी Secrets मजकूर तयार करा (फक्त संगणकावर, स्क्रीनवर दाखवत नाही)."""
import json
import subprocess
import tomllib
from pathlib import Path

HERE = Path(__file__).parent
OUT = HERE / "cloud_secrets_PASTE.toml"


def make_secrets(github_token: str = "") -> tuple[bool, str]:
    cfg_file, pw_file = HERE / "angel_config.toml", HERE / "app_password.json"
    if not pw_file.exists():
        return False, "password"
    if not cfg_file.exists():
        return False, "angel"
    with open(cfg_file, "rb") as f:
        cfg = tomllib.load(f)
    pw = json.loads(pw_file.read_text(encoding="utf-8"))
    q = json.dumps  # TOML-सुरक्षित अवतरण
    lines = [
        "# हा संपूर्ण मजकूर Streamlit Cloud → App settings → Secrets मध्ये paste करा.",
        "# ही फाईल कोणालाही पाठवू नका.",
        "",
        "[angel]",
        *(f"{k} = {q(str(cfg[k]))}" for k in ("api_key", "client_code", "pin", "totp_secret")),
        "",
        "[app_password]",
        f"salt = {q(pw['salt'])}",
        f"hash = {q(pw['hash'])}",
    ]
    if github_token.strip():
        lines += ["", f"github_token = {q(github_token.strip())}"]
        # TOML: top-level key टेबलांच्या आधी हवी – म्हणून वर हलवा
        lines = lines[:3] + [lines[-1], ""] + lines[3:-2]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        subprocess.Popen(["notepad.exe", str(OUT)])
    except Exception:
        pass
    return True, str(OUT)
