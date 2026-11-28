"""
Password संरक्षण / Password protection.
- संगणकावरून (localhost) उघडल्यास password लागत नाही; तिथेच password ठरवता येतो.
- मोबाइल / internet वरून उघडल्यास password शिवाय काहीही दिसत नाही.
Password साधा साठवला जात नाही – फक्त PBKDF2 hash (app_password.json).
"""
import hashlib
import hmac
import json
import os
import time
from pathlib import Path

import streamlit as st

from i18n import L

FILE = Path(__file__).parent / "app_password.json"
ITER = 200_000


def _hash(pw: str, salt: bytes) -> str:
    return hashlib.pbkdf2_hmac("sha256", pw.encode("utf-8"), salt, ITER).hex()


def _stored():
    """Cloud वर Secrets मधील [app_password], संगणकावर app_password.json."""
    try:
        if "app_password" in st.secrets:
            return dict(st.secrets["app_password"])
    except Exception:
        pass
    try:
        return json.loads(FILE.read_text(encoding="utf-8"))
    except Exception:
        return None


def has_password() -> bool:
    return _stored() is not None


def set_password(pw: str):
    salt = os.urandom(16)
    FILE.write_text(json.dumps({"salt": salt.hex(), "hash": _hash(pw, salt)}), encoding="utf-8")


def check(pw: str) -> bool:
    d = _stored()
    if not d:
        return False
    try:
        return hmac.compare_digest(_hash(pw, bytes.fromhex(d["salt"])), d["hash"])
    except Exception:
        return False


def is_local() -> bool:
    try:
        h = st.context.headers
        host = (h.get("Host") or "").split(":")[0].lower()
        proxied = any(h.get(k) for k in ("Cf-Connecting-Ip", "Cf-Ray", "X-Forwarded-For", "X-Forwarded-Host", "Forwarded"))
    except Exception:
        return False
    return not proxied and host in ("localhost", "127.0.0.1", "::1", "[::1]")


def gate():
    """प्रत्येक पानाच्या सुरुवातीला. मोबाइल/internet वरून password विचारतो."""
    if is_local() or st.session_state.get("authed"):
        return
    st.title("🔒 Share Assistant")
    if not has_password():
        st.error(L("अजून password ठरवलेला नाही. आधी संगणकावर ॲप उघडून डावीकडे '🔐 मोबाइल password' ठरवा.",
                   "No password set yet. Open the app on your PC first and set it under '🔐 Mobile password'."))
        st.stop()
    with st.form("login"):
        pw = st.text_input(L("Password टाका", "Enter password"), type="password")
        ok = st.form_submit_button(L("उघडा", "Open"), type="primary")
    if ok:
        if check(pw):
            st.session_state["authed"] = True
            st.rerun()
        time.sleep(2)  # अंदाजाने password शोधणे कठीण करण्यासाठी
        st.error(L("चुकीचा password.", "Wrong password."))
    st.stop()


def password_box():
    """फक्त संगणकावर (localhost) – password ठरवा / बदला."""
    with st.expander(L("🔐 मोबाइल password", "🔐 Mobile password"), expanded=not has_password()):
        st.caption(L("मोबाइल / internet वरून ॲप उघडताना हा password लागेल. किमान 8 अक्षरे.",
                     "Needed when opening the app from mobile / internet. At least 8 characters."))
        with st.form("setpw", clear_on_submit=True):
            p1 = st.text_input(L("नवीन password", "New password"), type="password")
            p2 = st.text_input(L("परत तोच password", "Repeat password"), type="password")
            if st.form_submit_button(L("Save करा", "Save")):
                if len(p1) < 8:
                    st.error(L("किमान 8 अक्षरे हवीत.", "Minimum 8 characters."))
                elif p1 != p2:
                    st.error(L("दोन्ही password जुळत नाहीत.", "Passwords do not match."))
                else:
                    set_password(p1)
                    st.success(L("Password save झाला ✅", "Password saved ✅"))
        if has_password():
            st.caption(L("✅ password ठरलेला आहे.", "✅ Password is set."))
