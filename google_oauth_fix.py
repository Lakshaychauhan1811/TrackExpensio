"""
TrackExpensio - Google sign-in that works on serverless hosts (Vercel) and Render.

Why the old flow breaks on Vercel
---------------------------------
1. The PKCE code_verifier was kept in server memory. Vercel runs each request on a
   different short-lived instance, so the callback could not find it.
2. A stale GOOGLE_REDIRECT_URI (copied from another host) sent users back to the
   wrong domain, where the login cookie does not exist.

What this file does
-------------------
- Keeps the PKCE verifier + state in a signed, httponly cookie (no server memory).
- Always builds the redirect URI from the host the user is actually on, so the
  cookie set at login is sent back to the callback.
- Asks only for basic scopes (openid / email / profile). These do not need Google
  verification, so users do not see the "Google hasn't verified this app" warning
  once the consent screen is published.
- Saves the user's name / email / picture so the header can show who is signed in.
- Shows readable errors instead of "Internal Server Error".

Environment variables
---------------------
    GOOGLE_CLIENT_ID, GOOGLE_CLIENT_SECRET   (required)
    SECRET_KEY                               (recommended: any long random string;
                                              if missing, a key is derived from
                                              GOOGLE_CLIENT_SECRET)
    MONGODB_URI                              (required, to link the session)

Register every callback you use in Google Cloud -> Clients -> Authorized redirect URIs:
    https://track-expensio.vercel.app/auth/google/callback
    https://trackexpensio.onrender.com/auth/google/callback
    http://127.0.0.1:8080/auth/google/callback
"""

import hashlib
import html
import json
import logging
import os
import secrets

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from google_auth_oauthlib.flow import Flow
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer

logger = logging.getLogger(__name__)
router = APIRouter()

# Google may return extra scopes that were granted earlier; do not crash on that.
os.environ.setdefault("OAUTHLIB_RELAX_TOKEN_SCOPE", "1")

# Basic scopes only -> no Google app verification needed, no scary warning screen.
SCOPES = [
    "openid",
    "https://www.googleapis.com/auth/userinfo.email",
    "https://www.googleapis.com/auth/userinfo.profile",
]

COOKIE_NAME = "g_oauth"
COOKIE_MAX_AGE = 600  # seconds the user has to finish signing in


def _signer() -> URLSafeTimedSerializer:
    secret = os.getenv("SECRET_KEY")
    if not secret:
        base = os.getenv("GOOGLE_CLIENT_SECRET")
        if not base:
            raise HTTPException(
                500,
                "SECRET_KEY is not set. Add any long random string as SECRET_KEY "
                "in the environment variables, then redeploy.",
            )
        # Derived (not reused) key so sign-in still works if SECRET_KEY was forgotten.
        secret = hashlib.sha256(f"trackexpensio-oauth:{base}".encode()).hexdigest()
    return URLSafeTimedSerializer(secret, salt="google-oauth")


def _redirect_uri(request: Request) -> str:
    """Use the host the user is on, so the login cookie comes back to the same host."""
    host = (
        request.headers.get("x-forwarded-host")
        or request.headers.get("host")
        or request.url.netloc
        or ""
    ).split(",")[0].strip()
    if not host:
        configured = os.getenv("GOOGLE_REDIRECT_URI", "").strip()
        if configured:
            return configured
        raise HTTPException(500, "Could not work out the site address for Google sign-in.")

    proto = (request.headers.get("x-forwarded-proto") or request.url.scheme).split(",")[0].strip()
    if host.startswith(("127.0.0.1", "localhost")):
        proto = "http"  # local development
    return f"{proto}://{host}/auth/google/callback"


def _flow(redirect_uri: str, code_verifier: str) -> Flow:
    client_id = os.getenv("GOOGLE_CLIENT_ID", "").strip()
    client_secret = os.getenv("GOOGLE_CLIENT_SECRET", "").strip()
    if not client_id or not client_secret:
        raise HTTPException(
            500,
            "GOOGLE_CLIENT_ID / GOOGLE_CLIENT_SECRET are not set in the environment "
            "variables. Add them, then redeploy.",
        )
    config = {
        "web": {
            "client_id": client_id,
            "client_secret": client_secret,
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
            "redirect_uris": [redirect_uri],
        }
    }
    flow = Flow.from_client_config(
        config,
        scopes=SCOPES,
        code_verifier=code_verifier,
        autogenerate_code_verifier=False,
    )
    flow.redirect_uri = redirect_uri
    return flow


_RESULT_SCRIPT = """<script>
(function () {
  var ok = __OK__, sid = __SID__;
  try {
    if (window.opener && !window.opener.closed) {
      if (typeof window.opener.refreshSessionStatus === 'function') {
        window.opener.refreshSessionStatus(true);
      }
      setTimeout(function () { window.close(); }, 1200);
      return;
    }
  } catch (e) {}
  // Popup was blocked and this is the main tab: go back into the app.
  if (ok) {
    setTimeout(function () {
      window.location.href = '/?google_login=success&session_id=' + encodeURIComponent(sid);
    }, 1200);
  }
})();
</script>"""


def _result_page(ok: bool, message: str, session_id: str = "") -> HTMLResponse:
    color = "#3fb950" if ok else "#f85149"
    script = (
        _RESULT_SCRIPT
        .replace("__OK__", "true" if ok else "false")
        .replace("__SID__", json.dumps(session_id).replace("</", "<\\/"))
    )
    hint = (
        "Taking you back to TrackExpensio..."
        if ok
        else "You can close this window and try again from TrackExpensio."
    )
    body = f"""<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>TrackExpensio</title></head>
<body style="font-family:system-ui,sans-serif;background:#0d1117;color:#e6edf3;
display:flex;min-height:100vh;align-items:center;justify-content:center;
margin:0;padding:24px;text-align:center">
<div>
<h2 style="color:{color}">{html.escape(message)}</h2>
<p>{hint}</p>
<p><a style="color:#58a6ff" href="/">Back to TrackExpensio</a></p>
</div>
{script}
</body></html>"""
    return HTMLResponse(body, status_code=200 if ok else 400)


async def _link_session(session_id: str, google_user_id: str) -> bool:
    from session_manager import SessionManager

    return await SessionManager().link_session_to_google(session_id, google_user_id)


async def _save_profile(google_user_id: str, profile: dict) -> None:
    """Store name/email/picture so /api/user/profile can show who is signed in."""
    try:
        from services.storage import MongoManager

        await MongoManager().upsert_google_profile(google_user_id, profile, {})
    except Exception:
        logger.exception("Could not save Google profile (sign-in itself still worked)")


@router.get("/auth/google/login")
async def google_login(request: Request, session_id: str = "", api_key: str = ""):
    if not session_id:
        raise HTTPException(400, "session_id is required.")

    redirect_uri = _redirect_uri(request)
    verifier = secrets.token_urlsafe(64)
    state = secrets.token_urlsafe(24)

    flow = _flow(redirect_uri, verifier)
    auth_url, _ = flow.authorization_url(
        access_type="offline",
        include_granted_scopes="true",
        prompt="consent",
        state=state,
    )

    response = RedirectResponse(auth_url)
    response.set_cookie(
        COOKIE_NAME,
        _signer().dumps({"sid": session_id, "v": verifier, "st": state}),
        max_age=COOKIE_MAX_AGE,
        httponly=True,
        secure=redirect_uri.startswith("https://"),
        samesite="lax",
    )
    return response


@router.get("/auth/google/callback")
async def google_callback(request: Request, code: str = "", state: str = "", error: str = ""):
    if error:
        return _result_page(False, f"Google sign-in was cancelled ({error}).")
    if not code:
        return _result_page(False, "Google did not return a sign-in code. Please try again.")

    raw = request.cookies.get(COOKIE_NAME)
    if not raw:
        return _result_page(False, "Sign-in expired. Please start again from TrackExpensio.")

    try:
        data = _signer().loads(raw, max_age=COOKIE_MAX_AGE)
    except (BadSignature, SignatureExpired):
        return _result_page(False, "Sign-in expired. Please start again from TrackExpensio.")

    if not secrets.compare_digest(str(data.get("st", "")), state):
        return _result_page(False, "Sign-in could not be verified. Please try again.")

    try:
        flow = _flow(_redirect_uri(request), data["v"])
        flow.fetch_token(code=code)
        creds = flow.credentials

        from google.auth.transport import requests as g_requests
        from google.oauth2 import id_token

        info = id_token.verify_oauth2_token(
            creds.id_token, g_requests.Request(), os.getenv("GOOGLE_CLIENT_ID")
        )
        google_user_id = info["sub"]

        linked = await _link_session(data["sid"], google_user_id)
        if not linked:
            return _result_page(False, "Session not found. Reload TrackExpensio and try again.")

        await _save_profile(
            google_user_id,
            {
                "name": info.get("name"),
                "email": info.get("email"),
                "picture": info.get("picture"),
            },
        )
    except HTTPException:
        raise
    except Exception as exc:  # shows in the host's logs with the full traceback
        logger.exception("Google callback failed")
        return _result_page(False, f"Sign-in failed ({type(exc).__name__}). Check the server logs.")

    response = _result_page(True, "Google account connected", data["sid"])
    response.delete_cookie(COOKIE_NAME)
    return response
