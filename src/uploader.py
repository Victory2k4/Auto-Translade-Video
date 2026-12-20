"""
src/uploader.py
Upload dubbed video to YouTube and/or Facebook.

YouTube: Uses Google API (OAuth2 + client_secrets.json)
Facebook: Uses Facebook Graph API with a Page Access Token
"""

import json
import time
from pathlib import Path
from typing import Callable, Optional

from config import (
    YOUTUBE_CLIENT_SECRETS, YOUTUBE_CREDENTIALS_FILE,
    FACEBOOK_PAGE_TOKEN, FACEBOOK_PAGE_ID,
)


# ─── YouTube ──────────────────────────────────────────────────────────────────

def upload_to_youtube(
    video_path: Path,
    metadata: dict,
    log: Callable[[str], None] = print,
) -> Optional[str]:
    """
    Upload a video to YouTube using OAuth2.

    Args:
        video_path: Path to the dubbed_video.mp4 file.
        metadata:   Dict with title, description, tags, category.
        log:        Logging callback.

    Returns:
        YouTube video URL if successful, None on failure.
    """
    log("📺 Uploading to YouTube...")

    secrets_path = Path(YOUTUBE_CLIENT_SECRETS)
    if not secrets_path.exists():
        log(f"   ⚠️  client_secrets.json not found at '{secrets_path}'. Skipping YouTube upload.")
        log("   Get OAuth2 credentials from: https://console.cloud.google.com/")
        return None

    try:
        from googleapiclient.discovery import build
        from googleapiclient.http import MediaFileUpload
        from google_auth_oauthlib.flow import InstalledAppFlow
        from google.oauth2.credentials import Credentials
        from google.auth.transport.requests import Request
    except ImportError:
        raise RuntimeError(
            "google-api-python-client or google-auth-oauthlib not installed.\n"
            "Run: pip install google-api-python-client google-auth-oauthlib"
        )

    SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]
    creds = None
    creds_file = Path(YOUTUBE_CREDENTIALS_FILE)

    # Load existing credentials
    if creds_file.exists():
        creds = Credentials.from_authorized_user_file(str(creds_file), SCOPES)

    # Refresh or get new credentials
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(str(secrets_path), SCOPES)
            creds = flow.run_local_server(port=0)
        # Save credentials for next run
        creds_file.write_text(creds.to_json(), encoding="utf-8")

    youtube = build("youtube", "v3", credentials=creds)

    body = {
        "snippet": {
            "title": metadata.get("title", "Dubbed Video")[:100],
            "description": metadata.get("description", ""),
            "tags": metadata.get("tags", [])[:30],
            "categoryId": str(metadata.get("category", "22")),
            "defaultLanguage": "vi",
        },
        "status": {
            "privacyStatus": "public",
            "selfDeclaredMadeForKids": False,
        },
    }

    media = MediaFileUpload(
        str(video_path),
        mimetype="video/mp4",
        resumable=True,
        chunksize=10 * 1024 * 1024,  # 10 MB chunks
    )

    request = youtube.videos().insert(part=",".join(body.keys()), body=body, media_body=media)

    response = None
    while response is None:
        status, response = request.next_chunk()
        if status:
            pct = int(status.progress() * 100)
            log(f"   YouTube upload progress: {pct}%")

    video_id = response["id"]
    url = f"https://www.youtube.com/watch?v={video_id}"
    log(f"   ✅ YouTube upload complete: {url}")
    return url


# ─── Facebook ─────────────────────────────────────────────────────────────────

def upload_to_facebook(
    video_path: Path,
    metadata: dict,
    log: Callable[[str], None] = print,
) -> Optional[str]:
    """
    Upload a video to a Facebook Page using the Graph API.

    Args:
        video_path: Path to the dubbed_video.mp4 file.
        metadata:   Dict with title, description.
        log:        Logging callback.

    Returns:
        Facebook video URL if successful, None on failure.
    """
    log("📘 Uploading to Facebook...")

    if not FACEBOOK_PAGE_TOKEN or not FACEBOOK_PAGE_ID:
        log("   ⚠️  FACEBOOK_PAGE_TOKEN or FACEBOOK_PAGE_ID not set. Skipping.")
        return None

    try:
        import requests
    except ImportError:
        raise RuntimeError("requests not installed. Run: pip install requests")

    # Facebook Graph API - resumable upload
    api_version = "v19.0"
    base_url = f"https://graph.facebook.com/{api_version}/{FACEBOOK_PAGE_ID}"

    title = metadata.get("title", "Dubbed Video")[:255]
    description = metadata.get("description", "")[:5000]

    file_size = video_path.stat().st_size

    # --- Step 1: Initialize upload session ---
    log("   Initializing Facebook upload session...")
    init_resp = requests.post(
        f"{base_url}/videos",
        params={"access_token": FACEBOOK_PAGE_TOKEN},
        data={
            "upload_phase": "start",
            "file_size": file_size,
        },
        timeout=30,
    )
    init_resp.raise_for_status()
    init_data = init_resp.json()

    if "error" in init_data:
        log(f"   ⚠️  Facebook API error: {init_data['error']}")
        return None

    video_id = init_data.get("video_id")
    upload_session_id = init_data.get("upload_session_id")
    start_offset = int(init_data.get("start_offset", 0))
    end_offset = int(init_data.get("end_offset", file_size))

    # --- Step 2: Upload chunks ---
    chunk_size = 10 * 1024 * 1024  # 10 MB
    log(f"   Uploading {file_size / 1024 / 1024:.1f} MB in chunks...")

    with open(video_path, "rb") as f:
        while start_offset < file_size:
            f.seek(start_offset)
            chunk = f.read(min(chunk_size, end_offset - start_offset))

            transfer_resp = requests.post(
                f"{base_url}/videos",
                params={"access_token": FACEBOOK_PAGE_TOKEN},
                data={
                    "upload_phase": "transfer",
                    "upload_session_id": upload_session_id,
                    "start_offset": start_offset,
                },
                files={"video_file_chunk": chunk},
                timeout=120,
            )
            transfer_resp.raise_for_status()
            transfer_data = transfer_resp.json()

            if "error" in transfer_data:
                log(f"   ⚠️  Upload chunk error: {transfer_data['error']}")
                return None

            start_offset = int(transfer_data.get("start_offset", file_size))
            end_offset = int(transfer_data.get("end_offset", file_size))
            pct = int(start_offset / file_size * 100)
            log(f"   Facebook upload progress: {pct}%")

    # --- Step 3: Finish upload ---
    log("   Finalizing Facebook upload...")
    finish_resp = requests.post(
        f"{base_url}/videos",
        params={"access_token": FACEBOOK_PAGE_TOKEN},
        data={
            "upload_phase": "finish",
            "upload_session_id": upload_session_id,
            "title": title,
            "description": description,
        },
        timeout=60,
    )
    finish_resp.raise_for_status()
    finish_data = finish_resp.json()

    if "error" in finish_data or not finish_data.get("success"):
        log(f"   ⚠️  Facebook finish error: {finish_data}")
        return None

    fb_url = f"https://www.facebook.com/{FACEBOOK_PAGE_ID}/videos/{video_id}"
    log(f"   ✅ Facebook upload complete: {fb_url}")
    return fb_url
