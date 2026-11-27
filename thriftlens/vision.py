"""Vision AI appraisal engine for FlipSnap (supports Gemini 2.5 Flash & OpenAI GPT-4o-mini)."""
from __future__ import annotations

import base64
import json
import os
import re
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parent.parent

APPRAISAL_PROMPT = """You are an elite vintage appraiser, antique dealer, and eBay/Poshmark/Depop power reseller.
Analyze the uploaded photo of an item and return ONLY a single valid JSON object (no markdown fences, no commentary) with this exact schema:
{
  "item_name": "Exact concise item title (e.g. '1972 Polaroid SX-70 Land Camera Chrome')",
  "maker_brand": "Brand, manufacturer, or maker (or 'Unmarked / Unknown')",
  "era": "Estimated decade or year (e.g. '1970s', 'Mid-Century ~1965')",
  "category": "One of: Vintage Electronics, Ceramics & Glass, Watches & Jewelry, Streetwear & Sneakers, Toys & Collectibles, Kitchenware, Books & Media, Art & Decor, Other",
  "condition_notes": "Short visual condition assessment from the photo",
  "resale_low_usd": 45,
  "resale_high_usd": 120,
  "avg_sold_usd": 82,
  "suggested_max_buy_usd": 25,
  "flip_score": 84,
  "verdict": "INSTANT BUY | SOLID FLIP | PASS",
  "demand_speed": "Fast (1-7 days) | Medium (1-3 weeks) | Slow (1+ month)",
  "ebay_search_query": "Best concise eBay sold-listings search query for exact comps",
  "authenticity_checks": [
    "Specific physical check #1 to verify before buying",
    "Specific physical check #2 (stamp, serial, material, or damage check)",
    "Specific physical check #3 that separates $20 from $200 versions"
  ],
  "listing_title": "SEO-optimized 70-char eBay/Poshmark listing title",
  "why_it_sells": "1-2 punchy sentences explaining collector demand and why this flips well (or why to pass)."
}
Rules:
- Be honest and conservative on realistic SOLD prices (not inflated unsold asking prices).
- If the image is blurry or not a resellable item, still return valid JSON with verdict 'PASS' and flip_score <= 25 explaining what's needed for a better scan.
- All price fields must be positive numbers (integers). flip_score must be 0..100."""


def _load_env_key(name: str) -> str:
    val = os.environ.get(name, "").strip()
    if val:
        return val
    env_p = ROOT / ".env"
    if env_p.exists():
        for line in env_p.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if line.startswith(f"{name}="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def get_available_providers() -> dict[str, bool]:
    return {
        "gemini": bool(_load_env_key("GEMINI_API_KEY")),
        "openai": bool(_load_env_key("OPENAI_API_KEY")),
    }


def _extract_json(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except Exception:
        m = re.search(r"\{[\s\S]*\}", cleaned)
        if m:
            return json.loads(m.group(0))
        raise ValueError(f"Model did not return valid JSON: {cleaned[:240]}")


def _normalize_appraisal(data: dict[str, Any], provider: str) -> dict[str, Any]:
    low = max(1, int(float(data.get("resale_low_usd") or 15)))
    high = max(low + 5, int(float(data.get("resale_high_usd") or low * 2)))
    avg = int(float(data.get("avg_sold_usd") or round((low + high) / 2)))
    score = max(0, min(100, int(float(data.get("flip_score") or 60))))
    verdict = str(data.get("verdict") or ("INSTANT BUY" if score >= 78 else ("SOLID FLIP" if score >= 52 else "PASS"))).upper()
    if "INSTANT" in verdict:
        verdict = "INSTANT BUY"
    elif "SOLID" in verdict:
        verdict = "SOLID FLIP"
    else:
        verdict = "PASS"

    checks = data.get("authenticity_checks")
    if not isinstance(checks, list) or not checks:
        checks = [
            "Inspect maker marks, stamps, or serial numbers on the base/interior.",
            "Check for hairline cracks, repairs, or missing original parts.",
            "Verify recent eBay Sold comps before checking out.",
        ]

    return {
        "item_name": str(data.get("item_name") or "Unidentified Vintage Item"),
        "maker_brand": str(data.get("maker_brand") or "Unknown Maker"),
        "era": str(data.get("era") or "Vintage"),
        "category": str(data.get("category") or "Collectibles"),
        "condition_notes": str(data.get("condition_notes") or "Visual inspection recommended in person."),
        "resale_low_usd": low,
        "resale_high_usd": high,
        "avg_sold_usd": avg,
        "suggested_max_buy_usd": max(1, int(float(data.get("suggested_max_buy_usd") or round(avg * 0.35)))),
        "flip_score": score,
        "verdict": verdict,
        "demand_speed": str(data.get("demand_speed") or "Medium (1-3 weeks)"),
        "ebay_search_query": str(data.get("ebay_search_query") or data.get("item_name") or "vintage collectible"),
        "authenticity_checks": [str(x) for x in checks[:4]],
        "listing_title": str(data.get("listing_title") or data.get("item_name") or "Vintage Find"),
        "why_it_sells": str(data.get("why_it_sells") or "Strong collector demand on secondary marketplaces."),
        "provider": provider,
    }


def _scan_gemini(img_b64: str, mime: str, api_key: str) -> dict[str, Any]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": APPRAISAL_PROMPT},
                    {"inline_data": {"mime_type": mime, "data": img_b64}},
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.2,
            "responseMimeType": "application/json",
        },
    }
    r = requests.post(url, json=payload, timeout=35)
    if r.status_code != 200:
        raise RuntimeError(f"Gemini API error ({r.status_code}): {r.text[:300]}")
    body = r.json()
    text = body["candidates"][0]["content"]["parts"][0]["text"]
    return _normalize_appraisal(_extract_json(text), "gemini-2.5-flash")


def _scan_openai(img_b64: str, mime: str, api_key: str) -> dict[str, Any]:
    url = "https://api.openai.com/v1/chat/completions"
    payload = {
        "model": "gpt-4o-mini",
        "temperature": 0.2,
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": APPRAISAL_PROMPT},
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{img_b64}", "detail": "high"}},
                ],
            }
        ],
    }
    r = requests.post(
        url,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json=payload,
        timeout=35,
    )
    if r.status_code != 200:
        raise RuntimeError(f"OpenAI API error ({r.status_code}): {r.text[:300]}")
    body = r.json()
    text = body["choices"][0]["message"]["content"]
    return _normalize_appraisal(_extract_json(text), "gpt-4o-mini")


def appraise_image_data_url(
    image_data_url: str,
    *,
    gemini_key: str | None = None,
    openai_key: str | None = None,
) -> dict[str, Any]:
    """Run live Vision AI appraisal on a base64 data URL using Gemini or OpenAI."""
    m = re.match(r"^data:(image/[a-zA-Z0-9.+-]+);base64,(.+)$", image_data_url.strip(), re.DOTALL)
    if m:
        mime, b64 = m.group(1), m.group(2)
    else:
        mime, b64 = "image/jpeg", image_data_url.strip()

    # Validate base64
    base64.b64decode(b64[:256] + "===", validate=False)

    g_key = (gemini_key or "").strip() or _load_env_key("GEMINI_API_KEY")
    o_key = (openai_key or "").strip() or _load_env_key("OPENAI_API_KEY")

    if g_key:
        return _scan_gemini(b64, mime, g_key)
    if o_key:
        return _scan_openai(b64, mime, o_key)
    raise RuntimeError(
        "No Vision AI key configured yet. Add GEMINI_API_KEY (free at aistudio.google.com/apikey) or OPENAI_API_KEY in Settings or .env."
    )
