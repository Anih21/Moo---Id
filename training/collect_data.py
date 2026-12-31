"""
MooID — Automated Indian Breed Data & Image Collector
Collects breed descriptions from Wikipedia and cattle/buffalo photos from Wikimedia Commons
and Bing Image Search for all 26 Indian MooID breeds, with perceptual deduplication
and optional Gemini Vision verification.

Usage:
  python training/collect_data.py --limit 35
  python training/collect_data.py --limit 40 --gemini-verify
"""

import argparse
import atexit
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
import os
import re
import ssl
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import urlparse

import certifi
import requests
from PIL import Image

WIKI_API = "https://en.wikipedia.org/w/api.php"
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
BING_IMAGES_URL = "https://www.bing.com/images/async"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
}


def create_session() -> requests.Session:
    """Create a requests Session that also trusts Windows OS root/CA certificates."""
    session = requests.Session()
    session.headers.update(HEADERS)
    if os.name == "nt" and hasattr(ssl, "enum_certificates"):
        pem_chunks = [Path(certifi.where()).read_bytes()]
        for store in ("ROOT", "CA"):
            for cert_bytes, encoding, _ in ssl.enum_certificates(store):
                if encoding == "x509_asn":
                    pem_chunks.append(ssl.DER_cert_to_PEM_cert(cert_bytes).encode("ascii"))
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pem")
        tmp.write(b"\n".join(pem_chunks))
        tmp.close()
        atexit.register(lambda p=tmp.name: Path(p).unlink(missing_ok=True))
        session.verify = tmp.name
    return session


SESSION = create_session()

# Exact 26 Indian breeds matching frontend/index.html (order preserved for class indices)
BREEDS: List[Dict[str, object]] = [
    {"name": "Gir", "species": "Cattle", "queries": ["Gir cow India", "Gir cattle Gujarat", "Gir bull India"], "wiki": "Gir_cattle"},
    {"name": "Sahiwal", "species": "Cattle", "queries": ["Sahiwal cow India", "Sahiwal cattle Punjab", "Sahiwal bull"], "wiki": "Sahiwal_cattle"},
    {"name": "Murrah Buffalo", "species": "Buffalo", "queries": ["Murrah buffalo India", "Murrah water buffalo Haryana", "Murrah buffalo bull"], "wiki": "Murrah_buffalo"},
    {"name": "Tharparkar", "species": "Cattle", "queries": ["Tharparkar cow India", "Tharparkar cattle Rajasthan", "Tharparkar bull"], "wiki": "Tharparkar_cattle"},
    {"name": "Kankrej", "species": "Cattle", "queries": ["Kankrej cattle Gujarat", "Kankrej cow lyre horns", "Kankrej bull India", "Guzerat cattle bull"], "wiki": "Kankrej_cattle"},
    {"name": "Ongole", "species": "Cattle", "queries": ["Ongole cattle India", "Ongole bull Andhra Pradesh", "Ongole cow"], "wiki": "Ongole_cattle"},
    {"name": "Hariana", "species": "Cattle", "queries": ["Hariana cow cattle India", "Hariana bull Haryana", "Hariana cattle"], "wiki": "Hariana_cattle"},
    {"name": "Rathi", "species": "Cattle", "queries": ["Rathi cow Rajasthan", "Rathi cattle India", "Rathi breed cow"], "wiki": "Rathi_cattle"},
    {"name": "Deoni", "species": "Cattle", "queries": ["Deoni cattle Maharashtra", "Deoni cow India", "Deoni bull"], "wiki": "Deoni_cattle"},
    {"name": "Hallikar", "species": "Cattle", "queries": ["Hallikar cattle Karnataka", "Hallikar bull India", "Hallikar cow"], "wiki": "Hallikar"},
    {"name": "Punganur", "species": "Cattle", "queries": ["Punganur dwarf cow", "Punganur cattle Andhra Pradesh", "Punganur bull"], "wiki": "Punganur_cattle"},
    {"name": "Red Kandhari", "species": "Cattle", "queries": ["Red Kandhari cattle", "Red Kandhari cow Maharashtra", "Red Kandhari bull"], "wiki": "Red_Kandhari"},
    {"name": "Nimari", "species": "Cattle", "queries": ["Nimari cattle Madhya Pradesh", "Nimari cow India", "Nimari bull"], "wiki": "Nimari_cattle"},
    {"name": "Red Sindhi", "species": "Cattle", "queries": ["Red Sindhi cow India", "Red Sindhi cattle", "Red Sindhi bull"], "wiki": "Red_Sindhi"},
    {"name": "Khillari", "species": "Cattle", "queries": ["Khillari cattle Maharashtra", "Khillari bull Satara Sangli", "Khillar cow Solapur Kolhapur", "Khillar bail Maharashtra", "Khillari breed horns ICAR"], "wiki": "Khillari_cattle"},
    {"name": "Kangayam", "species": "Cattle", "queries": ["Kangayam bull Tamil Nadu", "Kangayam cattle India", "Kangayam cow"], "wiki": "Kangayam_cattle"},
    {"name": "Amritmahal", "species": "Cattle", "queries": ["Amritmahal cattle Karnataka", "Amritmahal bull", "Amrit Mahal cow"], "wiki": "Amrit_Mahal"},
    {"name": "Vechur", "species": "Cattle", "queries": ["Vechur cow Kerala", "Vechur cattle India", "Vechur dwarf cow"], "wiki": "Vechur_cattle"},
    {"name": "Malnad Gidda", "species": "Cattle", "queries": ["Malnad Gidda cow Karnataka", "Malnad Gidda cattle", "Malnad Gidda bull"], "wiki": "Malnad_Gidda"},
    {"name": "Pulikulam", "species": "Cattle", "queries": ["Pulikulam bull Tamil Nadu", "Pulikulam cattle India", "Pulikulam cow"], "wiki": "Pulikulam"},
    {"name": "Dangi", "species": "Cattle", "queries": ["Dangi cattle Maharashtra", "Dangi cow Gujarat", "Dangi bull India"], "wiki": "Dangi_cattle"},
    {"name": "Jaffarabadi Buffalo", "species": "Buffalo", "queries": ["Jaffarabadi buffalo Gujarat", "Jafarabadi buffalo India", "Jaffarabadi buffalo bull"], "wiki": "Jafarabadi_buffalo"},
    {"name": "Surti Buffalo", "species": "Buffalo", "queries": ["Surti buffalo Gujarat", "Surti buffalo India", "Surti water buffalo"], "wiki": "Surti_buffalo"},
    {"name": "Mehsana Buffalo", "species": "Buffalo", "queries": ["Mehsana buffalo Gujarat", "Mehsana buffalo India", "Mehsana dairy buffalo"], "wiki": "Mehsana_buffalo"},
    {"name": "Bhadawari Buffalo", "species": "Buffalo", "queries": ["Bhadawari buffalo India", "Bhadawari buffalo Uttar Pradesh", "Bhadawari water buffalo"], "wiki": "Bhadawari"},
    {"name": "Nili-Ravi Buffalo", "species": "Buffalo", "queries": ["Nili Ravi buffalo Punjab", "Nili-Ravi buffalo India", "Nili Ravi water buffalo"], "wiki": "Nili-Ravi"},
]

BAD_TITLE_KEYWORDS = (
    "map", "logo", "flag", "diagram", "coat_of_arms", "stamp", "chart",
    "icon", "distribution", "milk_yield", "skeleton", "skull", "tractor",
    "cheese", "butter", "meat", "steak", "lion", "tiger", "leopard",
    "cartoon", "clipart", "vector", "infographic", "poster", "youtube",
    "slide", "pdf", "table", "graph"
)

BLOCKED_DOMAINS = (
    "shutterstock.com", "alamy.com", "istockphoto.com", "123rf.com",
    "depositphotos.com", "dreamstime.com", "gettyimages.com", "vecteezy.com",
    "freepik.com", "stock.adobe.com", "bigstockphoto.com", "canstockphoto.com",
    "pinterest.", "fbsbx.com", "ytimg.com"
)

# Negative keywords prevent cross-breed contamination on visually similar draught Zebu breeds
NEGATIVE_KEYWORDS: Dict[str, tuple] = {
    "Khillari": ("kankrej", "guzerat", "ongole", "nelore", "hallikar", "amritmahal", "kangayam", "gir", "sahiwal", "jersey", "holstein"),
    "Kankrej": ("khillari", "khillar", "khilari", "hallikar", "amritmahal", "kangayam", "ongole", "gir", "sahiwal"),
    "Hallikar": ("khillari", "khillar", "kankrej", "guzerat", "amritmahal", "kangayam", "ongole"),
    "Amritmahal": ("khillari", "khillar", "kankrej", "hallikar", "kangayam", "ongole"),
    "Kangayam": ("khillari", "khillar", "kankrej", "hallikar", "amritmahal", "ongole"),
    "Ongole": ("khillari", "khillar", "kankrej", "guzerat", "hallikar", "amritmahal"),
}


def is_contaminated(breed_name: str, text: str) -> bool:
    t = text.lower()
    return any(neg in t for neg in NEGATIVE_KEYWORDS.get(breed_name, ()))


def compute_laplacian_var(img: Image.Image) -> float:
    """Quick scale-normalized sharpness check (rejects severely blurry training photos)."""
    import numpy as np
    g = np.asarray(img.convert("L").resize((256, 256), Image.Resampling.BILINEAR), dtype=np.float32)
    lap = -4 * g[1:-1, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] + g[:-2, 1:-1] + g[2:, 1:-1]
    return float(lap.var())


def compute_dhash(img: Image.Image, hash_size: int = 8) -> int:
    """Compute a 64-bit difference hash for near-duplicate detection."""
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = gray.tobytes()
    bits = 0
    for row in range(hash_size):
        offset = row * (hash_size + 1)
        for col in range(hash_size):
            bits = (bits << 1) | (1 if pixels[offset + col] > pixels[offset + col + 1] else 0)
    return bits


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def fetch_wiki_summary(page_title: str) -> Dict[str, str]:
    """Fetch plain-text breed summary and URL from Wikipedia with 429 backoff."""
    params = {
        "action": "query",
        "prop": "extracts|info",
        "inprop": "url",
        "exintro": False,
        "explaintext": True,
        "exchars": 2400,
        "titles": page_title.replace("_", " "),
        "redirects": 1,
        "format": "json",
    }
    for attempt in range(5):
        try:
            resp = SESSION.get(WIKI_API, params=params, timeout=15)
            if resp.status_code == 429:
                wait_s = int(resp.headers.get("Retry-After", 4 * (attempt + 1)))
                time.sleep(min(wait_s, 20))
                continue
            resp.raise_for_status()
            pages = resp.json().get("query", {}).get("pages", {})
            for page in pages.values():
                if "missing" not in page:
                    return {
                        "wiki_title": page.get("title", ""),
                        "wiki_url": page.get("fullurl", ""),
                        "summary": page.get("extract", "").strip(),
                    }
            return {"wiki_title": page_title, "wiki_url": "", "summary": ""}
        except Exception as exc:
            if attempt == 4:
                print(f"  [warn] Wikipedia lookup failed for {page_title}: {exc}")
            time.sleep(2 * (attempt + 1))
    return {"wiki_title": page_title, "wiki_url": "", "summary": ""}


def search_commons_images(query: str, limit: int = 25) -> List[Dict[str, object]]:
    """Search Wikimedia Commons File namespace for breed photos."""
    params = {
        "action": "query",
        "generator": "search",
        "gsrsearch": f"{query} filetype:bitmap",
        "gsrnamespace": 6,
        "gsrlimit": min(limit, 40),
        "prop": "imageinfo",
        "iiprop": "url|size|mime",
        "iiurlwidth": 640,
        "format": "json",
    }
    try:
        resp = SESSION.get(COMMONS_API, params=params, timeout=20)
        if resp.status_code == 429:
            time.sleep(3)
            return []
        resp.raise_for_status()
        pages = resp.json().get("query", {}).get("pages", {})
    except Exception as exc:
        print(f"  [warn] Commons search failed for '{query}': {exc}")
        return []

    results = []
    for page in pages.values():
        title = page.get("title", "")
        lower_title = title.lower()
        if any(bad in lower_title for bad in BAD_TITLE_KEYWORDS):
            continue
        infos = page.get("imageinfo", [])
        if not infos:
            continue
        info = infos[0]
        if info.get("mime", "") not in ("image/jpeg", "image/png", "image/webp"):
            continue
        width, height = info.get("width", 0), info.get("height", 0)
        if width < 224 or height < 224:
            continue
        url = info.get("thumburl") or info.get("url")
        if url:
            results.append({"title": title, "url": url, "source": "commons"})
    return results


def search_bing_images(query: str, count: int = 45) -> List[Dict[str, object]]:
    """Search public Bing image results for clean livestock photos."""
    results = []
    try:
        resp = SESSION.get(
            BING_IMAGES_URL,
            params={"q": query, "first": 0, "count": count, "adlt": "strict"},
            timeout=15,
        )
        if resp.status_code != 200:
            return []
        urls = re.findall(r'murl&quot;:&quot;(https?://[^&]+?)&quot;', resp.text)
        for url in urls:
            lower = url.lower()
            host = urlparse(lower).netloc
            if any(dom in host for dom in BLOCKED_DOMAINS):
                continue
            if any(bad in lower for bad in BAD_TITLE_KEYWORDS):
                continue
            results.append({"title": query, "url": url, "source": "bing"})
    except Exception as exc:
        print(f"  [warn] Bing search failed for '{query}': {exc}")
    return results


def fetch_image_bytes(url: str) -> Optional[bytes]:
    """Download raw image bytes with short timeout for concurrent fetching."""
    try:
        resp = SESSION.get(url, timeout=8)
        if resp.status_code != 200 or len(resp.content) < 8000:
            return None
        return resp.content
    except Exception:
        return None


def validate_and_save(
    raw: bytes,
    dest_dir: Path,
    seen_hashes: set,
    seen_dhashes: List[int],
    index: int,
) -> Optional[Path]:
    """Validate resolution/aspect/decoding, deduplicate, and save as JPEG."""
    try:
        digest = hashlib.sha256(raw).hexdigest()
        if digest in seen_hashes:
            return None

        img = Image.open(io.BytesIO(raw)).convert("RGB")
        if img.width < 224 or img.height < 224:
            return None
        aspect = max(img.width / img.height, img.height / img.width)
        if aspect > 2.6:
            return None
        if compute_laplacian_var(img) < 28.0:
            return None

        dh = compute_dhash(img)
        if any(hamming_distance(dh, prev) <= 4 for prev in seen_dhashes):
            return None

        seen_hashes.add(digest)
        seen_dhashes.append(dh)
        out_path = dest_dir / f"img_{index:03d}.jpg"
        img.save(out_path, format="JPEG", quality=90)
        return out_path
    except Exception:
        return None


def verify_with_gemini(image_path: Path, expected_breed: str, api_key: str) -> Dict[str, object]:
    """Use Gemini 2.5 Flash to verify whether an image matches the expected cattle/buffalo breed."""
    import base64

    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
    prompt = (
        f"Look at this photo. Does it clearly show a real live cow, bull, or buffalo of the "
        f"'{expected_breed}' breed (not a drawing, map, text slide, or unrelated scene)? "
        f"Return JSON only: {{\"is_valid_cattle\": boolean, \"matches_breed\": boolean, "
        f"\"view\": \"front\"|\"back\"|\"left\"|\"right\"|\"other\", \"notes\": string}}"
    )
    payload = {
        "contents": [{"role": "user", "parts": [
            {"text": prompt},
            {"inlineData": {"mimeType": "image/jpeg", "data": b64}}
        ]}],
        "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
    }
    resp = SESSION.post(url, json=payload, timeout=30)
    resp.raise_for_status()
    text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
    return json.loads(text)


def sanitize_folder(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_")


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect MooID Indian breed dataset and study notes.")
    parser.add_argument("--limit", type=int, default=120, help="Max images to save per breed")
    parser.add_argument("--out", type=str, default="training", help="Output base directory")
    parser.add_argument("--gemini-verify", action="store_true", help="Verify images using GEMINI_API_KEY")
    parser.add_argument("--skip-images", action="store_true", help="Only update Wikipedia study data from existing images")
    args = parser.parse_args()

    out_dir = Path(args.out)
    dataset_dir = out_dir / "dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    study_path = out_dir / "breed_study.json"

    existing_study = {}
    if study_path.exists():
        try:
            for rec in json.loads(study_path.read_text(encoding="utf-8")):
                if rec.get("wiki_summary"):
                    existing_study[rec["breed"]] = rec
        except Exception:
            pass

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if args.gemini_verify and not api_key:
        print("[warn] --gemini-verify set, but GEMINI_API_KEY env var is empty. Skipping Gemini filter.")
        args.gemini_verify = False

    study_records = []
    for idx, breed in enumerate(BREEDS, start=1):
        name = str(breed["name"])
        folder_name = sanitize_folder(name)
        breed_dir = dataset_dir / folder_name
        breed_dir.mkdir(parents=True, exist_ok=True)

        print(f"[{idx:02d}/{len(BREEDS)}] Studying & collecting: {name}")
        if name in existing_study:
            wiki_info = {
                "wiki_title": existing_study[name]["wiki_title"],
                "wiki_url": existing_study[name]["wiki_url"],
                "summary": existing_study[name]["wiki_summary"],
            }
        else:
            wiki_info = fetch_wiki_summary(str(breed["wiki"]))
            time.sleep(1.2)

        seen_hashes = set()
        seen_dhashes: List[int] = []
        existing_files = sorted(breed_dir.glob("img_*.jpg"))
        saved_files = []
        max_idx = 0
        for existing_path in existing_files:
            try:
                raw = existing_path.read_bytes()
                seen_hashes.add(hashlib.sha256(raw).hexdigest())
                with Image.open(io.BytesIO(raw)) as im:
                    seen_dhashes.append(compute_dhash(im))
                saved_files.append(existing_path.name)
                m = re.search(r"img_(\d+)\.jpg$", existing_path.name)
                if m:
                    max_idx = max(max_idx, int(m.group(1)))
            except Exception:
                pass

        if not args.skip_images and len(saved_files) < args.limit:
            candidates: List[Dict[str, object]] = []
            seen_urls = set()
            queries = list(breed["queries"])  # type: ignore[arg-type]

            # Search Wikimedia Commons first (highest label accuracy), then Bing for volume
            for q in queries[:3]:
                for item in search_commons_images(q, limit=35):
                    if is_contaminated(name, f"{item.get('title', '')} {item.get('url', '')}"):
                        continue
                    if item["url"] not in seen_urls:
                        seen_urls.add(item["url"])
                        candidates.append(item)
                time.sleep(0.2)

            for q in queries:
                for item in search_bing_images(q, count=55):
                    if is_contaminated(name, f"{item.get('title', '')} {item.get('url', '')}"):
                        continue
                    if item["url"] not in seen_urls:
                        seen_urls.add(item["url"])
                        candidates.append(item)
                time.sleep(0.2)

            counter = max_idx + 1
            needed = args.limit - len(saved_files)
            urls = [str(item["url"]) for item in candidates[: max(needed * 3, 45)]]
            with ThreadPoolExecutor(max_workers=10) as pool:
                futures = [pool.submit(fetch_image_bytes, u) for u in urls]
                for fut in as_completed(futures):
                    if len(saved_files) >= args.limit:
                        break
                    raw = fut.result()
                    if not raw:
                        continue
                    saved = validate_and_save(raw, breed_dir, seen_hashes, seen_dhashes, counter)
                    if not saved:
                        continue
                    counter += 1

                    if args.gemini_verify:
                        try:
                            verdict = verify_with_gemini(saved, name, api_key)
                            if not (verdict.get("is_valid_cattle") and verdict.get("matches_breed")):
                                saved.unlink(missing_ok=True)
                                continue
                        except Exception as exc:
                            print(f"  [warn] Gemini check skipped for {saved.name}: {exc}")
                        time.sleep(0.3)

                    saved_files.append(saved.name)

        print(f"  -> {len(saved_files)} images ready in {breed_dir}")
        study_records.append({
            "class_index": idx - 1,
            "breed": name,
            "species": breed["species"],
            "folder": folder_name,
            "images_collected": len(saved_files),
            "wiki_title": wiki_info["wiki_title"],
            "wiki_url": wiki_info["wiki_url"],
            "wiki_summary": wiki_info["summary"],
        })

    study_path.write_text(json.dumps(study_records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDone! Breed study saved to {study_path}")


if __name__ == "__main__":
    main()
