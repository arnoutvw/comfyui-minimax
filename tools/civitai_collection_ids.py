#!/usr/bin/env python3
"""List or download your CivitAI collection models, filtered by type/base.

CivitAI hides private collections from anonymous requests, so a token is
required: pass --token or set CIVITAI_TOKEN / civitai_token.

Modes:
  (default)  print version IDs grouped by model type
  --env      print CIVITAI_LORAS=... / CIVITAI_CHECKPOINTS=... lines ready for
             the RunPod template env (the template downloads those IDs to
             models/loras and models/checkpoints on boot)
  --urls     print direct download URLs (token appended if given)
  --json     print the matched models as JSON
  --download-to DIR
             download each matched model's primary file into DIR, skipping
             files already present at >= 90% of the API-reported size

Filters:
  --types LORA,Checkpoint     comma-separated model types
  --base minimax,flux         comma-separated case-insensitive substrings
                              matched against modelVersions[].baseModel
  --all-types                 drop the type filter entirely

Examples:
  python3 tools/civitai_collection_ids.py 14817728 --env --base minimax
  python3 tools/civitai_collection_ids.py 14817728 --download-to ~/loras
  python3 tools/civitai_collection_ids.py 14817728 --url-only --types LORA
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.parse
import urllib.request

API = "https://civitai.com/api/v1"
DEFAULT_TYPES = ("LORA", "Checkpoint")
# The /models enum is exact-case ("Checkpoint"); users type "checkpoint".
ALLOWED_TYPES = (
    "Checkpoint", "TextualInversion", "Hypernetwork", "AestheticGradient",
    "LORA", "LoCon", "DoRA", "Controlnet", "Upscaler", "MotionModule", "VAE",
    "TextEncoder", "UNet", "CLIPVision", "Poses", "Wildcards", "Workflows",
    "ComfyWorkflows", "Detection", "VisionLanguage", "CLIP", "LLM", "Other",
)


def resolve_type(user_type: str):
    lowered = user_type.strip().lower()
    for allowed in ALLOWED_TYPES:
        if allowed.lower() == lowered:
            return allowed
    return None


class CivitaiError(RuntimeError):
    pass


def api_url(path: str, token: str, **params) -> str:
    params["token"] = token
    # doseq repeats list-valued params as one pair per item, matching the
    # server's one-type-per-`types=` requirement.
    return f"{API}/{path}?{urllib.parse.urlencode(params, doseq=True)}"


def api_get_json(url: str) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": "civitai-collection-ids/1"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def fetch_items(collection_id: int, token: str, limit: int = 100) -> list:
    """Page through a collection's items, following metadata.nextPage.

    CivitAI's public Collections API only ever exposes collection metadata —
    there is no member-listing route, and private collections 404 even with a
    valid token. When items cannot be read, callers fall back to
    fetch_liked_models, which returns the caller's bookmark/liked models
    (the same set the website's collection page shows for the default
    collection).
    """
    items: list = []
    url = api_url(f"collections/{collection_id}/items", token, limit=limit)
    while url:
        page = api_get_json(url)
        batch = page.get("items") or []
        items.extend(batch)
        next_url = (page.get("metadata") or {}).get("nextPage")
        if not next_url or not batch:
            break
        if "token=" not in next_url:
            separator = "&" if "?" in next_url else "?"
            next_url = f"{next_url}{separator}token={token}"
        url = next_url
    return items


def fetch_collection_meta(collection_id: int, token: str) -> dict:
    return api_get_json(api_url(f"collections/{collection_id}", token))


def fetch_liked_models(token: str, types: tuple, limit: int = 100) -> list:
    """Page /api/v1/models?favorites=true — the caller's liked models.

    The endpoint takes one model type per repeated `types=` query pair (a CSV
    value is a ZodError) and filters server-side with `baseModels=`; here we
    pass the type filter through and leave base-model matching to the same
    client-side substring filter the collection path uses.
    """
    models: list = []
    resolved = []
    for raw in types:
        canonical = resolve_type(raw)
        if canonical is None:
            print(f"warning: ignoring unknown model type {raw!r}", file=sys.stderr)
            continue
        resolved.append(canonical)
    url = api_url("models", token, favorites=True, limit=limit,
                  **{"types": resolved or []})
    while url:
        page = api_get_json(url)
        batch = page.get("items") or []
        models.extend(batch)
        next_url = (page.get("metadata") or {}).get("nextPage")
        if not next_url or not batch:
            break
        if "token=" not in next_url:
            separator = "&" if "?" in next_url else "?"
            next_url = f"{next_url}{separator}token={token}"
        url = next_url
    return models


def match_base(item: dict, base_filters: tuple) -> bool:
    if not base_filters:
        return True
    bases = set()
    for version in item.get("modelVersions") or []:
        base = (version.get("baseModel") or "").strip().lower()
        if base:
            bases.add(base)
    return any(any(f in base for base in bases) for f in base_filters)


def latest_version(item: dict) -> dict:
    versions = item.get("modelVersions") or []
    return versions[-1] if versions else {}


def choose(item: dict) -> dict:
    """The version a user installing today gets: CivitAI orders
    modelVersions newest-first, and the UI's Download uses index 0."""
    versions = item.get("modelVersions") or []
    return versions[0] if versions else {}


def primary_file(version: dict) -> dict:
    files = version.get("files") or []
    # Primary files carry primary=True; fall back to the first safetensors.
    for entry in files:
        if entry.get("primary"):
            return entry
    for entry in files:
        if entry.get("name", "").endswith(".safetensors"):
            return entry
    return files[0] if files else {}


def select(items: list, types: tuple, base_filters: tuple) -> list:
    matched = []
    for item in items:
        if not match_base(item, base_filters):
            continue
        if types and (item.get("type") or "").upper() not in types:
            continue
        version = choose(item)
        version_id = version.get("id")
        if version_id is None:
            continue
        file = primary_file(version)
        matched.append({
            "id": item.get("id"),
            "name": item.get("name") or item.get("model", {}).get("name"),
            "type": (item.get("type") or "?").upper(),
            "versionId": version_id,
            "baseModel": version.get("baseModel"),
            "file": file.get("name"),
            "sizeKB": file.get("sizeKB"),
            "downloadUrl": file.get("downloadUrl")
                or f"https://civitai.com/api/download/models/{version_id}",
        })
    return matched


def group_ids(matched: list) -> dict:
    grouped: dict = {}
    for entry in matched:
        grouped.setdefault(entry["type"], []).append(str(entry["versionId"]))
    return grouped


def print_env(matched: list) -> None:
    grouped = group_ids(matched)
    loras = grouped.get("LORA", [])
    checkpoints = grouped.get("CHECKPOINT", [])
    if loras:
        print(f"CIVITAI_LORAS={','.join(loras)}")
    if checkpoints:
        print(f"CIVITAI_CHECKPOINTS={','.join(checkpoints)}")


def load_collection_json(path: str) -> list:
    """Rows of a browser-dumped collection (trpc-go/model.getAll items).

    Playwright session dump; each row: {id, name, type, versionId, baseModel}.
    This is the only route CivitAI leaves for private collections: the
    public API carries no member listing, so the collection page's own
    /api/trpc-go/model.getAll response is scraped and saved as JSON.
    """
    with open(path, encoding="utf-8") as handle:
        rows = json.load(handle)
    items = []
    for row in rows:
        version_id = row.get("version_id") or row.get("versionId")
        if version_id is None:
            continue
        version_id = int(version_id)
        base = row.get("baseModel") or ""
        if not row.get("baseModels") and base:
            row = {**row, "baseModels": [base]}
        items.append({
            "id": row.get("id"),
            "name": row.get("name"),
            "type": (row.get("type") or "?").upper(),
            "baseModel": base,
            "baseModels": [base] if base else [],
            "version_file": None,
            "version_id": version_id,
            "downloadUrl": f"https://civitai.com/api/download/models/{version_id}",
        })
    return items


def select_rows(rows: list, types: tuple, base_filters: tuple) -> list:
    matched = []
    for row in rows:
        if types and (row.get("type") or "").upper() not in types:
            continue
        bases = {b.lower() for b in (row.get("baseModels") or [])}
        if row.get("baseModel"):
            bases.add(str(row["baseModel"]).lower())
        if base_filters and not any(any(f in b for b in bases) for f in base_filters):
            continue
        matched.append({
            "id": row.get("id"),
            "name": row.get("name"),
            "type": (row.get("type") or "?").upper(),
            "versionId": row["version_id"],
            "baseModel": row.get("baseModel"),
            "file": None,
            "sizeKB": None,
            "downloadUrl": row["downloadUrl"],
        })
    return matched


def filename_for_version(version_id: int, token: str) -> dict:
    """Primary file of a version via the public model-versions endpoint."""
    try:
        data = api_get_json(api_url(f"model-versions/{version_id}", token))
        return primary_file(data)
    except (urllib.error.HTTPError, urllib.error.URLError, ValueError):
        return {}


def download_to(matched: list, token: str, directory: str) -> None:
    os.makedirs(directory, exist_ok=True)
    for entry in matched:
        if entry.get("file"):
            name = entry["file"]
        else:
            file = filename_for_version(entry["versionId"], token)
            name = file.get("name")
            if not name:
                report = f"model-{entry['versionId']}.safetensors"
                print(f"warn: no filename for version {entry['versionId']}; using {report}",
                      file=sys.stderr)
                name = report
            if entry.get("sizeKB") is None:
                entry["sizeKB"] = file.get("sizeKB")
        name = re.sub(r"[^\w.\-]+", "_", name)
        dest = os.path.join(directory, name)
        size_kb = entry.get("sizeKB") or 0
        floor = int(size_kb * 1024 * 0.9)
        if os.path.isfile(dest) and os.path.getsize(dest) >= max(floor, 1024):
            print(f"skip {name}")
            continue
        url = entry["downloadUrl"]
        if "token=" not in url:
            url = f"{url}{'&' if '?' in url else '?'}token={token}"
        print(f"get  {name} ({size_kb // 1024} MB)")
        # civitai's edge 403s the default Python-urllib user agent; every
        # request carries the tool's own UA to get through.
        request = urllib.request.Request(url, headers={"User-Agent": "civitai-collection-ids/1"})
        try:
            with urllib.request.urlopen(request, timeout=120) as response, open(dest + ".partial", "wb") as out:
                while True:
                    chunk = response.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
        except urllib.error.HTTPError as error:
            if os.path.exists(dest + ".partial"):
                os.remove(dest + ".partial")
            note = ("gated (early access / region block / not in your account's "
                    "scopes)" if error.code in (403, 401) else "HTTP %s" % error.code)
            print(f"warn: {name} download failed: {note}", file=sys.stderr)
            continue
        got = os.path.getsize(dest + ".partial")
        if got < max(floor, 1024):
            os.remove(dest + ".partial")
            print(f"warn: {name} undersized ({got} bytes, floor {max(floor, 1024)}); discarded",
                  file=sys.stderr)
            continue
        os.replace(dest + ".partial", dest)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="List or download CivitAI collection models, "
                    "filterable by type and base model.")
    parser.add_argument("collection", nargs="?", type=int, default=14817728)
    parser.add_argument("--token", default=os.environ.get("CIVITAI_TOKEN")
                        or os.environ.get("civitai_token") or "")
    parser.add_argument("--types", default=",".join(DEFAULT_TYPES),
                        help="comma-separated model types, e.g. LORA,Checkpoint")
    parser.add_argument("--base", default="",
                        help="comma-separated base-model substrings, e.g. minimax,flux")
    parser.add_argument("--all-types", action="store_true",
                        help="no type filter")
    parser.add_argument("--collection-json", metavar="FILE",
                        help="browser-dumped collection rows (see module docstring); "
                             "when given, the API collection/likes fetch is skipped")
    parser.add_argument("--env", action="store_true",
                        help="print CIVITAI_LORAS / CIVITAI_CHECKPOINTS lines")
    parser.add_argument("--ids", action="store_true", help="(default) print version IDs")
    parser.add_argument("--url-only", action="store_true", help="print URLs only")
    parser.add_argument("--json", action="store_true", help="print matched models as JSON")
    parser.add_argument("--download-to", metavar="DIR")
    args = parser.parse_args(argv)

    if not args.token:
        print("CivitAI token required: --token or CIVITAI_TOKEN / civitai_token",
              file=sys.stderr)
        return 2

    types = tuple() if args.all_types else tuple(
        t.strip().upper() for t in args.types.split(",") if t.strip())
    base_filters = tuple(
        b.strip().lower() for b in args.base.split(",") if b.strip())

    if args.collection_json:
        matched = select_rows(load_collection_json(args.collection_json),
                              types, base_filters)
        source = f"collection dump {args.collection_json}"

        if args.download_to:
            download_to(matched, args.token, args.download_to)
            return 0
        if args.json:
            print(json.dumps({"source": source, "models": matched}, indent=2))
            return 0
        if args.env:
            print_env(matched)
            return 0
        if args.url_only:
            for entry in matched:
                print(entry["downloadUrl"] + (
                    "&token=" + args.token if "?" in entry["downloadUrl"]
                    else "?token=" + args.token))
            return 0
        grouped = group_ids(matched)
        for style, ids in sorted(grouped.items()):
            print(f"{style}: {','.join(ids)}")
        print(f"# {len(matched)} matched model(s) from {source}")
        return 0

    try:
        items = fetch_items(args.collection, args.token)
        source = f"collection {args.collection}"
    except urllib.error.HTTPError as error:
        # The public Collections API has no member-listing route at all, and
        # private collections 404 the metadata call even with a valid token:
        # fall back to the caller's liked models, which is where the
        # website's own collection view reads from.
        if error.code not in (401, 403, 404):
            print("CivitAI returned HTTP %s for collection %s" % (
                error.code, args.collection), file=sys.stderr)
            return 1
        print(f"# collection {args.collection} is not API-readable "
              f"(HTTP {error.code}); using your liked models instead",
              file=sys.stderr)
        items = fetch_liked_models(args.token, types)
        source = "liked models"

    matched = select(items, types, base_filters)

    if args.download_to:
        download_to(matched, args.token, args.download_to)
        return 0
    if args.json:
        print(json.dumps({"source": source, "models": matched}, indent=2))
        return 0
    if args.env:
        print_env(matched)
        return 0
    if args.url_only:
        for entry in matched:
            url = entry["downloadUrl"]
            print(url + ("&token=" + args.token if "?" in url else "?token=" + args.token))
        return 0

    grouped = group_ids(matched)
    for style, ids in sorted(grouped.items()):
        print(f"{style}: {','.join(ids)}")
    print(f"# {len(matched)} matched model(s) from {source}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
