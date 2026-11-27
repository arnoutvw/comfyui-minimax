#!/usr/bin/env python3
"""Offline tests for civitai_collection_ids.py (fixtures, no network).

Run: python3 tools/test_civitai_collection_ids.py
"""
import importlib.util
import json
import io
import os
import sys
import unittest
from contextlib import redirect_stdout
from tempfile import TemporaryDirectory
from unittest import mock

from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "civitai_collection_ids",
    Path(__file__).resolve().parent / "civitai_collection_ids.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def collection_items_fixture():
    return [
        {
            "id": 1, "name": "H3 Silver Turbo", "type": "LORA",
            "modelVersions": [
                {"id": 11, "baseModel": "MiniMax H3",
                 "files": [{"name": "h3.safetensors", "primary": True,
                            "sizeKB": 8000000,
                            "downloadUrl": "https://civitai.com/api/download/models/11"}]},
                {"id": 110, "baseModel": "MiniMax H3", "files": []},
            ],
        },
        {
            "id": 2, "name": "Klein Consistency", "type": "Checkpoint",
            "modelVersions": [
                {"id": 22, "baseModel": "Flux.2 Klein",
                 "files": [{"name": "klein.safetensors", "primary": True,
                            "sizeKB": 20000000,
                            "downloadUrl": "https://civitai.com/api/download/models/22"}]},
            ],
        },
        {
            "id": 3, "name": "SDXL Portrait LoRA", "type": "LORA",
            "modelVersions": [
                {"id": 33, "baseModel": "SDXL 1.0", "files": []},
            ],
        },
        {
            "id": 4, "name": "Wan Video LoRA", "type": "LORA",
            "modelVersions": [
                {"id": 44, "baseModel": "Wan Video", "files": []},
            ],
        },
    ]


def run_args(argv, items=None, pages=None):
    items = collection_items_fixture() if items is None else items

    def fake_fetch(collection_id, token, limit=100):
        return items

    if not any(a in argv for a in ("--token", "--download-to")):
        argv = ["--token", "test", *argv]
    with mock.patch.object(mod, "fetch_items", side_effect=fake_fetch), \
            redirect_stdout(io.StringIO()) as captured:
        code = mod.main(argv)
    return code, captured.getvalue()


class CollectionSelection(unittest.TestCase):
    def test_default_types_and_no_base_filter_takes_everything(self):
        code, out = run_args(["14817728", "--ids"])
        self.assertEqual(code, 0)
        self.assertIn("LORA: 11,33,44", out)
        self.assertIn("CHECKPOINT: 22", out)

    def test_base_substring_filter_is_case_insensitive(self):
        code, out = run_args(["14817728", "--ids", "--base", "MINIMAX,flux"])
        self.assertEqual(code, 0)
        self.assertNotIn("33", out.split("CHECKPOINT")[0])
        self.assertIn("11", out)
        self.assertIn("22", out)
        self.assertNotIn("44", out)

    def test_types_filter(self):
        code, out = run_args(["14817728", "--ids", "--types", "Checkpoint"])
        self.assertEqual(code, 0)
        self.assertIn("22", out)
        self.assertNotIn("11,", out)

    def test_uses_latest_version_id(self):
        code, out = run_args(["14817728", "--ids", "--base", "minimax"])
        self.assertIn("11", out)
        self.assertNotIn("110", out)

    def test_env_output_groups_lora_and_checkpoint(self):
        code, out = run_args(["14817728", "--env"])
        self.assertEqual(code, 0)
        self.assertIn("CIVITAI_LORAS=11,33,44", out)
        self.assertIn("CIVITAI_CHECKPOINTS=22", out)

    def test_missing_token_fails_without_network(self):
        code, out = run([])
        self.assertEqual(code, 2)


def run(argv, token=None):
    with mock.patch.dict(os.environ, {"CIVITAI_TOKEN": "" if token is None else token}):
        with redirect_stdout(io.StringIO()) as captured:
            code = mod.main(argv)
    return code, captured.getvalue()


class Downloads(unittest.TestCase):
    def test_download_skips_existing_floor_sized_file(self):
        with TemporaryDirectory() as tmp:
            dest = os.path.join(tmp, "h3.safetensors")
            with open(dest, "wb") as f:
                f.truncate(8000000 * 1024)  # >= 90% floor of the fixture file
            with mock.patch.object(mod, "fetch_items", return_value=collection_items_fixture()), \
                    mock.patch.object(mod, "api_get_json") as bad:
                code, out = run(["14817728", "--download-to", tmp, "--base", "minimax",
                             "--token", "tok"])
            self.assertEqual(code, 0)
            self.assertIn("skip", out)
            bad.assert_not_called()

    def test_download_appends_token_and_publishes_atomically(self):
        seen: list = []

        def fake_urlopen(request, timeout=120):
            seen.append(request.full_url)
            class Response:
                def read(self, amount):
                    return b""  # zero-length chunks: still publishes a 0-byte file

                def __enter__(self):
                    return self

                def __exit__(self, *a):
                    return False
            return Response()

        with TemporaryDirectory() as tmp, \
                mock.patch.object(mod, "fetch_items", return_value=collection_items_fixture()), \
                mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            code, out = run(["14817728", "--download-to", tmp, "--token", "tok"])
            self.assertEqual(code, 0)
            self.assertTrue(all("token=tok" in url for url in seen))
            self.assertTrue(any("api/download/models/11" in url for url in seen))
            self.assertTrue(os.path.isfile(os.path.join(tmp, "h3.safetensors")))
            self.assertFalse(os.path.exists(os.path.join(tmp, "h3.safetensors.partial")))


class FavoritesFallback(unittest.TestCase):
    def test_404_collection_falls_back_to_likes_with_paging(self):
        import urllib.error

        def raise_404(*a, **k):
            raise urllib.error.HTTPError(None, 404, "Not Found", {}, io.StringIO())

        pages = [
            {"items": collection_items_fixture()[:2],
             "metadata": {"nextPage": "https://civitai.com/api/v1/models?cursor=1"}},
            {"items": collection_items_fixture()[2:],
             "metadata": {}},
        ]
        with mock.patch.object(mod, "fetch_items", side_effect=raise_404), \
                mock.patch.object(mod, "api_get_json", side_effect=pages) as get, \
                redirect_stdout(io.StringIO()) as captured:
            code = mod.main(["14817728", "--token", "tok", "--ids"])
        self.assertEqual(code, 0)
        out = captured.getvalue()
        self.assertIn("liked models", out)
        self.assertIn("LORA: 11,33,44", out)
        self.assertIn("CHECKPOINT: 22", out)
        # second page carries the token and cursor
        self.assertIn("token=tok", get.call_args_list[1][0][0])
        self.assertIn("cursor=1", get.call_args_list[1][0][0])

    def test_liked_query_sets_favorites_and_repeated_types(self):
        seen: list = []

        def fake_get(url):
            seen.append(url)
            return {"items": [], "metadata": {}}

        with mock.patch.object(mod, "api_get_json", side_effect=fake_get):
            mod.fetch_liked_models("tok", ("LORA", "CHECKPOINT"))
        url = seen[0]
        self.assertIn("favorites=True", url)
        self.assertIn("types=LORA", url)
        self.assertIn("types=Checkpoint", url)  # exact-case enum


if __name__ == "__main__":
    unittest.main()
