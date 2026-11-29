"""Unit tests for DPAPI API key storage, legacy migration, provider isolation, and secret masking."""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

from lecture_pipeline import config, llm_postprocessor, settings_store


class TestKeySecurity(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="lt_keysec_")
        self.tmp_dir = Path(self._tmp.name)
        self.settings_path = self.tmp_dir / config.CONFIG_FILENAME
        self.keys_path = self.tmp_dir / config.API_KEYS_FILENAME
        self._env_backup = {
            k: os.environ.get(k)
            for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY")
        }
        for k in self._env_backup:
            os.environ.pop(k, None)

    def tearDown(self) -> None:
        for k, v in self._env_backup.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self._tmp.cleanup()

    def test_dpapi_roundtrip_and_no_plaintext_on_disk(self) -> None:
        secret = "AIzaSyTestSecretKeyForDpapiRoundtrip123456"
        blob = settings_store.dpapi_encrypt(secret.encode("utf-8"))
        if sys.platform == "win32":
            self.assertTrue(blob.startswith(b"ZTD1"))
        self.assertNotIn(secret.encode("utf-8"), blob)
        decrypted = settings_store.dpapi_decrypt(blob).decode("utf-8")
        self.assertEqual(decrypted, secret)

    def test_per_provider_isolation(self) -> None:
        settings = {"llm_provider": list(config.LLM_PROVIDERS.keys())[1]}  # Gemini label
        gem_key = "AIzaSyGeminiKeyIsolationTest1234567890"
        groq_key = "gsk_GroqKeyIsolationTest1234567890"
        or_key = "sk-or-v1-OpenRouterKeyIsolation1234567890"

        settings_store.set_api_key(settings, "gemini", gem_key, keys_path=self.keys_path)
        settings_store.set_api_key(settings, "groq", groq_key, keys_path=self.keys_path)
        settings_store.set_api_key(settings, "openrouter", or_key, keys_path=self.keys_path)

        # Ensure raw vault file does not contain plaintext keys
        raw_vault = self.keys_path.read_bytes()
        for k in (gem_key, groq_key, or_key):
            self.assertNotIn(k.encode("utf-8"), raw_vault)

        # Each provider reads back its own key
        self.assertEqual(settings_store.get_api_key(settings, "gemini", keys_path=self.keys_path), gem_key)
        self.assertEqual(settings_store.get_api_key(settings, "groq", keys_path=self.keys_path), groq_key)
        self.assertEqual(settings_store.get_api_key(settings, "openrouter", keys_path=self.keys_path), or_key)
        # Empty provider falls back to settings["llm_provider"] (Gemini)
        self.assertEqual(settings_store.get_api_key(settings, "", keys_path=self.keys_path), gem_key)

        # Clearing one provider must not affect the others
        settings_store.clear_api_key(settings, "groq", keys_path=self.keys_path)
        self.assertEqual(settings_store.get_api_key(settings, "groq", keys_path=self.keys_path), "")
        self.assertEqual(settings_store.get_api_key(settings, "gemini", keys_path=self.keys_path), gem_key)
        self.assertEqual(settings_store.get_api_key(settings, "openrouter", keys_path=self.keys_path), or_key)

    def test_legacy_plaintext_migration_and_json_scrubbing(self) -> None:
        groq_label = next(k for k, v in config.LLM_PROVIDERS.items() if v.get("code") == "groq")
        legacy_secret = "gsk_LegacyPlaintextKeyToMigrate1234567890"
        self.settings_path.write_text(
            json.dumps(
                {
                    "llm_provider": groq_label,
                    "llm_api_key": legacy_secret,
                    "same_folder": True,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        loaded = settings_store.load_settings(path=self.settings_path)
        self.assertNotIn("llm_api_key", loaded)
        self.assertTrue(loaded.get("same_folder"))

        # JSON on disk must no longer contain the plaintext key
        json_text = self.settings_path.read_text(encoding="utf-8")
        self.assertNotIn("llm_api_key", json_text)
        self.assertNotIn(legacy_secret, json_text)

        # Migrated key must be readable from the DPAPI vault under Groq
        self.assertTrue(self.keys_path.exists())
        self.assertEqual(
            settings_store.get_api_key(loaded, "groq", keys_path=self.keys_path),
            legacy_secret,
        )

        # save_settings must also refuse to persist any accidental llm_api_key
        loaded["llm_api_key"] = "AIzaSyShouldNeverBeWrittenToJson1234567890"
        settings_store.save_settings(loaded, path=self.settings_path)
        self.assertNotIn("llm_api_key", self.settings_path.read_text(encoding="utf-8"))

    def test_priority_and_status_helpers(self) -> None:
        settings: dict = {}
        # 1. Nothing configured
        st_none = settings_store.get_api_key_status(settings, "gemini", keys_path=self.keys_path)
        self.assertEqual(st_none["source"], "none")
        self.assertFalse(settings_store.has_env_api_key("gemini"))

        # 2. Fallback GOOGLE_API_KEY env var
        os.environ["GOOGLE_API_KEY"] = "AIzaSyGoogleFallbackEnvKey1234567890"
        self.assertTrue(settings_store.has_env_api_key("gemini"))
        st_env = settings_store.get_api_key_status(settings, "gemini", keys_path=self.keys_path)
        self.assertEqual(st_env["source"], "env")
        self.assertEqual(st_env["env_var"], "GOOGLE_API_KEY")
        self.assertNotIn("AIzaSy", st_env["label"])

        # 3. Stored DPAPI key takes priority over env var
        settings_store.set_api_key(settings, "gemini", "AIzaSyStoredPriorityKey1234567890", keys_path=self.keys_path)
        st_stored = settings_store.get_api_key_status(settings, "gemini", keys_path=self.keys_path)
        self.assertEqual(st_stored["source"], "stored")
        self.assertTrue(st_stored["has_stored"])
        self.assertTrue(st_stored["has_env"])
        self.assertNotIn("AIzaSy", st_stored["label"])

    def test_mask_secret_and_gemini_header_no_url_leak(self) -> None:
        gem_key = "AIzaSySuperSecretGeminiKey1234567890"
        groq_key = "gsk_SuperSecretGroqKey1234567890"

        raw_msg = (
            f"GET https://example.com/v1beta/models?key={gem_key}&alt=json "
            f"Authorization: Bearer {groq_key} x-goog-api-key: {gem_key}"
        )
        masked = settings_store.mask_secret(raw_msg, (gem_key, groq_key))
        self.assertNotIn(gem_key, masked)
        self.assertNotIn(groq_key, masked)
        self.assertIn("?key=***", masked)

        # Verify _call_gemini_api puts the key in x-goog-api-key header, NOT in URL
        captured: dict = {}

        def fake_post(url: str, payload: dict, headers: dict, **kwargs: object) -> dict:
            captured["url"] = url
            captured["headers"] = dict(headers)
            return {"candidates": [{"content": {"parts": [{"text": '{"items": []}'}]}}]}

        with mock.patch.object(llm_postprocessor, "_http_post_json", side_effect=fake_post):
            llm_postprocessor._call_gemini_api(
                api_key=gem_key,
                model="gemini-3.5-flash",
                system_prompt="sys",
                user_prompt="usr",
            )
        self.assertNotIn("?key=", captured["url"])
        self.assertNotIn(gem_key, captured["url"])
        self.assertEqual(captured["headers"].get("x-goog-api-key"), gem_key)

    def test_http_error_sanitizes_leaked_key_and_live_validation(self) -> None:
        gem_key = "AIzaSyLeakedInServerErrorBody1234567890"
        err_body = f'{{"error": {{"message": "API key not valid: {gem_key}"}}}}'.encode("utf-8")
        http_err = urllib.error.HTTPError(
            url=f"https://generativelanguage.googleapis.com/v1beta/models?key={gem_key}",
            code=400,
            msg="Bad Request",
            hdrs=None,  # type: ignore[arg-type]
            fp=io.BytesIO(err_body),
        )

        with mock.patch("urllib.request.urlopen", side_effect=http_err):
            ok, msg = llm_postprocessor.validate_api_key_live("gemini", gem_key)
        self.assertFalse(ok)
        self.assertNotIn(gem_key, msg)

        # Successful Gemini live validation
        class _FakeResp:
            def __enter__(self) -> "_FakeResp":
                return self

            def __exit__(self, *args: object) -> None:
                return None

            def read(self) -> bytes:
                return json.dumps({"models": [{"name": "models/gemini-3.5-flash"}]}).encode("utf-8")

        with mock.patch("urllib.request.urlopen", return_value=_FakeResp()):
            ok2, msg2 = llm_postprocessor.validate_api_key_live("gemini", gem_key)
        self.assertTrue(ok2)
        self.assertIn("Valid Gemini key", msg2)
        self.assertNotIn(gem_key, msg2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
