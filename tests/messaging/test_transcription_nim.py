"""Tests for NVIDIA NIM voice transcription wiring."""

from __future__ import annotations

import builtins
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from messaging.transcription import transcribe_audio
from providers.nvidia_nim.voice import transcribe_audio_file


class FakeRivaClient(ModuleType):
    Auth: MagicMock
    RecognitionConfig: MagicMock
    ASRService: MagicMock


def test_transcribe_audio_nvidia_nim_forwards_api_key(tmp_path: Path) -> None:
    wav = tmp_path / "stub.wav"
    wav.write_bytes(b"\x00" * 128)
    with patch("messaging.transcription.transcribe_nvidia_nim_audio") as nim_fn:
        nim_fn.return_value = "ok"
        out = transcribe_audio(
            wav,
            "audio/wav",
            whisper_model="openai/whisper-large-v3",
            whisper_device="nvidia_nim",
            nvidia_nim_api_key="test-nim-key",
        )
    nim_fn.assert_called_once_with(
        wav, "openai/whisper-large-v3", api_key="test-nim-key"
    )
    assert out == "ok"


def test_nim_asr_model_map_entries_are_real_function_ids() -> None:
    from providers.nvidia_nim.voice import _NIM_ASR_MODEL_MAP

    for function_id, language_code in _NIM_ASR_MODEL_MAP.values():
        assert function_id
        assert function_id.strip().lower() != "none"
        # Hosted NIM function-id is a lowercase UUID string.
        parts = function_id.split("-")
        assert len(parts) == 5
        assert all(p for p in parts)
        assert language_code is not None


def test_nim_transcription_rejects_blank_api_key(tmp_path: Path) -> None:
    audio = tmp_path / "stub.wav"
    audio.write_bytes(b"audio")

    with pytest.raises(ValueError, match="non-empty"):
        transcribe_audio_file(
            audio,
            "openai/whisper-large-v3",
            api_key="  ",
        )


def test_nim_transcription_requires_voice_extra(tmp_path: Path) -> None:
    audio = tmp_path / "stub.wav"
    audio.write_bytes(b"audio")
    real_import = builtins.__import__

    def import_without_riva(name, *args, **kwargs):
        if name == "riva.client":
            raise ImportError("riva unavailable")
        return real_import(name, *args, **kwargs)

    with (
        patch("builtins.__import__", side_effect=import_without_riva),
        pytest.raises(ImportError, match="voice extra"),
    ):
        transcribe_audio_file(
            audio,
            "openai/whisper-large-v3",
            api_key="test-key",
        )


def _fake_riva_client(
    *, transcript: str
) -> tuple[FakeRivaClient, MagicMock, MagicMock]:
    client = FakeRivaClient("riva.client")
    auth = MagicMock(name="Auth")
    recognition_config = MagicMock(name="RecognitionConfig")
    service = MagicMock(name="ASRService")
    alternatives = [SimpleNamespace(transcript=transcript)] if transcript else []
    service.return_value.offline_recognize.return_value = SimpleNamespace(
        results=[SimpleNamespace(alternatives=alternatives)]
    )
    client.Auth = auth
    client.RecognitionConfig = recognition_config
    client.ASRService = service
    return client, auth, recognition_config


def test_nim_transcription_rejects_unknown_model(tmp_path: Path) -> None:
    audio = tmp_path / "stub.wav"
    audio.write_bytes(b"audio")
    riva = ModuleType("riva")
    client, _, _ = _fake_riva_client(transcript="")
    riva.__dict__["client"] = client

    with (
        patch.dict(sys.modules, {"riva": riva, "riva.client": client}),
        pytest.raises(ValueError, match="Supported models"),
    ):
        transcribe_audio_file(audio, "unknown/model", api_key="test-key")


@pytest.mark.parametrize(
    ("transcript", "expected"),
    [
        ("spoken words", "spoken words"),
        ("", "(no speech detected)"),
    ],
)
def test_nim_transcription_calls_riva_offline_recognition(
    tmp_path: Path,
    transcript: str,
    expected: str,
) -> None:
    audio = tmp_path / "stub.wav"
    audio.write_bytes(b"encoded audio")
    riva = ModuleType("riva")
    client, auth, recognition_config = _fake_riva_client(transcript=transcript)
    riva.__dict__["client"] = client

    with patch.dict(sys.modules, {"riva": riva, "riva.client": client}):
        result = transcribe_audio_file(
            audio,
            "openai/whisper-large-v3",
            api_key=" test-key ",
        )

    assert result == expected
    auth.assert_called_once_with(
        use_ssl=True,
        uri="grpc.nvcf.nvidia.com:443",
        metadata_args=[
            ["function-id", "b702f636-f60c-4a3d-a6f4-f3568c13bd7d"],
            ["authorization", "Bearer test-key"],
        ],
    )
    recognition_config.assert_called_once_with(
        language_code="multi",
        max_alternatives=1,
        verbatim_transcripts=True,
    )
    client.ASRService.return_value.offline_recognize.assert_called_once_with(
        b"encoded audio",
        recognition_config.return_value,
    )
