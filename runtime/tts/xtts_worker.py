from __future__ import annotations

import base64
import io
import json
import os
import sys
from pathlib import Path
from typing import Any


def _emit(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _apply_shims() -> None:
    """Environment fixes the Coqui runtime needs before importing TTS."""
    try:
        import soundfile as _sf
    except ImportError:
        _sf = None

    import transformers.pytorch_utils as _tpu
    if not hasattr(_tpu, "isin_mps_friendly"):
        import torch as _torch_module

        def _isin_mps_friendly(elements, test_elements):
            return _torch_module.isin(elements, test_elements)

        _tpu.isin_mps_friendly = _isin_mps_friendly

    if _sf is not None:
        try:
            import torchaudio as _ta_module

            _orig_load = getattr(_ta_module, "load", None)
            if _orig_load is not None:
                def _safe_load(uri, *args, **kwargs):
                    try:
                        return _orig_load(uri, *args, **kwargs)
                    except Exception:
                        import torch as _torch_inner

                        data, sr = _sf.read(uri, dtype="float32")
                        if data.ndim == 1:
                            data = data.reshape(1, -1)
                        else:
                            data = data.T
                        return _torch_inner.from_numpy(data), sr

                _ta_module.load = _safe_load
        except Exception:
            pass

    try:
        import importlib as _il_mod
        if _il_mod.util.find_spec("unidic_lite") is not None:
            import unidic_lite as _ul_mod
            _ul_dir = os.path.dirname(os.path.abspath(_ul_mod.__file__))
            os.environ.setdefault("MECABRC", _ul_dir)
    except Exception:
        pass


def _run() -> None:
    init = json.loads(sys.stdin.readline())
    os.environ.setdefault("COQUI_TOS_AGREED", "1")
    models_dir = init.get("models_dir")
    if models_dir:
        os.environ["TTS_HOME"] = os.path.abspath(str(models_dir))
    voices_dir = Path(str(init["voices_dir"]))
    device = str(init.get("device") or "cpu")
    dtype = str(init.get("dtype") or "fp32")

    try:
        import numpy as _np
        import torch
        _apply_shims()
        from TTS.api import TTS

        tts = TTS(model_name=str(init["model_name"]), progress_bar=False)
        tts.to(device)
        if dtype == "fp16":
            tts.half()

        voice_entries = [p for p in voices_dir.iterdir() if (p / "meta.json").exists()]
        if voice_entries:
            try:
                warm_id = voice_entries[0].name
                emb_path = voices_dir / warm_id / "speaker_embedding.pt"
                if emb_path.exists():
                    w_data = torch.load(str(emb_path), map_location=device, weights_only=True)
                    w_gpt = w_data["gpt_cond_latent"]
                    w_spk = w_data["speaker_embedding"]
                    if dtype == "fp16":
                        w_gpt = w_gpt.half()
                        w_spk = w_spk.half()
                    with torch.no_grad():
                        if "cuda" in device:
                            with torch.autocast(device_type="cuda", dtype=torch.float16):
                                tts.synthesizer.tts_model.inference(
                                    text="Hello", gpt_cond_latent=w_gpt,
                                    speaker_embedding=w_spk, language="en", speed=1.0,
                                )
                        else:
                            tts.synthesizer.tts_model.inference(
                                text="Hello", gpt_cond_latent=w_gpt,
                                speaker_embedding=w_spk, language="en", speed=1.0,
                            )
            except Exception:
                pass
    except Exception as exc:
        _emit({"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)})
        return

    _emit({"ok": True})

    for line in sys.stdin:
        job = json.loads(line)
        req_type = job.get("type", "tts")
        try:
            if req_type == "tts":
                vp = voices_dir / str(job["voice_id"])
                data = torch.load(str(vp / "speaker_embedding.pt"), map_location=device, weights_only=True)
                gpt_cond = data["gpt_cond_latent"]
                speaker_embed = data["speaker_embedding"]
                if dtype == "fp16":
                    gpt_cond = gpt_cond.half()
                    speaker_embed = speaker_embed.half()

                with torch.no_grad():
                    kwargs = {
                        "text": str(job["text"]),
                        "gpt_cond_latent": gpt_cond,
                        "speaker_embedding": speaker_embed,
                        "language": str(job.get("language") or "en"),
                        "speed": float(job.get("speed", 1.0)),
                    }
                    if "cuda" in device:
                        with torch.autocast(device_type="cuda", dtype=torch.float16):
                            output = tts.synthesizer.tts_model.inference(**kwargs)
                    else:
                        output = tts.synthesizer.tts_model.inference(**kwargs)

                wav = output["wav"]
                if hasattr(wav, "dtype") and str(wav.dtype) == "float16":
                    wav = wav.astype("float32")
                buf = io.BytesIO()
                try:
                    import soundfile as _sf
                    _sf.write(buf, wav, 24000, format="WAV", subtype="PCM_16")
                except ImportError:
                    from scipy.io.wavfile import write as _wav_write
                    _wav_write(buf, 24000, wav)
                _emit({"ok": True, "wav_b64": base64.b64encode(buf.getvalue()).decode("ascii")})

            elif req_type == "register":
                was_fp16 = dtype == "fp16"
                _mods = [tts.synthesizer.tts_model]
                if was_fp16:
                    if getattr(tts.synthesizer, "voice_encoder", None) is not None:
                        _mods.append(tts.synthesizer.voice_encoder)
                    if getattr(tts.synthesizer, "vocoder_model", None) is not None:
                        _mods.append(tts.synthesizer.vocoder_model)
                    for _m in _mods:
                        _m.float()

                try:
                    with torch.no_grad():
                        gpt_cond, speaker_embed = tts.synthesizer.tts_model.get_conditioning_latents(
                            audio_path=str(job["audio_path"]),
                        )
                finally:
                    if was_fp16:
                        for _m in _mods:
                            _m.half()

                gpt_cond = gpt_cond.float()
                speaker_embed = speaker_embed.float()

                has_nan = torch.isnan(gpt_cond).any().item() or torch.isnan(speaker_embed).any().item()
                if has_nan:
                    gpt_cond = torch.where(torch.isnan(gpt_cond), torch.zeros_like(gpt_cond), gpt_cond)
                    speaker_embed = torch.where(
                        torch.isnan(speaker_embed), torch.zeros_like(speaker_embed), speaker_embed,
                    )

                torch.save(
                    {"gpt_cond_latent": gpt_cond, "speaker_embedding": speaker_embed},
                    str(job["embedding_path"]),
                )
                _emit({"ok": True})

            else:
                _emit({"ok": False, "error": "Unknown request type: %s" % req_type})

        except Exception as exc:
            _emit({"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)})
            text = "%s %s" % (type(exc).__name__, exc)
            if "cuda" in text.lower() or "assert" in text.lower():
                raise


if __name__ == "__main__":
    _run()
