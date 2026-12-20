"""
src/ - Auto-Translate-Video processing modules

Modules:
  asr_groq          - Speech recognition (Groq Whisper large-v3 / faster-whisper)
  translator        - Translation (Gemini 2.0 Flash / Groq Llama 3.1 70B)
  audio_extractor   - Audio extraction + BGM processing (duck/demucs)
  synthesizer_vi    - Vietnamese TTS (Vbee API / edge-tts)
  audio_merger      - TTS segments → audio_vi_full.wav
  metadata_generator- YouTube metadata generation (Gemini / Groq)
  uploader          - YouTube OAuth2 + Facebook Graph API upload
"""
