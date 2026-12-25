import logging
import math
import re
from pathlib import Path
from typing import Dict, Union

import torch
from transformers import AutoModel

from src.common.constants import L_TXT, TARGET_FPS, TEXT_ENCODER
from src.common.contracts import check_text_sample, verify_text_tensors
from src.extractors.text.text_aligner import TokenAligner
from src.extractors.text.transcribe import Transcriber

logger = logging.getLogger(__name__)

_LABEL_RE = re.compile(r"(?i)_(lie|deception|deceptive|truth|true)_?\d+$")
_LIE_WORDS = ("lie", "deception", "deceptive")


def parse_label(clip_id: str, value=None) -> int:
    if value is not None and not (isinstance(value, float) and math.isnan(value)):
        v = str(value).strip().lower()
        if v in ("1", "lie", "deception", "deceptive"):
            return 1
        if v in ("0", "truth", "true", "truthful"):
            return 0
        raise ValueError(f"{clip_id}: unknown label {value!r}")
    m = _LABEL_RE.search(re.sub(r"\s+", "", clip_id))
    if not m:
        raise ValueError(f"cannot parse a label from clip id {clip_id!r}")
    return 1 if m.group(1).lower() in _LIE_WORDS else 0


class TextFeatureExtractor:

    def __init__(self, cfg: dict):
        self.cfg = cfg

        # Resolve compute device
        raw_device = cfg.get("transcribe", {}).get("device", "auto")
        if raw_device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info(f"Using device: {self.device}")
        else:
            self.device = raw_device

        
        logger.info("Initializing Transcriber...")
        transcribe_cfg = cfg.get("transcribe", {})
        self.transcriber = Transcriber(transcribe_cfg) # takes configs from config file and initializes the transcriber using them

        logger.info("Initializing Token Aligner...")
        text_cfg = cfg.get("text_encoder", {})
        model_name = text_cfg.get("model_name", TEXT_ENCODER)
        max_len = text_cfg.get("max_len", L_TXT)
        self.aligner = TokenAligner(model_name=model_name, max_len=max_len)

        #Load DeBERTa Neural Encoder onto GPU/CPU
        logger.info(f"Loading DeBERTa model ({model_name}) onto {self.device}...")
        self.encoder = AutoModel.from_pretrained(model_name).to(self.device)
        self.encoder.eval()

    @torch.no_grad()
    def process_clip(
        self,
        clip_id: str,
        media_path: Union[str, Path],
        clip_fps: float = TARGET_FPS,
    ) -> Dict[str, torch.Tensor]:

        media_path = Path(media_path)

        if clip_fps != TARGET_FPS:
            logger.warning(
                "[%s] clip_fps=%s differs from shared TARGET_FPS=%s; "
                "alignment indices will be off the shared clock",
                clip_id, clip_fps, TARGET_FPS,
            )

        # Transcribe Audio using WhisperX
        transcribe_out = self.transcriber.transcribe_clip(clip_id, media_path)
        status = transcribe_out.get("status")

        # A failed transcription must not silently become an empty [CLS]/[SEP] sample
        if status == "failed":
            raise RuntimeError(
                f"[{clip_id}] transcription failed: {transcribe_out.get('error')}"
            )
        if status == "no_speech":
            logger.warning("[%s] no speech detected; sample will contain only [CLS]/[SEP]", clip_id)

        word_segments = transcribe_out.get("words", [])

        # Align Tokens to Discrete Video Frames
        aligned = self.aligner.align_clip(
            word_segments=word_segments, clip_fps=clip_fps
        )

        input_ids_batch = aligned["input_ids"].unsqueeze(0).to(self.device)
        text_mask_batch = aligned["text_mask"].unsqueeze(0).to(self.device)

        # If text_mask is all-False (no-speech clip), skip DeBERTa so softmax over
        # fully-masked attention keys cannot produce NaNs.
        if aligned["text_mask"].any():
            outputs = self.encoder(
                input_ids=input_ids_batch,
                attention_mask=text_mask_batch,
            )
            text_feats = (
                outputs.last_hidden_state.squeeze(0).cpu().to(torch.float32)
            )
        else:
            text_feats = torch.zeros(
                (self.aligner.max_len, self.encoder.config.hidden_size),
                dtype=torch.float32,
            )

        sample = {
            "input_ids": aligned["input_ids"],
            "text_feats": text_feats,
            "text_mask": aligned["text_mask"],
            "alignment_indices": aligned["alignment_indices"],
        }

        # Enforce Contracts 
        check_text_sample(sample)

        return sample
