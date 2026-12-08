//! Safe wrapper around llama.cpp's audio generation helper (TTS).
//!
//! This wraps the `mtmd_helper_gen_audio_*` family: the stage-2/3 pipeline
//! that turns a backbone LLM's sampled token + last hidden state into audio
//! waveform (acoustic model + codec decode), as used by TTS models such as
//! Qwen3-TTS. The caller drives the autoregressive loop; the helper owns the
//! semantic-to-waveform stages and the PCM accumulator.
//!
//! # Warning
//! This API is experimental and subject to breaking changes.
use std::ffi::CString;
use std::slice;

use crate::context::LlamaContext;
use crate::mtmd::MtmdContext;
use crate::ptr::Ptr;
use crate::token::LlamaToken;

/// `LLAMA_TOKEN_NULL` from llama.h: pipelines without a discrete backbone
/// token expect this value for [`GenAudio::step_gen`]'s sampled token.
const LLAMA_TOKEN_NULL: llama_cpp_sys_2::llama_token = -1;

/// Audio generation capability of a loaded mmproj (TTS model variant).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GenAudioKind {
    /// The mmproj has no audio generation support.
    None,
    /// Qwen3-TTS style pipeline: talker → code predictor → codec decoder.
    Qwen3Tts,
    /// Pocket-TTS style pipeline.
    PocketTts,
}

impl GenAudioKind {
    fn from_raw(kind: llama_cpp_sys_2::mtmd_gen_audio_type) -> Self {
        match kind {
            llama_cpp_sys_2::MTMD_GEN_AUDIO_TYPE_QWEN3TTS => Self::Qwen3Tts,
            llama_cpp_sys_2::MTMD_GEN_AUDIO_TYPE_POCKETTTS => Self::PocketTts,
            _ => Self::None,
        }
    }
}

/// Capability and output sample rate reported by a loaded mmproj.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GenAudioInfo {
    /// Which audio generation pipeline (if any) the mmproj provides.
    pub kind: GenAudioKind,
    /// Output sample rate in Hz (e.g. `24000`); `None` when unsupported.
    pub sample_rate: Option<u32>,
}

impl MtmdContext {
    /// Report the audio generation capability of the loaded mmproj.
    #[must_use]
    pub fn gen_audio_info(&self) -> GenAudioInfo {
        let info = unsafe { llama_cpp_sys_2::mtmd_gen_audio_get_info(self.as_raw_ptr()) };
        GenAudioInfo {
            kind: GenAudioKind::from_raw(info.type_),
            sample_rate: (info.sample_rate > 0).then_some(info.sample_rate.unsigned_abs()),
        }
    }
}

/// Output audio container format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GenAudioOutType {
    /// Raw PCM samples (16-bit LE mono for the Qwen3-TTS pipeline).
    Pcm,
    /// WAV container (16-bit LE mono): self-describing bytes, ready to hand
    /// to clients without further framing.
    Wav,
}

impl From<GenAudioOutType> for llama_cpp_sys_2::mtmd_helper_gen_audio_outtype {
    fn from(out_type: GenAudioOutType) -> Self {
        match out_type {
            GenAudioOutType::Pcm => llama_cpp_sys_2::MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM,
            GenAudioOutType::Wav => llama_cpp_sys_2::MTMD_HELPER_GEN_AUDIO_OUTTYPE_WAV,
        }
    }
}

/// Input describing one synthesis request.
#[derive(Debug, Clone, Copy)]
pub struct GenAudioInput<'a> {
    /// Sequence id for KV-cache tracking (usually `0`).
    pub seq_id: llama_cpp_sys_2::llama_seq_id,
    /// Text to synthesize.
    pub prompt: &'a str,
    /// Optional reference audio for voice cloning (a PCM-F32 audio bitmap,
    /// see [`crate::mtmd::MtmdBitmap::from_audio_data`] and
    /// [`crate::mtmd::MtmdBitmap::from_file`]).
    pub speaker_ref: Option<&'a crate::mtmd::MtmdBitmap>,
    /// Optional pre-computed speaker embedding (one x-vector row, the talker's
    /// embedding width — obtain via [`speaker_embedding`]); takes precedence
    /// over `speaker_ref` and skips the in-process speaker encode, so a
    /// caller-side voice library can reuse cached embeddings.
    pub speaker_embd: Option<&'a [f32]>,
    /// Optional reference transcript for the ICL prosody prefix (voice
    /// cloning). The transcript is prepended to the prompt text stream; it is
    /// required when [`Self::ref_codes`] is set, and rejected when set alone
    /// (no audio information to align with).
    pub ref_text: Option<&'a str>,
    /// Optional reference codec frames for the ICL prosody prefix,
    /// frame-major `[n_frames][16]` (main code + 15 acoustic codes; total
    /// length must be a multiple of 16). Each frame is embedded the same way
    /// as a generated frame (main-code embedding + sum of the acoustic
    /// codebook embeddings) and appended after the `codec_bos` prompt row.
    pub ref_codes: Option<&'a [i32]>,
    /// Optional language hint (model-dependent, e.g. `"zh"` / `"en"`).
    pub lang: Option<&'a str>,
    /// Optional natural-language style/voice instruction (qwen3tts voice
    /// design / custom voice). Projected as plain text rows and prepended
    /// to the talker prompt; pipelines without instruction support reject
    /// non-empty values.
    pub instructions: Option<&'a str>,
    /// Top-k for the pipeline's internal semantic sampling (`-1` = model
    /// default).
    pub top_k: i32,
    /// Top-p for the pipeline's internal semantic sampling (`1.0` = model
    /// default).
    pub top_p: f32,
    /// Sampling seed (`0xFFFF_FFFF`, llama's `LLAMA_DEFAULT_SEED`, = random).
    pub seed: u32,
    /// Temperature for the pipeline's internal semantic sampling (`<= 0.0` =
    /// pipeline default, upstream python: `0.9`).
    pub temp: f32,
    /// Output container format.
    pub out_type: GenAudioOutType,
}

/// Progress of prompt (text) processing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GenAudioPromptProgress {
    /// All prompt tokens processed; generation steps may now be taken.
    Done,
    /// More prompt tokens remain; call `step_prompt` again.
    Remaining(u32),
}

/// Result of one generation step.
#[derive(Debug, Clone, Copy)]
pub struct GenAudioStep<'a> {
    /// End-of-speech reached: the caller must stop the generation loop.
    pub stop: bool,
    /// Hidden state to pass into the next generation step, alongside the next
    /// sampled token; `None` when this step produced no frame (generation
    /// finished). The slice is valid until the next `step_gen` or `reset`.
    pub h_state: Option<&'a [f32]>,
}

/// Synthesized audio pulled out of the pipeline.
#[derive(Debug, Clone, Copy)]
pub struct GenAudioOutput<'a> {
    /// Sample rate in Hz.
    pub sample_rate: u32,
    /// Audio bytes in the requested container format. Valid until the next
    /// `get_output` or `reset` — copy (or write out) before reusing.
    pub data: &'a [u8],
    /// Number of PCM samples (per channel) contained in `data`.
    pub n_samples: i64,
}

/// Audio generation pipeline: stage 2/3 of a TTS model (semantic → acoustic →
/// waveform).
///
/// The caller drives the autoregressive loop:
///
/// 1. [`set_input`](GenAudio::set_input), then loop
///    [`step_prompt`](GenAudio::step_prompt) until
///    [`GenAudioPromptProgress::Done`];
/// 2. sample the first token from the backbone with regular LLM sampling and
///    take the last hidden state
///    ([`LlamaContext::embeddings_ith`]`(-1)` — the context must have been
///    created with embeddings enabled);
/// 3. loop [`step_gen`](GenAudio::step_gen): each call runs the acoustic +
///    codec stages, then re-sample and continue with the returned hidden
///    state until [`GenAudioStep::stop`];
/// 4. [`get_output`](GenAudio::get_output) returns the full audio bytes.
///
/// Not thread-safe: keep it on the thread that owns the [`LlamaContext`] and
/// [`MtmdContext`] it was built from.
#[derive(Debug)]
pub struct GenAudio {
    ptr: Ptr<llama_cpp_sys_2::mtmd_helper_gen_audio>,
    /// Embedding width learned from the first `step_gen` call; used to view
    /// the C-side `h_state_out` buffer as a slice.
    n_embd: usize,
}

impl GenAudio {
    /// Create an audio generation pipeline on top of a loaded model context
    /// and mmproj. The mmproj must provide an audio generation capability
    /// (see [`MtmdContext::gen_audio_info`]).
    ///
    /// # Errors
    ///
    /// Returns [`GenAudioError::NullResult`] if the C-side context could not
    /// be created.
    pub fn new(lctx: &mut LlamaContext<'_>, mctx: &MtmdContext) -> Result<Self, GenAudioError> {
        let ptr = unsafe {
            llama_cpp_sys_2::mtmd_helper_gen_audio_init(
                lctx.context.as_mut_ptr(),
                mctx.as_raw_ptr(),
            )
        };
        let ptr = Ptr::new(ptr).ok_or(GenAudioError::NullResult)?;
        Ok(Self { ptr, n_embd: 0 })
    }

    /// Discard all accumulated state so the pipeline can synthesize a fresh
    /// input. The embedding width learned so far is kept.
    pub fn reset(&mut self) {
        unsafe { llama_cpp_sys_2::mtmd_helper_gen_audio_reset(self.ptr.as_mut_ptr()) }
    }

    /// Submit the input to synthesize (text, optional speaker reference,
    /// sampling parameters, output format).
    ///
    /// # Errors
    ///
    /// Returns [`GenAudioError::CStringError`] if `prompt`, `lang`,
    /// `ref_text` or `instructions` contain interior NUL bytes, or
    /// [`GenAudioError::SetInput`] if the C side rejects the input.
    pub fn set_input(&mut self, input: GenAudioInput<'_>) -> Result<(), GenAudioError> {
        let prompt = CString::new(input.prompt)?;
        let lang = match input.lang {
            Some(lang) => Some(CString::new(lang)?),
            None => None,
        };
        let ref_text = match input.ref_text {
            Some(text) => Some(CString::new(text)?),
            None => None,
        };
        let instructions = match input.instructions {
            Some(text) => Some(CString::new(text)?),
            None => None,
        };
        let inp = llama_cpp_sys_2::mtmd_helper_gen_audio_inp {
            seq_id: input.seq_id,
            prompt: prompt.as_ptr(),
            prompt_len: input.prompt.len(),
            speaker_ref: input
                .speaker_ref
                .map_or(std::ptr::null_mut(), crate::mtmd::MtmdBitmap::as_raw_ptr),
            speaker_embd: input.speaker_embd.map_or(std::ptr::null(), <[f32]>::as_ptr),
            n_speaker_embd: input.speaker_embd.map_or(0, <[f32]>::len),
            ref_text: ref_text.as_ref().map_or(std::ptr::null(), |t| t.as_ptr()),
            ref_text_len: input.ref_text.map_or(0, str::len),
            ref_codes: input.ref_codes.map_or(std::ptr::null(), <[i32]>::as_ptr),
            n_ref_codes: input.ref_codes.map_or(0, <[i32]>::len),
            lang: lang.as_ref().map_or(std::ptr::null(), |l| l.as_ptr()),
            instructions: instructions
                .as_ref()
                .map_or(std::ptr::null(), |t| t.as_ptr()),
            instructions_len: input.instructions.map_or(0, str::len),
            top_k: input.top_k,
            top_p: input.top_p,
            seed: input.seed,
            temp: input.temp,
            out_type: input.out_type.into(),
        };
        let rc = unsafe {
            llama_cpp_sys_2::mtmd_helper_gen_audio_set_input(self.ptr.as_mut_ptr(), &raw const inp)
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(GenAudioError::SetInput(rc))
        }
    }

    /// Process up to `n_batch` prompt tokens.
    ///
    /// # Errors
    ///
    /// Returns [`GenAudioError::StepPrompt`] if the C side reports failure.
    pub fn step_prompt(&mut self, n_batch: i32) -> Result<GenAudioPromptProgress, GenAudioError> {
        let rc = unsafe {
            llama_cpp_sys_2::mtmd_helper_gen_audio_step_prompt(self.ptr.as_mut_ptr(), n_batch)
        };
        match rc {
            0 => Ok(GenAudioPromptProgress::Done),
            remaining if remaining > 0 => {
                Ok(GenAudioPromptProgress::Remaining(remaining.unsigned_abs()))
            }
            code => Err(GenAudioError::StepPrompt(code)),
        }
    }

    /// Run one generation step: acoustic decoding + codec decode of the
    /// frame implied by `sampled` and `h_state`.
    ///
    /// `h_state` is the hidden state from the previous step (or the last
    /// embedding from the backbone for the first call); its width fixes the
    /// pipeline's embedding size.
    ///
    /// # Errors
    ///
    /// Returns [`GenAudioError::EmptyHiddenState`] for an empty `h_state`
    /// slice, or [`GenAudioError::StepGen`] if the C side reports failure.
    pub fn step_gen(
        &mut self,
        sampled: Option<LlamaToken>,
        h_state: &[f32],
    ) -> Result<GenAudioStep<'_>, GenAudioError> {
        if h_state.is_empty() {
            return Err(GenAudioError::EmptyHiddenState);
        }
        if self.n_embd == 0 {
            self.n_embd = h_state.len();
        }
        let mut stop = false;
        let mut h_next: *const f32 = std::ptr::null();
        let rc = unsafe {
            llama_cpp_sys_2::mtmd_helper_gen_audio_step_gen(
                self.ptr.as_mut_ptr(),
                sampled.map_or(LLAMA_TOKEN_NULL, |token| token.0),
                h_state.as_ptr(),
                &raw mut h_next,
                &raw mut stop,
            )
        };
        if rc != 0 {
            return Err(GenAudioError::StepGen(rc));
        }
        let h_state =
            (!h_next.is_null()).then(|| unsafe { slice::from_raw_parts(h_next, self.n_embd) });
        Ok(GenAudioStep { stop, h_state })
    }

    /// Pull out the audio generated so far. Called after the generation loop
    /// ends (with the requested container format applied on the C side,
    /// which flushes internal buffers — hence `&mut self`).
    ///
    /// # Errors
    ///
    /// Returns [`GenAudioError::GetOutput`] if the C side reports failure.
    pub fn get_output(&mut self) -> Result<GenAudioOutput<'_>, GenAudioError> {
        let mut sample_rate: i32 = 0;
        let mut data: *const std::os::raw::c_char = std::ptr::null();
        let mut data_len: usize = 0;
        let mut n_samples: i64 = 0;
        let rc = unsafe {
            llama_cpp_sys_2::mtmd_helper_gen_audio_get_output(
                self.ptr.as_mut_ptr(),
                &raw mut sample_rate,
                &raw mut data,
                &raw mut data_len,
                &raw mut n_samples,
            )
        };
        if rc != 0 {
            return Err(GenAudioError::GetOutput(rc));
        }
        let data = unsafe { slice::from_raw_parts(data.cast::<u8>(), data_len) };
        Ok(GenAudioOutput {
            sample_rate: sample_rate.unsigned_abs(),
            data,
            n_samples,
        })
    }

    /// Take out the PCM decoded since the last take and clear the C-side buffer
    /// (enables streaming: `step_gen` decodes a window at a time internally,
    /// and this method is the outlet for retrieving the chunks).
    ///
    /// Returns `None` when there is no new audio since the last take. PCM
    /// container only — WAV needs the total size up front, use
    /// [`Self::get_output`] instead. The slice is valid until the next
    /// `take_pending` / `get_output` / `step_gen` call — copy before reusing.
    ///
    /// # Errors
    ///
    /// Returns [`GenAudioError::TakePcm`] if the C side reports failure.
    pub fn take_pending(&mut self) -> Result<Option<GenAudioOutput<'_>>, GenAudioError> {
        let mut sample_rate: i32 = 0;
        let mut data: *const std::os::raw::c_char = std::ptr::null();
        let mut data_len: usize = 0;
        let mut n_samples: i64 = 0;
        let rc = unsafe {
            llama_cpp_sys_2::mtmd_helper_gen_audio_take_pcm(
                self.ptr.as_mut_ptr(),
                &raw mut sample_rate,
                &raw mut data,
                &raw mut data_len,
                &raw mut n_samples,
            )
        };
        if rc != 0 {
            return Err(GenAudioError::TakePcm(rc));
        }
        if n_samples == 0 {
            return Ok(None);
        }
        let data = unsafe { slice::from_raw_parts(data.cast::<u8>(), data_len) };
        Ok(Some(GenAudioOutput {
            sample_rate: sample_rate.unsigned_abs(),
            data,
            n_samples,
        }))
    }
}

impl Drop for GenAudio {
    fn drop(&mut self) {
        unsafe { llama_cpp_sys_2::mtmd_helper_gen_audio_free(self.ptr.as_mut_ptr()) }
    }
}

/// Extract one speaker (x-vector) embedding row from reference audio by
/// running the mmproj's audio/speaker encoder once. The result feeds
/// [`GenAudioInput::speaker_embd`] directly (or can be cached by the caller's
/// own voice library).
///
/// # Errors
///
/// Returns [`GenAudioError::EncodeSpeaker`] if the mmproj has no speaker
/// encoder, the encode fails, or the encoder does not produce exactly one
/// embedding row.
pub fn speaker_embedding(
    model: &crate::model::LlamaModel,
    mctx: &mut MtmdContext,
    bitmap: &crate::mtmd::MtmdBitmap,
) -> Result<Vec<f32>, GenAudioError> {
    let n_embd = usize::try_from(model.n_embd_inp()).unwrap_or(0);
    let mut out = vec![0.0_f32; n_embd];
    let mut n_out: usize = 0;
    let rc = unsafe {
        llama_cpp_sys_2::mtmd_helper_gen_audio_encode_speaker(
            model.model.as_ptr(),
            mctx.as_raw_ptr(),
            bitmap.as_raw_ptr(),
            out.as_mut_ptr(),
            out.len(),
            &raw mut n_out,
        )
    };
    if rc != 0 {
        return Err(GenAudioError::EncodeSpeaker(rc));
    }
    out.truncate(n_out);
    Ok(out)
}

/// Errors that can occur during audio generation
#[derive(thiserror::Error, Debug)]
pub enum GenAudioError {
    /// Failed to create `CString` from prompt or language
    #[error("Failed to create CString: {0}")]
    CStringError(#[from] std::ffi::NulError),
    /// Audio generation context initialization returned null
    #[error("Audio generation context initialization returned null")]
    NullResult,
    /// `set_input` rejected the request
    #[error("set_input failed with code: {0}")]
    SetInput(i32),
    /// Prompt processing failed
    #[error("step_prompt failed with code: {0}")]
    StepPrompt(i32),
    /// Generation step failed
    #[error("step_gen failed with code: {0}")]
    StepGen(i32),
    /// Output retrieval failed
    #[error("get_output failed with code: {0}")]
    GetOutput(i32),
    /// Streaming PCM take failed (non-PCM container, e.g. WAV)
    #[error("take_pcm failed with code: {0}")]
    TakePcm(i32),
    /// Hidden state slice passed to `step_gen` was empty
    #[error("hidden state slice must not be empty")]
    EmptyHiddenState,
    /// Speaker embedding extraction rejected the request
    #[error("encode_speaker failed with code: {0}")]
    EncodeSpeaker(i32),
}
