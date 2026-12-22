use std::collections::HashMap;
use std::time::{Duration, Instant};

use anlg_ws_client::client::Message;
use owhisper_interface::ListenParams;
use owhisper_interface::stream::{
    Alternatives, Channel, Metadata, PROVISIONAL_PARTIALS_EXTRA_KEY, StreamResponse,
};

use super::{GoogleGenerativeAiAdapter, WS_PATH, parse_duration_secs};
use crate::adapter::parsing::{WordBuilder, parse_speaker_id};
use crate::adapter::{
    RealtimeSttAdapter, build_proxy_ws_url, build_url_with_scheme, is_anarlog_proxy,
};
use crate::providers::Provider;

impl RealtimeSttAdapter for GoogleGenerativeAiAdapter {
    fn configure_for_dual(&mut self, api_base: &str) {
        let mix = !api_base.is_empty()
            && !is_anarlog_proxy(api_base)
            && url::Url::parse(api_base)
                .ok()
                .and_then(|u| u.host_str().map(|h| h.to_ascii_lowercase()))
                .is_some_and(|h| {
                    h != "generativelanguage.googleapis.com"
                        && !h.ends_with(".generativelanguage.googleapis.com")
                });
        if let Ok(mut state) = self.live_state.lock() {
            state.mix_dual_to_mono = mix;
        }
    }

    fn provider_name(&self) -> &'static str {
        "google_generative_ai"
    }

    fn is_supported_languages(
        &self,
        languages: &[anlg_language::Language],
        _model: Option<&str>,
    ) -> bool {
        Self::language_support_live(languages).is_supported()
    }

    fn supports_native_multichannel(&self) -> bool {
        self.live_state
            .lock()
            .map(|state| state.mix_dual_to_mono)
            .unwrap_or(false)
    }

    fn build_ws_url(&self, api_base: &str, params: &ListenParams, _channels: u8) -> url::Url {
        self.build_ws_url_inner(api_base, params, None)
    }

    fn build_ws_url_with_api_key(
        &self,
        api_base: &str,
        params: &ListenParams,
        _channels: u8,
        api_key: Option<&str>,
    ) -> impl std::future::Future<Output = Option<url::Url>> + Send {
        let url = self.build_ws_url_inner(api_base, params, api_key);
        async move { Some(url) }
    }

    fn build_auth_header(&self, api_key: Option<&str>) -> Option<(&'static str, String)> {
        api_key.and_then(|key| Provider::GoogleGenerativeAi.build_auth_header(key))
    }

    fn keep_alive_message(&self) -> Option<Message> {
        None
    }

    fn audio_to_message(&self, audio: bytes::Bytes) -> Message {
        use base64::Engine;
        let mix = self
            .live_state
            .lock()
            .map(|state| state.mix_dual_to_mono)
            .unwrap_or(false);
        let payload_bytes: Vec<u8>;
        let encoded = if mix && audio.len() >= 4 {
            let (mono, mic_e, spk_e) = mix_stereo_i16_and_energy(&audio);
            if let Ok(mut state) = self.live_state.lock() {
                if state.energy_history.len() >= 80 {
                    state.energy_history.pop_front();
                }
                state.energy_history.push_back((Instant::now(), mic_e, spk_e));
            }
            payload_bytes = mono;
            base64::engine::general_purpose::STANDARD.encode(&payload_bytes)
        } else {
            base64::engine::general_purpose::STANDARD.encode(audio)
        };
        let event = serde_json::json!({
            "realtimeInput": {
                "audio": {
                    "mimeType": "audio/pcm;rate=16000",
                    "data": encoded,
                }
            }
        });
        Message::Text(event.to_string().into())
    }

    fn initial_message(
        &self,
        _api_key: Option<&str>,
        params: &ListenParams,
        _channels: u8,
    ) -> Option<Message> {
        let model = Self::setup_model_name(&Self::resolve_live_model(params.model.as_deref()));
        let language_codes = Self::language_codes(params);
        let mut input_audio_transcription = serde_json::Map::new();
        if !language_codes.is_empty() {
            input_audio_transcription.insert(
                "languageCodes".to_string(),
                serde_json::Value::Array(
                    language_codes
                        .into_iter()
                        .map(serde_json::Value::String)
                        .collect(),
                ),
            );
        }
        if !params.keywords.is_empty() {
            input_audio_transcription.insert(
                "customVocabulary".to_string(),
                serde_json::Value::Array(
                    params
                        .keywords
                        .iter()
                        .cloned()
                        .map(serde_json::Value::String)
                        .collect(),
                ),
            );
        }

        let setup = serde_json::json!({
            "setup": {
                "model": model,
                "generationConfig": {
                    "responseModalities": ["TEXT"],
                },
                "inputAudioTranscription": input_audio_transcription,
            }
        });
        Some(Message::Text(setup.to_string().into()))
    }

    fn finalize_message(&self) -> Message {
        Message::Text(r#"{"realtimeInput":{"audioStreamEnd":true}}"#.into())
    }

    fn parse_response(&self, raw: &str) -> Vec<StreamResponse> {
        let event: serde_json::Value = match serde_json::from_str(raw) {
            Ok(event) => event,
            Err(_error) => {
                tracing::warn!(
                    error.type = "invalid_provider_payload",
                    anarlog.payload.size_bytes = raw.len() as u64,
                    "google_generative_ai_json_parse_failed"
                );
                return Vec::new();
            }
        };

        if let Some(message) = event
            .pointer("/error/message")
            .and_then(serde_json::Value::as_str)
        {
            return vec![StreamResponse::ErrorResponse {
                error_code: event
                    .pointer("/error/code")
                    .and_then(|value| value.as_i64().and_then(|code| i32::try_from(code).ok())),
                error_message: message.to_string(),
                provider: "google_generative_ai".to_string(),
            }];
        }

        let server_content = event
            .get("serverContent")
            .or_else(|| event.get("server_content"));
        let Some(server_content) = server_content else {
            return Vec::new();
        };

        if let Some(response) = self.transcription_response(
            server_content
                .get("inputTranscription")
                .or_else(|| server_content.get("input_transcription")),
            true,
        ) {
            return vec![response];
        }

        if let Some(response) = self.transcription_response(
            server_content
                .get("interimInputTranscription")
                .or_else(|| server_content.get("interim_input_transcription")),
            false,
        ) {
            return vec![response];
        }

        Vec::new()
    }
}

impl GoogleGenerativeAiAdapter {
    fn build_ws_url_inner(
        &self,
        api_base: &str,
        _params: &ListenParams,
        api_key: Option<&str>,
    ) -> url::Url {
        let (mut url, existing_params) = if is_anarlog_proxy(api_base)
            && let Some(result) = build_proxy_ws_url(api_base)
        {
            result
        } else {
            let parsed: url::Url = if api_base.is_empty() {
                Provider::GoogleGenerativeAi
                    .default_api_base()
                    .parse()
                    .expect("invalid_default_google_generative_ai_api_base")
            } else {
                api_base.parse().unwrap_or_else(|_| {
                    Provider::GoogleGenerativeAi
                        .default_api_base()
                        .parse()
                        .expect("invalid_default_google_generative_ai_api_base")
                })
            };
            (
                build_url_with_scheme(
                    &parsed,
                    Provider::GoogleGenerativeAi.default_ws_host(),
                    WS_PATH,
                    true,
                ),
                Vec::new(),
            )
        };

        {
            let mut query = url.query_pairs_mut();
            if is_anarlog_proxy(api_base) {
                query.extend_pairs(&existing_params);
            } else if let Some(api_key) = api_key.filter(|key| !key.is_empty()) {
                query.append_pair("key", api_key);
            }
        }

        url
    }

    fn transcription_response(
        &self,
        value: Option<&serde_json::Value>,
        is_final: bool,
    ) -> Option<StreamResponse> {
        let value = value?;
        let raw_text = value
            .get("text")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default();
        let text = clean_cjk_spaces(raw_text);
        if text.is_empty() {
            return None;
        }

        let explicit_start = value
            .get("startOffset")
            .or_else(|| value.get("start_offset"))
            .map(parse_duration_secs);
        let explicit_end = value
            .get("endOffset")
            .or_else(|| value.get("end_offset"))
            .map(parse_duration_secs);

        let mut state = self.live_state.lock().ok()?;
        let mix = state.mix_dual_to_mono;
        let elapsed = state.started_at.elapsed().as_secs_f64();

        if !is_final && mix && text == state.last_interim_text {
            return None;
        }

        let (start, end, ch_idx, total_channels) = if mix {
            if state.utterance_start.is_none() {
                state.utterance_start = Some(elapsed.max(state.last_final_end + 0.01));
            }
            if state.utterance_channel.is_none() {
                let now = Instant::now();
                let mut mic_sum = 0u64;
                let mut spk_sum = 0u64;
                for (ts, mic_e, spk_e) in &state.energy_history {
                    if now.duration_since(*ts) <= Duration::from_millis(3500) {
                        mic_sum = mic_sum.saturating_add(*mic_e);
                        spk_sum = spk_sum.saturating_add(*spk_e);
                    }
                }
                state.utterance_channel =
                    Some(i32::from(spk_sum > mic_sum.saturating_mul(115) / 100));
            }
            let s = explicit_start.unwrap_or_else(|| state.utterance_start.unwrap_or(elapsed));
            let e = explicit_end.unwrap_or_else(|| elapsed.max(s + 0.05));
            let ch = state.utterance_channel.unwrap_or(0);
            if is_final {
                state.last_final_end = state.last_final_end.max(e);
                state.utterance_start = None;
                state.utterance_channel = None;
                state.last_interim_text.clear();
            } else {
                state.last_interim_text = text.clone();
            }
            (s, e, ch, 2)
        } else {
            let s = explicit_start.unwrap_or_default();
            let e = explicit_end.unwrap_or(s);
            (s, e, 0, 1)
        };
        drop(state);

        let speaker = value
            .get("speakerLabel")
            .or_else(|| value.get("speaker_label"))
            .and_then(serde_json::Value::as_str)
            .and_then(parse_speaker_id)
            .and_then(|speaker| i32::try_from(speaker).ok())
            .or_else(|| mix.then_some(ch_idx));

        let tokens: Vec<&str> = text.split_whitespace().collect();
        let word_count = tokens.len().max(1);
        let step = (end - start).max(0.0) / word_count as f64;
        let words = tokens
            .into_iter()
            .enumerate()
            .map(|(idx, word)| {
                let w_start = if mix && explicit_start.is_none() {
                    start + (idx as f64) * step
                } else {
                    start
                };
                let w_end = if mix && explicit_end.is_none() {
                    start + ((idx + 1) as f64) * step
                } else {
                    end
                };
                WordBuilder::new(word)
                    .start(w_start)
                    .end(w_end)
                    .speaker(speaker)
                    .build()
            })
            .collect();

        let from_finalize = is_final
            && value
                .get("finished")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false);

        let mut metadata = Metadata::default();
        if !is_final {
            metadata.extra = Some(HashMap::from([(
                PROVISIONAL_PARTIALS_EXTRA_KEY.to_string(),
                serde_json::Value::Bool(true),
            )]));
        }

        Some(StreamResponse::TranscriptResponse {
            start,
            duration: (end - start).max(0.0),
            is_final,
            speech_final: is_final,
            from_finalize,
            channel: Channel {
                alternatives: vec![Alternatives {
                    transcript: text,
                    words,
                    confidence: 1.0,
                    languages: Vec::new(),
                }],
            },
            metadata,
            channel_index: vec![ch_idx, total_channels],
        })
    }
}

fn mix_stereo_i16_and_energy(pcm: &[u8]) -> (Vec<u8>, u64, u64) {
    let usable = pcm.len() - (pcm.len() % 4);
    let mut mono = Vec::with_capacity(usable / 2);
    let mut mic_e = 0u64;
    let mut spk_e = 0u64;
    for (idx, chunk) in pcm[..usable].chunks_exact(4).enumerate() {
        let l = i16::from_le_bytes([chunk[0], chunk[1]]);
        let r = i16::from_le_bytes([chunk[2], chunk[3]]);
        let mixed = (i32::from(l) + i32::from(r))
            .clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
        mono.extend_from_slice(&mixed.to_le_bytes());
        if (idx & 3) == 0 {
            mic_e = mic_e.saturating_add(u64::from(l.unsigned_abs()));
            spk_e = spk_e.saturating_add(u64::from(r.unsigned_abs()));
        }
    }
    (mono, mic_e, spk_e)
}

fn is_cjk(c: char) -> bool {
    matches!(
        c as u32,
        0x4E00..=0x9FFF | 0x3000..=0x303F | 0xFF00..=0xFFEF | 0x3400..=0x4DBF
    )
}

fn is_punct(c: char) -> bool {
    matches!(
        c,
        '，' | '。' | '！' | '？' | '；' | '：' | '、' | ',' | '.' | '!' | '?' | ';' | ':'
    )
}

fn clean_cjk_spaces(input: &str) -> String {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let chars: Vec<char> = trimmed.chars().collect();
    let mut out = String::with_capacity(trimmed.len());
    let mut i = 0;
    while i < chars.len() {
        if chars[i].is_whitespace() {
            let prev = out.chars().last();
            let mut j = i + 1;
            while j < chars.len() && chars[j].is_whitespace() {
                j += 1;
            }
            let next = chars.get(j).copied();
            let drop_space = matches!((prev, next), (Some(p), Some(n)) if (is_cjk(p) && is_cjk(n)) || is_punct(n));
            if !drop_space && prev.is_some() && next.is_some() {
                out.push(' ');
            }
            i = j;
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_direct_and_proxy_urls() {
        let params = ListenParams {
            sample_rate: 16_000,
            languages: vec![anlg_language::ISO639::En.into()],
            ..Default::default()
        };
        let adapter = GoogleGenerativeAiAdapter::default();

        let direct = adapter.build_ws_url(
            "https://generativelanguage.googleapis.com/v1beta",
            &params,
            1,
        );
        let keyed = adapter.build_ws_url_inner(
            "https://generativelanguage.googleapis.com/v1beta",
            &params,
            Some("test-key"),
        );
        let proxy = adapter.build_ws_url(
            "https://api.anarlog.so/stt?provider=google_generative_ai",
            &params,
            1,
        );

        assert_eq!(direct.scheme(), "wss");
        assert_eq!(direct.host_str(), Some("generativelanguage.googleapis.com"));
        assert_eq!(direct.path(), WS_PATH);
        assert!(keyed.query().unwrap().contains("key=test-key"));
        assert_eq!(
            proxy.as_str().split('?').next().unwrap(),
            "wss://api.anarlog.so/stt/listen"
        );
        assert!(
            proxy
                .query()
                .unwrap()
                .contains("provider=google_generative_ai")
        );
    }

    #[test]
    fn initial_message_includes_languages_and_keywords() {
        let params = ListenParams {
            languages: vec!["en-US".parse().unwrap()],
            keywords: vec!["Anarlog".to_string()],
            model: Some("gemini-3.5-transcribe-live".to_string()),
            ..Default::default()
        };
        let Message::Text(payload) = GoogleGenerativeAiAdapter::default()
            .initial_message(None, &params, 1)
            .expect("setup message")
        else {
            panic!("expected text setup message");
        };
        let json: serde_json::Value = serde_json::from_str(&payload).unwrap();

        assert_eq!(json["setup"]["model"], "models/gemini-3.5-transcribe-live");
        assert_eq!(
            json["setup"]["generationConfig"]["responseModalities"],
            serde_json::json!(["TEXT"])
        );
        assert_eq!(
            json["setup"]["inputAudioTranscription"]["languageCodes"][0],
            "en-US"
        );
        assert_eq!(
            json["setup"]["inputAudioTranscription"]["customVocabulary"][0],
            "Anarlog"
        );
    }

    #[test]
    fn initial_message_omits_languages_when_unset() {
        let Message::Text(payload) = GoogleGenerativeAiAdapter::default()
            .initial_message(None, &ListenParams::default(), 1)
            .expect("setup message")
        else {
            panic!("expected text setup message");
        };
        let json: serde_json::Value = serde_json::from_str(&payload).unwrap();
        assert!(
            json["setup"]["inputAudioTranscription"]
                .get("languageCodes")
                .is_none()
        );
    }

    #[test]
    fn parses_interim_and_final_transcriptions() {
        let adapter = GoogleGenerativeAiAdapter::default();
        let interim = adapter
            .parse_response(r#"{"serverContent":{"interimInputTranscription":{"text":"hel"}}}"#);
        let final_event = adapter.parse_response(
            r#"{"serverContent":{"inputTranscription":{"text":"hello there","speakerLabel":"Speaker 2","startOffset":"0.10s","endOffset":"0.80s"}}}"#,
        );

        let StreamResponse::TranscriptResponse {
            is_final,
            speech_final,
            from_finalize,
            channel,
            ..
        } = &interim[0]
        else {
            panic!("expected interim transcript");
        };
        assert!(!*is_final);
        assert!(!*speech_final);
        assert!(!*from_finalize);
        assert_eq!(channel.alternatives[0].transcript, "hel");

        let StreamResponse::TranscriptResponse {
            is_final,
            speech_final,
            from_finalize,
            channel,
            start,
            duration,
            ..
        } = &final_event[0]
        else {
            panic!("expected final transcript");
        };
        assert!(*is_final);
        assert!(*speech_final);
        assert!(!*from_finalize);
        assert_eq!(channel.alternatives[0].transcript, "hello there");
        assert_eq!(channel.alternatives[0].words[0].speaker, Some(2));
        assert_eq!(*start, 0.1);
        assert!((*duration - 0.7).abs() < f64::EPSILON);

        let finalize_flush = adapter.parse_response(
            r#"{"serverContent":{"inputTranscription":{"text":"hello there","finished":true}}}"#,
        );
        let StreamResponse::TranscriptResponse { from_finalize, .. } = &finalize_flush[0] else {
            panic!("expected finalize flush");
        };
        assert!(*from_finalize);
    }

    #[test]
    fn reports_provider_errors() {
        let responses = GoogleGenerativeAiAdapter::default()
            .parse_response(r#"{"error":{"code":13,"message":"quota exceeded"}}"#);
        let StreamResponse::ErrorResponse {
            error_message,
            provider,
            ..
        } = &responses[0]
        else {
            panic!("expected error response");
        };
        assert_eq!(error_message, "quota exceeded");
        assert_eq!(provider, "google_generative_ai");
    }
}
