use crate::config::MAX_VOCAB_SIZE;
use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;

pub const TOK_MAGIC: &[u8; 4] = b"OTOK";
pub const MAX_TOKEN_BYTES: usize = 8192;

#[derive(Clone)]
pub struct BpeTokenizer {
    pub vocab: Vec<Vec<u8>>,
    pub merges: Vec<(u32, u32, u32)>,
    pub bos_id: u32,
    pub eos_id: u32,
    /// Optional exact-token lookup map used when loading GGUF vocabularies directly.
    token_to_id: HashMap<Vec<u8>, u32>,
    /// True only for `OTOK` (`tokenizer.bin`) where token IDs `0..255` map directly to raw bytes.
    is_byte_vocab: bool,
    /// True when the GGUF vocabulary uses GPT-2 `bytes_to_unicode` encoding (`Ġ`, `Ċ`, etc.).
    uses_gpt2_bytes: bool,
    /// True when SentencePiece `▁` (`U+2581`) represents spaces.
    has_sp_space: bool,
    /// True when `Ġ` (`U+0120`) represents spaces in non-full-GPT2 test/mini vocabs.
    has_gpt2_space: bool,
    /// Priority-ranked BPE merge table `(a, b) -> (rank, merged_id)` for GGUF BPE encoding.
    merge_ranks: HashMap<(u32, u32), (usize, u32)>,
    /// SentencePiece `<0xXX>` byte-fallback token IDs.
    byte_fallback_ids: [Option<u32>; 256],
    /// GPT-2 single-byte unicode token IDs.
    gpt2_byte_ids: [Option<u32>; 256],
    /// Special tokens matched atomically before BPE/greedy segmentation (longest first).
    special_tokens: Vec<(Vec<u8>, u32)>,
    /// Optional fallback unknown token ID for GGUF vocabs missing byte-fallback tokens.
    unk_id: Option<u32>,
    /// Longest byte length among vocab entries (used to bound greedy longest-match fallback).
    max_token_len: usize,
}

#[inline]
fn parse_sp_byte_token(bytes: &[u8]) -> Option<u8> {
    if bytes.len() != 6 || &bytes[0..3] != b"<0x" || bytes[5] != b'>' {
        return None;
    }
    let hex = std::str::from_utf8(&bytes[3..5]).ok()?;
    u8::from_str_radix(hex, 16).ok()
}

#[inline]
fn gpt2_byte_to_char(b: u8) -> char {
    if (33..=126).contains(&b) || (161..=172).contains(&b) || b >= 174 {
        b as char
    } else if b < 33 {
        char::from_u32(256 + b as u32).unwrap()
    } else if b <= 160 {
        char::from_u32(256 + 33 + (b - 127) as u32).unwrap()
    } else {
        char::from_u32(256 + 67).unwrap()
    }
}

#[inline]
fn gpt2_char_to_byte(ch: char) -> Option<u8> {
    let code = ch as u32;
    if (33..=126).contains(&code) || (161..=172).contains(&code) || (174..=255).contains(&code) {
        Some(code as u8)
    } else if (256..=288).contains(&code) {
        Some((code - 256) as u8)
    } else if (289..=322).contains(&code) {
        Some((code - 289 + 127) as u8)
    } else if code == 323 {
        Some(173)
    } else {
        None
    }
}

#[inline]
fn is_special_token_literal(s: &str) -> bool {
    (s.len() >= 5 && s.starts_with("<|") && s.ends_with("|>"))
        || matches!(
            s,
            "<s>" | "</s>" | "<bos>" | "<eos>" | "<unk>" | "<start_of_turn>" | "<end_of_turn>"
        )
}

fn resolve_gguf_merge_pair(
    entry: &str,
    token_to_id: &HashMap<Vec<u8>, u32>,
    vocab_len: usize,
) -> Option<(u32, u32, u32)> {
    let (left, right) = entry.split_once(' ')?;
    let &a = token_to_id.get(left.as_bytes())?;
    let &b = token_to_id.get(right.as_bytes())?;
    let mut merged = Vec::with_capacity(left.len() + right.len());
    merged.extend_from_slice(left.as_bytes());
    merged.extend_from_slice(right.as_bytes());
    let &new_id = token_to_id.get(&merged)?;
    if (a as usize) < vocab_len && (b as usize) < vocab_len && (new_id as usize) < vocab_len {
        Some((a, b, new_id))
    } else {
        None
    }
}

impl BpeTokenizer {
    pub fn from_gguf_vocab(tokens: Vec<Vec<u8>>, bos_id: u32, eos_id: u32) -> Self {
        Self::from_gguf_metadata(tokens, &[], None, bos_id, eos_id, None)
    }

    pub fn from_gguf_metadata(
        tokens: Vec<Vec<u8>>,
        raw_merges: &[String],
        model_kind: Option<&str>,
        bos_id: u32,
        eos_id: u32,
        unk_id: Option<u32>,
    ) -> Self {
        let vocab_len = tokens.len();
        let mut token_to_id = HashMap::with_capacity(vocab_len);
        let mut byte_fallback_ids = [None; 256];
        let mut special_tokens = Vec::new();
        let mut has_sp_prefix = false;
        let mut has_gpt2_prefix = false;
        let mut max_token_len = 1usize;

        for (i, t) in tokens.iter().enumerate() {
            let id = i as u32;
            token_to_id.entry(t.clone()).or_insert(id);
            max_token_len = max_token_len.max(t.len().min(MAX_TOKEN_BYTES));
            if t.starts_with("\u{2581}".as_bytes()) {
                has_sp_prefix = true;
            }
            if t.starts_with("\u{0120}".as_bytes()) {
                has_gpt2_prefix = true;
            }
            if let Some(b) = parse_sp_byte_token(t) {
                if byte_fallback_ids[b as usize].is_none() {
                    byte_fallback_ids[b as usize] = Some(id);
                }
            }
            if let Ok(s) = std::str::from_utf8(t) {
                if is_special_token_literal(s) {
                    special_tokens.push((t.clone(), id));
                }
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let mut gpt2_byte_ids = [None; 256];
        let mut char_buf = [0u8; 4];
        for (b, slot) in gpt2_byte_ids.iter_mut().enumerate() {
            let ch = gpt2_byte_to_char(b as u8);
            let encoded = ch.encode_utf8(&mut char_buf).as_bytes();
            *slot = token_to_id.get(encoded).copied();
        }

        let has_sp_space =
            token_to_id.contains_key("\u{2581}".as_bytes()) || has_sp_prefix;
        let has_gpt2_space =
            token_to_id.contains_key("\u{0120}".as_bytes()) || has_gpt2_prefix;
        let uses_gpt2_bytes = matches!(model_kind, Some(k) if k.eq_ignore_ascii_case("gpt2"))
            || (!has_sp_space
                && byte_fallback_ids.iter().all(|id| id.is_none())
                && token_to_id.contains_key("\u{0120}".as_bytes())
                && (token_to_id.contains_key("\u{010A}".as_bytes())
                    || token_to_id.contains_key("\u{0100}".as_bytes())));

        let resolved_unk = unk_id
            .filter(|&id| (id as usize) < vocab_len)
            .or_else(|| token_to_id.get(b"<unk>".as_slice()).copied());

        let mut merges = Vec::with_capacity(raw_merges.len());
        let mut merge_ranks = HashMap::with_capacity(raw_merges.len());
        for (rank, entry) in raw_merges.iter().enumerate() {
            if let Some((a, b, new_id)) = resolve_gguf_merge_pair(entry, &token_to_id, vocab_len) {
                merges.push((a, b, new_id));
                merge_ranks.entry((a, b)).or_insert((rank, new_id));
            }
        }

        Self {
            vocab: tokens,
            merges,
            bos_id,
            eos_id,
            token_to_id,
            is_byte_vocab: false,
            uses_gpt2_bytes,
            has_sp_space,
            has_gpt2_space,
            merge_ranks,
            byte_fallback_ids,
            gpt2_byte_ids,
            special_tokens,
            unk_id: resolved_unk,
            max_token_len,
        }
    }

    pub fn validate_for_vocab_size(&self, model_vocab_size: usize) -> io::Result<()> {
        if self.vocab.is_empty() || model_vocab_size == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Empty vocabulary"));
        }
        if self.vocab.len() > model_vocab_size {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Tokenizer vocabulary exceeds model embedding rows",
            ));
        }
        if (self.bos_id as usize) >= model_vocab_size {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Tokenizer bos_id out of model vocabulary bounds",
            ));
        }
        for &(a, b, new_id) in &self.merges {
            if (a as usize) >= model_vocab_size
                || (b as usize) >= model_vocab_size
                || (new_id as usize) >= model_vocab_size
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Tokenizer BPE merge ID out of model vocabulary bounds",
                ));
            }
        }
        Ok(())
    }

    pub fn load<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let file = File::open(path)?;
        let file_len = usize::try_from(file.metadata()?.len()).unwrap_or(usize::MAX);
        if file_len < 20 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "Tokenizer file truncated",
            ));
        }
        let mut remaining = file_len - 20;
        let mut r = BufReader::new(file);
        let mut header = [0u8; 20];
        r.read_exact(&mut header)?;
        if &header[0..4] != TOK_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid tokenizer magic (expected OTOK)",
            ));
        }
        let vocab_size = u32::from_le_bytes(header[4..8].try_into().unwrap()) as usize;
        let bos_id = u32::from_le_bytes(header[8..12].try_into().unwrap());
        let eos_id = u32::from_le_bytes(header[12..16].try_into().unwrap());
        let num_merges = u32::from_le_bytes(header[16..20].try_into().unwrap()) as usize;

        if vocab_size == 0 || vocab_size > MAX_VOCAB_SIZE || vocab_size > remaining / 4 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Tokenizer vocab_size invalid or exceeds file size",
            ));
        }
        if num_merges > MAX_VOCAB_SIZE || num_merges > remaining / 12 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Tokenizer num_merges invalid or exceeds file size",
            ));
        }

        let mut vocab = Vec::with_capacity(vocab_size);
        let mut len_buf = [0u8; 4];
        for _ in 0..vocab_size {
            if remaining < 4 {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "Truncated vocab entry"));
            }
            remaining -= 4;
            r.read_exact(&mut len_buf)?;
            let len = u32::from_le_bytes(len_buf) as usize;
            if len > MAX_TOKEN_BYTES || len > remaining {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Tokenizer entry length invalid or exceeds file bounds",
                ));
            }
            remaining -= len;
            let mut bytes = vec![0u8; len];
            r.read_exact(&mut bytes)?;
            vocab.push(bytes);
        }

        if num_merges.saturating_mul(12) > remaining {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "Tokenizer merges exceed file size",
            ));
        }
        let mut merges = Vec::with_capacity(num_merges);
        let mut m_buf = [0u8; 12];
        for _ in 0..num_merges {
            r.read_exact(&mut m_buf)?;
            let a = u32::from_le_bytes(m_buf[0..4].try_into().unwrap());
            let b = u32::from_le_bytes(m_buf[4..8].try_into().unwrap());
            let new_id = u32::from_le_bytes(m_buf[8..12].try_into().unwrap());
            merges.push((a, b, new_id));
        }

        let tok = Self {
            vocab,
            merges,
            bos_id,
            eos_id,
            token_to_id: HashMap::new(),
            is_byte_vocab: true,
            uses_gpt2_bytes: false,
            has_sp_space: false,
            has_gpt2_space: false,
            merge_ranks: HashMap::new(),
            byte_fallback_ids: [None; 256],
            gpt2_byte_ids: [None; 256],
            special_tokens: Vec::new(),
            unk_id: None,
            max_token_len: MAX_TOKEN_BYTES,
        };
        tok.validate_for_vocab_size(vocab_size)?;
        Ok(tok)
    }

    #[inline]
    fn push_fallback_byte(&self, b: u8, out: &mut Vec<u32>) {
        let vocab_len = self.vocab.len();
        if let Some(id) = self.byte_fallback_ids[b as usize] {
            if (id as usize) < vocab_len {
                out.push(id);
                return;
            }
        }
        if let Some(id) = self.gpt2_byte_ids[b as usize] {
            if (id as usize) < vocab_len {
                out.push(id);
                return;
            }
        }
        if let Some(&id) = self.token_to_id.get(&[b][..]) {
            if (id as usize) < vocab_len {
                out.push(id);
                return;
            }
        }
        if let Some(unk) = self.unk_id {
            if (unk as usize) < vocab_len {
                out.push(unk);
            }
        }
    }

    fn apply_bpe_merges(&self, mut cur: Vec<u32>) -> Vec<u32> {
        let vocab_len = self.vocab.len();
        while cur.len() >= 2 {
            let mut best: Option<(usize, u32, u32, u32)> = None;
            for pair in cur.windows(2) {
                if let Some(&(rank, new_id)) = self.merge_ranks.get(&(pair[0], pair[1])) {
                    if (new_id as usize) < vocab_len
                        && best.map_or(true, |(best_rank, ..)| rank < best_rank)
                    {
                        best = Some((rank, pair[0], pair[1], new_id));
                    }
                }
            }
            let Some((_, best_a, best_b, new_id)) = best else {
                break;
            };
            let mut next = Vec::with_capacity(cur.len());
            let mut i = 0;
            while i < cur.len() {
                if i + 1 < cur.len() && cur[i] == best_a && cur[i + 1] == best_b {
                    next.push(new_id);
                    i += 2;
                } else {
                    next.push(cur[i]);
                    i += 1;
                }
            }
            cur = next;
        }
        cur
    }

    fn encode_gguf_segment(&self, segment: &str, out: &mut Vec<u32>) {
        if segment.is_empty() {
            return;
        }
        let vocab_len = self.vocab.len();

        if !self.merge_ranks.is_empty() {
            let mut cur = Vec::with_capacity(segment.len());
            if self.uses_gpt2_bytes {
                for &b in segment.as_bytes() {
                    if let Some(id) = self.gpt2_byte_ids[b as usize] {
                        if (id as usize) < vocab_len {
                            cur.push(id);
                            continue;
                        }
                    }
                    self.push_fallback_byte(b, &mut cur);
                }
            } else {
                let mut char_buf = [0u8; 4];
                for ch in segment.chars() {
                    if ch == ' ' && (self.has_sp_space || self.has_gpt2_space) {
                        let marker = if self.has_sp_space {
                            "\u{2581}"
                        } else {
                            "\u{0120}"
                        };
                        if let Some(&id) = self.token_to_id.get(marker.as_bytes()) {
                            if (id as usize) < vocab_len {
                                cur.push(id);
                                continue;
                            }
                        }
                        self.push_fallback_byte(b' ', &mut cur);
                    } else {
                        let utf8 = ch.encode_utf8(&mut char_buf).as_bytes();
                        if let Some(&id) = self.token_to_id.get(utf8) {
                            if (id as usize) < vocab_len {
                                cur.push(id);
                                continue;
                            }
                        }
                        for &b in utf8 {
                            self.push_fallback_byte(b, &mut cur);
                        }
                    }
                }
            }
            out.extend(self.apply_bpe_merges(cur));
            return;
        }

        // Greedy longest-match fallback for GGUF vocabs without explicit `tokenizer.ggml.merges`.
        let norm_owned: String;
        let norm: &str = if self.uses_gpt2_bytes {
            norm_owned = segment.bytes().map(gpt2_byte_to_char).collect();
            &norm_owned
        } else if self.has_sp_space {
            norm_owned = segment.replace(' ', "\u{2581}");
            &norm_owned
        } else if self.has_gpt2_space {
            norm_owned = segment.replace(' ', "\u{0120}");
            &norm_owned
        } else {
            segment
        };

        let src = norm.as_bytes();
        let mut i = 0;
        while i < src.len() {
            let max_len = (src.len() - i).min(self.max_token_len);
            let mut matched = None;
            for len in (1..=max_len).rev() {
                if let Some(&id) = self.token_to_id.get(&src[i..i + len]) {
                    if (id as usize) < vocab_len {
                        matched = Some((id, len));
                        break;
                    }
                }
            }
            if let Some((id, len)) = matched {
                out.push(id);
                i += len;
            } else if norm.is_char_boundary(i) {
                let ch = norm[i..].chars().next().unwrap();
                if self.uses_gpt2_bytes {
                    if let Some(raw_b) = gpt2_char_to_byte(ch) {
                        self.push_fallback_byte(raw_b, out);
                    } else {
                        let mut char_buf = [0u8; 4];
                        for &b in ch.encode_utf8(&mut char_buf).as_bytes() {
                            self.push_fallback_byte(b, out);
                        }
                    }
                } else if (ch == '\u{2581}' && self.has_sp_space)
                    || (ch == '\u{0120}' && self.has_gpt2_space)
                {
                    self.push_fallback_byte(b' ', out);
                } else {
                    let mut char_buf = [0u8; 4];
                    for &b in ch.encode_utf8(&mut char_buf).as_bytes() {
                        self.push_fallback_byte(b, out);
                    }
                }
                i += ch.len_utf8();
            } else {
                self.push_fallback_byte(src[i], out);
                i += 1;
            }
        }
    }

    fn encode_gguf(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        if self.special_tokens.is_empty() {
            self.encode_gguf_segment(text, &mut out);
            return out;
        }
        let bytes = text.as_bytes();
        let mut i = 0usize;
        let mut seg_start = 0usize;
        while i < bytes.len() {
            let mut found_special = None;
            if text.is_char_boundary(i) {
                for (tok_bytes, tok_id) in &self.special_tokens {
                    let end = i + tok_bytes.len();
                    if end <= bytes.len()
                        && bytes[i..end] == tok_bytes[..]
                        && text.is_char_boundary(end)
                    {
                        found_special = Some((*tok_id, tok_bytes.len()));
                        break;
                    }
                }
            }
            if let Some((tok_id, len)) = found_special {
                self.encode_gguf_segment(&text[seg_start..i], &mut out);
                out.push(tok_id);
                i += len;
                seg_start = i;
            } else {
                i += 1;
            }
        }
        self.encode_gguf_segment(&text[seg_start..], &mut out);
        out
    }

    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let vocab_len = self.vocab.len();
        if vocab_len == 0 {
            return Vec::new();
        }
        let mut ids = if self.is_byte_vocab {
            let mut cur: Vec<u32> = text
                .as_bytes()
                .iter()
                .map(|&b| ((b as usize).min(vocab_len - 1)) as u32)
                .collect();
            for &(a, b, new_id) in &self.merges {
                if (new_id as usize) >= vocab_len {
                    continue;
                }
                if cur.len() < 2 {
                    break;
                }
                let mut i = 0;
                let mut next = Vec::with_capacity(cur.len());
                let mut changed = false;
                while i < cur.len() {
                    if i + 1 < cur.len() && cur[i] == a && cur[i + 1] == b {
                        next.push(new_id);
                        i += 2;
                        changed = true;
                    } else {
                        next.push(cur[i]);
                        i += 1;
                    }
                }
                if changed {
                    cur = next;
                }
            }
            cur
        } else {
            self.encode_gguf(text)
        };

        if add_bos && (self.bos_id as usize) < vocab_len {
            let mut with_bos = Vec::with_capacity(ids.len() + 1);
            with_bos.push(self.bos_id);
            with_bos.append(&mut ids);
            with_bos
        } else {
            ids
        }
    }

    pub fn decode_token(&self, id: u32) -> String {
        if id == self.bos_id || id == self.eos_id {
            return String::new();
        }
        match self.vocab.get(id as usize) {
            Some(bytes) => {
                if !self.is_byte_vocab {
                    if let Some(b) = parse_sp_byte_token(bytes) {
                        return String::from_utf8_lossy(&[b]).into_owned();
                    }
                    if self.uses_gpt2_bytes {
                        if let Ok(s) = std::str::from_utf8(bytes) {
                            if !is_special_token_literal(s) && s.chars().all(|c| gpt2_char_to_byte(c).is_some()) {
                                let raw: Vec<u8> = s
                                    .chars()
                                    .filter_map(gpt2_char_to_byte)
                                    .collect();
                                return String::from_utf8_lossy(&raw).into_owned();
                            }
                        }
                    }
                }
                String::from_utf8_lossy(bytes)
                    .replace('\u{2581}', " ")
                    .replace('\u{0120}', " ")
            }
            None => String::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpt2_byte_unicode_bijection_round_trips_all_bytes() {
        let mut seen = std::collections::HashSet::new();
        for b in 0u8..=255u8 {
            let ch = gpt2_byte_to_char(b);
            assert!(seen.insert(ch), "duplicate unicode char for byte {}", b);
            assert_eq!(gpt2_char_to_byte(ch), Some(b));
        }
    }

    #[test]
    fn gguf_bpe_merges_respect_rank_priority_and_byte_fallback_for_hindi_and_newlines() {
        // Put arbitrary filler words at IDs 0..255 so any bug mapping raw bytes 0x0A/0xE0 directly
        // to token IDs 10/224 is immediately caught.
        let mut tokens: Vec<Vec<u8>> = (0..260).map(|i| format!("filler_{}", i).into_bytes()).collect();
        tokens[0] = b"<unk>".to_vec();
        tokens[1] = b"<s>".to_vec();
        tokens[2] = b"</s>".to_vec();
        tokens.push(b"<0x0A>".to_vec()); // 260
        tokens.push(b"<0xE0>".to_vec()); // 261
        tokens.push(b"<0xA4>".to_vec()); // 262
        tokens.push(b"<0xA8>".to_vec()); // 263
        tokens.push("\u{2581}".as_bytes().to_vec()); // 264
        tokens.push(b"a".to_vec()); // 265
        tokens.push(b"b".to_vec()); // 266
        tokens.push(b"c".to_vec()); // 267
        tokens.push(b"ab".to_vec()); // 268
        tokens.push(b"bc".to_vec()); // 269
        tokens.push(b"abc".to_vec()); // 270
        tokens.push("\u{2581}abc".as_bytes().to_vec()); // 271

        // Higher-priority merge is "b c" -> "bc", then "a bc" -> "abc", plus lower-rank "a b" -> "ab".
        let merges = vec![
            "b c".to_string(),
            "a bc".to_string(),
            "a b".to_string(),
            "\u{2581} abc".to_string(),
        ];

        let tok = BpeTokenizer::from_gguf_metadata(tokens, &merges, Some("llama"), 1, 2, Some(0));

        // Merge priority check: "abc" must merge b+c -> bc, then a+bc -> abc (id 270), not ab+c.
        let ids_abc = tok.encode(" abc", true);
        assert_eq!(ids_abc, vec![1, 271]);

        // Newline + Devanagari 'न' (UTF-8: E0 A4 A8) must map to <0x0A> and <0xE0><0xA4><0xA8>, never 10 or 224.
        let ids_hindi = tok.encode("\nन", false);
        assert_eq!(ids_hindi, vec![260, 261, 262, 263]);
        assert_eq!(tok.decode_token(260), "\n");
    }

    #[test]
    fn gguf_gpt2_byte_level_encodes_and_decodes_multibyte_text() {
        let mut tokens: Vec<Vec<u8>> = Vec::new();
        tokens.push(b"<|begin_of_text|>".to_vec()); // 0
        tokens.push(b"<|end_of_text|>".to_vec());   // 1
        for b in 0u8..=255u8 {
            tokens.push(gpt2_byte_to_char(b).to_string().into_bytes()); // 2..=257
        }
        tokens.push("\u{0120}h".as_bytes().to_vec()); // 258
        tokens.push("\u{0120}hi".as_bytes().to_vec()); // 259
        // Merged Hindi character 'न' (bytes E0 A4 A8 mapped as GPT-2 chars à ¤ ¨).
        let hindi_gpt2: String = "न".as_bytes().iter().map(|&b| gpt2_byte_to_char(b)).collect();
        tokens.push(hindi_gpt2.as_bytes().to_vec()); // 260

        let merges = vec![
            "\u{0120} h".to_string(),
            "\u{0120}h i".to_string(),
        ];
        let tok = BpeTokenizer::from_gguf_metadata(tokens, &merges, Some("gpt2"), 0, 1, None);
        assert_eq!(tok.encode(" hi", false), vec![259]);
        assert_eq!(tok.decode_token(259), " hi");

        let encoded = tok.encode(" \nन", false);
        assert_eq!(
            encoded,
            vec![2 + 0x20, 2 + 0x0A, 2 + 0xE0, 2 + 0xA4, 2 + 0xA8]
        );
        let decoded_ascii: String = tok
            .encode(" \n", false)
            .iter()
            .map(|&id| tok.decode_token(id))
            .collect();
        assert_eq!(decoded_ascii, " \n");

        // Verify merged Hindi GPT-2 token decodes cleanly to "न".
        assert_eq!(tok.decode_token(260), "न");
    }

    #[test]
    fn gguf_without_merges_handles_long_tokens_and_never_uses_raw_byte_ids() {
        let mut tokens: Vec<Vec<u8>> = (0..16).map(|i| format!("pad_{}", i).into_bytes()).collect();
        tokens[0] = b"<unk>".to_vec();
        tokens[1] = b"<s>".to_vec();
        tokens[2] = b"</s>".to_vec();
        tokens[3] = b"<0x0A>".to_vec();
        tokens[4] = b"abcdefghijklmnopqrstuvwxyz0123456789_longtoken".to_vec(); // 46 bytes > 32
        let tok = BpeTokenizer::from_gguf_vocab(tokens, 1, 2);

        let ids = tok.encode("abcdefghijklmnopqrstuvwxyz0123456789_longtoken\nन", false);
        // Long token (>32 chars) matches atomically, '\n' uses <0x0A>, missing 'न' falls back to <unk> (0) x3.
        assert_eq!(ids, vec![4, 3, 0, 0, 0]);
    }
}
