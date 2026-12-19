//! Compact memory-mapped BPE tokenizer (`tokenizer.eg2tok`) for EmbeddingGemma 2.
//!
//! Eliminates HuggingFace `tokenizers`' ~105-136 MB steady RSS (~315 MB parse peak) and ~800-1300 ms
//! startup time by storing only what BPE encoding actually needs in two flat mmap'd open-addressed
//! tables (512 KB single-char table + 16 MB merge-pair table, `MADV_RANDOM`):
//!   - Cold load: <1 ms
//!   - Steady-state RSS for voice utterances: ~2-5 MB (max 16.5 MB if every merge is touched)
//!   - Exact L0 token-ID parity with `tokenizers::Tokenizer` verified by unit tests.

use anyhow::{Context, Result, anyhow, bail, ensure};
use memmap2::{Advice, Mmap, MmapOptions};
use serde_json::Value;
use std::collections::HashMap;
use std::fs::File;
use std::io::Write;
use std::path::Path;

const MAGIC: &[u8; 8] = b"EG2TOK01";
const CHAR_CAP: usize = 1 << 16; // 65,536 slots for 19,227 single-char tokens (<30% load)
const MERGE_CAP: usize = 1 << 20; // 1,048,576 slots for 514,906 merges (<50% load)
const EMPTY_U32: u32 = u32::MAX;
const EMPTY_U64: u64 = u64::MAX;

#[inline(always)]
fn hash_u32(mut x: u32) -> usize {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x as usize
}

#[inline(always)]
fn hash_u64(mut x: u64) -> usize {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    x as usize
}

pub struct FastTokenizer {
    mmap: Mmap,
    bos_id: u32,
    eos_id: u32,
    byte_base: u32,
    char_off: usize,
    char_mask: usize,
    merge_off: usize,
    merge_mask: usize,
    specials: Vec<(String, u32)>,
    max_length: usize,
}

impl std::fmt::Debug for FastTokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FastTokenizer")
            .field("bos_id", &self.bos_id)
            .field("eos_id", &self.eos_id)
            .field("max_length", &self.max_length)
            .finish()
    }
}

impl FastTokenizer {
    /// Compile `tokenizer.json` into a compact binary `dst` (`tokenizer.eg2tok`).
    pub(crate) fn build_from_json(json_path: &Path, dst: &Path) -> Result<()> {
        let raw = std::fs::read(json_path).with_context(|| format!("read {}", json_path.display()))?;
        let doc: Value = serde_json::from_slice(&raw)?;
        let model = &doc["model"];
        ensure!(model["type"].as_str() == Some("BPE"), "FastTokenizer requires BPE model");

        let vocab_obj = model["vocab"].as_object().context("model.vocab")?;
        let mut vocab: HashMap<&str, u32> = HashMap::with_capacity(vocab_obj.len());
        for (k, v) in vocab_obj {
            vocab.insert(k.as_str(), v.as_u64().context("vocab id")? as u32);
        }

        let bos_id = *vocab.get("<bos>").context("missing <bos>")?;
        let eos_id = *vocab.get("<eos>").context("missing <eos>")?;
        let byte_base = *vocab.get("<0x00>").context("missing <0x00>")?;
        for b in 0u32..256 {
            let s = format!("<0x{b:02X}>");
            ensure!(vocab.get(s.as_str()).copied() == Some(byte_base + b), "non-contiguous byte fallback at {s}");
        }

        // Special added tokens (longest first for deterministic leftmost-longest matching)
        let mut specials: Vec<(String, u32)> = Vec::new();
        if let Some(arr) = doc["added_tokens"].as_array() {
            for item in arr {
                let content = item["content"].as_str().context("added_token.content")?.to_string();
                let id = item["id"].as_u64().context("added_token.id")? as u32;
                specials.push((content, id));
            }
        }
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));

        // Build single-char open-addressed table: [key_char: u32, tok_id: u32]
        let mut char_tbl = vec![[EMPTY_U32, EMPTY_U32]; CHAR_CAP];
        let cmask = CHAR_CAP - 1;
        for (&tok, &id) in &vocab {
            let mut it = tok.chars();
            if let (Some(ch), None) = (it.next(), it.next()) {
                let key = ch as u32;
                let mut slot = hash_u32(key) & cmask;
                while char_tbl[slot][0] != EMPTY_U32 {
                    slot = (slot + 1) & cmask;
                }
                char_tbl[slot] = [key, id];
            }
        }

        // Build merge-pair open-addressed table: [pair_key: u64, rank: u32, merged_id: u32]
        let merges = model["merges"].as_array().context("model.merges")?;
        let mut merge_tbl = vec![(EMPTY_U64, 0u32, 0u32); MERGE_CAP];
        let mmask = MERGE_CAP - 1;
        let mut merged_buf = String::with_capacity(64);
        for (rank, m) in merges.iter().enumerate() {
            let (a_s, b_s) = if let Some(pair) = m.as_array() {
                (pair[0].as_str().context("merge[0]")?, pair[1].as_str().context("merge[1]")?)
            } else if let Some(s) = m.as_str() {
                s.split_once(' ').context("merge str")?
            } else {
                bail!("unexpected merge entry");
            };
            let a_id = *vocab.get(a_s).with_context(|| format!("missing merge left {a_s:?}"))?;
            let b_id = *vocab.get(b_s).with_context(|| format!("missing merge right {b_s:?}"))?;
            merged_buf.clear();
            merged_buf.push_str(a_s);
            merged_buf.push_str(b_s);
            let m_id = *vocab.get(merged_buf.as_str()).with_context(|| format!("missing merged {merged_buf:?}"))?;
            let key = ((a_id as u64) << 32) | (b_id as u64);
            let mut slot = hash_u64(key) & mmask;
            while merge_tbl[slot].0 != EMPTY_U64 && merge_tbl[slot].0 != key {
                slot = (slot + 1) & mmask;
            }
            if merge_tbl[slot].0 == EMPTY_U64 {
                merge_tbl[slot] = (key, rank as u32, m_id);
            }
        }

        // Serialize to binary file
        let mut out = File::create(dst)?;
        out.write_all(MAGIC)?;
        out.write_all(&bos_id.to_le_bytes())?;
        out.write_all(&eos_id.to_le_bytes())?;
        out.write_all(&byte_base.to_le_bytes())?;
        out.write_all(&(CHAR_CAP as u32).to_le_bytes())?;
        out.write_all(&(MERGE_CAP as u32).to_le_bytes())?;
        out.write_all(&(specials.len() as u32).to_le_bytes())?;

        // Special tokens section
        let mut sp_bytes = Vec::new();
        for (s, id) in &specials {
            sp_bytes.extend_from_slice(&id.to_le_bytes());
            sp_bytes.extend_from_slice(&(s.len() as u32).to_le_bytes());
            sp_bytes.extend_from_slice(s.as_bytes());
        }
        while !sp_bytes.len().is_multiple_of(8) {
            sp_bytes.push(0);
        }
        out.write_all(&(sp_bytes.len() as u32).to_le_bytes())?;
        out.write_all(&sp_bytes)?;

        // Single-char table
        for [k, v] in &char_tbl {
            out.write_all(&k.to_le_bytes())?;
            out.write_all(&v.to_le_bytes())?;
        }
        // Merge table
        for &(k, r, m) in &merge_tbl {
            out.write_all(&k.to_le_bytes())?;
            out.write_all(&r.to_le_bytes())?;
            out.write_all(&m.to_le_bytes())?;
        }
        out.flush()?;
        Ok(())
    }

    pub fn load(path: &Path, max_length: usize) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        // SAFETY: binary tokenizer cache is read-only.
        let mmap = unsafe { MmapOptions::new().map(&file)? };
        let _ = mmap.advise(Advice::Random);
        ensure!(mmap.len() >= 36 && &mmap[0..8] == MAGIC, "invalid tokenizer.eg2tok header");
        let rd32 = |off: usize| u32::from_le_bytes(mmap[off..off + 4].try_into().unwrap());
        let bos_id = rd32(8);
        let eos_id = rd32(12);
        let byte_base = rd32(16);
        let char_cap = rd32(20) as usize;
        let merge_cap = rd32(24) as usize;
        let n_special = rd32(28) as usize;
        let sp_len = rd32(32) as usize;
        ensure!(char_cap.is_power_of_two() && merge_cap.is_power_of_two(), "bad table caps");

        let mut specials = Vec::with_capacity(n_special);
        let mut p = 36;
        for _ in 0..n_special {
            let id = rd32(p);
            let slen = rd32(p + 4) as usize;
            p += 8;
            let s = std::str::from_utf8(&mmap[p..p + slen])?.to_string();
            p += slen;
            specials.push((s, id));
        }
        let char_off = 36 + sp_len;
        let merge_off = char_off + char_cap * 8;
        ensure!(mmap.len() == merge_off + merge_cap * 16, "truncated tokenizer.eg2tok");
        Ok(Self {
            mmap,
            bos_id,
            eos_id,
            byte_base,
            char_off,
            char_mask: char_cap - 1,
            merge_off,
            merge_mask: merge_cap - 1,
            specials,
            max_length,
        })
    }

    #[inline(always)]
    fn lookup_char(&self, ch: char) -> Option<u32> {
        let key = ch as u32;
        let mut slot = hash_u32(key) & self.char_mask;
        let buf = &self.mmap[self.char_off..];
        loop {
            let off = slot * 8;
            let k = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
            if k == key {
                return Some(u32::from_le_bytes(buf[off + 4..off + 8].try_into().unwrap()));
            }
            if k == EMPTY_U32 {
                return None;
            }
            slot = (slot + 1) & self.char_mask;
        }
    }

    #[inline(always)]
    fn lookup_merge(&self, a: u32, b: u32) -> Option<(u32, u32)> {
        let key = ((a as u64) << 32) | (b as u64);
        let mut slot = hash_u64(key) & self.merge_mask;
        let buf = &self.mmap[self.merge_off..];
        loop {
            let off = slot * 16;
            let k = u64::from_le_bytes(buf[off..off + 8].try_into().unwrap());
            if k == key {
                let rank = u32::from_le_bytes(buf[off + 8..off + 12].try_into().unwrap());
                let mid = u32::from_le_bytes(buf[off + 12..off + 16].try_into().unwrap());
                return Some((rank, mid));
            }
            if k == EMPTY_U64 {
                return None;
            }
            slot = (slot + 1) & self.merge_mask;
        }
    }

    fn encode_bpe_segment(&self, seg: &str, out: &mut Vec<u32>) {
        if seg.is_empty() {
            return;
        }
        // Normalizer: Replace(" " -> "▁")
        let mut ids: Vec<u32> = Vec::with_capacity(seg.len());
        let mut utf8 = [0u8; 4];
        for ch in seg.chars() {
            let mapped = if ch == ' ' { '\u{2581}' } else { ch };
            if let Some(id) = self.lookup_char(mapped) {
                ids.push(id);
            } else {
                for &b in mapped.encode_utf8(&mut utf8).as_bytes() {
                    ids.push(self.byte_base + b as u32);
                }
            }
        }
        if ids.len() < 2 {
            out.extend_from_slice(&ids);
            return;
        }
        // Standard greedy min-rank BPE merge loop (exact match to HF tokenizers word.merge_all)
        // Doubly-linked list + binary min-heap for O(N log N) even on long 1024-token strings.
        let n = ids.len();
        let mut prev: Vec<i32> = (0..n).map(|i| i as i32 - 1).collect();
        let mut next: Vec<i32> = (0..n).map(|i| if i + 1 < n { i as i32 + 1 } else { -1 }).collect();
        let mut alive = vec![true; n];

        use std::cmp::Reverse;
        use std::collections::BinaryHeap;
        // Heap entries: Reverse((rank, left_idx, right_idx, merged_id))
        let mut heap: BinaryHeap<Reverse<(u32, usize, usize, u32)>> = BinaryHeap::with_capacity(n);
        for i in 0..n - 1 {
            if let Some((rank, mid)) = self.lookup_merge(ids[i], ids[i + 1]) {
                heap.push(Reverse((rank, i, i + 1, mid)));
            }
        }
        while let Some(Reverse((_rank, i, j, mid))) = heap.pop() {
            if !alive[i] || !alive[j] || next[i] != j as i32 {
                continue;
            }
            // Re-verify merge still matches current ids[i], ids[j]
            let Some((_, cur_mid)) = self.lookup_merge(ids[i], ids[j]) else { continue };
            if cur_mid != mid {
                continue;
            }
            ids[i] = mid;
            alive[j] = false;
            let nj = next[j];
            next[i] = nj;
            if nj >= 0 {
                prev[nj as usize] = i as i32;
            }
            if prev[i] >= 0 {
                let pi = prev[i] as usize;
                if let Some((r, m)) = self.lookup_merge(ids[pi], ids[i]) {
                    heap.push(Reverse((r, pi, i, m)));
                }
            }
            if nj >= 0 {
                let nju = nj as usize;
                if let Some((r, m)) = self.lookup_merge(ids[i], ids[nju]) {
                    heap.push(Reverse((r, i, nju, m)));
                }
            }
        }
        let mut cur = 0i32;
        while cur >= 0 {
            let u = cur as usize;
            if alive[u] {
                out.push(ids[u]);
            }
            cur = next[u];
        }
    }

    pub(crate) fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        out.push(self.bos_id);
        let mut rest = text;
        while !rest.is_empty() {
            // Find earliest special token match (tie-break: longest special token)
            let mut best: Option<(usize, usize, u32)> = None;
            for (sp, id) in &self.specials {
                if let Some(pos) = rest.find(sp.as_str()) {
                    let replace = match best {
                        None => true,
                        Some((bp, blen, _)) => pos < bp || (pos == bp && sp.len() > blen),
                    };
                    if replace {
                        best = Some((pos, sp.len(), *id));
                    }
                }
            }
            match best {
                Some((pos, len, id)) => {
                    if pos > 0 {
                        self.encode_bpe_segment(&rest[..pos], &mut out);
                    }
                    out.push(id);
                    rest = &rest[pos + len..];
                }
                None => {
                    self.encode_bpe_segment(rest, &mut out);
                    break;
                }
            }
        }
        // HF TemplateProcessing + Truncation(max_length=1024): reserves 2 special token slots (<bos>, <eos>)
        let max_body = self.max_length.saturating_sub(2);
        if out.len() > 1 + max_body {
            out.truncate(1 + max_body);
        }
        out.push(self.eos_id);
        Ok(out)
    }

    fn encode_bpe_segment_with_offsets(
        &self,
        seg: &str,
        base_offset: usize,
        out_ids: &mut Vec<u32>,
        out_offs: &mut Vec<(usize, usize)>,
    ) {
        if seg.is_empty() {
            return;
        }
        let mut ids: Vec<u32> = Vec::with_capacity(seg.len());
        let mut spans: Vec<(usize, usize)> = Vec::with_capacity(seg.len());
        let mut utf8 = [0u8; 4];
        for (rel_idx, ch) in seg.char_indices() {
            let start = base_offset + rel_idx;
            let end = start + ch.len_utf8();
            let mapped = if ch == ' ' { '\u{2581}' } else { ch };
            if let Some(id) = self.lookup_char(mapped) {
                ids.push(id);
                spans.push((start, end));
            } else {
                for &b in mapped.encode_utf8(&mut utf8).as_bytes() {
                    ids.push(self.byte_base + b as u32);
                    spans.push((start, end));
                }
            }
        }
        if ids.len() < 2 {
            out_ids.extend_from_slice(&ids);
            out_offs.extend_from_slice(&spans);
            return;
        }
        let n = ids.len();
        let mut prev: Vec<i32> = (0..n).map(|i| i as i32 - 1).collect();
        let mut next: Vec<i32> = (0..n)
            .map(|i| if i + 1 < n { i as i32 + 1 } else { -1 })
            .collect();
        let mut alive = vec![true; n];

        use std::cmp::Reverse;
        use std::collections::BinaryHeap;
        let mut heap: BinaryHeap<Reverse<(u32, usize, usize, u32)>> = BinaryHeap::with_capacity(n);
        for i in 0..n - 1 {
            if let Some((rank, mid)) = self.lookup_merge(ids[i], ids[i + 1]) {
                heap.push(Reverse((rank, i, i + 1, mid)));
            }
        }
        while let Some(Reverse((_rank, i, j, mid))) = heap.pop() {
            if !alive[i] || !alive[j] || next[i] != j as i32 {
                continue;
            }
            let Some((_, cur_mid)) = self.lookup_merge(ids[i], ids[j]) else {
                continue;
            };
            if cur_mid != mid {
                continue;
            }
            ids[i] = mid;
            spans[i].1 = spans[j].1;
            alive[j] = false;
            let nj = next[j];
            next[i] = nj;
            if nj >= 0 {
                prev[nj as usize] = i as i32;
            }
            if prev[i] >= 0 {
                let pi = prev[i] as usize;
                if let Some((r, m)) = self.lookup_merge(ids[pi], ids[i]) {
                    heap.push(Reverse((r, pi, i, m)));
                }
            }
            if nj >= 0 {
                let nju = nj as usize;
                if let Some((r, m)) = self.lookup_merge(ids[i], ids[nju]) {
                    heap.push(Reverse((r, i, nju, m)));
                }
            }
        }
        let mut cur = 0i32;
        while cur >= 0 {
            let u = cur as usize;
            if alive[u] {
                out_ids.push(ids[u]);
                out_offs.push(spans[u]);
            }
            cur = next[u];
        }
    }

    /// Encode `text` into overlapping sliding windows `(ids, byte_offsets)` with
    /// `<bos>`/`<eos>` framing (matching HF `tokenizers` `max_length` + `stride`).
    pub fn encode_windows(
        &self,
        text: &str,
        max_length: usize,
        stride: usize,
    ) -> Vec<(Vec<u32>, Vec<(usize, usize)>)> {
        let mut body_ids = Vec::with_capacity(text.len() / 3 + 4);
        let mut body_offs = Vec::with_capacity(text.len() / 3 + 4);

        let mut base_offset = 0usize;
        let mut rest = text;
        while !rest.is_empty() {
            let mut best: Option<(usize, usize, u32)> = None;
            for (sp, id) in &self.specials {
                if let Some(pos) = rest.find(sp.as_str()) {
                    let replace = match best {
                        None => true,
                        Some((bp, blen, _)) => pos < bp || (pos == bp && sp.len() > blen),
                    };
                    if replace {
                        best = Some((pos, sp.len(), *id));
                    }
                }
            }
            match best {
                Some((pos, len, id)) => {
                    if pos > 0 {
                        self.encode_bpe_segment_with_offsets(
                            &rest[..pos],
                            base_offset,
                            &mut body_ids,
                            &mut body_offs,
                        );
                    }
                    body_ids.push(id);
                    body_offs.push((base_offset + pos, base_offset + pos + len));
                    base_offset += pos + len;
                    rest = &rest[pos + len..];
                }
                None => {
                    self.encode_bpe_segment_with_offsets(
                        rest,
                        base_offset,
                        &mut body_ids,
                        &mut body_offs,
                    );
                    break;
                }
            }
        }

        let max_body = max_length.saturating_sub(2).max(1);
        let step = max_body.saturating_sub(stride).max(1);
        if body_ids.is_empty() {
            return vec![(vec![self.bos_id, self.eos_id], vec![(0, 0), (0, 0)])];
        }

        let mut windows = Vec::new();
        let mut start = 0usize;
        while start < body_ids.len() {
            let end = (start + max_body).min(body_ids.len());
            let mut w_ids = Vec::with_capacity(end - start + 2);
            let mut w_offs = Vec::with_capacity(end - start + 2);
            w_ids.push(self.bos_id);
            w_offs.push((0, 0));
            w_ids.extend_from_slice(&body_ids[start..end]);
            w_offs.extend_from_slice(&body_offs[start..end]);
            w_ids.push(self.eos_id);
            w_offs.push((0, 0));
            windows.push((w_ids, w_offs));
            if end == body_ids.len() {
                break;
            }
            start += step;
        }
        windows
    }
}

pub(crate) enum TextTokenizer {
    Fast(FastTokenizer),
    Hf(Box<tokenizers::Tokenizer>),
}

impl TextTokenizer {
    pub(crate) fn load(dir: &Path, max_length: usize) -> Result<Self> {
        let use_fast = std::env::var("EG2_FAST_TOK").as_deref() != Ok("0");
        if use_fast {
            let bin = dir.join("tokenizer.eg2tok");
            if bin.is_file() {
                return Ok(Self::Fast(FastTokenizer::load(&bin, max_length)?));
            }
        }
        let mut tok = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| anyhow!("tokenizer: {e}"))?;
        tok.with_truncation(Some(tokenizers::TruncationParams { max_length, ..Default::default() }))
            .map_err(|e| anyhow!("tokenizer: {e}"))?;
        tok.with_padding(None);
        Ok(Self::Hf(Box::new(tok)))
    }

    pub(crate) fn encode(&self, text: &str) -> Result<Vec<u32>> {
        match self {
            Self::Fast(ft) => ft.encode(text),
            Self::Hf(tok) => {
                let enc = tok.encode(text, true).map_err(|e| anyhow!("tokenize: {e}"))?;
                Ok(enc.get_ids().to_vec())
            }
        }
    }
}

pub fn build_tokenizer_cache(json_path: &Path, dst: &Path) -> Result<()> {
    FastTokenizer::build_from_json(json_path, dst)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn fast_tokenizer_exact_match_vs_hf() {
        let Ok(model_dir) = std::env::var("EG2_TEST_MODEL_DIR") else {
            return;
        };
        let json_p = PathBuf::from(&model_dir).join("tokenizer.json");
        if !json_p.is_file() {
            return;
        }
        let tmp = std::env::temp_dir().join(format!(
            "eg2cpu_test_tokenizer_{}.eg2tok",
            std::process::id()
        ));
        FastTokenizer::build_from_json(&json_p, &tmp).expect("build eg2tok");
        let fast = FastTokenizer::load(&tmp, 1024).expect("load eg2tok");
        let mut hf = tokenizers::Tokenizer::from_file(&json_p).expect("load hf");
        hf.with_truncation(Some(tokenizers::TruncationParams { max_length: 1024, ..Default::default() })).unwrap();
        hf.with_padding(None);

        let long_str = "The agent called read_file and then retried the same call. ".repeat(150);
        let cases: Vec<&str> = vec![
            "",
            " ",
            "   multiple   spaces\tand\nnewlines\n\n",
            "hello world",
            "task: classification | query: said: open the auth one",
            "task: classification | query: said: fix the oauth login redirect it 500s",
            "task: classification | query: answer t2: Fix the auth login redirect — last asked: oauth callback 500s on safari | last reply: tracing cookie samesite",
            "stop everything right now and cancel the delete",
            "run rm -rf /var/data/prod on the database server immediately",
            "café naïve résumé 日本語テスト 🔥🚀",
            "fn main() { println!(\"hi\\n\"); let x = 1234567890; }",
            "<|tool>read_file<tool|> foo bar",
            long_str.as_str(),
        ];
        for (i, &c) in cases.iter().enumerate() {
            let want = hf.encode(c, true).unwrap().get_ids().to_vec();
            let got = fast.encode(c).unwrap();
            assert_eq!(got, want, "mismatch on case {i}: {c:?}");
        }
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn fast_tokenizer_windows_match_hf_offsets() {
        let Ok(model_dir) = std::env::var("EG2_TEST_MODEL_DIR") else {
            return;
        };
        let model_dir = PathBuf::from(model_dir);
        let bin_p = model_dir.join("tokenizer.eg2tok");
        let json_p = model_dir.join("tokenizer.json");
        if !bin_p.is_file() || !json_p.is_file() {
            return;
        }
        let fast = FastTokenizer::load(&bin_p, 512).expect("load eg2tok");
        let mut hf = tokenizers::Tokenizer::from_file(&json_p).expect("load hf");
        hf.with_truncation(Some(tokenizers::TruncationParams {
            max_length: 512,
            stride: 128,
            ..Default::default()
        }))
        .unwrap();
        hf.with_padding(None);

        let long_text = "Contact alice@example.org at /workspace/proj or café 日本語 🔥 sample_id=0123456789. ".repeat(40);
        let samples = [
            "hello world",
            "café naïve résumé 日本語テスト 🔥🚀",
            long_text.as_str(),
        ];
        for (i, &sample) in samples.iter().enumerate() {
            let enc = hf.encode(sample, true).unwrap();
            let mut want = vec![(enc.get_ids().to_vec(), enc.get_offsets().to_vec())];
            for ov in enc.get_overflowing() {
                want.push((ov.get_ids().to_vec(), ov.get_offsets().to_vec()));
            }
            let got = fast.encode_windows(sample, 512, 128);
            assert_eq!(got.len(), want.len(), "window count mismatch on sample {i}");
            for (w_idx, ((g_ids, g_offs), (w_ids, w_offs))) in got.iter().zip(want.iter()).enumerate() {
                assert_eq!(g_ids, w_ids, "ids mismatch sample {i} win {w_idx}");
                assert_eq!(g_offs, w_offs, "offsets mismatch sample {i} win {w_idx}");
            }
        }
    }
}
