use std::collections::HashMap;

#[derive(Clone, Debug)]
pub struct MemoryRecord {
    pub id: String,
    pub source: String,
    pub timestamp_ms: u64,
    pub vector: Vec<f32>, // Stored L2-normalized
}

#[derive(Clone, Debug, PartialEq)]
pub struct MemoryMatch {
    pub id: String,
    pub score: f32,
}

pub struct MemoryVectorIndex {
    dim: usize,
    records: HashMap<String, MemoryRecord>,
}

impl MemoryVectorIndex {
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            records: HashMap::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    pub fn clear(&mut self) {
        self.records.clear();
    }

    pub fn upsert(&mut self, id: String, source: String, timestamp_ms: u64, raw: &[f32]) -> bool {
        if id.is_empty() || raw.len() != self.dim || self.dim == 0 {
            return false;
        }
        let Some(normed) = l2_normalize(raw) else {
            return false;
        };
        self.records.insert(
            id.clone(),
            MemoryRecord {
                id,
                source,
                timestamp_ms,
                vector: normed,
            },
        );
        true
    }

    pub fn remove(&mut self, id: &str) -> bool {
        self.records.remove(id).is_some()
    }

    pub fn search(
        &self,
        query: &[f32],
        now_ms: u64,
        top_k: usize,
        source_filter: Option<&str>,
    ) -> Vec<MemoryMatch> {
        if query.len() != self.dim || self.dim == 0 || top_k == 0 {
            return Vec::new();
        }
        let Some(q_norm) = l2_normalize(query) else {
            return Vec::new();
        };

        let mut scored: Vec<MemoryMatch> = self
            .records
            .values()
            .filter(|rec| source_filter.map_or(true, |sf| rec.source == sf))
            .map(|rec| {
                let cos = dot(&q_norm, &rec.vector).clamp(-1.0, 1.0);
                // Gentle temporal boost: up to +0.08 for fresh memories (half-life ~7 days).
                let age_days = now_ms.saturating_sub(rec.timestamp_ms) as f32 / 86_400_000.0;
                let recency_boost = 0.08 * (-age_days / 7.0).exp();
                MemoryMatch {
                    id: rec.id.clone(),
                    score: cos + recency_boost,
                }
            })
            .filter(|m| m.score.is_finite())
            .collect();

        scored.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.id.cmp(&b.id))
        });
        scored.truncate(top_k);
        scored
    }
}

fn l2_normalize(v: &[f32]) -> Option<Vec<f32>> {
    let mut sum_sq = 0.0f32;
    for &x in v {
        if !x.is_finite() {
            return None;
        }
        sum_sq += x * x;
    }
    let norm = sum_sq.sqrt();
    if norm <= 1e-12 || !norm.is_finite() {
        return None;
    }
    let inv = 1.0 / norm;
    let out: Vec<f32> = v.iter().map(|&x| x * inv).collect();
    if out.iter().all(|x| x.is_finite()) {
        Some(out)
    } else {
        None
    }
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cosine_ranking_and_source_filter() {
        let mut idx = MemoryVectorIndex::new(3);
        let now = 1_700_000_000_000u64;
        assert!(idx.upsert("m1".into(), "USER_NOTE".into(), now, &[1.0, 0.0, 0.0]));
        assert!(idx.upsert("m2".into(), "NOTIFICATION".into(), now, &[0.7, 0.7, 0.0]));
        assert!(idx.upsert("m3".into(), "USER_NOTE".into(), now, &[0.0, 1.0, 0.0]));

        let all = idx.search(&[0.95, 0.1, 0.0], now, 3, None);
        assert_eq!(all.len(), 3);
        assert_eq!(all[0].id, "m1");
        assert_eq!(all[1].id, "m2");
        assert_eq!(all[2].id, "m3");

        let only_notes = idx.search(&[0.95, 0.1, 0.0], now, 3, Some("USER_NOTE"));
        assert_eq!(only_notes.len(), 2);
        assert_eq!(only_notes[0].id, "m1");
        assert_eq!(only_notes[1].id, "m3");
    }

    #[test]
    fn temporal_decay_breaks_cosine_ties_in_favor_of_fresher_memory() {
        let mut idx = MemoryVectorIndex::new(2);
        let now = 10_000_000_000u64;
        let fourteen_days_ms = 14 * 86_400_000u64;
        assert!(idx.upsert("old".into(), "USER_NOTE".into(), now - fourteen_days_ms, &[1.0, 0.0]));
        assert!(idx.upsert("fresh".into(), "USER_NOTE".into(), now, &[1.0, 0.0]));

        let hits = idx.search(&[1.0, 0.0], now, 2, None);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].id, "fresh");
        assert_eq!(hits[1].id, "old");
        assert!(hits[0].score > hits[1].score);
    }

    #[test]
    fn remove_deletes_record_and_rejects_nan_or_zero_vectors() {
        let mut idx = MemoryVectorIndex::new(3);
        assert!(!idx.upsert("zero".into(), "USER_NOTE".into(), 100, &[0.0, 0.0, 0.0]));
        assert!(!idx.upsert("nan".into(), "USER_NOTE".into(), 100, &[1.0, f32::NAN, 0.0]));
        assert!(!idx.upsert("inf".into(), "USER_NOTE".into(), 100, &[f32::INFINITY, 0.0, 0.0]));
        assert!(!idx.upsert("dim".into(), "USER_NOTE".into(), 100, &[1.0, 0.0]));
        assert!(!idx.upsert("".into(), "USER_NOTE".into(), 100, &[1.0, 0.0, 0.0]));
        assert!(idx.is_empty());

        assert!(idx.upsert("keep".into(), "USER_NOTE".into(), 100, &[1.0, 2.0, 3.0]));
        assert_eq!(idx.len(), 1);
        assert!(idx.search(&[0.0, f32::NAN, 1.0], 200, 5, None).is_empty());
        assert!(idx.search(&[0.0, 0.0, 0.0], 200, 5, None).is_empty());

        assert!(idx.remove("keep"));
        assert!(!idx.remove("keep"));
        assert!(idx.is_empty());
    }
}
