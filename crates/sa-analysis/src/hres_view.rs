//! HRes tiles for the display, computed off the UI thread (SA's HRes, [`crate::sonogram::hres_tile`]).
//!
//! The view asks [`HresWorker::view`] every frame for the HRes version of its visible tiles,
//! each with its kernel length and visible bin range ([`HresRequest`]). Finished tiles are
//! returned at once; missing ones are queued for the worker's own thread (the newest request
//! set replaces the queue, so a zoom never piles up work) and, until they are ready, the last
//! HRes tile shown for the same plain tile — or the plain tile — is drawn. The kernel length
//! is quantized ([`quantize_len`]) and the caller requests only once the view is still, so a
//! continuous frequency zoom does not recompute per frame. Dropping the worker never joins
//! its thread.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

use crate::sonogram::{Tile, TileKey, hres_tile};

/// One HRes tile wanted by the view.
#[derive(Debug, Clone)]
pub struct HresRequest {
    /// The plain tile.
    pub tile: Arc<Tile>,
    /// Kernel length in the tile's bins (odd).
    pub len: usize,
    /// Visible bin range of the tile (SA's displayed column).
    pub bins: std::ops::Range<usize>,
    /// SA level factor (`sa_dsp::level::sa_level_k`).
    pub k: f32,
}

/// Exact identity of an HRes tile: plain tile key, kernel length, visible bin range.
pub type HresKey = (TileKey, usize, usize, usize);

impl HresRequest {
    /// Cache key of the HRes tile ([`HresKey`]).
    pub fn key(&self) -> HresKey {
        (self.tile.key, self.len, self.bins.start, self.bins.end)
    }
}

/// Kernel length on a ladder of ≈ 15 % steps (odd): the picture is recomputed only when the
/// zoom changes it by a step.
pub fn quantize_len(len: usize) -> usize {
    if len <= 7 {
        return len.max(1) | 1;
    }
    let step = 1.15f64.ln();
    let q = ((len as f64).ln() / step).round() * step;
    (q.exp().round() as usize) | 1
}

#[derive(Default)]
struct State {
    queue: VecDeque<(HresKey, HresRequest)>,
    in_flight: Option<HresKey>,
    done: HashMap<HresKey, Arc<Tile>>,
    /// Last HRes tile drawn for each plain tile key.
    shown: HashMap<TileKey, (HresKey, Arc<Tile>)>,
    /// `TileKey::variant` of the next HRes tile (unique per worker, never 0): the GPU caches
    /// tiles by `TileKey`.
    next_variant: u32,
    shutdown: bool,
}

type Notify = Box<dyn Fn() + Send + Sync>;

struct Shared {
    state: Mutex<State>,
    wake: Condvar,
    notify: Mutex<Option<Notify>>,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Background computation and cache of HRes tiles for one view.
pub struct HresWorker {
    shared: Arc<Shared>,
}

impl std::fmt::Debug for HresWorker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HresWorker").finish_non_exhaustive()
    }
}

impl Default for HresWorker {
    fn default() -> Self {
        Self::new()
    }
}

impl HresWorker {
    /// Start the worker thread.
    pub fn new() -> Self {
        let shared = Arc::new(Shared {
            state: Mutex::new(State::default()),
            wake: Condvar::new(),
            notify: Mutex::new(None),
        });
        let s = shared.clone();
        std::thread::Builder::new()
            .name("hres".into())
            .spawn(move || worker_loop(&s))
            .expect("spawn the HRes thread");
        HresWorker { shared }
    }

    /// Called (from the worker thread) when a tile is ready, e.g. to request a repaint.
    pub fn set_notify(&self, f: impl Fn() + Send + Sync + 'static) {
        *self.shared.notify.lock().unwrap_or_else(|e| e.into_inner()) = Some(Box::new(f));
    }

    /// The tiles to draw for `reqs` (same order) and how many are not final yet. With
    /// `request` the missing ones are queued (replacing the previous queue); without it
    /// nothing new is computed (the view is still moving).
    pub fn view(&self, reqs: &[HresRequest], request: bool) -> (Vec<Arc<Tile>>, usize) {
        let mut st = self.shared.lock();
        let mut out = Vec::with_capacity(reqs.len());
        let mut missing = 0;
        let mut queue = VecDeque::new();
        let mut keys = HashSet::new();
        let mut plain = HashSet::new();
        for r in reqs {
            let hk = r.key();
            keys.insert(hk);
            plain.insert(r.tile.key);
            if let Some(t) = st.done.get(&hk).cloned() {
                st.shown.insert(r.tile.key, (hk, t.clone()));
                out.push(t);
                continue;
            }
            missing += 1;
            if request && st.in_flight != Some(hk) && !queue.iter().any(|(k, _)| *k == hk) {
                queue.push_back((hk, r.clone()));
            }
            out.push(
                st.shown
                    .get(&r.tile.key)
                    .map(|(_, t)| t.clone())
                    .unwrap_or_else(|| r.tile.clone()),
            );
        }
        if request {
            st.queue = queue;
        }
        // Keep what this view uses (and what it still shows) only.
        st.shown.retain(|k, _| plain.contains(k));
        let shown: HashSet<HresKey> = st.shown.values().map(|(k, _)| *k).collect();
        st.done.retain(|k, _| keys.contains(k) || shown.contains(k));
        drop(st);
        self.shared.wake.notify_one();
        (out, missing)
    }

    /// Forget every tile (HRes off).
    pub fn clear(&self) {
        let mut st = self.shared.lock();
        st.queue.clear();
        st.done.clear();
        st.shown.clear();
    }
}

impl Drop for HresWorker {
    fn drop(&mut self) {
        self.shared.lock().shutdown = true;
        self.shared.wake.notify_all();
    }
}

fn worker_loop(shared: &Shared) {
    loop {
        let (hk, req, variant) = {
            let mut st = shared.lock();
            loop {
                if st.shutdown {
                    return;
                }
                if let Some((hk, req)) = st.queue.pop_front() {
                    st.in_flight = Some(hk);
                    st.next_variant = st.next_variant.wrapping_add(1).max(1);
                    break (hk, req, st.next_variant);
                }
                st = shared.wake.wait(st).unwrap_or_else(|e| e.into_inner());
            }
        };
        let t = hres_tile(&req.tile, req.len, req.bins.clone(), req.k, variant);
        {
            let mut st = shared.lock();
            st.in_flight = None;
            st.done.insert(hk, Arc::new(t));
        }
        if let Some(f) = shared
            .notify
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            f();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    fn tile(index: u64) -> Arc<Tile> {
        let (cols, bins) = (8, 64);
        Arc::new(Tile {
            key: TileKey {
                generation: 0,
                level: 0,
                blevel: 0,
                index,
                band: 0,
                variant: 0,
            },
            first_col: 0,
            pool: 1,
            cols,
            bins,
            bin_pool: 1,
            bin0: 0,
            t_start: 0.0,
            t_end: 1.0,
            col_dt: 0.125,
            f0: 0.0,
            df: 1.0,
            data: (0..cols * bins)
                .map(|i| if i % bins == 20 { -10.0 } else { -80.0 })
                .collect(),
            peaks: vec![-10.0; cols],
            apron: 0,
            apron_data: Vec::new(),
            apron_peaks: Vec::new(),
        })
    }

    fn req(t: &Arc<Tile>, len: usize) -> HresRequest {
        HresRequest {
            tile: t.clone(),
            len,
            bins: 0..64,
            k: 16384.0,
        }
    }

    #[test]
    fn computes_in_the_background_and_shows_the_previous_tile_meanwhile() {
        let w = HresWorker::new();
        let t = tile(3);
        // Not requested (view moving): the plain tile, nothing computed.
        let (v, missing) = w.view(&[req(&t, 9)], false);
        assert_eq!((v[0].key, missing), (t.key, 1));
        // Requested: plain until ready, then the HRes tile.
        let start = Instant::now();
        let h9 = loop {
            let (v, missing) = w.view(&[req(&t, 9)], true);
            if missing == 0 {
                break v[0].clone();
            }
            assert_eq!(v[0].key, t.key);
            assert!(start.elapsed() < Duration::from_secs(10));
            std::thread::sleep(Duration::from_millis(2));
        };
        assert_eq!(req(&t, 9).key(), (t.key, 9, 0, 64));
        assert_eq!(h9.key.index, t.key.index);
        assert_ne!(h9.key.variant, 0);
        assert_ne!(h9.data, t.data);
        // Another kernel length: the previous HRes tile is shown until the new one is ready.
        let (v, missing) = w.view(&[req(&t, 15)], false);
        assert_eq!((v[0].key, missing), (h9.key, 1));
        w.clear();
        let (v, _) = w.view(&[req(&t, 15)], false);
        assert_eq!(v[0].key, t.key);
    }

    #[test]
    fn kernel_length_ladder() {
        assert_eq!(quantize_len(1), 1);
        assert_eq!(quantize_len(4), 5);
        assert_eq!(quantize_len(7), 7);
        for l in 8..2000 {
            let q = quantize_len(l);
            assert!(q % 2 == 1);
            assert!(
                (q as f64 - l as f64).abs() <= 0.08 * l as f64 + 1.0,
                "{l} → {q}"
            );
        }
        // Neighbouring lengths share a step: a slow zoom changes it rarely.
        let distinct: HashSet<usize> = (40..60).map(quantize_len).collect();
        assert!(distinct.len() <= 4, "{distinct:?}");
    }
}
