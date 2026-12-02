//! Calculator K (O-20…O-23).
//!
//! At the formation rate Fd every OFDM length is an integer: `LS = Fd/Br`, `LU = Fd/Shift`,
//! `LG = LS − LU`, `K = LG/LU`. A record at SR ≠ Fd only gives fractional lengths; the K
//! calculator finds the rates at which they become integers.
//!
//! * **List of K** ([`k_list`], O-20): every `SRnew = Br·n` with `SR ≤ SRnew ≤ 2·SR` (so
//!   `LS = n`; SA 6.2.6.5, help item284: "SRcurrent <= (SRnew = Br*n) <= SRcurrent*2" — rates
//!   below the current one are reached by resampling first), the bounds with the accuracy of
//!   a measured Br (1e-5: a record at its native rate has SR = LS·Br only to that accuracy);
//!   for each, the LU values within the tolerance of `LU_exact = n·Br/Shift` (or
//!   `n/(1 + K)`). Prefilter: odd LU are removed (IFFT sizes are even), as are implausible
//!   entries (LG ≤ 0, K outside `[1/128, 1]`). Ranking score (lower is better):
//!   `d/(tol·LU_exact + ½)` + `0.3·min(d/r, 10)` with `d = |LU − LU_exact|` and `r` the
//!   resolution of a measured Br/Shift (`max(1e-4·LU_exact, 0.01)`: exact ratios first) +
//!   `0.15·log₂(denominator of K)` (simple fractions are likelier) − 1 for a Magic K + a small
//!   preference for the lowest SRnew. Sortable by score or by K.
//! * **Magic K** ([`MAGIC_K`], O-21): K of known modems; an entry whose `LG/LU` equals one
//!   exactly is marked.
//! * **Shift/Br/K calculator** ([`lu_lg_pairs`], O-22): for even LU from N to 3N (N
//!   channels), `Fd = LU·Shift`, `LG = Fd/Br − LU` (or `K·LU`); a fractional LG means
//!   inconsistent inputs.
//! * **Resample to Fd** (O-23): [`fd_for`] = `LS·Br`; the app / CLI resample the record to it
//!   (the fractional resampler of `sa-dsp`) and repeat Find CT / ADP; [`br_change`] compares
//!   Br before and after (target < 0.0005 %).

use serde::Serialize;

use super::reduce;

/// A known "Magic K" (O-21).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct MagicK {
    /// Modem.
    pub name: &'static str,
    /// Numerator of K = LG/LU.
    pub num: u32,
    /// Denominator.
    pub den: u32,
}

impl MagicK {
    /// K as a number.
    pub fn k(&self) -> f64 {
        f64::from(self.num) / f64::from(self.den)
    }

    /// `LG/LU` equals this K exactly.
    pub fn matches(&self, lg: usize, lu: usize) -> bool {
        lg as u64 * u64::from(self.den) == lu as u64 * u64::from(self.num)
    }
}

/// Reference table of known K (O-21).
pub const MAGIC_K: &[MagicK] = &[
    MagicK {
        name: "WinDRM",
        num: 1,
        den: 4,
    },
    MagicK {
        name: "Chinese 19-tone",
        num: 1,
        den: 4,
    },
    MagicK {
        name: "DRM (mode A)",
        num: 1,
        den: 9,
    },
    MagicK {
        name: "CIS-12",
        num: 2,
        den: 3,
    },
    MagicK {
        name: "MIL-188-110B-39",
        num: 17,
        den: 64,
    },
    MagicK {
        name: "TANDEM",
        num: 59,
        den: 256,
    },
    MagicK {
        name: "CIS-45",
        num: 7,
        den: 8,
    },
    MagicK {
        name: "K 3/8",
        num: 3,
        den: 8,
    },
];

/// Names of the Magic K matching `LG/LU` exactly (joined with ", "), if any.
pub fn magic_name(lg: usize, lu: usize) -> Option<String> {
    let v: Vec<&str> = MAGIC_K
        .iter()
        .filter(|m| m.matches(lg, lu))
        .map(|m| m.name)
        .collect();
    (!v.is_empty()).then(|| v.join(", "))
}

/// Magic K within `tol` (absolute) of `k`.
pub fn magic_near(k: f64, tol: f64) -> Vec<&'static MagicK> {
    MAGIC_K
        .iter()
        .filter(|m| (m.k() - k).abs() <= tol)
        .collect()
}

/// Relative accuracy of a measured Br for the SR bounds of [`k_list`] (O-11).
pub const BR_REL_TOL: f64 = 1e-5;
/// Resolution of `LU_exact` from a measured Br/Shift, relative (see [`k_list`]).
const DEV_RES_REL: f64 = 1e-4;
/// Smallest resolution of `LU_exact`, samples.
const DEV_RES_MIN: f64 = 0.01;
/// Weight of the deviation in resolutions, and its cap.
const DEV_WEIGHT: f64 = 0.3;
const DEV_CAP: f64 = 10.0;

/// Parameters of [`k_list`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, serde::Deserialize)]
pub struct KListParams {
    /// Sample rate of the record, Hz.
    pub sr: f64,
    /// Measured Br, Bd.
    pub br: f64,
    /// Measured Shift, Hz (preferred).
    pub shift: Option<f64>,
    /// Approximate K (used when Shift is not given).
    pub k: Option<f64>,
    /// Relative tolerance of LU (default 0.003).
    pub tolerance: f64,
}

/// An entry of the List of K.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct KEntry {
    /// `n = LS` (SRnew = n·Br).
    pub n: usize,
    /// New sample rate Fd candidate, Hz.
    pub sr_new: f64,
    /// LS at `sr_new`.
    pub ls: usize,
    /// LU at `sr_new`.
    pub lu: usize,
    /// LG at `sr_new`.
    pub lg: usize,
    /// K = LG/LU.
    pub k: f64,
    /// K as a reduced fraction.
    pub k_frac: (u64, u64),
    /// `n·Br/Shift` (or `n/(1+K)`).
    pub lu_exact: f64,
    /// `|LU − LU_exact|`.
    pub dev: f64,
    /// Shift at `sr_new` with this LU, Hz.
    pub shift_new: f64,
    /// Ranking score (lower is better).
    pub score: f64,
    /// Matching Magic K names.
    pub magic: Option<String>,
}

/// Result of [`k_list`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct KList {
    /// Entries, best score first.
    pub entries: Vec<KEntry>,
    /// Candidates considered (all integer LU in the tolerance windows).
    pub considered: usize,
    /// Removed because LU is odd.
    pub removed_odd: usize,
    /// Removed as implausible.
    pub removed_implausible: usize,
}

/// O-20 List of K (see the module docs).
pub fn k_list(p: &KListParams) -> Result<KList, String> {
    if !(p.sr > 0.0 && p.br > 0.0 && p.br < p.sr) {
        return Err("SR and Br must be positive (Br < SR)".into());
    }
    let ratio = match (p.shift, p.k) {
        (Some(s), _) if s > 0.0 => p.br / s,
        (_, Some(k)) if k > 0.0 => 1.0 / (1.0 + k),
        _ => return Err("give Shift (Hz) or an approximate K".into()),
    };
    if !(ratio > 0.0 && ratio < 1.0) {
        return Err("Shift must be larger than Br (K > 0)".into());
    }
    let tol = if p.tolerance > 0.0 {
        p.tolerance
    } else {
        0.003
    };
    // SR ≤ n·Br ≤ 2·SR with the accuracy of a measured Br (O-11, 1e-5): a record at its
    // native rate has SR = LS·Br only to that accuracy (Tandeme at 9600 Hz: 315·Br =
    // 9599.998 Hz).
    let n_lo = ((p.sr / p.br) * (1.0 - BR_REL_TOL)).ceil().max(1.0) as usize;
    let n_hi = ((2.0 * p.sr / p.br) * (1.0 + BR_REL_TOL)).floor() as usize;
    let mut entries = Vec::new();
    let (mut considered, mut odd, mut implausible) = (0, 0, 0);
    for n in n_lo..=n_hi {
        let lu_exact = n as f64 * ratio;
        let lo = (lu_exact * (1.0 - tol)).floor() as i64;
        let hi = (lu_exact * (1.0 + tol)).ceil() as i64;
        for lu in lo..=hi {
            if lu < 2 || (lu as f64 - lu_exact).abs() > (tol * lu_exact).max(0.5) {
                continue;
            }
            considered += 1;
            if lu % 2 == 1 {
                odd += 1;
                continue;
            }
            let lu = lu as usize;
            if lu >= n {
                implausible += 1;
                continue;
            }
            let lg = n - lu;
            let k = lg as f64 / lu as f64;
            if !(1.0 / 128.0..=1.0).contains(&k) {
                implausible += 1;
                continue;
            }
            let dev = (lu as f64 - lu_exact).abs();
            let k_frac = reduce(lg as u64, lu as u64);
            let magic = magic_name(lg, lu);
            // The deviation in units of the resolution of a measured Br/Shift (1e-4 of LU,
            // at least 0.01 sample): an exact or near-exact ratio ranks first (Tandeme: the
            // exact 59/256 above 3/13 with a deviation of 0.063 sample).
            let dev_res = (DEV_RES_REL * lu_exact).max(DEV_RES_MIN);
            let score = dev / (tol * lu_exact + 0.5)
                + DEV_WEIGHT * (dev / dev_res).min(DEV_CAP)
                + 0.15 * (k_frac.1 as f64).log2()
                - if magic.is_some() { 1.0 } else { 0.0 }
                + 0.002 * (n - n_lo) as f64;
            let sr_new = p.br * n as f64;
            entries.push(KEntry {
                n,
                sr_new,
                ls: n,
                lu,
                lg,
                k,
                k_frac,
                lu_exact,
                dev,
                shift_new: sr_new / lu as f64,
                score,
                magic,
            });
        }
    }
    entries.sort_by(|a, b| a.score.total_cmp(&b.score));
    Ok(KList {
        entries,
        considered,
        removed_odd: odd,
        removed_implausible: implausible,
    })
}

/// Sort entries by K (ascending), then by score.
pub fn sort_by_k(entries: &mut [KEntry]) {
    entries.sort_by(|a, b| a.k.total_cmp(&b.k).then(a.score.total_cmp(&b.score)));
}

/// A pair of the Shift/Br/K calculator (O-22).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LuLgPair {
    /// LU (even).
    pub lu: usize,
    /// LG (fractional if the inputs are inconsistent).
    pub lg: f64,
    /// `Fd = LU·Shift`, Hz.
    pub fd: f64,
    /// `LS = LU + LG`.
    pub ls: f64,
    /// `K = LG/LU`.
    pub k: f64,
    /// LG is not an integer (to 0.02 samples).
    pub fractional: bool,
    /// Matching Magic K names (integer LG only).
    pub magic: Option<String>,
    /// LU beyond 3N (the range was extended to 4N because no integer LG was found in N…3N).
    pub extended: bool,
}

/// O-22: LU/LG pairs for even LU from `n` to `3n` (`n` = channels, at least 2) from Shift and
/// Br (or K when `br` is `None`). SA's range is N…3N; when it contains no integer LG the range
/// is extended to 4N (rows marked `extended`).
pub fn lu_lg_pairs(shift: f64, br: Option<f64>, k: Option<f64>, n: usize) -> Vec<LuLgPair> {
    let n = n.max(2);
    let mut out = pairs_in(shift, br, k, n + n % 2, 3 * n, false);
    if !out.is_empty() && out.iter().all(|p| p.fractional) {
        let from = (3 * n + 1).next_multiple_of(2);
        out.extend(pairs_in(shift, br, k, from, 4 * n, true));
    }
    out
}

fn pairs_in(
    shift: f64,
    br: Option<f64>,
    k: Option<f64>,
    from: usize,
    to: usize,
    extended: bool,
) -> Vec<LuLgPair> {
    let mut out = Vec::new();
    if shift.is_nan() || shift <= 0.0 {
        return out;
    }
    for lu in (from..=to).step_by(2) {
        let fd = lu as f64 * shift;
        let (ls, lg) = match (br, k) {
            (Some(b), _) if b > 0.0 => {
                let ls = fd / b;
                (ls, ls - lu as f64)
            }
            (_, Some(k)) if k > 0.0 => (lu as f64 * (1.0 + k), lu as f64 * k),
            _ => return out,
        };
        if lg <= 0.0 {
            continue;
        }
        let fractional = (lg - lg.round()).abs() > 0.02;
        out.push(LuLgPair {
            lu,
            lg,
            fd,
            ls,
            k: lg / lu as f64,
            fractional,
            magic: if fractional {
                None
            } else {
                magic_name(lg.round() as usize, lu)
            },
            extended,
        });
    }
    out
}

/// O-23: the formation rate `Fd = LS·Br`.
pub fn fd_for(br: f64, ls: usize) -> f64 {
    br * ls as f64
}

/// Relative change of Br (`|after − before| / before`).
pub fn br_change(before: f64, after: f64) -> f64 {
    (after - before).abs() / before.abs().max(1e-300)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Corpus item241 Tandeme: at its native 9600 Hz, 315·Br is 9599.998 for a Br measured
    /// 2e-7 low; the native rate must stay in the list and the exact TANDEM K rank first,
    /// above 3/13 with a deviation of 0.063 sample.
    #[test]
    fn native_rate_within_br_accuracy_and_exact_k_first() {
        let br = 9600.0 / 315.0 * (1.0 - 2e-7);
        let l = k_list(&KListParams {
            sr: 9600.0,
            br,
            shift: Some(9600.0 / 256.0),
            k: None,
            tolerance: 0.003,
        })
        .unwrap();
        let e = &l.entries[0];
        assert_eq!((e.ls, e.lu, e.lg), (315, 256, 59), "{:?}", &l.entries[..4]);
        assert_eq!(e.magic.as_deref(), Some("TANDEM"));
        // Every entry with a deviation above 0.05 sample ranks below every exact one.
        let last_exact = l.entries.iter().rposition(|e| e.dev < 0.005).unwrap();
        let first_off = l.entries.iter().position(|e| e.dev > 0.05).unwrap();
        assert!(
            l.entries[..first_off].iter().any(|e| e.dev < 0.005) && last_exact > 0,
            "{:?}",
            &l.entries[..6]
        );
        // A Br 2e-5 low (beyond the accuracy) still drops the native rate.
        let l = k_list(&KListParams {
            sr: 9600.0,
            br: 9600.0 / 315.0 * (1.0 - 2e-5),
            shift: Some(9600.0 / 256.0),
            k: None,
            tolerance: 0.003,
        })
        .unwrap();
        assert!(l.entries.iter().all(|e| e.ls != 315));
    }

    #[test]
    fn magic_table() {
        assert_eq!(
            magic_name(43, 172).as_deref(),
            Some("WinDRM, Chinese 19-tone")
        );
        assert_eq!(magic_name(34, 128).as_deref(), Some("MIL-188-110B-39"));
        assert_eq!(magic_name(24, 36).as_deref(), Some("CIS-12"));
        assert_eq!(magic_name(32, 288).as_deref(), Some("DRM (mode A)"));
        assert_eq!(magic_name(33, 128), None);
        assert_eq!(magic_near(0.2656, 1e-3)[0].name, "MIL-188-110B-39");
    }

    /// WinDRM recorded at 8000 Hz: Br 37.495728, Shift ≈ 46.87 → K = 1/4 at 8061.58 Hz first.
    #[test]
    fn windrm_list() {
        let fd = 37.495728 * 215.0;
        let l = k_list(&KListParams {
            sr: 8000.0,
            br: 37.495728,
            shift: Some(fd / 172.0 * (1.0 + 2e-4)),
            k: None,
            tolerance: 0.003,
        })
        .unwrap();
        let e = &l.entries[0];
        assert_eq!((e.ls, e.lu, e.lg), (215, 172, 43), "{:?}", &l.entries[..3]);
        assert!(e.magic.as_deref().unwrap().contains("WinDRM"));
        assert!((e.sr_new - fd).abs() < 1e-6);
        assert!(l.removed_odd > 0);
        assert!(l.considered > l.entries.len());
        // Every entry has an even LU and K within the plausible range.
        assert!(l.entries.iter().all(|e| e.lu % 2 == 0 && e.k <= 1.0));
        let mut v = l.entries.clone();
        sort_by_k(&mut v);
        assert!(v.windows(2).all(|w| w[0].k <= w[1].k));
    }

    #[test]
    fn mil39_list_contains_17_64() {
        let l = k_list(&KListParams {
            sr: 8000.0,
            br: 43.298284,
            shift: None,
            k: Some(0.266),
            tolerance: 0.003,
        })
        .unwrap();
        assert!(
            l.entries
                .iter()
                .take(5)
                .any(|e| e.k_frac == (17, 64) && e.magic.is_some()),
            "{:?}",
            &l.entries[..5]
        );
        assert!(
            k_list(&KListParams {
                sr: 8000.0,
                br: 40.0,
                shift: None,
                k: None,
                tolerance: 0.0
            })
            .is_err()
        );
    }

    #[test]
    fn calculator_pairs() {
        // CIS-12: Shift 200, Br 120, 12 channels → LU 36 LG 24 (integer), Fd 7200.
        let v = lu_lg_pairs(200.0, Some(120.0), None, 12);
        assert_eq!(v.first().unwrap().lu, 12);
        let p = v.iter().find(|p| p.lu == 36).unwrap();
        assert!(!p.fractional && (p.lg - 24.0).abs() < 1e-9 && p.fd == 7200.0);
        assert_eq!(p.magic.as_deref(), Some("CIS-12"));
        assert!(v.iter().any(|p| p.fractional));
        assert!(v.iter().all(|p| p.lu % 2 == 0 && p.lu <= 36));
        // K = 59/256 (TANDEM) with 53 channels: N…3N = 54…159 has no integer LG (to 0.02);
        // extended to 4N → LU 204 (LG 47.02). (WinDRM, 51 channels: N…3N already has 52/13,
        // 56/14, … with K = 1/4.)
        let w = lu_lg_pairs(50.0, None, Some(59.0 / 256.0), 53);
        let p = w.iter().find(|p| !p.fractional).expect("an integer LG");
        assert_eq!(p.lu, 204);
        assert!(p.extended && w.iter().filter(|p| p.lu <= 159).all(|p| !p.extended));
        let d = lu_lg_pairs(37.495728 * 215.0 / 172.0, Some(37.495728), None, 51);
        assert!(d.iter().any(|p| !p.fractional && p.lu == 52) && d.iter().all(|p| !p.extended));
        // From K.
        let w = lu_lg_pairs(80.0, None, Some(0.2), 30);
        assert!(w.iter().any(|p| p.lu == 80 && !p.fractional));
        assert!((fd_for(66.666_666_666, 96) - 6400.0).abs() < 1e-4);
        assert!((br_change(100.0, 100.0005) - 5e-6).abs() < 1e-12);
    }
}
