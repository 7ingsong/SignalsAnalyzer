//! Tester M6 OFDM sweeps, one test binary so that libtest runs them in parallel (they were
//! three single-test binaries run one after another):
//!
//! * `qa4`: Find CT → ADP → Channels on the §14 presets as the user sees them;
//! * `qa7`: the ADP reliability flag on OFDM and non-OFDM inputs;
//! * `qa8`: the assumed Magic K (correct, wrong far / near, absent).

#[path = "m6_ofdm_qa_sweeps/qa4.rs"]
mod qa4;
#[path = "m6_ofdm_qa_sweeps/qa7.rs"]
mod qa7;
#[path = "m6_ofdm_qa_sweeps/qa8.rs"]
mod qa8;
