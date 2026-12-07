//! `sa session` (E-5): list a saved session and replay its operation graph headless.

use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use clap::{Args, Subcommand};
use sa_session::{Recipe, Session, SourceChoice, SourceStatus};

/// `sa session …`.
#[derive(Debug, Subcommand)]
pub enum SessionCmd {
    /// List the sources (with their fingerprint check), the documents with their operations
    /// and the windows of a .sasession file.
    Info(InfoArgs),
    /// Re-run the operation chain of a session from its sources and write the derived signals
    /// (32-bit float WAV with the operation in the saOP metadata) to a directory.
    Replay(ReplayArgs),
}

#[derive(Debug, Args)]
pub struct InfoArgs {
    /// Session file.
    file: PathBuf,
    /// Print the session as JSON (as stored) instead of the listing.
    #[arg(long)]
    json: bool,
}

#[derive(Debug, Args)]
pub struct ReplayArgs {
    /// Session file.
    file: PathBuf,
    /// Output directory (created if needed).
    #[arg(long)]
    out: PathBuf,
    /// Read source N (0-based, as listed by `sa session info`) from PATH instead of its saved
    /// path (Locate…). Repeatable.
    #[arg(long = "source", value_name = "N=PATH")]
    sources: Vec<String>,
    /// Skip source N: the documents made from it are not written (a note, not an error: the
    /// exit status stays 0 when everything else was replayed). Repeatable.
    #[arg(long = "skip", value_name = "N")]
    skip: Vec<usize>,
    /// Use sources whose fingerprint does not match (Open anyway); otherwise that is an error.
    #[arg(long)]
    force: bool,
    /// Also write the documents opened from files (copies of the sources), not only derived
    /// ones.
    #[arg(long)]
    all: bool,
    /// Only the documents whose windows were open (closed history nodes are skipped).
    #[arg(long)]
    open_only: bool,
}

/// Run a `sa session` command.
pub fn run(cmd: &SessionCmd, out: &mut impl Write) -> Result<()> {
    match cmd {
        SessionCmd::Info(a) => info(a, out),
        SessionCmd::Replay(a) => replay(a, out),
    }
}

fn load(file: &Path) -> Result<Session> {
    Session::load(file).with_context(|| format!("{}", file.display()))
}

fn info(a: &InfoArgs, out: &mut impl Write) -> Result<()> {
    let s = load(&a.file)?;
    if a.json {
        writeln!(out, "{}", s.to_json())?;
        return Ok(());
    }
    writeln!(out, "Session: {}", a.file.display())?;
    writeln!(out, "Format version: {} ({})", s.version, s.writer)?;
    writeln!(
        out,
        "Shared: Br {}{}, Sc {}",
        s.shared.br,
        if s.shared.br_set { "" } else { " (default)" },
        s.shared.sc.map_or("-".to_string(), |v| v.to_string())
    )?;
    writeln!(out, "Sources: {}", s.sources.len())?;
    for (i, (src, st)) in s.sources.iter().zip(s.check_sources()).enumerate() {
        writeln!(
            out,
            "  [{i}] {}  ({})  {}",
            src.path.display(),
            src.open.describe(),
            st.describe()
        )?;
        if let Some(fp) = &src.fingerprint {
            writeln!(
                out,
                "      size {} bytes, head {}, tail {}",
                fp.size, fp.head, fp.tail
            )?;
        }
    }
    writeln!(out, "Documents: {}", s.nodes.len())?;
    for n in &s.nodes {
        writeln!(
            out,
            "  #{}{}  {}  [{}]  {}",
            n.id,
            n.parent.map_or(String::new(), |p| format!(" <- #{p}")),
            n.op.name,
            if n.open { "open" } else { "closed" },
            n.title
        )?;
        writeln!(out, "      recipe: {}", n.recipe.describe())?;
        let p = n.params.summary();
        if !p.is_empty() {
            writeln!(out, "      params: {p}")?;
        }
        if n.selection != sa_core::Selection::default() {
            writeln!(
                out,
                "      markers: V {:?}  H {:?}",
                n.selection.time, n.selection.freq
            )?;
        }
    }
    writeln!(out, "Windows: {}", s.windows.len())?;
    for w in &s.windows {
        writeln!(out, "  {} on #{}", w.kind, w.doc)?;
    }
    Ok(())
}

fn replay(a: &ReplayArgs, out: &mut impl Write) -> Result<()> {
    let s = load(&a.file)?;
    let mut choices: Vec<SourceChoice> = s
        .sources
        .iter()
        .map(|r| SourceChoice::Use(r.path.clone()))
        .collect();
    for kv in &a.sources {
        let (n, p) = kv
            .split_once('=')
            .with_context(|| format!("expected N=PATH, got '{kv}'"))?;
        let n: usize = n
            .trim()
            .parse()
            .with_context(|| format!("bad source '{n}'"))?;
        let c = choices
            .get_mut(n)
            .with_context(|| format!("no source {n} (the session has {})", s.sources.len()))?;
        *c = SourceChoice::Use(PathBuf::from(p));
    }
    for &n in &a.skip {
        let c = choices
            .get_mut(n)
            .with_context(|| format!("no source {n} (the session has {})", s.sources.len()))?;
        *c = SourceChoice::Skip;
    }
    // Missing / changed sources: an error unless skipped or --force.
    for (i, (src, c)) in s.sources.iter().zip(&choices).enumerate() {
        let SourceChoice::Use(p) = c else { continue };
        let st = SourceStatus::check(p, src.fingerprint.as_ref());
        match st {
            SourceStatus::Missing | SourceStatus::Unreadable(_) => bail!(
                "source [{i}] {}: {} (use --source {i}=PATH or --skip {i})",
                p.display(),
                st.describe()
            ),
            SourceStatus::Changed(_) if !a.force => bail!(
                "source [{i}] {}: {} (use --force to open it anyway)",
                p.display(),
                st.describe()
            ),
            _ => {}
        }
    }
    std::fs::create_dir_all(&a.out).with_context(|| format!("{}", a.out.display()))?;
    let wanted: Vec<u64> = s
        .nodes
        .iter()
        .filter(|n| a.all || !matches!(n.recipe, Recipe::Open { .. }))
        .filter(|n| !a.open_only || n.open)
        .map(|n| n.id)
        .collect();
    // Each document is written as soon as it is computed (memory: one dependency chain).
    let mut write_err: Option<anyhow::Error> = None;
    let mut write = |rn: sa_session::ReplayedNode| -> Result<()> {
        let Some(n) = s.node(rn.id) else {
            return Ok(());
        };
        let path = a
            .out
            .join(format!("{:03}_{}.wav", rn.id, file_part(&n.op.name)));
        if s.sources
            .iter()
            .any(|src| sa_io::same_file(&path, &src.path))
        {
            bail!("refusing to overwrite a source file: {}", path.display());
        }
        let meta = sa_analysis::ops::doc_meta(&n.op, &n.params).to_json();
        let meta = sa_core::DocMeta::with_iq(
            &meta,
            matches!(rn.signal.samples, sa_core::Samples::Complex(_)),
        );
        sa_io::write_wav_file_meta(
            &path,
            &rn.signal.samples,
            rn.signal.info.sample_rate,
            sa_io::WavSampleFormat::Float32,
            Some(&meta),
        )
        .with_context(|| format!("{}", path.display()))?;
        writeln!(
            out,
            "#{} {} -> {} ({} samples, {} Hz)",
            rn.id,
            n.op.name,
            path.display(),
            rn.signal.info.len,
            rn.signal.info.sample_rate
        )?;
        Ok(())
    };
    let r = sa_session::replay_each(
        &s.nodes,
        &s.sources,
        &choices,
        &Default::default(),
        &wanted,
        &sa_dsp::no_progress,
        &mut |rn| match write(rn) {
            Ok(()) => true,
            Err(e) => {
                write_err = Some(e);
                false
            }
        },
    );
    if let Some(e) = write_err {
        return Err(e);
    }
    let failed = r.map_err(|_| anyhow::anyhow!("cancelled"))?;
    // Documents made from a skipped source are not written by request: a note, not an error.
    let from_skipped = |id: u64| {
        let mut cur = s.node(id);
        let mut steps = 0;
        while let Some(n) = cur {
            if let Recipe::Open { source, .. } = n.recipe {
                return a.skip.contains(&source);
            }
            steps += 1;
            if steps > s.nodes.len() {
                break;
            }
            cur = n.parent.and_then(|p| s.node(p));
        }
        false
    };
    let (mut skipped, mut missing) = (0, 0);
    for (id, m) in &failed {
        if !wanted.contains(id) {
            continue;
        }
        if from_skipped(*id) {
            skipped += 1;
        } else {
            missing += 1;
            writeln!(out, "#{id} not replayed: {m}")?;
        }
    }
    if skipped > 0 {
        writeln!(
            out,
            "note: {skipped} document(s) not written: made from a skipped source"
        )?;
    }
    if missing > 0 {
        bail!("{missing} document(s) could not be replayed");
    }
    Ok(())
}

fn file_part(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect()
}
