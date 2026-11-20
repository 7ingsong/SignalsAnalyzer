//! Read-only access to source bytes (G-2).

use std::fs::File;
use std::path::Path;

use memmap2::Mmap;

/// Bytes of a source: a read-only memory map of a file, or an owned buffer (tests, in-memory).
#[derive(Debug)]
pub(crate) enum SourceBytes {
    Mapped(Mmap),
    Owned(Vec<u8>),
}

impl SourceBytes {
    /// Map `path` read-only. The file is opened without write access, so it cannot be modified
    /// through this mapping.
    pub(crate) fn open(path: &Path) -> std::io::Result<Self> {
        let file = File::open(path)?;
        if file.metadata()?.len() == 0 {
            return Ok(SourceBytes::Owned(Vec::new()));
        }
        // SAFETY: the mapping is read-only (the file is opened without write access), so this
        // process can never modify the source (G-2). The remaining hazard is *external*
        // modification: if another process truncates the file while it is mapped, touching
        // the vanished pages raises SIGBUS on macOS/Linux (the process crashes; Rust cannot
        // catch it), and concurrent writes make the slice contents change underneath us. We
        // accept this because maps are short-lived: a `WavFile`/`RawFile` lives only for the
        // duration of one load job and is dropped once the samples are decoded into memory.
        // All accesses are bounds-checked against the length captured at map time.
        // TODO(F-8): when maps become long-lived (lazy/tiled decoding of multi-GB files),
        // decode from a private working copy or use positional reads (pread) instead.
        #[allow(unsafe_code)]
        let map = unsafe { Mmap::map(&file)? };
        Ok(SourceBytes::Mapped(map))
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        match self {
            SourceBytes::Mapped(m) => m,
            SourceBytes::Owned(v) => v,
        }
    }
}
