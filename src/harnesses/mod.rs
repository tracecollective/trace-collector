//! Upstream coding-agent harness adapters for discovery and native extraction.
//!
//! Each adapter enforces strict `--allow-root` isolation so mixed-project stores
//! (especially shared SQLite databases like Hermes `state.db`) never leak
//! unrelated repositories into discovery or preparation.

pub mod antigravity;
pub mod hermes;
pub mod opencode;
pub mod pi;

use crate::discover::DiscoveredSession;

/// Per-adapter discovery output aggregated by [`crate::discover::discover_sessions`].
#[derive(Debug, Default)]
pub struct HarnessDiscovery {
    pub scanned: usize,
    pub skipped_outside_roots: usize,
    pub sessions: Vec<DiscoveredSession>,
}
