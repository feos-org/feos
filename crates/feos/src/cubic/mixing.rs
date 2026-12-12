//! Mixing rules for the mixture parameters `a` and `b`.
use std::fmt;

/// Mixing rule of a cubic equation of state.
///
/// Each variant includes its rules for the cross parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MixingRule {
    /// Van der Waals one-fluid mixing rules
    ///
    /// $$a=\sum_i\sum_jx_ix_j\sqrt{a_ia_j}\left(1-k_{ij}\right),~~~~b=\sum_i\sum_jx_ix_j\frac{b_i+b_j}{2}\left(1-l_{ij}\right)$$
    VanDerWaals,
}

impl fmt::Display for MixingRule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::VanDerWaals => write!(f, "van der Waals one-fluid"),
        }
    }
}
