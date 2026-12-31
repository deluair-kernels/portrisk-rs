//! Return attribution, cross-sectional estimation and factor portfolio risk.
//! Inputs are decimal returns in a common horizon. Matrix rows are observations.
#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]
pub mod attribution;
pub mod batch;
pub mod estimation;
pub mod risk;
pub mod rolling;

pub type Result<T> = std::result::Result<T, String>;
