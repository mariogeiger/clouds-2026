//! clouds 2026: wind blows over the Matterhorn; the moist air it lifts cools and condenses into
//! clouds; their rain and snow feed the ground and the forest that lives on it.
//!
//! The 2026 version of Gil Badel and Mario Geiger's EPFL project of 2013, all on the GPU with
//! WebGPU: an anelastic moist atmosphere on a staggered grid over real terrain, clouds ray
//! marched through it, a forest grown by its weather.

pub mod app;
pub mod atmosphere;
pub mod forest;
pub mod gpu;
pub mod pressure;
pub mod render;
pub mod shaders;
pub mod sounding;
pub mod terrain;
pub mod thermo;
#[cfg(target_arch = "wasm32")]
pub mod web;
