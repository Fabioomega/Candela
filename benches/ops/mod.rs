//! The operation suite, one module per category. Each module exposes
//! `register(&mut Suite)`; nothing here talks to criterion directly.

use crate::harness::Suite;

pub mod binary;
pub mod fusion;
pub mod layout;
pub mod matmul;
pub mod overhead;
pub mod reduction;
pub mod unary;

pub fn register_all(s: &mut Suite) {
    binary::register(s);
    unary::register(s);
    fusion::register(s);
    reduction::register(s);
    matmul::register(s);
    layout::register(s);
    overhead::register(s);
}
