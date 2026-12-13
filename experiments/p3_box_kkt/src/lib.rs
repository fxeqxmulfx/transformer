//! Box-KKT points of the flat-spectrum cross-entropy model at p = 3 whose product is c K.
//!
//! The task is f(a, b) = a³ + ab = a(1 + b) mod 3 and K_ab = ω^{f(a,b)}. At X = c K the
//! cross-entropy gradient is −κ K_Ω, so a KKT point of Xie and Li's box problem
//! (‖θ‖_∞ ≤ 1/λ, here λ = 1) with U Vᴴ = c K is a set of columns (u, v), each a partial optimum
//! of b(u, v) = Re(uᴴ K_Ω v) on the box, whose products u vᴴ sum to c K.
pub mod cells;
pub mod exact;
pub mod families;
pub mod q3;
