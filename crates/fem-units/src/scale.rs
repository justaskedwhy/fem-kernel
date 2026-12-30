//! Exact scale factors: `10^pow10 × π^pi_pow × num/den` (D-067).

use crate::UnitsError;

/// Exact scale of a unit relative to its coherent SI unit:
/// `10^pow10 × π^pi_pow × num/den` (D-067).
///
/// Examples: `"in"` = 254/1 × 10^-4 m; `"deg"` = π × 1/180 rad;
/// `"kPa"` = 10^3 Pa; `"min"` = 60 s; `"Pa"` and `"N/m^2"` both have scale 1.
///
/// A scale is always stored in one canonical form, so two equal scales are
/// equal bit for bit (and `==` is the right comparison):
///
/// - `num` and `den` share no factor,
/// - `den` has no factor 2 or 5 (those move into `pow10`),
/// - `num` is not a multiple of 10 (tens move into `pow10`).
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub struct Scale {
    /// Power of ten.
    pub pow10: i16,
    /// Power of π.
    pub pi_pow: i8,
    /// Numerator, at least 1.
    pub num: u64,
    /// Denominator, at least 1.
    pub den: u64,
}

// `mul` and `div` return a Result (exact scales can overflow), so they are
// plain methods rather than the `*` and `/` operators.
#[allow(clippy::should_implement_trait)]
impl Scale {
    /// The scale 1.
    pub const ONE: Scale = Scale {
        pow10: 0,
        pi_pow: 0,
        num: 1,
        den: 1,
    };

    /// Builds a scale and brings it into canonical form.
    pub fn new(pow10: i16, pi_pow: i8, num: u64, den: u64) -> Result<Scale, UnitsError> {
        if num == 0 || den == 0 {
            return Err(UnitsError::Overflow);
        }
        normalize(pow10 as i32, pi_pow as i32, num as u128, den as u128)
    }

    /// `self × rhs`.
    pub fn mul(self, rhs: Scale) -> Result<Scale, UnitsError> {
        normalize(
            self.pow10 as i32 + rhs.pow10 as i32,
            self.pi_pow as i32 + rhs.pi_pow as i32,
            self.num as u128 * rhs.num as u128,
            self.den as u128 * rhs.den as u128,
        )
    }

    /// `1 / self`.
    pub fn recip(self) -> Result<Scale, UnitsError> {
        normalize(
            -(self.pow10 as i32),
            -(self.pi_pow as i32),
            self.den as u128,
            self.num as u128,
        )
    }

    /// `self / rhs`.
    pub fn div(self, rhs: Scale) -> Result<Scale, UnitsError> {
        self.mul(rhs.recip()?)
    }

    /// `self^n`, by repeated multiplication so overflow is detected.
    pub fn powi(self, n: i8) -> Result<Scale, UnitsError> {
        let base = if n < 0 { self.recip()? } else { self };
        let mut out = Scale::ONE;
        for _ in 0..n.unsigned_abs() {
            out = out.mul(base)?;
        }
        Ok(out)
    }

    /// `v` times this scale. Tens in the denominator are divided by, so that
    /// 9 ms are 0.009 s and not 0.009000000000000001 s. Values of a
    /// problem file and the points of a mesh are brought into the problem's
    /// units this way, once, when they are loaded (D-159, D-160); nothing is
    /// rescaled during the run (D-015).
    pub fn apply(self, v: f64) -> f64 {
        let v = v * std::f64::consts::PI.powi(self.pi_pow.into());
        let tens = 10f64.powi(self.pow10.unsigned_abs().into());
        // Whole numbers first, so that 0.1 min is 6 s and not a bit more.
        match self.pow10 {
            0.. => v * (self.num as f64 * tens) / self.den as f64,
            _ => v * self.num as f64 / (tens * self.den as f64),
        }
    }

    /// The scale as a floating-point number, for messages.
    pub fn to_f64(self) -> f64 {
        10f64.powi(self.pow10 as i32)
            * std::f64::consts::PI.powi(self.pi_pow as i32)
            * (self.num as f64 / self.den as f64)
    }
}

fn gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn normalize(mut p: i32, pi: i32, mut n: u128, mut d: u128) -> Result<Scale, UnitsError> {
    let g = gcd(n, d);
    n /= g;
    d /= g;
    // Move 2s and 5s out of the denominator: 1/2 = 5/10, 1/5 = 2/10.
    while d % 2 == 0 {
        d /= 2;
        n = n.checked_mul(5).ok_or(UnitsError::Overflow)?;
        p -= 1;
    }
    while d % 5 == 0 {
        d /= 5;
        n = n.checked_mul(2).ok_or(UnitsError::Overflow)?;
        p -= 1;
    }
    while n % 10 == 0 {
        n /= 10;
        p += 1;
    }
    let g = gcd(n, d);
    n /= g;
    d /= g;
    Ok(Scale {
        pow10: i16::try_from(p).map_err(|_| UnitsError::Overflow)?,
        pi_pow: i8::try_from(pi).map_err(|_| UnitsError::Overflow)?,
        num: u64::try_from(n).map_err(|_| UnitsError::Overflow)?,
        den: u64::try_from(d).map_err(|_| UnitsError::Overflow)?,
    })
}
