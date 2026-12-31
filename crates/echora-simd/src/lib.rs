//! The guest's SIMD and floating-point operations (`echora_guest::simd`
//! declares them; generated code reaches them through the exported symbols
//! below, so this crate rebuilds alone when an operation changes).
#![allow(unsafe_code)]

use echora_guest::Trap;
use echora_guest::cpu::Cpu;
#[allow(unused_imports)]
use echora_guest::simd::*;
use echora_guest::view::GuestView;

// ----------------------------------------------------------------------------
// Register access
// ----------------------------------------------------------------------------

fn bits_of(size: FpSize) -> u32 {
    match size {
        FpSize::S => 32,
        FpSize::D => 64,
    }
}

fn read_fp(cpu: &Cpu, index: u8, size: FpSize) -> u64 {
    let value = cpu.vectors[index as usize];
    match size {
        FpSize::S => value as u32 as u64,
        FpSize::D => value as u64,
    }
}

/// Scalar writes zero every bit above the written element.
fn write_fp(cpu: &mut Cpu, index: u8, size: FpSize, value: u64) {
    cpu.vectors[index as usize] = match size {
        FpSize::S => u128::from(value as u32),
        FpSize::D => u128::from(value),
    };
}

fn element_mask(bytes: u8) -> u128 {
    if bytes >= 16 {
        u128::MAX
    } else {
        (1u128 << (u32::from(bytes) * 8)) - 1
    }
}

fn read_element(cpu: &Cpu, index: u8, bytes: u8, lane: u8) -> u128 {
    (cpu.vectors[index as usize] >> (u32::from(lane) * u32::from(bytes) * 8)) & element_mask(bytes)
}

// ----------------------------------------------------------------------------
// FPCR / NaN handling
// ----------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Mode {
    fz: bool,
    dn: bool,
}

fn mode(cpu: &Cpu) -> Result<Mode, Trap> {
    let fpcr = cpu.fpcr;
    if fpcr & (FPCR_RMODE | FPCR_AH | FPCR_FZ16) != 0 {
        return Err(mode_error(cpu));
    }
    Ok(Mode {
        fz: fpcr & FPCR_FZ != 0,
        dn: fpcr & FPCR_DN != 0,
    })
}

/// The trap for an FPCR `mode` does not implement (out of the hot path).
#[cold]
#[inline(never)]
fn mode_error(cpu: &Cpu) -> Trap {
    let fpcr = cpu.fpcr;
    if fpcr & FPCR_RMODE != 0 {
        Trap::InvalidState {
            message: format!(
                "FPCR rounding mode {} is not implemented at {:#x}",
                (fpcr >> 22) & 3,
                cpu.pc
            ),
        }
    } else {
        Trap::InvalidState {
            message: format!("FPCR.AH/FZ16 behaviour is not implemented at {:#x}", cpu.pc),
        }
    }
}

/// Raw-bit view of one IEEE format.
#[derive(Clone, Copy)]
struct Format {
    bits: u32,
    exponent_bits: u32,
}

impl Format {
    const fn of(size: FpSize) -> Self {
        match size {
            FpSize::S => Self {
                bits: 32,
                exponent_bits: 8,
            },
            FpSize::D => Self {
                bits: 64,
                exponent_bits: 11,
            },
        }
    }
    fn fraction_bits(self) -> u32 {
        self.bits - 1 - self.exponent_bits
    }
    fn sign_bit(self) -> u64 {
        1 << (self.bits - 1)
    }
    fn exponent_mask(self) -> u64 {
        ((1u64 << self.exponent_bits) - 1) << self.fraction_bits()
    }
    fn fraction_mask(self) -> u64 {
        (1u64 << self.fraction_bits()) - 1
    }
    fn quiet_bit(self) -> u64 {
        1 << (self.fraction_bits() - 1)
    }
    fn is_nan(self, value: u64) -> bool {
        value & self.exponent_mask() == self.exponent_mask() && value & self.fraction_mask() != 0
    }
    fn is_signaling(self, value: u64) -> bool {
        self.is_nan(value) && value & self.quiet_bit() == 0
    }
    fn is_denormal(self, value: u64) -> bool {
        value & self.exponent_mask() == 0 && value & self.fraction_mask() != 0
    }
    fn default_nan(self) -> u64 {
        self.exponent_mask() | self.quiet_bit()
    }
    /// The only normal magnitude a tiny unrounded result can round to.
    fn smallest_normal(self) -> u64 {
        1 << self.fraction_bits()
    }
}

struct Fp<'a> {
    cpu: &'a mut Cpu,
    mode: Mode,
    format: Format,
    size: FpSize,
}

impl<'a> Fp<'a> {
    fn new(cpu: &'a mut Cpu, size: FpSize) -> Result<Self, Trap> {
        let mode = mode(cpu)?;
        Ok(Self {
            cpu,
            mode,
            format: Format::of(size),
            size,
        })
    }

    fn raise(&mut self, flags: u32) {
        self.cpu.fpsr |= flags;
    }

    /// FPUnpack's flush of denormal inputs when FPCR.FZ is set.
    fn input(&mut self, value: u64) -> u64 {
        if self.mode.fz && self.format.is_denormal(value) {
            self.raise(FPSR_IDC);
            value & self.format.sign_bit()
        } else {
            value
        }
    }

    fn quiet(&self, value: u64) -> u64 {
        if self.mode.dn {
            self.format.default_nan()
        } else {
            value | self.format.quiet_bit()
        }
    }

    /// FPProcessNaNs over the operands in architectural order.
    fn process_nans(&mut self, operands: &[u64]) -> Option<u64> {
        if let Some(&nan) = operands.iter().find(|v| self.format.is_signaling(**v)) {
            self.raise(FPSR_IOC);
            return Some(self.quiet(nan));
        }
        operands
            .iter()
            .find(|v| self.format.is_nan(**v))
            .map(|&nan| self.quiet(nan))
    }

    fn to_f64(&self, value: u64) -> f64 {
        match self.size {
            FpSize::S => f64::from(f32::from_bits(value as u32)),
            FpSize::D => f64::from_bits(value),
        }
    }

    /// Final rounding of an exactly computed or natively rounded result:
    /// default NaN for invalid operations, overflow and FZ output flushing.
    fn output(&mut self, value: u64, finite_inputs: bool) -> u64 {
        if self.format.is_nan(value) {
            self.raise(FPSR_IOC);
            return self.format.default_nan();
        }
        let infinite = value & !self.format.sign_bit() == self.format.exponent_mask();
        if infinite && finite_inputs {
            // FPRound: an overflow is inexact too.
            self.raise(FPSR_OFC | FPSR_IXC);
        }
        if self.mode.fz && self.format.is_denormal(value) {
            // FPRound with FPCR.FZ: a result below the normal range is a
            // zero of its sign, and Underflow is raised.
            self.raise(FPSR_UFC);
            return value & self.format.sign_bit();
        }
        value
    }

    /// FPRound's underflow, where the unrounded result is nonzero and below
    /// the normal range (`tiny`): with FPCR.FZ a zero of its sign and UFC;
    /// otherwise the host's rounded `raw`, with UFC and IXC when it is
    /// `inexact`. None when the result is not tiny (`output` as usual).
    fn underflow(&mut self, raw: u64, tiny: bool, inexact: bool) -> Option<u64> {
        if !tiny {
            return None;
        }
        if self.mode.fz {
            self.raise(FPSR_UFC);
            return Some(raw & self.format.sign_bit());
        }
        if inexact {
            self.raise(FPSR_UFC | FPSR_IXC);
        }
        Some(raw)
    }

    /// Whether the product (or with `divide` the quotient) of finite nonzero
    /// `a` and `b`, rounded by the host to `raw`, is tiny before rounding,
    /// and whether `raw` is inexact. Single precision is decided exactly in
    /// double (a product of singles is exact there); double precision from
    /// `raw` below the normal range, its exactness from a residual.
    fn tiny_product(&self, divide: bool, a: u64, b: u64, raw: u64) -> (bool, bool) {
        let format = self.format;
        if is_zero(format, a)
            || is_zero(format, b)
            || !self.is_finite(a)
            || !self.is_finite(b)
            || !self.is_finite(raw)
        {
            return (false, false);
        }
        match self.size {
            FpSize::S => {
                let x = f64::from(f32::from_bits(a as u32));
                let y = f64::from(f32::from_bits(b as u32));
                let r = f64::from(f32::from_bits(raw as u32));
                let smallest = f64::from(f32::MIN_POSITIVE);
                if divide {
                    (
                        (x / y).abs() < smallest,
                        // r * y is exact in double.
                        r * y != x,
                    )
                } else {
                    let product = x * y;
                    (product.abs() < smallest, product != r)
                }
            }
            FpSize::D => {
                let magnitude = raw & !format.sign_bit();
                if magnitude > format.smallest_normal() {
                    return (false, false);
                }
                let (x, y, r) = (f64::from_bits(a), f64::from_bits(b), f64::from_bits(raw));
                // Scaled by 2^600 (exact, and in range: the result is
                // tiny), the residual of the rounding is not lost below the
                // subnormals.
                let scale = f64::from_bits((1023u64 + 600) << 52);
                if magnitude == format.smallest_normal() {
                    // Rounded to the smallest normal: tiny (and so inexact)
                    // when the exact value is below it, which the sign of the
                    // scaled residual tells.
                    let (x, y, r) = (x.abs(), y.abs(), r.abs());
                    let tiny = if divide {
                        (r * scale).fused(y, -(x * scale)) > 0.0
                    } else {
                        let (small, large) = if x < y { (x, y) } else { (y, x) };
                        (small * scale).fused(large, -(r * scale)) < 0.0
                    };
                    return (tiny, tiny);
                }
                let inexact = r == 0.0
                    || if divide {
                        r.fused(y, -x) != 0.0
                    } else {
                        let (small, large) = if x.abs() < y.abs() { (x, y) } else { (y, x) };
                        (small * scale).fused(large, -(r * scale)) != 0.0
                    };
                (true, inexact)
            }
        }
    }

    fn is_finite(&self, value: u64) -> bool {
        value & self.format.exponent_mask() != self.format.exponent_mask()
    }
}

macro_rules! native {
    ($size:expr, $a:expr, $b:expr, |$x:ident, $y:ident| $body:expr) => {
        match $size {
            FpSize::S => {
                let $x = f32::from_bits($a as u32);
                let $y = f32::from_bits($b as u32);
                u64::from(($body).to_bits())
            }
            FpSize::D => {
                let $x = f64::from_bits($a);
                let $y = f64::from_bits($b);
                ($body).to_bits()
            }
        }
    };
}

/// `mul_add` through the processor's fused multiply-add where it has one.
/// The crate is built for the baseline x86-64, where `mul_add` is the
/// software routine (correct, but tens of times slower); the result is the
/// same correctly rounded one either way.
trait Fused: Sized {
    fn fused(self, y: Self, z: Self) -> Self;
}

macro_rules! fused {
    ($float:ty) => {
        impl Fused for $float {
            #[inline]
            fn fused(self, y: Self, z: Self) -> Self {
                #[cfg(target_arch = "x86_64")]
                {
                    #[target_feature(enable = "fma")]
                    fn hardware(x: $float, y: $float, z: $float) -> $float {
                        x.mul_add(y, z)
                    }
                    if std::arch::is_x86_feature_detected!("fma") {
                        // SAFETY: the processor has the feature (just checked).
                        return unsafe { hardware(self, y, z) };
                    }
                }
                self.mul_add(y, z)
            }
        }
    };
}
fused!(f32);
fused!(f64);

fn is_zero(format: Format, value: u64) -> bool {
    value & !format.sign_bit() == 0
}

fn is_infinity(format: Format, value: u64) -> bool {
    value & !format.sign_bit() == format.exponent_mask()
}

/// Whether round-to-nearest `raw`, the host's result of `op` on `a` and
/// `b`, differs from the exact result (FPSR.IXC), decided by an error-free
/// transformation: the rounding error of a sum (two-sum) and the residual
/// of a product, quotient or root (one fused multiply-add) are computed
/// exactly, so a nonzero one means a rounded result. Only for normal
/// operands or zeros and a normal result; anything else, and a residual too
/// small to represent, answers `false` (inexactness there stays unmodeled).
fn rounded(format: Format, size: FpSize, op: FpBinaryOp, a: u64, b: u64, raw: u64) -> bool {
    let exponent = format.exponent_mask();
    let normal = |value: u64| {
        let field = value & exponent;
        field != 0 && field != exponent
    };
    let usable = |value: u64| normal(value) || is_zero(format, value);
    if !(usable(a) && usable(b) && normal(raw)) {
        return false;
    }
    macro_rules! residual {
        ($float:ty, $from:expr) => {{
            let (x, y, r): ($float, $float, $float) = ($from(a), $from(b), $from(raw));
            match op {
                FpBinaryOp::Add | FpBinaryOp::Sub => {
                    let y = if op == FpBinaryOp::Sub { -y } else { y };
                    let virtual_y = r - x;
                    (x - (r - virtual_y)) + (y - virtual_y) != 0.0
                }
                FpBinaryOp::Mul | FpBinaryOp::NegMul => x.fused(y, -r) != 0.0,
                FpBinaryOp::Div => r.fused(y, -x) != 0.0,
                _ => false,
            }
        }};
    }
    match size {
        FpSize::S => residual!(f32, |value: u64| f32::from_bits(value as u32)),
        FpSize::D => residual!(f64, f64::from_bits),
    }
}

// ----------------------------------------------------------------------------
// Execution
// ----------------------------------------------------------------------------

/// Whether the helpers accept `cpu`'s FPCR (no directed rounding, no
/// alternate half-precision or FZ16 handling), and with FZ: `Some(fz)`.
#[inline(always)]
fn accepted_mode(cpu: &Cpu) -> Option<bool> {
    (cpu.fpcr & (FPCR_RMODE | FPCR_AH | FPCR_FZ16) == 0).then_some(cpu.fpcr & FPCR_FZ != 0)
}

/// A float's class by its raw bits, for the fast paths below: `Number`
/// for a normal or a zero, `Denormal`, or `Special` (an infinity or a NaN).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Class {
    Number,
    Denormal,
    Special,
}

#[inline(always)]
fn class(size: FpSize, value: u64) -> Class {
    let (exponent, magnitude) = match size {
        FpSize::S => (0x7f80_0000, value & 0x7fff_ffff),
        FpSize::D => (0x7ff0_0000_0000_0000, value & 0x7fff_ffff_ffff_ffff),
    };
    let field = value & exponent;
    if field == exponent {
        Class::Special
    } else if field == 0 && magnitude != 0 {
        Class::Denormal
    } else {
        Class::Number
    }
}

#[inline(always)]
fn sign_of(size: FpSize, value: u64) -> u64 {
    match size {
        FpSize::S => value & 0x8000_0000,
        FpSize::D => value & 0x8000_0000_0000_0000,
    }
}

/// `fp_unary`'s fast path: FSQRT of a non-negative number or a zero, and
/// FRINT* of anything but a NaN, are the host's as the exact path computes
/// them, raising Inexact as it does (an inexact root, FRINTX of a
/// non-integer); under FZ a denormal operand is flushed to a zero of its
/// sign first (IDC).
#[inline]
pub fn fp_unary(cpu: &mut Cpu, op: FpUnaryOp, size: FpSize, rd: u8, rn: u8) -> Result<(), Trap> {
    let value = read_fp(cpu, rn, size);
    if stats::enabled() {
        stats::note_scalar("fp_unary", &format!("{op:?}"), cpu, size, &[value]);
    }
    if let (Some(fz), FpUnaryOp::Sqrt | FpUnaryOp::Round(_) | FpUnaryOp::RoundExact) =
        (accepted_mode(cpu), op)
    {
        let class = class(size, value);
        let flush = fz && class == Class::Denormal;
        let operand = if flush { sign_of(size, value) } else { value };
        let sign = sign_of(size, operand);
        let native = match op {
            // A negative number but a zero is an invalid operation (IOC).
            FpUnaryOp::Sqrt => (class != Class::Special && (sign == 0 || operand == sign))
                .then(|| native!(size, operand, 0, |x, _y| x.sqrt())),
            FpUnaryOp::Round(rounding) => (!Format::of(size).is_nan(operand))
                .then(|| native!(size, operand, 0, |x, _y| round(x, rounding))),
            _ => (!Format::of(size).is_nan(operand))
                .then(|| native!(size, operand, 0, |x, _y| round(x, Rounding::Nearest))),
        };
        if let Some(raw) = native {
            let inexact = match op {
                FpUnaryOp::Sqrt => sqrt_inexact(size, operand, raw),
                FpUnaryOp::RoundExact => raw != operand,
                _ => false,
            };
            if flush {
                cpu.fpsr |= FPSR_IDC;
            }
            if inexact {
                cpu.fpsr |= FPSR_IXC;
            }
            write_fp(cpu, rd, size, raw);
            return Ok(());
        }
    }
    fp_unary_exact(cpu, op, size, rd, rn)
}

#[inline(never)]
fn fp_unary_exact(cpu: &mut Cpu, op: FpUnaryOp, size: FpSize, rd: u8, rn: u8) -> Result<(), Trap> {
    let value = read_fp(cpu, rn, size);
    let format = Format::of(size);
    let result = match op {
        // FMOV, FABS and FNEG are bitwise and never trap or flush.
        FpUnaryOp::Mov => value,
        FpUnaryOp::Abs => value & !format.sign_bit(),
        FpUnaryOp::Neg => value ^ format.sign_bit(),
        FpUnaryOp::Sqrt => {
            let mut fp = Fp::new(cpu, size)?;
            let value = fp.input(value);
            if let Some(nan) = fp.process_nans(&[value]) {
                nan
            } else if value & format.sign_bit() != 0 && !is_zero(format, value) {
                fp.raise(FPSR_IOC);
                format.default_nan()
            } else {
                let raw = native!(size, value, 0, |x, _y| x.sqrt());
                if sqrt_inexact(size, value, raw) {
                    fp.raise(FPSR_IXC);
                }
                fp.output(raw, false)
            }
        }
        FpUnaryOp::Round(_) | FpUnaryOp::RoundExact => {
            let rounding = if let FpUnaryOp::Round(r) = op {
                r
            } else {
                Rounding::Nearest
            };
            let mut fp = Fp::new(cpu, size)?;
            let value = fp.input(value);
            if let Some(nan) = fp.process_nans(&[value]) {
                nan
            } else {
                let raw = native!(size, value, 0, |x, _y| round(x, rounding));
                // FRINTX raises Inexact when the result is not the operand
                // (FPRoundInt with exact); the other FRINTs raise nothing.
                if op == FpUnaryOp::RoundExact && raw != value {
                    fp.raise(FPSR_IXC);
                }
                raw
            }
        }
    };
    write_fp(cpu, rd, size, result);
    Ok(())
}

/// Whether `raw`, the host's correctly rounded square root of the
/// non-negative number or zero `value`, is inexact: whether `raw * raw` is
/// not `value`, computed exactly (a single's square in a double; a double's
/// by one fused multiply-add, scaled by an even power of two out of the
/// range where the residual could underflow).
fn sqrt_inexact(size: FpSize, value: u64, raw: u64) -> bool {
    match size {
        FpSize::S => {
            let r = f64::from(f32::from_bits(raw as u32));
            r * r != f64::from(f32::from_bits(value as u32))
        }
        FpSize::D => {
            let (x, r) = (f64::from_bits(value), f64::from_bits(raw));
            if !x.is_finite() || x == 0.0 {
                return false;
            }
            let (x, r) = if x < 1.0e-200 {
                (x * 2f64.powi(600), r * 2f64.powi(300))
            } else {
                (x, r)
            };
            r.fused(r, -x) != 0.0
        }
    }
}

trait Rint: Copy {
    fn round_with(self, rounding: Rounding) -> Self;
}

impl Rint for f32 {
    fn round_with(self, rounding: Rounding) -> Self {
        match rounding {
            Rounding::Nearest => self.round_ties_even(),
            Rounding::Plus => self.ceil(),
            Rounding::Minus => self.floor(),
            Rounding::Zero => self.trunc(),
            Rounding::Away => self.round(),
        }
    }
}

impl Rint for f64 {
    fn round_with(self, rounding: Rounding) -> Self {
        match rounding {
            Rounding::Nearest => self.round_ties_even(),
            Rounding::Plus => self.ceil(),
            Rounding::Minus => self.floor(),
            Rounding::Zero => self.trunc(),
            Rounding::Away => self.round(),
        }
    }
}

fn round<T: Rint>(value: T, rounding: Rounding) -> T {
    value.round_with(rounding)
}

/// `fp_convert`'s fast path: a number (a normal or a zero, or under FZ a
/// flushed denormal, raising IDC) converted to a normal or a zero from
/// within the target's normal range is the host's conversion, with Inexact
/// when rounded, as the exact path computes it.
#[inline]
pub fn fp_convert(cpu: &mut Cpu, rd: u8, rn: u8, from: FpSize, to: FpSize) -> Result<(), Trap> {
    if stats::enabled() {
        let value = read_fp(cpu, rn, from);
        stats::note_scalar("fp_convert", &format!("to {to:?}"), cpu, from, &[value]);
    }
    if let Some(fz) = accepted_mode(cpu) {
        let value = read_fp(cpu, rn, from);
        let class = class(from, value);
        let flush = fz && class == Class::Denormal;
        if class == Class::Number || flush {
            let operand = if flush { sign_of(from, value) } else { value };
            // A single is a double exactly; a double outside the single's
            // normal range (but a zero) takes the exact path (overflow,
            // underflow), and else rounds to a normal, inexact or not.
            let converted = match (from, to) {
                (FpSize::S, FpSize::D) => {
                    Some((f64::from(f32::from_bits(operand as u32)).to_bits(), false))
                }
                (FpSize::D, FpSize::S) => {
                    let x = f64::from_bits(operand);
                    let r = x as f32;
                    (x == 0.0 || x.abs() >= f64::from(f32::MIN_POSITIVE))
                        .then_some((u64::from(r.to_bits()), f64::from(r) != x))
                }
                _ => None,
            };
            if let Some((raw, inexact)) = converted.filter(|&(raw, _)| class_of_result(to, raw)) {
                if flush {
                    cpu.fpsr |= FPSR_IDC;
                }
                if inexact {
                    cpu.fpsr |= FPSR_IXC;
                }
                write_fp(cpu, rd, to, raw);
                return Ok(());
            }
        }
    }
    fp_convert_exact(cpu, rd, rn, from, to)
}

/// A converted result the fast path keeps: a normal or a zero.
#[inline(always)]
fn class_of_result(size: FpSize, raw: u64) -> bool {
    class(size, raw) == Class::Number
}

#[inline(never)]
fn fp_convert_exact(cpu: &mut Cpu, rd: u8, rn: u8, from: FpSize, to: FpSize) -> Result<(), Trap> {
    let mode = mode(cpu)?;
    let source = Format::of(from);
    let target = Format::of(to);
    let mut value = read_fp(cpu, rn, from);
    if mode.fz && source.is_denormal(value) {
        cpu.fpsr |= FPSR_IDC;
        value &= source.sign_bit();
    }
    let result = if source.is_nan(value) {
        if source.is_signaling(value) {
            cpu.fpsr |= FPSR_IOC;
        }
        if mode.dn {
            target.default_nan()
        } else {
            // FPConvertNaN: keep the sign and the most significant payload bits.
            let sign = if value & source.sign_bit() != 0 {
                target.sign_bit()
            } else {
                0
            };
            let payload = value & source.fraction_mask();
            let shifted = if target.fraction_bits() > source.fraction_bits() {
                payload << (target.fraction_bits() - source.fraction_bits())
            } else {
                payload >> (source.fraction_bits() - target.fraction_bits())
            };
            sign | target.exponent_mask() | target.quiet_bit() | shifted
        }
    } else {
        match (from, to) {
            // Every single is a double: exact, raising nothing.
            (FpSize::S, FpSize::D) => f64::from(f32::from_bits(value as u32)).to_bits(),
            (FpSize::D, FpSize::S) => {
                // FPRound: tininess before rounding (below the single's
                // normal range, not zero); with FZ a tiny result is a zero
                // of its sign, raising Underflow alone; otherwise an inexact
                // result raises Inexact, and Underflow too when tiny; an
                // overflow raises Overflow and Inexact.
                let x = f64::from_bits(value);
                let tiny = x != 0.0 && x.abs() < f64::from(f32::MIN_POSITIVE);
                if tiny && mode.fz {
                    cpu.fpsr |= FPSR_UFC;
                    (value >> 32) & 0x8000_0000
                } else {
                    let r = x as f32;
                    if x.is_finite() && f64::from(r) != x {
                        cpu.fpsr |= FPSR_IXC;
                        if r.is_infinite() {
                            cpu.fpsr |= FPSR_OFC;
                        } else if tiny {
                            cpu.fpsr |= FPSR_UFC;
                        }
                    }
                    u64::from(r.to_bits())
                }
            }
            _ => value,
        }
    };
    write_fp(cpu, rd, to, result);
    Ok(())
}

/// Fast paths: with FPCR rounding to nearest (FZ and DN allowed, nothing
/// else), FPSR.IXC already set (it is sticky, and the exact helpers raise it
/// for a rounded result) and no NaN, infinity or tiny value in the result,
/// the exact helpers return the host's native result of the operands (flushed
/// under FZ, raising IDC) and raise no new flag. DN only changes NaN results,
/// which take the exact path. The fast paths below are inlined into
/// translated code and fall back to the exact helpers otherwise. `Some(fz)`
/// when they apply.
#[inline(always)]
fn fast_mode(cpu: &Cpu) -> Option<bool> {
    (cpu.fpcr & !(FPCR_FZ | FPCR_DN) == 0 && cpu.fpsr & FPSR_IXC != 0)
        .then_some(cpu.fpcr & FPCR_FZ != 0)
}

/// `value` as FPUnpack reads it: a denormal is a zero of its sign under FZ.
/// Sets `*flushed` when it was.
#[inline(always)]
fn flush_operand(format: Format, fz: bool, value: u64, flushed: &mut bool) -> u64 {
    if fz && format.is_denormal(value) {
        *flushed = true;
        value & format.sign_bit()
    } else {
        value
    }
}

/// Whether raw `value` of `size` is finite (not an infinity or NaN).
#[inline(always)]
fn finite(size: FpSize, value: u64) -> bool {
    let exponent = Format::of(size).exponent_mask();
    value & exponent != exponent
}

#[inline]
pub fn fp_binary(
    cpu: &mut Cpu,
    op: FpBinaryOp,
    size: FpSize,
    rd: u8,
    rn: u8,
    rm: u8,
) -> Result<(), Trap> {
    if let Some(fz) = fast_mode(cpu) {
        let format = Format::of(size);
        let mut flushed = false;
        let a = flush_operand(format, fz, read_fp(cpu, rn, size), &mut flushed);
        let b = flush_operand(format, fz, read_fp(cpu, rm, size), &mut flushed);
        let raw = match op {
            FpBinaryOp::Add => Some(native!(size, a, b, |x, y| x + y)),
            FpBinaryOp::Sub => Some(native!(size, a, b, |x, y| x - y)),
            FpBinaryOp::Mul => Some(native!(size, a, b, |x, y| x * y)),
            FpBinaryOp::Div => Some(native!(size, a, b, |x, y| x / y)),
            _ => None,
        };
        // A tiny product or quotient of nonzero operands (a subnormal or a
        // zero, or the smallest normal it rounded up to) is an inexact
        // underflow, which raises UFC: the exact path takes it. A tiny sum
        // or difference is exact and raises nothing, but FZ flushes a
        // denormal one (raising UFC): the exact path takes that too.
        let zero = |value: u64| value & !format.sign_bit() == 0;
        let underflow = |raw: u64| {
            if matches!(op, FpBinaryOp::Mul | FpBinaryOp::Div) {
                raw & !format.sign_bit() <= format.smallest_normal()
                    && !(zero(a) || op == FpBinaryOp::Mul && zero(b))
            } else {
                fz && format.is_denormal(raw)
            }
        };
        if let Some(raw) = raw.filter(|raw| finite(size, *raw) && !underflow(*raw)) {
            if flushed {
                cpu.fpsr |= FPSR_IDC;
            }
            write_fp(cpu, rd, size, raw);
            return Ok(());
        }
    }
    fp_binary_exact(cpu, op, size, rd, rn, rm)
}

#[inline(never)]
fn fp_binary_exact(
    cpu: &mut Cpu,
    op: FpBinaryOp,
    size: FpSize,
    rd: u8,
    rn: u8,
    rm: u8,
) -> Result<(), Trap> {
    let a = read_fp(cpu, rn, size);
    let b = read_fp(cpu, rm, size);
    let mut fp = Fp::new(cpu, size)?;
    let result = binary_lane(&mut fp, op, a, b);
    write_fp(cpu, rd, size, result);
    Ok(())
}

/// The arithmetic `native_arith_lane` computes: a two-operand operation, or
/// the fused `(±n) * m + (±a)`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Arith {
    Add,
    Sub,
    Mul,
    Div,
    /// `negate_product`, `negate_addend`.
    Fused(bool, bool),
}

/// One lane natively when that is Arm's exact result and raises nothing
/// new: FPSR.IXC set (sticky); denormal operands flushed to zeros of their
/// sign under FPCR.FZ (FPUnpack, raising IDC), and else computed as they
/// are (the host rounds them as Arm does); and a result that is normal (not
/// the smallest normal of a product, quotient or fused result, which may
/// have been tiny before rounding), infinite only from an infinite operand
/// (IEEE's arithmetic on infinities is exact and raises nothing, an
/// infinity divided by zero included; an overflow, or a finite number
/// divided by zero, raises OFC or DZC), or zero only when exact (a sum's, a
/// product's or quotient's of a zero operand, a quotient by an infinity, a
/// fused result of a zero product and a zero addend). Every other result
/// takes the exact path: a denormal (an underflow), and a NaN, whose
/// default and propagated values on the host differ from Arm's (a NaN
/// operand always makes one).
fn native_arith_lane(fp: &mut Fp<'_>, op: Arith, a: u64, b: u64, c: u64) -> Option<u64> {
    if fp.cpu.fpsr & FPSR_IXC == 0 {
        return None;
    }
    let format = fp.format;
    let sign = format.sign_bit();
    let exponent = format.exponent_mask();
    let fused = matches!(op, Arith::Fused(..));
    let mut flushed = false;
    let fz = fp.mode.fz;
    let mut operand = |value: u64| {
        if fz && value & exponent == 0 && value & !sign != 0 {
            flushed = true;
            value & sign
        } else {
            value
        }
    };
    let a = operand(a);
    let b = operand(b);
    let c = if fused { operand(c) } else { 0 };
    let zero = |value: u64| value & !sign == 0;
    let infinite = |value: u64| value & !sign == exponent;
    // Quiet NaN operands raise nothing: FPProcessNaNs returns the first in
    // Arm's order (the addend first for the fused forms, FMLS's operand
    // negated), or the default NaN under FPCR.DN. A signalling NaN raises
    // IOC, and a quiet NaN addend of an infinity times zero IOC and the
    // default NaN: the exact path.
    let nan = |value: u64| value & !sign > exponent;
    if nan(a) || nan(b) || fused && nan(c) {
        let quiet = format.quiet_bit();
        let signalling = |value: u64| nan(value) && value & quiet == 0;
        if signalling(a) || signalling(b) || fused && signalling(c) {
            return None;
        }
        let picked = match op {
            Arith::Fused(negate_product, negate_addend) => {
                if (infinite(a) && zero(b) || zero(a) && infinite(b)) && nan(c) {
                    return None;
                }
                if nan(c) {
                    if negate_addend { c ^ sign } else { c }
                } else if nan(a) {
                    if negate_product { a ^ sign } else { a }
                } else {
                    b
                }
            }
            _ => {
                if nan(a) {
                    a
                } else {
                    b
                }
            }
        };
        if flushed {
            fp.raise(FPSR_IDC);
        }
        return Some(if fp.mode.dn {
            format.default_nan()
        } else {
            picked
        });
    }
    let raw = match op {
        Arith::Add => native!(fp.size, a, b, |x, y| x + y),
        Arith::Sub => native!(fp.size, a, b, |x, y| x - y),
        Arith::Mul => native!(fp.size, a, b, |x, y| x * y),
        Arith::Div => native!(fp.size, a, b, |x, y| x / y),
        Arith::Fused(negate_product, negate_addend) => {
            let n = if negate_product { a ^ sign } else { a };
            let addend = if negate_addend { c ^ sign } else { c };
            match fp.size {
                FpSize::S => u64::from(
                    f32::from_bits(n as u32)
                        .fused(f32::from_bits(b as u32), f32::from_bits(addend as u32))
                        .to_bits(),
                ),
                FpSize::D => f64::from_bits(n)
                    .fused(f64::from_bits(b), f64::from_bits(addend))
                    .to_bits(),
            }
        }
    };
    let magnitude = raw & !sign;
    let field = raw & exponent;
    // A finite nonzero number divided by zero: the infinity of the
    // operands' signs, raising DZC (FPDiv).
    let divide_by_zero = op == Arith::Div && zero(b) && !zero(a) && !infinite(a);
    let accepted = if field == exponent {
        // Infinite (a NaN never).
        magnitude == exponent
            && (infinite(a) || infinite(b) || fused && infinite(c) || divide_by_zero)
    } else if field != 0 {
        !(magnitude == format.smallest_normal() && op != Arith::Add && op != Arith::Sub)
    } else if magnitude == 0 {
        match op {
            Arith::Add | Arith::Sub => true,
            Arith::Mul => zero(a) || zero(b),
            Arith::Div => zero(a) || infinite(b),
            // Also a single-precision sum that cancels: the product is
            // exact in double and a nonzero sum cannot round to zero there.
            Arith::Fused(negate_product, negate_addend) => {
                (zero(a) || zero(b)) && zero(c)
                    || fp.size == FpSize::S && {
                        let x = f64::from(f32::from_bits(a as u32));
                        let z = f64::from(f32::from_bits(c as u32));
                        let x = if negate_product { -x } else { x };
                        let z = if negate_addend { -z } else { z };
                        x * f64::from(f32::from_bits(b as u32)) + z == 0.0
                    }
            }
        }
    } else {
        // A denormal result: an underflow (flushed under FZ).
        false
    };
    if !accepted {
        return None;
    }
    if flushed {
        fp.raise(FPSR_IDC);
    }
    if divide_by_zero {
        fp.raise(FPSR_DZC);
    }
    Some(raw)
}

/// One lane of a two-operand FP operation (FPProcessNaNs, then the op).
fn binary_lane(fp: &mut Fp<'_>, op: FpBinaryOp, a: u64, b: u64) -> u64 {
    let format = fp.format;
    // With FPSR.IXC already set (it is sticky), arithmetic whose result is
    // exact or rounds as the host's does raises nothing new
    // (`native_arith_lane`); the rest takes the exact path.
    let arith = match op {
        FpBinaryOp::Add => Some(Arith::Add),
        FpBinaryOp::Sub => Some(Arith::Sub),
        FpBinaryOp::Mul => Some(Arith::Mul),
        FpBinaryOp::Div => Some(Arith::Div),
        _ => None,
    };
    if let Some(arith) = arith
        && let Some(raw) = native_arith_lane(fp, arith, a, b, 0)
    {
        return raw;
    }
    if matches!(
        op,
        FpBinaryOp::Max | FpBinaryOp::Min | FpBinaryOp::MaxNum | FpBinaryOp::MinNum
    ) {
        let sign = format.sign_bit();
        let exponent = format.exponent_mask();
        let accepts = |absolute| {
            absolute <= exponent && (!fp.mode.fz || absolute == 0 || absolute & exponent != 0)
        };
        if accepts(a & !sign) && accepts(b & !sign) {
            // Matching magnitudes order by sign, including signed zeros.
            let a_lower = match (a & sign != 0, b & sign != 0) {
                (false, true) => false,
                (true, false) => true,
                (false, false) => a < b,
                (true, true) => a > b,
            };
            let max = matches!(op, FpBinaryOp::Max | FpBinaryOp::MaxNum);
            return if a_lower == max { b } else { a };
        }
    }
    binary_lane_fallback(fp, op, a, b)
}

#[inline(never)]
fn binary_lane_fallback(fp: &mut Fp<'_>, op: FpBinaryOp, a: u64, b: u64) -> u64 {
    let size = fp.size;
    let format = fp.format;
    let a = fp.input(a);
    let b = fp.input(b);
    let numeric = matches!(op, FpBinaryOp::MaxNum | FpBinaryOp::MinNum);
    let (a, b) = if numeric {
        // FPMaxNum/FPMinNum: a single quiet NaN is replaced by the other
        // operand's "missing" value before ordinary processing.
        let quiet_a = format.is_nan(a) && !format.is_signaling(a);
        let quiet_b = format.is_nan(b) && !format.is_signaling(b);
        let infinity =
            |negative: bool| format.exponent_mask() | if negative { format.sign_bit() } else { 0 };
        let max = op == FpBinaryOp::MaxNum;
        match (quiet_a, quiet_b) {
            (true, false) => (infinity(max), b),
            (false, true) => (a, infinity(max)),
            _ => (a, b),
        }
    } else {
        (a, b)
    };
    if let Some(nan) = fp.process_nans(&[a, b]) {
        // FNMUL is FPNeg(FPMul): with FPCR.AH clear, FPNeg flips a NaN's
        // sign as well.
        if op == FpBinaryOp::NegMul {
            nan ^ format.sign_bit()
        } else {
            nan
        }
    } else {
        let finite = fp.is_finite(a) && fp.is_finite(b);
        match op {
            FpBinaryOp::Max | FpBinaryOp::Min | FpBinaryOp::MaxNum | FpBinaryOp::MinNum => {
                let max = matches!(op, FpBinaryOp::Max | FpBinaryOp::MaxNum);
                if is_zero(format, a) && is_zero(format, b) {
                    // +0 is larger than -0.
                    if max { a & b } else { a | b }
                } else {
                    let (x, y) = (fp.to_f64(a), fp.to_f64(b));
                    let pick_a = if max { x > y } else { x < y };
                    let chosen = if pick_a { a } else { b };
                    fp.output(chosen, false)
                }
            }
            FpBinaryOp::Div => {
                if is_zero(format, b) && fp.is_finite(a) && !is_zero(format, a) {
                    fp.raise(FPSR_DZC);
                }
                let raw = native!(size, a, b, |x, y| x / y);
                let (tiny, inexact) = fp.tiny_product(true, a, b, raw);
                if let Some(result) = fp.underflow(raw, tiny, inexact) {
                    return result;
                }
                if rounded(format, size, op, a, b, raw) {
                    fp.raise(FPSR_IXC);
                }
                fp.output(raw, finite && !is_zero(format, b))
            }
            FpBinaryOp::NegMul => {
                let raw = native!(size, a, b, |x, y| x * y);
                let (tiny, inexact) = fp.tiny_product(false, a, b, raw);
                if let Some(result) = fp.underflow(raw, tiny, inexact) {
                    return result ^ format.sign_bit();
                }
                if rounded(format, size, op, a, b, raw) {
                    fp.raise(FPSR_IXC);
                }
                // FPNeg of the product, a default NaN included.
                fp.output(raw, finite) ^ format.sign_bit()
            }
            FpBinaryOp::Mul => {
                let raw = native!(size, a, b, |x, y| x * y);
                let (tiny, inexact) = fp.tiny_product(false, a, b, raw);
                if let Some(result) = fp.underflow(raw, tiny, inexact) {
                    return result;
                }
                if rounded(format, size, op, a, b, raw) {
                    fp.raise(FPSR_IXC);
                }
                fp.output(raw, finite)
            }
            FpBinaryOp::Add => {
                let raw = native!(size, a, b, |x, y| x + y);
                if rounded(format, size, op, a, b, raw) {
                    fp.raise(FPSR_IXC);
                }
                fp.output(raw, finite)
            }
            FpBinaryOp::Sub => {
                let raw = native!(size, a, b, |x, y| x - y);
                if rounded(format, size, op, a, b, raw) {
                    fp.raise(FPSR_IXC);
                }
                fp.output(raw, finite)
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn fp_ternary(
    cpu: &mut Cpu,
    op: FpTernaryOp,
    size: FpSize,
    rd: u8,
    rn: u8,
    rm: u8,
    ra: u8,
) -> Result<(), Trap> {
    if let Some(fz) = fast_mode(cpu) {
        let format = Format::of(size);
        let sign = format.sign_bit();
        let (negate_addend, negate_product) = match op {
            FpTernaryOp::MulAdd => (false, false),
            FpTernaryOp::MulSub => (false, true),
            FpTernaryOp::NegMulAdd => (true, true),
            FpTernaryOp::NegMulSub => (true, false),
        };
        let mut flushed = false;
        let n = flush_operand(format, fz, read_fp(cpu, rn, size), &mut flushed)
            ^ if negate_product { sign } else { 0 };
        let m = flush_operand(format, fz, read_fp(cpu, rm, size), &mut flushed);
        let a = flush_operand(format, fz, read_fp(cpu, ra, size), &mut flushed)
            ^ if negate_addend { sign } else { 0 };
        let raw = match size {
            FpSize::S => u64::from(
                f32::from_bits(n as u32)
                    .fused(f32::from_bits(m as u32), f32::from_bits(a as u32))
                    .to_bits(),
            ),
            FpSize::D => f64::from_bits(n)
                .fused(f64::from_bits(m), f64::from_bits(a))
                .to_bits(),
        };
        // A tiny fused result (or the smallest normal, which a tiny one
        // rounds up to) may be an inexact underflow (UFC): the exact path
        // decides, unless it is the exact zero of zero operands.
        let zero = |value: u64| value & !format.sign_bit() == 0;
        let tiny = raw & !format.sign_bit() <= format.smallest_normal()
            && !((zero(n) || zero(m)) && zero(a));
        if finite(size, raw) && !tiny {
            if flushed {
                cpu.fpsr |= FPSR_IDC;
            }
            write_fp(cpu, rd, size, raw);
            return Ok(());
        }
    }
    fp_ternary_exact(cpu, op, size, rd, rn, rm, ra)
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn fp_ternary_exact(
    cpu: &mut Cpu,
    op: FpTernaryOp,
    size: FpSize,
    rd: u8,
    rn: u8,
    rm: u8,
    ra: u8,
) -> Result<(), Trap> {
    let n = read_fp(cpu, rn, size);
    let m = read_fp(cpu, rm, size);
    let a = read_fp(cpu, ra, size);
    let mut fp = Fp::new(cpu, size)?;
    let result = ternary_lane(&mut fp, op, n, m, a);
    write_fp(cpu, rd, size, result);
    Ok(())
}

/// One lane of a fused multiply-add family operation: Ra +/- Rn*Rm.
fn ternary_lane(fp: &mut Fp<'_>, op: FpTernaryOp, n: u64, m: u64, a: u64) -> u64 {
    let size = fp.size;
    let format = fp.format;
    let sign = format.sign_bit();
    // Negations are applied to operands before the fused operation, as in
    // the pseudocode (FMSUB negates op1; FNMADD negates addend and op1).
    let (negate_addend, negate_product) = match op {
        FpTernaryOp::MulAdd => (false, false),
        FpTernaryOp::MulSub => (false, true),
        FpTernaryOp::NegMulAdd => (true, true),
        FpTernaryOp::NegMulSub => (true, false),
    };
    if let Some(raw) = native_arith_lane(fp, Arith::Fused(negate_product, negate_addend), n, m, a) {
        return raw;
    }
    let n = fp.input(n);
    let m = fp.input(m);
    let a = fp.input(a);
    let n = if negate_product { n ^ sign } else { n };
    let a = if negate_addend { a ^ sign } else { a };
    let invalid_product = (is_infinity(format, n) && is_zero(format, m))
        || (is_zero(format, n) && is_infinity(format, m));
    let quiet_addend = format.is_nan(a) && !format.is_signaling(a);
    if let Some(nan) = fp.process_nans(&[a, n, m]) {
        if quiet_addend && invalid_product {
            fp.raise(FPSR_IOC);
            format.default_nan()
        } else {
            nan
        }
    } else {
        let finite = fp.is_finite(a) && fp.is_finite(n) && fp.is_finite(m);
        let raw = match size {
            FpSize::S => u64::from(
                f32::from_bits(n as u32)
                    .fused(f32::from_bits(m as u32), f32::from_bits(a as u32))
                    .to_bits(),
            ),
            FpSize::D => f64::from_bits(n)
                .fused(f64::from_bits(m), f64::from_bits(a))
                .to_bits(),
        };
        // In single precision the product is exact in double and the sum's
        // rounding error is found exactly (TwoSum), which decides
        // tininess before rounding and inexactness.
        if size == FpSize::S && finite {
            let product = f64::from(f32::from_bits(n as u32)) * f64::from(f32::from_bits(m as u32));
            let addend = f64::from(f32::from_bits(a as u32));
            let sum = product + addend;
            let back = sum - addend;
            let error = (product - back) + (addend - (sum - back));
            let tiny = (sum != 0.0 || error != 0.0) && sum.abs() < f64::from(f32::MIN_POSITIVE);
            let inexact = error != 0.0 || sum != f64::from(f32::from_bits(raw as u32));
            if let Some(result) = fp.underflow(raw, tiny, inexact) {
                return result;
            }
            if inexact && fp.is_finite(raw) {
                fp.raise(FPSR_IXC);
            }
        }
        fp.output(raw, finite)
    }
}

fn compare_flags(fp: &mut Fp<'_>, a: u64, b: u64, signaling: bool) -> u8 {
    let format = fp.format;
    if format.is_nan(a) || format.is_nan(b) {
        if signaling || format.is_signaling(a) || format.is_signaling(b) {
            fp.raise(FPSR_IOC);
        }
        return 0b0011;
    }
    let (x, y) = (fp.to_f64(a), fp.to_f64(b));
    if x == y {
        0b0110
    } else if x < y {
        0b1000
    } else {
        0b0010
    }
}

#[inline]
pub fn fp_compare(
    cpu: &mut Cpu,
    size: FpSize,
    rn: u8,
    rm: Option<u8>,
    signaling: bool,
) -> Result<(), Trap> {
    // A compare of numbers raises nothing and rounds nothing: in any FPCR
    // the helpers accept, with or without IXC, the host's compare is Arm's.
    // Under FPCR.FZ a denormal operand is a zero of its sign (FPUnpack,
    // raising IDC). Only a NaN takes the exact path (IOC, unordered).
    if cpu.fpcr & (FPCR_RMODE | FPCR_AH | FPCR_FZ16) == 0 {
        let a = read_fp(cpu, rn, size);
        let b = rm.map_or(0, |rm| read_fp(cpu, rm, size));
        let format = Format::of(size);
        if !format.is_nan(a) && !format.is_nan(b) {
            let fz = cpu.fpcr & FPCR_FZ != 0;
            let flush = |value: u64| {
                if fz && format.is_denormal(value) {
                    (value & format.sign_bit(), true)
                } else {
                    (value, false)
                }
            };
            let (a, flushed_a) = flush(a);
            let (b, flushed_b) = flush(b);
            if flushed_a || flushed_b {
                cpu.fpsr |= FPSR_IDC;
            }
            let (x, y) = match size {
                FpSize::S => (
                    f64::from(f32::from_bits(a as u32)),
                    f64::from(f32::from_bits(b as u32)),
                ),
                FpSize::D => (f64::from_bits(a), f64::from_bits(b)),
            };
            cpu.nzcv = if x == y {
                0b0110
            } else if x < y {
                0b1000
            } else {
                0b0010
            };
            return Ok(());
        }
    }
    fp_compare_exact(cpu, size, rn, rm, signaling)
}

#[inline(never)]
fn fp_compare_exact(
    cpu: &mut Cpu,
    size: FpSize,
    rn: u8,
    rm: Option<u8>,
    signaling: bool,
) -> Result<(), Trap> {
    let a = read_fp(cpu, rn, size);
    let b = rm.map_or(0, |rm| read_fp(cpu, rm, size));
    if stats::enabled() {
        let form = if signaling { "fcmpe" } else { "fcmp" };
        stats::note_scalar("fp_compare_exact", form, cpu, size, &[a, b]);
    }
    let mut fp = Fp::new(cpu, size)?;
    let a = fp.input(a);
    let b = fp.input(b);
    let flags = compare_flags(&mut fp, a, b, signaling);
    cpu.nzcv = flags;
    Ok(())
}

pub fn fp_conditional_compare(
    cpu: &mut Cpu,
    size: FpSize,
    rn: u8,
    rm: u8,
    condition: u8,
    nzcv: u8,
    signaling: bool,
) -> Result<(), Trap> {
    if !cpu.condition(condition) {
        cpu.nzcv = nzcv & 15;
        return Ok(());
    }
    fp_compare(cpu, size, rn, Some(rm), signaling)
}

#[inline]
pub fn fp_select(cpu: &mut Cpu, size: FpSize, rd: u8, rn: u8, rm: u8, condition: u8) {
    let source = if cpu.condition(condition) { rn } else { rm };
    let value = read_fp(cpu, source, size);
    write_fp(cpu, rd, size, value);
}

#[inline]
pub fn fp_move_immediate(cpu: &mut Cpu, size: FpSize, rd: u8, bits: u64) {
    write_fp(cpu, rd, size, bits);
}

pub fn fp_move_to_general(cpu: &mut Cpu, rd: u8, rn: u8, bits: u8, upper: bool) {
    let vector = cpu.vectors[rn as usize];
    let value = if upper {
        (vector >> 64) as u64
    } else if bits == 32 {
        vector as u32 as u64
    } else {
        vector as u64
    };
    cpu.write_reg(rd, bits, false, value);
}

#[inline]
pub fn fp_move_from_general(cpu: &mut Cpu, rd: u8, rn: u8, bits: u8, upper: bool) {
    let value = cpu.read_reg(rn, bits, false);
    let vector = &mut cpu.vectors[rd as usize];
    if upper {
        *vector = (*vector & u128::from(u64::MAX)) | (u128::from(value) << 64);
    } else {
        *vector = u128::from(value);
    }
}

fn int_to_fp_bits(value: u64, int_bits: u32, signed: bool, size: FpSize) -> u64 {
    match (size, signed, int_bits) {
        (FpSize::S, true, 32) => u64::from((value as u32 as i32 as f32).to_bits()),
        (FpSize::S, true, _) => u64::from((value as i64 as f32).to_bits()),
        (FpSize::S, false, 32) => u64::from((value as u32 as f32).to_bits()),
        (FpSize::S, false, _) => u64::from((value as f32).to_bits()),
        (FpSize::D, true, 32) => (value as u32 as i32 as f64).to_bits(),
        (FpSize::D, true, _) => (value as i64 as f64).to_bits(),
        (FpSize::D, false, 32) => (value as u32 as f64).to_bits(),
        (FpSize::D, false, _) => (value as f64).to_bits(),
    }
}

/// Whether `bits`, `int_to_fp_bits`'s result for `value`, is not the
/// integer exactly (FPSR.IXC). The float is an integer (exact in a double);
/// a 32-bit integer is exact in a double and compares as an i64, and a
/// 64-bit one compares after the float is checked to be in its range (the
/// casts saturate: a float rounded up to 2^63 or 2^64 is inexact).
#[inline(always)]
fn int_to_fp_inexact(value: u64, int_bits: u32, signed: bool, size: FpSize, bits: u64) -> bool {
    if size == FpSize::D && int_bits == 32 {
        return false;
    }
    let float = match size {
        FpSize::S => f64::from(f32::from_bits(bits as u32)),
        FpSize::D => f64::from_bits(bits),
    };
    match (signed, int_bits) {
        (true, 32) => float as i64 != i64::from(value as u32 as i32),
        (false, 32) => float as i64 != i64::from(value as u32),
        (true, _) => float >= 9_223_372_036_854_775_808.0 || float as i64 != value as i64,
        (false, _) => float >= 18_446_744_073_709_551_616.0 || float as u64 != value,
    }
}

pub fn int_to_fp(
    cpu: &mut Cpu,
    rd: u8,
    rn: u8,
    gp_bits: u8,
    size: FpSize,
    signed: bool,
) -> Result<(), Trap> {
    let mode = mode(cpu)?;
    let value = cpu.read_reg(rn, gp_bits, false);
    let bits = int_to_fp_bits(value, u32::from(gp_bits), signed, size);
    // Integer conversions cannot produce denormals; FZ needs no flush here.
    let _ = mode;
    if int_to_fp_inexact(value, u32::from(gp_bits), signed, size, bits) {
        cpu.fpsr |= FPSR_IXC;
    }
    write_fp(cpu, rd, size, bits);
    Ok(())
}

pub fn simd_int_to_fp(
    cpu: &mut Cpu,
    rd: u8,
    rn: u8,
    size: FpSize,
    signed: bool,
) -> Result<(), Trap> {
    mode(cpu)?;
    let value = read_fp(cpu, rn, size);
    let bits = int_to_fp_bits(value, bits_of(size), signed, size);
    if int_to_fp_inexact(value, bits_of(size), signed, size, bits) {
        cpu.fpsr |= FPSR_IXC;
    }
    write_fp(cpu, rd, size, bits);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn fp_to_int(
    cpu: &mut Cpu,
    rd: u8,
    rn: u8,
    gp_bits: u8,
    size: FpSize,
    signed: bool,
    rounding: Rounding,
) -> Result<(), Trap> {
    let raw = read_fp(cpu, rn, size);
    if stats::enabled() {
        let form = format!(
            "{rounding:?} {} {gp_bits}",
            if signed { "signed" } else { "unsigned" }
        );
        stats::note_scalar("fp_to_int", &form, cpu, size, &[raw]);
    }
    // The fast path: a number (or under FZ a flushed denormal, raising IDC)
    // whose rounded value is in range converts natively, with Inexact when
    // rounded, as the exact path computes it.
    if let Some(fz) = accepted_mode(cpu) {
        let class = class(size, raw);
        if class != Class::Special {
            let flush = fz && class == Class::Denormal;
            let unrounded = if flush {
                0.0
            } else {
                match size {
                    FpSize::S => f64::from(f32::from_bits(raw as u32)),
                    FpSize::D => f64::from_bits(raw),
                }
            };
            let x = round(unrounded, rounding);
            let in_range = match (signed, gp_bits) {
                (true, 32) => (f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(&x),
                (true, _) => (i64::MIN as f64..9_223_372_036_854_775_808.0).contains(&x),
                (false, 32) => (0.0..=f64::from(u32::MAX)).contains(&x),
                (false, _) => (0.0..18_446_744_073_709_551_616.0).contains(&x),
            };
            if in_range {
                if flush {
                    cpu.fpsr |= FPSR_IDC;
                }
                if x != unrounded {
                    cpu.fpsr |= FPSR_IXC;
                }
                let value = match (signed, gp_bits) {
                    (true, 32) => x as i32 as u32 as u64,
                    (true, _) => x as i64 as u64,
                    (false, 32) => x as u32 as u64,
                    (false, _) => x as u64,
                };
                cpu.write_reg(rd, gp_bits, false, value);
                return Ok(());
            }
        }
    }
    fp_to_int_exact(cpu, rd, raw, gp_bits, size, signed, rounding)
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn fp_to_int_exact(
    cpu: &mut Cpu,
    rd: u8,
    raw: u64,
    gp_bits: u8,
    size: FpSize,
    signed: bool,
    rounding: Rounding,
) -> Result<(), Trap> {
    let mut fp = Fp::new(cpu, size)?;
    let raw = fp.input(raw);
    let format = fp.format;
    let value = if format.is_nan(raw) {
        fp.raise(FPSR_IOC);
        0
    } else {
        let unrounded = fp.to_f64(raw);
        let x = round(unrounded, rounding);
        // f32 inputs are exact in f64, so the rounding above is exact too.
        let (min, max) = match (signed, gp_bits) {
            (true, 32) => (f64::from(i32::MIN), f64::from(i32::MAX)),
            (true, _) => (i64::MIN as f64, 9_223_372_036_854_775_808.0),
            (false, 32) => (0.0, f64::from(u32::MAX)),
            (false, _) => (0.0, 18_446_744_073_709_551_616.0),
        };
        let out_of_range = if gp_bits == 64 {
            x < min || x >= max
        } else {
            x < min || x > max
        };
        // FPToFixed: Invalid Operation on overflow, else Inexact when the
        // integer is not the operand.
        if out_of_range {
            fp.raise(FPSR_IOC);
        } else if x != unrounded {
            fp.raise(FPSR_IXC);
        }
        match (signed, gp_bits) {
            (true, 32) => x as i32 as u32 as u64,
            (true, _) => x as i64 as u64,
            (false, 32) => x as u32 as u64,
            (false, _) => x as u64,
        }
    };
    cpu.write_reg(rd, gp_bits, false, value);
    Ok(())
}

#[inline]
pub fn move_immediate(cpu: &mut Cpu, rd: u8, value: u128) {
    cpu.vectors[rd as usize] = value;
}

pub fn modify_immediate(cpu: &mut Cpu, rd: u8, value: u128, clear: bool, q: bool) {
    let current = cpu.vectors[rd as usize];
    let result = if clear {
        current & !value
    } else {
        current | value
    };
    cpu.vectors[rd as usize] = if q {
        result
    } else {
        result & u128::from(u64::MAX)
    };
}

pub fn vector_logical(cpu: &mut Cpu, op: VectorLogicalOp, rd: u8, rn: u8, rm: u8, q: bool) {
    let n = cpu.vectors[rn as usize];
    let m = cpu.vectors[rm as usize];
    let d = cpu.vectors[rd as usize];
    let result = match op {
        VectorLogicalOp::And => n & m,
        VectorLogicalOp::Bic => n & !m,
        VectorLogicalOp::Orr => n | m,
        VectorLogicalOp::Orn => n | !m,
        VectorLogicalOp::Eor => n ^ m,
        VectorLogicalOp::Bsl => (d & n) | (!d & m),
        VectorLogicalOp::Bit => (n & m) | (d & !m),
        VectorLogicalOp::Bif => (d & m) | (n & !m),
    };
    cpu.vectors[rd as usize] = if q {
        result
    } else {
        result & u128::from(u64::MAX)
    };
}

pub fn insert_element(cpu: &mut Cpu, rd: u8, rn: u8, bytes: u8, dst: u8, src: u8) {
    let value = read_element(cpu, rn, bytes, src);
    let shift = u32::from(dst) * u32::from(bytes) * 8;
    let mask = element_mask(bytes) << shift;
    let vector = &mut cpu.vectors[rd as usize];
    *vector = (*vector & !mask) | (value << shift);
}

pub fn insert_general(cpu: &mut Cpu, rd: u8, rn: u8, bytes: u8, index: u8) {
    let value = u128::from(cpu.read_reg(rn, 64, false)) & element_mask(bytes);
    let shift = u32::from(index) * u32::from(bytes) * 8;
    let mask = element_mask(bytes) << shift;
    let vector = &mut cpu.vectors[rd as usize];
    *vector = (*vector & !mask) | (value << shift);
}

pub fn move_to_general(
    cpu: &mut Cpu,
    rd: u8,
    rn: u8,
    bytes: u8,
    index: u8,
    signed: bool,
    gp_bits: u8,
) {
    let value = read_element(cpu, rn, bytes, index) as u64;
    let value = if signed {
        echora_guest::cpu::sign_extend(value, bytes * 8)
    } else {
        value
    };
    cpu.write_reg(rd, gp_bits, false, value);
}

fn replicate(value: u128, bytes: u8, q: bool) -> u128 {
    let mut result = 0u128;
    let lanes = if q { 16 } else { 8 } / u32::from(bytes);
    for lane in 0..lanes {
        result |= value << (lane * u32::from(bytes) * 8);
    }
    result
}

pub fn dup_element(cpu: &mut Cpu, rd: u8, rn: u8, bytes: u8, index: u8, q: bool, scalar: bool) {
    let value = read_element(cpu, rn, bytes, index);
    cpu.vectors[rd as usize] = if scalar {
        value
    } else {
        replicate(value, bytes, q)
    };
}

pub fn dup_general(cpu: &mut Cpu, rd: u8, rn: u8, bytes: u8, q: bool) {
    let value = u128::from(cpu.read_reg(rn, 64, false)) & element_mask(bytes);
    cpu.vectors[rd as usize] = replicate(value, bytes, q);
}

#[inline]
pub fn load(
    cpu: &mut Cpu,
    memory: &GuestView,
    address: u64,
    rt: u8,
    bytes: u8,
) -> Result<(), Trap> {
    let mut buffer = [0u8; 16];
    memory.read(address, &mut buffer[..usize::from(bytes)])?;
    cpu.vectors[rt as usize] = u128::from_le_bytes(buffer);
    Ok(())
}

#[inline]
pub fn store(
    cpu: &Cpu,
    memory: &mut GuestView,
    address: u64,
    rt: u8,
    bytes: u8,
) -> Result<(), Trap> {
    let bytes_le = cpu.vectors[rt as usize].to_le_bytes();
    memory.write(address, &bytes_le[..usize::from(bytes)])
}

/// Pair transfers check both halves before changing any register or byte.
#[inline]
pub fn load_pair(
    cpu: &mut Cpu,
    memory: &GuestView,
    address: u64,
    rt: u8,
    rt2: u8,
    bytes: u8,
) -> Result<(), Trap> {
    let len = usize::from(bytes);
    let mut buffer = [0u8; 32];
    memory.read(address, &mut buffer[..len * 2])?;
    let mut first = [0u8; 16];
    let mut second = [0u8; 16];
    first[..len].copy_from_slice(&buffer[..len]);
    second[..len].copy_from_slice(&buffer[len..len * 2]);
    cpu.vectors[rt as usize] = u128::from_le_bytes(first);
    cpu.vectors[rt2 as usize] = u128::from_le_bytes(second);
    Ok(())
}

#[inline]
pub fn store_pair(
    cpu: &Cpu,
    memory: &mut GuestView,
    address: u64,
    rt: u8,
    rt2: u8,
    bytes: u8,
) -> Result<(), Trap> {
    let len = usize::from(bytes);
    let mut buffer = [0u8; 32];
    buffer[..len].copy_from_slice(&cpu.vectors[rt as usize].to_le_bytes()[..len]);
    buffer[len..len * 2].copy_from_slice(&cpu.vectors[rt2 as usize].to_le_bytes()[..len]);
    memory.write(address, &buffer[..len * 2])
}

// ----------------------------------------------------------------------------
// Advanced SIMD vector operations
// ----------------------------------------------------------------------------

fn lane_mask(bits: u32) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

fn get_lane(value: u128, bits: u32, index: u32) -> u64 {
    ((value >> (index * bits)) as u64) & lane_mask(bits)
}

fn set_lane(value: &mut u128, bits: u32, index: u32, lane: u64) {
    let shift = index * bits;
    let mask = u128::from(lane_mask(bits)) << shift;
    *value = (*value & !mask) | ((u128::from(lane & lane_mask(bits))) << shift);
}

/// Number of lanes: a scalar operation uses only lane 0.
fn lane_count(bits: u32, q: bool, scalar: bool) -> u32 {
    if scalar {
        1
    } else if q {
        128 / bits
    } else {
        64 / bits
    }
}

/// Clear the bits above the written part: 64-bit vectors and scalars zero the
/// rest of the register.
fn finish_vector(value: u128, bits: u32, q: bool, scalar: bool) -> u128 {
    if scalar {
        value & u128::from(lane_mask(bits))
    } else if q {
        value
    } else {
        value & u128::from(u64::MAX)
    }
}

fn sign_extend_lane(value: u64, bits: u32) -> i64 {
    if bits >= 64 {
        value as i64
    } else {
        ((value << (64 - bits)) as i64) >> (64 - bits)
    }
}

fn size_bits(size: FpSize) -> u32 {
    match size {
        FpSize::S => 32,
        FpSize::D => 64,
    }
}

fn fp_compare_lane(fp: &mut Fp<'_>, op: VecFpOp, a: u64, b: u64) -> bool {
    let format = fp.format;
    let (a, b) = if matches!(op, VecFpOp::AcGe | VecFpOp::AcGt) {
        (a & !format.sign_bit(), b & !format.sign_bit())
    } else {
        (a, b)
    };
    if format.is_nan(a) || format.is_nan(b) {
        // FCMEQ is a quiet comparison; the ordered comparisons signal.
        if op != VecFpOp::CmEq || format.is_signaling(a) || format.is_signaling(b) {
            fp.raise(FPSR_IOC);
        }
        return false;
    }
    let (x, y) = (fp.to_f64(a), fp.to_f64(b));
    match op {
        VecFpOp::CmEq => x == y,
        VecFpOp::CmGe | VecFpOp::AcGe => x >= y,
        _ => x > y,
    }
}

/// A whole vector of the sticky-inexact fast path (see `binary_lane`): every
/// lane natively when all of them qualify (`fast_vec_fp_lane`), else `None`
/// and the lanes take the exact path. `m` gives each lane's second operand.
fn fast_vector(
    fp: &Fp<'_>,
    op: VecFpOp,
    q: bool,
    scalar: bool,
    n: u128,
    d: u128,
    m: impl Fn(u32) -> u64,
) -> Option<u128> {
    if fp.cpu.fpsr & FPSR_IXC == 0 {
        return None;
    }
    let bits = size_bits(fp.size);
    let mut result = 0u128;
    for lane in 0..lane_count(bits, q, scalar) {
        let value = fast_vec_fp_lane(
            fp.format,
            fp.size,
            op,
            get_lane(n, bits, lane),
            m(lane),
            get_lane(d, bits, lane),
        )?;
        set_lane(&mut result, bits, lane, value);
    }
    Some(finish_vector(result, bits, q, scalar))
}

/// One lane of the sticky-inexact vector fast path: add, subtract,
/// multiply and fused multiply-add or -subtract of normal numbers and
/// zeros whose result is normal or an exact zero, natively. With FPSR.IXC
/// set and round-to-nearest (`Fp::new` stops the other modes), such a lane
/// raises nothing new and the host's result is the Arm one. A zero product
/// or fused result of nonzero operands may be an underflow, so it takes the
/// exact path; `None` means the exact path.
fn fast_vec_fp_lane(
    format: Format,
    size: FpSize,
    op: VecFpOp,
    a: u64,
    b: u64,
    d: u64,
) -> Option<u64> {
    let exponent = format.exponent_mask();
    let normal = |value: u64| {
        let field = value & exponent;
        field != 0 && field != exponent
    };
    let zero = |value: u64| value & !format.sign_bit() == 0;
    let usable = |value: u64| normal(value) || zero(value);
    if !(usable(a) && usable(b)) {
        return None;
    }
    match op {
        // Ordered comparisons of numbers raise nothing (only a NaN does):
        // all ones where the comparison holds (+0 equals -0).
        VecFpOp::CmEq | VecFpOp::CmGe | VecFpOp::CmGt | VecFpOp::AcGe | VecFpOp::AcGt => {
            let (a, b) = if matches!(op, VecFpOp::AcGe | VecFpOp::AcGt) {
                (a & !format.sign_bit(), b & !format.sign_bit())
            } else {
                (a, b)
            };
            let holds = match size {
                FpSize::S => {
                    let (x, y) = (f32::from_bits(a as u32), f32::from_bits(b as u32));
                    match op {
                        VecFpOp::CmEq => x == y,
                        VecFpOp::CmGe | VecFpOp::AcGe => x >= y,
                        _ => x > y,
                    }
                }
                FpSize::D => {
                    let (x, y) = (f64::from_bits(a), f64::from_bits(b));
                    match op {
                        VecFpOp::CmEq => x == y,
                        VecFpOp::CmGe | VecFpOp::AcGe => x >= y,
                        _ => x > y,
                    }
                }
            };
            return Some(if holds { lane_mask(format.bits) } else { 0 });
        }
        // FMAX/FMIN of numbers raise nothing and return an operand: +0 is
        // larger than -0, and of equal values the second.
        VecFpOp::Max | VecFpOp::Min => {
            let max = op == VecFpOp::Max;
            if zero(a) && zero(b) {
                return Some(if max { a & b } else { a | b });
            }
            let pick_a = match size {
                FpSize::S => {
                    let (x, y) = (f32::from_bits(a as u32), f32::from_bits(b as u32));
                    if max { x > y } else { x < y }
                }
                FpSize::D => {
                    let (x, y) = (f64::from_bits(a), f64::from_bits(b));
                    if max { x > y } else { x < y }
                }
            };
            return Some(if pick_a { a } else { b });
        }
        _ => {}
    }
    let raw = match op {
        VecFpOp::Add => native!(size, a, b, |x, y| x + y),
        // FABD is the subtraction's result made positive.
        VecFpOp::AbsDiff => native!(size, a, b, |x, y| x - y),
        // A zero divisor raises DZC (or is 0/0): the exact path.
        VecFpOp::Div if normal(b) => native!(size, a, b, |x, y| x / y),
        VecFpOp::Sub => native!(size, a, b, |x, y| x - y),
        VecFpOp::Mul => native!(size, a, b, |x, y| x * y),
        VecFpOp::MulAdd | VecFpOp::MulSub if usable(d) => {
            // FMLS is the fused (-n) * m + d.
            let negate = op == VecFpOp::MulSub;
            match size {
                FpSize::S => {
                    let x = f32::from_bits(a as u32);
                    let x = if negate { -x } else { x };
                    let fused = x.fused(f32::from_bits(b as u32), f32::from_bits(d as u32));
                    u64::from(fused.to_bits())
                }
                FpSize::D => {
                    let x = f64::from_bits(a);
                    let x = if negate { -x } else { x };
                    x.fused(f64::from_bits(b), f64::from_bits(d)).to_bits()
                }
            }
        }
        VecFpOp::RecipStep | VecFpOp::RSqrtStep => {
            // FRECPS 2 - a*b, FRSQRTS (3 - a*b) / 2, fused as `step_lane`
            // computes them. Infinity times zero is not usable here, and a
            // normal result raises nothing new; anything else (a zero, a
            // subnormal or an overflow) takes the exact path.
            let rsqrt = op == VecFpOp::RSqrtStep;
            let raw = match size {
                FpSize::S => {
                    let constant = if rsqrt { 3.0 } else { 2.0 };
                    let fused =
                        (-f32::from_bits(a as u32)).fused(f32::from_bits(b as u32), constant);
                    u64::from(if rsqrt { fused * 0.5 } else { fused }.to_bits())
                }
                FpSize::D => {
                    let constant = if rsqrt { 3.0 } else { 2.0 };
                    let fused = (-f64::from_bits(a)).fused(f64::from_bits(b), constant);
                    if rsqrt { fused * 0.5 } else { fused }.to_bits()
                }
            };
            return normal(raw).then_some(raw);
        }
        _ => return None,
    };
    let exact_zero = zero(raw)
        && match op {
            VecFpOp::Add | VecFpOp::Sub | VecFpOp::AbsDiff => true,
            VecFpOp::Mul | VecFpOp::Div => zero(a) || zero(b),
            // A fused result of zero is exact when the unrounded value is
            // zero: in single precision the product is exact in double, and
            // so is a sum that cancels to zero (otherwise it underflowed).
            _ => {
                (zero(a) || zero(b)) && zero(d)
                    || size == FpSize::S && {
                        let x = f64::from(f32::from_bits(a as u32));
                        let x = if op == VecFpOp::MulSub { -x } else { x };
                        x * f64::from(f32::from_bits(b as u32))
                            + f64::from(f32::from_bits(d as u32))
                            == 0.0
                    }
            }
        };
    let raw = if op == VecFpOp::AbsDiff {
        raw & !format.sign_bit()
    } else {
        raw
    };
    // A product, quotient or fused result rounded to the smallest normal
    // may have been tiny before rounding (an underflow); a sum cannot be.
    let rounded_up = matches!(
        op,
        VecFpOp::Mul | VecFpOp::Div | VecFpOp::MulAdd | VecFpOp::MulSub
    ) && raw & !format.sign_bit() == format.smallest_normal();
    ((normal(raw) && !rounded_up) || exact_zero).then_some(raw)
}

/// One lane of a vector whose fast path failed: natively when this lane
/// qualifies (FPSR.IXC set and its operands and result as
/// `fast_vec_fp_lane` requires: it raises nothing), exactly otherwise.
/// Lanes are independent and flags only accumulate, so a NaN or an
/// underflow in one lane leaves the others native.
fn mixed_lane(fp: &mut Fp<'_>, op: VecFpOp, a: u64, b: u64, d: u64) -> u64 {
    // The arithmetic's own lanes test once, in `native_arith_lane`.
    let arithmetic = matches!(
        op,
        VecFpOp::Add
            | VecFpOp::Sub
            | VecFpOp::AbsDiff
            | VecFpOp::Mul
            | VecFpOp::Div
            | VecFpOp::MulAdd
            | VecFpOp::MulSub
    );
    if !arithmetic
        && fp.cpu.fpsr & FPSR_IXC != 0
        && let Some(value) = fast_vec_fp_lane(fp.format, fp.size, op, a, b, d)
    {
        return value;
    }
    vec_fp_lane(fp, op, a, b, d)
}

fn vec_fp_lane(fp: &mut Fp<'_>, op: VecFpOp, a: u64, b: u64, d: u64) -> u64 {
    let format = fp.format;
    let all_ones = lane_mask(format.bits);
    match op {
        VecFpOp::Add => binary_lane(fp, FpBinaryOp::Add, a, b),
        VecFpOp::Sub => binary_lane(fp, FpBinaryOp::Sub, a, b),
        VecFpOp::Mul => binary_lane(fp, FpBinaryOp::Mul, a, b),
        VecFpOp::Div => binary_lane(fp, FpBinaryOp::Div, a, b),
        VecFpOp::Max => binary_lane(fp, FpBinaryOp::Max, a, b),
        VecFpOp::Min => binary_lane(fp, FpBinaryOp::Min, a, b),
        VecFpOp::MaxNum => binary_lane(fp, FpBinaryOp::MaxNum, a, b),
        VecFpOp::MinNum => binary_lane(fp, FpBinaryOp::MinNum, a, b),
        VecFpOp::AbsDiff => binary_lane(fp, FpBinaryOp::Sub, a, b) & !format.sign_bit(),
        VecFpOp::MulExtended => {
            // FMULX: infinity times zero is +/-2.0 instead of the default NaN.
            let ia = fp.input(a);
            let ib = fp.input(b);
            let special = (is_infinity(format, ia) && is_zero(format, ib))
                || (is_zero(format, ia) && is_infinity(format, ib));
            if special && !format.is_nan(ia) && !format.is_nan(ib) {
                let sign = (ia ^ ib) & format.sign_bit();
                let two = match fp.size {
                    FpSize::S => u64::from(2.0f32.to_bits()),
                    FpSize::D => 2.0f64.to_bits(),
                };
                two | sign
            } else {
                binary_lane(fp, FpBinaryOp::Mul, a, b)
            }
        }
        VecFpOp::CmEq | VecFpOp::CmGe | VecFpOp::CmGt | VecFpOp::AcGe | VecFpOp::AcGt => {
            let ia = fp.input(a);
            let ib = fp.input(b);
            if fp_compare_lane(fp, op, ia, ib) {
                all_ones
            } else {
                0
            }
        }
        VecFpOp::MulAdd => ternary_lane(fp, FpTernaryOp::MulAdd, a, b, d),
        VecFpOp::MulSub => ternary_lane(fp, FpTernaryOp::MulSub, a, b, d),
        VecFpOp::RecipStep | VecFpOp::RSqrtStep => step_lane(fp, op == VecFpOp::RSqrtStep, a, b),
    }
}

/// FPRecipStepFused / FPRSqrtStepFused. Only the two operands take part in
/// NaN processing; infinity times zero yields exactly 2.0 or 1.5. The square
/// root step halves the fused result, which is exact outside the subnormal
/// range.
fn step_lane(fp: &mut Fp<'_>, rsqrt: bool, a: u64, b: u64) -> u64 {
    let size = fp.size;
    let format = fp.format;
    let a = fp.input(a);
    let b = fp.input(b);
    // The step starts with op1 = FPNeg(op1), which with FPCR.AH clear
    // flips a NaN's sign too (the arithmetic below negates a itself).
    if let Some(nan) = fp.process_nans(&[a ^ format.sign_bit(), b]) {
        return nan;
    }
    let (special, constant) = match (rsqrt, size) {
        (false, FpSize::S) => (u64::from(2.0f32.to_bits()), u64::from(2.0f32.to_bits())),
        (false, FpSize::D) => (2.0f64.to_bits(), 2.0f64.to_bits()),
        (true, FpSize::S) => (u64::from(1.5f32.to_bits()), u64::from(3.0f32.to_bits())),
        (true, FpSize::D) => (1.5f64.to_bits(), 3.0f64.to_bits()),
    };
    if (is_infinity(format, a) && is_zero(format, b))
        || (is_zero(format, a) && is_infinity(format, b))
    {
        return special;
    }
    let finite = fp.is_finite(a) && fp.is_finite(b);
    let raw = match size {
        FpSize::S => {
            let fused = (-f32::from_bits(a as u32))
                .fused(f32::from_bits(b as u32), f32::from_bits(constant as u32));
            u64::from(if rsqrt { fused * 0.5 } else { fused }.to_bits())
        }
        FpSize::D => {
            let fused = (-f64::from_bits(a)).fused(f64::from_bits(b), f64::from_bits(constant));
            if rsqrt { fused * 0.5 } else { fused }.to_bits()
        }
    };
    fp.output(raw, finite)
}

/// RecipEstimate: 9-bit reciprocal of a 9-bit input in [256, 512).
const fn recip_estimate(a: u64) -> u64 {
    let a = a * 2 + 1;
    let b = (1 << 19) / a;
    b.div_ceil(2)
}

/// RecipSqrtEstimate: 9-bit reciprocal square root of an input in [128, 512).
const fn rsqrt_estimate(a: u64) -> u64 {
    let a = if a < 256 {
        a * 2 + 1
    } else {
        ((a >> 1) << 1) * 2 + 2
    };
    let mut b = 512u64;
    while a * (b + 1) * (b + 1) < (1 << 28) {
        b += 1;
    }
    b.div_ceil(2)
}

const RSQRT_TABLE: [u16; 384] = {
    let mut table = [0u16; 384];
    let mut index = 0;
    while index < 384 {
        table[index] = rsqrt_estimate(index as u64 + 128) as u16;
        index += 1;
    }
    table
};

/// The 52-bit fraction and biased exponent FPRecipEstimate and
/// FPRSqrtEstimate work from (fraction left-aligned to bit 51).
fn estimate_parts(format: Format, value: u64) -> (i64, u64) {
    let exponent = ((value & format.exponent_mask()) >> format.fraction_bits()) as i64;
    let fraction = (value & format.fraction_mask()) << (52 - format.fraction_bits());
    (exponent, fraction)
}

const FRACTION52: u64 = (1 << 52) - 1;

/// FPRecipEstimate (FRECPE) with FPCR.AH clear and round-to-nearest.
fn recip_estimate_lane(fp: &mut Fp<'_>, value: u64) -> u64 {
    let format = fp.format;
    let value = fp.input(value);
    let sign = value & format.sign_bit();
    let bias = (1i64 << (format.exponent_bits - 1)) - 1;
    if let Some(nan) = fp.process_nans(&[value]) {
        return nan;
    }
    if is_infinity(format, value) {
        return sign;
    }
    if is_zero(format, value) {
        fp.raise(FPSR_DZC);
        return sign | format.exponent_mask();
    }
    let magnitude = fp.to_f64(value).abs();
    // |x| < 2^-(bias+1) overflows; round-to-nearest gives infinity. For
    // doubles that bound, 2^-1024, is itself subnormal.
    let overflow_below = if bias + 1 < 1023 {
        f64::from_bits(((1023 - bias - 1) as u64) << 52)
    } else {
        f64::from_bits(1 << (52 - (bias + 1 - 1022)))
    };
    if magnitude < overflow_below {
        fp.raise(FPSR_OFC | FPSR_IXC);
        return sign | format.exponent_mask();
    }
    if fp.mode.fz && magnitude >= f64::from_bits(((1023 + bias - 1) as u64) << 52) {
        fp.raise(FPSR_UFC);
        return sign;
    }
    let (mut exponent, mut fraction) = estimate_parts(format, value);
    if exponent == 0 {
        if fraction & (1 << 51) == 0 {
            exponent = -1;
            fraction = (fraction << 2) & FRACTION52;
        } else {
            fraction = (fraction << 1) & FRACTION52;
        }
    }
    let scaled = 256 | (fraction >> 44);
    let mut result_exponent = 2 * bias - 1 - exponent;
    let estimate = recip_estimate(scaled);
    let mut fraction = (estimate & 0xff) << 44;
    if result_exponent == 0 {
        fraction = (1 << 51) | (fraction >> 1);
    } else if result_exponent == -1 {
        fraction = (1 << 50) | (fraction >> 2);
        result_exponent = 0;
    }
    sign | ((result_exponent as u64) << format.fraction_bits())
        | (fraction >> (52 - format.fraction_bits()))
}

/// FPRSqrtEstimate (FRSQRTE) with FPCR.AH clear.
fn rsqrt_estimate_lane(fp: &mut Fp<'_>, value: u64) -> u64 {
    let format = fp.format;
    let value = fp.input(value);
    let sign = value & format.sign_bit();
    let bias = (1i64 << (format.exponent_bits - 1)) - 1;
    if let Some(nan) = fp.process_nans(&[value]) {
        return nan;
    }
    if is_zero(format, value) {
        fp.raise(FPSR_DZC);
        return sign | format.exponent_mask();
    }
    if sign != 0 {
        fp.raise(FPSR_IOC);
        return format.default_nan();
    }
    if is_infinity(format, value) {
        return 0;
    }
    let (mut exponent, mut fraction) = estimate_parts(format, value);
    if exponent == 0 {
        while fraction & (1 << 51) == 0 {
            fraction <<= 1;
            exponent -= 1;
        }
        fraction = (fraction << 1) & FRACTION52;
    }
    let scaled = if exponent & 1 == 0 {
        256 | (fraction >> 44)
    } else {
        128 | (fraction >> 45)
    };
    let result_exponent = (3 * bias - 1 - exponent) / 2;
    let estimate = u64::from(RSQRT_TABLE[(scaled - 128) as usize]);
    ((result_exponent as u64) << format.fraction_bits())
        | ((estimate & 0xff) << (format.fraction_bits() - 8))
}

/// Lanewise FP operation (vector, or scalar with `scalar`).
/// One lane of a vector float operation (`vec_fp`'s lane `a`, `b`, `d`),
/// exactly: for inlined vector code whose other lanes ran natively.
pub fn vec_fp_lane_exact(
    cpu: &mut Cpu,
    op: VecFpOp,
    size: FpSize,
    a: u64,
    b: u64,
    d: u64,
) -> Result<u64, Trap> {
    if stats::enabled() {
        stats::note_lane(op, size, a, b);
    }
    let mut fp = Fp::new(cpu, size)?;
    Ok(vec_fp_lane(&mut fp, op, a, b, d))
}

#[allow(clippy::too_many_arguments)]
pub fn vec_fp(
    cpu: &mut Cpu,
    op: VecFpOp,
    size: FpSize,
    q: bool,
    scalar: bool,
    rd: u8,
    rn: u8,
    rm: u8,
) -> Result<(), Trap> {
    let (n, m, d) = (
        cpu.vectors[rn as usize],
        cpu.vectors[rm as usize],
        cpu.vectors[rd as usize],
    );
    let bits = size_bits(size);
    let mut fp = Fp::new(cpu, size)?;
    #[cfg(target_arch = "x86_64")]
    if size == FpSize::S
        && q
        && !scalar
        && matches!(
            op,
            VecFpOp::Add | VecFpOp::Sub | VecFpOp::AbsDiff | VecFpOp::Mul | VecFpOp::Div
        )
        && fp.cpu.fpsr & FPSR_IXC != 0
    {
        use core::arch::x86_64::__m128;

        // SAFETY: SSE2 is part of x86-64, and every bit pattern is valid.
        if let Some(result) = unsafe {
            packed_fp_binary(
                core::mem::transmute::<u128, __m128>(n),
                core::mem::transmute::<u128, __m128>(m),
                op,
            )
        } {
            fp.cpu.vectors[rd as usize] = result;
            return Ok(());
        }
    }
    if let Some(result) = fast_vector(&fp, op, q, scalar, n, d, |lane| get_lane(m, bits, lane)) {
        fp.cpu.vectors[rd as usize] = result;
        return Ok(());
    }
    if stats::enabled() {
        stats::note_vector("vec_fp", &fp, op, q, scalar, n, d, |lane| {
            get_lane(m, bits, lane)
        });
    }
    let mut result = 0u128;
    for lane in 0..lane_count(bits, q, scalar) {
        let value = mixed_lane(
            &mut fp,
            op,
            get_lane(n, bits, lane),
            get_lane(m, bits, lane),
            get_lane(d, bits, lane),
        );
        set_lane(&mut result, bits, lane, value);
    }
    cpu.vectors[rd as usize] = finish_vector(result, bits, q, scalar);
    Ok(())
}

/// Pair adjacent single-precision lanes using the host's packed operations.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn packed_fp_pairwise(n: u128, m: u128, q: bool, op: VecFpOp) -> Option<u128> {
    use core::arch::x86_64::*;

    // SAFETY: packed single-precision vectors and u128 have the same bits.
    let (n, m) = unsafe {
        (
            core::mem::transmute::<u128, __m128>(n),
            core::mem::transmute::<u128, __m128>(m),
        )
    };
    let zero = _mm_setzero_si128();
    let (n, m) = if q {
        (n, m)
    } else {
        (_mm_movelh_ps(n, m), _mm_castsi128_ps(zero))
    };
    let even = _mm_shuffle_ps::<0x88>(n, m);
    let odd = _mm_shuffle_ps::<0xdd>(n, m);
    // SAFETY: the caller guarantees SSE2.
    unsafe { packed_fp_binary(even, odd, op) }
}

/// Compute four single-precision lanes when no new guest status flag is needed.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn packed_fp_binary(
    n: core::arch::x86_64::__m128,
    m: core::arch::x86_64::__m128,
    op: VecFpOp,
) -> Option<u128> {
    use core::arch::x86_64::*;

    let zero = _mm_setzero_si128();
    let magnitude = _mm_set1_epi32(i32::MAX);
    let least_normal = _mm_set1_epi32(0x007f_ffff);
    let infinity = _mm_set1_epi32(0x7f80_0000);
    let magnitude_of = |value| _mm_and_si128(_mm_castps_si128(value), magnitude);
    let normal = |value| {
        _mm_and_si128(
            _mm_cmpgt_epi32(value, least_normal),
            _mm_cmplt_epi32(value, infinity),
        )
    };
    let is_zero = |value| _mm_cmpeq_epi32(value, zero);
    let zero_or_normal = |value| _mm_or_si128(is_zero(value), normal(value));
    let all = |mask| _mm_movemask_ps(_mm_castsi128_ps(mask)) == 0b1111;
    let (abs_n, abs_m) = (magnitude_of(n), magnitude_of(m));
    let usable_m = if op == VecFpOp::Div {
        normal(abs_m)
    } else {
        zero_or_normal(abs_m)
    };
    if !all(_mm_and_si128(zero_or_normal(abs_n), usable_m)) {
        return None;
    }
    let result = match op {
        VecFpOp::Add | VecFpOp::Sub | VecFpOp::AbsDiff => {
            let result = if op == VecFpOp::Add {
                _mm_add_ps(n, m)
            } else {
                _mm_sub_ps(n, m)
            };
            // A zero from adding or subtracting normals or zeros is exact.
            if !all(zero_or_normal(magnitude_of(result))) {
                return None;
            }
            if op == VecFpOp::AbsDiff {
                _mm_and_ps(result, _mm_castsi128_ps(magnitude))
            } else {
                result
            }
        }
        VecFpOp::Mul | VecFpOp::Div => {
            let (result, exact_zero) = if op == VecFpOp::Mul {
                (
                    _mm_mul_ps(n, m),
                    _mm_or_si128(is_zero(abs_n), is_zero(abs_m)),
                )
            } else {
                (_mm_div_ps(n, m), is_zero(abs_n))
            };
            // A zero from nonzero operands can underflow and raise UFC, and
            // so can the smallest normal, which a tiny result rounds up to.
            let above_smallest = _mm_and_si128(
                _mm_cmpgt_epi32(magnitude_of(result), _mm_set1_epi32(0x0080_0000)),
                _mm_cmplt_epi32(magnitude_of(result), infinity),
            );
            if !all(_mm_or_si128(exact_zero, above_smallest)) {
                return None;
            }
            result
        }
        VecFpOp::Max | VecFpOp::MaxNum | VecFpOp::Min | VecFpOp::MinNum => {
            let (extreme, signed_zero) = if matches!(op, VecFpOp::Max | VecFpOp::MaxNum) {
                (_mm_max_ps(n, m), _mm_and_ps(n, m))
            } else {
                (_mm_min_ps(n, m), _mm_or_ps(n, m))
            };
            let both_zero = _mm_castsi128_ps(is_zero(_mm_or_si128(abs_n, abs_m)));
            _mm_or_ps(
                _mm_and_ps(both_zero, signed_zero),
                _mm_andnot_ps(both_zero, extreme),
            )
        }
        _ => return None,
    };
    // SAFETY: same size and representation as the inputs.
    Some(unsafe { core::mem::transmute::<__m128, u128>(result) })
}

/// Pairwise FP operation. Vector: result lane i combines lanes 2i and 2i+1
/// of the concatenation Vm:Vn (Vn supplies the low half). Scalar: the two
/// lanes of Vn give one element.
#[allow(clippy::too_many_arguments)]
pub fn vec_fp_pairwise(
    cpu: &mut Cpu,
    op: VecFpOp,
    size: FpSize,
    q: bool,
    scalar: bool,
    rd: u8,
    rn: u8,
    rm: u8,
) -> Result<(), Trap> {
    let (n, m) = (cpu.vectors[rn as usize], cpu.vectors[rm as usize]);
    let bits = size_bits(size);
    let mut fp = Fp::new(cpu, size)?;
    #[cfg(target_arch = "x86_64")]
    if size == FpSize::S
        && !scalar
        && match op {
            VecFpOp::Add => fp.cpu.fpsr & FPSR_IXC != 0,
            VecFpOp::Max | VecFpOp::MaxNum | VecFpOp::Min | VecFpOp::MinNum => true,
            _ => false,
        }
        // SAFETY: SSE2 is part of x86-64.
        && let Some(result) = unsafe { packed_fp_pairwise(n, m, q, op) }
    {
        fp.cpu.vectors[rd as usize] = result;
        return Ok(());
    }
    let mut result = 0u128;
    if scalar {
        let value = vec_fp_lane(&mut fp, op, get_lane(n, bits, 0), get_lane(n, bits, 1), 0);
        set_lane(&mut result, bits, 0, value);
    } else {
        let lanes = lane_count(bits, q, false);
        let half = lanes / 2;
        for lane in 0..lanes {
            let (source, pair) = if lane < half {
                (n, lane)
            } else {
                (m, lane - half)
            };
            let value = vec_fp_lane(
                &mut fp,
                op,
                get_lane(source, bits, pair * 2),
                get_lane(source, bits, pair * 2 + 1),
                0,
            );
            set_lane(&mut result, bits, lane, value);
        }
    }
    cpu.vectors[rd as usize] = finish_vector(result, bits, q, scalar);
    Ok(())
}

/// FMAXV/FMINV/FMAXNMV/FMINNMV on the four single-precision lanes of Vn,
/// combined as a balanced tree, `op(op(e0, e1), op(e2, e3))`, the order of
/// the architecture's `Reduce`. The scalar result clears the rest of Vd.
pub fn vec_fp_across(cpu: &mut Cpu, op: VecFpOp, rd: u8, rn: u8) -> Result<(), Trap> {
    let n = cpu.vectors[rn as usize];
    let mut fp = Fp::new(cpu, FpSize::S)?;
    let lane = |i| get_lane(n, 32, i);
    let low = vec_fp_lane(&mut fp, op, lane(0), lane(1), 0);
    let high = vec_fp_lane(&mut fp, op, lane(2), lane(3), 0);
    let value = vec_fp_lane(&mut fp, op, low, high, 0);
    let mut result = 0u128;
    set_lane(&mut result, 32, 0, value);
    cpu.vectors[rd as usize] = finish_vector(result, 32, true, true);
    Ok(())
}

/// Four fused single-precision lanes with one shared multiplier.
/// The caller has checked the guest mode and sticky inexact flag.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
unsafe fn packed_fma_element(
    multiplicand: u128,
    element: u32,
    accumulator: u128,
    subtract: bool,
) -> Option<u128> {
    use core::arch::x86_64::*;

    // SAFETY: u128 and packed integer vectors have the same bit representation.
    let pack = |value| unsafe { core::mem::transmute::<u128, __m128i>(value) };
    let magnitude = _mm_set1_epi32(i32::MAX);
    let least_normal = _mm_set1_epi32(0x007f_ffff);
    let infinity = _mm_set1_epi32(0x7f80_0000);
    let zero = _mm_setzero_si128();
    let normal = |value| {
        _mm_and_si128(
            _mm_cmpgt_epi32(value, least_normal),
            _mm_cmplt_epi32(value, infinity),
        )
    };
    let all = |mask| _mm_movemask_ps(_mm_castsi128_ps(mask)) == 0b1111;
    let magnitude_of = |value| _mm_and_si128(value, magnitude);
    let zero_or_normal = |value| _mm_or_si128(_mm_cmpeq_epi32(value, zero), normal(value));
    let a = pack(multiplicand);
    let b = _mm_set1_epi32(element as i32);
    let d = pack(accumulator);
    let (abs_a, abs_b, abs_d) = (magnitude_of(a), magnitude_of(b), magnitude_of(d));
    if !all(_mm_and_si128(
        _mm_and_si128(zero_or_normal(abs_a), zero_or_normal(abs_b)),
        zero_or_normal(abs_d),
    )) {
        return None;
    }
    let (a, b, d) = (
        _mm_castsi128_ps(a),
        _mm_castsi128_ps(b),
        _mm_castsi128_ps(d),
    );
    let result = if subtract {
        _mm_fnmadd_ps(a, b, d)
    } else {
        _mm_fmadd_ps(a, b, d)
    };
    let result = _mm_castps_si128(result);
    let abs_result = magnitude_of(result);
    let zero_product = _mm_or_si128(_mm_cmpeq_epi32(abs_a, zero), _mm_cmpeq_epi32(abs_b, zero));
    let exact_zero = _mm_and_si128(zero_product, _mm_cmpeq_epi32(abs_d, zero));
    // The smallest normal may be a tiny result rounded up (an underflow).
    let above_smallest = _mm_and_si128(
        _mm_cmpgt_epi32(abs_result, _mm_set1_epi32(0x0080_0000)),
        _mm_cmplt_epi32(abs_result, infinity),
    );
    if !all(_mm_or_si128(above_smallest, exact_zero)) {
        return None;
    }
    // SAFETY: same size and bit representation as the inputs.
    Some(unsafe { core::mem::transmute::<__m128i, u128>(result) })
}

/// FP operation by element: every lane of Vn with lane `index` of Vm.
#[allow(clippy::too_many_arguments)]
pub fn vec_fp_element(
    cpu: &mut Cpu,
    op: VecFpOp,
    size: FpSize,
    q: bool,
    scalar: bool,
    rd: u8,
    rn: u8,
    rm: u8,
    index: u8,
) -> Result<(), Trap> {
    let bits = size_bits(size);
    let element = get_lane(cpu.vectors[rm as usize], bits, u32::from(index));
    let (n, d) = (cpu.vectors[rn as usize], cpu.vectors[rd as usize]);
    let mut fp = Fp::new(cpu, size)?;
    #[cfg(target_arch = "x86_64")]
    if size == FpSize::S
        && q
        && !scalar
        && matches!(op, VecFpOp::MulAdd | VecFpOp::MulSub)
        && fp.cpu.fpsr & FPSR_IXC != 0
        && std::arch::is_x86_feature_detected!("fma")
    {
        // SAFETY: the host FMA feature was detected above.
        if let Some(result) =
            unsafe { packed_fma_element(n, element as u32, d, op == VecFpOp::MulSub) }
        {
            fp.cpu.vectors[rd as usize] = result;
            return Ok(());
        }
    }
    if let Some(result) = fast_vector(&fp, op, q, scalar, n, d, |_| element) {
        fp.cpu.vectors[rd as usize] = result;
        return Ok(());
    }
    if stats::enabled() {
        stats::note_vector("vec_fp_element", &fp, op, q, scalar, n, d, |_| element);
    }
    let mut result = 0u128;
    for lane in 0..lane_count(bits, q, scalar) {
        let value = mixed_lane(
            &mut fp,
            op,
            get_lane(n, bits, lane),
            element,
            get_lane(d, bits, lane),
        );
        set_lane(&mut result, bits, lane, value);
    }
    cpu.vectors[rd as usize] = finish_vector(result, bits, q, scalar);
    Ok(())
}

/// SSHL-family shift of one lane by a signed amount (negative shifts right).
fn shift_register_lane(
    a: u64,
    bits: u32,
    shift: i64,
    signed: bool,
    round: bool,
    saturate: bool,
    saturated: &mut bool,
) -> u64 {
    let mask = lane_mask(bits);
    let value = if signed {
        i128::from(sign_extend_lane(a, bits))
    } else {
        i128::from(a)
    };
    let shifted = if shift >= 0 {
        if value == 0 {
            0
        } else if shift >= i64::from(bits) {
            // Every significant bit leaves the lane.
            if saturate {
                if value < 0 {
                    i128::MIN / 2
                } else {
                    i128::MAX / 2
                }
            } else {
                0
            }
        } else {
            value << shift
        }
    } else {
        let right = (-shift).min(i64::from(bits) + 1);
        if round {
            rounding_shift(value, right)
        } else {
            value >> right
        }
    };
    match (saturate, signed) {
        (true, true) => saturate_signed(shifted, bits, saturated),
        (true, false) => saturate_unsigned(shifted, bits, saturated),
        _ => shifted as u64 & mask,
    }
}

fn saturate_signed(value: i128, bits: u32, saturated: &mut bool) -> u64 {
    let max = (1i128 << (bits - 1)) - 1;
    let min = -(1i128 << (bits - 1));
    let clamped = value.clamp(min, max);
    *saturated |= clamped != value;
    clamped as u64 & lane_mask(bits)
}

fn saturate_unsigned(value: i128, bits: u32, saturated: &mut bool) -> u64 {
    let clamped = value.clamp(0, i128::from(lane_mask(bits)));
    *saturated |= clamped != value;
    clamped as u64
}

/// One lane of a three-same integer operation; `d` is the destination lane
/// for the accumulating forms.
fn int_lane(op: VecIntOp, bits: u32, a: u64, b: u64, d: u64, saturated: &mut bool) -> u64 {
    let mask = lane_mask(bits);
    let (sa, sb) = (sign_extend_lane(a, bits), sign_extend_lane(b, bits));
    let (wa, wb) = (i128::from(sa), i128::from(sb));
    let (ua, ub) = (i128::from(a), i128::from(b));
    let flag = |condition: bool| if condition { mask } else { 0 };
    let value = match op {
        VecIntOp::Add => a.wrapping_add(b),
        VecIntOp::Sub => a.wrapping_sub(b),
        VecIntOp::Mul => a.wrapping_mul(b),
        VecIntOp::CmEq => flag(a == b),
        VecIntOp::CmTst => flag(a & b != 0),
        VecIntOp::CmGt => flag(sa > sb),
        VecIntOp::CmGe => flag(sa >= sb),
        VecIntOp::CmHi => flag(a > b),
        VecIntOp::CmHs => flag(a >= b),
        VecIntOp::Sshl => shift_lane(a, bits, i64::from(b as u8 as i8), true),
        VecIntOp::Ushl => shift_lane(a, bits, i64::from(b as u8 as i8), false),
        VecIntOp::Smax => sa.max(sb) as u64,
        VecIntOp::Smin => sa.min(sb) as u64,
        VecIntOp::Umax => a.max(b),
        VecIntOp::Umin => a.min(b),
        VecIntOp::Uabd => a.abs_diff(b),
        VecIntOp::Sabd => sa.abs_diff(sb),
        VecIntOp::Sqadd => saturate_signed(wa + wb, bits, saturated),
        VecIntOp::Uqadd => saturate_unsigned(ua + ub, bits, saturated),
        VecIntOp::Sqsub => saturate_signed(wa - wb, bits, saturated),
        VecIntOp::Uqsub => saturate_unsigned(ua - ub, bits, saturated),
        VecIntOp::Shadd => ((wa + wb) >> 1) as u64,
        VecIntOp::Uhadd => ((ua + ub) >> 1) as u64,
        VecIntOp::Shsub => ((wa - wb) >> 1) as u64,
        VecIntOp::Uhsub => ((ua - ub) >> 1) as u64,
        VecIntOp::Srhadd => ((wa + wb + 1) >> 1) as u64,
        VecIntOp::Urhadd => ((ua + ub + 1) >> 1) as u64,
        VecIntOp::Sqdmulh => saturate_signed((2 * wa * wb) >> bits, bits, saturated),
        VecIntOp::Sqrdmulh => saturate_signed(
            (2 * wa * wb + (1i128 << (bits - 1))) >> bits,
            bits,
            saturated,
        ),
        VecIntOp::Mla => d.wrapping_add(a.wrapping_mul(b)),
        VecIntOp::Mls => d.wrapping_sub(a.wrapping_mul(b)),
        VecIntOp::Srshl
        | VecIntOp::Urshl
        | VecIntOp::Sqshl
        | VecIntOp::Uqshl
        | VecIntOp::Sqrshl
        | VecIntOp::Uqrshl => {
            let signed = matches!(op, VecIntOp::Srshl | VecIntOp::Sqshl | VecIntOp::Sqrshl);
            let round = matches!(
                op,
                VecIntOp::Srshl | VecIntOp::Urshl | VecIntOp::Sqrshl | VecIntOp::Uqrshl
            );
            let saturate = matches!(
                op,
                VecIntOp::Sqshl | VecIntOp::Uqshl | VecIntOp::Sqrshl | VecIntOp::Uqrshl
            );
            let shift = i64::from(b as u8 as i8);
            shift_register_lane(a, bits, shift, signed, round, saturate, saturated)
        }
    };
    value & mask
}

/// Lanewise integer operation on Vn and an operand per lane.
#[allow(clippy::too_many_arguments)]
fn vec_int_values(
    cpu: &mut Cpu,
    op: VecIntOp,
    bits: u32,
    q: bool,
    scalar: bool,
    rd: u8,
    n: u128,
    operand: impl Fn(u32) -> u64,
) {
    let d = cpu.vectors[rd as usize];
    let mut saturated = false;
    let mut result = 0u128;
    for lane in 0..lane_count(bits, q, scalar) {
        let value = int_lane(
            op,
            bits,
            get_lane(n, bits, lane),
            operand(lane),
            get_lane(d, bits, lane),
            &mut saturated,
        );
        set_lane(&mut result, bits, lane, value);
    }
    if saturated {
        cpu.fpsr |= FPSR_QC;
    }
    cpu.vectors[rd as usize] = finish_vector(result, bits, q, scalar);
}

/// Integer operation by element: every lane of Vn with lane `index` of Vm.
#[allow(clippy::too_many_arguments)]
pub fn vec_int_element(
    cpu: &mut Cpu,
    op: VecIntOp,
    bits: u8,
    q: bool,
    scalar: bool,
    rd: u8,
    rn: u8,
    rm: u8,
    index: u8,
) {
    let bits = u32::from(bits);
    let n = cpu.vectors[rn as usize];
    let element = get_lane(cpu.vectors[rm as usize], bits, u32::from(index));
    vec_int_values(cpu, op, bits, q, scalar, rd, n, |_| element);
}

/// ADDP/SMAXP/SMINP/UMAXP/UMINP. Vector: result lane i combines lanes 2i and
/// 2i+1 of Vm:Vn. Scalar (ADDP Dd, Vn.2D): the two lanes of Vn.
#[allow(clippy::too_many_arguments)]
pub fn vec_int_pairwise(
    cpu: &mut Cpu,
    op: VecIntOp,
    bits: u8,
    q: bool,
    scalar: bool,
    rd: u8,
    rn: u8,
    rm: u8,
) {
    let bits = u32::from(bits);
    let (n, m) = (cpu.vectors[rn as usize], cpu.vectors[rm as usize]);
    let mut unused = false;
    let mut result = 0u128;
    let lanes = lane_count(bits, q, scalar);
    let half = (lanes / 2).max(1);
    for lane in 0..lanes {
        let (source, pair) = if scalar || lane < half {
            (n, lane)
        } else {
            (m, lane - half)
        };
        let value = int_lane(
            op,
            bits,
            get_lane(source, bits, pair * 2),
            get_lane(source, bits, pair * 2 + 1),
            0,
            &mut unused,
        );
        set_lane(&mut result, bits, lane, value);
    }
    cpu.vectors[rd as usize] = finish_vector(result, bits, q, scalar);
}

fn shift_lane(value: u64, bits: u32, amount: i64, signed: bool) -> u64 {
    let mask = lane_mask(bits);
    if amount >= 0 {
        if amount >= i64::from(bits) {
            0
        } else {
            (value << amount) & mask
        }
    } else {
        let right = (-amount) as u32;
        if signed {
            let wide = sign_extend_lane(value, bits);
            let shifted = if right >= bits {
                wide >> (bits - 1)
            } else {
                wide >> right
            };
            (shifted as u64) & mask
        } else if right >= bits {
            0
        } else {
            value >> right
        }
    }
}

/// Dispatch once per vector. Constant lane offsets allow the compiler to
/// use packed comparisons and min/max without host-specific intrinsics.
fn compare_words(op: VecIntOp, n: u128, m: u128) -> Option<u128> {
    fn zip(n: u128, m: u128, f: impl Fn(i32, i32) -> i32) -> u128 {
        let mut result = [0; 16];
        let n = n.to_le_bytes();
        let m = m.to_le_bytes();
        for (i, out) in result.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let a = i32::from_le_bytes(n.as_chunks::<4>().0[i]);
            let b = i32::from_le_bytes(m.as_chunks::<4>().0[i]);
            *out = f(a, b).to_le_bytes();
        }
        u128::from_le_bytes(result)
    }
    Some(match op {
        VecIntOp::Smin => zip(n, m, i32::min),
        VecIntOp::Smax => zip(n, m, i32::max),
        VecIntOp::CmEq => zip(n, m, |a, b| -i32::from(a == b)),
        VecIntOp::CmGt => zip(n, m, |a, b| -i32::from(a > b)),
        VecIntOp::CmGe => zip(n, m, |a, b| -i32::from(a >= b)),
        _ => return None,
    })
}

/// Lanewise integer operation on `bits`-wide lanes.
#[allow(clippy::too_many_arguments)]
pub fn vec_int(
    cpu: &mut Cpu,
    op: VecIntOp,
    bits: u8,
    q: bool,
    scalar: bool,
    rd: u8,
    rn: u8,
    rm: u8,
) {
    let (n, m) = (cpu.vectors[rn as usize], cpu.vectors[rm as usize]);
    if bits == 32
        && let Some(value) = compare_words(op, n, m)
    {
        cpu.vectors[rd as usize] = finish_vector(value, 32, q, scalar);
        return;
    }
    let bits = u32::from(bits);
    vec_int_values(cpu, op, bits, q, scalar, rd, n, |lane| {
        get_lane(m, bits, lane)
    });
}

fn leading_zeros_lane(value: u64, bits: u32) -> u64 {
    u64::from(value.leading_zeros() - (64 - bits))
}

pub fn vec_unary(cpu: &mut Cpu, op: VecUnaryOp, bits: u8, q: bool, scalar: bool, rd: u8, rn: u8) {
    let bits = u32::from(bits);
    let n = cpu.vectors[rn as usize];
    let packed = match (op, bits) {
        (VecUnaryOp::Not, _) => Some(!n),
        (VecUnaryOp::CmEqZero, 32) => compare_words(VecIntOp::CmEq, n, 0),
        (VecUnaryOp::CmGeZero, 32) => compare_words(VecIntOp::CmGe, n, 0),
        (VecUnaryOp::CmGtZero, 32) => compare_words(VecIntOp::CmGt, n, 0),
        (VecUnaryOp::CmLeZero, 32) => compare_words(VecIntOp::CmGe, 0, n),
        (VecUnaryOp::CmLtZero, 32) => compare_words(VecIntOp::CmGt, 0, n),
        (VecUnaryOp::Clz, 32) => {
            let mut words = n.to_le_bytes();
            for word in words.as_chunks_mut::<4>().0 {
                *word = u32::from_le_bytes(*word).leading_zeros().to_le_bytes();
            }
            Some(u128::from_le_bytes(words))
        }
        (VecUnaryOp::Rev64, 32) => {
            let lo = (n as u64).rotate_left(32);
            let hi = ((n >> 64) as u64).rotate_left(32);
            Some(u128::from(lo) | (u128::from(hi) << 64))
        }
        _ => None,
    };
    let result = packed.unwrap_or_else(|| unary_lanes(op, bits, q, scalar, n));
    cpu.vectors[rd as usize] = finish_vector(result, bits, q, scalar);
}

fn unary_lanes(op: VecUnaryOp, bits: u32, q: bool, scalar: bool, n: u128) -> u128 {
    let mask = lane_mask(bits);
    let count = lane_count(bits, q, scalar);
    let mut result = 0u128;
    let container = match op {
        VecUnaryOp::Rev64 => 64,
        VecUnaryOp::Rev32 => 32,
        VecUnaryOp::Rev16 => 16,
        _ => 0,
    };
    for lane in 0..count {
        let a = get_lane(n, bits, lane);
        let signed = sign_extend_lane(a, bits);
        let flag = |condition: bool| if condition { mask } else { 0 };
        let value = match op {
            VecUnaryOp::Cnt => u64::from(a.count_ones()),
            VecUnaryOp::Not => !a,
            VecUnaryOp::Rbit => a.reverse_bits() >> (64 - bits),
            VecUnaryOp::Neg => (signed.wrapping_neg()) as u64,
            VecUnaryOp::Abs => signed.wrapping_abs() as u64,
            VecUnaryOp::Rev64 | VecUnaryOp::Rev32 | VecUnaryOp::Rev16 => {
                let per = container / bits;
                let group = lane / per;
                let within = lane % per;
                get_lane(n, bits, group * per + (per - 1 - within))
            }
            VecUnaryOp::CmEqZero => flag(a == 0),
            VecUnaryOp::CmGeZero => flag(signed >= 0),
            VecUnaryOp::CmGtZero => flag(signed > 0),
            VecUnaryOp::CmLeZero => flag(signed <= 0),
            VecUnaryOp::CmLtZero => flag(signed < 0),
            VecUnaryOp::Clz => leading_zeros_lane(a, bits),
            VecUnaryOp::Cls => leading_zeros_lane((a ^ (signed >> 1) as u64) & mask, bits) - 1,
        };
        set_lane(&mut result, bits, lane, value & mask);
    }
    result
}

/// Powers of two for fixed-point conversions are normal and exact in f64
/// for every fractional-bit count the helper accepts.
fn fixed_point_scale(fbits: u8, inverse: bool) -> f64 {
    let fbits = u64::from(fbits);
    let exponent = if inverse { 1023 - fbits } else { 1023 + fbits };
    f64::from_bits(exponent << 52)
}

fn fp_to_integer_lane(
    fp: &mut Fp<'_>,
    value: u64,
    signed: bool,
    rounding: Rounding,
    fbits: u8,
) -> u64 {
    let bits = fp.format.bits;
    let input = fp.input(value);
    if fp.format.is_nan(input) {
        fp.raise(FPSR_IOC);
        return 0;
    }
    let scaled = fp.to_f64(input) * fixed_point_scale(fbits, false);
    let x = round(scaled, rounding);
    // FPToFixed: Inexact when the integer is not the (scaled) operand.
    let inexact = x != scaled;
    let (min, max) = match (signed, bits) {
        (true, 32) => (f64::from(i32::MIN), f64::from(i32::MAX)),
        (true, _) => (i64::MIN as f64, 9_223_372_036_854_775_808.0),
        (false, 32) => (0.0, f64::from(u32::MAX)),
        (false, _) => (0.0, 18_446_744_073_709_551_616.0),
    };
    let out_of_range = if bits == 64 {
        x < min || x >= max
    } else {
        x < min || x > max
    };
    if out_of_range {
        fp.raise(FPSR_IOC);
    } else if inexact {
        fp.raise(FPSR_IXC);
    }
    match (signed, bits) {
        (true, 32) => x as i32 as u32 as u64,
        (true, _) => x as i64 as u64,
        (false, 32) => x as u32 as u64,
        (false, _) => x as u64,
    }
}

fn integer_to_fp_lane(value: u64, size: FpSize, signed: bool, fbits: u8) -> u64 {
    let bits = size_bits(size);
    let scale = fixed_point_scale(fbits, true);
    match size {
        FpSize::S => {
            // Convert through f64 only when exact; otherwise use the direct
            // single-rounding conversion (fbits == 0).
            let converted = if fbits == 0 {
                if signed {
                    sign_extend_lane(value, bits) as f32
                } else {
                    value as u32 as f32
                }
            } else {
                let wide = if signed {
                    sign_extend_lane(value, bits) as f64
                } else {
                    value as u32 as f64
                };
                (wide * scale) as f32
            };
            u64::from(converted.to_bits())
        }
        FpSize::D => {
            let converted = if signed {
                value as i64 as f64
            } else {
                value as f64
            };
            (if fbits == 0 {
                converted
            } else {
                converted * scale
            })
            .to_bits()
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn packed_i32_to_fp(n: u128, signed: bool, fbits: u8) -> u128 {
    use core::arch::x86_64::*;

    // SAFETY: the integer vector has the same 128 bits as the guest register.
    let n = unsafe { core::mem::transmute::<u128, __m128i>(n) };
    let value = if signed {
        _mm_cvtepi32_ps(n)
    } else {
        // Splitting at 16 bits makes both conversions and the multiply
        // exact. Only the addition rounds the unsigned value.
        let high = _mm_cvtepi32_ps(_mm_srli_epi32::<16>(n));
        let low = _mm_cvtepi32_ps(_mm_and_si128(n, _mm_set1_epi32(0xffff)));
        _mm_add_ps(_mm_mul_ps(high, _mm_set1_ps(65536.0)), low)
    };
    // The caller keeps the smallest nonzero result normal. Scaling by
    // a power of two after conversion therefore preserves the rounding.
    let result = if fbits == 0 {
        value
    } else {
        let scale = f32::from_bits((127 - u32::from(fbits)) << 23);
        _mm_mul_ps(value, _mm_set1_ps(scale))
    };
    // SAFETY: the packed result and the guest register have the same bits.
    unsafe { core::mem::transmute::<__m128, u128>(result) }
}

/// Lanewise FP unary operation; `fbits` applies to the fixed-point converts.
#[allow(clippy::too_many_arguments)]
pub fn vec_fp_unary(
    cpu: &mut Cpu,
    op: VecFpUnaryOp,
    size: FpSize,
    q: bool,
    scalar: bool,
    rd: u8,
    rn: u8,
    fbits: u8,
) -> Result<(), Trap> {
    let bits = size_bits(size);
    let n = cpu.vectors[rn as usize];
    let mut fp = Fp::new(cpu, size)?;
    #[cfg(target_arch = "x86_64")]
    if size == FpSize::S
        && fbits <= 126
        && matches!(op, VecFpUnaryOp::FromSigned | VecFpUnaryOp::FromUnsigned)
    {
        // SAFETY: SSE2 is part of x86-64.
        let result = unsafe { packed_i32_to_fp(n, op == VecFpUnaryOp::FromSigned, fbits) };
        fp.cpu.vectors[rd as usize] = finish_vector(result, bits, q, scalar);
        return Ok(());
    }
    let format = fp.format;
    let mut result = 0u128;
    for lane in 0..lane_count(bits, q, scalar) {
        let a = get_lane(n, bits, lane);
        let value = match op {
            VecFpUnaryOp::Abs => a & !format.sign_bit(),
            VecFpUnaryOp::Neg => a ^ format.sign_bit(),
            VecFpUnaryOp::Sqrt => {
                let a = fp.input(a);
                if let Some(nan) = fp.process_nans(&[a]) {
                    nan
                } else if a & format.sign_bit() != 0 && !is_zero(format, a) {
                    fp.raise(FPSR_IOC);
                    format.default_nan()
                } else {
                    let raw = native!(size, a, 0, |x, _y| x.sqrt());
                    if sqrt_inexact(size, a, raw) {
                        fp.raise(FPSR_IXC);
                    }
                    fp.output(raw, false)
                }
            }
            VecFpUnaryOp::Round(rounding) => {
                let a = fp.input(a);
                if let Some(nan) = fp.process_nans(&[a]) {
                    nan
                } else {
                    native!(size, a, 0, |x, _y| round(x, rounding))
                }
            }
            VecFpUnaryOp::ToSigned(rounding) => {
                fp_to_integer_lane(&mut fp, a, true, rounding, fbits)
            }
            VecFpUnaryOp::ToUnsigned(rounding) => {
                fp_to_integer_lane(&mut fp, a, false, rounding, fbits)
            }
            VecFpUnaryOp::FromSigned => integer_to_fp_lane(a, size, true, fbits),
            VecFpUnaryOp::FromUnsigned => integer_to_fp_lane(a, size, false, fbits),
            VecFpUnaryOp::CmEqZero
            | VecFpUnaryOp::CmGeZero
            | VecFpUnaryOp::CmGtZero
            | VecFpUnaryOp::CmLeZero
            | VecFpUnaryOp::CmLtZero => {
                let a = fp.input(a);
                let (compare, swap) = match op {
                    VecFpUnaryOp::CmEqZero => (VecFpOp::CmEq, false),
                    VecFpUnaryOp::CmGeZero => (VecFpOp::CmGe, false),
                    VecFpUnaryOp::CmGtZero => (VecFpOp::CmGt, false),
                    VecFpUnaryOp::CmLeZero => (VecFpOp::CmGe, true),
                    _ => (VecFpOp::CmGt, true),
                };
                let (x, y) = if swap { (0, a) } else { (a, 0) };
                if fp_compare_lane(&mut fp, compare, x, y) {
                    lane_mask(bits)
                } else {
                    0
                }
            }
            VecFpUnaryOp::RecipEstimate => recip_estimate_lane(&mut fp, a),
            VecFpUnaryOp::RSqrtEstimate => rsqrt_estimate_lane(&mut fp, a),
        };
        set_lane(&mut result, bits, lane, value);
    }
    cpu.vectors[rd as usize] = finish_vector(result, bits, q, scalar);
    Ok(())
}

/// FCVTZS/FCVTZU (scalar, fixed-point) to a general register.
#[allow(clippy::too_many_arguments)]
pub fn fp_to_fixed(
    cpu: &mut Cpu,
    rd: u8,
    rn: u8,
    gp_bits: u8,
    size: FpSize,
    signed: bool,
    fbits: u8,
) -> Result<(), Trap> {
    let raw = read_fp(cpu, rn, size);
    let mut fp = Fp::new(cpu, size)?;
    let input = fp.input(raw);
    let value = if fp.format.is_nan(input) {
        fp.raise(FPSR_IOC);
        0
    } else {
        let unrounded = fp.to_f64(input) * fixed_point_scale(fbits, false);
        let x = unrounded.trunc();
        let (min, max) = match (signed, gp_bits) {
            (true, 32) => (f64::from(i32::MIN), f64::from(i32::MAX)),
            (true, _) => (i64::MIN as f64, 9_223_372_036_854_775_808.0),
            (false, 32) => (0.0, f64::from(u32::MAX)),
            (false, _) => (0.0, 18_446_744_073_709_551_616.0),
        };
        let out_of_range = if gp_bits == 64 {
            x < min || x >= max
        } else {
            x < min || x > max
        };
        // FPToFixed: Invalid Operation on overflow, else Inexact when the
        // integer is not the operand.
        if out_of_range {
            fp.raise(FPSR_IOC);
        } else if x != unrounded {
            fp.raise(FPSR_IXC);
        }
        match (signed, gp_bits) {
            (true, 32) => x as i32 as u32 as u64,
            (true, _) => x as i64 as u64,
            (false, 32) => x as u32 as u64,
            (false, _) => x as u64,
        }
    };
    cpu.write_reg(rd, gp_bits, false, value);
    Ok(())
}

/// SCVTF/UCVTF (scalar, fixed-point) from a general register.
pub fn int_to_fp_fixed(
    cpu: &mut Cpu,
    rd: u8,
    rn: u8,
    gp_bits: u8,
    size: FpSize,
    signed: bool,
    fbits: u8,
) -> Result<(), Trap> {
    mode(cpu)?;
    let value = cpu.read_reg(rn, gp_bits, false);
    let wide = match (signed, gp_bits) {
        (true, 32) => f64::from(value as u32 as i32),
        (true, _) => value as i64 as f64,
        (false, 32) => f64::from(value as u32),
        (false, _) => value as f64,
    };
    let scaled = wide * fixed_point_scale(fbits, true);
    let bits = match size {
        FpSize::S => u64::from((scaled as f32).to_bits()),
        FpSize::D => scaled.to_bits(),
    };
    write_fp(cpu, rd, size, bits);
    Ok(())
}

pub fn vec_across(cpu: &mut Cpu, op: VecAcrossOp, bits: u8, q: bool, rd: u8, rn: u8) {
    let bits = u32::from(bits);
    let n = cpu.vectors[rn as usize];
    let lanes = (0..lane_count(bits, q, false)).map(|lane| get_lane(n, bits, lane));
    let (value, out_bits) = match op {
        VecAcrossOp::AddV => (lanes.fold(0, u64::wrapping_add), bits),
        VecAcrossOp::UMaxV => (lanes.max().expect("a vector has at least one lane"), bits),
        VecAcrossOp::UMinV => (lanes.min().expect("a vector has at least one lane"), bits),
        VecAcrossOp::SMaxV => (
            lanes
                .map(|x| sign_extend_lane(x, bits))
                .max()
                .expect("a vector has at least one lane") as u64,
            bits,
        ),
        VecAcrossOp::SMinV => (
            lanes
                .map(|x| sign_extend_lane(x, bits))
                .min()
                .expect("a vector has at least one lane") as u64,
            bits,
        ),
        VecAcrossOp::SAddLV => (
            lanes
                .map(|x| sign_extend_lane(x, bits))
                .fold(0, i64::wrapping_add) as u64,
            bits * 2,
        ),
        VecAcrossOp::UAddLV => (lanes.fold(0, u64::wrapping_add), bits * 2),
    };
    cpu.vectors[rd as usize] = u128::from(value & lane_mask(out_bits));
}

/// Rounding shift right by 1..=bits on a lane value widened to i128.
fn rounding_shift(value: i128, shift: i64) -> i128 {
    (value + (1i128 << (shift - 1))) >> shift
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn vector_shift_sse2(
    op: VecShiftOp,
    bits: u8,
    n: u128,
    d: u128,
    shift: u8,
    q: bool,
) -> Option<u128> {
    use core::arch::x86_64::*;
    // SAFETY: u128 and packed integer vectors have the same bit representation.
    let pack = |value| unsafe { core::mem::transmute::<u128, __m128i>(value) };
    let counts = _mm_cvtsi32_si128(i32::from(shift));
    let source = pack(n);
    let result = match (op, bits) {
        // A 16-bit shift also moves bits across the two bytes in each
        // word. Keep only the destination bits that belong to each lane.
        (VecShiftOp::Shl, 8) => {
            let mask = u8::MAX.checked_shl(u32::from(shift)).unwrap_or(0);
            _mm_and_si128(_mm_sll_epi16(source, counts), _mm_set1_epi8(mask as i8))
        }
        (VecShiftOp::Shl, 16) => _mm_sll_epi16(source, counts),
        (VecShiftOp::Shl, 32) => _mm_sll_epi32(source, counts),
        (VecShiftOp::Shl, 64) => _mm_sll_epi64(source, counts),
        (VecShiftOp::Ushr | VecShiftOp::Usra, 8) => {
            let mask = u8::MAX.checked_shr(u32::from(shift)).unwrap_or(0);
            _mm_and_si128(_mm_srl_epi16(source, counts), _mm_set1_epi8(mask as i8))
        }
        (VecShiftOp::Ushr | VecShiftOp::Usra, 16) => _mm_srl_epi16(source, counts),
        (VecShiftOp::Ushr | VecShiftOp::Usra, 32) => _mm_srl_epi32(source, counts),
        (VecShiftOp::Ushr | VecShiftOp::Usra, 64) => _mm_srl_epi64(source, counts),
        (VecShiftOp::Sshr | VecShiftOp::Ssra, 8) => {
            let sign = _mm_cmpgt_epi8(_mm_setzero_si128(), source);
            let lo = _mm_sra_epi16(_mm_unpacklo_epi8(source, sign), counts);
            let hi = _mm_sra_epi16(_mm_unpackhi_epi8(source, sign), counts);
            _mm_packs_epi16(lo, hi)
        }
        (VecShiftOp::Sshr | VecShiftOp::Ssra, 16) => _mm_sra_epi16(source, counts),
        (VecShiftOp::Sshr | VecShiftOp::Ssra, 32) => _mm_sra_epi32(source, counts),
        (VecShiftOp::Sshr | VecShiftOp::Ssra, 64) => {
            // Replicate the sign of each high word over its 64-bit lane.
            let sign = _mm_srai_epi32::<31>(_mm_shuffle_epi32::<0xf5>(source));
            let zeros = _mm_cvtsi32_si128(i32::from(64 - shift.min(64)));
            let high_bits = _mm_sll_epi64(sign, zeros);
            _mm_or_si128(_mm_srl_epi64(source, counts), high_bits)
        }
        _ => return None,
    };
    let result = if matches!(op, VecShiftOp::Ssra | VecShiftOp::Usra) {
        let accumulator = pack(d);
        match bits {
            8 => _mm_add_epi8(result, accumulator),
            16 => _mm_add_epi16(result, accumulator),
            32 => _mm_add_epi32(result, accumulator),
            64 => _mm_add_epi64(result, accumulator),
            _ => unreachable!(),
        }
    } else {
        result
    };
    // SAFETY: same size and bit representation as the inputs.
    let result = unsafe { core::mem::transmute::<__m128i, u128>(result) };
    Some(if q { result } else { u128::from(result as u64) })
}

/// Shift by immediate on `bits`-wide lanes.
#[allow(clippy::too_many_arguments)]
pub fn vec_shift(
    cpu: &mut Cpu,
    op: VecShiftOp,
    bits: u8,
    q: bool,
    scalar: bool,
    rd: u8,
    rn: u8,
    shift: u8,
) {
    let (n, d) = (cpu.vectors[rn as usize], cpu.vectors[rd as usize]);
    #[cfg(target_arch = "x86_64")]
    if !scalar {
        // SAFETY: SSE2 is part of baseline x86-64.
        if let Some(result) = unsafe { vector_shift_sse2(op, bits, n, d, shift, q) } {
            cpu.vectors[rd as usize] = result;
            return;
        }
    }
    let bits = u32::from(bits);
    let shift = i64::from(shift);
    if op == VecShiftOp::Shrn {
        // Source lanes are `bits` wide; results are bits/2 wide and fill the
        // lower (Q=0) or upper (Q=1) half of Vd.
        let half = bits / 2;
        let mut result = if q { d & u128::from(u64::MAX) } else { 0 };
        for lane in 0..(64 / bits * 2).min(128 / bits) {
            let value = get_lane(n, bits, lane) >> shift;
            let position = if q { lane + 64 / half } else { lane };
            set_lane(&mut result, half, position, value);
        }
        cpu.vectors[rd as usize] = result;
        return;
    }
    let mut saturated = false;
    let mut result = 0u128;
    for lane in 0..lane_count(bits, q, scalar) {
        let a = get_lane(n, bits, lane);
        let value = match op {
            VecShiftOp::Shl => shift_lane(a, bits, shift, false),
            VecShiftOp::Sshr => shift_lane(a, bits, -shift, true),
            VecShiftOp::Ushr => shift_lane(a, bits, -shift, false),
            VecShiftOp::Ssra => {
                get_lane(d, bits, lane).wrapping_add(shift_lane(a, bits, -shift, true))
            }
            VecShiftOp::Usra => {
                get_lane(d, bits, lane).wrapping_add(shift_lane(a, bits, -shift, false))
            }
            VecShiftOp::Shrn => unreachable!(),
            VecShiftOp::Srshr | VecShiftOp::Srsra => {
                let shifted = rounding_shift(i128::from(sign_extend_lane(a, bits)), shift) as u64;
                let base = if op == VecShiftOp::Srsra {
                    get_lane(d, bits, lane)
                } else {
                    0
                };
                base.wrapping_add(shifted)
            }
            VecShiftOp::Urshr | VecShiftOp::Ursra => {
                let shifted = rounding_shift(i128::from(a), shift) as u64;
                let base = if op == VecShiftOp::Ursra {
                    get_lane(d, bits, lane)
                } else {
                    0
                };
                base.wrapping_add(shifted)
            }
            VecShiftOp::Sqshl => saturate_signed(
                i128::from(sign_extend_lane(a, bits)) << shift,
                bits,
                &mut saturated,
            ),
            VecShiftOp::Uqshl => saturate_unsigned(i128::from(a) << shift, bits, &mut saturated),
            VecShiftOp::Sqshlu => saturate_unsigned(
                i128::from(sign_extend_lane(a, bits)) << shift,
                bits,
                &mut saturated,
            ),
        };
        set_lane(&mut result, bits, lane, value);
    }
    if saturated {
        cpu.fpsr |= FPSR_QC;
    }
    cpu.vectors[rd as usize] = finish_vector(result, bits, q, scalar);
}

/// SSHLL/USHLL (and SXTL/UXTL): widen the lower (`upper` false) or upper half
/// of Vn's `bits`-wide lanes to 2*bits and shift left.
pub fn vec_shift_long(
    cpu: &mut Cpu,
    signed: bool,
    bits: u8,
    upper: bool,
    rd: u8,
    rn: u8,
    shift: u8,
) {
    let n = cpu.vectors[rn as usize];
    let source = if upper { (n >> 64) as u64 } else { n as u64 };
    let mut result = [0; 16];
    // Each lane width gives the compiler a fixed number of narrow loads
    // and wide stores, with no variable masks on the packed result.
    macro_rules! widen {
        ($narrow:ty, $signed:ty, $wide:ty, $size:literal) => {{
            let (lanes, _) = result.as_chunks_mut::<{ $size * 2 }>();
            for (index, dest) in lanes.iter_mut().enumerate() {
                let word = (source >> (index * $size * 8)) as $narrow;
                let word = if signed {
                    (word as $signed) as $wide
                } else {
                    <$wide>::from(word)
                };
                *dest = (word << shift).to_le_bytes();
            }
        }};
    }
    match bits {
        8 => widen!(u8, i8, u16, 1),
        16 => widen!(u16, i16, u32, 2),
        32 => widen!(u32, i32, u64, 4),
        _ => unreachable!("widening shift lane size {bits}"),
    }
    cpu.vectors[rd as usize] = u128::from_le_bytes(result);
}

/// Widening three-operand operations on the lower or upper half (the "2"
/// forms) of `bits`-wide lanes.
#[allow(clippy::too_many_arguments)]
pub fn vec_long(
    cpu: &mut Cpu,
    op: VecLongOp,
    signed: bool,
    bits: u8,
    upper: bool,
    rd: u8,
    rn: u8,
    rm: u8,
) {
    let (n, m) = (cpu.vectors[rn as usize], cpu.vectors[rm as usize]);
    if op == VecLongOp::Addw && bits == 16 {
        // ADDW2 selects the upper half only for the narrow operand.
        let half = if upper { (m >> 64) as u64 } else { m as u64 };
        let narrow = half.to_le_bytes();
        let mut wide = n.to_le_bytes();
        for (a, b) in wide
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(narrow.as_chunks::<2>().0)
        {
            let addend = if signed {
                i32::from(i16::from_le_bytes(*b)) as u32
            } else {
                u32::from(u16::from_le_bytes(*b))
            };
            *a = u32::from_le_bytes(*a).wrapping_add(addend).to_le_bytes();
        }
        cpu.vectors[rd as usize] = u128::from_le_bytes(wide);
        return;
    }
    let bits = u32::from(bits);
    vec_long_values(cpu, op, signed, bits, upper, rd, n, |lane| {
        get_lane(m, bits, lane)
    });
}

/// Widening operation by element (SMULL/UMULL/SMLAL/UMLAL/SMLSL/UMLSL).
#[allow(clippy::too_many_arguments)]
pub fn vec_long_element(
    cpu: &mut Cpu,
    op: VecLongOp,
    signed: bool,
    bits: u8,
    upper: bool,
    rd: u8,
    rn: u8,
    rm: u8,
    index: u8,
) {
    let bits = u32::from(bits);
    let n = cpu.vectors[rn as usize];
    let element = get_lane(cpu.vectors[rm as usize], bits, u32::from(index));
    vec_long_values(cpu, op, signed, bits, upper, rd, n, |_| element);
}

#[allow(clippy::too_many_arguments)]
fn vec_long_values(
    cpu: &mut Cpu,
    op: VecLongOp,
    signed: bool,
    bits: u32,
    upper: bool,
    rd: u8,
    n: u128,
    operand: impl Fn(u32) -> u64,
) {
    let d = cpu.vectors[rd as usize];
    let wide = bits * 2;
    let count = 64 / bits;
    let extend = |value: u64| {
        if signed {
            sign_extend_lane(value, bits) as u64
        } else {
            value
        }
    };
    let mut result = 0u128;
    for lane in 0..count {
        let source = lane + if upper { count } else { 0 };
        let a = if matches!(op, VecLongOp::Addw | VecLongOp::Subw) {
            get_lane(n, wide, lane)
        } else {
            extend(get_lane(n, bits, source))
        };
        let b = extend(operand(source));
        let acc = get_lane(d, wide, lane);
        // Both operands are extended to 64 bits, so the difference is exact.
        let abs_diff = if signed {
            (a as i64).abs_diff(b as i64)
        } else {
            a.abs_diff(b)
        };
        let value = match op {
            VecLongOp::Abal => acc.wrapping_add(abs_diff),
            VecLongOp::Abdl => abs_diff,
            VecLongOp::Mlal => acc.wrapping_add(a.wrapping_mul(b)),
            VecLongOp::Mlsl => acc.wrapping_sub(a.wrapping_mul(b)),
            VecLongOp::Mull => a.wrapping_mul(b),
            VecLongOp::Addl | VecLongOp::Addw => a.wrapping_add(b),
            VecLongOp::Subl | VecLongOp::Subw => a.wrapping_sub(b),
        };
        set_lane(&mut result, wide, lane, value);
    }
    cpu.vectors[rd as usize] = result;
}

/// SDOT/UDOT (vector): each 32-bit lane of Vd gains the sum of the four
/// products of the corresponding bytes of Vn and Vm.
pub fn vec_dot(cpu: &mut Cpu, signed: bool, q: bool, rd: u8, rn: u8, rm: u8) {
    let (n, m, d) = (
        cpu.vectors[rn as usize],
        cpu.vectors[rm as usize],
        cpu.vectors[rd as usize],
    );
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SSE2 is part of the x86-64 target baseline.
    let result = unsafe { vec_dot_sse2(n, m, d, signed, q) };
    #[cfg(not(target_arch = "x86_64"))]
    let result = vec_dot_scalar(n, m, d, signed, q);
    cpu.vectors[rd as usize] = result;
}

#[cfg(any(test, not(target_arch = "x86_64")))]
fn vec_dot_scalar(n: u128, m: u128, d: u128, signed: bool, q: bool) -> u128 {
    let byte = |v: u128, i: u32| -> i64 {
        let b = (v >> (8 * i)) as u8;
        if signed {
            i64::from(b as i8)
        } else {
            i64::from(b)
        }
    };
    let mut result = 0u128;
    for lane in 0..lane_count(32, q, false) {
        let sum: i64 = (0..4)
            .map(|k| byte(n, lane * 4 + k) * byte(m, lane * 4 + k))
            .sum();
        let value = (get_lane(d, 32, lane) as u32).wrapping_add(sum as u32);
        set_lane(&mut result, 32, lane, u64::from(value));
    }
    finish_vector(result, 32, q, false)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn vec_dot_sse2(n: u128, m: u128, d: u128, signed: bool, q: bool) -> u128 {
    use core::arch::x86_64::*;
    // SAFETY: packed integers and u128 admit the same bit patterns.
    let packed = |value| unsafe { core::mem::transmute::<u128, __m128i>(value) };
    let (n, m, d) = (packed(n), packed(m), packed(d));
    let zero = _mm_setzero_si128();
    let (n_high, m_high) = if signed {
        (_mm_cmpgt_epi8(zero, n), _mm_cmpgt_epi8(zero, m))
    } else {
        (zero, zero)
    };
    // Widen bytes before multiplying, so even a pair of 255 * 255
    // products fits without saturation. MADD returns one i32 per pair.
    let lo = _mm_madd_epi16(_mm_unpacklo_epi8(n, n_high), _mm_unpacklo_epi8(m, m_high));
    let hi = if q {
        _mm_madd_epi16(_mm_unpackhi_epi8(n, n_high), _mm_unpackhi_epi8(m, m_high))
    } else {
        zero
    };
    // The shuffles only move bits. Adding adjacent pairs produces each
    // four-byte dot product, then the guest's wrapping accumulation.
    let lo = _mm_castsi128_ps(lo);
    let hi = _mm_castsi128_ps(hi);
    let even = _mm_castps_si128(_mm_shuffle_ps::<0x88>(lo, hi));
    let odd = _mm_castps_si128(_mm_shuffle_ps::<0xdd>(lo, hi));
    let result = _mm_add_epi32(_mm_add_epi32(even, odd), d);
    // SAFETY: same size and bit representation as the inputs.
    let result = unsafe { core::mem::transmute::<__m128i, u128>(result) };
    if q { result } else { u128::from(result as u64) }
}

/// SADDLP/UADDLP (and SADALP/UADALP with `accumulate`): add adjacent pairs of
/// `bits`-wide lanes into 2*bits-wide lanes.
pub fn vec_pairwise_long(
    cpu: &mut Cpu,
    signed: bool,
    accumulate: bool,
    bits: u8,
    q: bool,
    rd: u8,
    rn: u8,
) {
    let bits = u32::from(bits);
    let (n, d) = (cpu.vectors[rn as usize], cpu.vectors[rd as usize]);
    let wide = bits * 2;
    let pairs = lane_count(bits, q, false) / 2;
    let extend = |value: u64| {
        if signed {
            sign_extend_lane(value, bits) as u64
        } else {
            value
        }
    };
    let mut result = 0u128;
    for pair in 0..pairs {
        let sum = extend(get_lane(n, bits, pair * 2)).wrapping_add(extend(get_lane(
            n,
            bits,
            pair * 2 + 1,
        )));
        let value = if accumulate {
            get_lane(d, wide, pair).wrapping_add(sum)
        } else {
            sum
        };
        set_lane(&mut result, wide, pair, value);
    }
    cpu.vectors[rd as usize] = finish_vector(result, wide, q, false);
}

/// Narrow `bits`-wide source lanes to bits/2 after an optional (rounding)
/// right shift. Vector results fill the lower half of Vd (upper zeroed) or,
/// for the "2" forms (`upper`), the upper half keeping the lower; a scalar
/// result is one element with the rest of Vd zeroed.
#[allow(clippy::too_many_arguments)]
pub fn vec_narrow(
    cpu: &mut Cpu,
    op: VecNarrowOp,
    round: bool,
    bits: u8,
    upper: bool,
    scalar: bool,
    rd: u8,
    rn: u8,
    shift: u8,
) {
    let bits = u32::from(bits);
    let half = bits / 2;
    let (n, d) = (cpu.vectors[rn as usize], cpu.vectors[rd as usize]);
    let shift = i64::from(shift);
    let count = if scalar { 1 } else { 64 / half };
    let mut saturated = false;
    let mut result = if upper && !scalar {
        d & u128::from(u64::MAX)
    } else {
        0
    };
    for lane in 0..count {
        let a = get_lane(n, bits, lane);
        let wide = if matches!(op, VecNarrowOp::Unsigned) {
            i128::from(a)
        } else {
            i128::from(sign_extend_lane(a, bits))
        };
        let shifted = if shift == 0 {
            wide
        } else if round {
            rounding_shift(wide, shift)
        } else {
            wide >> shift
        };
        let value = match op {
            VecNarrowOp::Truncate => shifted as u64,
            VecNarrowOp::Signed => saturate_signed(shifted, half, &mut saturated),
            VecNarrowOp::Unsigned | VecNarrowOp::SignedToUnsigned => {
                saturate_unsigned(shifted, half, &mut saturated)
            }
        };
        let position = if upper && !scalar { lane + count } else { lane };
        set_lane(&mut result, half, position, value);
    }
    if saturated {
        cpu.fpsr |= FPSR_QC;
    }
    cpu.vectors[rd as usize] = result;
}

/// TBL/TBX: byte lookup in the `regs` consecutive registers from Vn (wrapping
/// at V31). Out-of-range indices give zero (TBL) or keep Vd's byte (TBX).
pub fn vec_table(cpu: &mut Cpu, q: bool, extend: bool, rd: u8, rn: u8, regs: u8, rm: u8) {
    #[cfg(target_arch = "x86_64")]
    if regs <= 4 && std::is_x86_feature_detected!("ssse3") {
        let indices = cpu.vectors[rm as usize];
        let keep = extend.then(|| cpu.vectors[rd as usize]);
        // SAFETY: the host supports the byte shuffle, and `regs` is bounded
        // by the four table registers the instruction can name.
        let result = unsafe { vec_table_ssse3(&cpu.vectors, rn, regs, indices, keep) };
        cpu.vectors[rd as usize] = if q { result } else { u128::from(result as u64) };
        return;
    }
    let mut table = [0u8; 64];
    for r in 0..usize::from(regs) {
        let bytes = cpu.vectors[(usize::from(rn) + r) % 32].to_le_bytes();
        table[r * 16..r * 16 + 16].copy_from_slice(&bytes);
    }
    let limit = usize::from(regs) * 16;
    let indices = cpu.vectors[rm as usize].to_le_bytes();
    let mut result = cpu.vectors[rd as usize].to_le_bytes();
    let count = if q { 16 } else { 8 };
    for lane in 0..count {
        let index = usize::from(indices[lane]);
        if index < limit {
            result[lane] = table[index];
        } else if !extend {
            result[lane] = 0;
        }
    }
    let value = u128::from_le_bytes(result);
    cpu.vectors[rd as usize] = if q {
        value
    } else {
        value & u128::from(u64::MAX)
    };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn vec_table_ssse3(
    vectors: &[u128; 32],
    first: u8,
    regs: u8,
    indices: u128,
    keep: Option<u128>,
) -> u128 {
    use core::arch::x86_64::*;
    // SAFETY: every bit pattern is valid, and the byte order matches Vn.
    let packed = |value| unsafe { core::mem::transmute::<u128, __m128i>(value) };
    let indices = packed(indices);
    let groups = _mm_and_si128(indices, _mm_set1_epi8(-16));
    let mut result = _mm_setzero_si128();
    for table in 0..regs {
        let register = (usize::from(first) + usize::from(table)) % vectors.len();
        // PSHUFB selects by the low four bits. The high nibble selects
        // which of the guest's table registers supplies each result byte.
        let selected = _mm_cmpeq_epi8(groups, _mm_set1_epi8((table * 16) as i8));
        let bytes = _mm_shuffle_epi8(packed(vectors[register]), indices);
        result = _mm_or_si128(result, _mm_and_si128(selected, bytes));
    }
    if let Some(keep) = keep {
        let limit = _mm_set1_epi8((regs * 16) as i8);
        let outside = _mm_cmpeq_epi8(_mm_max_epu8(indices, limit), indices);
        result = _mm_or_si128(result, _mm_and_si128(outside, packed(keep)));
    }
    // SAFETY: every pattern is valid as u128 in the same byte order.
    unsafe { core::mem::transmute::<__m128i, u128>(result) }
}

const fn precision_format(precision: FpPrecision) -> Format {
    {
        match precision {
            FpPrecision::H => Format {
                bits: 16,
                exponent_bits: 5,
            },
            FpPrecision::S => Format::of(FpSize::S),
            FpPrecision::D => Format::of(FpSize::D),
        }
    }
}

/// Exact value of a finite H, S or D encoding.
fn precision_to_f64(precision: FpPrecision, value: u64) -> f64 {
    match precision {
        FpPrecision::S => f64::from(f32::from_bits(value as u32)),
        FpPrecision::D => f64::from_bits(value),
        FpPrecision::H => {
            let magnitude = {
                let exponent = ((value >> 10) & 31) as i32;
                let fraction = (value & 0x3ff) as f64;
                if exponent == 0 {
                    fraction * 2f64.powi(-24)
                } else if exponent == 31 {
                    f64::INFINITY
                } else {
                    (1024.0 + fraction) * 2f64.powi(exponent - 25)
                }
            };
            if value & 0x8000 != 0 {
                -magnitude
            } else {
                magnitude
            }
        }
    }
}

/// IEEE half-precision encoding of `value`, rounded to nearest even.
fn f64_to_half(value: f64) -> u64 {
    let sign = if value.is_sign_negative() { 0x8000 } else { 0 };
    let magnitude = value.abs();
    if magnitude.is_infinite() {
        return sign | 0x7c00;
    }
    if magnitude < 2f64.powi(-14) {
        // Subnormal (or zero): units of 2^-24; 1024 becomes the minimum normal.
        return sign | (magnitude * 2f64.powi(24)).round_ties_even() as u64;
    }
    let mut exponent = ((magnitude.to_bits() >> 52) & 0x7ff) as i32 - 1023;
    let mantissa = magnitude / 2f64.powi(exponent);
    let mut fraction = ((mantissa - 1.0) * 1024.0).round_ties_even() as u64;
    if fraction == 1024 {
        fraction = 0;
        exponent += 1;
    }
    if exponent > 15 {
        return sign | 0x7c00;
    }
    sign | (((exponent + 15) as u64) << 10) | fraction
}

/// FPConvert between any two of H, S and D (IEEE half precision only).
fn convert_precision(
    cpu: &mut Cpu,
    mode: Mode,
    value: u64,
    from: FpPrecision,
    to: FpPrecision,
) -> u64 {
    let source = precision_format(from);
    let target = precision_format(to);
    let mut value = value;
    // FZ flushes single/double inputs and outputs; half precision uses FZ16,
    // which is required to be clear.
    if mode.fz && from != FpPrecision::H && source.is_denormal(value) {
        cpu.fpsr |= FPSR_IDC;
        value &= source.sign_bit();
    }
    let negative = value & source.sign_bit() != 0;
    let sign = if negative { target.sign_bit() } else { 0 };
    if source.is_nan(value) {
        if source.is_signaling(value) {
            cpu.fpsr |= FPSR_IOC;
        }
        if mode.dn {
            return target.default_nan();
        }
        let payload = value & source.fraction_mask();
        let shifted = if target.fraction_bits() > source.fraction_bits() {
            payload << (target.fraction_bits() - source.fraction_bits())
        } else {
            payload >> (source.fraction_bits() - target.fraction_bits())
        };
        return sign | target.exponent_mask() | target.quiet_bit() | shifted;
    }
    let exact = precision_to_f64(from, value);
    let converted = match to {
        FpPrecision::H => f64_to_half(exact),
        FpPrecision::S => u64::from((exact as f32).to_bits()),
        FpPrecision::D => exact.to_bits(),
    };
    if is_infinity(target, converted) && !is_infinity(source, value) {
        cpu.fpsr |= FPSR_OFC | FPSR_IXC;
    }
    if mode.fz && to != FpPrecision::H && target.is_denormal(converted) {
        cpu.fpsr |= FPSR_UFC;
        return converted & target.sign_bit();
    }
    converted
}

fn half_mode(cpu: &Cpu) -> Result<Mode, Trap> {
    if cpu.fpcr & FPCR_AHP != 0 {
        return Err(Trap::InvalidState {
            message: format!(
                "FPCR.AHP alternative half precision is not implemented at {:#x}",
                cpu.pc
            ),
        });
    }
    mode(cpu)
}

/// Scalar FCVT where one side is half precision.
pub fn fp_convert_precision(
    cpu: &mut Cpu,
    rd: u8,
    rn: u8,
    from: FpPrecision,
    to: FpPrecision,
) -> Result<(), Trap> {
    let mode = half_mode(cpu)?;
    let source_bits = precision_format(from).bits;
    let value = (cpu.vectors[rn as usize] as u64) & lane_mask(source_bits);
    let result = convert_precision(cpu, mode, value, from, to);
    cpu.vectors[rd as usize] = u128::from(result);
    Ok(())
}

/// FCVTL/FCVTL2 (`narrow` false: widen the lower or upper half of Vn) and
/// FCVTN/FCVTN2 (`narrow` true: write the lower or upper half of Vd).
pub fn vec_fp_convert(
    cpu: &mut Cpu,
    from: FpPrecision,
    to: FpPrecision,
    upper: bool,
    rd: u8,
    rn: u8,
) -> Result<(), Trap> {
    let mode = half_mode(cpu)?;
    let (source_bits, target_bits) = (precision_format(from).bits, precision_format(to).bits);
    let (n, d) = (cpu.vectors[rn as usize], cpu.vectors[rd as usize]);
    let narrow = target_bits < source_bits;
    let count = 64 / source_bits.min(target_bits);
    let mut result = if narrow && upper {
        d & u128::from(u64::MAX)
    } else {
        0
    };
    for lane in 0..count {
        let source_lane = if !narrow && upper { lane + count } else { lane };
        let target_lane = if narrow && upper { lane + count } else { lane };
        let value = convert_precision(cpu, mode, get_lane(n, source_bits, source_lane), from, to);
        set_lane(&mut result, target_bits, target_lane, value);
    }
    cpu.vectors[rd as usize] = result;
    Ok(())
}

/// PMULL/PMULL2: carry-less multiply of the lower or upper 8-bit (into
/// 16-bit) or 64-bit (into 128-bit) elements.
pub fn vec_poly_mul_long(cpu: &mut Cpu, bits: u8, upper: bool, rd: u8, rn: u8, rm: u8) {
    let bits = u32::from(bits);
    let (n, m) = (cpu.vectors[rn as usize], cpu.vectors[rm as usize]);
    let count = 64 / bits;
    let mut result = 0u128;
    for lane in 0..count {
        let source = lane + if upper { count } else { 0 };
        let (a, b) = (
            u128::from(get_lane(n, bits, source)),
            u128::from(get_lane(m, bits, source)),
        );
        let mut product = 0u128;
        for bit in 0..bits {
            if b >> bit & 1 != 0 {
                product ^= a << bit;
            }
        }
        let wide = bits * 2;
        let shift = lane * wide;
        let lane_mask = if wide == 128 {
            u128::MAX
        } else {
            (1u128 << wide) - 1
        };
        result |= (product & lane_mask) << shift;
    }
    cpu.vectors[rd as usize] = result;
}

const fn gf_mul(mut a: u8, mut b: u8) -> u8 {
    let mut product = 0u8;
    while b != 0 {
        if b & 1 != 0 {
            product ^= a;
        }
        let carry = a & 0x80 != 0;
        a <<= 1;
        if carry {
            a ^= 0x1b;
        }
        b >>= 1;
    }
    product
}

/// The AES S-box and its inverse, derived from the GF(2^8) inverse and the
/// FIPS-197 affine transform.
const AES_SBOXES: ([u8; 256], [u8; 256]) = {
    let mut forward = [0u8; 256];
    let mut inverse = [0u8; 256];
    let mut x = 0usize;
    while x < 256 {
        // x^254 is the multiplicative inverse (0 maps to 0).
        let mut power = 1u8;
        let mut index = 0;
        while index < 254 {
            power = gf_mul(power, x as u8);
            index += 1;
        }
        let b = if x == 0 { 0 } else { power };
        let value =
            b ^ b.rotate_left(1) ^ b.rotate_left(2) ^ b.rotate_left(3) ^ b.rotate_left(4) ^ 0x63;
        forward[x] = value;
        inverse[value as usize] = x as u8;
        x += 1;
    }
    (forward, inverse)
};

fn mix_columns(state: [u8; 16], inverse: bool) -> [u8; 16] {
    let coefficients: [u8; 4] = if inverse {
        [14, 11, 13, 9]
    } else {
        [2, 3, 1, 1]
    };
    let mut out = [0u8; 16];
    for column in 0..4 {
        for row in 0..4 {
            let mut value = 0;
            for k in 0..4 {
                value ^= gf_mul(coefficients[(k + 4 - row) % 4], state[column * 4 + k]);
            }
            out[column * 4 + row] = value;
        }
    }
    out
}

fn sha_choose(x: u32, y: u32, z: u32) -> u32 {
    ((y ^ z) & x) ^ z
}

fn sha_majority(x: u32, y: u32, z: u32) -> u32 {
    (x & y) | ((x | y) & z)
}

fn lanes_u32(value: u128) -> [u32; 4] {
    std::array::from_fn(|i| (value >> (32 * i)) as u32)
}

fn from_lanes_u32(lanes: [u32; 4]) -> u128 {
    lanes
        .iter()
        .enumerate()
        .fold(0, |acc, (i, &lane)| acc | (u128::from(lane) << (32 * i)))
}

/// SHA256hash from the Arm pseudocode; `part1` returns X (SHA256H), otherwise
/// Y (SHA256H2).
fn sha256_hash(x: u128, y: u128, w: u128, part1: bool) -> u128 {
    let (mut x, mut y, w) = (lanes_u32(x), lanes_u32(y), lanes_u32(w));
    for word in w {
        let choose = sha_choose(y[0], y[1], y[2]);
        let majority = sha_majority(x[0], x[1], x[2]);
        let sigma1 = y[0].rotate_right(6) ^ y[0].rotate_right(11) ^ y[0].rotate_right(25);
        let sigma0 = x[0].rotate_right(2) ^ x[0].rotate_right(13) ^ x[0].rotate_right(22);
        let t = y[3]
            .wrapping_add(sigma1)
            .wrapping_add(choose)
            .wrapping_add(word);
        x[3] = t.wrapping_add(x[3]);
        y[3] = t.wrapping_add(sigma0).wrapping_add(majority);
        // <Y, X> = ROL(Y : X, 32)
        let (x3, y3) = (x[3], y[3]);
        x = [y3, x[0], x[1], x[2]];
        y = [x3, y[0], y[1], y[2]];
    }
    from_lanes_u32(if part1 { x } else { y })
}

/// AES, SHA-1 and SHA-256 instructions (FEAT_AES, FEAT_SHA1, FEAT_SHA256).
pub fn crypto(cpu: &mut Cpu, op: CryptoOp, rd: u8, rn: u8, rm: u8) {
    let (d, n, m) = (
        cpu.vectors[rd as usize],
        cpu.vectors[rn as usize],
        cpu.vectors[rm as usize],
    );
    let (sbox, inverse_sbox) = (&AES_SBOXES.0, &AES_SBOXES.1);
    let result = match op {
        CryptoOp::Aese | CryptoOp::Aesd => {
            let state = (d ^ n).to_le_bytes();
            let mut out = [0u8; 16];
            for column in 0..4 {
                for row in 0..4 {
                    if op == CryptoOp::Aese {
                        // ShiftRows, then SubBytes.
                        out[row + 4 * column] =
                            sbox[state[row + 4 * ((column + row) % 4)] as usize];
                    } else {
                        // InvShiftRows, then InvSubBytes.
                        out[row + 4 * ((column + row) % 4)] =
                            inverse_sbox[state[row + 4 * column] as usize];
                    }
                }
            }
            u128::from_le_bytes(out)
        }
        CryptoOp::Aesmc | CryptoOp::Aesimc => {
            u128::from_le_bytes(mix_columns(n.to_le_bytes(), op == CryptoOp::Aesimc))
        }
        CryptoOp::Sha1c | CryptoOp::Sha1p | CryptoOp::Sha1m => {
            let mut x = lanes_u32(d);
            let mut y = n as u32;
            let w = lanes_u32(m);
            for word in w {
                let t = match op {
                    CryptoOp::Sha1c => sha_choose(x[1], x[2], x[3]),
                    CryptoOp::Sha1p => x[1] ^ x[2] ^ x[3],
                    _ => sha_majority(x[1], x[2], x[3]),
                };
                y = y
                    .wrapping_add(x[0].rotate_left(5))
                    .wrapping_add(t)
                    .wrapping_add(word);
                x[1] = x[1].rotate_left(30);
                // <Y, X> = ROL(Y : X, 32)
                let top = x[3];
                x = [y, x[0], x[1], x[2]];
                y = top;
            }
            from_lanes_u32(x)
        }
        CryptoOp::Sha1h => u128::from((n as u32).rotate_left(30)),
        CryptoOp::Sha1su0 => ((n << 64) | (d >> 64)) ^ d ^ m,
        CryptoOp::Sha1su1 => {
            let t = lanes_u32(d ^ (n >> 32));
            from_lanes_u32([
                t[0].rotate_left(1),
                t[1].rotate_left(1),
                t[2].rotate_left(1),
                t[3].rotate_left(1) ^ t[0].rotate_left(2),
            ])
        }
        CryptoOp::Sha256h => sha256_hash(d, n, m, true),
        CryptoOp::Sha256h2 => sha256_hash(n, d, m, false),
        CryptoOp::Sha256su0 => {
            let operand1 = lanes_u32(d);
            let t = lanes_u32((n << 96) | (d >> 32));
            from_lanes_u32(std::array::from_fn(|e| {
                let element = t[e];
                (element.rotate_right(7) ^ element.rotate_right(18) ^ (element >> 3))
                    .wrapping_add(operand1[e])
            }))
        }
        CryptoOp::Sha256su1 => {
            let operand1 = lanes_u32(d);
            let t0 = lanes_u32((m << 96) | (n >> 32));
            let sigma = |element: u32| {
                element.rotate_right(17) ^ element.rotate_right(19) ^ (element >> 10)
            };
            let mut result = [0u32; 4];
            let t1 = lanes_u32(m >> 64);
            for e in 0..2 {
                result[e] = sigma(t1[e]).wrapping_add(operand1[e]).wrapping_add(t0[e]);
            }
            for e in 2..4 {
                result[e] = sigma(result[e - 2])
                    .wrapping_add(operand1[e])
                    .wrapping_add(t0[e]);
            }
            from_lanes_u32(result)
        }
    };
    cpu.vectors[rd as usize] = result;
}

pub fn vec_permute(cpu: &mut Cpu, op: VecPermuteOp, bits: u8, q: bool, rd: u8, rn: u8, rm: u8) {
    let bits = u32::from(bits);
    let (n, m) = (cpu.vectors[rn as usize], cpu.vectors[rm as usize]);
    let count = lane_count(bits, q, false);
    let half = count / 2;
    let mut result = 0u128;
    for lane in 0..count {
        let value = match op {
            VecPermuteOp::Uzp1 | VecPermuteOp::Uzp2 => {
                let odd = u32::from(op == VecPermuteOp::Uzp2);
                let source = lane * 2 + odd;
                if source < count {
                    get_lane(n, bits, source)
                } else {
                    get_lane(m, bits, source - count)
                }
            }
            VecPermuteOp::Trn1 | VecPermuteOp::Trn2 => {
                let odd = u32::from(op == VecPermuteOp::Trn2);
                let base = (lane & !1) + odd;
                if lane % 2 == 0 {
                    get_lane(n, bits, base)
                } else {
                    get_lane(m, bits, base)
                }
            }
            VecPermuteOp::Zip1 | VecPermuteOp::Zip2 => {
                let base = if op == VecPermuteOp::Zip2 { half } else { 0 };
                let source = base + lane / 2;
                if lane % 2 == 0 {
                    get_lane(n, bits, source)
                } else {
                    get_lane(m, bits, source)
                }
            }
        };
        set_lane(&mut result, bits, lane, value);
    }
    cpu.vectors[rd as usize] = finish_vector(result, bits, q, false);
}

/// EXT: bytes `index`.. of the concatenation Vm:Vn (Vn in the low part).
pub fn vec_ext(cpu: &mut Cpu, q: bool, rd: u8, rn: u8, rm: u8, index: u8) {
    let n = cpu.vectors[rn as usize];
    let m = cpu.vectors[rm as usize];
    assert!(index <= 16);
    let shift = u32::from(index) * 8;
    cpu.vectors[rd as usize] = if q {
        n.unbounded_shr(shift) | m.unbounded_shl(128 - shift)
    } else {
        let window = if shift < 64 {
            (u128::from(n as u64) | (m << 64)) >> shift
        } else {
            m >> (shift - 64)
        };
        u128::from(window as u64)
    };
}

/// LD1-LD4/ST1-ST4 (multiple structures). `structure` is the interleave
/// (1 for LD1 of `registers` consecutive registers). Returns the bytes moved.
#[allow(clippy::too_many_arguments)]
pub fn transfer_multiple(
    cpu: &mut Cpu,
    memory: &mut GuestView,
    address: u64,
    rt: u8,
    registers: u8,
    structure: u8,
    bits: u8,
    q: bool,
    load: bool,
) -> Result<u64, Trap> {
    let per_register = if q { 16 } else { 8 };
    let total = usize::from(registers) * per_register;
    let register = |r: usize| (usize::from(rt) + r) % 32;
    // Validate the entire transfer before updating the first destination.
    let mut bytes = [0u8; 64];
    let buffer = &mut bytes[..total];
    if load {
        memory.read(address, buffer)?;
    }
    if structure == 1 {
        // LD1/ST1 have consecutive registers regardless of lane width.
        for (r, chunk) in buffer.chunks_exact_mut(per_register).enumerate() {
            let value = &mut cpu.vectors[register(r)];
            if load {
                let mut raw = [0; 16];
                raw[..per_register].copy_from_slice(chunk);
                *value = u128::from_le_bytes(raw);
            } else {
                chunk.copy_from_slice(&value.to_le_bytes()[..per_register]);
            }
        }
    } else {
        // LD2–LD4/ST2–ST4 move one element per register in each group.
        let stride = usize::from(structure);
        debug_assert_eq!(stride, usize::from(registers));
        for r in 0..stride {
            let value = &mut cpu.vectors[register(r)];
            let mut raw = if load { [0; 16] } else { value.to_le_bytes() };
            match bits {
                8 => transfer_column::<1>(&mut raw, buffer, r, stride, load),
                16 => transfer_column::<2>(&mut raw, buffer, r, stride, load),
                32 => transfer_column::<4>(&mut raw, buffer, r, stride, load),
                64 => transfer_column::<8>(&mut raw, buffer, r, stride, load),
                _ => unreachable!("invalid structure lane size {bits}"),
            }
            if load {
                *value = u128::from_le_bytes(raw);
            }
        }
    }
    if !load {
        memory.write(address, buffer)?;
    }
    Ok(total as u64)
}

fn transfer_column<const BYTES: usize>(
    raw: &mut [u8; 16],
    buffer: &mut [u8],
    column: usize,
    stride: usize,
    load: bool,
) {
    let lanes = raw.as_chunks_mut::<BYTES>().0;
    let groups = buffer.as_chunks_mut::<BYTES>().0.chunks_exact_mut(stride);
    for (lane, group) in lanes.iter_mut().zip(groups) {
        if load {
            *lane = group[column];
        } else {
            group[column] = *lane;
        }
    }
}

/// LD1-LD4/ST1-ST4 (single structure) to/from lane `index` of `registers`
/// consecutive registers; other lanes are preserved. Returns the bytes moved.
#[allow(clippy::too_many_arguments)]
pub fn transfer_single(
    cpu: &mut Cpu,
    memory: &mut GuestView,
    address: u64,
    rt: u8,
    registers: u8,
    bits: u8,
    index: u8,
    load: bool,
) -> Result<u64, Trap> {
    let shift = u32::from(bits) * u32::from(index);
    let registers = usize::from(registers);
    match bits {
        8 => transfer_lanes::<1>(cpu, memory, address, rt, registers, shift, load),
        16 => transfer_lanes::<2>(cpu, memory, address, rt, registers, shift, load),
        32 => transfer_lanes::<4>(cpu, memory, address, rt, registers, shift, load),
        64 => transfer_lanes::<8>(cpu, memory, address, rt, registers, shift, load),
        _ => unreachable!("invalid structure lane size {bits}"),
    }
}

fn transfer_lanes<const BYTES: usize>(
    cpu: &mut Cpu,
    memory: &mut GuestView,
    address: u64,
    rt: u8,
    registers: usize,
    shift: u32,
    load: bool,
) -> Result<u64, Trap> {
    let total = registers * BYTES;
    let register = |r: usize| (usize::from(rt) + r) % 32;
    // A lane is aligned to its width and therefore lies in one 64-bit half.
    let upper = shift & 64 != 0;
    let shift = shift & 63;
    let load_lane = |target: &mut u128, chunk: &[u8; BYTES]| {
        let mut lane_bytes = [0; 8];
        lane_bytes[..BYTES].copy_from_slice(chunk);
        let mask = (u64::MAX >> (64 - BYTES * 8)) << shift;
        let lane = u64::from_le_bytes(lane_bytes) << shift;
        let mut low = *target as u64;
        let mut high = (*target >> 64) as u64;
        let half = if upper { &mut high } else { &mut low };
        *half = (*half & !mask) | lane;
        *target = u128::from(low) | (u128::from(high) << 64);
    };
    let store_lane = |source: u128| {
        let half = if upper {
            (source >> 64) as u64
        } else {
            source as u64
        };
        (half >> shift).to_le_bytes()
    };
    if registers == 1 {
        let target = &mut cpu.vectors[register(0)];
        if load {
            let mut bytes = [0; BYTES];
            memory.read(address, &mut bytes)?;
            load_lane(target, &bytes);
        } else {
            memory.write(address, &store_lane(*target)[..BYTES])?;
        }
        return Ok(BYTES as u64);
    }
    // At most one 64-bit lane from each of four registers.
    let mut bytes = [0u8; 32];
    let buffer = &mut bytes[..total];
    if load {
        memory.read(address, buffer)?;
        for (r, chunk) in buffer.as_chunks::<BYTES>().0.iter().enumerate() {
            load_lane(&mut cpu.vectors[register(r)], chunk);
        }
    } else {
        for (r, chunk) in buffer.as_chunks_mut::<BYTES>().0.iter_mut().enumerate() {
            chunk.copy_from_slice(&store_lane(cpu.vectors[register(r)])[..BYTES]);
        }
        memory.write(address, buffer)?;
    }
    Ok(total as u64)
}

/// LD1R-LD4R: load one structure and replicate each element to all lanes.
#[allow(clippy::too_many_arguments)]
pub fn load_replicate(
    cpu: &mut Cpu,
    memory: &GuestView,
    address: u64,
    rt: u8,
    registers: u8,
    bits: u8,
    q: bool,
) -> Result<u64, Trap> {
    // Read the complete structure before updating any destination.
    let total = usize::from(registers) * usize::from(bits / 8);
    let mut bytes = [0; 32];
    let buffer = &mut bytes[..total];
    memory.read(address, buffer)?;
    let mut store = |r: usize, half: u64| {
        let half = u128::from(half);
        cpu.vectors[(usize::from(rt) + r) % 32] = if q { half | (half << 64) } else { half };
    };
    // A one in each lane copies the element without carries between lanes.
    match bits {
        8 => {
            for (r, &x) in buffer.iter().enumerate() {
                store(r, u64::from(x) * 0x0101_0101_0101_0101);
            }
        }
        16 => {
            for (r, &x) in buffer.as_chunks::<2>().0.iter().enumerate() {
                store(r, u64::from(u16::from_le_bytes(x)) * 0x0001_0001_0001_0001);
            }
        }
        32 => {
            for (r, &x) in buffer.as_chunks::<4>().0.iter().enumerate() {
                store(r, u64::from(u32::from_le_bytes(x)) * 0x0000_0001_0000_0001);
            }
        }
        64 => {
            for (r, &x) in buffer.as_chunks::<8>().0.iter().enumerate() {
                store(r, u64::from_le_bytes(x));
            }
        }
        _ => unreachable!("invalid structure lane size {bits}"),
    }
    Ok(total as u64)
}

#[cfg(test)]
mod vector_tests {
    use super::*;
    #[cfg(any(target_os = "linux", windows))]
    use echora_guest::memory::{Memory, READ, STATE_NORMAL, WRITE};

    fn lanes32(values: [u32; 4]) -> u128 {
        values
            .iter()
            .enumerate()
            .fold(0, |acc, (i, &v)| acc | (u128::from(v) << (32 * i)))
    }

    #[test]
    fn integer_shortcuts_match_lanes_with_aliases_and_wrapping() {
        let mut n = lanes32([0, u32::MAX, i32::MIN as u32, i32::MAX as u32]);
        for _ in 0..256 {
            let m = n.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
            let mut cpu = Cpu {
                fpsr: FPSR_QC,
                ..Default::default()
            };
            cpu.vectors[1] = n;
            cpu.vectors[2] = m;
            for (op, bits) in [
                (VecUnaryOp::Not, 8),
                (VecUnaryOp::CmEqZero, 32),
                (VecUnaryOp::CmGeZero, 32),
                (VecUnaryOp::CmGtZero, 32),
                (VecUnaryOp::CmLeZero, 32),
                (VecUnaryOp::CmLtZero, 32),
                (VecUnaryOp::Clz, 32),
                (VecUnaryOp::Rev64, 32),
            ] {
                for (q, scalar) in [(true, false), (false, false), (true, true)] {
                    let expected = unary_lanes(op, bits, q, scalar, n);
                    for rd in [0, 1] {
                        let mut actual = cpu.clone();
                        vec_unary(&mut actual, op, bits as u8, q, scalar, rd, 1);
                        assert_eq!(actual.vectors[rd as usize], expected);
                        assert_eq!(actual.fpsr, cpu.fpsr);
                    }
                }
            }
            for signed in [true, false] {
                for upper in [true, false] {
                    for rd in [0, 1, 2] {
                        let mut actual = cpu.clone();
                        let mut expected = cpu.clone();
                        vec_long_values(
                            &mut expected,
                            VecLongOp::Addw,
                            signed,
                            16,
                            upper,
                            rd,
                            n,
                            |lane| get_lane(m, 16, lane),
                        );
                        vec_long(&mut actual, VecLongOp::Addw, signed, 16, upper, rd, 1, 2);
                        assert_eq!(actual.vectors, expected.vectors);
                        assert_eq!(actual.fpsr, cpu.fpsr);
                    }
                }
            }
            n = m;
        }
    }

    #[test]
    fn word_comparisons_match_integer_lanes_with_aliased_registers() {
        let edges = lanes32([0, u32::MAX, i32::MIN as u32, i32::MAX as u32]);
        let mut state = edges;
        for i in 0..256 {
            let n = state;
            state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
            let m = match i {
                0 => n.rotate_left(32),
                1 => n,
                _ => state,
            };
            for op in [
                VecIntOp::Smin,
                VecIntOp::Smax,
                VecIntOp::CmEq,
                VecIntOp::CmGt,
                VecIntOp::CmGe,
            ] {
                for (q, scalar) in [(true, false), (false, false), (true, true)] {
                    for rd in [0, 1, 2] {
                        let mut expected = Cpu {
                            fpsr: if i % 2 == 0 { FPSR_QC } else { 0 },
                            ..Default::default()
                        };
                        expected.vectors[1] = n;
                        expected.vectors[2] = m;
                        let mut actual = expected.clone();
                        vec_int_values(&mut expected, op, 32, q, scalar, rd, n, |lane| {
                            get_lane(m, 32, lane)
                        });
                        vec_int(&mut actual, op, 32, q, scalar, rd, 1, 2);
                        assert_eq!(actual.vectors, expected.vectors);
                        assert_eq!(actual.fpsr, expected.fpsr);
                    }
                }
            }
        }
    }

    #[test]
    fn lanewise_float_and_integer_arithmetic() {
        let mut cpu = Cpu::default();
        cpu.vectors[1] = lanes32([1.0f32, 2.0, 3.0, 4.0].map(f32::to_bits));
        cpu.vectors[2] = lanes32([10.0f32, 20.0, 30.0, 40.0].map(f32::to_bits));
        vec_fp(&mut cpu, VecFpOp::Add, FpSize::S, true, false, 0, 1, 2).unwrap();
        assert_eq!(
            cpu.vectors[0],
            lanes32([11.0f32, 22.0, 33.0, 44.0].map(f32::to_bits))
        );
        cpu.vectors[1] = lanes32([1, 2, 3, u32::MAX]);
        cpu.vectors[2] = lanes32([5, 6, 7, 1]);
        vec_int(&mut cpu, VecIntOp::Add, 32, true, false, 0, 1, 2);
        assert_eq!(cpu.vectors[0], lanes32([6, 8, 10, 0]));
        vec_int_element(&mut cpu, VecIntOp::Mla, 32, false, false, 2, 1, 2, 2);
        assert_eq!(cpu.vectors[2], lanes32([12, 20, 0, 0]));
    }

    #[test]
    fn pairwise_float_takes_adjacent_lanes_of_n_then_m() {
        let mut cpu = Cpu::default();
        cpu.vectors[1] = lanes32([1.0f32, 2.0, 3.0, 4.0].map(f32::to_bits));
        cpu.vectors[2] = lanes32([10.0f32, 20.0, 30.0, -40.0].map(f32::to_bits));
        vec_fp_pairwise(&mut cpu, VecFpOp::Add, FpSize::S, true, false, 0, 1, 2).unwrap();
        assert_eq!(
            cpu.vectors[0],
            lanes32([3.0f32, 7.0, 30.0, -10.0].map(f32::to_bits))
        );
        vec_fp_pairwise(&mut cpu, VecFpOp::Max, FpSize::S, false, false, 0, 1, 2).unwrap();
        assert_eq!(
            cpu.vectors[0],
            lanes32([2.0f32, 20.0, 0.0, 0.0].map(f32::to_bits)) & u128::from(u64::MAX)
        );
        // Scalar form: one element from the two low lanes of Vn.
        vec_fp_pairwise(&mut cpu, VecFpOp::Add, FpSize::S, false, true, 0, 1, 0).unwrap();
        assert_eq!(cpu.vectors[0], u128::from(3.0f32.to_bits()));
    }

    #[test]
    fn fixed_point_vector_conversions_round_once_and_clear_unused_lanes() {
        let values = [1, 0x0100_0001, 0x8000_0000, u32::MAX];
        for (op, signed) in [
            (VecFpUnaryOp::FromSigned, true),
            (VecFpUnaryOp::FromUnsigned, false),
        ] {
            for fbits in 0..=u8::MAX {
                for (q, scalar) in [(true, false), (false, false), (false, true)] {
                    let mut cpu = Cpu {
                        fpcr: FPCR_FZ | FPCR_DN,
                        fpsr: FPSR_IXC,
                        ..Cpu::default()
                    };
                    cpu.vectors[1] = lanes32(values);
                    vec_fp_unary(&mut cpu, op, FpSize::S, q, scalar, 1, 1, fbits).unwrap();
                    let expected = lanes32(values.map(|lane| {
                        integer_to_fp_lane(u64::from(lane), FpSize::S, signed, fbits) as u32
                    }));
                    assert_eq!(cpu.vectors[1], finish_vector(expected, 32, q, scalar));
                    assert_eq!(cpu.fpsr, FPSR_IXC);
                }
            }
        }
    }

    #[test]
    fn double_reciprocal_estimates_overflow_below_two_to_the_minus_1024() {
        let mut cpu = Cpu::default();
        // 2^-1030 (subnormal) and 2^-1023 (subnormal, not below 2^-1024).
        cpu.vectors[1] = u128::from(1u64 << 44) | u128::from(1u64 << 51) << 64;
        vec_fp_unary(
            &mut cpu,
            VecFpUnaryOp::RecipEstimate,
            FpSize::D,
            true,
            false,
            0,
            1,
            0,
        )
        .unwrap();
        assert_eq!(cpu.vectors[0] as u64, 0x7ff0_0000_0000_0000);
        assert_ne!(cpu.vectors[0] >> 64, 0x7ff0_0000_0000_0000);
        assert_ne!(cpu.fpsr & FPSR_OFC, 0);
    }

    #[test]
    fn reciprocal_estimates_match_the_architectural_tables() {
        let mut cpu = Cpu::default();
        cpu.vectors[1] = lanes32([1.0f32, 2.0, 4.0, 0.0].map(f32::to_bits));
        vec_fp_unary(
            &mut cpu,
            VecFpUnaryOp::RecipEstimate,
            FpSize::S,
            true,
            false,
            0,
            1,
            0,
        )
        .unwrap();
        assert_eq!(
            cpu.vectors[0],
            lanes32([0x3f7f_8000, 0x3eff_8000, 0x3e7f_8000, 0x7f80_0000])
        );
        assert_ne!(cpu.fpsr & FPSR_DZC, 0);
        vec_fp_unary(
            &mut cpu,
            VecFpUnaryOp::RSqrtEstimate,
            FpSize::S,
            true,
            false,
            0,
            1,
            0,
        )
        .unwrap();
        assert_eq!(
            cpu.vectors[0],
            lanes32([0x3f7f_8000, 0x3f34_8000, 0x3eff_8000, 0x7f80_0000])
        );
        // Newton step: FRSQRTS(a, b) = (3 - a*b) / 2; FRECPS = 2 - a*b.
        cpu.vectors[1] = lanes32([1.0f32, 0.5, 2.0, f32::INFINITY].map(f32::to_bits));
        cpu.vectors[2] = lanes32([1.0f32, 2.0, 0.25, 0.0].map(f32::to_bits));
        vec_fp(
            &mut cpu,
            VecFpOp::RSqrtStep,
            FpSize::S,
            true,
            false,
            0,
            1,
            2,
        )
        .unwrap();
        assert_eq!(
            cpu.vectors[0],
            lanes32([1.0f32, 1.0, 1.25, 1.5].map(f32::to_bits))
        );
        vec_fp(
            &mut cpu,
            VecFpOp::RecipStep,
            FpSize::S,
            true,
            false,
            0,
            1,
            2,
        )
        .unwrap();
        assert_eq!(
            cpu.vectors[0],
            lanes32([1.0f32, 1.0, 1.5, 2.0].map(f32::to_bits))
        );
    }

    #[test]
    fn vector_dot_preserves_signed_unsigned_and_wrapping_lanes() {
        let mut cpu = Cpu::default();
        let mut state = 0x7e23_78be_8f76_f87du64;
        let mut bits = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            state
        };
        let mut vector = || u128::from(bits()) << 64 | u128::from(bits());
        for index in 0..8192 {
            let n = if index == 0 { u128::MAX } else { vector() };
            let m = if index == 0 { u128::MAX } else { vector() };
            let d = if index == 0 { u128::MAX } else { vector() };
            for signed in [false, true] {
                for q in [false, true] {
                    cpu.vectors[..3].copy_from_slice(&[n, m, d]);
                    vec_dot(&mut cpu, signed, q, 2, 0, 1);
                    assert_eq!(cpu.vectors[2], vec_dot_scalar(n, m, d, signed, q));
                    vec_dot(&mut cpu, signed, q, 0, 0, 1);
                    assert_eq!(cpu.vectors[0], vec_dot_scalar(n, m, n, signed, q));
                }
            }
        }
    }

    #[test]
    fn table_lookup_selects_every_byte_and_preserves_out_of_range_lanes() {
        let mut cpu = Cpu::default();
        let registers = std::array::from_fn(|register| {
            u128::from_le_bytes(std::array::from_fn(|lane| (register * 13 + lane) as u8))
        });
        let first = 30;
        let destination = 31;
        let index_register = 1;
        for regs in 1..=4 {
            for extend in [false, true] {
                for q in [false, true] {
                    for base in (0..=255).step_by(16) {
                        cpu.vectors = registers;
                        let indices = std::array::from_fn(|lane| (base + lane) as u8);
                        cpu.vectors[index_register] = u128::from_le_bytes(indices);
                        let before = cpu.vectors;
                        let expected = std::array::from_fn(|lane| {
                            let index = usize::from(indices[lane]);
                            if !q && lane >= 8 {
                                0
                            } else if index < usize::from(regs) * 16 {
                                before[(first + index / 16) % 32].to_le_bytes()[index % 16]
                            } else if extend {
                                before[destination].to_le_bytes()[lane]
                            } else {
                                0
                            }
                        });
                        vec_table(
                            &mut cpu,
                            q,
                            extend,
                            destination as u8,
                            first as u8,
                            regs,
                            index_register as u8,
                        );
                        assert_eq!(cpu.vectors[destination], u128::from_le_bytes(expected));
                    }
                }
            }
        }
    }

    #[test]
    fn table_lookup_saturation_and_half_precision() {
        let mut cpu = Cpu::default();
        cpu.vectors[1] = u128::from_le_bytes(std::array::from_fn(|i| i as u8 + 0x10));
        cpu.vectors[2] = u128::from_le_bytes(std::array::from_fn(|i| 0x20 + i as u8));
        cpu.vectors[3] =
            u128::from_le_bytes([0, 15, 16, 31, 32, 1, 0xff, 2, 0, 0, 0, 0, 0, 0, 0, 0]);
        cpu.vectors[0] = u128::MAX;
        vec_table(&mut cpu, false, false, 0, 1, 2, 3);
        assert_eq!(
            cpu.vectors[0],
            u128::from(u64::from_le_bytes([
                0x10, 0x1f, 0x20, 0x2f, 0, 0x11, 0, 0x12
            ]))
        );
        cpu.vectors[0] = u128::MAX;
        vec_table(&mut cpu, false, true, 0, 1, 1, 3);
        assert_eq!(
            cpu.vectors[0],
            u128::from(u64::from_le_bytes([
                0x10, 0x1f, 0xff, 0xff, 0xff, 0x11, 0xff, 0x12
            ]))
        );

        cpu.vectors[1] = lanes32([0x7fff, 0xffff_8000, 0x1_0000, 0xfff0_0000]);
        cpu.fpsr = 0;
        vec_narrow(
            &mut cpu,
            VecNarrowOp::Signed,
            false,
            32,
            false,
            false,
            0,
            1,
            0,
        );
        assert_eq!(cpu.vectors[0], 0x8000_7fff_8000_7fff);
        assert_ne!(cpu.fpsr & FPSR_QC, 0);
        vec_narrow(
            &mut cpu,
            VecNarrowOp::Truncate,
            false,
            32,
            false,
            false,
            0,
            1,
            0,
        );
        assert_eq!(cpu.vectors[0], 0x0000_0000_8000_7fff);

        cpu.vectors[1] = lanes32([0x4000_0000, 0x8000_0000, 0x2000_0000, 0]);
        cpu.vectors[2] = lanes32([0x4000_0000, 0x8000_0000, 0xc000_0000, 0]);
        cpu.fpsr = 0;
        vec_int(&mut cpu, VecIntOp::Sqrdmulh, 32, true, false, 0, 1, 2);
        assert_eq!(
            cpu.vectors[0],
            lanes32([0x2000_0000, 0x7fff_ffff, 0xf000_0000, 0])
        );
        assert_ne!(cpu.fpsr & FPSR_QC, 0);

        // 1.0, -2.0, 65504 (max half) and a subnormal 2^-24 widen exactly.
        cpu.vectors[1] = 0x0001_7bff_c000_3c00;
        vec_fp_convert(&mut cpu, FpPrecision::H, FpPrecision::S, false, 0, 1).unwrap();
        assert_eq!(
            cpu.vectors[0],
            lanes32([1.0f32, -2.0, 65504.0, 2f32.powi(-24)].map(f32::to_bits))
        );
        cpu.vectors[1] = cpu.vectors[0];
        vec_fp_convert(&mut cpu, FpPrecision::S, FpPrecision::H, false, 0, 1).unwrap();
        assert_eq!(cpu.vectors[0], 0x0001_7bff_c000_3c00);
    }

    fn bytes(hex: &str) -> u128 {
        let mut out = [0u8; 16];
        for (i, byte) in out.iter_mut().enumerate() {
            *byte = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).unwrap();
        }
        u128::from_le_bytes(out)
    }

    #[test]
    fn aes_rounds_match_fips_197() {
        let mut cpu = Cpu::default();
        // FIPS-197 appendix B, round 1 (state bytes in column order).
        let start = bytes("193de3bea0f4e22b9ac68d2ae9f84808");
        cpu.vectors[0] = start;
        crypto(&mut cpu, CryptoOp::Aese, 0, 1, 0);
        assert_eq!(cpu.vectors[0], bytes("d4bf5d30e0b452aeb84111f11e2798e5"));
        crypto(&mut cpu, CryptoOp::Aesmc, 2, 0, 0);
        assert_eq!(cpu.vectors[2], bytes("046681e5e0cb199a48f8d37a2806264c"));
        crypto(&mut cpu, CryptoOp::Aesimc, 3, 2, 0);
        assert_eq!(cpu.vectors[3], cpu.vectors[0]);
        crypto(&mut cpu, CryptoOp::Aesd, 0, 1, 0);
        assert_eq!(cpu.vectors[0], start);
    }

    /// One padded block holding "abc", as big-endian 32-bit words.
    fn abc_block() -> [u32; 16] {
        let mut words = [0u32; 16];
        words[0] = 0x6162_6380;
        words[15] = 24;
        words
    }

    fn lanes(words: &[u32]) -> u128 {
        lanes32([words[0], words[1], words[2], words[3]])
    }

    #[test]
    fn sha256_instructions_hash_abc() {
        const K: [u32; 64] = [
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
            0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
            0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
            0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
            0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
            0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
            0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
            0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
            0xc67178f2,
        ];
        let initial = [
            0x6a09e667u32,
            0xbb67ae85,
            0x3c6ef372,
            0xa54ff53a,
            0x510e527f,
            0x9b05688c,
            0x1f83d9ab,
            0x5be0cd19,
        ];
        let mut cpu = Cpu::default();
        let block = abc_block();
        // v0/v1 state, v4..v7 message, v2 W+K, v3 saved state.
        cpu.vectors[0] = lanes(&initial[..4]);
        cpu.vectors[1] = lanes(&initial[4..]);
        for i in 0..4 {
            cpu.vectors[4 + i] = lanes(&block[i * 4..]);
        }
        for group in 0..16 {
            let message = 4 + group % 4;
            let w = lanes32(std::array::from_fn(|e| {
                let word = (cpu.vectors[message] >> (32 * e)) as u32;
                word.wrapping_add(K[group * 4 + e])
            }));
            cpu.vectors[2] = w;
            cpu.vectors[3] = cpu.vectors[0];
            crypto(&mut cpu, CryptoOp::Sha256h, 0, 1, 2);
            crypto(&mut cpu, CryptoOp::Sha256h2, 1, 3, 2);
            if group < 12 {
                let (m0, m1, m2, m3) = (
                    message,
                    4 + (group + 1) % 4,
                    4 + (group + 2) % 4,
                    4 + (group + 3) % 4,
                );
                crypto(&mut cpu, CryptoOp::Sha256su0, m0 as u8, m1 as u8, 0);
                crypto(&mut cpu, CryptoOp::Sha256su1, m0 as u8, m2 as u8, m3 as u8);
            }
        }
        let digest: Vec<u32> = (0..8)
            .map(|i| ((cpu.vectors[i / 4] >> (32 * (i % 4))) as u32).wrapping_add(initial[i]))
            .collect();
        assert_eq!(
            digest,
            [
                0xba7816bf, 0x8f01cfea, 0x414140de, 0x5dae2223, 0xb00361a3, 0x96177a9c, 0xb410ff61,
                0xf20015ad
            ]
        );
    }

    #[test]
    fn sha1_instructions_hash_abc() {
        let initial = [
            0x67452301u32,
            0xefcdab89,
            0x98badcfe,
            0x10325476,
            0xc3d2e1f0,
        ];
        let mut cpu = Cpu::default();
        let block = abc_block();
        // v0 ABCD, v1 E, v2 W+K, v3 next E, v4..v7 message.
        cpu.vectors[0] = lanes(&initial[..4]);
        cpu.vectors[1] = u128::from(initial[4]);
        for i in 0..4 {
            cpu.vectors[4 + i] = lanes(&block[i * 4..]);
        }
        for group in 0..20 {
            let message = 4 + group % 4;
            let (k, op) = match group / 5 {
                0 => (0x5a827999u32, CryptoOp::Sha1c),
                1 => (0x6ed9eba1, CryptoOp::Sha1p),
                2 => (0x8f1bbcdc, CryptoOp::Sha1m),
                _ => (0xca62c1d6, CryptoOp::Sha1p),
            };
            cpu.vectors[2] = lanes32(std::array::from_fn(|e| {
                ((cpu.vectors[message] >> (32 * e)) as u32).wrapping_add(k)
            }));
            crypto(&mut cpu, CryptoOp::Sha1h, 3, 0, 0);
            crypto(&mut cpu, op, 0, 1, 2);
            cpu.vectors[1] = cpu.vectors[3];
            if group < 16 {
                let (m0, m1, m2, m3) = (
                    message,
                    4 + (group + 1) % 4,
                    4 + (group + 2) % 4,
                    4 + (group + 3) % 4,
                );
                crypto(&mut cpu, CryptoOp::Sha1su0, m0 as u8, m1 as u8, m2 as u8);
                crypto(&mut cpu, CryptoOp::Sha1su1, m0 as u8, m3 as u8, 0);
            }
        }
        let digest: Vec<u32> = (0..5)
            .map(|i| {
                let lane = if i < 4 {
                    (cpu.vectors[0] >> (32 * i)) as u32
                } else {
                    cpu.vectors[1] as u32
                };
                lane.wrapping_add(initial[i])
            })
            .collect();
        assert_eq!(
            digest,
            [0xa9993e36, 0x4706816a, 0xba3e2571, 0x7850c26c, 0x9cd0d89d]
        );
    }

    #[test]
    fn polynomial_multiply_and_register_shifts() {
        let mut cpu = Cpu::default();
        cpu.vectors[1] = 0x8000_0000_0000_0003;
        cpu.vectors[2] = 0x3;
        vec_poly_mul_long(&mut cpu, 64, false, 0, 1, 2);
        // (x^63 + x + 1)(x + 1) = x^64 + x^63 + x^2 + 1
        assert_eq!(cpu.vectors[0], (1u128 << 64) | (1 << 63) | 0b101);

        cpu.vectors[1] = lanes32([7, 0xffff_fff9, 0x4000_0000, 5]);
        cpu.vectors[2] = lanes32([0xff, 0xff, 1, 0xfe]);
        vec_int(&mut cpu, VecIntOp::Srshl, 32, true, false, 0, 1, 2);
        // 7 >> 1 rounds to 4; -7 >> 1 rounds to -3; 5 >> 2 rounds to 1.
        assert_eq!(cpu.vectors[0], lanes32([4, 0xffff_fffd, 0x8000_0000, 1]));
        cpu.fpsr = 0;
        vec_int(&mut cpu, VecIntOp::Sqshl, 32, true, false, 0, 1, 2);
        assert_eq!(cpu.vectors[0], lanes32([3, 0xffff_fffc, 0x7fff_ffff, 1]));
        assert_ne!(cpu.fpsr & FPSR_QC, 0);
    }

    #[test]
    fn count_permute_extract_reduce_and_shift() {
        let mut cpu = Cpu::default();
        cpu.vectors[1] = 0xffff_ffff_ffff_ffff_0000_0000_0003_0fff;
        cpu.vectors[0] = u128::MAX;
        vec_unary(&mut cpu, VecUnaryOp::Cnt, 8, false, false, 0, 1);
        // 64-bit form: upper half is zeroed.
        assert_eq!(cpu.vectors[0], 0x0000_0000_0000_0000_0000_0000_0002_0408);

        cpu.vectors[1] = lanes32([0, 1, 2, 3]);
        cpu.vectors[2] = lanes32([10, 11, 12, 13]);
        vec_permute(&mut cpu, VecPermuteOp::Zip2, 32, true, 0, 1, 2);
        assert_eq!(cpu.vectors[0], lanes32([2, 12, 3, 13]));
        vec_permute(&mut cpu, VecPermuteOp::Uzp1, 32, true, 0, 1, 2);
        assert_eq!(cpu.vectors[0], lanes32([0, 2, 10, 12]));
        vec_ext(&mut cpu, true, 0, 1, 2, 4);
        assert_eq!(cpu.vectors[0], lanes32([1, 2, 3, 10]));

        cpu.vectors[1] = lanes32([1, 2, 3, 4]);
        vec_across(&mut cpu, VecAcrossOp::AddV, 32, true, 0, 1);
        assert_eq!(cpu.vectors[0], 10);

        cpu.vectors[1] = lanes32([8, 16, 0xffff_fff8, 7]);
        vec_shift(&mut cpu, VecShiftOp::Ushr, 32, true, false, 0, 1, 3);
        assert_eq!(cpu.vectors[0], lanes32([1, 2, 0x1fff_ffff, 0]));
        vec_shift(&mut cpu, VecShiftOp::Sshr, 32, true, false, 0, 1, 3);
        assert_eq!(cpu.vectors[0], lanes32([1, 2, u32::MAX, 0]));
    }

    #[test]
    fn extract_covers_each_byte_offset_and_destination_alias() {
        let mut cpu = Cpu::default();
        let n = std::array::from_fn::<_, 16, _>(|index| index as u8);
        let m = std::array::from_fn::<_, 16, _>(|index| 16 + index as u8);
        for q in [false, true] {
            let width = if q { 16 } else { 8 };
            let source = [&n[..width], &m].concat();
            for index in 0..=16 {
                let mut expected = [0; 16];
                expected[..width].copy_from_slice(&source[index..index + width]);
                for rd in [0, 1, 2] {
                    cpu.vectors[1] = u128::from_le_bytes(n);
                    cpu.vectors[2] = u128::from_le_bytes(m);
                    vec_ext(&mut cpu, q, rd, 1, 2, index as u8);
                    assert_eq!(cpu.vectors[usize::from(rd)], u128::from_le_bytes(expected));
                }
            }
        }
    }

    #[test]
    fn widening_multiply_uses_selected_half() {
        let mut cpu = Cpu::default();
        cpu.vectors[1] = lanes32([3, 0xffff_ffff, 5, 6]);
        cpu.vectors[2] = lanes32([7, 2, 11, 12]);
        vec_long(&mut cpu, VecLongOp::Mull, false, 32, false, 0, 1, 2);
        assert_eq!(cpu.vectors[0], 21 | (0x1_ffff_fffe_u128 << 64));
        vec_long(&mut cpu, VecLongOp::Mull, true, 32, false, 0, 1, 2);
        assert_eq!(cpu.vectors[0], 21 | (u128::from((-2i64) as u64) << 64));
        vec_long(&mut cpu, VecLongOp::Mull, false, 32, true, 0, 1, 2);
        assert_eq!(cpu.vectors[0], 55 | (72u128 << 64));
        cpu.vectors[2] = lanes32([7, 2, 11, u32::MAX]);
        vec_long_element(&mut cpu, VecLongOp::Mull, true, 32, true, 2, 1, 2, 3);
        assert_eq!(
            cpu.vectors[2],
            u128::from(-5i64 as u64) | (u128::from(-6i64 as u64) << 64)
        );
    }

    #[cfg(any(target_os = "linux", windows))]
    #[test]
    fn replicate_loads_wrap_clear_upper_lanes_and_commit_only_after_a_full_read() {
        let mut memory = Memory::new(0x20000);
        memory
            .map(0x1e000, 0x2000, READ | WRITE, STATE_NORMAL, "data")
            .unwrap();
        let input = std::array::from_fn::<_, 32, _>(|i| (255 - i * 37 % 256) as u8);
        memory.write(0x1effd, &input).unwrap();
        let view = memory.view();
        for registers in 1..=4u8 {
            for bits in [8u8, 16, 32, 64] {
                let size = usize::from(bits / 8);
                let total = usize::from(registers) * size;
                for q in [false, true] {
                    let mut cpu = Cpu {
                        vectors: [u128::MAX; 32],
                        ..Default::default()
                    };
                    let mut expected = cpu.vectors;
                    for r in 0..usize::from(registers) {
                        let mut bytes = [0; 16];
                        let width = if q { 16 } else { 8 };
                        for (i, byte) in bytes[..width].iter_mut().enumerate() {
                            *byte = input[r * size + i % size];
                        }
                        expected[(31 + r) % 32] = u128::from_le_bytes(bytes);
                    }
                    let address = 0x20001 - total as u64;
                    let fault = load_replicate(&mut cpu, &view, address, 31, registers, bits, q);
                    assert!(
                        matches!(fault, Err(Trap::MemoryFault {address: at, ..}) if at == address)
                    );
                    assert_eq!(cpu.vectors, [u128::MAX; 32]);
                    let moved =
                        load_replicate(&mut cpu, &view, 0x1effd, 31, registers, bits, q).unwrap();
                    assert_eq!(moved, total as u64);
                    assert_eq!(cpu.vectors, expected);
                }
            }
        }
    }

    #[cfg(any(target_os = "linux", windows))]
    #[test]
    fn multiple_structures_match_lane_order_and_preserve_neighbors() {
        let mut memory = Memory::new(0x20000);
        memory
            .map(0x1000, 0x2000, READ | WRITE, STATE_NORMAL, "data")
            .unwrap();
        let input = std::array::from_fn::<_, 64, _>(|i| (i * 37 + 1) as u8);
        // Unaligned, crossing a page. Start at v31 to exercise wrapping.
        memory.write(0x1ffd, &input).unwrap();
        let mut view = memory.view();
        for (registers, structure) in [(1, 1), (2, 1), (3, 1), (4, 1), (2, 2), (3, 3), (4, 4)] {
            for bits in [8, 16, 32, 64] {
                for q in [false, true] {
                    if bits == 64 && !q && structure > 1 {
                        continue;
                    }
                    let mut cpu = Cpu {
                        vectors: [u128::MAX; 32],
                        ..Default::default()
                    };
                    let mut expected = cpu.vectors;
                    let width = if q { 16 } else { 8 };
                    let size = usize::from(bits / 8);
                    let total = usize::from(registers) * width;
                    for r in 0..usize::from(registers) {
                        let mut bytes = [0; 16];
                        for (i, byte) in bytes[..width].iter_mut().enumerate() {
                            let offset = if structure == 1 {
                                r * width + i
                            } else {
                                (i / size * usize::from(structure) + r) * size + i % size
                            };
                            *byte = input[offset];
                        }
                        expected[(31 + r) % 32] = u128::from_le_bytes(bytes);
                    }
                    let mut output = [0xaa; 66];
                    view.write(0x1100, &output).unwrap();
                    for (load, address) in [(true, 0x1ffd), (false, 0x1101)] {
                        let moved = transfer_multiple(
                            &mut cpu, &mut view, address, 31, registers, structure, bits, q, load,
                        )
                        .unwrap();
                        assert_eq!(moved, total as u64);
                        assert_eq!(cpu.vectors, expected);
                    }
                    view.read(0x1100, &mut output).unwrap();
                    assert_eq!(&output[1..=total], &input[..total]);
                    assert_eq!(output[0], 0xaa);
                    assert!(output[total + 1..].iter().all(|&byte| byte == 0xaa));
                }
            }
        }
    }

    #[cfg(any(target_os = "linux", windows))]
    #[test]
    fn multiple_structures_leave_registers_and_memory_intact_on_range_fault() {
        let mut memory = Memory::new(0x20000);
        memory
            .map(0x1f000, 0x1000, READ | WRITE, STATE_NORMAL, "data")
            .unwrap();
        let mut view = memory.view();
        let mut cpu = Cpu {
            vectors: [u128::MAX; 32],
            ..Default::default()
        };
        let address = 0x1fff0;
        view.write(address, &[0x55; 16]).unwrap();
        for structure in [1, 4] {
            for load in [true, false] {
                let result = transfer_multiple(
                    &mut cpu, &mut view, address, 31, 4, structure, 32, true, load,
                );
                assert!(
                    matches!(result, Err(Trap::MemoryFault { address: at, .. }) if at == address)
                );
                assert_eq!(cpu.vectors, [u128::MAX; 32]);
                let mut bytes = [0; 16];
                view.read(address, &mut bytes).unwrap();
                assert_eq!(bytes, [0x55; 16]);
            }
        }
    }

    #[cfg(any(target_os = "linux", windows))]
    #[test]
    fn structure_loads_deinterleave_and_stores_interleave() {
        let mut memory = Memory::new(0x20000);
        memory
            .map(0x1000, 0x1000, READ | WRITE, STATE_NORMAL, "data")
            .unwrap();
        let words: Vec<u8> = (0u32..8).flat_map(u32::to_le_bytes).collect();
        memory.write(0x1000, &words).unwrap();
        let mut view = memory.view();
        let mut cpu = Cpu::default();
        // LD2 {v31.4s, v0.4s}: register numbers wrap modulo 32.
        let moved =
            transfer_multiple(&mut cpu, &mut view, 0x1000, 31, 2, 2, 32, true, true).unwrap();
        assert_eq!(moved, 32);
        assert_eq!(cpu.vectors[31], lanes32([0, 2, 4, 6]));
        assert_eq!(cpu.vectors[0], lanes32([1, 3, 5, 7]));
        // ST2 writes the same interleaving back.
        transfer_multiple(&mut cpu, &mut view, 0x1100, 31, 2, 2, 32, true, false).unwrap();
        let mut out = [0u8; 32];
        memory.read(0x1100, &mut out).unwrap();
        assert_eq!(out.as_slice(), words.as_slice());
    }

    #[cfg(any(target_os = "linux", windows))]
    #[test]
    fn structure_lane_transfer_preserves_the_other_lanes() {
        let mut memory = Memory::new(0x20000);
        memory
            .map(0x1000, 0x2000, READ | WRITE, STATE_NORMAL, "data")
            .unwrap();
        let address = 0x1ff9;
        let bytes: [u8; 32] = std::array::from_fn(|index| 0x80 | index as u8);
        let mut view = memory.view();
        for bits in [8, 16, 32, 64] {
            let width = usize::from(bits / 8);
            for index in 0..128 / bits {
                for registers in 1..=4 {
                    let mut cpu = Cpu {
                        vectors: [0xf0de_bc9a_7856_3412_1234_5678_9abc_def0; 32],
                        ..Cpu::default()
                    };
                    let mut expected = cpu.vectors;
                    for r in 0..usize::from(registers) {
                        let mut lane = [0; 8];
                        lane[..width].copy_from_slice(&bytes[r * width..(r + 1) * width]);
                        set_lane(
                            &mut expected[(31 + r) % 32],
                            u32::from(bits),
                            u32::from(index),
                            u64::from_le_bytes(lane),
                        );
                    }
                    view.write(address, &bytes).unwrap();
                    let size = transfer_single(
                        &mut cpu, &mut view, address, 31, registers, bits, index, true,
                    )
                    .unwrap();
                    assert_eq!(cpu.vectors, expected);
                    view.write(address, &[0; 32]).unwrap();
                    assert_eq!(
                        transfer_single(
                            &mut cpu, &mut view, address, 31, registers, bits, index, false,
                        )
                        .unwrap(),
                        size
                    );
                    let mut stored = [0; 32];
                    view.read(address, &mut stored).unwrap();
                    assert_eq!(stored[..size as usize], bytes[..size as usize]);
                    assert!(stored[size as usize..].iter().all(|&byte| byte == 0));
                }
            }
        }
    }

    #[cfg(any(target_os = "linux", windows))]
    #[test]
    fn structure_lane_transfer_keeps_state_on_range_fault() {
        let mut memory = Memory::new(0x20000);
        memory
            .map(0x1f000, 0x1000, READ | WRITE, STATE_NORMAL, "data")
            .unwrap();
        let address = 0x1fff0;
        let bytes = [0x5a; 16];
        memory.write(address, &bytes).unwrap();
        let mut view = memory.view();
        let mut cpu = Cpu::default();
        cpu.vectors[31] = u128::MAX;
        let original = cpu.vectors;
        for load in [true, false] {
            assert!(matches!(
                transfer_single(&mut cpu, &mut view, address, 31, 4, 64, 1, load),
                Err(Trap::MemoryFault { address: at, .. }) if at == address
            ));
            assert_eq!(cpu.vectors, original);
            let mut actual = [0; 16];
            memory.read(address, &mut actual).unwrap();
            assert_eq!(actual, bytes);
        }
    }

    #[test]
    fn packed_shifts_match_the_scalar_lanes_at_width_boundaries() {
        let source = 0x80ff_017f_9070_10ff_7801_b703_80ff_017fu128;
        let accumulator = 0x0203_04ff_a207_81ff_1f01_8703_80ff_017fu128;
        for bits in [8, 16, 32, 64] {
            for op in [
                VecShiftOp::Shl,
                VecShiftOp::Ushr,
                VecShiftOp::Sshr,
                VecShiftOp::Usra,
                VecShiftOp::Ssra,
            ] {
                for shift in [0, 1, bits - 1, bits, bits + 1, u8::MAX] {
                    for q in [false, true] {
                        let mut cpu = Cpu {
                            fpsr: FPSR_QC,
                            ..Cpu::default()
                        };
                        cpu.vectors[..2].copy_from_slice(&[accumulator, source]);
                        vec_shift(&mut cpu, op, bits, q, false, 0, 1, shift);
                        let packed = cpu.vectors[0];
                        let bits = u32::from(bits);
                        let mut expected = 0;
                        for lane in 0..lane_count(bits, q, false) {
                            cpu.vectors[0] = u128::from(get_lane(accumulator, bits, lane));
                            cpu.vectors[1] = u128::from(get_lane(source, bits, lane));
                            vec_shift(&mut cpu, op, bits as u8, q, true, 0, 1, shift);
                            set_lane(&mut expected, bits, lane, cpu.vectors[0] as u64);
                        }
                        assert_eq!(packed, expected, "{op:?} {bits} {shift} {q}");
                        assert_eq!(cpu.fpsr, FPSR_QC);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod fast_path_tests {
    use super::*;

    /// Raw values covering zeros, subnormals, normals near overflow,
    /// infinities and quiet and signaling NaNs of each size.
    fn samples(size: FpSize) -> Vec<u64> {
        match size {
            FpSize::S => [
                0.0f32, -0.0, 1.0, -1.5, 3.25e-39, -1.0e-45, 3.0e38, -3.4e38, 1.0e-20, 7.0,
            ]
            .iter()
            .map(|value| u64::from(value.to_bits()))
            .chain([
                0x7f80_0000,
                0xff80_0000,
                0x7fc0_0001,
                0x7f80_0001,
                0xffc0_1234,
            ])
            .collect(),
            FpSize::D => [
                0.0f64, -0.0, 1.0, -1.5, 2.0e-310, -5.0e-324, 1.7e308, -1.0e308, 1.0e-200, 7.0,
            ]
            .iter()
            .map(|value| value.to_bits())
            .chain([
                0x7ff0_0000_0000_0000,
                0xfff0_0000_0000_0000,
                0x7ff8_0000_0000_0001,
                0x7ff0_0000_0000_0001,
            ])
            .collect(),
        }
    }

    fn cpu_with((fpcr, fpsr): (u32, u32), values: &[u64]) -> Cpu {
        let mut cpu = Cpu {
            fpcr,
            fpsr,
            ..Cpu::default()
        };
        for (index, value) in values.iter().enumerate() {
            cpu.vectors[index + 1] = u128::from(*value) | 0xdead << 100;
        }
        cpu
    }

    #[test]
    fn scalar_extrema_match_full_float_state() {
        for size in [FpSize::S, FpSize::D] {
            let values = samples(size);
            for fpcr in [0, FPCR_DN, FPCR_FZ, FPCR_DN | FPCR_FZ] {
                for &a in &values {
                    for &b in &values {
                        for op in [
                            FpBinaryOp::Min,
                            FpBinaryOp::MinNum,
                            FpBinaryOp::Max,
                            FpBinaryOp::MaxNum,
                        ] {
                            let mut actual = cpu_with((fpcr, FPSR_QC), &[a, b]);
                            let mut expected = actual.clone();
                            let mut fp = Fp::new(&mut expected, size).unwrap();
                            let result = binary_lane_fallback(&mut fp, op, a, b);
                            write_fp(&mut expected, 0, size, result);
                            fp_binary(&mut actual, op, size, 0, 1, 2).unwrap();
                            assert_eq!(actual, expected, "{op:?} {size:?} {fpcr:#x} {a:#x} {b:#x}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn fast_paths_match_the_exact_helpers() {
        let binary = [
            FpBinaryOp::Add,
            FpBinaryOp::Sub,
            FpBinaryOp::Mul,
            FpBinaryOp::Div,
            FpBinaryOp::Max,
        ];
        let ternary = [
            FpTernaryOp::MulAdd,
            FpTernaryOp::MulSub,
            FpTernaryOp::NegMulAdd,
            FpTernaryOp::NegMulSub,
        ];
        // With and without the sticky FPSR.IXC the fast paths wait for.
        let modes = [0, FPCR_FZ, FPCR_DN]
            .into_iter()
            .flat_map(|fpcr| [(fpcr, 0), (fpcr, FPSR_IXC)]);
        for fpcr in modes {
            for size in [FpSize::S, FpSize::D] {
                let values = samples(size);
                for &a in &values {
                    for &b in &values {
                        for op in binary {
                            let (mut fast, mut exact) =
                                (cpu_with(fpcr, &[a, b]), cpu_with(fpcr, &[a, b]));
                            fp_binary(&mut fast, op, size, 0, 1, 2).unwrap();
                            fp_binary_exact(&mut exact, op, size, 0, 1, 2).unwrap();
                            assert_eq!(fast, exact, "{op:?} {size:?} {a:#x} {b:#x}");
                        }
                        for signaling in [false, true] {
                            let (mut fast, mut exact) =
                                (cpu_with(fpcr, &[a, b]), cpu_with(fpcr, &[a, b]));
                            fp_compare(&mut fast, size, 1, Some(2), signaling).unwrap();
                            fp_compare_exact(&mut exact, size, 1, Some(2), signaling).unwrap();
                            assert_eq!(fast, exact, "compare {size:?} {a:#x} {b:#x}");
                        }
                        for &c in values.iter().step_by(3) {
                            for op in ternary {
                                let (mut fast, mut exact) =
                                    (cpu_with(fpcr, &[a, b, c]), cpu_with(fpcr, &[a, b, c]));
                                fp_ternary(&mut fast, op, size, 0, 1, 2, 3).unwrap();
                                fp_ternary_exact(&mut exact, op, size, 0, 1, 2, 3).unwrap();
                                assert_eq!(fast, exact, "{op:?} {size:?} {a:#x} {b:#x} {c:#x}");
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod sticky_inexact_tests {
    use super::*;

    #[test]
    fn packed_pairwise_float_matches_full_scalar_state() {
        let candidates: [[u32; 4]; 10] = [
            [1.0f32.to_bits(), 2.0f32.to_bits(), 0, 0x8000_0000],
            [0x8000_0000, 0x8000_0000, 0x0080_0001, 0x8080_0000],
            [0x7f7f_ffff, 0x7f7f_ffff, 0x8000_0000, 0],
            [0x3f80_0000, 0xbf80_0000, 0x7f80_0000, 0xff80_0000],
            [0x7fc0_0001, 0x7fa0_0001, 0x0080_0000, 1],
            [0x3f80_0000, 0x3380_0000, 0x40a0_0000, 0xc0a0_0000],
            [0x8000_0000, 0, 0x3f80_0000, 0x3f80_0000],
            [0x0080_0000, 0x7f7f_ffff, 0x7f7f_ffff, 0x0080_0000],
            [0x3f80_0000, 0x3f80_0000, 0x3f80_0001, 0x3380_0000],
            [0x0100_0000, 0x0080_0001, 0x0080_0001, 0x8100_0000],
        ];
        for n in candidates.map(from_lanes_u32) {
            for m in candidates.map(from_lanes_u32) {
                for (fpcr, fpsr) in [
                    (0, 0),
                    (FPCR_FZ | FPCR_DN, FPSR_QC),
                    (0, FPSR_IXC),
                    (FPCR_FZ | FPCR_DN, FPSR_IXC),
                ] {
                    for (q, count) in [(false, 1u32), (true, 2)] {
                        for op in [
                            VecFpOp::Add,
                            VecFpOp::Max,
                            VecFpOp::MaxNum,
                            VecFpOp::Min,
                            VecFpOp::MinNum,
                        ] {
                            let mut actual = Cpu {
                                fpcr,
                                fpsr,
                                ..Cpu::default()
                            };
                            actual.vectors[1] = n;
                            actual.vectors[2] = m;
                            let mut expected = actual.clone();
                            let mut fp = Fp::new(&mut expected, FpSize::S).unwrap();
                            let mut result = 0;
                            for (half, source) in [n, m].into_iter().enumerate() {
                                for pair in 0..count {
                                    let even = get_lane(source, 32, pair * 2);
                                    let odd = get_lane(source, 32, pair * 2 + 1);
                                    let value = vec_fp_lane(&mut fp, op, even, odd, 0);
                                    set_lane(&mut result, 32, half as u32 * count + pair, value);
                                }
                            }
                            expected.vectors[1] = result;
                            vec_fp_pairwise(&mut actual, op, FpSize::S, q, false, 1, 1, 2).unwrap();
                            assert_eq!(actual, expected, "{op:?} {q} {n:032x} {m:032x}");
                        }
                    }
                }
            }
        }
    }

    /// The exact path raises FPSR.IXC for a rounded sum, difference,
    /// product or quotient and leaves it clear for an exact one; an
    /// overflow raises it with OFC.
    #[test]
    fn rounded_results_raise_inexact() {
        let cases: [(FpBinaryOp, f64, f64, bool); 12] = [
            (FpBinaryOp::Add, 1.0, 2.0, false),
            (FpBinaryOp::Add, 1.0, 1.0e-30, true),
            (FpBinaryOp::Add, 0.1, 0.2, true),
            (FpBinaryOp::Sub, 3.5, 1.25, false),
            (FpBinaryOp::Sub, 1.0, 1.0e-20, true),
            (FpBinaryOp::Mul, 1.5, 4.0, false),
            (FpBinaryOp::Mul, 0.1, 0.1, true),
            (FpBinaryOp::NegMul, 0.1, 3.0, true),
            (FpBinaryOp::NegMul, 0.5, 3.0, false),
            (FpBinaryOp::Div, 1.0, 4.0, false),
            (FpBinaryOp::Div, 1.0, 3.0, true),
            (FpBinaryOp::Div, 0.0, 3.0, false),
        ];
        for fpcr in [0, FPCR_FZ] {
            for (op, a, b, inexact) in cases {
                for size in [FpSize::S, FpSize::D] {
                    let bits = |value: f64| match size {
                        FpSize::S => u64::from((value as f32).to_bits()),
                        FpSize::D => value.to_bits(),
                    };
                    let mut cpu = Cpu {
                        fpcr,
                        ..Cpu::default()
                    };
                    let mut fp = Fp::new(&mut cpu, size).unwrap();
                    binary_lane(&mut fp, op, bits(a), bits(b));
                    assert_eq!(
                        cpu.fpsr & FPSR_IXC != 0,
                        inexact,
                        "{op:?} {a} {b} {size:?} fpcr {fpcr:#x}"
                    );
                }
            }
        }
        let mut cpu = Cpu::default();
        let mut fp = Fp::new(&mut cpu, FpSize::S).unwrap();
        let big = u64::from(3.0e38f32.to_bits());
        binary_lane(&mut fp, FpBinaryOp::Add, big, big);
        assert_eq!(cpu.fpsr, FPSR_OFC | FPSR_IXC);
    }

    /// FPRound's underflow: a tiny inexact result raises UFC and IXC (a
    /// product of 2^-103 squared rounds to +0); with FPCR.FZ a tiny result
    /// is a zero of its sign and raises UFC, exact or not (a subnormal
    /// difference, a quotient, a fused result); an exact subnormal without
    /// FZ raises nothing.
    #[test]
    fn tiny_results_raise_underflow() {
        let run = |op: FpBinaryOp, a: f32, b: f32, fpcr: u32| {
            let mut cpu = Cpu {
                fpcr,
                ..Cpu::default()
            };
            cpu.vectors[1] = u128::from(a.to_bits());
            cpu.vectors[2] = u128::from(b.to_bits());
            fp_binary(&mut cpu, op, FpSize::S, 0, 1, 2).unwrap();
            (cpu.vectors[0] as u32, cpu.fpsr)
        };
        let tiny = f32::from_bits(0x0c00_0000);
        assert_eq!(
            run(FpBinaryOp::Mul, tiny, tiny, 0),
            (0, FPSR_UFC | FPSR_IXC)
        );
        assert_eq!(
            run(FpBinaryOp::Mul, -tiny, tiny, FPCR_FZ),
            (0x8000_0000, FPSR_UFC)
        );
        // 2^-140: subnormal and exact.
        let exact = run(
            FpBinaryOp::Mul,
            f32::from_bits(0x0080_0000),
            2.0f32.powi(-14),
            0,
        );
        assert_eq!(exact, (0x0000_0200, 0));
        assert_eq!(
            run(
                FpBinaryOp::Mul,
                f32::from_bits(0x0080_0000),
                2.0f32.powi(-14),
                FPCR_FZ
            ),
            (0, FPSR_UFC)
        );
        // A rounded subnormal quotient.
        assert_eq!(
            run(FpBinaryOp::Div, f32::from_bits(0x0080_0000), 3.0, 0).1,
            FPSR_UFC | FPSR_IXC
        );
        // An exact subnormal difference: nothing without FZ, UFC with it.
        let (a, b) = (f32::from_bits(0x0080_0001), f32::from_bits(0x0080_0000));
        assert_eq!(run(FpBinaryOp::Sub, a, b, 0), (1, 0));
        assert_eq!(run(FpBinaryOp::Sub, a, b, FPCR_FZ), (0, FPSR_UFC));
        // A fused result that cancels to a tiny inexact value.
        let mut cpu = Cpu::default();
        cpu.vectors[1] = u128::from(tiny.to_bits());
        cpu.vectors[2] = u128::from(tiny.to_bits());
        cpu.vectors[3] = 0;
        fp_ternary(&mut cpu, FpTernaryOp::MulAdd, FpSize::S, 0, 1, 2, 3).unwrap();
        assert_eq!((cpu.vectors[0] as u32, cpu.fpsr), (0, FPSR_UFC | FPSR_IXC));
        // Double: a product below the subnormals, and one rounded in them.
        let mut cpu = Cpu::default();
        cpu.vectors[1] = u128::from(1.0e-200f64.to_bits());
        cpu.vectors[2] = u128::from(1.0e-200f64.to_bits());
        fp_binary(&mut cpu, FpBinaryOp::Mul, FpSize::D, 0, 1, 2).unwrap();
        assert_eq!((cpu.vectors[0] as u64, cpu.fpsr), (0, FPSR_UFC | FPSR_IXC));
        let mut cpu = Cpu::default();
        cpu.vectors[1] = u128::from(f64::MIN_POSITIVE.to_bits());
        cpu.vectors[2] = u128::from(0.3f64.to_bits());
        fp_binary(&mut cpu, FpBinaryOp::Mul, FpSize::D, 0, 1, 2).unwrap();
        assert_eq!(cpu.fpsr, FPSR_UFC | FPSR_IXC);
    }

    /// A product, quotient or fused result whose unrounded value is tiny
    /// but rounds up to the smallest normal underflows (tininess is
    /// detected before rounding): with FPCR.FZ a zero of its sign, without
    /// it the smallest normal, UFC either way. The fast paths (FPSR.IXC
    /// set) must not take the host's normal result.
    #[test]
    fn results_rounded_up_to_the_smallest_normal_underflow() {
        // 2^-63 * (2^-63 - 2^-87) and (2^-125 - 2^-149) / 2 are
        // 2^-126 - 2^-150, rounded to even: 2^-126. The doubles alike.
        let single = [
            (FpBinaryOp::Mul, 0x2000_0000u64, 0x1fff_ffffu64),
            (FpBinaryOp::Div, 0x00ff_ffff, 2.0f32.to_bits().into()),
        ];
        let double = [
            (
                FpBinaryOp::Mul,
                0x2000_0000_0000_0000u64,
                0x1fff_ffff_ffff_ffffu64,
            ),
            (FpBinaryOp::Div, 0x001f_ffff_ffff_ffff, 2.0f64.to_bits()),
        ];
        let expected = |size: FpSize, fpcr: u32, negative: bool| {
            let format = Format::of(size);
            let sign = if negative { format.sign_bit() } else { 0 };
            let magnitude = if fpcr & FPCR_FZ != 0 {
                0
            } else {
                format.smallest_normal()
            };
            (sign | magnitude, FPSR_UFC | FPSR_IXC)
        };
        for fpcr in [0, FPCR_FZ] {
            for (size, cases) in [(FpSize::S, single), (FpSize::D, double)] {
                let format = Format::of(size);
                let bits = size_bits(size);
                for (op, a, b) in cases {
                    for negative in [false, true] {
                        let a = if negative { a | format.sign_bit() } else { a };
                        let want = expected(size, fpcr, negative);
                        // Scalar, through the default-mode fast path
                        // (FPCR 0) or the sticky-inexact one.
                        let mut cpu = Cpu {
                            fpcr,
                            fpsr: FPSR_IXC,
                            ..Cpu::default()
                        };
                        cpu.vectors[1] = u128::from(a);
                        cpu.vectors[2] = u128::from(b);
                        fp_binary(&mut cpu, op, size, 0, 1, 2).unwrap();
                        let got = (cpu.vectors[0] as u64, cpu.fpsr);
                        assert_eq!(got, want, "{op:?} {size:?} fpcr {fpcr:#x} {a:#x}");
                        // Every lane of a full vector (4S takes the packed
                        // path), and a vector of one such lane among
                        // ordinary ones.
                        let vec_op = if op == FpBinaryOp::Mul {
                            VecFpOp::Mul
                        } else {
                            VecFpOp::Div
                        };
                        let lanes = 128 / bits;
                        let one = match size {
                            FpSize::S => u64::from(1.0f32.to_bits()),
                            FpSize::D => 1.0f64.to_bits(),
                        };
                        for only_lane_zero in [false, true] {
                            let mut cpu = Cpu {
                                fpcr,
                                fpsr: FPSR_IXC,
                                ..Cpu::default()
                            };
                            for lane in 0..lanes {
                                let x = if only_lane_zero && lane != 0 { one } else { a };
                                set_lane(&mut cpu.vectors[1], bits, lane, x);
                                set_lane(&mut cpu.vectors[2], bits, lane, b);
                            }
                            vec_fp(&mut cpu, vec_op, size, true, false, 0, 1, 2).unwrap();
                            for lane in 0..lanes {
                                let value = get_lane(cpu.vectors[0], bits, lane);
                                if only_lane_zero && lane != 0 {
                                    assert_ne!(value & format.exponent_mask(), 0);
                                } else {
                                    assert_eq!(value, want.0, "{vec_op:?} {size:?} lane {lane}");
                                }
                            }
                            assert_eq!(cpu.fpsr, want.1, "{vec_op:?} {size:?} fpcr {fpcr:#x}");
                        }
                    }
                }
            }
            // FMLA by element and FMADD with a zero addend: the fused
            // result is the product's rounding. Single precision (the exact
            // fused path decides tininess there).
            for negative in [false, true] {
                let a = 0x2000_0000u32 | if negative { 0x8000_0000 } else { 0 };
                let want = expected(FpSize::S, fpcr, negative);
                for op in [VecFpOp::MulAdd, VecFpOp::MulSub] {
                    let mut cpu = Cpu {
                        fpcr,
                        fpsr: FPSR_IXC,
                        ..Cpu::default()
                    };
                    // FMLS negates the first operand.
                    let n = if op == VecFpOp::MulSub {
                        a ^ 0x8000_0000
                    } else {
                        a
                    };
                    cpu.vectors[1] = from_lanes_u32([n; 4]);
                    cpu.vectors[2] = u128::from(0x1fff_ffffu32) << 64;
                    vec_fp_element(&mut cpu, op, FpSize::S, true, false, 0, 1, 2, 2).unwrap();
                    assert_eq!(
                        (cpu.vectors[0], cpu.fpsr),
                        (from_lanes_u32([want.0 as u32; 4]), want.1),
                        "{op:?} fpcr {fpcr:#x} {a:#x}"
                    );
                }
                let mut cpu = Cpu {
                    fpcr,
                    fpsr: FPSR_IXC,
                    ..Cpu::default()
                };
                cpu.vectors[1] = u128::from(a);
                cpu.vectors[2] = 0x1fff_ffff;
                fp_ternary(&mut cpu, FpTernaryOp::MulAdd, FpSize::S, 0, 1, 2, 3).unwrap();
                assert_eq!((cpu.vectors[0] as u64, cpu.fpsr), want, "fmadd {fpcr:#x}");
            }
        }
    }

    /// FNMUL negates a NaN result too (FPNeg with FPCR.AH clear).
    #[test]
    fn negated_multiply_flips_a_nan_sign() {
        let mut cpu = Cpu::default();
        cpu.vectors[1] = u128::from(0x7ffd_8a83_e451_dfa2u64);
        cpu.vectors[2] = u128::from(2.0f64.to_bits());
        fp_binary(&mut cpu, FpBinaryOp::NegMul, FpSize::D, 0, 1, 2).unwrap();
        assert_eq!(cpu.vectors[0] as u64, 0xfffd_8a83_e451_dfa2);
        // Infinity times zero: the default NaN, negated.
        cpu.vectors[1] = u128::from(f64::INFINITY.to_bits());
        cpu.vectors[2] = 0;
        cpu.fpcr = FPCR_DN;
        fp_binary(&mut cpu, FpBinaryOp::NegMul, FpSize::D, 0, 1, 2).unwrap();
        assert_eq!(cpu.vectors[0] as u64, 0xfff8_0000_0000_0000);
    }

    /// FRECPS and FRSQRTS negate their first operand before NaN processing.
    #[test]
    fn reciprocal_steps_negate_a_nan_first_operand() {
        for op in [VecFpOp::RecipStep, VecFpOp::RSqrtStep] {
            let mut cpu = Cpu::default();
            cpu.vectors[1] = u128::from(0x7ffd_8a83_e451_dfa2u64);
            cpu.vectors[2] = u128::from(2.0f64.to_bits());
            vec_fp(&mut cpu, op, FpSize::D, false, true, 0, 1, 2).unwrap();
            assert_eq!(cpu.vectors[0] as u64, 0xfffd_8a83_e451_dfa2, "{op:?}");
        }
    }

    /// FRECPS and FRSQRTS through the sticky-inexact fast path give the
    /// exact path's results and flags, with FPCR.FZ set and clear, in both
    /// sizes: operands near the Newton steps' working range, cancellations
    /// to tiny results, overflows, zeros and subnormals.
    #[test]
    fn fast_steps_match_the_exact_path() {
        let values: [f64; 16] = [
            1.0,
            -2.5,
            3.0e38,
            -3.0e38,
            1.2e-38,
            1.0e-40,
            0.1,
            7.0,
            -0.333,
            0.0,
            -0.0,
            1.5,
            3.0,
            0.999_999_9,
            1.732_050_8,
            0.577_350_3,
        ];
        let lanes = |values: [f64; 4], size: FpSize| match size {
            FpSize::S => values.iter().enumerate().fold(0u128, |acc, (lane, value)| {
                acc | u128::from((*value as f32).to_bits()) << (32 * lane)
            }),
            FpSize::D => u128::from(values[0].to_bits()) | u128::from(values[1].to_bits()) << 64,
        };
        let mut native = 0;
        for op in [VecFpOp::RecipStep, VecFpOp::RSqrtStep] {
            for size in [FpSize::S, FpSize::D] {
                for fpcr in [0, 1 << 24] {
                    for (index, &a) in values.iter().enumerate() {
                        for &b in &values {
                            let c = values[(index + 5) % values.len()];
                            // b * (3 / b) near 3 (and 2): steps that cancel.
                            let near = if b == 0.0 { 1.0 } else { 3.0 / b };
                            let (n, m) = (lanes([a, near, c, b], size), lanes([b, b, a, c], size));
                            let run = |fpsr: u32| {
                                let mut cpu = Cpu {
                                    fpcr,
                                    fpsr,
                                    ..Cpu::default()
                                };
                                cpu.vectors[1] = n;
                                cpu.vectors[2] = m;
                                vec_fp(&mut cpu, op, size, true, false, 0, 1, 2).unwrap();
                                (cpu.vectors[0], cpu.fpsr)
                            };
                            let (exact, flags) = run(0);
                            assert_eq!(
                                run(FPSR_IXC),
                                (exact, flags | FPSR_IXC),
                                "{op:?} {size:?} fpcr {fpcr:#x} {a} {b} {c}"
                            );
                            let format = Format::of(size);
                            let bits = size_bits(size);
                            native += (0..lane_count(bits, true, false))
                                .filter(|&lane| {
                                    fast_vec_fp_lane(
                                        format,
                                        size,
                                        op,
                                        get_lane(n, bits, lane),
                                        get_lane(m, bits, lane),
                                        0,
                                    )
                                    .is_some()
                                })
                                .count();
                        }
                    }
                }
            }
        }
        // The fast path was taken, not only the exact one.
        assert!(native > 1000, "{native} native lanes");
    }

    /// FABD, FDIV, FMAX, FMIN and the float compares through the
    /// sticky-inexact fast path give the exact path's results and flags,
    /// with FPCR.FZ set and clear, in both sizes: signed zeros, equal
    /// values, cancellations, overflows, underflows and subnormals.
    #[test]
    fn fast_compares_and_selects_match_the_exact_path() {
        let values: [f64; 14] = [
            1.0, -2.5, 3.0e38, -3.0e38, 1.2e-38, 1.0e-40, 0.1, 7.0, -0.333, 0.0, -0.0, 1.5,
            1.0e-30, -1.0e30,
        ];
        let lanes = |values: [f64; 4], size: FpSize| match size {
            FpSize::S => values.iter().enumerate().fold(0u128, |acc, (lane, value)| {
                acc | u128::from((*value as f32).to_bits()) << (32 * lane)
            }),
            FpSize::D => u128::from(values[0].to_bits()) | u128::from(values[1].to_bits()) << 64,
        };
        let mut native = 0;
        for op in [
            VecFpOp::AbsDiff,
            VecFpOp::Div,
            VecFpOp::Max,
            VecFpOp::Min,
            VecFpOp::CmEq,
            VecFpOp::CmGe,
            VecFpOp::CmGt,
            VecFpOp::AcGe,
            VecFpOp::AcGt,
        ] {
            for size in [FpSize::S, FpSize::D] {
                for fpcr in [0, 1 << 24] {
                    for (index, &a) in values.iter().enumerate() {
                        for &b in &values {
                            let c = values[(index + 3) % values.len()];
                            let (n, m) = (lanes([a, b, c, a], size), lanes([b, a, b, a], size));
                            let run = |fpsr: u32| {
                                let mut cpu = Cpu {
                                    fpcr,
                                    fpsr,
                                    ..Cpu::default()
                                };
                                cpu.vectors[1] = n;
                                cpu.vectors[2] = m;
                                vec_fp(&mut cpu, op, size, true, false, 0, 1, 2).unwrap();
                                (cpu.vectors[0], cpu.fpsr)
                            };
                            let (exact, flags) = run(0);
                            assert_eq!(
                                run(FPSR_IXC),
                                (exact, flags | FPSR_IXC),
                                "{op:?} {size:?} fpcr {fpcr:#x} {a} {b} {c}"
                            );
                            let format = Format::of(size);
                            let bits = size_bits(size);
                            native += (0..lane_count(bits, true, false))
                                .filter(|&lane| {
                                    fast_vec_fp_lane(
                                        format,
                                        size,
                                        op,
                                        get_lane(n, bits, lane),
                                        get_lane(m, bits, lane),
                                        0,
                                    )
                                    .is_some()
                                })
                                .count();
                        }
                    }
                }
            }
        }
        assert!(native > 5000, "{native} native lanes");
    }

    /// The whole-vector fast path gives every lane the exact path's result
    /// and the exact path's flags (FPCR.FZ set, as games run).
    #[test]
    fn fast_vectors_match_the_exact_path() {
        let values = [
            1.0,
            -2.5,
            3.0e38,
            1.2e-38,
            0.1,
            7.0,
            -0.333,
            1.0e-20,
            0.0,
            -0.0,
            f32::from_bits(1),
            f32::from_bits(0x7f80_0001),
            f32::NAN,
            f32::INFINITY,
        ];
        let vector = |lanes: [f32; 4]| {
            lanes.iter().enumerate().fold(0u128, |acc, (lane, value)| {
                acc | u128::from(value.to_bits()) << (32 * lane)
            })
        };
        for op in [
            VecFpOp::Add,
            VecFpOp::Sub,
            VecFpOp::AbsDiff,
            VecFpOp::Mul,
            VecFpOp::Div,
            VecFpOp::MulAdd,
            VecFpOp::MulSub,
        ] {
            for (index, &a) in values.iter().enumerate() {
                for &b in &values {
                    let c = values[(index + 3) % values.len()];
                    let (n, m, d) = (
                        vector([a, b, c, a]),
                        vector([b, a, a, c]),
                        vector([c, c, b, b]),
                    );
                    let run = |fpsr: u32| {
                        let mut cpu = Cpu {
                            fpcr: 1 << 24,
                            fpsr,
                            ..Cpu::default()
                        };
                        cpu.vectors[1] = n;
                        cpu.vectors[2] = m;
                        cpu.vectors[0] = d;
                        vec_fp(&mut cpu, op, FpSize::S, true, false, 0, 1, 2).unwrap();
                        (cpu.vectors[0], cpu.fpsr)
                    };
                    // The exact lanes, starting without the sticky flag.
                    let (exact, flags) = run(0);
                    assert_eq!(
                        run(FPSR_IXC),
                        (exact, flags | FPSR_IXC),
                        "{op:?} {a} {b} {c}"
                    );
                    let by_element = |fpsr: u32| {
                        let mut cpu = Cpu {
                            fpcr: 1 << 24,
                            fpsr,
                            ..Cpu::default()
                        };
                        cpu.vectors[1] = n;
                        cpu.vectors[2] = m;
                        cpu.vectors[0] = d;
                        vec_fp_element(&mut cpu, op, FpSize::S, true, false, 0, 1, 2, 2).unwrap();
                        (cpu.vectors[0], cpu.fpsr)
                    };
                    let (exact, flags) = by_element(0);
                    let fast = by_element(FPSR_IXC);
                    assert_eq!(
                        fast,
                        (exact, flags | FPSR_IXC),
                        "{op:?} {a} {b} {c} element"
                    );
                }
            }
        }
    }

    /// `native_arith_lane`: every pair and triple of normal, smallest
    /// normal, denormal, zero, infinite, NaN, overflowing and underflowing
    /// values, in every FZ/DN mode: with FPSR.IXC set (the native lanes on)
    /// the result and flags are those of the exact path (IXC clear).
    /// `fp_compare`'s native path: every pair of special values, FCMP and
    /// FCMPE, with a register and with #0.0, in every FZ/DN mode, with and
    /// without IXC: NZCV and FPSR are the exact path's.
    #[test]
    fn compares_run_natively_as_the_exact_path() {
        let singles: &[u64] = &[
            0,
            0x8000_0000,
            1,
            0x807f_ffff,
            0x0080_0000,
            0x3f80_0000,
            0xbf80_0000,
            0x7f7f_ffff,
            0x7f80_0000,
            0xff80_0000,
            0x7f80_0001,
            0x7fc0_0000,
            0xffc0_1234,
            0x0000_0002,
        ];
        let doubles: &[u64] = &[
            0,
            0x8000_0000_0000_0000,
            1,
            0x800f_ffff_ffff_ffff,
            0x0010_0000_0000_0000,
            0x3ff0_0000_0000_0000,
            0xbff8_0000_0000_0000,
            0x7fef_ffff_ffff_ffff,
            0x7ff0_0000_0000_0000,
            0xfff0_0000_0000_0000,
            0x7ff0_0000_0000_0001,
            0x7ff8_0000_0000_0000,
            0x0000_0000_0000_0002,
        ];
        let mut native = 0u64;
        for (size, pool) in [(FpSize::S, singles), (FpSize::D, doubles)] {
            for signaling in [false, true] {
                for fpcr in [0, FPCR_FZ, FPCR_DN, FPCR_FZ | FPCR_DN] {
                    for fpsr in [0, FPSR_IXC] {
                        for &a in pool {
                            for b in pool.iter().map(|&b| Some(b)).chain([None]) {
                                let run = |exact: bool| {
                                    let mut cpu = Cpu {
                                        fpcr,
                                        fpsr,
                                        ..Cpu::default()
                                    };
                                    cpu.vectors[1] = u128::from(a);
                                    let rm = b.map(|b| {
                                        cpu.vectors[2] = u128::from(b);
                                        2
                                    });
                                    if exact {
                                        fp_compare_exact(&mut cpu, size, 1, rm, signaling).unwrap();
                                    } else {
                                        fp_compare(&mut cpu, size, 1, rm, signaling).unwrap();
                                    }
                                    (cpu.nzcv, cpu.fpsr)
                                };
                                assert_eq!(
                                    run(false),
                                    run(true),
                                    "{size:?} fcmpe {signaling} fpcr {fpcr:#x} fpsr {fpsr:#x}: {a:#x} {b:x?}"
                                );
                                let format = Format::of(size);
                                if !format.is_nan(a) && !b.is_some_and(|b| format.is_nan(b)) {
                                    native += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(native > 2_000, "{native}");
    }

    #[test]
    fn special_lanes_run_natively_as_the_exact_path() {
        let singles: &[u64] = &[
            0,
            0x8000_0000,
            1,
            0x807f_ffff,
            0x0080_0000,
            0x8080_0001,
            0x00ff_ffff,
            0x3f80_0000,
            0xbf80_0000,
            0x3fc0_0000,
            0x3f00_0000,
            0x3f7f_ffff,
            0x0c00_0000,
            0x7200_0000,
            0x7f7f_ffff,
            0xff7f_ffff,
            0x7f80_0000,
            0xff80_0000,
            0x7f80_0001,
            0x7fc0_0000,
            0xffc0_1234,
        ];
        let doubles: &[u64] = &[
            0,
            0x8000_0000_0000_0000,
            1,
            0x800f_ffff_ffff_ffff,
            0x0010_0000_0000_0000,
            0x001f_ffff_ffff_ffff,
            0x3ff0_0000_0000_0000,
            0xbff8_0000_0000_0000,
            0x3fe0_0000_0000_0000,
            0x3fef_ffff_ffff_ffff,
            0x2000_0000_0000_0000,
            0x6000_0000_0000_0000,
            0x7fef_ffff_ffff_ffff,
            0x7ff0_0000_0000_0000,
            0xfff0_0000_0000_0000,
            0x7ff0_0000_0000_0001,
            0x7ff8_0000_0000_0000,
        ];
        let ops = [
            VecFpOp::Add,
            VecFpOp::Sub,
            VecFpOp::Mul,
            VecFpOp::Div,
            VecFpOp::AbsDiff,
            VecFpOp::MulExtended,
            VecFpOp::MulAdd,
            VecFpOp::MulSub,
        ];
        let mut native = 0u64;
        for (size, pool) in [(FpSize::S, singles), (FpSize::D, doubles)] {
            for op in ops {
                let fused = matches!(op, VecFpOp::MulAdd | VecFpOp::MulSub);
                let addends: &[u64] = if fused { pool } else { &[0] };
                for fpcr in [0, FPCR_FZ, FPCR_DN, FPCR_FZ | FPCR_DN] {
                    for &a in pool {
                        for &b in pool {
                            for &d in addends {
                                let run = |fpsr| {
                                    let mut cpu = Cpu {
                                        fpcr,
                                        fpsr,
                                        ..Cpu::default()
                                    };
                                    let value =
                                        vec_fp_lane_exact(&mut cpu, op, size, a, b, d).unwrap();
                                    (value, cpu.fpsr)
                                };
                                let (exact, flags) = run(0);
                                assert_eq!(
                                    run(FPSR_IXC),
                                    (exact, flags | FPSR_IXC),
                                    "{op:?} {size:?} fpcr {fpcr:#x}: {a:#x} {b:#x} {d:#x}"
                                );
                                // Count what the native lanes take (no flag
                                // beyond IDC).
                                let mut cpu = Cpu {
                                    fpcr,
                                    fpsr: FPSR_IXC,
                                    ..Cpu::default()
                                };
                                let mut fp = Fp::new(&mut cpu, size).unwrap();
                                let arith = match op {
                                    VecFpOp::Add => Some(Arith::Add),
                                    VecFpOp::Sub | VecFpOp::AbsDiff => Some(Arith::Sub),
                                    VecFpOp::Mul => Some(Arith::Mul),
                                    VecFpOp::Div => Some(Arith::Div),
                                    VecFpOp::MulAdd => Some(Arith::Fused(false, false)),
                                    VecFpOp::MulSub => Some(Arith::Fused(true, false)),
                                    _ => None,
                                };
                                if let Some(arith) = arith
                                    && native_arith_lane(&mut fp, arith, a, b, d).is_some()
                                {
                                    native += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        // The scalar fused forms (FNMADD, FNMSUB negate the addend too).
        for (size, pool) in [(FpSize::S, singles), (FpSize::D, doubles)] {
            for op in [
                FpTernaryOp::MulAdd,
                FpTernaryOp::MulSub,
                FpTernaryOp::NegMulAdd,
                FpTernaryOp::NegMulSub,
            ] {
                for fpcr in [0, FPCR_FZ, FPCR_DN, FPCR_FZ | FPCR_DN] {
                    for &a in pool {
                        for &b in pool {
                            for &d in pool {
                                let run = |fpsr| {
                                    let mut cpu = Cpu {
                                        fpcr,
                                        fpsr,
                                        ..Cpu::default()
                                    };
                                    cpu.vectors[1] = u128::from(a);
                                    cpu.vectors[2] = u128::from(b);
                                    cpu.vectors[3] = u128::from(d);
                                    fp_ternary(&mut cpu, op, size, 0, 1, 2, 3).unwrap();
                                    (cpu.vectors[0], cpu.fpsr)
                                };
                                let (exact, flags) = run(0);
                                assert_eq!(
                                    run(FPSR_IXC),
                                    (exact, flags | FPSR_IXC),
                                    "{op:?} {size:?} fpcr {fpcr:#x}: {a:#x} {b:#x} {d:#x}"
                                );
                            }
                        }
                    }
                }
            }
        }
        println!("{native} native lanes");
        // The native lanes take a good share, special operands included.
        assert!(native > 20_000, "{native}");
    }

    #[test]
    fn fused_element_lanes_keep_exact_flags_with_exceptional_inputs() {
        let samples = [
            0,
            0x8000_0000,
            1,
            0x0080_0000,
            0x3f00_0000,
            0x3f80_0000,
            0xbf80_0000,
            0x7f7f_ffff,
            0x7f80_0000,
            0x7f80_0001,
            0x7fc0_7331,
        ];
        let pack = |lanes: [u32; 4]| {
            lanes
                .into_iter()
                .enumerate()
                .fold(0, |value, (lane, bits)| {
                    value | u128::from(bits) << (lane * 32)
                })
        };
        for op in [VecFpOp::MulAdd, VecFpOp::MulSub] {
            for fpcr in [0, FPCR_FZ, FPCR_DN, FPCR_FZ | FPCR_DN] {
                for (index, &a) in samples.iter().enumerate() {
                    for &b in &samples {
                        let n = pack([a, b, samples[(index + 3) % samples.len()], a]);
                        let d = pack([b, 0xbf80_0000, 0x8000_0000, a]);
                        let m = pack([0x7f80_0001, 0, b, 1]);
                        let run = |fpsr| {
                            let mut cpu = Cpu {
                                fpcr,
                                fpsr,
                                ..Cpu::default()
                            };
                            cpu.vectors[..3].copy_from_slice(&[d, n, m]);
                            vec_fp_element(&mut cpu, op, FpSize::S, true, false, 0, 1, 2, 2)
                                .unwrap();
                            (cpu.vectors[0], cpu.fpsr)
                        };
                        let (reference, flags) = run(0);
                        assert_eq!(run(FPSR_IXC), (reference, flags | FPSR_IXC));
                    }
                }
            }
        }
    }

    /// With FPSR.IXC set, the fast path must give the exact path's result
    /// and leave the flags as the exact path would (FPCR.FZ set, as games
    /// run).
    #[test]
    fn fast_arithmetic_matches_the_exact_path() {
        let values: [f32; 14] = [
            1.0, -2.5, 3.0e38, -3.0e38, 1.2e-38, 1.5e-38, 0.1, 7.0, -0.333, 65504.0, 1.0e-20,
            -9.0e20, 0.0, -0.0,
        ];
        for op in [
            FpBinaryOp::Add,
            FpBinaryOp::Sub,
            FpBinaryOp::Mul,
            FpBinaryOp::Div,
        ] {
            for a in values {
                for b in values {
                    let run = |fpsr: u32| {
                        let mut cpu = Cpu {
                            fpcr: 1 << 24,
                            fpsr,
                            ..Cpu::default()
                        };
                        cpu.vectors[1] = u128::from(a.to_bits());
                        cpu.vectors[2] = u128::from(b.to_bits());
                        fp_binary(&mut cpu, op, FpSize::S, 0, 1, 2).unwrap();
                        (cpu.vectors[0], cpu.fpsr)
                    };
                    // The exact path from the same sticky flag: identical.
                    let mut cpu = Cpu {
                        fpcr: 1 << 24,
                        fpsr: FPSR_IXC,
                        ..Cpu::default()
                    };
                    cpu.vectors[1] = u128::from(a.to_bits());
                    cpu.vectors[2] = u128::from(b.to_bits());
                    let mut fp = Fp::new(&mut cpu, FpSize::S).unwrap();
                    fp.cpu.fpsr = 0;
                    let exact =
                        binary_lane(&mut fp, op, u64::from(a.to_bits()), u64::from(b.to_bits()));
                    let exact_flags = cpu.fpsr | FPSR_IXC;
                    assert_eq!(
                        run(FPSR_IXC),
                        (u128::from(exact as u32), exact_flags),
                        "{op:?} {a} {b}"
                    );
                }
            }
        }
    }

    /// `fp_binary`'s and `fp_ternary`'s inline paths: every operation on
    /// every pair (and, fused, triple) of special and boundary values, in
    /// every FZ/DN mode (and one directed rounding), with and without IXC:
    /// the outcome (a trap or not), result and FPSR are the exact path's.
    #[test]
    fn fast_modes_match_the_exact_path() {
        let singles: &[u64] = &[
            0,
            0x8000_0000,
            1,
            0x807f_ffff,
            0x0040_0000,
            0x0080_0000,
            0x0080_0001,
            0x3f80_0000,
            0xbfc0_0000,
            0x3f80_0001,
            0x1f80_0000,
            0x2000_0001,
            0x7f7f_ffff,
            0x7f80_0000,
            0xff80_0000,
            0x7fc0_0000,
            0x7f80_0001,
        ];
        let doubles: &[u64] = &[
            0,
            0x8000_0000_0000_0000,
            1,
            0x800f_ffff_ffff_ffff,
            0x0010_0000_0000_0000,
            0x0010_0000_0000_0001,
            0x3ff0_0000_0000_0000,
            0xbff8_0000_0000_0000,
            0x3ff0_0000_0000_0001,
            0x1ff0_0000_0000_0000,
            0x2000_0000_0000_0001,
            0x7fef_ffff_ffff_ffff,
            0x7ff0_0000_0000_0000,
            0x7ff8_0000_0000_0000,
        ];
        let setup = |fpcr: u32, fpsr: u32, values: &[u64]| {
            let mut cpu = Cpu {
                fpcr,
                fpsr,
                ..Cpu::default()
            };
            for (i, &value) in values.iter().enumerate() {
                cpu.vectors[i + 1] = u128::from(value);
            }
            cpu
        };
        for (size, pool) in [(FpSize::S, singles), (FpSize::D, doubles)] {
            // Round toward +inf (RMODE 1) traps: the inline path must not
            // take it.
            for fpcr in [0, FPCR_FZ, FPCR_DN, FPCR_FZ | FPCR_DN, FPCR_FZ | 1 << 22] {
                for fpsr in [0, FPSR_IXC] {
                    for &a in pool {
                        for &b in pool {
                            for op in [
                                FpBinaryOp::Add,
                                FpBinaryOp::Sub,
                                FpBinaryOp::Mul,
                                FpBinaryOp::Div,
                            ] {
                                let mut inline = setup(fpcr, fpsr, &[a, b]);
                                let inline_ok = fp_binary(&mut inline, op, size, 0, 1, 2).is_ok();
                                let mut exact = setup(fpcr, fpsr, &[a, b]);
                                let exact_ok =
                                    fp_binary_exact(&mut exact, op, size, 0, 1, 2).is_ok();
                                assert_eq!(
                                    (inline_ok, inline.vectors[0], inline.fpsr),
                                    (exact_ok, exact.vectors[0], exact.fpsr),
                                    "{size:?} {op:?} fpcr {fpcr:#x} fpsr {fpsr:#x}: {a:#x} {b:#x}"
                                );
                            }
                            for &c in pool {
                                for op in [
                                    FpTernaryOp::MulAdd,
                                    FpTernaryOp::MulSub,
                                    FpTernaryOp::NegMulAdd,
                                    FpTernaryOp::NegMulSub,
                                ] {
                                    let mut inline = setup(fpcr, fpsr, &[a, b, c]);
                                    let inline_ok =
                                        fp_ternary(&mut inline, op, size, 0, 1, 2, 3).is_ok();
                                    let mut exact = setup(fpcr, fpsr, &[a, b, c]);
                                    let exact_ok =
                                        fp_ternary_exact(&mut exact, op, size, 0, 1, 2, 3).is_ok();
                                    assert_eq!(
                                        (inline_ok, inline.vectors[0], inline.fpsr),
                                        (exact_ok, exact.vectors[0], exact.fpsr),
                                        "{size:?} {op:?} fpcr {fpcr:#x} fpsr {fpsr:#x}: {a:#x} {b:#x} {c:#x}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// The flags of conversions, square roots and FRINTX as the Arm
    /// pseudocode raises them (FPRoundBase, FPToFixed, FPRoundInt, FPSqrt),
    /// with FPSR clear before each: the result and FPSR bit for bit, through
    /// the helpers (fast path and all) and the exact paths alike.
    #[test]
    fn conversion_and_root_flags_are_arms() {
        let d = |x: f64| x.to_bits();
        let s = |x: f32| u64::from(x.to_bits());
        let below_single_normal = f64::from(f32::MIN_POSITIVE) * (1.0 - 2f64.powi(-30));
        // FCVT Sd, Dn: (fpcr, operand, result, fpsr).
        type Convert = (u32, u64, u64, u32);
        type ToInt = (u32, FpSize, u64, bool, u8, Rounding, u64, u32);
        type Unary = (u32, FpSize, FpUnaryOp, u64, u64, u32);
        type FromInt = (u8, FpSize, bool, u64, u64, u32);
        let narrow: &[Convert] = &[
            (0, d(1.0), s(1.0), 0),
            (0, d(0.1), s(0.1), FPSR_IXC),
            (0, d(-0.0), s(-0.0), 0),
            (0, d(1.0e39), s(f32::INFINITY), FPSR_OFC | FPSR_IXC),
            (0, d(-1.0e39), s(f32::NEG_INFINITY), FPSR_OFC | FPSR_IXC),
            (0, d(f64::INFINITY), s(f32::INFINITY), 0),
            (0, d(1.0e-40), s(1.0e-40), FPSR_UFC | FPSR_IXC),
            (0, d(2f64.powi(-130)), u64::from(1u32 << 19), 0),
            (0, d(below_single_normal), 0x0080_0000, FPSR_UFC | FPSR_IXC),
            (0, d(1.0e-50), 0, FPSR_UFC | FPSR_IXC),
            (FPCR_FZ, d(0.1), s(0.1), FPSR_IXC),
            (FPCR_FZ, d(-1.0e-40), s(-0.0), FPSR_UFC),
            (FPCR_FZ, d(2f64.powi(-130)), 0, FPSR_UFC),
            (FPCR_FZ, d(below_single_normal), 0, FPSR_UFC),
            (FPCR_FZ, 1, 0, FPSR_IDC),
            (FPCR_FZ, d(f64::MAX), s(f32::INFINITY), FPSR_OFC | FPSR_IXC),
        ];
        // FCVT Dd, Sn: exact.
        let widen: &[Convert] = &[
            (0, s(0.1), d(f64::from(0.1f32)), 0),
            (0, 1, d(2f64.powi(-149)), 0),
            (FPCR_FZ, 0x8000_0001, d(-0.0), FPSR_IDC),
        ];
        let run = |fpcr: u32, value: u64, exact: bool, f: &dyn Fn(&mut Cpu, bool)| {
            let mut cpu = Cpu {
                fpcr,
                ..Cpu::default()
            };
            cpu.vectors[1] = u128::from(value);
            f(&mut cpu, exact);
            cpu
        };
        for exact in [false, true] {
            for (to, cases) in [(FpSize::S, narrow), (FpSize::D, widen)] {
                let from = if to == FpSize::S {
                    FpSize::D
                } else {
                    FpSize::S
                };
                for &(fpcr, value, result, fpsr) in cases {
                    let cpu = run(fpcr, value, exact, &|cpu, exact| {
                        if exact {
                            fp_convert_exact(cpu, 0, 1, from, to).unwrap();
                        } else {
                            fp_convert(cpu, 0, 1, from, to).unwrap();
                        }
                    });
                    assert_eq!(
                        (cpu.vectors[0] as u64, cpu.fpsr),
                        (result, fpsr),
                        "fcvt {from:?} to {to:?} fpcr {fpcr:#x} {value:#x} exact {exact}"
                    );
                }
            }
            // FCVT{N,Z}{S,U} to a general register: (fpcr, size, operand,
            // signed, bits, rounding, result, fpsr).
            let to_int: &[ToInt] = &[
                (0, FpSize::D, d(1.5), true, 32, Rounding::Zero, 1, FPSR_IXC),
                (0, FpSize::D, d(2.0), true, 32, Rounding::Zero, 2, 0),
                (
                    0,
                    FpSize::D,
                    d(-2.5),
                    true,
                    64,
                    Rounding::Nearest,
                    (-2i64) as u64,
                    FPSR_IXC,
                ),
                (
                    0,
                    FpSize::D,
                    d(3.0e9),
                    true,
                    32,
                    Rounding::Zero,
                    0x7fff_ffff,
                    FPSR_IOC,
                ),
                (
                    0,
                    FpSize::D,
                    d(-1.0),
                    false,
                    32,
                    Rounding::Zero,
                    0,
                    FPSR_IOC,
                ),
                (
                    0,
                    FpSize::D,
                    d(-0.5),
                    false,
                    32,
                    Rounding::Zero,
                    0,
                    FPSR_IXC,
                ),
                (
                    0,
                    FpSize::D,
                    d(f64::NAN),
                    true,
                    64,
                    Rounding::Zero,
                    0,
                    FPSR_IOC,
                ),
                (0, FpSize::D, 1, true, 64, Rounding::Zero, 0, FPSR_IXC),
                (FPCR_FZ, FpSize::D, 1, true, 64, Rounding::Plus, 0, FPSR_IDC),
                (0, FpSize::D, 1, true, 64, Rounding::Plus, 1, FPSR_IXC),
                (
                    0,
                    FpSize::S,
                    s(16_777_216.0),
                    false,
                    64,
                    Rounding::Zero,
                    16_777_216,
                    0,
                ),
                (0, FpSize::S, s(0.75), true, 32, Rounding::Away, 1, FPSR_IXC),
            ];
            for &(fpcr, size, value, signed, bits, rounding, result, fpsr) in to_int {
                let cpu = run(fpcr, value, exact, &|cpu, exact| {
                    if exact {
                        fp_to_int_exact(cpu, 0, value, bits, size, signed, rounding).unwrap();
                    } else {
                        fp_to_int(cpu, 0, 1, bits, size, signed, rounding).unwrap();
                    }
                });
                assert_eq!(
                    (cpu.regs[0], cpu.fpsr),
                    (result, fpsr),
                    "fcvt {rounding:?} {size:?} {value:#x} exact {exact}"
                );
            }
            // FSQRT and FRINT: (fpcr, size, op, operand, result, fpsr).
            let unary: &[Unary] = &[
                (0, FpSize::D, FpUnaryOp::Sqrt, d(4.0), d(2.0), 0),
                (
                    0,
                    FpSize::D,
                    FpUnaryOp::Sqrt,
                    d(2.0),
                    d(2f64.sqrt()),
                    FPSR_IXC,
                ),
                (
                    0,
                    FpSize::S,
                    FpUnaryOp::Sqrt,
                    s(2.0),
                    s(2f32.sqrt()),
                    FPSR_IXC,
                ),
                (0, FpSize::S, FpUnaryOp::Sqrt, s(0.25), s(0.5), 0),
                (
                    0,
                    FpSize::D,
                    FpUnaryOp::Sqrt,
                    1,
                    d(f64::from_bits(486 << 52)),
                    0,
                ),
                (
                    0,
                    FpSize::D,
                    FpUnaryOp::Sqrt,
                    2,
                    d(f64::from_bits(2).sqrt()),
                    FPSR_IXC,
                ),
                (0, FpSize::D, FpUnaryOp::Sqrt, d(-0.0), d(-0.0), 0),
                (
                    0,
                    FpSize::D,
                    FpUnaryOp::Sqrt,
                    d(f64::INFINITY),
                    d(f64::INFINITY),
                    0,
                ),
                (FPCR_FZ, FpSize::D, FpUnaryOp::Sqrt, 2, 0, FPSR_IDC),
                (
                    0,
                    FpSize::D,
                    FpUnaryOp::RoundExact,
                    d(1.5),
                    d(2.0),
                    FPSR_IXC,
                ),
                (0, FpSize::D, FpUnaryOp::RoundExact, d(2.0), d(2.0), 0),
                (
                    0,
                    FpSize::S,
                    FpUnaryOp::RoundExact,
                    s(-0.25),
                    s(-0.0),
                    FPSR_IXC,
                ),
                (
                    0,
                    FpSize::D,
                    FpUnaryOp::Round(Rounding::Nearest),
                    d(1.5),
                    d(2.0),
                    0,
                ),
                (
                    0,
                    FpSize::S,
                    FpUnaryOp::Round(Rounding::Minus),
                    s(-0.25),
                    s(-1.0),
                    0,
                ),
            ];
            for &(fpcr, size, op, value, result, fpsr) in unary {
                let cpu = run(fpcr, value, exact, &|cpu, exact| {
                    if exact {
                        fp_unary_exact(cpu, op, size, 0, 1).unwrap();
                    } else {
                        fp_unary(cpu, op, size, 0, 1).unwrap();
                    }
                });
                assert_eq!(
                    (cpu.vectors[0] as u64, cpu.fpsr),
                    (result, fpsr),
                    "{op:?} {size:?} {value:#x} exact {exact}"
                );
            }
        }
        // SCVTF and UCVTF: (gp bits, size, signed, integer, result, fpsr).
        let from_int: &[FromInt] = &[
            (32, FpSize::S, true, 16_777_216, s(16_777_216.0), 0),
            (32, FpSize::S, true, 16_777_217, s(16_777_216.0), FPSR_IXC),
            (
                64,
                FpSize::D,
                true,
                (1 << 53) + 1,
                d(9_007_199_254_740_992.0),
                FPSR_IXC,
            ),
            (
                64,
                FpSize::D,
                false,
                u64::MAX,
                d(18_446_744_073_709_551_616.0),
                FPSR_IXC,
            ),
            (64, FpSize::S, true, (-3i64) as u64, s(-3.0), 0),
            (
                32,
                FpSize::D,
                false,
                u64::from(u32::MAX),
                d(4_294_967_295.0),
                0,
            ),
            (
                32,
                FpSize::S,
                true,
                u64::from(i32::MAX as u32),
                s(2_147_483_648.0),
                FPSR_IXC,
            ),
            (
                32,
                FpSize::S,
                false,
                u64::from(u32::MAX),
                s(4_294_967_296.0),
                FPSR_IXC,
            ),
            (
                64,
                FpSize::S,
                true,
                i64::MAX as u64,
                s(9_223_372_036_854_775_808.0),
                FPSR_IXC,
            ),
            (
                64,
                FpSize::D,
                true,
                i64::MAX as u64,
                d(9_223_372_036_854_775_808.0),
                FPSR_IXC,
            ),
            (
                64,
                FpSize::D,
                true,
                i64::MIN as u64,
                d(-9_223_372_036_854_775_808.0),
                0,
            ),
            (
                64,
                FpSize::D,
                false,
                1 << 63,
                d(9_223_372_036_854_775_808.0),
                0,
            ),
            (
                64,
                FpSize::S,
                false,
                u64::MAX,
                s(18_446_744_073_709_551_616.0),
                FPSR_IXC,
            ),
        ];
        for &(bits, size, signed, integer, result, fpsr) in from_int {
            let mut cpu = Cpu::default();
            cpu.regs[1] = integer;
            int_to_fp(&mut cpu, 0, 1, bits, size, signed).unwrap();
            assert_eq!(
                (cpu.vectors[0] as u64, cpu.fpsr),
                (result, fpsr),
                "scvtf {integer:#x}"
            );
        }
        // The vector forms share the root's and the integer lane's rules.
        let mut cpu = Cpu::default();
        cpu.vectors[1] = u128::from(d(2.0)) | u128::from(d(4.0)) << 64;
        vec_fp_unary(
            &mut cpu,
            VecFpUnaryOp::Sqrt,
            FpSize::D,
            true,
            false,
            0,
            1,
            0,
        )
        .unwrap();
        assert_eq!(cpu.fpsr, FPSR_IXC, "fsqrt 2d");
        let mut cpu = Cpu::default();
        cpu.vectors[1] = u128::from(d(4.0));
        vec_fp_unary(
            &mut cpu,
            VecFpUnaryOp::Sqrt,
            FpSize::D,
            false,
            true,
            0,
            1,
            0,
        )
        .unwrap();
        assert_eq!(cpu.fpsr, 0, "fsqrt d exact");
        let mut cpu = Cpu::default();
        cpu.vectors[1] = u128::from(d(2.5));
        vec_fp_unary(
            &mut cpu,
            VecFpUnaryOp::ToSigned(Rounding::Zero),
            FpSize::D,
            false,
            true,
            0,
            1,
            0,
        )
        .unwrap();
        assert_eq!((cpu.vectors[0] as u64, cpu.fpsr), (2, FPSR_IXC), "fcvtzs d");
        let mut cpu = Cpu::default();
        cpu.vectors[1] = u128::from(d(2.5));
        cpu.fpcr = 0;
        fp_to_fixed(&mut cpu, 0, 1, 64, FpSize::D, true, 1).unwrap();
        assert_eq!((cpu.regs[0], cpu.fpsr), (5, 0), "fcvtzs #1 exact");
        let mut cpu = Cpu::default();
        cpu.vectors[1] = u128::from(d(2.3));
        fp_to_fixed(&mut cpu, 0, 1, 64, FpSize::D, true, 1).unwrap();
        assert_eq!((cpu.regs[0], cpu.fpsr), (4, FPSR_IXC), "fcvtzs #1 inexact");
    }

    #[test]
    fn narrowing_matches_exact_at_single_precision_rounding_boundaries() {
        for exponent in 1..=254u32 {
            for fraction in [0, 1, 0x007f_fffe, 0x007f_ffff] {
                let base = f64::from(f32::from_bits((exponent << 23) | fraction)).to_bits();
                for offset in [-1, 0, 1, (1 << 28) - 1, 1 << 28, (1 << 28) + 1] {
                    for sign in [0, 1u64 << 63] {
                        let mut cpu = Cpu {
                            fpcr: FPCR_FZ,
                            fpsr: FPSR_QC,
                            ..Cpu::default()
                        };
                        cpu.vectors[1] =
                            u128::from(base.wrapping_add_signed(offset) | sign) | (u128::MAX << 64);
                        let mut exact = cpu.clone();
                        fp_convert_exact(&mut exact, 1, 1, FpSize::D, FpSize::S).unwrap();
                        fp_convert(&mut cpu, 1, 1, FpSize::D, FpSize::S).unwrap();
                        assert_eq!(cpu, exact);
                    }
                }
            }
        }
    }

    /// The fast paths of `fp_unary` (FSQRT, FRINT*), `fp_convert` and
    /// `fp_to_int`: special, boundary and range-edge values of both sizes, in
    /// FPCR 0, FZ, DN, FZ+DN and FZ with a directed rounding (a trap), with
    /// and without IXC: the trap or not, the result and FPSR are the exact
    /// path's.
    #[test]
    fn unary_and_conversion_fast_paths_match_the_exact_path() {
        let mut singles: Vec<u64> = vec![
            0,
            0x8000_0000,
            1,
            0x807f_ffff,
            0x0040_0000,
            0x0080_0000,
            0x7f7f_ffff,
            0x7f80_0000,
            0xff80_0000,
            0x7fc0_0000,
            0xffc0_1234,
            0x7f80_0001,
            0xff80_0001,
        ];
        let mut doubles: Vec<u64> = vec![
            0,
            0x8000_0000_0000_0000,
            1,
            0x800f_ffff_ffff_ffff,
            0x0010_0000_0000_0000,
            0x7fef_ffff_ffff_ffff,
            0x7ff0_0000_0000_0000,
            0xfff0_0000_0000_0000,
            0x7ff8_0000_0000_0000,
            0x7ff0_0000_0000_0001,
        ];
        let numbers: [f64; 31] = [
            0.5,
            -0.5,
            1.5,
            -1.5,
            2.5,
            -2.5,
            1.0,
            -1.0,
            0.25,
            3.75,
            -7.5,
            2.0,
            2_147_483_647.0,
            2_147_483_647.5,
            2_147_483_648.0,
            -2_147_483_648.0,
            -2_147_483_648.5,
            -2_147_483_649.0,
            4_294_967_295.0,
            4_294_967_295.5,
            4_294_967_296.0,
            9_223_372_036_854_775_808.0,
            -9_223_372_036_854_775_808.0,
            9_223_372_036_854_774_784.0,
            18_446_744_073_709_551_616.0,
            18_446_744_073_709_549_568.0,
            1.0e39,
            -1.0e39,
            1.0e-40,
            1.0e-50,
            3.402_823_567_797_336_6e38,
        ];
        for x in numbers {
            doubles.push(x.to_bits());
            singles.push(u64::from((x as f32).to_bits()));
        }
        singles.push(u64::from(1.0e-39f32.to_bits()));
        singles.push(u64::from(16_777_217.0f32.to_bits()));
        let roundings = [
            Rounding::Nearest,
            Rounding::Plus,
            Rounding::Minus,
            Rounding::Zero,
            Rounding::Away,
        ];
        let mut unary_ops = vec![FpUnaryOp::Sqrt, FpUnaryOp::RoundExact];
        unary_ops.extend(roundings.map(FpUnaryOp::Round));
        for (size, pool) in [(FpSize::S, &singles), (FpSize::D, &doubles)] {
            for fpcr in [0, FPCR_FZ, FPCR_DN, FPCR_FZ | FPCR_DN, FPCR_FZ | 1 << 22] {
                for fpsr in [0, FPSR_IXC] {
                    for &value in pool.iter() {
                        let setup = || {
                            let mut cpu = Cpu {
                                fpcr,
                                fpsr,
                                ..Cpu::default()
                            };
                            cpu.vectors[1] = u128::from(value);
                            cpu.vectors[0] = u128::MAX;
                            cpu.regs[0] = u64::MAX;
                            cpu
                        };
                        let context = format!("{size:?} fpcr {fpcr:#x} fpsr {fpsr:#x}: {value:#x}");
                        for &op in &unary_ops {
                            let (mut fast, mut exact) = (setup(), setup());
                            let fast_ok = fp_unary(&mut fast, op, size, 0, 1).is_ok();
                            let exact_ok = fp_unary_exact(&mut exact, op, size, 0, 1).is_ok();
                            assert_eq!(
                                (fast_ok, fast.vectors[0], fast.fpsr),
                                (exact_ok, exact.vectors[0], exact.fpsr),
                                "{op:?} {context}"
                            );
                        }
                        let to = match size {
                            FpSize::S => FpSize::D,
                            FpSize::D => FpSize::S,
                        };
                        let (mut fast, mut exact) = (setup(), setup());
                        let fast_ok = fp_convert(&mut fast, 0, 1, size, to).is_ok();
                        let exact_ok = fp_convert_exact(&mut exact, 0, 1, size, to).is_ok();
                        assert_eq!(
                            (fast_ok, fast.vectors[0], fast.fpsr),
                            (exact_ok, exact.vectors[0], exact.fpsr),
                            "fcvt to {to:?} {context}"
                        );
                        for signed in [false, true] {
                            for gp_bits in [32, 64] {
                                for rounding in roundings {
                                    let (mut fast, mut exact) = (setup(), setup());
                                    let fast_ok =
                                        fp_to_int(&mut fast, 0, 1, gp_bits, size, signed, rounding)
                                            .is_ok();
                                    let exact_ok = fp_to_int_exact(
                                        &mut exact, 0, value, gp_bits, size, signed, rounding,
                                    )
                                    .is_ok();
                                    assert_eq!(
                                        (fast_ok, fast.regs[0], fast.fpsr),
                                        (exact_ok, exact.regs[0], exact.fpsr),
                                        "fcvt {rounding:?} signed {signed} {gp_bits} {context}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn default_mode_arithmetic_matches_the_exact_path() {
        // FPCR 0 (no flushing) with IXC set takes `fp_binary`'s native
        // path: a tiny product or quotient must still raise UFC.
        let values: [f32; 12] = [
            1.0, -2.5, 3.0e38, 1.2e-38, 1.5e-38, 0.1, -0.333, 1.0e-20, 1.0e-30, 1.0e-45, 0.0, -0.0,
        ];
        for op in [
            FpBinaryOp::Add,
            FpBinaryOp::Sub,
            FpBinaryOp::Mul,
            FpBinaryOp::Div,
        ] {
            for a in values {
                for b in values {
                    let mut cpu = Cpu {
                        fpsr: FPSR_IXC,
                        ..Cpu::default()
                    };
                    cpu.vectors[1] = u128::from(a.to_bits());
                    cpu.vectors[2] = u128::from(b.to_bits());
                    fp_binary(&mut cpu, op, FpSize::S, 0, 1, 2).unwrap();
                    let fast = (cpu.vectors[0], cpu.fpsr);
                    let mut cpu = Cpu {
                        fpsr: FPSR_IXC,
                        ..Cpu::default()
                    };
                    cpu.vectors[1] = u128::from(a.to_bits());
                    cpu.vectors[2] = u128::from(b.to_bits());
                    fp_binary_exact(&mut cpu, op, FpSize::S, 0, 1, 2).unwrap();
                    assert_eq!(fast, (cpu.vectors[0], cpu.fpsr), "{op:?} {a} {b}");
                }
            }
        }
    }
}

// Exported entry points (see `echora_guest::simd`).

#[unsafe(no_mangle)]
pub fn __echora_simd_fp_unary(
    cpu: &mut Cpu,
    op: FpUnaryOp,
    size: FpSize,
    rd: u8,
    rn: u8,
) -> Result<(), Trap> {
    fp_unary(cpu, op, size, rd, rn)
}

#[unsafe(no_mangle)]
pub fn __echora_simd_fp_convert(
    cpu: &mut Cpu,
    rd: u8,
    rn: u8,
    from: FpSize,
    to: FpSize,
) -> Result<(), Trap> {
    fp_convert(cpu, rd, rn, from, to)
}

#[unsafe(no_mangle)]
pub fn __echora_simd_fp_binary(
    cpu: &mut Cpu,
    op: FpBinaryOp,
    size: FpSize,
    rd: u8,
    rn: u8,
    rm: u8,
) -> Result<(), Trap> {
    fp_binary(cpu, op, size, rd, rn, rm)
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub fn __echora_simd_fp_ternary(
    cpu: &mut Cpu,
    op: FpTernaryOp,
    size: FpSize,
    rd: u8,
    rn: u8,
    rm: u8,
    ra: u8,
) -> Result<(), Trap> {
    fp_ternary(cpu, op, size, rd, rn, rm, ra)
}

#[unsafe(no_mangle)]
pub fn __echora_simd_fp_compare(
    cpu: &mut Cpu,
    size: FpSize,
    rn: u8,
    rm: Option<u8>,
    signaling: bool,
) -> Result<(), Trap> {
    fp_compare(cpu, size, rn, rm, signaling)
}

#[unsafe(no_mangle)]
pub fn __echora_simd_fp_conditional_compare(
    cpu: &mut Cpu,
    size: FpSize,
    rn: u8,
    rm: u8,
    condition: u8,
    nzcv: u8,
    signaling: bool,
) -> Result<(), Trap> {
    fp_conditional_compare(cpu, size, rn, rm, condition, nzcv, signaling)
}

#[unsafe(no_mangle)]
pub fn __echora_simd_fp_select(cpu: &mut Cpu, size: FpSize, rd: u8, rn: u8, rm: u8, condition: u8) {
    fp_select(cpu, size, rd, rn, rm, condition)
}

#[unsafe(no_mangle)]
pub fn __echora_simd_fp_move_immediate(cpu: &mut Cpu, size: FpSize, rd: u8, bits: u64) {
    fp_move_immediate(cpu, size, rd, bits)
}

#[unsafe(no_mangle)]
pub fn __echora_simd_fp_move_to_general(cpu: &mut Cpu, rd: u8, rn: u8, bits: u8, upper: bool) {
    fp_move_to_general(cpu, rd, rn, bits, upper)
}

#[unsafe(no_mangle)]
pub fn __echora_simd_fp_move_from_general(cpu: &mut Cpu, rd: u8, rn: u8, bits: u8, upper: bool) {
    fp_move_from_general(cpu, rd, rn, bits, upper)
}

#[unsafe(no_mangle)]
pub fn __echora_simd_int_to_fp(
    cpu: &mut Cpu,
    rd: u8,
    rn: u8,
    gp_bits: u8,
    size: FpSize,
    signed: bool,
) -> Result<(), Trap> {
    int_to_fp(cpu, rd, rn, gp_bits, size, signed)
}

#[unsafe(no_mangle)]
pub fn __echora_simd_simd_int_to_fp(
    cpu: &mut Cpu,
    rd: u8,
    rn: u8,
    size: FpSize,
    signed: bool,
) -> Result<(), Trap> {
    simd_int_to_fp(cpu, rd, rn, size, signed)
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub fn __echora_simd_fp_to_int(
    cpu: &mut Cpu,
    rd: u8,
    rn: u8,
    gp_bits: u8,
    size: FpSize,
    signed: bool,
    rounding: Rounding,
) -> Result<(), Trap> {
    fp_to_int(cpu, rd, rn, gp_bits, size, signed, rounding)
}

#[unsafe(no_mangle)]
pub fn __echora_simd_move_immediate(cpu: &mut Cpu, rd: u8, value: u128) {
    move_immediate(cpu, rd, value)
}

#[unsafe(no_mangle)]
pub fn __echora_simd_modify_immediate(cpu: &mut Cpu, rd: u8, value: u128, clear: bool, q: bool) {
    modify_immediate(cpu, rd, value, clear, q)
}

#[unsafe(no_mangle)]
pub fn __echora_simd_vector_logical(
    cpu: &mut Cpu,
    op: VectorLogicalOp,
    rd: u8,
    rn: u8,
    rm: u8,
    q: bool,
) {
    vector_logical(cpu, op, rd, rn, rm, q)
}

#[unsafe(no_mangle)]
pub fn __echora_simd_insert_element(cpu: &mut Cpu, rd: u8, rn: u8, bytes: u8, dst: u8, src: u8) {
    insert_element(cpu, rd, rn, bytes, dst, src)
}

#[unsafe(no_mangle)]
pub fn __echora_simd_insert_general(cpu: &mut Cpu, rd: u8, rn: u8, bytes: u8, index: u8) {
    insert_general(cpu, rd, rn, bytes, index)
}

#[unsafe(no_mangle)]
pub fn __echora_simd_move_to_general(
    cpu: &mut Cpu,
    rd: u8,
    rn: u8,
    bytes: u8,
    index: u8,
    signed: bool,
    gp_bits: u8,
) {
    move_to_general(cpu, rd, rn, bytes, index, signed, gp_bits)
}

#[unsafe(no_mangle)]
pub fn __echora_simd_dup_element(
    cpu: &mut Cpu,
    rd: u8,
    rn: u8,
    bytes: u8,
    index: u8,
    q: bool,
    scalar: bool,
) {
    dup_element(cpu, rd, rn, bytes, index, q, scalar)
}

#[unsafe(no_mangle)]
pub fn __echora_simd_dup_general(cpu: &mut Cpu, rd: u8, rn: u8, bytes: u8, q: bool) {
    dup_general(cpu, rd, rn, bytes, q)
}

#[unsafe(no_mangle)]
pub fn __echora_simd_load(
    cpu: &mut Cpu,
    memory: &GuestView,
    address: u64,
    rt: u8,
    bytes: u8,
) -> Result<(), Trap> {
    load(cpu, memory, address, rt, bytes)
}

#[unsafe(no_mangle)]
pub fn __echora_simd_store(
    cpu: &Cpu,
    memory: &mut GuestView,
    address: u64,
    rt: u8,
    bytes: u8,
) -> Result<(), Trap> {
    store(cpu, memory, address, rt, bytes)
}

#[unsafe(no_mangle)]
pub fn __echora_simd_load_pair(
    cpu: &mut Cpu,
    memory: &GuestView,
    address: u64,
    rt: u8,
    rt2: u8,
    bytes: u8,
) -> Result<(), Trap> {
    load_pair(cpu, memory, address, rt, rt2, bytes)
}

#[unsafe(no_mangle)]
pub fn __echora_simd_store_pair(
    cpu: &Cpu,
    memory: &mut GuestView,
    address: u64,
    rt: u8,
    rt2: u8,
    bytes: u8,
) -> Result<(), Trap> {
    store_pair(cpu, memory, address, rt, rt2, bytes)
}

#[unsafe(no_mangle)]
pub fn __echora_simd_vec_fp_lane(
    cpu: &mut Cpu,
    op: VecFpOp,
    size: FpSize,
    a: u64,
    b: u64,
    d: u64,
) -> Result<u64, Trap> {
    vec_fp_lane_exact(cpu, op, size, a, b, d)
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub fn __echora_simd_vec_fp(
    cpu: &mut Cpu,
    op: VecFpOp,
    size: FpSize,
    q: bool,
    scalar: bool,
    rd: u8,
    rn: u8,
    rm: u8,
) -> Result<(), Trap> {
    vec_fp(cpu, op, size, q, scalar, rd, rn, rm)
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub fn __echora_simd_vec_fp_pairwise(
    cpu: &mut Cpu,
    op: VecFpOp,
    size: FpSize,
    q: bool,
    scalar: bool,
    rd: u8,
    rn: u8,
    rm: u8,
) -> Result<(), Trap> {
    vec_fp_pairwise(cpu, op, size, q, scalar, rd, rn, rm)
}

#[unsafe(no_mangle)]
pub fn __echora_simd_vec_fp_across(cpu: &mut Cpu, op: VecFpOp, rd: u8, rn: u8) -> Result<(), Trap> {
    vec_fp_across(cpu, op, rd, rn)
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub fn __echora_simd_vec_fp_element(
    cpu: &mut Cpu,
    op: VecFpOp,
    size: FpSize,
    q: bool,
    scalar: bool,
    rd: u8,
    rn: u8,
    rm: u8,
    index: u8,
) -> Result<(), Trap> {
    vec_fp_element(cpu, op, size, q, scalar, rd, rn, rm, index)
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub fn __echora_simd_vec_int_element(
    cpu: &mut Cpu,
    op: VecIntOp,
    bits: u8,
    q: bool,
    scalar: bool,
    rd: u8,
    rn: u8,
    rm: u8,
    index: u8,
) {
    vec_int_element(cpu, op, bits, q, scalar, rd, rn, rm, index)
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub fn __echora_simd_vec_int_pairwise(
    cpu: &mut Cpu,
    op: VecIntOp,
    bits: u8,
    q: bool,
    scalar: bool,
    rd: u8,
    rn: u8,
    rm: u8,
) {
    vec_int_pairwise(cpu, op, bits, q, scalar, rd, rn, rm)
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub fn __echora_simd_vec_int(
    cpu: &mut Cpu,
    op: VecIntOp,
    bits: u8,
    q: bool,
    scalar: bool,
    rd: u8,
    rn: u8,
    rm: u8,
) {
    vec_int(cpu, op, bits, q, scalar, rd, rn, rm)
}

#[unsafe(no_mangle)]
pub fn __echora_simd_vec_unary(
    cpu: &mut Cpu,
    op: VecUnaryOp,
    bits: u8,
    q: bool,
    scalar: bool,
    rd: u8,
    rn: u8,
) {
    vec_unary(cpu, op, bits, q, scalar, rd, rn)
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub fn __echora_simd_vec_fp_unary(
    cpu: &mut Cpu,
    op: VecFpUnaryOp,
    size: FpSize,
    q: bool,
    scalar: bool,
    rd: u8,
    rn: u8,
    fbits: u8,
) -> Result<(), Trap> {
    vec_fp_unary(cpu, op, size, q, scalar, rd, rn, fbits)
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub fn __echora_simd_fp_to_fixed(
    cpu: &mut Cpu,
    rd: u8,
    rn: u8,
    gp_bits: u8,
    size: FpSize,
    signed: bool,
    fbits: u8,
) -> Result<(), Trap> {
    fp_to_fixed(cpu, rd, rn, gp_bits, size, signed, fbits)
}

#[unsafe(no_mangle)]
pub fn __echora_simd_int_to_fp_fixed(
    cpu: &mut Cpu,
    rd: u8,
    rn: u8,
    gp_bits: u8,
    size: FpSize,
    signed: bool,
    fbits: u8,
) -> Result<(), Trap> {
    int_to_fp_fixed(cpu, rd, rn, gp_bits, size, signed, fbits)
}

#[unsafe(no_mangle)]
pub fn __echora_simd_vec_across(cpu: &mut Cpu, op: VecAcrossOp, bits: u8, q: bool, rd: u8, rn: u8) {
    vec_across(cpu, op, bits, q, rd, rn)
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub fn __echora_simd_vec_shift(
    cpu: &mut Cpu,
    op: VecShiftOp,
    bits: u8,
    q: bool,
    scalar: bool,
    rd: u8,
    rn: u8,
    shift: u8,
) {
    vec_shift(cpu, op, bits, q, scalar, rd, rn, shift)
}

#[unsafe(no_mangle)]
pub fn __echora_simd_vec_shift_long(
    cpu: &mut Cpu,
    signed: bool,
    bits: u8,
    upper: bool,
    rd: u8,
    rn: u8,
    shift: u8,
) {
    vec_shift_long(cpu, signed, bits, upper, rd, rn, shift)
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub fn __echora_simd_vec_long(
    cpu: &mut Cpu,
    op: VecLongOp,
    signed: bool,
    bits: u8,
    upper: bool,
    rd: u8,
    rn: u8,
    rm: u8,
) {
    vec_long(cpu, op, signed, bits, upper, rd, rn, rm)
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub fn __echora_simd_vec_long_element(
    cpu: &mut Cpu,
    op: VecLongOp,
    signed: bool,
    bits: u8,
    upper: bool,
    rd: u8,
    rn: u8,
    rm: u8,
    index: u8,
) {
    vec_long_element(cpu, op, signed, bits, upper, rd, rn, rm, index)
}

#[unsafe(no_mangle)]
pub fn __echora_simd_vec_dot(cpu: &mut Cpu, signed: bool, q: bool, rd: u8, rn: u8, rm: u8) {
    vec_dot(cpu, signed, q, rd, rn, rm)
}

#[unsafe(no_mangle)]
pub fn __echora_simd_vec_pairwise_long(
    cpu: &mut Cpu,
    signed: bool,
    accumulate: bool,
    bits: u8,
    q: bool,
    rd: u8,
    rn: u8,
) {
    vec_pairwise_long(cpu, signed, accumulate, bits, q, rd, rn)
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub fn __echora_simd_vec_narrow(
    cpu: &mut Cpu,
    op: VecNarrowOp,
    round: bool,
    bits: u8,
    upper: bool,
    scalar: bool,
    rd: u8,
    rn: u8,
    shift: u8,
) {
    vec_narrow(cpu, op, round, bits, upper, scalar, rd, rn, shift)
}

#[unsafe(no_mangle)]
pub fn __echora_simd_vec_table(
    cpu: &mut Cpu,
    q: bool,
    extend: bool,
    rd: u8,
    rn: u8,
    regs: u8,
    rm: u8,
) {
    vec_table(cpu, q, extend, rd, rn, regs, rm)
}

#[unsafe(no_mangle)]
pub fn __echora_simd_fp_convert_precision(
    cpu: &mut Cpu,
    rd: u8,
    rn: u8,
    from: FpPrecision,
    to: FpPrecision,
) -> Result<(), Trap> {
    fp_convert_precision(cpu, rd, rn, from, to)
}

#[unsafe(no_mangle)]
pub fn __echora_simd_vec_fp_convert(
    cpu: &mut Cpu,
    from: FpPrecision,
    to: FpPrecision,
    upper: bool,
    rd: u8,
    rn: u8,
) -> Result<(), Trap> {
    vec_fp_convert(cpu, from, to, upper, rd, rn)
}

#[unsafe(no_mangle)]
pub fn __echora_simd_vec_poly_mul_long(
    cpu: &mut Cpu,
    bits: u8,
    upper: bool,
    rd: u8,
    rn: u8,
    rm: u8,
) {
    vec_poly_mul_long(cpu, bits, upper, rd, rn, rm)
}

#[unsafe(no_mangle)]
pub fn __echora_simd_crypto(cpu: &mut Cpu, op: CryptoOp, rd: u8, rn: u8, rm: u8) {
    crypto(cpu, op, rd, rn, rm)
}

#[unsafe(no_mangle)]
pub fn __echora_simd_vec_permute(
    cpu: &mut Cpu,
    op: VecPermuteOp,
    bits: u8,
    q: bool,
    rd: u8,
    rn: u8,
    rm: u8,
) {
    vec_permute(cpu, op, bits, q, rd, rn, rm)
}

#[unsafe(no_mangle)]
pub fn __echora_simd_vec_ext(cpu: &mut Cpu, q: bool, rd: u8, rn: u8, rm: u8, index: u8) {
    vec_ext(cpu, q, rd, rn, rm, index)
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub fn __echora_simd_transfer_multiple(
    cpu: &mut Cpu,
    memory: &mut GuestView,
    address: u64,
    rt: u8,
    registers: u8,
    structure: u8,
    bits: u8,
    q: bool,
    load: bool,
) -> Result<u64, Trap> {
    transfer_multiple(
        cpu, memory, address, rt, registers, structure, bits, q, load,
    )
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub fn __echora_simd_transfer_single(
    cpu: &mut Cpu,
    memory: &mut GuestView,
    address: u64,
    rt: u8,
    registers: u8,
    bits: u8,
    index: u8,
    load: bool,
) -> Result<u64, Trap> {
    transfer_single(cpu, memory, address, rt, registers, bits, index, load)
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub fn __echora_simd_load_replicate(
    cpu: &mut Cpu,
    memory: &GuestView,
    address: u64,
    rt: u8,
    registers: u8,
    bits: u8,
    q: bool,
) -> Result<u64, Trap> {
    load_replicate(cpu, memory, address, rt, registers, bits, q)
}

/// ECHORA_SIMD_STATS=PATH (diagnostic): why vector float operations took
/// the exact per-lane path instead of the native one, counted by helper,
/// operation, size and the first reason found; PATH is rewritten with the
/// counts every 100,000 of them.
pub mod stats {
    use super::{FPSR_IXC, Fp, FpSize, VecFpOp, get_lane, lane_count, size_bits};

    static COUNTS: std::sync::Mutex<Option<std::collections::HashMap<String, u64>>> =
        std::sync::Mutex::new(None);

    pub fn enabled() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("ECHORA_SIMD_STATS").is_some())
    }

    /// The counts so far, largest first, and clear them.
    pub fn take() -> Vec<(String, u64)> {
        let mut counts: Vec<_> = COUNTS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
            .unwrap_or_default()
            .into_iter()
            .collect();
        counts.sort_by_key(|count| std::cmp::Reverse(count.1));
        counts
    }

    fn class(bits: u32, value: u64) -> &'static str {
        let (exponent, mantissa) = if bits == 32 {
            ((value >> 23) & 0xff, value & 0x7f_ffff)
        } else {
            ((value >> 52) & 0x7ff, value & 0xf_ffff_ffff_ffff)
        };
        let top = if bits == 32 { 0xff } else { 0x7ff };
        match (exponent, mantissa) {
            (0, 0) => "zero",
            (0, _) => "subnormal",
            (e, 0) if e == top => "infinity",
            (e, _) if e == top => "nan",
            _ => "normal",
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn note_vector(
        helper: &str,
        fp: &Fp<'_>,
        op: VecFpOp,
        q: bool,
        scalar: bool,
        n: u128,
        d: u128,
        m: impl Fn(u32) -> u64,
    ) {
        let bits = size_bits(fp.size);
        let fused = matches!(op, VecFpOp::MulAdd | VecFpOp::MulSub);
        let arithmetic = matches!(
            op,
            VecFpOp::Add | VecFpOp::Sub | VecFpOp::Mul | VecFpOp::MulAdd | VecFpOp::MulSub
        );
        let reason = if !arithmetic {
            "no native path".to_owned()
        } else if fp.cpu.fpsr & FPSR_IXC == 0 {
            "fpsr.ixc clear".to_owned()
        } else {
            let mut found = None;
            for lane in 0..lane_count(bits, q, scalar) {
                let (a, b, c) = (get_lane(n, bits, lane), m(lane), get_lane(d, bits, lane));
                let operands = if fused { vec![a, b, c] } else { vec![a, b] };
                if let Some(bad) = operands
                    .iter()
                    .map(|value| class(bits, *value))
                    .find(|class| !matches!(*class, "zero" | "normal"))
                {
                    found = Some(format!("operand {bad}"));
                    break;
                }
                let result = if bits == 32 {
                    let (x, y, z) = (
                        f32::from_bits(a as u32),
                        f32::from_bits(b as u32),
                        f32::from_bits(c as u32),
                    );
                    u64::from(
                        match op {
                            VecFpOp::Add => x + y,
                            VecFpOp::Sub => x - y,
                            VecFpOp::Mul => x * y,
                            VecFpOp::MulAdd => x.mul_add(y, z),
                            _ => (-x).mul_add(y, z),
                        }
                        .to_bits(),
                    )
                } else {
                    let (x, y, z) = (f64::from_bits(a), f64::from_bits(b), f64::from_bits(c));
                    match op {
                        VecFpOp::Add => x + y,
                        VecFpOp::Sub => x - y,
                        VecFpOp::Mul => x * y,
                        VecFpOp::MulAdd => x.mul_add(y, z),
                        _ => (-x).mul_add(y, z),
                    }
                    .to_bits()
                };
                match class(bits, result) {
                    "normal" => {}
                    "zero" if matches!(op, VecFpOp::Add | VecFpOp::Sub) => {}
                    "zero" => {
                        found = Some("result zero from a product".to_owned());
                        break;
                    }
                    other => {
                        found = Some(format!("result {other}"));
                        break;
                    }
                }
            }
            found.unwrap_or_else(|| "other".to_owned())
        };
        let size = match fp.size {
            FpSize::S => "S",
            FpSize::D => "D",
        };
        add(format!(
            "{helper} {op:?} {size} lanes {}: {reason}",
            lane_count(bits, q, scalar)
        ));
    }

    /// One lane inlined vector code left to the exact helper
    /// (`vec_fp_lane`): its operation and its operands' classes.
    /// A scalar helper's call: its form, the operands' classes, FPCR.FZ
    /// and whether FPSR.IXC was set (the inline paths need it sticky).
    pub(super) fn note_scalar(
        helper: &str,
        form: &str,
        cpu: &super::Cpu,
        size: FpSize,
        operands: &[u64],
    ) {
        let bits = size_bits(size);
        let classes: Vec<&str> = operands.iter().map(|&value| class(bits, value)).collect();
        add(format!(
            "{helper} {form} {size:?}: {} fz={} ixc={}",
            classes.join(" "),
            u8::from(cpu.fpcr & super::FPCR_FZ != 0),
            u8::from(cpu.fpsr & FPSR_IXC != 0)
        ));
    }

    pub(super) fn note_lane(op: VecFpOp, size: FpSize, a: u64, b: u64) {
        let (bits, size) = match size {
            FpSize::S => (32, "S"),
            FpSize::D => (64, "D"),
        };
        add(format!(
            "vec_fp_lane {op:?} {size}: {} {}",
            class(bits, a),
            class(bits, b)
        ));
    }

    /// Count `key`; every 100000th count rewrites the ECHORA_SIMD_STATS file.
    fn add(key: String) {
        let mut counts = COUNTS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let counts = counts.get_or_insert_with(Default::default);
        *counts.entry(key).or_default() += 1;
        static TOTAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let total = TOTAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if total.is_multiple_of(100_000)
            && let Some(path) = std::env::var_os("ECHORA_SIMD_STATS")
        {
            let mut rows: Vec<_> = counts.iter().collect();
            rows.sort_by_key(|row| std::cmp::Reverse(*row.1));
            let text: String = rows
                .iter()
                .map(|(key, count)| format!("{count} {key}\n"))
                .collect();
            let _ = std::fs::write(path, format!("total {total}\n{text}"));
        }
    }
}
