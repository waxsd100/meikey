//! AVX-512 IFMA の体演算: 51 ビット × 5 リム（[`crate::service::derive::field::Fe`] と同じ切り方）
//!
//! `vpmadd52luq` / `vpmadd52huq` は、各レーンの下位 52 ビットどうしの積（104 ビット）の下位 52 ビット・
//! 上位 52 ビットを 64 ビットのアキュムレータに足す。51 ビットのリムなら積を1組2命令で作れるので、
//! 1回の乗算は 25 組 = 50 命令、2乗は非対角の 10 組を足してから2倍し対角の 5 組を足す 15 組 = 30 命令で済む。
//!
//! 気をつける点は、IFMA が入力の下位 52 ビットしか見ないこと。2^52 以上のリムを渡すと上のビットが
//! 黙って捨てられ、結果が壊れる。そこで「乗算・2乗に渡す値はリムが 2^52 未満」を型の約束にし、
//! `add`・`sub`・`mul`・`square` は結果を必ず繰り上げて 2^51 + 2^17 未満にする（[`Fe5`] を参照）。

use super::{CtTable8, Ext8, Field8, Ifma, Table8};
use crate::service::derive::comb::Extended;
use crate::service::derive::ct;
use crate::service::derive::field::Fe;
use std::arch::x86_64::*;
use std::sync::LazyLock;

const MASK: u64 = (1 << 51) - 1;

/// 2p のリム（引き算・符号反転で負にならないように足す）: 2^52 - 38, 2^52 - 2, …
const P2: [u64; 5] = [2 * (MASK - 18), 2 * MASK, 2 * MASK, 2 * MASK, 2 * MASK];

/// 体の元を8つ（51 ビット × 5 リム、値は `Σ l[i]·2^(51·i)`）。
///
/// 各演算が正しく動く入力の条件と、結果の大きさ（tests の proptest で、この境界ちょうどまで検証している）:
/// - `mul(a, b)`・`square(a)`: リムが 2^52 未満（IFMA は下位 52 ビットしか見ない）
/// - `add(a, b)`: a + b のリムが 2^63 未満
/// - `double(a)`: a のリムが 2^61 未満（結果は繰り上げず 2^62 未満で、`add`・`sub` の左辺に渡せる）
/// - `sub(a, b)`, `neg_masked`: b（反転する値）のリムが 2p のリム（2^52 - 38）以下、a は 2^62 未満
///
/// `add`・`sub`・`mul`・`square`・`carry` の結果はリムが 2^51 + 2^17 未満（＝乗算にも引き算の b にも渡せる）。
/// `neg_masked` の結果は 2^52 未満（＝乗算に渡せる）。
#[derive(Clone, Copy)]
pub(crate) struct Fe5([__m512i; 5]);

/// 繰り上げの結果のリムの上限（テストで確かめる）
#[cfg(test)]
const CARRIED: u64 = (1 << 51) + (1 << 17);

#[inline(always)]
unsafe fn splat5(l: [u64; 5]) -> [__m512i; 5] {
    unsafe {
        [
            _mm512_set1_epi64(l[0].cast_signed()),
            _mm512_set1_epi64(l[1].cast_signed()),
            _mm512_set1_epi64(l[2].cast_signed()),
            _mm512_set1_epi64(l[3].cast_signed()),
            _mm512_set1_epi64(l[4].cast_signed()),
        ]
    }
}

/// 19·x（x < 2^59。シフト2回と加算2回: 19 = 16 + 2 + 1）
#[inline(always)]
unsafe fn times19(x: __m512i) -> __m512i {
    unsafe {
        _mm512_add_epi64(
            _mm512_add_epi64(x, _mm512_slli_epi64::<1>(x)),
            _mm512_slli_epi64::<4>(x),
        )
    }
}

/// 各リムの 51 ビットより上をまとめて1つ上のリムへ送る（5 リム同時。最上位からの繰り上がりは
/// 2^255 = 19 なので 19 倍して最下位へ）。入力のリムが 2^63 未満なら、繰り上がりは 2^12 未満、
/// その 19 倍は 2^17 未満なので、結果のリムは 2^51 + 2^17 未満
#[inline(always)]
unsafe fn carry(r: [__m512i; 5]) -> Fe5 {
    unsafe {
        let mask = _mm512_set1_epi64(MASK.cast_signed());
        let mut l = [_mm512_setzero_si512(); 5];
        let mut c = [_mm512_setzero_si512(); 5];
        for i in 0..5 {
            l[i] = _mm512_and_si512(r[i], mask);
            c[i] = _mm512_srli_epi64::<51>(r[i]);
        }
        // 最上位からの繰り上がり（2^12 未満）の 19 倍は 52 ビットに収まるので、IFMA 1命令で足せる
        let nineteen = _mm512_set1_epi64(19);
        Fe5([
            _mm512_madd52lo_epu64(l[0], c[4], nineteen),
            _mm512_add_epi64(l[1], c[0]),
            _mm512_add_epi64(l[2], c[1]),
            _mm512_add_epi64(l[3], c[2]),
            _mm512_add_epi64(l[4], c[3]),
        ])
    }
}

/// `lo[0..9]` と `hi[0..9]` から 51 ビット × 5 リムに畳んで繰り上げる（`mul` と `square` で共通）
#[inline(always)]
unsafe fn fold_lo_hi(lo: &[__m512i; 9], hi: &[__m512i; 9]) -> Fe5 {
    unsafe {
        // c[k] = lo[k] + 2·hi[k-1]（< 15·2^52 < 2^56）は 51·k ビット目の値。
        // 2^255 = 19 (mod p) なので、c[k+5] は 19 倍して c[k] に足す（< 20·2^56 < 2^61）
        let c0 = lo[0];
        let c1 = _mm512_add_epi64(lo[1], _mm512_add_epi64(hi[0], hi[0]));
        let c2 = _mm512_add_epi64(lo[2], _mm512_add_epi64(hi[1], hi[1]));
        let c3 = _mm512_add_epi64(lo[3], _mm512_add_epi64(hi[2], hi[2]));
        let c4 = _mm512_add_epi64(lo[4], _mm512_add_epi64(hi[3], hi[3]));
        let c5 = _mm512_add_epi64(lo[5], _mm512_add_epi64(hi[4], hi[4]));
        let c6 = _mm512_add_epi64(lo[6], _mm512_add_epi64(hi[5], hi[5]));
        let c7 = _mm512_add_epi64(lo[7], _mm512_add_epi64(hi[6], hi[6]));
        let c8 = _mm512_add_epi64(lo[8], _mm512_add_epi64(hi[7], hi[7]));
        let c9 = _mm512_add_epi64(hi[8], hi[8]);

        carry([
            _mm512_add_epi64(c0, times19(c5)),
            _mm512_add_epi64(c1, times19(c6)),
            _mm512_add_epi64(c2, times19(c7)),
            _mm512_add_epi64(c3, times19(c8)),
            _mm512_add_epi64(c4, times19(c9)),
        ])
    }
}

impl Field8 for Fe5 {
    fn zeroed() -> Fe5 {
        // SAFETY: __m512i は全ビット 0 が有効な値
        Fe5(unsafe { std::mem::zeroed() })
    }

    fn pack(l: [u64; 5]) -> [u64; 5] {
        l
    }

    #[inline(always)]
    unsafe fn unpack(w: &[__m512i; 5]) -> Fe5 {
        Fe5(*w)
    }

    #[inline(always)]
    unsafe fn splat(l: [u64; 5]) -> Fe5 {
        unsafe { Fe5(splat5(l)) }
    }

    #[inline(always)]
    unsafe fn add(&self, b: &Fe5) -> Fe5 {
        unsafe {
            let mut r = self.0;
            for i in 0..5 {
                r[i] = _mm512_add_epi64(self.0[i], b.0[i]);
            }
            carry(r)
        }
    }

    /// 繰り上げない 2 倍（`add_niels` の `2Z` は直後に `add`・`sub` の左辺にしか渡さないため）
    #[inline(always)]
    unsafe fn double(&self) -> Fe5 {
        unsafe {
            let mut r = self.0;
            for i in 0..5 {
                r[i] = _mm512_add_epi64(self.0[i], self.0[i]);
            }
            Fe5(r)
        }
    }

    /// a + 2p - b
    #[inline(always)]
    unsafe fn sub(&self, b: &Fe5) -> Fe5 {
        unsafe {
            let p2 = splat5(P2);
            let mut r = self.0;
            for i in 0..5 {
                r[i] = _mm512_sub_epi64(_mm512_add_epi64(self.0[i], p2[i]), b.0[i]);
            }
            carry(r)
        }
    }

    /// 積 `a[i]·b[j] = lo + hi·2^52` を、lo は `51·(i+j)` ビット目、hi は `51·(i+j+1) + 1` ビット目に足す
    #[inline(always)]
    unsafe fn mul(&self, b: &Fe5) -> Fe5 {
        unsafe {
            let (a, b) = (&self.0, &b.0);
            let z = _mm512_setzero_si512();
            let (mut lo, mut hi) = ([z; 9], [z; 9]);
            for i in 0..5 {
                for j in 0..5 {
                    lo[i + j] = _mm512_madd52lo_epu64(lo[i + j], a[i], b[j]);
                    hi[i + j] = _mm512_madd52hi_epu64(hi[i + j], a[i], b[j]);
                }
            }
            fold_lo_hi(&lo, &hi)
        }
    }

    /// 2乗: 入力を先に 2 倍すると 52 ビットを超えて IFMA に切り捨てられるため、
    /// `i < j` の 10 組をそのまま積和してから 64 ビットのアキュムレータを 2 倍し、対角の 5 組を積和する（IFMA 30 命令）
    #[inline(always)]
    unsafe fn square(&self) -> Fe5 {
        unsafe {
            let a = &self.0;
            let z = _mm512_setzero_si512();
            let (mut lo, mut hi) = ([z; 9], [z; 9]);
            for i in 0..5 {
                for j in (i + 1)..5 {
                    lo[i + j] = _mm512_madd52lo_epu64(lo[i + j], a[i], a[j]);
                    hi[i + j] = _mm512_madd52hi_epu64(hi[i + j], a[i], a[j]);
                }
            }
            for k in 1..8 {
                lo[k] = _mm512_add_epi64(lo[k], lo[k]);
                hi[k] = _mm512_add_epi64(hi[k], hi[k]);
            }
            for i in 0..5 {
                lo[2 * i] = _mm512_madd52lo_epu64(lo[2 * i], a[i], a[i]);
                hi[2 * i] = _mm512_madd52hi_epu64(hi[2 * i], a[i], a[i]);
            }
            fold_lo_hi(&lo, &hi)
        }
    }

    /// `add`・`sub`・`mul`・`square` の結果は繰り上げ済み、`neg_masked` の結果も 2^52 未満なので何もしない
    #[inline(always)]
    unsafe fn carry(&self) -> Fe5 {
        *self
    }

    #[inline(always)]
    unsafe fn blend(k: __mmask8, a: &Fe5, b: &Fe5) -> Fe5 {
        unsafe {
            let mut r = a.0;
            for i in 0..5 {
                r[i] = _mm512_mask_blend_epi64(k, a.0[i], b.0[i]);
            }
            Fe5(r)
        }
    }

    /// k のレーンだけ 2p - x
    #[inline(always)]
    unsafe fn neg_masked(&self, k: __mmask8) -> Fe5 {
        unsafe {
            let p2 = splat5(P2);
            let mut r = self.0;
            for i in 0..5 {
                r[i] = _mm512_mask_sub_epi64(self.0[i], k, p2[i], self.0[i]);
            }
            Fe5(r)
        }
    }

    #[inline(always)]
    fn lanes(&self) -> [Fe; 8] {
        // SAFETY: __m512i と [u64; 8] は同じ大きさで、どんなビット列も有効な値
        let l: [[u64; 8]; 5] = unsafe { std::mem::transmute(self.0) };
        let mut out = [Fe::ZERO; 8];
        for k in 0..8 {
            out[k] = Fe([l[0][k], l[1][k], l[2][k], l[3][k], l[4][k]]);
        }
        out
    }
}

static TABLE: LazyLock<Table8> = LazyLock::new(Table8::build::<Fe5>);

/// 表を作っておく（探索の時間に含めないため）
pub fn prepare(_: Ifma) {
    LazyLock::force(&TABLE);
}

/// [`crate::service::derive::comb::Table::mul_base_batch`] と同じ計算を、8鍵ずつ AVX-512 IFMA で（`N` は 8 の倍数）
pub fn mul_base_batch<const N: usize>(
    ifma: Ifma,
    scalars: &[[u8; 32]; N],
    out: &mut [Extended; N],
) {
    let _ = ifma;
    let mut acc = vec![Ext8::zeroed(); N / 8];
    // SAFETY: Ifma があるので、CPU は下の target_feature の命令に対応している
    unsafe { run(&TABLE, scalars, &mut acc, out) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512ifma")]
fn run<const N: usize>(
    table: &Table8,
    scalars: &[[u8; 32]; N],
    acc: &mut [Ext8<Fe5>],
    out: &mut [Extended; N],
) {
    // SAFETY: この関数の target_feature で、中の unsafe fn が使う命令はすべて使える
    unsafe { super::mul_base_batch::<Fe5, N>(table, scalars, acc, out) }
}

/// [`mul_base_batch`] に続けて、1/Z と y の圧縮形式まで8鍵ずつ（`N` は 8 の倍数）
pub(crate) fn mul_base_compress<const N: usize>(
    ifma: Ifma,
    scalars: &[[u8; 32]; N],
    acc: &mut [Ext8<Fe5>],
    ys: &mut [[u8; 32]; N],
    xs: &mut [Fe; N],
    xds: &mut [Fe; N],
) {
    let _ = ifma;
    // SAFETY: Ifma があるので、CPU は下の target_feature の命令に対応している
    unsafe { run_compress(&TABLE, scalars, acc, ys, xs, xds) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512ifma")]
fn run_compress<const N: usize>(
    table: &Table8,
    scalars: &[[u8; 32]; N],
    acc: &mut [Ext8<Fe5>],
    ys: &mut [[u8; 32]; N],
    xs: &mut [Fe; N],
    xds: &mut [Fe; N],
) {
    // SAFETY: この関数の target_feature で、中の unsafe fn が使う命令はすべて使える
    unsafe { super::mul_base_compress::<Fe5, N>(table, scalars, acc, ys, xs, xds) }
}

const CT_GROUPS: usize = (ct::cols(ct::W_IFMA) - 1).div_ceil(16);

static CT_TABLE: LazyLock<CtTable8> = LazyLock::new(|| CtTable8::build::<Fe5>(ct::W_IFMA));

/// 定数時間の倍算の表を作っておく
pub fn prepare_ct(_: Ifma) {
    LazyLock::force(&CT_TABLE);
}

/// [`mul_base_batch`] の定数時間版（`N` は 8 の倍数）
pub fn mul_base_batch_ct<const N: usize>(
    ifma: Ifma,
    scalars: &[[u8; 32]; N],
    out: &mut [Extended; N],
) {
    let _ = ifma;
    let table = &*CT_TABLE;
    assert_eq!(table.groups, CT_GROUPS);
    let mut acc = vec![Ext8::zeroed(); N / 8];
    // SAFETY: Ifma があるので、CPU は下の target_feature の命令に対応している
    unsafe { run_ct(table, scalars, &mut acc, out) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512ifma")]
fn run_ct<const N: usize>(
    table: &CtTable8,
    scalars: &[[u8; 32]; N],
    acc: &mut [Ext8<Fe5>],
    out: &mut [Extended; N],
) {
    // SAFETY: この関数の target_feature で、中の unsafe fn が使う命令はすべて使える
    unsafe {
        super::mul_base_batch_ct::<Fe5, { ct::W_IFMA }, { ct::rows(ct::W_IFMA) }, CT_GROUPS, N>(
            table, scalars, acc, out,
        )
    }
}

/// [`mul_base_compress`] の定数時間版（`N` は 8 の倍数）
pub(crate) fn mul_base_compress_ct<const N: usize>(
    ifma: Ifma,
    scalars: &[[u8; 32]; N],
    acc: &mut [Ext8<Fe5>],
    ys: &mut [[u8; 32]; N],
    xs: &mut [Fe; N],
    xds: &mut [Fe; N],
) {
    let _ = ifma;
    let table = &*CT_TABLE;
    assert_eq!(table.groups, CT_GROUPS);
    // SAFETY: Ifma があるので、CPU は下の target_feature の命令に対応している
    unsafe { run_compress_ct(table, scalars, acc, ys, xs, xds) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512ifma")]
fn run_compress_ct<const N: usize>(
    table: &CtTable8,
    scalars: &[[u8; 32]; N],
    acc: &mut [Ext8<Fe5>],
    ys: &mut [[u8; 32]; N],
    xs: &mut [Fe; N],
    xds: &mut [Fe; N],
) {
    // SAFETY: この関数の target_feature で、中の unsafe fn が使う命令はすべて使える
    unsafe {
        super::mul_base_compress_ct::<Fe5, { ct::W_IFMA }, { ct::rows(ct::W_IFMA) }, CT_GROUPS, N>(
            table, scalars, acc, ys, xs, xds,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::property::check;
    use crate::rfc8032;
    use crate::simd_support::available;
    use num_bigint::BigInt;
    use num_integer::Integer;
    use proptest::prelude::*;
    use rstest::{fixture, rstest};
    use similar_asserts::assert_eq;
    use std::array::from_fn;
    use std::mem::transmute;

    #[fixture]
    fn ifma() -> Option<Ifma> {
        available("avx512-ifma", Ifma::detect())
    }

    fn fe5(lanes: [[u64; 5]; 8]) -> Fe5 {
        Fe5(from_fn(|i| {
            let v: [u64; 8] = from_fn(|k| lanes[k][i]);
            // SAFETY: 同じ大きさで、どんなビット列も有効な値
            unsafe { transmute::<[u64; 8], __m512i>(v) }
        }))
    }

    fn raw_lanes(f: &Fe5) -> [[u64; 5]; 8] {
        f.lanes().map(|fe| fe.0)
    }

    /// リムが表す整数（mod を取らない）
    fn value(l: &[u64; 5]) -> BigInt {
        (0..5).fold(BigInt::from(0), |acc, i| {
            acc + (BigInt::from(l[i]) << (51 * i))
        })
    }

    fn modp(x: &BigInt) -> BigInt {
        x.mod_floor(&rfc8032::P)
    }

    /// 各リムが `max` 以下の元を8レーン。境界の値（0、`max`、2^51 前後）を多めに混ぜる
    fn fe5_upto(max: [u64; 5]) -> impl Strategy<Value = [[u64; 5]; 8]> {
        any::<[[u64; 5]; 8]>().prop_map(move |r| {
            r.map(|l| {
                from_fn(|i| match l[i] % 11 {
                    0 => 0,
                    1..=3 => max[i],
                    4 => max[i].min(MASK),
                    5 => max[i].min(MASK + 1),
                    _ => (l[i] >> 4) % (max[i] + 1),
                })
            })
        })
    }

    #[derive(Debug, Clone, Copy)]
    enum Arith {
        Add,
        Double,
        Sub,
        Mul,
        Square,
        Neg,
    }

    /// 8レーンの体演算が、多倍長整数の計算と一致する（入力は [`Fe5`] に書いた条件ちょうどまで）。
    /// 結果の大きさも [`Fe5`] のとおり。`neg_masked` はマスクの立ったレーンだけ反転する
    #[rstest]
    fn arithmetic_matches_bigint(
        #[values(
            Arith::Add,
            Arith::Double,
            Arith::Sub,
            Arith::Mul,
            Arith::Square,
            Arith::Neg
        )]
        op: Arith,
        ifma: Option<Ifma>,
    ) {
        let Some(_) = ifma else { return };
        // (a のリムの上限, b のリムの上限)
        let below52 = [(1 << 52) - 1; 5];
        let (a_max, b_max) = match op {
            Arith::Add => ([(1 << 62) - 1; 5], [(1 << 62) - 1; 5]),
            Arith::Double => ([(1 << 61) - 1; 5], below52),
            Arith::Sub => ([(1 << 62) - 1; 5], P2),
            Arith::Mul | Arith::Square => (below52, below52),
            Arith::Neg => (P2, below52),
        };
        check(
            1024,
            (fe5_upto(a_max), fe5_upto(b_max), any::<u8>()),
            |(a, b, k)| {
                // SAFETY: ifma() で対応を確かめた
                let got = unsafe {
                    let (x, y) = (fe5(a), fe5(b));
                    match op {
                        Arith::Add => x.add(&y),
                        Arith::Double => x.double(),
                        Arith::Sub => x.sub(&y),
                        Arith::Mul => x.mul(&y),
                        Arith::Square => x.square(),
                        Arith::Neg => x.neg_masked(k),
                    }
                };
                let g = raw_lanes(&got);
                for l in 0..8 {
                    let (va, vb, vg) = (value(&a[l]), value(&b[l]), value(&g[l]));
                    match op {
                        Arith::Add => prop_assert_eq!(modp(&vg), modp(&(va + vb))),
                        Arith::Double => prop_assert_eq!(vg, &va + &va),
                        Arith::Sub => prop_assert_eq!(modp(&vg), modp(&(va - vb))),
                        Arith::Mul => prop_assert_eq!(modp(&vg), modp(&(va * vb))),
                        Arith::Square => prop_assert_eq!(modp(&vg), modp(&(&va * &va))),
                        Arith::Neg if k >> l & 1 == 1 => prop_assert_eq!(modp(&vg), modp(&-va)),
                        Arith::Neg => prop_assert_eq!(g[l], a[l]),
                    }
                    let limit = match op {
                        Arith::Double => 1 << 62,
                        Arith::Neg => 1 << 52,
                        _ => CARRIED,
                    };
                    prop_assert!(g[l].iter().all(|&x| x < limit), "上限を超えた: {:?}", g[l]);
                }
                Ok(())
            },
        );
    }

    /// 2^52 以上のリムは IFMA に黙って切り捨てられる（＝ [`Fe5`] の約束が要る理由）
    #[rstest]
    fn ifma_ignores_bits_above_52(ifma: Option<Ifma>) {
        let Some(_) = ifma else { return };
        let a = [[1 << 52, 0, 0, 0, 0]; 8];
        let one = [[1, 0, 0, 0, 0]; 8];
        // SAFETY: ifma() で対応を確かめた
        let got = unsafe { fe5(a).mul(&fe5(one)) };
        assert_eq!(raw_lanes(&got)[0], [0; 5], "2^52 × 1 が 0 になる");
    }
}
