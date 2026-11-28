//! AVX2 で4鍵の基点倍算を同時に進める（[`crate::service::derive::comb`] の櫛形テーブルと同じ計算を4レーンで）
//!
//! 体の元は 25.5 ビット × 10 リム（偶数番目のリムは 26 ビット、奇数番目は 25 ビット。値は
//! `Σ l[i]·2^⌈25.5·i⌉`）で表し、256 ビットレジスタの 64 ビットのレーン4つに、4鍵の同じリムを入れる。
//! `vpmuludq`（32×32→64 ビットの乗算を4レーン同時）で、4鍵ぶんの乗算を1命令で進める。
//! 隣り合う2リムを `l[2i] + l[2i+1]·2^26` とまとめると [`Fe`] の 51 ビットのリムになるので、
//! 倍算が終わったら [`Fe`] に戻して圧縮する。
//!
//! [`Table4`] はテーブルのアクセス位置が秘密に依存する（定数時間ではない）ので、低セキュリティモード専用。
//! [`CtTable4`] は定数時間の倍算（[`ct`]。表の行の全エントリを読み込み、`vpermd` の 8 レーンすべてを使って
//! 8 鍵（4 鍵 × 2 組）を一度に選ぶ）で、既定のモードで使う。
//!
//! `#[target_feature]` の付いた関数は `#[inline(always)]` にできず、体演算が関数呼び出しのまま
//! 残って遅くなる。そこで `#[target_feature]` は入口だけに付け、中で使う関数はすべて `#[inline(always)]` の
//! `unsafe fn` にして入口に展開させる（クロージャは `#[target_feature]` を引き継がないため使わない）。

#![expect(
    clippy::needless_range_loop,
    reason = "リムの添字の計算がそのまま式になるので、添字でループする"
)]

use crate::service::derive::BATCH;
use crate::service::derive::comb::{COLS, Extended, ROWS, Table, row0_xy2, signed_digits};
use crate::service::derive::ct;
use crate::service::derive::field::Fe;
use std::arch::x86_64::*;
use std::sync::LazyLock;

/// CPU が AVX2 に対応していることの証明（[`Avx2::detect`] でしか作れない）。
/// AVX2 の命令を使う関数はこれを受け取るので、非対応の CPU で呼ばれることはない
#[derive(Clone, Copy, Debug)]
pub struct Avx2(());

impl Avx2 {
    pub fn detect() -> Option<Avx2> {
        std::arch::is_x86_feature_detected!("avx2").then_some(Avx2(()))
    }
}

const MASK26: u64 = (1 << 26) - 1;
const MASK25: u64 = (1 << 25) - 1;

/// 2p のリム（引き算で負にならないように足す）。p の最下位リムは 2^26 - 19、ほかは 2^26 - 1 か 2^25 - 1
const P2: [u64; 10] = {
    let mut p = [0u64; 10];
    let mut i = 0;
    while i < 10 {
        p[i] = 2 * if i % 2 == 0 { MASK26 } else { MASK25 };
        i += 1;
    }
    p[0] -= 2 * 18;
    p
};

/// 2p + 1 の各リム。マスク `m`（0 か -1）に対して `((2p + 1) & m) + (x ^ m)` で分岐・`vpblendvb` なしに `2p - x` を作る
const P2_PLUS_1: [u64; 10] = {
    let mut p = P2;
    let mut i = 0;
    while i < 10 {
        p[i] += 1;
        i += 1;
    }
    p
};

/// 51 ビット × 5 の正規化したリムを 25.5 ビット × 10 に分ける
const fn split(l: [u64; 5]) -> [u64; 10] {
    let mut out = [0u64; 10];
    let mut i = 0;
    while i < 5 {
        out[2 * i] = l[i] & MASK26;
        out[2 * i + 1] = l[i] >> 26;
        i += 1;
    }
    out
}

/// 体の元を4つ（レーン k が k 番目の鍵）。
///
/// 各演算が正しく動く入力の条件（リムの上限を、偶数番目 2^26・奇数番目 2^25 の何倍かで書く。
/// tests の proptest で、この境界ちょうどまで検証している）:
/// - `mul(a, b)`: a は 5 倍未満、b は 3.25 倍未満（b のリムを 19 倍しても 32 ビットに収まり、
///   積の和が 64 ビットに収まる）
/// - `sub(a, b)`: b は 1.5 倍未満（2p を足してから引くので負にならない）
///
/// `mul` と `carry` の結果は 1.01 倍未満になる。
#[derive(Clone, Copy)]
pub(crate) struct Fe4([__m256i; 10]);

/// 拡張座標 (X:Y:Z:T) の点を4つ
#[derive(Clone, Copy)]
pub(crate) struct Ext4 {
    x: Fe4,
    y: Fe4,
    z: Fe4,
    t: Fe4,
}

impl Ext4 {
    /// 作業領域の初期化用のゼロ値
    pub(crate) fn zeroed() -> Self {
        // SAFETY: __m256i は全ビット 0 が有効な値
        let z = Fe4(unsafe { std::mem::zeroed() });
        Self {
            x: z,
            y: z,
            z,
            t: z,
        }
    }
}

/// 加算用に前計算したアフィン点 (y+x, y-x, 2dxy) を4つ（1 行目のみ 3 つ目は 2xy）
#[derive(Clone, Copy)]
struct Niels4 {
    ypx: Fe4,
    ymx: Fe4,
    xy2d: Fe4,
}

/// 全レーンに同じ値
#[inline(always)]
unsafe fn splat(l: [u64; 10]) -> Fe4 {
    unsafe {
        let mut r = [_mm256_setzero_si256(); 10];
        for i in 0..10 {
            r[i] = _mm256_set1_epi64x(l[i].cast_signed());
        }
        Fe4(r)
    }
}

#[inline(always)]
unsafe fn add(a: &Fe4, b: &Fe4) -> Fe4 {
    unsafe {
        let mut r = a.0;
        for i in 0..10 {
            r[i] = _mm256_add_epi64(a.0[i], b.0[i]);
        }
        Fe4(r)
    }
}

/// a + 2p - b
#[inline(always)]
unsafe fn sub(a: &Fe4, b: &Fe4) -> Fe4 {
    unsafe {
        let mut r = a.0;
        for i in 0..10 {
            let p2 = _mm256_set1_epi64x(P2[i].cast_signed());
            r[i] = _mm256_sub_epi64(_mm256_add_epi64(a.0[i], p2), b.0[i]);
        }
        Fe4(r)
    }
}

/// マスク `neg`（負のレーンが全ビット 1、ほかが 0）のレーンだけ `2p - x` に反転する
#[inline(always)]
unsafe fn neg_masked(x: &Fe4, neg: __m256i) -> Fe4 {
    unsafe {
        let mut r = x.0;
        for i in 0..10 {
            let p2p1 = _mm256_set1_epi64x(P2_PLUS_1[i].cast_signed());
            r[i] = _mm256_add_epi64(_mm256_and_si256(neg, p2p1), _mm256_xor_si256(x.0[i], neg));
        }
        Fe4(r)
    }
}

#[inline(always)]
unsafe fn mul(a: &Fe4, b: &Fe4) -> Fe4 {
    let mut out = std::mem::MaybeUninit::<Fe4>::uninit();
    unsafe {
        mul_avx2(out.as_mut_ptr().cast(), a, b);
        out.assume_init()
    }
}

/// 16 本の YMM レジスタに収めつつ L1 命令キャッシュ・DSB（µop キャッシュ）に常駐させるため、
/// インライン展開を抑止し、右辺 `b[j]` はメモリオペランドとして `vpmuludq` に直接融合させる
#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn mul_avx2(out: *mut [__m256i; 10], a: &Fe4, b: &Fe4) {
    let (a, b) = (&a.0, &b.0);
    let nineteen = _mm256_set1_epi64x(19);

    macro_rules! row_hi {
        ($c0:ident, $c1:ident, $c2:ident, $c3:ident, $c4:ident, $ao:expr, $ae:expr, [$b0:expr, $b1:expr, $b2:expr, $b3:expr, $b4:expr]) => {
            $c0 = _mm256_add_epi64($c0, _mm256_mul_epu32($ao, $b0));
            $c1 = _mm256_add_epi64($c1, _mm256_mul_epu32($ae, $b1));
            $c2 = _mm256_add_epi64($c2, _mm256_mul_epu32($ao, $b2));
            $c3 = _mm256_add_epi64($c3, _mm256_mul_epu32($ae, $b3));
            $c4 = _mm256_add_epi64($c4, _mm256_mul_epu32($ao, $b4));
        };
    }

    macro_rules! row_lo {
        ($c0:ident, $c1:ident, $c2:ident, $c3:ident, $c4:ident, $ae:expr, $ao:expr, [$b0:expr, $b1:expr, $b2:expr, $b3:expr, $b4:expr]) => {
            $c0 = _mm256_add_epi64($c0, _mm256_mul_epu32($ae, $b0));
            $c1 = _mm256_add_epi64($c1, _mm256_mul_epu32($ao, $b1));
            $c2 = _mm256_add_epi64($c2, _mm256_mul_epu32($ae, $b2));
            $c3 = _mm256_add_epi64($c3, _mm256_mul_epu32($ao, $b3));
            $c4 = _mm256_add_epi64($c4, _mm256_mul_epu32($ae, $b4));
        };
    }

    // 後半 c[5..10]: i = 0..=5 は b19 を使わず、i = 6..=9 で b19[9..=6] だけを作って次の前半へ引き継ぐ
    let a0 = a[0];
    let mut ch0 = _mm256_mul_epu32(a0, b[5]);
    let mut ch1 = _mm256_mul_epu32(a0, b[6]);
    let mut ch2 = _mm256_mul_epu32(a0, b[7]);
    let mut ch3 = _mm256_mul_epu32(a0, b[8]);
    let mut ch4 = _mm256_mul_epu32(a0, b[9]);

    let a1 = a[1];
    let a1_2 = _mm256_add_epi64(a1, a1);
    row_hi!(
        ch0,
        ch1,
        ch2,
        ch3,
        ch4,
        a1,
        a1_2,
        [b[4], b[5], b[6], b[7], b[8]]
    );
    let a2 = a[2];
    row_hi!(
        ch0,
        ch1,
        ch2,
        ch3,
        ch4,
        a2,
        a2,
        [b[3], b[4], b[5], b[6], b[7]]
    );
    let a3 = a[3];
    let a3_2 = _mm256_add_epi64(a3, a3);
    row_hi!(
        ch0,
        ch1,
        ch2,
        ch3,
        ch4,
        a3,
        a3_2,
        [b[2], b[3], b[4], b[5], b[6]]
    );
    let a4 = a[4];
    row_hi!(
        ch0,
        ch1,
        ch2,
        ch3,
        ch4,
        a4,
        a4,
        [b[1], b[2], b[3], b[4], b[5]]
    );
    let a5 = a[5];
    let a5_2 = _mm256_add_epi64(a5, a5);
    row_hi!(
        ch0,
        ch1,
        ch2,
        ch3,
        ch4,
        a5,
        a5_2,
        [b[0], b[1], b[2], b[3], b[4]]
    );

    let b19_9 = _mm256_mul_epu32(b[9], nineteen);
    let a6 = a[6];
    row_hi!(
        ch0,
        ch1,
        ch2,
        ch3,
        ch4,
        a6,
        a6,
        [b19_9, b[0], b[1], b[2], b[3]]
    );
    let b19_8 = _mm256_mul_epu32(b[8], nineteen);
    let a7 = a[7];
    let a7_2 = _mm256_add_epi64(a7, a7);
    row_hi!(
        ch0,
        ch1,
        ch2,
        ch3,
        ch4,
        a7,
        a7_2,
        [b19_8, b19_9, b[0], b[1], b[2]]
    );
    let b19_7 = _mm256_mul_epu32(b[7], nineteen);
    let a8 = a[8];
    row_hi!(
        ch0,
        ch1,
        ch2,
        ch3,
        ch4,
        a8,
        a8,
        [b19_7, b19_8, b19_9, b[0], b[1]]
    );
    let b19_6 = _mm256_mul_epu32(b[6], nineteen);
    let a9 = a[9];
    let a9_2 = _mm256_add_epi64(a9, a9);
    row_hi!(
        ch0,
        ch1,
        ch2,
        ch3,
        ch4,
        a9,
        a9_2,
        [b19_6, b19_7, b19_8, b19_9, b[0]]
    );

    // ch0..ch4 を一旦 out[5..10]（L1D 上の出力先）に退避して 5 本の YMM を前半用に空ける
    unsafe {
        let out_ptr = out.cast::<__m256i>();
        out_ptr.add(5).write(ch0);
        out_ptr.add(6).write(ch1);
        out_ptr.add(7).write(ch2);
        out_ptr.add(8).write(ch3);
        out_ptr.add(9).write(ch4);
    }

    // 前半 c[0..5]
    let a0 = a[0];
    let mut cl0 = _mm256_mul_epu32(a0, b[0]);
    let mut cl1 = _mm256_mul_epu32(a0, b[1]);
    let mut cl2 = _mm256_mul_epu32(a0, b[2]);
    let mut cl3 = _mm256_mul_epu32(a0, b[3]);
    let mut cl4 = _mm256_mul_epu32(a0, b[4]);

    let a1 = a[1];
    let a1_2 = _mm256_add_epi64(a1, a1);
    row_lo!(
        cl0,
        cl1,
        cl2,
        cl3,
        cl4,
        a1_2,
        a1,
        [b19_9, b[0], b[1], b[2], b[3]]
    );
    let a2 = a[2];
    row_lo!(
        cl0,
        cl1,
        cl2,
        cl3,
        cl4,
        a2,
        a2,
        [b19_8, b19_9, b[0], b[1], b[2]]
    );
    let a3 = a[3];
    let a3_2 = _mm256_add_epi64(a3, a3);
    row_lo!(
        cl0,
        cl1,
        cl2,
        cl3,
        cl4,
        a3_2,
        a3,
        [b19_7, b19_8, b19_9, b[0], b[1]]
    );
    let a4 = a[4];
    row_lo!(
        cl0,
        cl1,
        cl2,
        cl3,
        cl4,
        a4,
        a4,
        [b19_6, b19_7, b19_8, b19_9, b[0]]
    );
    let b19_5 = _mm256_mul_epu32(b[5], nineteen);
    let a5 = a[5];
    let a5_2 = _mm256_add_epi64(a5, a5);
    row_lo!(
        cl0,
        cl1,
        cl2,
        cl3,
        cl4,
        a5_2,
        a5,
        [b19_5, b19_6, b19_7, b19_8, b19_9]
    );
    let b19_4 = _mm256_mul_epu32(b[4], nineteen);
    let a6 = a[6];
    row_lo!(
        cl0,
        cl1,
        cl2,
        cl3,
        cl4,
        a6,
        a6,
        [b19_4, b19_5, b19_6, b19_7, b19_8]
    );
    let b19_3 = _mm256_mul_epu32(b[3], nineteen);
    let a7 = a[7];
    let a7_2 = _mm256_add_epi64(a7, a7);
    row_lo!(
        cl0,
        cl1,
        cl2,
        cl3,
        cl4,
        a7_2,
        a7,
        [b19_3, b19_4, b19_5, b19_6, b19_7]
    );
    let b19_2 = _mm256_mul_epu32(b[2], nineteen);
    let a8 = a[8];
    row_lo!(
        cl0,
        cl1,
        cl2,
        cl3,
        cl4,
        a8,
        a8,
        [b19_2, b19_3, b19_4, b19_5, b19_6]
    );
    let b19_1 = _mm256_mul_epu32(b[1], nineteen);
    let a9 = a[9];
    let a9_2 = _mm256_add_epi64(a9, a9);
    row_lo!(
        cl0,
        cl1,
        cl2,
        cl3,
        cl4,
        a9_2,
        a9,
        [b19_1, b19_2, b19_3, b19_4, b19_5]
    );

    unsafe {
        let out_ptr = out.cast::<__m256i>();
        let r = carry([
            cl0,
            cl1,
            cl2,
            cl3,
            cl4,
            out_ptr.add(5).read(),
            out_ptr.add(6).read(),
            out_ptr.add(7).read(),
            out_ptr.add(8).read(),
            out_ptr.add(9).read(),
        ]);
        out.write(r.0);
    }
}

/// 各リムを 26/25 ビット + α に収める（ref10 と同じ順に、2本の繰り上がりの列を交互に進める）
#[inline(always)]
unsafe fn carry(mut c: [__m256i; 10]) -> Fe4 {
    unsafe {
        carry_step(&mut c, 0);
        carry_step(&mut c, 4);
        carry_step(&mut c, 1);
        carry_step(&mut c, 5);
        carry_step(&mut c, 2);
        carry_step(&mut c, 6);
        carry_step(&mut c, 3);
        carry_step(&mut c, 7);
        carry_step(&mut c, 4);
        carry_step(&mut c, 8);
        carry_step(&mut c, 9);
        carry_step(&mut c, 0);
        Fe4(c)
    }
}

#[inline(always)]
unsafe fn carry_step(c: &mut [__m256i; 10], k: usize) {
    unsafe {
        let (hi, lo) = if k.is_multiple_of(2) {
            let mask = _mm256_set1_epi64x(MASK26.cast_signed());
            (_mm256_srli_epi64::<26>(c[k]), _mm256_and_si256(c[k], mask))
        } else {
            let mask = _mm256_set1_epi64x(MASK25.cast_signed());
            (_mm256_srli_epi64::<25>(c[k]), _mm256_and_si256(c[k], mask))
        };
        c[k] = lo;
        if k == 9 {
            // 繰り上がりは 32 ビットを超えうるので、乗算ではなく 19 = 1 + 2 + 16 で
            let t = _mm256_add_epi64(hi, _mm256_slli_epi64::<1>(hi));
            c[0] = _mm256_add_epi64(c[0], _mm256_add_epi64(t, _mm256_slli_epi64::<4>(hi)));
        } else {
            c[k + 1] = _mm256_add_epi64(c[k + 1], hi);
        }
    }
}

/// 1 行目の点（3 つ目が 2xy）を拡張座標にする（乗算 0 回: X = 2x, Y = 2y, Z = 2, T = 2xy）
#[inline(always)]
unsafe fn to_extended(n: &Niels4) -> Ext4 {
    unsafe {
        const TWO: [u64; 10] = [2, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let x = carry(sub(&n.ypx, &n.ymx).0);
        let y = carry(add(&n.ypx, &n.ymx).0);
        Ext4 {
            x,
            y,
            z: splat(TWO),
            t: carry(n.xy2d.0),
        }
    }
}

/// 拡張座標 + アフィン点（[`crate::service::derive::comb`] の `add_niels_impl` と同じ式）。`WITH_T` が false なら
/// 最後の加算で、結果は分数の形（y = Y/Z、x = X/T。各値は `carry` の結果）
#[inline(always)]
unsafe fn add_niels<const WITH_T: bool>(p: &Ext4, q: &Niels4) -> Ext4 {
    unsafe {
        let pp = mul(&add(&p.y, &p.x), &q.ypx); // 2.02 倍 × 1 倍
        let mm = mul(&sub(&p.y, &p.x), &q.ymx); // 3.01 倍 × 1 倍
        let txy = mul(&p.t, &q.xy2d); // 1.01 倍 × 2 倍
        finish_add_niels::<WITH_T>(&pp, &mm, &p.z, &txy)
    }
}

#[inline(always)]
unsafe fn finish_add_niels<const WITH_T: bool>(pp: &Fe4, mm: &Fe4, pz: &Fe4, txy: &Fe4) -> Ext4 {
    unsafe {
        let z2 = add(pz, pz);
        let (x, y) = (sub(pp, mm), add(pp, mm)); // 3.01 倍, 2.02 倍
        let (z, t) = (add(&z2, txy), sub(&z2, txy)); // 3.03 倍, 4.02 倍
        if !WITH_T {
            // 最後の加算: 分数の形（y = Y/Z、x = X/T。comb の add_niels_last と同じ）。掛け算 3 回で済む
            return Ext4 {
                x: carry(x.0),
                y: carry(y.0),
                z: carry(t.0),
                t: carry(z.0),
            };
        }
        Ext4 {
            x: mul(&t, &x),
            y: mul(&y, &z),
            z: mul(&t, &z),
            t: mul(&y, &x),
        }
    }
}

/// 4レーンを [`Fe`] 4つに（隣り合う2リムをまとめて 51 ビットのリムにする）
#[inline(always)]
fn lanes(f: &Fe4) -> [Fe; 4] {
    // SAFETY: __m256i と [u64; 4] は同じ大きさで、どんなビット列も有効な値
    let l: [[u64; 4]; 10] = unsafe { std::mem::transmute(f.0) };
    let mut out = [Fe::ZERO; 4];
    for k in 0..4 {
        out[k] = Fe([
            l[0][k] + (l[1][k] << 26),
            l[2][k] + (l[3][k] << 26),
            l[4][k] + (l[5][k] << 26),
            l[6][k] + (l[7][k] << 26),
            l[8][k] + (l[9][k] << 26),
        ]);
    }
    out
}

/// テーブルの1エントリ: y+x, y-x, 2dxy（1 行目のみ 2xy）の 25.5 ビットのリム（各10個）と未使用の2個。
/// 64 バイト境界にそろえた 128 バイト（キャッシュライン2本）にする
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Entry([u32; 32]);

fn pack_entry(entry: [Fe; 3]) -> Entry {
    let mut e = Entry([0; 32]);
    for (f, fe) in entry.into_iter().enumerate() {
        for (dst, src) in e.0[10 * f..10 * f + 10].iter_mut().zip(split(fe.reduce())) {
            *dst = src as u32;
        }
    }
    e
}

/// [`Table`] と同じ値を 25.5 ビットのリムで持つテーブル（W = 12 で約 5.8MB）
pub struct Table4 {
    entries: Box<[[Entry; COLS]; ROWS]>,
}

impl Table4 {
    /// プロセスで1つだけ作って共有する
    pub fn get(_: Avx2) -> &'static Table4 {
        static TABLE: LazyLock<Table4> = LazyLock::new(Table4::build);
        &TABLE
    }

    fn build() -> Table4 {
        // 51 ビット版は変換にだけ使って捨てる（AVX2 を使うときは要らないので、共有のものは作らない）
        let table = Table::build();
        let mut entries: Box<[[Entry; COLS]; ROWS]> = vec![[Entry([0; 32]); COLS]; ROWS]
            .into_boxed_slice()
            .try_into()
            .unwrap_or_else(|_| unreachable!());
        for (i, row) in entries.iter_mut().enumerate() {
            for (k, dst) in row.iter_mut().enumerate() {
                let mut entry = table.entry(i, k);
                if i == 0 {
                    entry[2] = row0_xy2(entry[0], entry[1]);
                }
                *dst = pack_entry(entry);
            }
        }
        Table4 { entries }
    }

    #[inline(always)]
    fn row(&self, i: usize) -> &[Entry; COLS] {
        &self.entries[i]
    }

    /// [`Table::mul_base_batch`] と同じ計算を、4鍵ずつ AVX2 で（`N` は 4 の倍数）
    pub fn mul_base_batch<const N: usize>(
        &self,
        avx2: Avx2,
        scalars: &[[u8; 32]; N],
        out: &mut [Extended; N],
    ) {
        let _ = avx2;
        let mut acc = vec![Ext4::zeroed(); N / 4];
        // SAFETY: Avx2 があるので、CPU は AVX2 に対応している
        unsafe { self.mul_base_batch_avx2(scalars, &mut acc, out) }
    }

    #[target_feature(enable = "avx2")]
    fn mul_base_batch_avx2<const N: usize>(
        &self,
        scalars: &[[u8; 32]; N],
        acc: &mut [Ext4],
        out: &mut [Extended; N],
    ) {
        let last = unsafe { self.accumulate_until_last(scalars, acc) };
        let row = self.row(ROWS - 1);
        for g in 0..N / 4 {
            unsafe {
                if g + 1 < N / 4 {
                    prefetch(row, &last.as_chunks::<4>().0[g + 1]);
                }
                let p = gather_add_niels::<false>(&acc[g], row, &last.as_chunks::<4>().0[g]);
                let (x, y, z, t) = (lanes(&p.x), lanes(&p.y), lanes(&p.z), lanes(&p.t));
                for k in 0..4 {
                    out[4 * g + k] = Extended {
                        x: x[k],
                        y: y[k],
                        z: z[k],
                        t: t[k],
                    };
                }
            }
        }
    }

    /// [`BATCH`] 鍵の倍算から Montgomery 一括逆元・y の圧縮までを一気に行う（アロケーションなし）
    #[expect(
        clippy::too_many_arguments,
        reason = "Deriver の事前確保バッファをそのまま渡すため"
    )]
    pub(crate) fn mul_base_compress(
        &self,
        avx2: Avx2,
        scalars: &[[u8; 32]; BATCH],
        acc: &mut [Ext4; BATCH / 4],
        us: &mut [Fe; BATCH],
        zs: &mut [Fe; BATCH],
        xs: &mut [Fe; BATCH],
        xds: &mut [Fe; BATCH],
        out: &mut [[u8; 32]; BATCH],
    ) {
        let _ = avx2;
        // SAFETY: Avx2 があるので、CPU は AVX2 に対応している
        unsafe { self.mul_base_compress_avx2(scalars, acc, us, zs, xs, xds, out) }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Deriver の事前確保バッファをそのまま渡すため"
    )]
    #[target_feature(enable = "avx2")]
    fn mul_base_compress_avx2(
        &self,
        scalars: &[[u8; 32]; BATCH],
        acc: &mut [Ext4; BATCH / 4],
        us: &mut [Fe; BATCH],
        zs: &mut [Fe; BATCH],
        xs: &mut [Fe; BATCH],
        xds: &mut [Fe; BATCH],
        out: &mut [[u8; 32]; BATCH],
    ) {
        let last = unsafe { self.accumulate_until_last(scalars, acc) };
        let row = self.row(ROWS - 1);
        let last_chunks = last.as_chunks::<4>().0;
        let mut prod_z = Fe::ONE;
        for g in 0..BATCH / 4 {
            let p = unsafe {
                if g + 1 < BATCH / 4 {
                    prefetch(row, &last_chunks[g + 1]);
                }
                gather_add_niels::<false>(&acc[g], row, &last_chunks[g])
            };
            store_group_for_compress(g, &p, &mut prod_z, us, zs, xs, xds);
        }
        finish_compress_batch(prod_z, us, zs, out);
    }

    #[inline(always)]
    unsafe fn accumulate_until_last<const N: usize>(
        &self,
        scalars: &[[u8; 32]; N],
        acc: &mut [Ext4],
    ) -> [i16; N] {
        unsafe {
            const { assert!(N > 0 && N.is_multiple_of(4)) };
            let mut digits = std::mem::MaybeUninit::<[[i16; N]; ROWS]>::uninit();
            let digits_ptr = digits.as_mut_ptr().cast::<[i16; N]>();
            for (k, s) in scalars.iter().enumerate() {
                let ds = signed_digits(s);
                for i in 0..ROWS {
                    (*digits_ptr.add(i)).as_mut_ptr().add(k).write(ds[i]);
                }
            }
            let digits = digits.assume_init_ref();
            let groups = N / 4;
            let row0 = self.row(0);
            let ds0 = digits[0].as_chunks::<4>().0;
            for g in 0..groups {
                if g + 1 < groups {
                    prefetch(row0, &ds0[g + 1]);
                } else {
                    prefetch(self.row(1), &digits[1].as_chunks::<4>().0[0]);
                }
                acc[g] = gather_to_extended(row0, &ds0[g]);
            }
            for i in 1..ROWS - 1 {
                let row = self.row(i);
                let ds = digits[i].as_chunks::<4>().0;
                for g in 0..groups {
                    if g + 1 < groups {
                        prefetch(row, &ds[g + 1]);
                    } else {
                        prefetch(self.row(i + 1), &digits[i + 1].as_chunks::<4>().0[0]);
                    }
                    acc[g] = gather_add_niels::<true>(&acc[g], row, &ds[g]);
                }
            }
            digits[ROWS - 1]
        }
    }
}

/// 最後の加算の結果 `p` から `xs`, `xds`, `zs` を書き出しつつ、Montgomery の前方積 `prod_z` と `u = y * prod_z` を更新する
#[inline(always)]
fn store_group_for_compress(
    g: usize,
    p: &Ext4,
    prod_z: &mut Fe,
    us: &mut [Fe; BATCH],
    zs: &mut [Fe; BATCH],
    xs: &mut [Fe; BATCH],
    xds: &mut [Fe; BATCH],
) {
    let (x, y, z, t) = (lanes(&p.x), lanes(&p.y), lanes(&p.z), lanes(&p.t));
    for k in 0..4 {
        let idx = 4 * g + k;
        xs[idx] = x[k];
        xds[idx] = t[k];
        zs[idx] = z[k];
        if idx == 0 {
            us[0] = y[0];
            *prod_z = z[0];
        } else {
            let next_prod = *prod_z * z[k];
            us[idx] = y[k] * *prod_z;
            *prod_z = next_prod;
        }
    }
}

/// `prod_z` の逆元 1 回から、後ろの鍵から順に圧縮形式 `out` を書き出す
#[inline(always)]
fn finish_compress_batch(
    prod_z: Fe,
    us: &[Fe; BATCH],
    zs: &[Fe; BATCH],
    out: &mut [[u8; 32]; BATCH],
) {
    let mut inv = prod_z.invert();
    for idx in (1..BATCH).rev() {
        let next_inv = inv * zs[idx];
        out[idx] = (us[idx] * inv).to_bytes();
        inv = next_inv;
    }
    out[0] = (us[0] * inv).to_bytes();
}

#[inline(always)]
unsafe fn load_q(p: [*const u32; 4], offset: usize) -> [__m256i; 4] {
    unsafe {
        let v0 = _mm256_cvtepu32_epi64(_mm_loadu_si128(p[0].add(offset).cast()));
        let v1 = _mm256_cvtepu32_epi64(_mm_loadu_si128(p[1].add(offset).cast()));
        let v2 = _mm256_cvtepu32_epi64(_mm_loadu_si128(p[2].add(offset).cast()));
        let v3 = _mm256_cvtepu32_epi64(_mm_loadu_si128(p[3].add(offset).cast()));
        let t0 = _mm256_unpacklo_epi64(v0, v1);
        let t1 = _mm256_unpackhi_epi64(v0, v1);
        let t2 = _mm256_unpacklo_epi64(v2, v3);
        let t3 = _mm256_unpackhi_epi64(v2, v3);
        [
            _mm256_permute2x128_si256::<0x20>(t0, t2),
            _mm256_permute2x128_si256::<0x20>(t1, t3),
            _mm256_permute2x128_si256::<0x31>(t0, t2),
            _mm256_permute2x128_si256::<0x31>(t1, t3),
        ]
    }
}

/// 4つの鍵それぞれの 10 リムへのポインタから、1つの [`Fe4`] だけを読み込んで転置する
#[inline(always)]
unsafe fn load_fe4(p: [*const u32; 4]) -> Fe4 {
    unsafe {
        let [l0, l1, l2, l3] = load_q(p, 0);
        let [l4, l5, l6, l7] = load_q(p, 4);
        // 残りのリム 8・9（各 8 バイト）は XMM で読んでまとめる（未使用の 30・31 語目は読まない）
        let u0 = _mm_cvtepu32_epi64(_mm_loadl_epi64(p[0].add(8).cast()));
        let u1 = _mm_cvtepu32_epi64(_mm_loadl_epi64(p[1].add(8).cast()));
        let u2 = _mm_cvtepu32_epi64(_mm_loadl_epi64(p[2].add(8).cast()));
        let u3 = _mm_cvtepu32_epi64(_mm_loadl_epi64(p[3].add(8).cast()));
        let l8 = _mm256_set_m128i(_mm_unpacklo_epi64(u2, u3), _mm_unpacklo_epi64(u0, u1));
        let l9 = _mm256_set_m128i(_mm_unpackhi_epi64(u2, u3), _mm_unpackhi_epi64(u0, u1));
        Fe4([l0, l1, l2, l3, l4, l5, l6, l7, l8, l9])
    }
}

/// 4鍵ぶんのエントリのポインタ（負の桁は `y+x` と `y-x` のポインタを最初から入れ替える）と負のマスク
#[inline(always)]
unsafe fn entry_ptrs(
    row: &[Entry; COLS],
    d: &[i16; 4],
) -> ([*const u32; 4], [*const u32; 4], [*const u32; 4], __m256i) {
    unsafe {
        let mut ypx = [std::ptr::null(); 4];
        let mut ymx = [std::ptr::null(); 4];
        let mut xy2d = [std::ptr::null(); 4];
        for k in 0..4 {
            let base = row[usize::from(d[k].unsigned_abs())].0.as_ptr();
            let p10 = base.add(10);
            (ypx[k], ymx[k]) = if d[k] < 0 { (p10, base) } else { (base, p10) };
            xy2d[k] = base.add(20);
        }
        let dv = _mm256_set_epi64x(
            i64::from(d[3]),
            i64::from(d[2]),
            i64::from(d[1]),
            i64::from(d[0]),
        );
        let neg = _mm256_cmpgt_epi64(_mm256_setzero_si256(), dv);
        (ypx, ymx, xy2d, neg)
    }
}

/// 1 行目から 4 鍵ぶんの拡張座標を作る
#[inline(always)]
unsafe fn gather_to_extended(row: &[Entry; COLS], d: &[i16; 4]) -> Ext4 {
    unsafe {
        let (p_ypx, p_ymx, p_xy2, neg) = entry_ptrs(row, d);
        let ypx = load_fe4(p_ypx);
        let ymx = load_fe4(p_ymx);
        let x = carry(sub(&ypx, &ymx).0);
        let y = carry(add(&ypx, &ymx).0);
        let xy2 = neg_masked(&load_fe4(p_xy2), neg);
        const TWO: [u64; 10] = [2, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        Ext4 {
            x,
            y,
            z: splat(TWO),
            t: carry(xy2.0),
        }
    }
}

/// 30 本の YMM を一度に抱えてスタックに溢れさせないよう、`y+x`・`y-x`・`2dxy` を 1 つずつ読んで掛ける
#[inline(always)]
unsafe fn gather_add_niels<const WITH_T: bool>(
    p: &Ext4,
    row: &[Entry; COLS],
    d: &[i16; 4],
) -> Ext4 {
    unsafe {
        let (p_ypx, p_ymx, p_xy2d, neg) = entry_ptrs(row, d);
        let pp = mul(&add(&p.y, &p.x), &load_fe4(p_ypx));
        let mm = mul(&sub(&p.y, &p.x), &load_fe4(p_ymx));
        let q_xy2d = neg_masked(&load_fe4(p_xy2d), neg);
        let txy = mul(&p.t, &q_xy2d);
        finish_add_niels::<WITH_T>(&pp, &mm, &p.z, &txy)
    }
}

/// 定数時間の倍算（[`ct`]）の 1 行の組数（8 個ずつ）
const CT_GROUPS: usize = (ct::cols(ct::W_AVX2) - 1).div_ceil(8);

/// 定数時間の倍算（[`ct`]）の表。並べ替え命令（`vpermd`）の 8 レーンすべてで 8 鍵ぶんを一度に選べるよう、
/// 行・リムごとに 1 番目以降のエントリの同じリムを 8 個ずつ並べ、0 番目のエントリは別に持つ
pub struct CtTable4 {
    /// [行][リム q（30）][8 個の組 c] の 8 リム。組 c の j 番目は 1 + 8c + j 番目のエントリ
    perm: Box<[Limbs8]>,
    /// [行] の 0 番目のエントリの 30 リム（最上位の行以外は単位元）
    zero: Box<[[u32; 32]]>,
    /// 1行の 8 個の組の数
    groups: usize,
}

#[derive(Clone, Copy)]
#[repr(C, align(32))]
struct Limbs8([u32; 8]);

impl CtTable4 {
    /// プロセスで1つだけ作って共有する（幅 [`ct::W_AVX2`]）
    pub fn get(_: Avx2) -> &'static CtTable4 {
        static TABLE: LazyLock<CtTable4> = LazyLock::new(|| CtTable4::build(ct::W_AVX2));
        &TABLE
    }

    fn build(w: usize) -> CtTable4 {
        let cols = ct::cols(w);
        let groups = (cols - 1).div_ceil(8);
        assert!(groups <= 16, "表引きのマスクは 16 組まで");
        let entries: Vec<[u32; 32]> = ct::table(w)
            .into_iter()
            .enumerate()
            .map(|(idx, mut entry)| {
                if idx < cols {
                    entry[2] = row0_xy2(entry[0], entry[1]);
                }
                pack_entry(entry).0
            })
            .collect();
        let mut perm = Vec::new();
        let mut zero = Vec::new();
        for row in entries.chunks(cols) {
            zero.push(row[0]);
            for q in 0..30 {
                for c in 0..groups {
                    perm.push(Limbs8(std::array::from_fn(|j| {
                        row.get(1 + 8 * c + j).map_or(0, |e| e[q])
                    })));
                }
            }
        }
        CtTable4 {
            perm: perm.into_boxed_slice(),
            zero: zero.into_boxed_slice(),
            groups,
        }
    }

    /// [`Table4::mul_base_batch`] の定数時間版（[`ct`]。`N` は 4 の倍数）
    pub fn mul_base_batch<const N: usize>(
        &self,
        avx2: Avx2,
        scalars: &[[u8; 32]; N],
        out: &mut [Extended; N],
    ) {
        let _ = avx2;
        assert_eq!(self.groups, CT_GROUPS);
        let mut acc = vec![Ext4::zeroed(); N / 4];
        // SAFETY: Avx2 があるので、CPU は AVX2 に対応している
        unsafe {
            self.mul_base_batch_avx2::<{ ct::W_AVX2 }, { ct::rows(ct::W_AVX2) }, CT_GROUPS, N>(
                scalars, &mut acc, out,
            )
        }
    }

    #[target_feature(enable = "avx2")]
    fn mul_base_batch_avx2<const W: usize, const R: usize, const G: usize, const N: usize>(
        &self,
        scalars: &[[u8; 32]; N],
        acc: &mut [Ext4],
        out: &mut [Extended; N],
    ) {
        const { assert!(N > 0 && N.is_multiple_of(4)) };
        let last = unsafe { self.accumulate_ct_until_last::<W, R, G, N>(scalars, acc) };
        let pairs = N / 8;
        unsafe {
            for p in 0..pairs {
                let d8: &[i16; 8] = last[8 * p..8 * p + 8].try_into().unwrap();
                let (q0, q1) = self.select_pair::<G>(R - 1, d8);
                let r0 = add_niels::<false>(&acc[2 * p], &q0);
                let r1 = add_niels::<false>(&acc[2 * p + 1], &q1);
                for (sub_g, r) in [(0, &r0), (1, &r1)] {
                    let (x, y, z, t) = (lanes(&r.x), lanes(&r.y), lanes(&r.z), lanes(&r.t));
                    let base = 8 * p + 4 * sub_g;
                    for k in 0..4 {
                        out[base + k] = Extended {
                            x: x[k],
                            y: y[k],
                            z: z[k],
                            t: t[k],
                        };
                    }
                }
            }
            if !N.is_multiple_of(8) {
                let g = N / 4 - 1;
                let d4: &[i16; 4] = last[4 * g..4 * g + 4].try_into().unwrap();
                let d8 = [d4[0], d4[1], d4[2], d4[3], d4[0], d4[1], d4[2], d4[3]];
                let (q0, _) = self.select_pair::<G>(R - 1, &d8);
                let r = add_niels::<false>(&acc[g], &q0);
                let (x, y, z, t) = (lanes(&r.x), lanes(&r.y), lanes(&r.z), lanes(&r.t));
                for k in 0..4 {
                    out[4 * g + k] = Extended {
                        x: x[k],
                        y: y[k],
                        z: z[k],
                        t: t[k],
                    };
                }
            }
        }
    }

    /// [`Table4::mul_base_compress`] の定数時間版（アロケーションなし、8 鍵ずつ `vpermd` で表を引く）
    #[expect(
        clippy::too_many_arguments,
        reason = "Deriver の事前確保バッファをそのまま渡すため"
    )]
    pub(crate) fn mul_base_compress(
        &self,
        avx2: Avx2,
        scalars: &[[u8; 32]; BATCH],
        acc: &mut [Ext4; BATCH / 4],
        us: &mut [Fe; BATCH],
        zs: &mut [Fe; BATCH],
        xs: &mut [Fe; BATCH],
        xds: &mut [Fe; BATCH],
        out: &mut [[u8; 32]; BATCH],
    ) {
        let _ = avx2;
        assert_eq!(self.groups, CT_GROUPS);
        // SAFETY: Avx2 があるので、CPU は AVX2 に対応している
        unsafe {
            self.mul_base_compress_avx2::<{ ct::W_AVX2 }, { ct::rows(ct::W_AVX2) }, CT_GROUPS>(
                scalars, acc, us, zs, xs, xds, out,
            )
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Deriver の事前確保バッファをそのまま渡すため"
    )]
    #[target_feature(enable = "avx2")]
    fn mul_base_compress_avx2<const W: usize, const R: usize, const G: usize>(
        &self,
        scalars: &[[u8; 32]; BATCH],
        acc: &mut [Ext4; BATCH / 4],
        us: &mut [Fe; BATCH],
        zs: &mut [Fe; BATCH],
        xs: &mut [Fe; BATCH],
        xds: &mut [Fe; BATCH],
        out: &mut [[u8; 32]; BATCH],
    ) {
        let last = unsafe { self.accumulate_ct_until_last::<W, R, G, BATCH>(scalars, acc) };
        let last_pairs = last.as_chunks::<8>().0;
        let mut prod_z = Fe::ONE;
        for (p, d8) in last_pairs.iter().enumerate() {
            let (r0, r1) = unsafe {
                let (q0, q1) = self.select_pair::<G>(R - 1, d8);
                (
                    add_niels::<false>(&acc[2 * p], &q0),
                    add_niels::<false>(&acc[2 * p + 1], &q1),
                )
            };
            store_group_for_compress(2 * p, &r0, &mut prod_z, us, zs, xs, xds);
            store_group_for_compress(2 * p + 1, &r1, &mut prod_z, us, zs, xs, xds);
        }
        finish_compress_batch(prod_z, us, zs, out);
    }

    #[inline(always)]
    unsafe fn accumulate_ct_until_last<
        const W: usize,
        const R: usize,
        const G: usize,
        const N: usize,
    >(
        &self,
        scalars: &[[u8; 32]; N],
        acc: &mut [Ext4],
    ) -> [i16; N] {
        unsafe {
            let mut digits = std::mem::MaybeUninit::<[[i16; N]; R]>::uninit();
            let digits_ptr = digits.as_mut_ptr().cast::<[i16; N]>();
            for (k, s) in scalars.iter().enumerate() {
                let ds = ct::digits::<W, R>(s);
                for i in 0..R {
                    (*digits_ptr.add(i)).as_mut_ptr().add(k).write(ds[i]);
                }
            }
            let digits = digits.assume_init_ref();
            let pairs = N / 8;
            for p in 0..pairs {
                let d8: &[i16; 8] = digits[0][8 * p..8 * p + 8].try_into().unwrap();
                let (q0, q1) = self.select_pair::<G>(0, d8);
                acc[2 * p] = to_extended(&q0);
                acc[2 * p + 1] = to_extended(&q1);
            }
            if !N.is_multiple_of(8) {
                let g = N / 4 - 1;
                let d4: &[i16; 4] = digits[0][4 * g..4 * g + 4].try_into().unwrap();
                let d8 = [d4[0], d4[1], d4[2], d4[3], d4[0], d4[1], d4[2], d4[3]];
                let (q0, _) = self.select_pair::<G>(0, &d8);
                acc[g] = to_extended(&q0);
            }
            for i in 1..R - 1 {
                for p in 0..pairs {
                    let d8: &[i16; 8] = digits[i][8 * p..8 * p + 8].try_into().unwrap();
                    let (q0, q1) = self.select_pair::<G>(i, d8);
                    acc[2 * p] = add_niels::<true>(&acc[2 * p], &q0);
                    acc[2 * p + 1] = add_niels::<true>(&acc[2 * p + 1], &q1);
                }
                if !N.is_multiple_of(8) {
                    let g = N / 4 - 1;
                    let d4: &[i16; 4] = digits[i][4 * g..4 * g + 4].try_into().unwrap();
                    let d8 = [d4[0], d4[1], d4[2], d4[3], d4[0], d4[1], d4[2], d4[3]];
                    let (q0, _) = self.select_pair::<G>(i, &d8);
                    acc[g] = add_niels::<true>(&acc[g], &q0);
                }
            }
            digits[R - 1]
        }
    }

    /// 定数時間の表引き: `vpermd` の 32 ビット 8 レーンすべてに 8 鍵ぶんの番号を入れ、1 回の走査で
    /// 2 組（4 鍵 × 2）の [`Niels4`] を同時に作る。
    /// `abs == 0` のとき `idx = -1 = 0xffff_ffff`、`idx >> 3 = 0x1fff_ffff` となってどの組番号 `0..G` とも
    /// 一致しないため、`is_zero` と `in_group[0..G]` は互いに排他的になり、遅い `vpblendvb` を使わず
    /// `vpand` と `vpor` だけで選べる。読む場所と命令の列は桁の値によらない
    #[inline(always)]
    unsafe fn select_pair<const G: usize>(&self, i: usize, d: &[i16; 8]) -> (Niels4, Niels4) {
        unsafe {
            let zero256 = _mm256_setzero_si256();
            let d8 = _mm256_cvtepi16_epi32(_mm_loadu_si128(d.as_ptr().cast()));
            let neg8 = _mm256_cmpgt_epi32(zero256, d8);
            let abs8 = _mm256_abs_epi32(d8);
            let is_zero = _mm256_cmpeq_epi32(abs8, zero256);
            let idx8 = _mm256_sub_epi32(abs8, _mm256_set1_epi32(1));
            let group8 = _mm256_srli_epi32::<3>(idx8);

            let mut in_group = [zero256; G];
            for c in 0..G {
                in_group[c] = _mm256_cmpeq_epi32(group8, _mm256_set1_epi32(c as i32));
            }

            let zero_row = &self.zero[i];
            let limbs = &self.perm[i * 30 * G..(i + 1) * 30 * G];

            macro_rules! pick_limb {
                ($q:expr) => {{
                    let q = $q;
                    let base_ptr = limbs.as_ptr().add(q * G);
                    let mut r =
                        _mm256_and_si256(is_zero, _mm256_set1_epi32(zero_row[q].cast_signed()));
                    for c in 0..G {
                        let v = _mm256_load_si256((*base_ptr.add(c)).0.as_ptr().cast());
                        let p = _mm256_permutevar8x32_epi32(v, idx8);
                        r = _mm256_or_si256(r, _mm256_and_si256(in_group[c], p));
                    }
                    r
                }};
            }

            let mut ypx0 = [zero256; 10];
            let mut ypx1 = [zero256; 10];
            let mut ymx0 = [zero256; 10];
            let mut ymx1 = [zero256; 10];
            for m in 0..10 {
                let rypx = pick_limb!(m);
                let rymx = pick_limb!(10 + m);
                // 負の桁のレーンだけ y+x と y-x を 8 鍵まとめて入れ替えてから 64 ビット 4 レーン × 2 に広げる
                let diff = _mm256_and_si256(_mm256_xor_si256(rypx, rymx), neg8);
                let sypx = _mm256_xor_si256(rypx, diff);
                let symx = _mm256_xor_si256(rymx, diff);
                ypx0[m] = _mm256_cvtepu32_epi64(_mm256_castsi256_si128(sypx));
                ypx1[m] = _mm256_cvtepu32_epi64(_mm256_extracti128_si256::<1>(sypx));
                ymx0[m] = _mm256_cvtepu32_epi64(_mm256_castsi256_si128(symx));
                ymx1[m] = _mm256_cvtepu32_epi64(_mm256_extracti128_si256::<1>(symx));
            }

            let mut xy2d0 = [zero256; 10];
            let mut xy2d1 = [zero256; 10];
            for m in 0..10 {
                let rxy = pick_limb!(20 + m);
                xy2d0[m] = _mm256_cvtepu32_epi64(_mm256_castsi256_si128(rxy));
                xy2d1[m] = _mm256_cvtepu32_epi64(_mm256_extracti128_si256::<1>(rxy));
            }
            let neg_lo = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(neg8));
            let neg_hi = _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(neg8));

            (
                Niels4 {
                    ypx: Fe4(ypx0),
                    ymx: Fe4(ymx0),
                    xy2d: neg_masked(&Fe4(xy2d0), neg_lo),
                },
                Niels4 {
                    ypx: Fe4(ypx1),
                    ymx: Fe4(ymx1),
                    xy2d: neg_masked(&Fe4(xy2d1), neg_hi),
                },
            )
        }
    }
}

/// 4鍵ぶんの表の値（1エントリ = 64 バイトの行2つ）を L1 に読み込み始める
#[inline(always)]
unsafe fn prefetch(row: &[Entry; COLS], d: &[i16; 4]) {
    unsafe {
        for &x in d {
            let p: *const i8 = (&raw const row[usize::from(x.unsigned_abs())]).cast();
            _mm_prefetch::<_MM_HINT_T0>(p);
            _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(64));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::property::check;
    use crate::rfc8032;
    use crate::rfc8032::secret_expand;
    use crate::rfc8032::to_le32;
    use crate::rfc8032::{Vector, vectors};
    use crate::service::derive::comb::compress_frac;
    use crate::simd_support::available;
    use curve25519_dalek::edwards::EdwardsPoint;
    use curve25519_dalek::scalar::clamp_integer;
    use num_bigint::BigInt;
    use num_integer::Integer;
    use proptest::collection::vec;
    use proptest::option::weighted;
    use proptest::prelude::*;
    use rstest::{fixture, rstest};
    use similar_asserts::assert_eq;
    use std::array::from_fn;
    use std::mem::transmute;

    /// このマシンで AVX2 が使えなければテストを飛ばす（MEIKEY_REQUIRE_SIMD に avx2 があれば失敗させる）
    #[fixture]
    fn avx2() -> Option<Avx2> {
        available("avx2", Avx2::detect())
    }

    /// 4レーンぶんのリム（lanes[k][i] = k 番目の元の i 番目のリム）から
    fn fe4(lanes: [[u64; 10]; 4]) -> Fe4 {
        Fe4(from_fn(|i| {
            let v = [lanes[0][i], lanes[1][i], lanes[2][i], lanes[3][i]];
            // SAFETY: 同じ大きさで、どんなビット列も有効な値
            unsafe { transmute::<[u64; 4], __m256i>(v) }
        }))
    }

    fn raw_lanes(f: &Fe4) -> [[u64; 10]; 4] {
        // SAFETY: 同じ大きさで、どんなビット列も有効な値
        let l = f.0.map(|v| unsafe { transmute::<__m256i, [u64; 4]>(v) });
        from_fn(|k| from_fn(|i| l[i][k]))
    }

    /// リムが表す整数（mod を取らない）
    fn value(l: &[u64; 10]) -> BigInt {
        (0..10).fold(BigInt::from(0), |acc, i| {
            acc + (BigInt::from(l[i]) << (i * 51).div_ceil(2))
        })
    }

    fn modp(x: &BigInt) -> BigInt {
        x.mod_floor(&rfc8032::P)
    }

    fn base(i: usize) -> u64 {
        if i.is_multiple_of(2) {
            1 << 26
        } else {
            1 << 25
        }
    }

    /// 各リムが `base * num / den` 未満の元を4レーン。境界の値（0、最大）を多めに混ぜる
    fn fe4_below(num: u64, den: u64) -> impl Strategy<Value = [[u64; 10]; 4]> {
        any::<[[u64; 10]; 4]>().prop_map(move |r| {
            r.map(|l| {
                from_fn(|i| {
                    let max = base(i) * num / den - 1;
                    match l[i] % 9 {
                        0 => 0,
                        1 | 2 => max,
                        _ => (l[i] >> 4) % (max + 1),
                    }
                })
            })
        })
    }

    fn below(f: &Fe4, num: u64, den: u64) -> bool {
        raw_lanes(f)
            .iter()
            .all(|l| (0..10).all(|i| l[i] < base(i) * num / den))
    }

    #[derive(Debug, Clone, Copy)]
    enum Arith {
        Add,
        Sub,
        Mul,
        Carry,
        Neg,
    }

    /// 4レーンの体演算が、多倍長整数の計算と一致する（入力は `Fe4` に書いた条件ちょうどまで）。
    /// 乗算と繰り上げの結果は 1.01 倍未満
    #[rstest]
    fn arithmetic_matches_bigint(
        #[values(Arith::Add, Arith::Sub, Arith::Mul, Arith::Carry, Arith::Neg)] op: Arith,
        avx2: Option<Avx2>,
    ) {
        let Some(_) = avx2 else { return };
        // (a の上限, b の上限) を分数で
        let ((an, ad), (bn, bd)) = match op {
            Arith::Add => ((4, 1), (4, 1)),
            Arith::Sub => ((4, 1), (3, 2)),
            Arith::Mul => ((5, 1), (13, 4)),
            Arith::Carry => ((1 << 37, 1), (1, 1)),
            Arith::Neg => ((3, 2), (1, 1)),
        };
        check(
            1024,
            (fe4_below(an, ad), fe4_below(bn, bd), any::<u8>()),
            |(a, b, k)| {
                // SAFETY: avx2() で対応を確かめた
                let got = unsafe {
                    let (x, y) = (fe4(a), fe4(b));
                    match op {
                        Arith::Add => add(&x, &y),
                        Arith::Sub => sub(&x, &y),
                        Arith::Mul => mul(&x, &y),
                        Arith::Carry => carry(x.0),
                        Arith::Neg => {
                            let m = _mm256_set_epi64x(
                                -i64::from(k >> 3 & 1),
                                -i64::from(k >> 2 & 1),
                                -i64::from(k >> 1 & 1),
                                -i64::from(k & 1),
                            );
                            neg_masked(&x, m)
                        }
                    }
                };
                for lane in 0..4 {
                    let (va, vb) = (value(&a[lane]), value(&b[lane]));
                    let g = value(&raw_lanes(&got)[lane]);
                    match op {
                        Arith::Add => prop_assert_eq!(g, va + vb),
                        Arith::Sub => prop_assert_eq!(modp(&g), modp(&(va - vb))),
                        Arith::Mul => prop_assert_eq!(modp(&g), modp(&(va * vb))),
                        Arith::Carry => prop_assert_eq!(modp(&g), modp(&va)),
                        Arith::Neg if k >> lane & 1 == 1 => prop_assert_eq!(modp(&g), modp(&-va)),
                        Arith::Neg => prop_assert_eq!(raw_lanes(&got)[lane], a[lane]),
                    }
                }
                if let Arith::Mul | Arith::Carry = op {
                    prop_assert!(below(&got, 101, 100), "1.01 倍以上: {:?}", raw_lanes(&got));
                }
                if let Arith::Neg = op {
                    prop_assert!(below(&got, 2, 1), "2 倍以上: {:?}", raw_lanes(&got));
                }
                Ok(())
            },
        );
    }

    /// [`lanes`] は隣り合う2リムをまとめて、同じ値の 51 ビットのリムにする
    #[rstest]
    fn lanes_keep_value() {
        check(256, fe4_below(2, 1), |a| {
            for (k, fe) in lanes(&fe4(a)).into_iter().enumerate() {
                let v =
                    fe.0.iter()
                        .rev()
                        .fold(BigInt::from(0), |acc, &l| (acc << 51) + l);
                prop_assert_eq!(v, value(&a[k]));
            }
            Ok(())
        });
    }

    fn compress(p: &Extended) -> [u8; 32] {
        compress_frac(p)
    }

    fn dalek(s: &[u8; 32]) -> [u8; 32] {
        EdwardsPoint::mul_base(&curve25519_dalek::Scalar::from_bytes_mod_order(*s))
            .compress()
            .to_bytes()
    }

    /// 8鍵（4レーン × 2組）をまとめて倍算すると、どの位置の鍵も curve25519-dalek と一致する。
    /// 桁が 0（m = 0）・負（符号の反転）・最大の鍵を混ぜる（どれもクランプ済み）
    #[rstest]
    fn mul_base_batch_matches_dalek(avx2: Option<Avx2>, #[values(false, true)] ct: bool) {
        let Some(avx2) = avx2 else { return };
        let special = [
            {
                let mut s = [0u8; 32];
                s[31] = 0x40; // 2^254: m = 0 で、桁がすべて 0
                s
            },
            clamp_integer([0xff; 32]), // 全桁で繰り上がる
            clamp_integer([0x88; 32]), // 桁が正・負に入り混じる
            clamp_integer([0x77; 32]),
        ];
        let strategy = (
            vec(any::<[u8; 32]>(), 8),
            vec(weighted(0.25, 0..special.len()), 8),
        );
        check(64, strategy, |(random, pick)| {
            let s: [[u8; 32]; 8] = from_fn(|k| match pick[k] {
                Some(i) => special[i],
                None => clamp_integer(random[k]),
            });
            let mut out = [Extended::IDENTITY; 8];
            match ct {
                true => CtTable4::get(avx2).mul_base_batch(avx2, &s, &mut out),
                false => Table4::get(avx2).mul_base_batch(avx2, &s, &mut out),
            }
            for (k, (p, s)) in out.iter().zip(&s).enumerate() {
                prop_assert_eq!(compress(p), dalek(s), "#{}", k);
            }
            Ok(())
        });
    }

    /// RFC 8032 Section 7.1 のテストベクタの秘密スカラーで、参照実装と一致する
    #[rstest]
    fn mul_base_batch_matches_rfc_vectors(
        avx2: Option<Avx2>,
        vectors: Vec<Vector>,
        #[values(false, true)] ct: bool,
    ) {
        let Some(avx2) = avx2 else { return };
        let v = vectors;
        let s: [[u8; 32]; 4] = from_fn(|k| to_le32(&secret_expand(&v[k].secret).0));
        let mut out = [Extended::IDENTITY; 4];
        match ct {
            true => CtTable4::get(avx2).mul_base_batch(avx2, &s, &mut out),
            false => Table4::get(avx2).mul_base_batch(avx2, &s, &mut out),
        }
        for (k, p) in out.iter().enumerate() {
            assert_eq!(compress(p), v[k].public, "TEST {}", v[k].name);
        }
    }
}
