//! AVX-512 で8つのシードの SHA-512 を同時に計算する（秘密スカラーを作るため専用）
//!
//! シードは 32 バイトなので、パディングを含めて SHA-512 のブロック1つに収まる。
//! 512 ビットレジスタの 64 ビットのレーン8つに8つのシードの同じワードを入れ、80 ラウンドを8つ同時に進める。
//! スカラーには SHA-512 の前半 32 バイトだけを使うので、出力も前半だけ計算する。
//! `W[4] = 2^63`・`W[5..=14] = 0`・`W[15] = 256` が固定であることを使い、0 の加算と不要な `σ0`・`σ1` を省く。
//!
//! AVX-512 の命令で、AVX2 版（[`crate::service::derive::sha512x4`]）では数命令かかっていた操作を1命令にしている:
//! - 64 ビットの回転: `vprorq`（AVX2 はシフト2回と OR）
//! - 3入力の論理演算（Σ の XOR 3つ・Ch・Maj）: `vpternlogq`（AVX2 は2〜4命令）
//! - 入力と出力の並べ替え: 8シードを 512 ビットずつ読み、`vpermt2q`（2レジスタからの任意の並べ替え）で
//!   「シードごと」と「ワードごと」を入れ替える。バイト順の反転は `vpshufb`

use crate::service::derive::avx512::Avx512;
use crate::service::derive::sha512::{
    CounterMid, IV, K, K4_W4, K15_W15, S0_W4, S0_W15, S1_W15, W4, W15,
};
use std::arch::x86_64::*;

/// 8つのシードの `SHA-512(seed)[..32]`
pub fn prefixes(avx512: Avx512, seeds: &[[u8; 32]; 8]) -> [[u8; 32]; 8] {
    let _ = avx512;
    // SAFETY: Avx512 があるので、CPU は下の target_feature の命令に対応している
    unsafe { prefixes_avx512(seeds) }
}

/// [`CounterMid`] から連続する 8 つの通し番号 `start..start+8` の `SHA-512[..32]`
pub fn prefixes_counter(avx512: Avx512, mid: &CounterMid, start: u64) -> [[u8; 32]; 8] {
    let _ = avx512;
    // SAFETY: Avx512 があるので、CPU は下の target_feature の命令に対応している
    unsafe { prefixes_counter_avx512(mid, start) }
}

// 以下の unsafe fn は AVX-512（F・BW）の命令を呼ぶだけで、対応した CPU でだけ呼ぶこと。
// クロージャ（`map` や `from_fn`）は `#[target_feature]` を引き継がないため使わない。

/// `vpternlogq` の真理値表（ビット `4a + 2b + c` が `f(a, b, c)`）
const XOR3: i32 = 0x96;
/// Ch(e, f, g) = e ? f : g
const CH: i32 = 0xca;
/// Maj(a, b, c) = 3つのうち2つ以上が 1
const MAJ: i32 = 0xe8;

#[inline(always)]
unsafe fn set1(x: u64) -> __m512i {
    unsafe { _mm512_set1_epi64(x.cast_signed()) }
}

#[inline(always)]
unsafe fn add(a: __m512i, b: __m512i) -> __m512i {
    unsafe { _mm512_add_epi64(a, b) }
}

/// Σ: 3つの右回転の XOR
#[inline(always)]
unsafe fn big_sigma<const A: i32, const B: i32, const C: i32>(x: __m512i) -> __m512i {
    unsafe {
        let (a, b, c) = (
            _mm512_ror_epi64::<A>(x),
            _mm512_ror_epi64::<B>(x),
            _mm512_ror_epi64::<C>(x),
        );
        _mm512_ternarylogic_epi64::<XOR3>(a, b, c)
    }
}

/// σ: 2つの右回転と右シフトの XOR
#[inline(always)]
unsafe fn small_sigma<const A: i32, const B: i32, const C: u32>(x: __m512i) -> __m512i {
    unsafe {
        let (a, b, c) = (
            _mm512_ror_epi64::<A>(x),
            _mm512_ror_epi64::<B>(x),
            _mm512_srli_epi64::<C>(x),
        );
        _mm512_ternarylogic_epi64::<XOR3>(a, b, c)
    }
}

#[inline(always)]
unsafe fn sigma0(x: __m512i) -> __m512i {
    unsafe { small_sigma::<1, 8, 7>(x) }
}

#[inline(always)]
unsafe fn sigma1(x: __m512i) -> __m512i {
    unsafe { small_sigma::<19, 61, 6>(x) }
}

#[inline(always)]
unsafe fn round_kw(s: &mut [__m512i; 8], kw: __m512i) {
    unsafe {
        let [a, b, c, d, e, f, g, h] = *s;
        let ch = _mm512_ternarylogic_epi64::<CH>(e, f, g);
        let t1 = add(add(h, big_sigma::<14, 18, 41>(e)), add(ch, kw));
        let maj = _mm512_ternarylogic_epi64::<MAJ>(a, b, c);
        let t2 = add(big_sigma::<28, 34, 39>(a), maj);
        *s = [add(t1, t2), a, b, c, add(d, t1), e, f, g];
    }
}

#[inline(always)]
unsafe fn round_w(s: &mut [__m512i; 8], kt: u64, wt: __m512i) {
    unsafe { round_kw(s, add(set1(kt), wt)) }
}

#[inline(always)]
unsafe fn round_full(s: &mut [__m512i; 8], w: &mut [__m512i; 16], t: usize) {
    unsafe {
        let wt = add(
            add(sigma1(w[(t - 2) % 16]), w[(t - 7) % 16]),
            add(sigma0(w[(t - 15) % 16]), w[t % 16]),
        );
        w[t % 16] = wt;
        round_w(s, K[t], wt);
    }
}

macro_rules! const_rounds {
    ($s:ident; $($t:literal)*) => {
        $( round_kw($s, set1(K[$t])); )*
    };
}

macro_rules! full_rounds {
    ($s:ident, $w:ident; $($t:literal)*) => {
        $( round_full(&mut $s, &mut $w, $t); )*
    };
}

/// 64 ビットのワードごとにバイト順を反転する（ビッグエンディアン ⇔ リトルエンディアン）
#[inline(always)]
unsafe fn bswap64(x: __m512i) -> __m512i {
    unsafe {
        // 128 ビットごとに同じ並べ替え: 各ワードのバイト 7..0
        let m = _mm512_broadcast_i32x4(_mm_set_epi8(
            8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7,
        ));
        _mm512_shuffle_epi8(x, m)
    }
}

/// `vpermt2q` の添字（0〜7 が1つ目のレジスタ、8〜15 が2つ目のレジスタのワード）
#[inline(always)]
unsafe fn idx(i: [i64; 8]) -> __m512i {
    unsafe { _mm512_set_epi64(i[7], i[6], i[5], i[4], i[3], i[2], i[1], i[0]) }
}

#[inline(always)]
unsafe fn perm(a: __m512i, i: [i64; 8], b: __m512i) -> __m512i {
    unsafe { _mm512_permutex2var_epi64(a, idx(i), b) }
}

/// 8つのシード（各 4 ワード）を、ワードごとのレジスタ4本に並べ替える: `w[j]` のレーン k が
/// k 番目のシードの j 番目のワード
#[inline(always)]
unsafe fn load_words(seeds: &[[u8; 32]; 8]) -> [__m512i; 4] {
    unsafe {
        // r[m] = シード 2m と 2m+1（ワード 0〜3 が2つ）
        let p: *const __m512i = seeds.as_ptr().cast();
        let r0 = _mm512_loadu_si512(p);
        let r1 = _mm512_loadu_si512(p.add(1));
        let r2 = _mm512_loadu_si512(p.add(2));
        let r3 = _mm512_loadu_si512(p.add(3));
        // a = シード 0〜3 のワード 0 と 1、b = ワード 2 と 3（c, d はシード 4〜7）
        let lo01 = [0, 4, 8, 12, 1, 5, 9, 13];
        let lo23 = [2, 6, 10, 14, 3, 7, 11, 15];
        let (a, b) = (perm(r0, lo01, r1), perm(r0, lo23, r1));
        let (c, d) = (perm(r2, lo01, r3), perm(r2, lo23, r3));
        // 前半4レーンにシード 0〜3、後半にシード 4〜7
        let first = [0, 1, 2, 3, 8, 9, 10, 11];
        let second = [4, 5, 6, 7, 12, 13, 14, 15];
        [
            bswap64(perm(a, first, c)),
            bswap64(perm(a, second, c)),
            bswap64(perm(b, first, d)),
            bswap64(perm(b, second, d)),
        ]
    }
}

/// [`load_words`] の逆: ワードごとのレジスタ4本を、8つの 32 バイトに戻して書く
#[inline(always)]
unsafe fn store_words(h: [__m512i; 4], out: &mut [[u8; 32]; 8]) {
    unsafe {
        let (h0, h1, h2, h3) = (bswap64(h[0]), bswap64(h[1]), bswap64(h[2]), bswap64(h[3]));
        // a = シード 0〜3 のワード (0,1) の組を並べたもの、b = (2,3) の組（c, d はシード 4〜7）
        let lo = [0, 8, 1, 9, 2, 10, 3, 11];
        let hi = [4, 12, 5, 13, 6, 14, 7, 15];
        let (a, b) = (perm(h0, lo, h1), perm(h2, lo, h3));
        let (c, d) = (perm(h0, hi, h1), perm(h2, hi, h3));
        // r[m] = シード 2m と 2m+1 のワード 0〜3
        let first = [0, 1, 8, 9, 2, 3, 10, 11];
        let second = [4, 5, 12, 13, 6, 7, 14, 15];
        let p: *mut __m512i = out.as_mut_ptr().cast();
        _mm512_storeu_si512(p, perm(a, first, b));
        _mm512_storeu_si512(p.add(1), perm(a, second, b));
        _mm512_storeu_si512(p.add(2), perm(c, first, d));
        _mm512_storeu_si512(p.add(3), perm(c, second, d));
    }
}

#[inline(always)]
unsafe fn rounds_4_to_15(s: &mut [__m512i; 8]) {
    unsafe {
        round_kw(s, set1(K4_W4));
        const_rounds!(s; 5 6 7 8 9 10 11 12 13 14);
        round_kw(s, set1(K15_W15));
    }
}

#[inline(always)]
unsafe fn finish_from_20(mut s: [__m512i; 8], mut w: [__m512i; 16]) -> [[u8; 32]; 8] {
    unsafe {
        w[4] = add(sigma1(w[2]), set1(W4));
        round_w(&mut s, K[20], w[4]);
        w[5] = sigma1(w[3]);
        round_w(&mut s, K[21], w[5]);
        w[6] = add(sigma1(w[4]), set1(W15));
        round_w(&mut s, K[22], w[6]);

        macro_rules! r23_29 {
            ($($t:literal)*) => {
                $(
                    w[$t - 16] = add(sigma1(w[$t - 18]), w[$t - 23]);
                    round_w(&mut s, K[$t], w[$t - 16]);
                )*
            };
        }
        r23_29!(23 24 25 26 27 28 29);

        w[14] = add(add(sigma1(w[12]), w[7]), set1(S0_W15));
        round_w(&mut s, K[30], w[14]);
        w[15] = add(add(sigma1(w[13]), w[8]), add(sigma0(w[0]), set1(W15)));
        round_w(&mut s, K[31], w[15]);

        full_rounds!(s, w;
            32 33 34 35 36 37 38 39
            40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59
            60 61 62 63 64 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79
        );

        let h = [
            add(s[0], set1(IV[0])),
            add(s[1], set1(IV[1])),
            add(s[2], set1(IV[2])),
            add(s[3], set1(IV[3])),
        ];
        let mut out = [[0u8; 32]; 8];
        store_words(h, &mut out);
        out
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
fn prefixes_avx512(seeds: &[[u8; 32]; 8]) -> [[u8; 32]; 8] {
    // SAFETY: この関数の target_feature で、中の unsafe fn が使う命令はすべて使える
    unsafe {
        let [w0, w1, w2, w3] = load_words(seeds);
        let mut s = [
            set1(IV[0]),
            set1(IV[1]),
            set1(IV[2]),
            set1(IV[3]),
            set1(IV[4]),
            set1(IV[5]),
            set1(IV[6]),
            set1(IV[7]),
        ];
        round_w(&mut s, K[0], w0);
        round_w(&mut s, K[1], w1);
        round_w(&mut s, K[2], w2);
        round_w(&mut s, K[3], w3);
        rounds_4_to_15(&mut s);

        let z = _mm512_setzero_si512();
        let mut w = [z; 16];
        w[0] = add(sigma0(w1), w0);
        round_w(&mut s, K[16], w[0]);
        w[1] = add(add(sigma0(w2), w1), set1(S1_W15));
        round_w(&mut s, K[17], w[1]);
        w[2] = add(add(sigma1(w[0]), sigma0(w3)), w2);
        round_w(&mut s, K[18], w[2]);
        w[3] = add(add(sigma1(w[1]), w3), set1(S0_W4));
        round_w(&mut s, K[19], w[3]);

        finish_from_20(s, w)
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
fn prefixes_counter_avx512(mid: &CounterMid, start: u64) -> [[u8; 32]; 8] {
    unsafe {
        let base = set1(mid.tail.wrapping_add(start));
        let w3 = bswap64(add(base, _mm512_set_epi64(7, 6, 5, 4, 3, 2, 1, 0)));

        let t1 = add(set1(mid.t1_3), w3);
        let mut s = [
            add(t1, set1(mid.t2_3)),
            set1(mid.s3[0]),
            set1(mid.s3[1]),
            set1(mid.s3[2]),
            add(set1(mid.s3[3]), t1),
            set1(mid.s3[4]),
            set1(mid.s3[5]),
            set1(mid.s3[6]),
        ];
        rounds_4_to_15(&mut s);

        let z = _mm512_setzero_si512();
        let mut w = [z; 16];
        w[0] = set1(mid.w16);
        round_kw(&mut s, set1(mid.kw16));
        w[1] = set1(mid.w17);
        round_kw(&mut s, set1(mid.kw17));
        w[2] = add(set1(mid.w18_base), sigma0(w3));
        round_w(&mut s, K[18], w[2]);
        w[3] = add(set1(mid.w19_base), w3);
        round_w(&mut s, K[19], w[3]);

        finish_from_20(s, w)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::search::counter_seed;
    use crate::property::check;
    use crate::simd_support::available;
    use proptest::prelude::*;
    use rstest::rstest;
    use sha2::{Digest, Sha512};
    use similar_asserts::assert_eq;
    use std::array::from_fn;
    use std::mem::transmute;

    fn want(seed: &[u8; 32]) -> [u8; 32] {
        *Sha512::digest(seed).first_chunk().unwrap()
    }

    /// 8つのシードの前半 32 バイトが、sha2 クレートの SHA-512 と一致する（レーンが混ざらない）。
    /// `fixed` は1つのレーンに入れる決まったシード
    #[rstest]
    #[case::random(None)]
    #[case::zero(Some([0u8; 32]))]
    #[case::ff(Some([0xffu8; 32]))]
    #[case::bytes_0_to_31(Some(from_fn(|i| i as u8)))]
    fn matches_sha2(#[case] fixed: Option<[u8; 32]>, #[values(0, 3, 4, 7)] lane: usize) {
        let Some(avx512) = available("avx512", Avx512::detect()) else {
            return;
        };
        check(256, any::<[[u8; 32]; 8]>(), |mut seeds| {
            if let Some(f) = fixed {
                seeds[lane] = f;
            }
            let got = prefixes(avx512, &seeds);
            for k in 0..8 {
                prop_assert_eq!(got[k], want(&seeds[k]), "#{}", k);
            }
            Ok(())
        });
    }

    #[rstest]
    fn counter_matches_sha2() {
        let Some(avx512) = available("avx512", Avx512::detect()) else {
            return;
        };
        check(256, (any::<[u8; 32]>(), any::<u64>()), |(base, start)| {
            let mid = CounterMid::new(&base);
            let got = prefixes_counter(avx512, &mid, start);
            for (k, g) in got.iter().enumerate() {
                let seed = counter_seed(&base, start.wrapping_add(k as u64));
                prop_assert_eq!(*g, want(&seed), "#{}", k);
            }
            Ok(())
        });
    }

    /// 並べ替え（load_words / store_words）だけを確かめる: 各シードの各ワードが正しいレーンに入り、
    /// 戻すと元どおり
    #[rstest]
    fn transpose_round_trips() {
        let Some(_) = available("avx512", Avx512::detect()) else {
            return;
        };
        let seeds: [[u8; 32]; 8] = from_fn(|k| from_fn(|i| (k * 32 + i) as u8));
        // SAFETY: available で対応を確かめた
        let (w, back) = unsafe {
            let w = load_words(&seeds);
            let mut back = [[0u8; 32]; 8];
            store_words(w, &mut back);
            (w.map(|v| transmute::<__m512i, [u64; 8]>(v)), back)
        };
        for (j, wj) in w.iter().enumerate() {
            for (k, s) in seeds.iter().enumerate() {
                let word = u64::from_be_bytes(*s[8 * j..].first_chunk().unwrap());
                assert_eq!(wj[k], word, "シード {k} のワード {j}");
            }
        }
        assert_eq!(back, seeds);
    }
}
