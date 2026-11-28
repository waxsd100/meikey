//! AVX2 で4つのシードの SHA-512 を同時に計算する（秘密スカラーを作るため専用）
//!
//! シードは 32 バイトなので、パディングを含めて SHA-512 のブロック1つに収まる。
//! 256 ビットレジスタの 64 ビットのレーン4つに4つのシードの同じワードを入れ、80 ラウンドを4つ同時に進める。
//! スカラーには SHA-512 の前半 32 バイトだけを使うので、出力も前半だけ計算する。
//! `W[4] = 2^63`・`W[5..=14] = 0`・`W[15] = 256` が固定であることを使い、0 の加算と不要な `σ0`・`σ1` を省く。

use crate::service::derive::avx2::Avx2;
use crate::service::derive::sha512::{
    CounterMid, IV, K, K4_W4, K15_W15, S0_W4, S0_W15, S1_W15, W4, W15,
};
use std::arch::x86_64::*;

/// 4つのシードの `SHA-512(seed)[..32]`
pub fn prefixes(avx2: Avx2, seeds: &[[u8; 32]; 4]) -> [[u8; 32]; 4] {
    let _ = avx2;
    // SAFETY: Avx2 があるので、CPU は AVX2 に対応している
    unsafe { prefixes_avx2(seeds) }
}

/// [`CounterMid`] から連続する 4 つの通し番号 `start..start+4` の `SHA-512[..32]`
pub fn prefixes_counter(avx2: Avx2, mid: &CounterMid, start: u64) -> [[u8; 32]; 4] {
    let _ = avx2;
    // SAFETY: Avx2 があるので、CPU は AVX2 に対応している
    unsafe { prefixes_counter_avx2(mid, start) }
}

macro_rules! rotr {
    ($x:expr, $n:literal) => {
        _mm256_or_si256(
            _mm256_srli_epi64::<$n>($x),
            _mm256_slli_epi64::<{ 64 - $n }>($x),
        )
    };
}

// 以下の unsafe fn は AVX2 の命令を呼ぶだけで、AVX2 に対応した CPU でだけ呼ぶこと。
// クロージャ（`map` や `from_fn`）は `#[target_feature]` を引き継がないため使わない。

#[inline(always)]
unsafe fn set1(x: u64) -> __m256i {
    unsafe { _mm256_set1_epi64x(x.cast_signed()) }
}

#[inline(always)]
unsafe fn xor3(a: __m256i, b: __m256i, c: __m256i) -> __m256i {
    unsafe { _mm256_xor_si256(_mm256_xor_si256(a, b), c) }
}

#[inline(always)]
unsafe fn add(a: __m256i, b: __m256i) -> __m256i {
    unsafe { _mm256_add_epi64(a, b) }
}

/// 8 ビットの右回転はバイトの並べ替え1命令でできる
#[inline(always)]
unsafe fn rotr8(x: __m256i) -> __m256i {
    unsafe {
        let m = _mm256_setr_epi8(
            1, 2, 3, 4, 5, 6, 7, 0, 9, 10, 11, 12, 13, 14, 15, 8, 1, 2, 3, 4, 5, 6, 7, 0, 9, 10,
            11, 12, 13, 14, 15, 8,
        );
        _mm256_shuffle_epi8(x, m)
    }
}

/// 64 ビットレーンごとのバイト順反転（ビッグエンディアン ⇔ リトルエンディアン）
#[inline(always)]
unsafe fn bswap64(x: __m256i) -> __m256i {
    unsafe {
        let m = _mm256_setr_epi8(
            7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 15, 14,
            13, 12, 11, 10, 9, 8,
        );
        _mm256_shuffle_epi8(x, m)
    }
}

/// 4×4 個の 64 ビットワードの転置（自身の逆変換でもある）
#[inline(always)]
unsafe fn transpose4(r: [__m256i; 4]) -> [__m256i; 4] {
    unsafe {
        let t0 = _mm256_unpacklo_epi64(r[0], r[1]);
        let t1 = _mm256_unpackhi_epi64(r[0], r[1]);
        let t2 = _mm256_unpacklo_epi64(r[2], r[3]);
        let t3 = _mm256_unpackhi_epi64(r[2], r[3]);
        [
            _mm256_permute2x128_si256::<0x20>(t0, t2),
            _mm256_permute2x128_si256::<0x20>(t1, t3),
            _mm256_permute2x128_si256::<0x31>(t0, t2),
            _mm256_permute2x128_si256::<0x31>(t1, t3),
        ]
    }
}

#[inline(always)]
unsafe fn load_words(seeds: &[[u8; 32]; 4]) -> [__m256i; 4] {
    unsafe {
        let p: *const __m256i = seeds.as_ptr().cast();
        let r = [
            _mm256_loadu_si256(p),
            _mm256_loadu_si256(p.add(1)),
            _mm256_loadu_si256(p.add(2)),
            _mm256_loadu_si256(p.add(3)),
        ];
        let [w0, w1, w2, w3] = transpose4(r);
        [bswap64(w0), bswap64(w1), bswap64(w2), bswap64(w3)]
    }
}

#[inline(always)]
unsafe fn store_words(h: [__m256i; 4], out: &mut [[u8; 32]; 4]) {
    unsafe {
        let r = transpose4([bswap64(h[0]), bswap64(h[1]), bswap64(h[2]), bswap64(h[3])]);
        let p: *mut __m256i = out.as_mut_ptr().cast();
        _mm256_storeu_si256(p, r[0]);
        _mm256_storeu_si256(p.add(1), r[1]);
        _mm256_storeu_si256(p.add(2), r[2]);
        _mm256_storeu_si256(p.add(3), r[3]);
    }
}

#[inline(always)]
unsafe fn sigma0(x: __m256i) -> __m256i {
    unsafe { xor3(rotr!(x, 1), rotr8(x), _mm256_srli_epi64::<7>(x)) }
}

#[inline(always)]
unsafe fn sigma1(x: __m256i) -> __m256i {
    unsafe { xor3(rotr!(x, 19), rotr!(x, 61), _mm256_srli_epi64::<6>(x)) }
}

/// `K[t] + W[t]`（または定数 `K[t]` のみ）を受け取って1ラウンド進める
#[inline(always)]
unsafe fn round_kw(s: &mut [__m256i; 8], kw: __m256i) {
    unsafe {
        let [a, b, c, d, e, f, g, h] = *s;
        let sum1 = xor3(rotr!(e, 14), rotr!(e, 18), rotr!(e, 41));
        let ch = _mm256_xor_si256(_mm256_and_si256(e, f), _mm256_andnot_si256(e, g));
        let t1 = add(add(h, sum1), add(ch, kw));
        let sum0 = xor3(rotr!(a, 28), rotr!(a, 34), rotr!(a, 39));
        let maj = _mm256_or_si256(
            _mm256_and_si256(a, b),
            _mm256_and_si256(c, _mm256_or_si256(a, b)),
        );
        *s = [add(t1, add(sum0, maj)), a, b, c, add(d, t1), e, f, g];
    }
}

#[inline(always)]
unsafe fn round_w(s: &mut [__m256i; 8], kt: u64, wt: __m256i) {
    unsafe { round_kw(s, add(set1(kt), wt)) }
}

/// `t >= 32` の通常ラウンド（`w` の添字を定数にしてレジスタに割り付けさせる）
#[inline(always)]
unsafe fn round_full(s: &mut [__m256i; 8], w: &mut [__m256i; 16], t: usize) {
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

#[inline(always)]
unsafe fn rounds_4_to_15(s: &mut [__m256i; 8]) {
    unsafe {
        round_kw(s, set1(K4_W4));
        const_rounds!(s; 5 6 7 8 9 10 11 12 13 14);
        round_kw(s, set1(K15_W15));
    }
}

/// 第 20 ラウンドから最後まで進め、前半 32 バイトを返す（`w[0..4]` には `W[16..20]` が入っていること）
#[inline(always)]
unsafe fn finish_from_20(mut s: [__m256i; 8], mut w: [__m256i; 16]) -> [[u8; 32]; 4] {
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
        let mut out = [[0u8; 32]; 4];
        store_words(h, &mut out);
        out
    }
}

#[target_feature(enable = "avx2")]
fn prefixes_avx2(seeds: &[[u8; 32]; 4]) -> [[u8; 32]; 4] {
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

        let z = _mm256_setzero_si256();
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

#[target_feature(enable = "avx2")]
fn prefixes_counter_avx2(mid: &CounterMid, start: u64) -> [[u8; 32]; 4] {
    unsafe {
        let base = set1(mid.tail.wrapping_add(start));
        let w3 = bswap64(add(base, _mm256_setr_epi64x(0, 1, 2, 3)));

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

        let z = _mm256_setzero_si256();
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

    fn want(seed: &[u8; 32]) -> [u8; 32] {
        *Sha512::digest(seed).first_chunk().unwrap()
    }

    /// 4つのシードの前半 32 バイトが、sha2 クレートの SHA-512 と一致する（レーンが混ざらない）
    #[rstest]
    #[case::random(None)]
    #[case::zero(Some([0u8; 32]))]
    #[case::ff(Some([0xffu8; 32]))]
    fn matches_sha2(#[case] fixed: Option<[u8; 32]>) {
        let Some(avx2) = available("avx2", Avx2::detect()) else {
            return;
        };
        check(1024, any::<[[u8; 32]; 4]>(), |mut seeds| {
            if let Some(f) = fixed {
                seeds[1] = f;
            }
            let got = prefixes(avx2, &seeds);
            for k in 0..4 {
                prop_assert_eq!(got[k], want(&seeds[k]), "#{}", k);
            }
            Ok(())
        });
    }

    #[rstest]
    fn counter_matches_sha2() {
        let Some(avx2) = available("avx2", Avx2::detect()) else {
            return;
        };
        check(1024, (any::<[u8; 32]>(), any::<u64>()), |(base, start)| {
            let mid = CounterMid::new(&base);
            let got = prefixes_counter(avx2, &mid, start);
            for (k, g) in got.iter().enumerate() {
                let seed = counter_seed(&base, start.wrapping_add(k as u64));
                prop_assert_eq!(*g, want(&seed), "#{}", k);
            }
            Ok(())
        });
    }
}
