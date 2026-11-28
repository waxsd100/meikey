//! 32 バイトのシード専用の SHA-512 と、低セキュリティモード（[`crate::model::search::SeedSource::Counter`]）の途中状態
//!
//! シードは常に 32 バイト（4 ワード）なので、SHA-512 のブロック（16 ワード）のうち
//! `W[4] = 2^63`、`W[5..=14] = 0`、`W[15] = 256` が固定になる。
//! - 第 4・15 ラウンドは `K[t] + W[t]` を定数に畳み込み、第 5〜14 ラウンドは `W[t] = 0` の加算を省く
//! - `W[16..=31]` のスケジュールでも 0 の項（`σ0(0) = σ1(0) = 0`）をすべて省く
//! - 低セキュリティモードでは先頭 24 バイト（`W[0..3]`）がスレッドごとに一定なので、[`CounterMid`] で
//!   最初の 3 ラウンドと `W[16..20]` の定数部分を前もって計算しておく（AVX2・AVX-512 でも共用）

use zeroize::Zeroize;

pub(crate) const K: [u64; 80] = [
    0x428a2f98d728ae22,
    0x7137449123ef65cd,
    0xb5c0fbcfec4d3b2f,
    0xe9b5dba58189dbbc,
    0x3956c25bf348b538,
    0x59f111f1b605d019,
    0x923f82a4af194f9b,
    0xab1c5ed5da6d8118,
    0xd807aa98a3030242,
    0x12835b0145706fbe,
    0x243185be4ee4b28c,
    0x550c7dc3d5ffb4e2,
    0x72be5d74f27b896f,
    0x80deb1fe3b1696b1,
    0x9bdc06a725c71235,
    0xc19bf174cf692694,
    0xe49b69c19ef14ad2,
    0xefbe4786384f25e3,
    0x0fc19dc68b8cd5b5,
    0x240ca1cc77ac9c65,
    0x2de92c6f592b0275,
    0x4a7484aa6ea6e483,
    0x5cb0a9dcbd41fbd4,
    0x76f988da831153b5,
    0x983e5152ee66dfab,
    0xa831c66d2db43210,
    0xb00327c898fb213f,
    0xbf597fc7beef0ee4,
    0xc6e00bf33da88fc2,
    0xd5a79147930aa725,
    0x06ca6351e003826f,
    0x142929670a0e6e70,
    0x27b70a8546d22ffc,
    0x2e1b21385c26c926,
    0x4d2c6dfc5ac42aed,
    0x53380d139d95b3df,
    0x650a73548baf63de,
    0x766a0abb3c77b2a8,
    0x81c2c92e47edaee6,
    0x92722c851482353b,
    0xa2bfe8a14cf10364,
    0xa81a664bbc423001,
    0xc24b8b70d0f89791,
    0xc76c51a30654be30,
    0xd192e819d6ef5218,
    0xd69906245565a910,
    0xf40e35855771202a,
    0x106aa07032bbd1b8,
    0x19a4c116b8d2d0c8,
    0x1e376c085141ab53,
    0x2748774cdf8eeb99,
    0x34b0bcb5e19b48a8,
    0x391c0cb3c5c95a63,
    0x4ed8aa4ae3418acb,
    0x5b9cca4f7763e373,
    0x682e6ff3d6b2b8a3,
    0x748f82ee5defb2fc,
    0x78a5636f43172f60,
    0x84c87814a1f0ab72,
    0x8cc702081a6439ec,
    0x90befffa23631e28,
    0xa4506cebde82bde9,
    0xbef9a3f7b2c67915,
    0xc67178f2e372532b,
    0xca273eceea26619c,
    0xd186b8c721c0c207,
    0xeada7dd6cde0eb1e,
    0xf57d4f7fee6ed178,
    0x06f067aa72176fba,
    0x0a637dc5a2c898a6,
    0x113f9804bef90dae,
    0x1b710b35131c471b,
    0x28db77f523047d84,
    0x32caab7b40c72493,
    0x3c9ebe0a15c9bebc,
    0x431d67c49c100d4c,
    0x4cc5d4becb3e42b6,
    0x597f299cfc657e2a,
    0x5fcb6fab3ad6faec,
    0x6c44198c4a475817,
];

/// 初期値 H0〜H7
pub(crate) const IV: [u64; 8] = [
    0x6a09e667f3bcc908,
    0xbb67ae8584caa73b,
    0x3c6ef372fe94f82b,
    0xa54ff53a5f1d36f1,
    0x510e527fade682d1,
    0x9b05688c2b3e6c1f,
    0x1f83d9abfb41bd6b,
    0x5be0cd19137e2179,
];

/// 32 バイトのメッセージに対するパディングとビット長の定数
pub(crate) const W4: u64 = 1 << 63;
pub(crate) const W15: u64 = 256;
pub(crate) const K4_W4: u64 = K[4].wrapping_add(W4);
pub(crate) const K15_W15: u64 = K[15].wrapping_add(W15);
pub(crate) const S1_W15: u64 = sigma1(W15);
pub(crate) const S0_W4: u64 = sigma0(W4);
pub(crate) const S0_W15: u64 = sigma0(W15);

#[inline(always)]
pub(crate) const fn sigma0(x: u64) -> u64 {
    x.rotate_right(1) ^ x.rotate_right(8) ^ (x >> 7)
}

#[inline(always)]
pub(crate) const fn sigma1(x: u64) -> u64 {
    x.rotate_right(19) ^ x.rotate_right(61) ^ (x >> 6)
}

#[inline(always)]
const fn big_sigma0(x: u64) -> u64 {
    x.rotate_right(28) ^ x.rotate_right(34) ^ x.rotate_right(39)
}

#[inline(always)]
const fn big_sigma1(x: u64) -> u64 {
    x.rotate_right(14) ^ x.rotate_right(18) ^ x.rotate_right(41)
}

#[inline(always)]
const fn ch(e: u64, f: u64, g: u64) -> u64 {
    (e & f) ^ (!e & g)
}

#[inline(always)]
const fn maj(a: u64, b: u64, c: u64) -> u64 {
    (a & b) | (c & (a | b))
}

#[inline(always)]
const fn round_kw(s: [u64; 8], kw: u64) -> [u64; 8] {
    let [a, b, c, d, e, f, g, h] = s;
    let t1 = h
        .wrapping_add(big_sigma1(e))
        .wrapping_add(ch(e, f, g))
        .wrapping_add(kw);
    let t2 = big_sigma0(a).wrapping_add(maj(a, b, c));
    [t1.wrapping_add(t2), a, b, c, d.wrapping_add(t1), e, f, g]
}

#[inline(always)]
fn rounds_4_to_15(mut s: [u64; 8]) -> [u64; 8] {
    s = round_kw(s, K4_W4);
    for &k in &K[5..15] {
        s = round_kw(s, k);
    }
    round_kw(s, K15_W15)
}

/// 第 20 ラウンドから最後まで進め、前半 32 バイト（`H0..H4`）を返す。`w[0..4]` には `W[16..20]` を入れて渡す
#[inline(always)]
fn finish_from_20(mut s: [u64; 8], mut w: [u64; 16]) -> [u8; 32] {
    w[4] = sigma1(w[2]).wrapping_add(W4);
    s = round_kw(s, K[20].wrapping_add(w[4]));
    w[5] = sigma1(w[3]);
    s = round_kw(s, K[21].wrapping_add(w[5]));
    w[6] = sigma1(w[4]).wrapping_add(W15);
    s = round_kw(s, K[22].wrapping_add(w[6]));
    for i in 7..14 {
        w[i] = sigma1(w[i - 2]).wrapping_add(w[i - 7]);
        s = round_kw(s, K[16 + i].wrapping_add(w[i]));
    }
    w[14] = sigma1(w[12]).wrapping_add(w[7]).wrapping_add(S0_W15);
    s = round_kw(s, K[30].wrapping_add(w[14]));
    w[15] = sigma1(w[13])
        .wrapping_add(w[8])
        .wrapping_add(sigma0(w[0]))
        .wrapping_add(W15);
    s = round_kw(s, K[31].wrapping_add(w[15]));

    for base in [32, 48, 64] {
        for i in 0..16 {
            let wi = sigma1(w[(i + 14) & 15])
                .wrapping_add(w[(i + 9) & 15])
                .wrapping_add(sigma0(w[(i + 1) & 15]))
                .wrapping_add(w[i]);
            w[i] = wi;
            s = round_kw(s, K[base + i].wrapping_add(wi));
        }
    }

    let mut out = [0u8; 32];
    for j in 0..4 {
        out[8 * j..8 * j + 8].copy_from_slice(&s[j].wrapping_add(IV[j]).to_be_bytes());
    }
    out
}

/// 1つの 32 バイトのシードの `SHA-512(seed)[..32]`
pub fn prefix(seed: &[u8; 32]) -> [u8; 32] {
    let w0 = u64::from_be_bytes(*seed[0..8].first_chunk().unwrap());
    let w1 = u64::from_be_bytes(*seed[8..16].first_chunk().unwrap());
    let w2 = u64::from_be_bytes(*seed[16..24].first_chunk().unwrap());
    let w3 = u64::from_be_bytes(*seed[24..32].first_chunk().unwrap());

    let mut s = IV;
    s = round_kw(s, K[0].wrapping_add(w0));
    s = round_kw(s, K[1].wrapping_add(w1));
    s = round_kw(s, K[2].wrapping_add(w2));
    s = round_kw(s, K[3].wrapping_add(w3));
    s = rounds_4_to_15(s);

    let mut w = [0u64; 16];
    w[0] = sigma0(w1).wrapping_add(w0);
    s = round_kw(s, K[16].wrapping_add(w[0]));
    w[1] = sigma0(w2).wrapping_add(w1).wrapping_add(S1_W15);
    s = round_kw(s, K[17].wrapping_add(w[1]));
    w[2] = sigma1(w[0]).wrapping_add(sigma0(w3)).wrapping_add(w2);
    s = round_kw(s, K[18].wrapping_add(w[2]));
    w[3] = sigma1(w[1]).wrapping_add(w3).wrapping_add(S0_W4);
    s = round_kw(s, K[19].wrapping_add(w[3]));

    finish_from_20(s, w)
}

/// [`crate::model::search::SeedSource::Counter`] 用の途中状態。
/// `base` の先頭 24 バイトから決まる計算を済ませておき、通し番号 `index` ごとに残りのラウンドだけ回す
pub struct CounterMid {
    /// `base[24..32]`（リトルエンディアン）
    pub(crate) tail: u64,
    /// 第 2 ラウンド終了時点の `a..g`
    pub(crate) s3: [u64; 7],
    /// 第 3 ラウンドの `h + Σ1(e) + Ch(e, f, g) + K[3]`
    pub(crate) t1_3: u64,
    /// 第 3 ラウンドの `Σ0(a) + Maj(a, b, c)`
    pub(crate) t2_3: u64,
    /// `W[16]` と `W[17]`
    pub(crate) w16: u64,
    pub(crate) w17: u64,
    /// `K[16] + W[16]` と `K[17] + W[17]`
    pub(crate) kw16: u64,
    pub(crate) kw17: u64,
    /// `W[18]` から `σ0(W[3])` を除いた定数部分
    pub(crate) w18_base: u64,
    /// `W[19]` から `W[3]` を除いた定数部分
    pub(crate) w19_base: u64,
}

impl CounterMid {
    pub fn new(base: &[u8; 32]) -> Self {
        let w0 = u64::from_be_bytes(*base[0..8].first_chunk().unwrap());
        let w1 = u64::from_be_bytes(*base[8..16].first_chunk().unwrap());
        let w2 = u64::from_be_bytes(*base[16..24].first_chunk().unwrap());
        let tail = u64::from_le_bytes(*base[24..32].first_chunk().unwrap());

        let mut s = IV;
        s = round_kw(s, K[0].wrapping_add(w0));
        s = round_kw(s, K[1].wrapping_add(w1));
        s = round_kw(s, K[2].wrapping_add(w2));
        let [a, b, c, d, e, f, g, h] = s;
        let t1_3 = h
            .wrapping_add(big_sigma1(e))
            .wrapping_add(ch(e, f, g))
            .wrapping_add(K[3]);
        let t2_3 = big_sigma0(a).wrapping_add(maj(a, b, c));

        let w16 = sigma0(w1).wrapping_add(w0);
        let w17 = sigma0(w2).wrapping_add(w1).wrapping_add(S1_W15);
        let w18_base = sigma1(w16).wrapping_add(w2);
        let w19_base = sigma1(w17).wrapping_add(S0_W4);

        Self {
            tail,
            s3: [a, b, c, d, e, f, g],
            t1_3,
            t2_3,
            w16,
            w17,
            kw16: K[16].wrapping_add(w16),
            kw17: K[17].wrapping_add(w17),
            w18_base,
            w19_base,
        }
    }

    /// `counter_seed(base, index)` の `SHA-512[..32]`
    pub fn prefix(&self, index: u64) -> [u8; 32] {
        let w3 = self.tail.wrapping_add(index).swap_bytes();
        let t1 = self.t1_3.wrapping_add(w3);
        let [a, b, c, d, e, f, g] = self.s3;
        let mut s = [
            t1.wrapping_add(self.t2_3),
            a,
            b,
            c,
            d.wrapping_add(t1),
            e,
            f,
            g,
        ];
        s = rounds_4_to_15(s);

        let mut w = [0u64; 16];
        w[0] = self.w16;
        s = round_kw(s, self.kw16);
        w[1] = self.w17;
        s = round_kw(s, self.kw17);
        w[2] = self.w18_base.wrapping_add(sigma0(w3));
        s = round_kw(s, K[18].wrapping_add(w[2]));
        w[3] = self.w19_base.wrapping_add(w3);
        s = round_kw(s, K[19].wrapping_add(w[3]));

        finish_from_20(s, w)
    }
}

impl Drop for CounterMid {
    fn drop(&mut self) {
        self.tail.zeroize();
        self.s3.zeroize();
        self.t1_3.zeroize();
        self.t2_3.zeroize();
        self.w16.zeroize();
        self.w17.zeroize();
        self.kw16.zeroize();
        self.kw17.zeroize();
        self.w18_base.zeroize();
        self.w19_base.zeroize();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::search::counter_seed;
    use crate::property::check;
    use proptest::prelude::*;
    use rstest::rstest;
    use sha2::{Digest, Sha512};
    use similar_asserts::assert_eq;

    fn want(seed: &[u8; 32]) -> [u8; 32] {
        *Sha512::digest(seed).first_chunk().unwrap()
    }

    #[rstest]
    #[case::zero([0u8; 32])]
    #[case::ff([0xffu8; 32])]
    fn prefix_known_seeds(#[case] seed: [u8; 32]) {
        assert_eq!(prefix(&seed), want(&seed));
    }

    #[rstest]
    fn prefix_matches_sha2() {
        check(2048, any::<[u8; 32]>(), |seed| {
            prop_assert_eq!(prefix(&seed), want(&seed));
            Ok(())
        });
    }

    #[rstest]
    fn counter_mid_matches_sha2() {
        check(1024, (any::<[u8; 32]>(), any::<u64>()), |(base, index)| {
            let mid = CounterMid::new(&base);
            for offset in [0, 1, 7, 255] {
                let idx = index.wrapping_add(offset);
                let seed = counter_seed(&base, idx);
                prop_assert_eq!(mid.prefix(idx), want(&seed), "offset={}", offset);
            }
            Ok(())
        });
    }

    /// 末尾 8 バイトが `u64::MAX` をまたいで桁あふれしても `counter_seed` と一致する
    #[rstest]
    fn counter_mid_wraps_around_u64_max() {
        let mut base = [0x5au8; 32];
        base[24..].copy_from_slice(&(u64::MAX - 2).to_le_bytes());
        let mid = CounterMid::new(&base);
        for index in 0..8 {
            let seed = counter_seed(&base, index);
            assert_eq!(mid.prefix(index), want(&seed), "index={index}");
        }
    }
}
