//! シードから公開鍵をまとめて計算する
//!
//! ed25519 の公開鍵は `clamp(SHA-512(seed)[..32]) * B` を圧縮したもの。
//! 探索ではこれを [`BATCH`] 個ずつまとめて計算し、圧縮に必要な逆元を1回にまとめる。
//! x86_64 では CPU に合わせて、SHA-512 とテーブルの倍算を AVX-512 で8鍵ずつ（IFMA があれば
//! 52 ビットの積和で）、AVX2 で4鍵ずつ同時に計算する。体の乗算を AMX のタイル演算でする実験的な経路は、
//! feature `amx` を有効にしてビルドし、`--simd amx` を指定したときだけ使う（IFMA より遅いので既定では無効）。
//!
//! 計算方法の型（[`Backend`] など）は [`crate::model::backend`] にあり、ここでは CPU が対応して
//! いるかで決まる部分（[`Simd::effective`]・[`Backend::prepare`]・表示）を足している。
//!
//! 中の部品（crate の外には公開しない）:
//! - `field` — GF(2^255 - 19) の体演算（51 ビット × 5 リム）
//! - `comb` — 櫛形テーブルによる固定基点倍算
//! - `ct` — 定数時間の固定基点倍算（符号付き 2^W 進の櫛形テーブル。SIMD の経路は `avx2`・`avx512` の中）
//! - `avx2`・`avx512` — 倍算を4鍵・8鍵ずつ同時に
//! - `amx` — 体の乗算を AMX のタイル演算で（実験的。feature `amx`）
//! - `sha512`・`sha512x4`・`sha512x8` — SHA-512（1・4・8 シード同時、および低セキュリティモードの途中状態）

pub(crate) mod comb;
pub(crate) mod ct;
pub(crate) mod field;
pub(crate) mod sha512;

// SIMD の部品は x86_64 だけ
cfg_select! {
    target_arch = "x86_64" => {
        #[cfg(feature = "amx")]
        pub(crate) mod amx;
        pub(crate) mod avx2;
        pub(crate) mod avx512;
        pub(crate) mod sha512x4;
        pub(crate) mod sha512x8;

        #[cfg(feature = "amx")]
        use amx::Amx;
        use avx2::{Avx2, CtTable4, Ext4, Table4};
        use avx512::{Avx512, Ext8, Ifma};
    }
    _ => {}
}

use crate::lang::tf;
use crate::model::backend::{Backend, Compress, Mul, Simd};
use comb::{Extended, Table};
use curve25519_dalek::edwards::EdwardsPoint;
use curve25519_dalek::scalar::clamp_integer;
use field::Fe;
pub(crate) use sha512::CounterMid;

/// 一度にまとめて計算する鍵の数
pub const BATCH: usize = 256;

pub type Seeds = [[u8; 32]; BATCH];
pub type PublicKeys = [[u8; 32]; BATCH];

impl Simd {
    /// この CPU で使えるか
    pub fn supported(self) -> bool {
        Lanes::detect(self).simd() == self
    }

    /// この上限で実際に使うもの
    pub fn effective(self) -> Simd {
        Lanes::detect(self).simd()
    }
}

/// 実際に使う SIMD と、CPU が対応していることの証明
#[derive(Debug, Clone, Copy)]
enum Lanes {
    #[cfg(all(target_arch = "x86_64", feature = "amx"))]
    Amx(Amx),
    #[cfg(target_arch = "x86_64")]
    Ifma(Ifma),
    #[cfg(target_arch = "x86_64")]
    Avx512(Avx512),
    #[cfg(target_arch = "x86_64")]
    Avx2(Avx2),
    Scalar,
}

impl Lanes {
    /// `limit` 以下で、CPU が対応している中で一番上のもの
    fn detect(limit: Simd) -> Lanes {
        cfg_select! {
            target_arch = "x86_64" => {
                #[cfg(feature = "amx")]
                if limit >= Simd::Amx
                    && let Some(a) = Amx::detect()
                {
                    return Lanes::Amx(a);
                }
                if limit >= Simd::Avx512Ifma
                    && let Some(i) = Ifma::detect()
                {
                    Lanes::Ifma(i)
                } else if limit >= Simd::Avx512
                    && let Some(a) = Avx512::detect()
                {
                    Lanes::Avx512(a)
                } else if limit >= Simd::Avx2
                    && let Some(a) = Avx2::detect()
                {
                    Lanes::Avx2(a)
                } else {
                    Lanes::Scalar
                }
            }
            _ => {
                let _ = limit;
                Lanes::Scalar
            }
        }
    }

    fn simd(self) -> Simd {
        match self {
            #[cfg(all(target_arch = "x86_64", feature = "amx"))]
            Lanes::Amx(_) => Simd::Amx,
            #[cfg(target_arch = "x86_64")]
            Lanes::Ifma(_) => Simd::Avx512Ifma,
            #[cfg(target_arch = "x86_64")]
            Lanes::Avx512(_) => Simd::Avx512,
            #[cfg(target_arch = "x86_64")]
            Lanes::Avx2(_) => Simd::Avx2,
            Lanes::Scalar => Simd::Off,
        }
    }
}

impl Backend {
    /// 探索で使う表を作っておく（探索の時間に含めないため。2回目からは何もしない）
    pub fn prepare(&self) {
        if self.mul == Mul::ConstantTime {
            match Lanes::detect(self.simd) {
                #[cfg(all(target_arch = "x86_64", feature = "amx"))]
                Lanes::Amx(a) => avx512::f::prepare_ct(a.avx512()),
                #[cfg(target_arch = "x86_64")]
                Lanes::Ifma(i) => avx512::ifma::prepare_ct(i),
                #[cfg(target_arch = "x86_64")]
                Lanes::Avx512(a) => avx512::f::prepare_ct(a),
                #[cfg(target_arch = "x86_64")]
                Lanes::Avx2(a) => {
                    CtTable4::get(a);
                }
                // SIMD が無ければ curve25519-dalek の倍算を使う（表は dalek が持っている）
                Lanes::Scalar => {}
            }
            return;
        }
        match Lanes::detect(self.simd) {
            #[cfg(all(target_arch = "x86_64", feature = "amx"))]
            Lanes::Amx(a) => amx::prepare(a),
            #[cfg(target_arch = "x86_64")]
            Lanes::Ifma(i) => avx512::ifma::prepare(i),
            #[cfg(target_arch = "x86_64")]
            Lanes::Avx512(a) => avx512::f::prepare(a),
            #[cfg(target_arch = "x86_64")]
            Lanes::Avx2(a) => {
                Table4::get(a);
            }
            Lanes::Scalar => {
                Table::get();
            }
        }
    }
}

impl Compress {
    /// 逆元を何鍵ごとに1回計算するか（表示用。例: 「256 鍵ごとに 1 回」）
    pub fn name(self) -> String {
        let keys = match self {
            Compress::Batch => BATCH,
            Compress::Each => 1,
        };
        tf!("{keys} 鍵ごとに 1 回", "once per {keys} keys")
    }
}

/// 計算方法（SIMD は実際に使うもの）
impl std::fmt::Display for Backend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (mul, compress, simd) = (
            self.mul.name(),
            self.compress.name(),
            self.simd.effective().name(),
        );
        f.write_str(&tf!(
            "倍算={mul}・逆元={compress}・SIMD={simd}",
            "mul={mul}, inverse={compress}, SIMD={simd}"
        ))
    }
}

/// バッチごとにヒープ確保しないよう、使う SIMD 経路に合わせて1度だけ確保しておく中間バッファ
enum SimdScratch {
    #[cfg(target_arch = "x86_64")]
    Ifma(Box<[Ext8<avx512::ifma::Fe5>; BATCH / 8]>),
    #[cfg(target_arch = "x86_64")]
    Avx512(Box<[Ext8<avx512::f::Fe10>; BATCH / 8]>),
    #[cfg(target_arch = "x86_64")]
    Avx2(Box<[Ext4; BATCH / 4]>),
    None,
}

impl SimdScratch {
    fn for_lanes(lanes: Lanes) -> Self {
        match lanes {
            #[cfg(all(target_arch = "x86_64", feature = "amx"))]
            Lanes::Amx(_) => SimdScratch::Avx512(Box::new([Ext8::zeroed(); BATCH / 8])),
            #[cfg(target_arch = "x86_64")]
            Lanes::Ifma(_) => SimdScratch::Ifma(Box::new([Ext8::zeroed(); BATCH / 8])),
            #[cfg(target_arch = "x86_64")]
            Lanes::Avx512(_) => SimdScratch::Avx512(Box::new([Ext8::zeroed(); BATCH / 8])),
            #[cfg(target_arch = "x86_64")]
            Lanes::Avx2(_) => SimdScratch::Avx2(Box::new([Ext4::zeroed(); BATCH / 4])),
            Lanes::Scalar => SimdScratch::None,
        }
    }
}

/// スレッドごとに1つ持つ作業領域
pub struct Deriver {
    backend: Backend,
    lanes: Lanes,
    /// 秘密スカラー（バッチごとにゼロクリアせず使い回し、[`Drop`] で消去する）
    scalars: Box<Seeds>,
    simd_scratch: SimdScratch,
    points: Box<[Extended; BATCH]>,
    /// x の分子と分母（最後の加算の分数の形で x = X/T。x の符号を後から計算するため）
    xs: Box<[Fe; BATCH]>,
    xds: Box<[Fe; BATCH]>,
    /// 1/xds（直前の計算で、符号を初めて聞かれたときに全部まとめて計算する）
    xinvs: Box<[Fe; BATCH]>,
    has_xinvs: bool,
    /// Montgomery 一括逆元用の作業領域（`u = y * prefix` と `z`）
    us: Box<[Fe; BATCH]>,
    zs: Box<[Fe; BATCH]>,
    scratch: Vec<Fe>,
    /// curve25519-dalek の倍算（SIMD の無い CPU での定数時間の倍算）で計算した x の符号
    signs: Box<[u8; BATCH]>,
    /// 直前の計算で `signs` を使ったか
    dalek: bool,
}

impl Drop for Deriver {
    fn drop(&mut self) {
        zeroize::Zeroize::zeroize(self.scalars.as_flattened_mut());
    }
}

impl Deriver {
    pub fn new(backend: Backend) -> Self {
        backend.prepare();
        let lanes = Lanes::detect(backend.simd);
        Self {
            backend,
            lanes,
            scalars: Box::new([[0u8; 32]; BATCH]),
            simd_scratch: SimdScratch::for_lanes(lanes),
            points: Box::new([Extended::IDENTITY; BATCH]),
            xs: Box::new([Fe::ZERO; BATCH]),
            xds: Box::new([Fe::ZERO; BATCH]),
            xinvs: Box::new([Fe::ZERO; BATCH]),
            has_xinvs: false,
            us: Box::new([Fe::ZERO; BATCH]),
            zs: Box::new([Fe::ZERO; BATCH]),
            scratch: Vec::with_capacity(BATCH),
            signs: Box::new([0; BATCH]),
            dalek: false,
        }
    }

    /// 全シードの公開鍵（圧縮形式）
    pub fn public_keys(&mut self, seeds: &Seeds, out: &mut PublicKeys) {
        self.public_keys_unsigned(seeds, out);
        if self.dalek {
            for (o, &s) in out.iter_mut().zip(self.signs.iter()) {
                o[31] |= s << 7;
            }
            return;
        }
        // 全鍵の符号が必ず要るので、一括逆元でまとめて求めて付ける
        self.ensure_xinvs();
        for ((o, &x), &xinv) in out.iter_mut().zip(self.xs.iter()).zip(self.xinvs.iter()) {
            o[31] |= ((x * xinv).to_bytes()[0] & 1) << 7;
        }
    }

    /// 全シードの公開鍵を、x の符号（最後のバイトの最上位ビット）を 0 にして。符号は [`Deriver::sign`] で、
    /// 要るときだけ計算する（探索では、文字列が含まれそうな鍵だけ）
    pub fn public_keys_unsigned(&mut self, seeds: &Seeds, out: &mut PublicKeys) {
        self.fill_scalars(seeds);
        self.derive_from_scalars(out);
    }

    /// 低セキュリティモード（[`crate::model::search::SeedSource::Counter`]）用: [`CounterMid`] と先頭の通し番号 `start` から、
    /// シード配列を作らずに直接 [`BATCH`] 個の符号なし公開鍵を計算する
    pub(crate) fn public_keys_counter(
        &mut self,
        mid: &CounterMid,
        start: u64,
        out: &mut PublicKeys,
    ) {
        self.fill_scalars_counter(mid, start);
        self.derive_from_scalars(out);
    }

    #[inline]
    fn derive_from_scalars(&mut self, out: &mut PublicKeys) {
        self.has_xinvs = false;
        let ct = self.backend.mul == Mul::ConstantTime;
        self.dalek = ct && matches!(self.lanes, Lanes::Scalar);
        if self.dalek {
            constant_time(&self.scalars, out, self.backend.compress);
            for (o, s) in out.iter_mut().zip(self.signs.iter_mut()) {
                *s = o[31] >> 7;
                o[31] &= 0x7f;
            }
        } else {
            self.simd(out, ct);
        }
    }

    #[inline]
    fn ensure_xinvs(&mut self) {
        if !self.has_xinvs {
            self.xinvs.copy_from_slice(&*self.xds);
            Fe::batch_invert(&mut self.xinvs[..], &mut self.scratch);
            self.has_xinvs = true;
        }
    }

    /// 直前の [`Deriver::public_keys_unsigned`] または [`Deriver::public_keys_counter`] の `k` 番目の鍵の x の符号（0 か 1）
    pub fn sign(&mut self, k: usize) -> u8 {
        if self.dalek {
            return self.signs[k];
        }
        self.ensure_xinvs();
        (self.xs[k] * self.xinvs[k]).to_bytes()[0] & 1
    }

    /// 全シードの秘密スカラーを `self.scalars` に書き込む
    fn fill_scalars(&mut self, seeds: &Seeds) {
        let out = &mut *self.scalars;
        match self.lanes {
            #[cfg(all(target_arch = "x86_64", feature = "amx"))]
            Lanes::Amx(a) => scalars_avx512(a.avx512(), seeds, out),
            #[cfg(target_arch = "x86_64")]
            Lanes::Ifma(i) => scalars_avx512(i.avx512(), seeds, out),
            #[cfg(target_arch = "x86_64")]
            Lanes::Avx512(a) => scalars_avx512(a, seeds, out),
            #[cfg(target_arch = "x86_64")]
            Lanes::Avx2(a) => {
                for (o, s) in out
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(seeds.as_chunks::<4>().0)
                {
                    *o = sha512x4::prefixes(a, s).map(clamp_integer);
                }
            }
            Lanes::Scalar => {
                for (o, s) in out.iter_mut().zip(seeds) {
                    *o = scalar(s);
                }
            }
        }
    }

    /// [`CounterMid`] から `start..start+BATCH` の秘密スカラーを `self.scalars` に書き込む
    fn fill_scalars_counter(&mut self, mid: &CounterMid, start: u64) {
        let out = &mut *self.scalars;
        match self.lanes {
            #[cfg(all(target_arch = "x86_64", feature = "amx"))]
            Lanes::Amx(a) => scalars_counter_avx512(a.avx512(), mid, start, out),
            #[cfg(target_arch = "x86_64")]
            Lanes::Ifma(i) => scalars_counter_avx512(i.avx512(), mid, start, out),
            #[cfg(target_arch = "x86_64")]
            Lanes::Avx512(a) => scalars_counter_avx512(a, mid, start, out),
            #[cfg(target_arch = "x86_64")]
            Lanes::Avx2(a) => {
                for (g, o) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let idx = start.wrapping_add((4 * g) as u64);
                    *o = sha512x4::prefixes_counter(a, mid, idx).map(clamp_integer);
                }
            }
            Lanes::Scalar => {
                for (k, o) in out.iter_mut().enumerate() {
                    *o = clamp_integer(mid.prefix(start.wrapping_add(k as u64)));
                }
            }
        }
    }

    /// SIMD（またはスカラーのテーブル）の倍算と圧縮
    fn simd(&mut self, out: &mut PublicKeys, ct: bool) {
        let batch = self.backend.compress == Compress::Batch;
        let scalars = &*self.scalars;
        let (xs, xds) = (&mut *self.xs, &mut *self.xds);
        match (self.lanes, &mut self.simd_scratch) {
            #[cfg(all(target_arch = "x86_64", feature = "amx"))]
            (Lanes::Amx(a), SimdScratch::Avx512(acc)) if batch && ct => {
                return avx512::f::mul_base_compress_ct(
                    a.avx512(),
                    scalars,
                    &mut acc[..],
                    out,
                    xs,
                    xds,
                );
            }
            #[cfg(target_arch = "x86_64")]
            (Lanes::Ifma(i), SimdScratch::Ifma(acc)) if batch => {
                return match ct {
                    true => {
                        avx512::ifma::mul_base_compress_ct(i, scalars, &mut acc[..], out, xs, xds)
                    }
                    false => {
                        avx512::ifma::mul_base_compress(i, scalars, &mut acc[..], out, xs, xds)
                    }
                };
            }
            #[cfg(target_arch = "x86_64")]
            (Lanes::Avx512(a), SimdScratch::Avx512(acc)) if batch => {
                return match ct {
                    true => avx512::f::mul_base_compress_ct(a, scalars, &mut acc[..], out, xs, xds),
                    false => avx512::f::mul_base_compress(a, scalars, &mut acc[..], out, xs, xds),
                };
            }
            #[cfg(target_arch = "x86_64")]
            (Lanes::Avx2(a), SimdScratch::Avx2(acc)) if batch => {
                let (us, zs) = (&mut *self.us, &mut *self.zs);
                return match ct {
                    true => {
                        CtTable4::get(a).mul_base_compress(a, scalars, acc, us, zs, xs, xds, out)
                    }
                    false => {
                        Table4::get(a).mul_base_compress(a, scalars, acc, us, zs, xs, xds, out)
                    }
                };
            }
            _ => {}
        }

        let points = &mut *self.points;
        match (self.lanes, ct) {
            #[cfg(all(target_arch = "x86_64", feature = "amx"))]
            (Lanes::Amx(a), true) => avx512::f::mul_base_batch_ct(a.avx512(), scalars, points),
            #[cfg(all(target_arch = "x86_64", feature = "amx"))]
            (Lanes::Amx(a), false) => amx::mul_base_batch(a, scalars, points),
            #[cfg(target_arch = "x86_64")]
            (Lanes::Ifma(i), true) => avx512::ifma::mul_base_batch_ct(i, scalars, points),
            #[cfg(target_arch = "x86_64")]
            (Lanes::Ifma(i), false) => avx512::ifma::mul_base_batch(i, scalars, points),
            #[cfg(target_arch = "x86_64")]
            (Lanes::Avx512(a), true) => avx512::f::mul_base_batch_ct(a, scalars, points),
            #[cfg(target_arch = "x86_64")]
            (Lanes::Avx512(a), false) => avx512::f::mul_base_batch(a, scalars, points),
            #[cfg(target_arch = "x86_64")]
            (Lanes::Avx2(a), true) => CtTable4::get(a).mul_base_batch(a, scalars, points),
            #[cfg(target_arch = "x86_64")]
            (Lanes::Avx2(a), false) => Table4::get(a).mul_base_batch(a, scalars, points),
            (Lanes::Scalar, true) => {
                unreachable!("SIMD の無い定数時間の倍算は constant_time で計算する")
            }
            (Lanes::Scalar, false) => Table::get().mul_base_batch(scalars, points),
        }

        if batch {
            // points を1度だけ走査して xs, xds, zs と u = y * prod_z を作り、逆元1回で圧縮する
            let mut prod_z = Fe::ONE;
            for idx in 0..BATCH {
                let p = &self.points[idx];
                self.xs[idx] = p.x;
                self.xds[idx] = p.t;
                self.zs[idx] = p.z;
                if idx == 0 {
                    self.us[0] = p.y;
                    prod_z = p.z;
                } else {
                    let next_prod = prod_z * p.z;
                    self.us[idx] = p.y * prod_z;
                    prod_z = next_prod;
                }
            }
            let mut inv = prod_z.invert();
            for idx in (1..BATCH).rev() {
                let next_inv = inv * self.zs[idx];
                out[idx] = (self.us[idx] * inv).to_bytes();
                inv = next_inv;
            }
            out[0] = (self.us[0] * inv).to_bytes();
        } else {
            for (((p, z), x), xd) in self
                .points
                .iter()
                .zip(&mut *self.zs)
                .zip(&mut *self.xs)
                .zip(&mut *self.xds)
            {
                *z = p.z.invert();
                *x = p.x;
                *xd = p.t;
            }
            for ((p, z_inv), o) in self.points.iter().zip(&*self.zs).zip(out) {
                *o = comb::y_with_zinv(p, *z_inv);
            }
        }
    }
}

/// SHA-512 を AVX-512 で8シードずつ
#[cfg(target_arch = "x86_64")]
fn scalars_avx512(a: Avx512, seeds: &Seeds, out: &mut Seeds) {
    for (o, s) in out
        .as_chunks_mut::<8>()
        .0
        .iter_mut()
        .zip(seeds.as_chunks::<8>().0)
    {
        *o = sha512x8::prefixes(a, s).map(clamp_integer);
    }
}

/// [`CounterMid`] からの SHA-512 を AVX-512 で8通し番号ずつ
#[cfg(target_arch = "x86_64")]
fn scalars_counter_avx512(a: Avx512, mid: &CounterMid, start: u64, out: &mut Seeds) {
    for (g, o) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let idx = start.wrapping_add((8 * g) as u64);
        *o = sha512x8::prefixes_counter(a, mid, idx).map(clamp_integer);
    }
}

fn constant_time(scalars: &Seeds, out: &mut PublicKeys, compress: Compress) {
    let point = |s: &[u8; 32]| EdwardsPoint::mul_base_clamped(*s);
    match compress {
        Compress::Batch => {
            let points: [EdwardsPoint; BATCH] = std::array::from_fn(|i| point(&scalars[i]));
            let compressed = EdwardsPoint::compress_batch::<BATCH>(&points);
            for (o, c) in out.iter_mut().zip(compressed.iter()) {
                *o = c.to_bytes();
            }
        }
        Compress::Each => {
            for (o, s) in out.iter_mut().zip(scalars) {
                *o = point(s).compress().to_bytes();
            }
        }
    }
}

/// RFC 8032: SHA-512(seed) の前半32バイトをクランプしたものが秘密スカラー
#[inline(always)]
fn scalar(seed: &[u8; 32]) -> [u8; 32] {
    clamp_integer(sha512::prefix(seed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::VanityKey;
    use crate::model::search::counter_seed;
    use crate::rfc8032::is_identity;
    use crate::rfc8032::point_compress;
    use crate::rfc8032::point_decompress;
    use crate::rfc8032::point_mul;
    use crate::rfc8032::secret_expand;
    use crate::rfc8032::secret_to_public;
    use crate::rfc8032::to_le32;
    use crate::rfc8032::vector;
    use crate::rfc8032::{Vector, vectors};
    use proptest::collection::vec;
    use rand::rngs::ChaCha20Rng;
    use rand::{Rng, SeedableRng};
    use rstest::{fixture, rstest};
    use sha2::{Digest, Sha512};
    use similar_asserts::assert_eq;
    use std::array::from_fn;

    /// テストで流すバッチ
    #[derive(Debug, Clone, Copy)]
    enum Batch {
        /// 決定的な乱数のシード 256 個
        Random(u64),
        /// 同じシードを 256 個（一括逆元で全部同じ Z になる）
        Same([u8; 32]),
    }

    impl Batch {
        fn seeds(self) -> Seeds {
            match self {
                Batch::Random(rng_seed) => {
                    let mut rng = ChaCha20Rng::seed_from_u64(rng_seed);
                    let mut s: Seeds = [[0u8; 32]; BATCH];
                    rng.fill_bytes(s.as_flattened_mut());
                    s
                }
                Batch::Same(seed) => [seed; BATCH],
            }
        }
    }

    /// 1つの Deriver に続けてバッチを流しても、前のバッチの値が混ざらず全部 ed25519-dalek と一致する
    #[rstest]
    #[case::random_batches(&[Batch::Random(1), Batch::Random(2), Batch::Random(3)])]
    #[case::all_zero_seed(&[Batch::Same([0; 32])])]
    #[case::all_ff_seed(&[Batch::Same([0xff; 32])])]
    #[case::mixed(&[Batch::Same([0; 32]), Batch::Random(4), Batch::Same([0xff; 32])])]
    fn batches_match_ed25519_dalek(
        #[case] batches: &[Batch],
        #[values(Mul::Table, Mul::ConstantTime)] mul: Mul,
        #[values(Compress::Batch, Compress::Each)] compress: Compress,
        #[values(Simd::Amx, Simd::Avx512Ifma, Simd::Avx512, Simd::Avx2, Simd::Off)] simd: Simd,
    ) {
        let mut d = Deriver::new(Backend {
            mul,
            compress,
            simd,
        });
        let mut out: PublicKeys = [[0u8; 32]; BATCH];
        for (round, batch) in batches.iter().enumerate() {
            let seeds = batch.seeds();
            d.public_keys(&seeds, &mut out);
            for (i, (seed, pk)) in seeds.iter().zip(&out).enumerate() {
                assert_eq!(
                    pk,
                    VanityKey::from_seed(*seed).public_bytes(),
                    "{round} 回目の #{i}"
                );
            }
            // 符号を後から計算しても同じ（符号のビットは 0 で返り、sign で後から分かる）
            let mut unsigned: PublicKeys = [[0u8; 32]; BATCH];
            d.public_keys_unsigned(&seeds, &mut unsigned);
            for (i, (u, pk)) in unsigned.iter().zip(&out).enumerate() {
                assert_eq!(u[31] >> 7, 0, "{round} 回目の #{i}");
                let mut signed = *u;
                signed[31] |= d.sign(i) << 7;
                assert_eq!(&signed, pk, "{round} 回目の #{i}");
            }
        }
    }

    /// `public_keys_counter`（CounterMid 経由）の結果が `counter_seed` + `public_keys` と全経路で完全一致する
    #[rstest]
    fn counter_batches_match_ed25519_dalek(
        #[values(Mul::Table, Mul::ConstantTime)] mul: Mul,
        #[values(Compress::Batch, Compress::Each)] compress: Compress,
        #[values(Simd::Amx, Simd::Avx512Ifma, Simd::Avx512, Simd::Avx2, Simd::Off)] simd: Simd,
    ) {
        let mut base = [0x3cu8; 32];
        base[24..].copy_from_slice(&(u64::MAX - 10).to_le_bytes());
        let mid = CounterMid::new(&base);
        let mut d = Deriver::new(Backend {
            mul,
            compress,
            simd,
        });
        let start = 5u64;
        let mut unsigned: PublicKeys = [[0u8; 32]; BATCH];
        d.public_keys_counter(&mid, start, &mut unsigned);
        for (i, u) in unsigned.iter().enumerate() {
            let seed = counter_seed(&base, start.wrapping_add(i as u64));
            let mut signed = *u;
            signed[31] |= d.sign(i) << 7;
            assert_eq!(&signed, VanityKey::from_seed(seed).public_bytes(), "#{i}");
        }
    }

    /// 計算方法の表示。SIMD は実際に使うもの（上限より下がったら下がったもの）。
    /// ALL は全部の組み合わせを1回ずつ、最後が BASELINE（全部なし）
    #[rstest]
    #[case::fast(
        Backend::FAST,
        "倍算=テーブル・逆元=256 鍵ごとに 1 回・SIMD=AVX-512 IFMA"
    )]
    #[case::no_batch(Backend { compress: Compress::Each, ..Backend::FAST }, "倍算=テーブル・逆元=1 鍵ごとに 1 回・SIMD=AVX-512 IFMA")]
    #[case::constant_time(Backend { mul: Mul::ConstantTime, ..Backend::FAST }, "倍算=定数時間・逆元=256 鍵ごとに 1 回・SIMD=AVX-512 IFMA")]
    #[case::avx512(Backend { simd: Simd::Avx512, ..Backend::FAST }, "倍算=テーブル・逆元=256 鍵ごとに 1 回・SIMD=AVX-512")]
    #[case::avx2(Backend { simd: Simd::Avx2, ..Backend::FAST }, "倍算=テーブル・逆元=256 鍵ごとに 1 回・SIMD=AVX2")]
    #[case::no_simd(Backend { simd: Simd::Off, ..Backend::FAST }, "倍算=テーブル・逆元=256 鍵ごとに 1 回・SIMD=なし")]
    #[case::baseline(Backend::BASELINE, "倍算=定数時間・逆元=1 鍵ごとに 1 回・SIMD=なし")]
    fn backend_display(#[case] backend: Backend, #[case] full: &str) {
        let (head, _) = full.split_once("SIMD=").unwrap();
        let want = format!("{head}SIMD={}", backend.simd.effective().name());
        assert_eq!(backend.to_string(), want);
        assert_eq!(Backend::ALL.iter().filter(|&&b| b == backend).count(), 1);
        assert_eq!(Backend::default(), Backend::FAST);
        assert_eq!(Backend::ALL.last(), Some(&Backend::BASELINE));
    }

    /// 各 SIMD を「使える」と判定するのは、CPU がその命令セットに対応しているときだけ
    #[cfg(target_arch = "x86_64")]
    #[rstest]
    fn simd_support_matches_cpu() {
        #[cfg(feature = "amx")]
        assert_eq!(Simd::Amx.supported(), Amx::detect().is_some());
        #[cfg(not(feature = "amx"))]
        assert_eq!(
            Simd::Amx.supported(),
            false,
            "feature amx が無効なら使わない"
        );
        assert_eq!(Simd::Avx512Ifma.supported(), Ifma::detect().is_some());
        assert_eq!(Simd::Avx512.supported(), Avx512::detect().is_some());
        assert_eq!(Simd::Avx2.supported(), Avx2::detect().is_some());
    }

    /// SIMD の上限は、CPU が対応していなければ、対応している中で一番上のものに下がる
    #[rstest]
    fn simd_falls_back_to_best_supported(
        #[values(Simd::Amx, Simd::Avx512Ifma, Simd::Avx512, Simd::Avx2, Simd::Off)] limit: Simd,
    ) {
        let used = limit.effective();
        assert_eq!(used <= limit && used.supported(), true);
        assert_eq!(limit.supported(), used == limit);
        for s in Simd::ALL {
            if used < s && s <= limit {
                assert_eq!(
                    s.supported(),
                    false,
                    "{s:?} に対応しているのに {used:?} に下がった"
                );
            }
        }
        assert_eq!(Simd::Off.supported(), true);
        #[cfg(not(target_arch = "x86_64"))]
        assert_eq!(used, Simd::Off);
    }

    // ---- RFC 8032 Section 5.1.5 手順 1・2（SHA-512 とクランプ） ----

    use crate::property::check;
    use crate::rfc8032;
    use proptest::prelude::*;

    #[rstest]
    fn scalar_matches_rfc_secret_expand_for_vectors(
        #[values("1", "2", "3", "1024", "SHA(abc)")] name: &str,
    ) {
        let v = vector(name);
        assert_eq!(scalar(&v.secret), to_le32(&secret_expand(&v.secret).0));
    }

    /// 任意のシードで、RFC の secret_expand と同じスカラーになる。手順 1・2 を1ビットずつも確かめる
    #[rstest]
    fn scalar_is_pruned_sha512_prefix() {
        check(4096, any::<[u8; 32]>(), |seed| {
            let s = scalar(&seed);
            prop_assert_eq!(s, to_le32(&secret_expand(&seed).0));

            // 手順2: 先頭オクテットの下位3ビットを 0、最終オクテットの最上位を 0、2番目を 1
            prop_assert_eq!(s[0] & 0b0000_0111, 0);
            prop_assert_eq!(s[31] & 0b1000_0000, 0);
            prop_assert_eq!(s[31] & 0b0100_0000, 0b0100_0000);
            // それ以外のビットは SHA-512 の前半 32 バイトそのまま（手順1）
            let h = Sha512::digest(seed);
            prop_assert_eq!(s[0] & !0b111, h[0] & !0b111);
            prop_assert_eq!(&s[1..31], &h[1..31]);
            prop_assert_eq!(s[31] & 0b0011_1111, h[31] & 0b0011_1111);
            Ok(())
        });
    }

    /// RFC 8032 への準拠（正解は tests/support/ の独立実装）
    mod conformance {
        use super::*;
        use similar_asserts::assert_eq;

        fn derive(backend: Backend, seeds: &Seeds) -> PublicKeys {
            let mut out: PublicKeys = [[0u8; 32]; BATCH];
            Deriver::new(backend).public_keys(seeds, &mut out);
            out
        }

        #[fixture]
        fn filler_seeds() -> Seeds {
            from_fn(|i| [i as u8 ^ 0xa5; 32])
        }

        fn seeds_strategy() -> impl Strategy<Value = Seeds> {
            vec(any::<[u8; 32]>(), BATCH).prop_map(|v| v.try_into().unwrap())
        }

        #[rstest]
        #[case::table_batch_first(Mul::Table, Compress::Batch, 0)]
        #[case::table_batch_second(Mul::Table, Compress::Batch, 1)]
        #[case::table_batch_middle(Mul::Table, Compress::Batch, 130)]
        #[case::table_batch_last(Mul::Table, Compress::Batch, BATCH - 1)]
        #[case::table_each_first(Mul::Table, Compress::Each, 0)]
        #[case::table_each_last(Mul::Table, Compress::Each, BATCH - 1)]
        #[case::constant_time_batch_first(Mul::ConstantTime, Compress::Batch, 0)]
        #[case::constant_time_batch_last(Mul::ConstantTime, Compress::Batch, BATCH - 1)]
        #[case::constant_time_each_first(Mul::ConstantTime, Compress::Each, 0)]
        #[case::constant_time_each_last(Mul::ConstantTime, Compress::Each, BATCH - 1)]
        fn section_7_1_public_key(
            #[case] mul: Mul,
            #[case] compress: Compress,
            #[case] position: usize,
            #[values(Simd::Amx, Simd::Avx512Ifma, Simd::Avx512, Simd::Avx2, Simd::Off)] simd: Simd,
            #[values("1", "2", "3", "1024", "SHA(abc)")] name: &str,
            filler_seeds: Seeds,
        ) {
            let v = vector(name);
            let mut seeds = filler_seeds;
            seeds[position] = v.secret;
            assert_eq!(
                derive(
                    Backend {
                        mul,
                        compress,
                        simd
                    },
                    &seeds
                )[position],
                v.public
            );
        }

        #[rstest]
        fn section_7_1_vanity_key(#[values("1", "2", "3", "1024", "SHA(abc)")] name: &str) {
            let v = vector(name);
            assert_eq!(*VanityKey::from_seed(v.secret).public_bytes(), v.public);
        }

        #[rstest]
        fn section_7_1_all_vectors_in_one_batch(
            #[values(Mul::Table, Mul::ConstantTime)] mul: Mul,
            #[values(Compress::Batch, Compress::Each)] compress: Compress,
            #[values(Simd::Amx, Simd::Avx512Ifma, Simd::Avx512, Simd::Avx2, Simd::Off)] simd: Simd,
            vectors: Vec<Vector>,
            filler_seeds: Seeds,
        ) {
            let mut seeds = filler_seeds;
            for (i, v) in vectors.iter().enumerate() {
                seeds[i * 50] = v.secret;
            }
            let out = derive(
                Backend {
                    mul,
                    compress,
                    simd,
                },
                &seeds,
            );
            for (i, v) in vectors.iter().enumerate() {
                assert_eq!(out[i * 50], v.public, "TEST {}", v.name);
            }
        }

        #[rstest]
        fn implementations_agree(
            #[values(Mul::Table, Mul::ConstantTime)] mul: Mul,
            #[values(Compress::Batch, Compress::Each)] compress: Compress,
            #[values(Simd::Amx, Simd::Avx512Ifma, Simd::Avx512, Simd::Avx2, Simd::Off)] simd: Simd,
        ) {
            check(16, (seeds_strategy(), 0..BATCH), |(seeds, pick)| {
                let got = derive(
                    Backend {
                        mul,
                        compress,
                        simd,
                    },
                    &seeds,
                );
                for (i, (seed, pk)) in seeds.iter().zip(&got).enumerate() {
                    prop_assert_eq!(
                        *pk,
                        *VanityKey::from_seed(*seed).public_bytes(),
                        "#{} dalek",
                        i
                    );
                }
                prop_assert_eq!(
                    got[pick],
                    secret_to_public(&seeds[pick]),
                    "RFC 8032 参照実装"
                );
                Ok(())
            });
        }

        #[rstest]
        fn outputs_are_canonical_points_of_order_l(
            #[values(Mul::Table, Mul::ConstantTime)] mul: Mul,
            #[values(Compress::Batch, Compress::Each)] compress: Compress,
            #[values(Simd::Amx, Simd::Avx512Ifma, Simd::Avx512, Simd::Avx2, Simd::Off)] simd: Simd,
            filler_seeds: Seeds,
        ) {
            check(16, (any::<[u8; 32]>(), 0..BATCH), |(seed, position)| {
                let mut seeds = filler_seeds;
                seeds[position] = seed;
                let pk = derive(
                    Backend {
                        mul,
                        compress,
                        simd,
                    },
                    &seeds,
                )[position];

                let point = point_decompress(&pk);
                prop_assert!(point.is_some(), "Section 5.1.3 で復号できない: {:02x?}", pk);
                let point = point.unwrap();
                prop_assert_eq!(point_compress(&point), pk, "正規の符号化でない");
                prop_assert!(is_identity(&point_mul(&rfc8032::Q, &point)), "[L]A ≠ 0");
                Ok(())
            });
        }
    }
}
