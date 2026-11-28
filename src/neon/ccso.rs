/*
 * Copyright (c) Radzivon Bartoshyk 6/2026. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without modification,
 * are permitted provided that the following conditions are met:
 *
 * 1.  Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2.  Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3.  Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

use std::arch::aarch64::*;

#[inline(always)]
fn ccso_tail_8bpc<const SS_HOR: usize, const BO_ONLY: bool>(
    dst_row: &mut [u8],
    tmp: &[u8],
    row: usize,
    x0: usize,
    x1: usize,
    shift: u32,
    luma_offset: isize,
    quant_step: i32,
    edge_clf: u32,
) {
    for (x, out) in dst_row[x0..x1].iter_mut().enumerate() {
        let x = x + x0;
        let ti = row + (x << SS_HOR);
        let c = tmp[ti] as i32;
        let band = (c as u32 >> shift) as u8;
        if BO_ONLY {
            *out = band;
        } else {
            let cls0 = crate::ccso::ccso_score(
                tmp[(ti as isize + luma_offset) as usize] as i32 - c,
                quant_step,
                edge_clf,
            );
            let cls1 = crate::ccso::ccso_score(
                tmp[(ti as isize - luma_offset) as usize] as i32 - c,
                quant_step,
                edge_clf,
            );
            *out = ((cls0 << 5) | (cls1 << 3)) as u8 | band;
        }
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn ccso_classify_s16(diff: int16x8_t, q: int16x8_t, nq: int16x8_t, edge_clf: u32) -> uint16x8_t {
    let zero = vdupq_n_u16(0);
    let one = vdupq_n_u16(1);
    let two = vdupq_n_u16(2);
    let gt = if edge_clf == 0 {
        vcgtq_s16(diff, q)
    } else {
        zero
    };
    let lt = vcltq_s16(diff, nq);
    let cls = vbslq_u16(gt, two, one);
    vbslq_u16(lt, zero, cls)
}

#[inline]
#[target_feature(enable = "neon")]
fn ccso_make_idx_u16(
    c: uint16x8_t,
    p0: uint16x8_t,
    p1: uint16x8_t,
    sh: int16x8_t,
    q: int16x8_t,
    nq: int16x8_t,
    edge_clf: u32,
) -> uint16x8_t {
    let band = vshlq_u16(c, sh);
    let cs = vreinterpretq_s16_u16(c);
    let cls0 = ccso_classify_s16(vsubq_s16(vreinterpretq_s16_u16(p0), cs), q, nq, edge_clf);
    let cls1 = ccso_classify_s16(vsubq_s16(vreinterpretq_s16_u16(p1), cs), q, nq, edge_clf);
    vorrq_u16(
        band,
        vorrq_u16(vshlq_n_u16::<5>(cls0), vshlq_n_u16::<3>(cls1)),
    )
}

#[inline]
#[target_feature(enable = "neon")]
fn load_u8x16_subsampled<const SS_HOR: usize>(tmp: &[u8], base: usize) -> uint8x16_t {
    if SS_HOR == 0 {
        unsafe { vld1q_u8(tmp.as_ptr().add(base)) }
    } else {
        let a = unsafe { vld1q_u8(tmp.as_ptr().add(base)) };
        let b = unsafe { vld1q_u8(tmp.as_ptr().add(base + 16)) };
        vuzp1q_u8(a, b)
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn load_u8x8_subsampled<const SS_HOR: usize>(tmp: &[u8], base: usize) -> uint8x8_t {
    if SS_HOR == 0 {
        unsafe { vld1_u8(tmp.as_ptr().add(base)) }
    } else {
        let a = unsafe { vld1q_u8(tmp.as_ptr().add(base)) };
        vget_low_u8(vuzp1q_u8(a, a))
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
#[target_feature(enable = "neon")]
fn ccso_prep_lut_8bpc_neon_impl<const SS_HOR: usize, const SS_VER: usize, const BO_ONLY: bool>(
    dst: &mut [u8],
    dst_stride: usize,
    tmp: &[u8],
    tmp_stride: usize,
    o: usize,
    w: usize,
    h: usize,
    shift: u32,
    luma_offset: isize,
    quant_step: i32,
    edge_clf: u32,
) {
    let q = vdupq_n_s16(quant_step as i16);
    let nq = vdupq_n_s16((-quant_step) as i16);
    let sh = vdupq_n_s16(-(shift as i16));

    for (y, dst_row) in dst.chunks_mut(dst_stride).take(h).enumerate() {
        let row = o + (y << SS_VER) * tmp_stride;
        let dst_row = &mut dst_row[..w];
        let mut x;
        if BO_ONLY {
            let n16 = {
                let (dst16, _) = dst_row.as_chunks_mut::<16>();
                for (chunk_idx, out16) in dst16.iter_mut().enumerate() {
                    let x = chunk_idx * 16;
                    let base = row + (x << SS_HOR);
                    let c = load_u8x16_subsampled::<SS_HOR>(tmp, base);
                    let lo = vshlq_u16(vmovl_u8(vget_low_u8(c)), sh);
                    let hi = vshlq_u16(vmovl_u8(vget_high_u8(c)), sh);
                    let out = vcombine_u8(vqmovn_u16(lo), vqmovn_u16(hi));
                    unsafe { vst1q_u8(out16.as_mut_ptr(), out) };
                }
                dst16.len()
            };
            x = n16 * 16;
            if x + 8 <= w {
                let base = row + (x << SS_HOR);
                let c = load_u8x8_subsampled::<SS_HOR>(tmp, base);
                let out8 = &mut dst_row[x..x + 8].as_chunks_mut::<8>().0[0];
                unsafe { vst1_u8(out8.as_mut_ptr(), vqmovn_u16(vshlq_u16(vmovl_u8(c), sh))) };
                x += 8;
            }
        } else {
            let n16 = {
                let (dst16, _) = dst_row.as_chunks_mut::<16>();
                for (chunk_idx, out16) in dst16.iter_mut().enumerate() {
                    let x = chunk_idx * 16;
                    let base = row + (x << SS_HOR);
                    let c = load_u8x16_subsampled::<SS_HOR>(tmp, base);
                    let p0 = load_u8x16_subsampled::<SS_HOR>(
                        tmp,
                        (base as isize + luma_offset) as usize,
                    );
                    let p1 = load_u8x16_subsampled::<SS_HOR>(
                        tmp,
                        (base as isize - luma_offset) as usize,
                    );
                    let lo = ccso_make_idx_u16(
                        vmovl_u8(vget_low_u8(c)),
                        vmovl_u8(vget_low_u8(p0)),
                        vmovl_u8(vget_low_u8(p1)),
                        sh,
                        q,
                        nq,
                        edge_clf,
                    );
                    let hi = ccso_make_idx_u16(
                        vmovl_u8(vget_high_u8(c)),
                        vmovl_u8(vget_high_u8(p0)),
                        vmovl_u8(vget_high_u8(p1)),
                        sh,
                        q,
                        nq,
                        edge_clf,
                    );
                    let out = vcombine_u8(vqmovn_u16(lo), vqmovn_u16(hi));
                    unsafe { vst1q_u8(out16.as_mut_ptr(), out) };
                }
                dst16.len()
            };
            x = n16 * 16;
            if x + 8 <= w {
                let base = row + (x << SS_HOR);
                let c = load_u8x8_subsampled::<SS_HOR>(tmp, base);
                let p0 =
                    load_u8x8_subsampled::<SS_HOR>(tmp, (base as isize + luma_offset) as usize);
                let p1 =
                    load_u8x8_subsampled::<SS_HOR>(tmp, (base as isize - luma_offset) as usize);
                let out =
                    ccso_make_idx_u16(vmovl_u8(c), vmovl_u8(p0), vmovl_u8(p1), sh, q, nq, edge_clf);
                let out8 = &mut dst_row[x..x + 8];
                unsafe { vst1_u8(out8.as_mut_ptr(), vqmovn_u16(out)) };
                x += 8;
            }
        }
        ccso_tail_8bpc::<SS_HOR, BO_ONLY>(
            dst_row,
            tmp,
            row,
            x,
            w,
            shift,
            luma_offset,
            quant_step,
            edge_clf,
        );
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
#[target_feature(enable = "neon")]
pub(crate) fn ccso_prep_lut_8bpc_neon(
    dst: &mut [u8],
    dst_stride: usize,
    tmp: &[u8],
    tmp_stride: usize,
    o: usize,
    w: usize,
    h: usize,
    ss_hor: usize,
    ss_ver: usize,
    shift: u32,
    luma_offset: isize,
    quant_step: i32,
    edge_clf: u32,
    bo_only: bool,
) {
    match (ss_hor, ss_ver, bo_only) {
        (0, 0, true) => ccso_prep_lut_8bpc_neon_impl::<0, 0, true>(
            dst,
            dst_stride,
            tmp,
            tmp_stride,
            o,
            w,
            h,
            shift,
            luma_offset,
            quant_step,
            edge_clf,
        ),
        (0, 0, false) => ccso_prep_lut_8bpc_neon_impl::<0, 0, false>(
            dst,
            dst_stride,
            tmp,
            tmp_stride,
            o,
            w,
            h,
            shift,
            luma_offset,
            quant_step,
            edge_clf,
        ),
        (1, 0, true) => ccso_prep_lut_8bpc_neon_impl::<1, 0, true>(
            dst,
            dst_stride,
            tmp,
            tmp_stride,
            o,
            w,
            h,
            shift,
            luma_offset,
            quant_step,
            edge_clf,
        ),
        (1, 0, false) => ccso_prep_lut_8bpc_neon_impl::<1, 0, false>(
            dst,
            dst_stride,
            tmp,
            tmp_stride,
            o,
            w,
            h,
            shift,
            luma_offset,
            quant_step,
            edge_clf,
        ),
        (1, 1, true) => ccso_prep_lut_8bpc_neon_impl::<1, 1, true>(
            dst,
            dst_stride,
            tmp,
            tmp_stride,
            o,
            w,
            h,
            shift,
            luma_offset,
            quant_step,
            edge_clf,
        ),
        (1, 1, false) => ccso_prep_lut_8bpc_neon_impl::<1, 1, false>(
            dst,
            dst_stride,
            tmp,
            tmp_stride,
            o,
            w,
            h,
            shift,
            luma_offset,
            quant_step,
            edge_clf,
        ),
        _ => crate::ccso::ccso_prep_lut_8bpc_scalar(
            dst,
            dst_stride,
            tmp,
            tmp_stride,
            o,
            w,
            h,
            ss_hor,
            ss_ver,
            shift,
            luma_offset,
            quant_step,
            edge_clf,
            bo_only,
        ),
    }
}

#[inline(always)]
fn fill_offsets_4_i16(idx: &[u8; 4], offset_map: &[i8; 256]) -> int16x4_t {
    let mut out = [0i16; 4];
    for (out, &idx) in out.iter_mut().zip(idx.iter()) {
        *out = offset_map[idx as usize] as i16;
    }
    unsafe { vld1_s16(out.as_ptr()) }
}

#[inline]
#[target_feature(enable = "neon")]
fn ccso_add_4x4_8bpc(
    dst_rows: &mut [u8],
    dst_stride: usize,
    idx_rows: &[u8],
    idx_stride: usize,
    block_h: usize,
    offset_map: &[i8; 256],
    xx: usize,
) {
    for (yy, idx_row) in idx_rows.chunks(idx_stride).take(block_h).enumerate() {
        let dst_row = &mut dst_rows[yy * dst_stride..];
        let idx4 = &idx_row[xx..xx + 4].as_chunks::<4>().0[0];
        let off = fill_offsets_4_i16(idx4, offset_map);
        let dst4 = &mut dst_row[xx..xx + 4];
        let src_q =
            unsafe { vreinterpret_u8_u32(vld1_lane_u32::<0>(dst4.as_ptr().cast(), vdup_n_u32(0))) };
        let cur = vreinterpretq_s16_u16(vmovl_u8(src_q));
        let out = vqmovun_s16(vaddq_s16(cur, vcombine_s16(off, vdup_n_s16(0))));
        unsafe {
            vst1_lane_u32::<0>(dst4.as_mut_ptr().cast(), vreinterpret_u32_u8(out));
        }
    }
}

/// Vector form of `ccso_build_offset_map`: the 64 bytes of packed 3-bit
/// offset indices as one table, and the 8 offsets.
struct OffsetTables {
    idxs: uint8x16x4_t,
    lut: int8x16_t,
}

impl OffsetTables {
    #[inline]
    #[target_feature(enable = "neon")]
    fn new(offset_idxs: &[u8; 64], offset_lut: &[i8; 8]) -> Self {
        unsafe {
            Self {
                idxs: vld1q_u8_x4(offset_idxs.as_ptr()),
                lut: vcombine_s8(vld1_s8(offset_lut.as_ptr()), vdup_n_s8(0)),
            }
        }
    }

    /// The offset of each LUT index byte: entry `i & 127` of the offset map,
    /// i.e. `lut[(idxs[i >> 1] >> (4 * (i & 1))) & 7]`.
    #[inline]
    #[target_feature(enable = "neon")]
    fn offsets(&self, idx: uint8x16_t) -> int8x16_t {
        let byte = vshrq_n_u8::<1>(vandq_u8(idx, vdupq_n_u8(0x7f)));
        let packed = vqtbl4q_u8(self.idxs, byte);
        // Odd indices take the high nibble.
        let odd = vtstq_u8(idx, vdupq_n_u8(1));
        let nibble = vbslq_u8(odd, vshrq_n_u8::<4>(packed), packed);
        vqtbl1q_s8(self.lut, vandq_u8(nibble, vdupq_n_u8(7)))
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
#[target_feature(enable = "neon")]
pub(crate) fn ccso_add_8bpc_neon(
    dst: &mut [u8],
    dst_stride: usize,
    idx_buf: &[u8],
    idx_stride: usize,
    offset_idxs: &[u8],
    offset_lut: &[i8],
    w: usize,
    h: usize,
    ll_mask: &[[u16; 4]],
) {
    // Header tables always have these sizes; anything else takes the
    // portable kernel.
    let (Ok(idxs), Ok(lut)) = (
        <&[u8; 64]>::try_from(offset_idxs),
        <&[i8; 8]>::try_from(offset_lut),
    ) else {
        return crate::ccso::ccso_add_8bpc_scalar(
            dst,
            dst_stride,
            idx_buf,
            idx_stride,
            offset_idxs,
            offset_lut,
            w,
            h,
            ll_mask,
        );
    };
    let tables = OffsetTables::new(idxs, lut);
    // Only the 4x4 fallback for partly masked spans needs the byte map.
    let mut offset_map: Option<[i8; 256]> = None;
    let n_blocks = (h + 3) >> 2;
    for (by, mask) in (0..h).step_by(4).zip(ll_mask[..n_blocks].iter()) {
        let block_h = (h - by).min(4);
        // `dst` may already start at an x-offset inside the picture row, so
        // chunking it by `dst_stride` would mix row tails with the next row.
        let dst_rows = &mut dst[by * dst_stride..];
        let idx_row_start = by * idx_stride;
        let idx_rows = &idx_buf[idx_row_start..idx_row_start + block_h * idx_stride];
        let row_mask = mask[0];
        let mut xx = 0usize;
        while xx + 32 <= w {
            let bx = xx >> 2;
            if ((row_mask >> bx) & 0xff) != 0 {
                break;
            }

            for (yy, idx_row) in idx_rows.chunks(idx_stride).take(block_h).enumerate() {
                let dst_row = &mut dst_rows[yy * dst_stride..];
                let idx32 = &idx_row[xx..xx + 32].as_chunks::<32>().0[0];
                let dst32 = &mut dst_row[xx..xx + 32].as_chunks_mut::<32>().0[0];
                for half in [0usize, 16] {
                    // `vsqadd` is clamp(cur + off, 0, 255) for a signed offset.
                    unsafe {
                        let off = tables.offsets(vld1q_u8(idx32.as_ptr().add(half)));
                        let cur = vld1q_u8(dst32.as_ptr().add(half));
                        vst1q_u8(dst32.as_mut_ptr().add(half), vsqaddq_u8(cur, off));
                    }
                }
            }
            xx += 32;
        }
        while xx + 16 <= w {
            let bx = xx >> 2;
            if ((row_mask >> bx) & 0x0f) == 0 {
                for (yy, idx_row) in idx_rows.chunks(idx_stride).take(block_h).enumerate() {
                    let dst_row = &mut dst_rows[yy * dst_stride..];
                    let idx16 = &idx_row[xx..xx + 16].as_chunks::<16>().0[0];
                    let off = tables.offsets(unsafe { vld1q_u8(idx16.as_ptr()) });
                    let dst16 = &mut dst_row[xx..xx + 16];
                    let cur = unsafe { vld1q_u8(dst16.as_ptr()) };
                    let out = vsqaddq_u8(cur, off);
                    unsafe { vst1q_u8(dst16.as_mut_ptr(), out) };
                }
                xx += 16;
            } else {
                for _ in 0..4 {
                    let bx = xx >> 2;
                    if row_mask & (1 << bx) == 0 {
                        ccso_add_4x4_8bpc(
                            dst_rows,
                            dst_stride,
                            idx_rows,
                            idx_stride,
                            block_h,
                            offset_map.get_or_insert_with(|| {
                                crate::ccso::ccso_build_offset_map(offset_idxs, offset_lut)
                            }),
                            xx,
                        );
                    }
                    xx += 4;
                }
            }
        }
        while xx < w {
            let bx = xx >> 2;
            if row_mask & (1 << bx) == 0 {
                ccso_add_4x4_8bpc(
                    dst_rows,
                    dst_stride,
                    idx_rows,
                    idx_stride,
                    block_h,
                    offset_map.get_or_insert_with(|| {
                        crate::ccso::ccso_build_offset_map(offset_idxs, offset_lut)
                    }),
                    xx,
                );
            }
            xx += 4;
        }
    }
}

#[cfg(test)]
mod ccso_add_tests {
    struct Rng(u64);

    impl Rng {
        fn r(&mut self, n: u32) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 16) as u32 % n
        }
    }

    /// The NEON add against the scalar one: every LUT index byte, all offset
    /// scales, pixels near both clamps, masked and unmasked spans.
    #[test]
    fn add_8bpc_matches_scalar() {
        let mut rng = Rng(0xcc50_add0_1357);
        for iter in 0..3000 {
            let w = [64usize, 60, 48, 36, 32, 20, 16, 8, 4][rng.r(9) as usize];
            let h = [8usize, 4][rng.r(2) as usize];
            let (ds, is) = (w + rng.r(9) as usize, 64);
            let filter_off: [u8; 64] = core::array::from_fn(|_| rng.r(256) as u8);
            let lut = &crate::tables::CCSO_OFFSET[rng.r(4) as usize];
            let idx: Vec<u8> = (0..is * h).map(|_| rng.r(256) as u8).collect();
            let edge = iter % 3 == 0;
            let src: Vec<u8> = (0..ds * h)
                .map(|_| {
                    if edge {
                        [0, 3, 250, 255][rng.r(4) as usize]
                    } else {
                        rng.r(256) as u8
                    }
                })
                .collect();
            let masked = rng.r(3) == 0;
            let ll: Vec<[u16; 4]> = (0..2)
                .map(|_| [if masked { rng.r(1 << 16) as u16 } else { 0 }, 0, 0, 0])
                .collect();
            let (mut d0, mut d1) = (src.clone(), src.clone());
            crate::ccso::ccso_add_8bpc_scalar(&mut d0, ds, &idx, is, &filter_off, lut, w, h, &ll);
            unsafe {
                super::ccso_add_8bpc_neon(&mut d1, ds, &idx, is, &filter_off, lut, w, h, &ll)
            };
            assert_eq!(d0, d1, "iter {iter} {w}x{h} masked {masked}");
        }
    }
}
