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

use std::sync::Arc;

use crate::env::get_poc_diff;
use crate::error::TealdustError;
use crate::getbits::GetBits;
use crate::headers::*;
use crate::internal::{DecoderContext, RefState, TileGroup};
use crate::intops::{iclip, imax, imin, ulog2};
use crate::warpmv::resolve_divisor_32;

type Result<T> = std::result::Result<T, TealdustError>;

/// Decoder state a frame header is parsed against, besides its sequence header
/// and reference slots.
pub(crate) struct FrameHdrState<'a> {
    pub(crate) mfh: &'a [Option<crate::headers::MfhParams>; crate::headers::MAX_MFH_NUM],
    /// Slots the frame may reference (see `get_ref_frames`).
    pub(crate) allowed_slots: u8,
    pub(crate) tlayer_id: u8,
    pub(crate) mlayer_id: u8,
    pub(crate) xlayer_id: u8,
    /// Film grain models a frame may name; all of them unless in strict mode.
    pub(crate) fgm_mask: u8,
    /// Slots a RAS frame made invalid as references until they are refreshed
    /// (AVM `valid_for_referencing`).
    pub(crate) invalid_refs: &'a mut u8,
}

/// AVM `is_mlayer_transitively_dependent`.
fn mlayer_depends_on(seqhdr: &SequenceHeader, a: u8, b: u8) -> bool {
    if a == b {
        return true;
    }
    if !seqhdr.mlayer_dependency_present {
        return a > b;
    }
    let mut seen = 1u8 << (a & 7);
    let mut todo = seen;
    while todo != 0 {
        let m = todo.trailing_zeros() as usize;
        if m == b as usize {
            return true;
        }
        let deps = seqhdr.mlayer_dependencies[m] & !seen;
        seen |= deps;
        todo = (todo & (todo - 1)) | deps;
    }
    false
}

/// Whether `refhdr` is one of the long-term key frames `hdr` keeps.
fn is_ltr_ref(hdr: &FrameHeader, refhdr: &FrameHeader) -> bool {
    hdr.ref_long_term_ids[..hdr.num_ref_key_frames as usize]
        .iter()
        .any(|&id| id as i32 == refhdr.ltr_id as i32)
}

/// Resolve a reference-bank slot by index, rejecting out-of-range indices.
///
/// `hdr.refidx` entries are read from the bitstream, and on the
/// RAS/open-loop-keyframe path they hold long-term frame ids that can exceed
/// the 8-slot reference bank. The C reference indexes `c->refs` with these
/// directly and relies on a later null check; a memory-safe port must bounds
/// check first. A negative `i8` widens to a huge `usize`, so `get` rejects it.
#[inline]
fn ref_slot(refs: &[RefState; 8], idx: i32) -> Result<&RefState> {
    usize::try_from(idx)
        .ok()
        .and_then(|i| refs.get(i))
        .ok_or(TealdustError::InvalidReferenceFrame)
}

static LAYOUTS: [PixelLayout; 4] = [
    PixelLayout::I420,
    PixelLayout::I400,
    PixelLayout::I444,
    PixelLayout::I422,
];

fn check_trailing_bits(gb: &mut GetBits, strict: bool) -> Result<()> {
    let trailing_one = gb.get_bit();

    if gb.has_error() {
        return Err(TealdustError::InvalidTrailingBits);
    }

    if !strict {
        return Ok(());
    }

    if trailing_one == 0 {
        return Err(TealdustError::InvalidTrailingBits);
    }

    Ok(())
}

#[inline]
fn tile_log2(sz: i32, tgt: i32) -> i32 {
    let mut k = 0;
    while (sz << k) < tgt {
        k += 1;
    }
    k
}

/// AVM read_qm_data: one QM set, either "predefined" or user-defined
/// 8x8 / 8x4 / 4x8 matrices per plane, coded as svlc deltas in default
/// scan order with optional symmetry, transpose and copy-from-plane shortcuts.
fn parse_qm_set(gb: &mut GetBits, num_planes: usize) -> Result<crate::quantizer::QmSet> {
    static SCAN_8X8: [u8; 64] = [
        0, 8, 1, 16, 9, 2, 24, 17, 10, 3, 32, 25, 18, 11, 4, 40, 33, 26, 19, 12, 5, 48, 41, 34, 27,
        20, 13, 6, 56, 49, 42, 35, 28, 21, 14, 7, 57, 50, 43, 36, 29, 22, 15, 58, 51, 44, 37, 30,
        23, 59, 52, 45, 38, 31, 60, 53, 46, 39, 61, 54, 47, 62, 55, 63,
    ];
    static SCAN_8X4: [u8; 32] = [
        0, 8, 1, 16, 9, 2, 24, 17, 10, 3, 25, 18, 11, 4, 26, 19, 12, 5, 27, 20, 13, 6, 28, 21, 14,
        7, 29, 22, 15, 30, 23, 31,
    ];
    static SCAN_4X8: [u8; 32] = [
        0, 4, 1, 8, 5, 2, 12, 9, 6, 3, 16, 13, 10, 7, 20, 17, 14, 11, 24, 21, 18, 15, 28, 25, 22,
        19, 29, 26, 23, 30, 27, 31,
    ];
    let mut set = crate::quantizer::QmSet::default();
    if gb.get_bit() != 0 {
        // qm_is_predefined_flag
        return Ok(set);
    }
    set.user = true;
    for t in 0..3 {
        let (w, h, scan): (usize, usize, &[u8]) = match t {
            0 => (8, 8, &SCAN_8X8),
            1 => (8, 4, &SCAN_8X4),
            _ => (4, 8, &SCAN_4X8),
        };
        for c in 0..num_planes {
            if c > 0 && gb.get_bit() != 0 {
                // copy from the previous plane
                set.m[t * 3 + c] = set.m[t * 3 + c - 1];
                continue;
            }
            let mut symmetric = false;
            if t == 0 {
                symmetric = gb.get_bit() != 0;
            } else if t == 2 && gb.get_bit() != 0 {
                // 4x8 is the transpose of 8x4
                for i in 0..h {
                    for j in 0..w {
                        set.m[t * 3 + c][i * w + j] = set.m[3 + c][j * h + i];
                    }
                }
                continue;
            }
            let mut repeat = false;
            let mut prev: u8 = 32;
            for &pos in scan.iter() {
                let pos = pos as usize;
                if symmetric {
                    let (row, col) = (pos / w, pos % w);
                    if col > row {
                        prev = set.m[t * 3 + c][col * w + row];
                        set.m[t * 3 + c][pos] = prev;
                        continue;
                    }
                }
                if !repeat {
                    let v = gb.get_vlc();
                    if v == u32::MAX {
                        return Err(TealdustError::InvalidObu);
                    }
                    let half = v.div_ceil(2) as i32;
                    let delta = if !v.is_multiple_of(2) { half } else { -half };
                    if !(-128..=127).contains(&delta) {
                        return Err(TealdustError::InvalidObu);
                    }
                    let coef = ((prev as i32 + delta + 256) % 256) as u8;
                    if coef == 0 {
                        repeat = true;
                    } else {
                        prev = coef;
                    }
                }
                set.m[t * 3 + c][pos] = prev;
            }
        }
    }
    Ok(set)
}

fn parse_seg_info(seg: &mut SegmentationDataSet, gb: &mut GetBits, n_seg: usize) {
    let mut m: u16 = 1;
    for n in 0..n_seg {
        if gb.get_bit() != 0 {
            seg.delta_q_mask |= m;
            seg.delta_q[n] = gb.get_sbits(10).clamp(-351, 351) as i16;
        }
        seg.skip_mask |= m * gb.get_bit() as u16;
        seg.globalmv_mask |= m * gb.get_bit() as u16;
        m <<= 1;
    }
}

fn parse_tile_info(
    thdr: &mut TileInfo,
    gb: &mut GetBits,
    sbmul: i32,
    sb128: u8,
    seq_sb128: u8,
    w: i32,
    h: i32,
    level: u8,
    tier: u8,
) -> Result<()> {
    thdr.uniform = gb.get_bit() != 0;

    let sbsz_log2 = 6 + sb128 as i32;
    let sbsz_min1 = (64 << sb128) - 1;
    let sbw = (w + sbsz_min1) >> sbsz_log2;
    let sbh = (h + sbsz_min1) >> sbsz_log2;
    let w_adj = (level >= 18) as i32 + ((level >= 14 && tier != 0) as i32);
    // seq_level_idx 31 (SEQ_LEVEL_MAX) has no tile size limits.
    let max_tile_width_sb = if level == 31 {
        sbw
    } else {
        4096 >> (sbsz_log2 - w_adj)
    };
    let sz_adj = (level >= 14) as i32 + (level >= 18) as i32 + ((level >= 14 && tier != 0) as i32);
    let max_tile_area_sb = if level == 31 {
        sbw * sbh
    } else {
        (4096 * 2304) >> (2 * sbsz_log2 - sz_adj)
    };
    thdr.min_log2_cols = tile_log2(max_tile_width_sb, sbw) as u8;
    thdr.max_log2_cols = tile_log2(1, imin(sbw, MAX_TILE_COLS as i32)) as u8;
    thdr.max_log2_rows = tile_log2(1, imin(sbh, MAX_TILE_ROWS as i32)) as u8;
    let min_log2_tiles = imax(
        tile_log2(max_tile_area_sb, sbw * sbh),
        thdr.min_log2_cols as i32,
    );

    if thdr.uniform {
        thdr.log2_cols = thdr.min_log2_cols;
        while thdr.log2_cols < thdr.max_log2_cols && gb.get_bit() != 0 {
            thdr.log2_cols += 1;
        }
        thdr.cols = calc_uniform_tiles(
            &mut thdr.col_start_sb[..],
            &mut thdr.log2_cols,
            sbmul,
            seq_sb128 as i32,
            w,
            crate::headers::MAX_TILE_COLS,
        )?;

        thdr.min_log2_rows = imax(min_log2_tiles - thdr.log2_cols as i32, 0) as u8;
        thdr.log2_rows = thdr.min_log2_rows;
        while thdr.log2_rows < thdr.max_log2_rows && gb.get_bit() != 0 {
            thdr.log2_rows += 1;
        }
        thdr.rows = calc_uniform_tiles(
            &mut thdr.row_start_sb[..],
            &mut thdr.log2_rows,
            sbmul,
            seq_sb128 as i32,
            h,
            crate::headers::MAX_TILE_ROWS,
        )?;
    } else {
        let mut widest_tile = 0;
        thdr.cols = 0;
        let mut sbx = 0;
        // malformed frame size lets the loop run past the col_start_sb array.
        while sbx < sbw && (thdr.cols as usize) < crate::headers::MAX_TILE_COLS {
            thdr.col_start_sb[thdr.cols as usize] = sbx as u16;
            let max_width = imin(sbw - sbx, max_tile_width_sb);
            let w_tile = if max_width > 1 {
                gb.get_uniform(max_width as u32) as i32 + 1
            } else {
                1
            };
            widest_tile = imax(widest_tile, w_tile);
            sbx += w_tile;
            thdr.cols += 1;
        }
        if sbx < sbw {
            return Err(TealdustError::InvalidTileInfo);
        }
        thdr.log2_cols = tile_log2(1, thdr.cols as i32) as u8;

        let max_tile_area_sb_here = if min_log2_tiles > 0 {
            (sbw * sbh) >> (min_log2_tiles + 1)
        } else {
            sbw * sbh
        };
        let max_tile_height_sb = imax(max_tile_area_sb_here / widest_tile, 1);

        thdr.rows = 0;
        let mut sby = 0;
        while sby < sbh && (thdr.rows as usize) < crate::headers::MAX_TILE_ROWS {
            thdr.row_start_sb[thdr.rows as usize] = sby as u16;
            let max_height = imin(sbh - sby, max_tile_height_sb);
            let h_tile = if max_height > 1 {
                gb.get_uniform(max_height as u32) as i32 + 1
            } else {
                1
            };
            sby += h_tile;
            thdr.rows += 1;
        }
        if sby < sbh {
            return Err(TealdustError::InvalidTileInfo);
        }
        thdr.log2_rows = tile_log2(1, thdr.rows as i32) as u8;
    }
    if thdr.cols == 0 || thdr.rows == 0 {
        return Err(TealdustError::InvalidTileInfo);
    }
    thdr.col_start_sb[thdr.cols as usize] = sbw as u16;
    thdr.row_start_sb[thdr.rows as usize] = sbh as u16;
    Ok(())
}
/// Uniform tile distribution (AVM av2_calculate_tile_cols/rows, dav2d
/// `calc_uniform_tiles`): based on full SBs of the sequence SB size at frame
/// size `sz` (pixels). Rewrites `log2_n` from the resulting count, as AVM does
/// before deriving min_log2_rows.
fn calc_uniform_tiles(
    start_sb: &mut [u16],
    log2_n: &mut u8,
    sbmul: i32,
    seq_sb128: i32,
    sz: i32,
    cap: usize,
) -> Result<u8> {
    let seq_sbsz_log2 = 6 + seq_sb128;
    // size in full SBs (rounded down, +7 for luma 8px units)
    let fsb = imax(1, (sz + 7) >> seq_sbsz_log2);
    // size in extended SBs (rounded up)
    let ssb = 1 + ((sz - 1) >> seq_sbsz_log2);
    let tile_sz = fsb >> *log2_n;
    let mut extra = imax(0, fsb - (tile_sz << *log2_n));
    if tile_sz == 0 {
        extra += ssb - fsb;
    }
    let max_n = (1usize << *log2_n).min(cap);
    let mut n = 0usize;
    let mut sb = 0;
    while sb < ssb && n < max_n {
        start_sb[n] = (sb * sbmul) as u16;
        sb += tile_sz + (extra > 0) as i32;
        n += 1;
        extra -= 1;
    }
    if sb < fsb {
        return Err(TealdustError::InvalidTileInfo);
    }
    *log2_n = tile_log2(1, n as i32) as u8;
    Ok(n as u8)
}

pub fn parse_tile_info_frmhdr(
    hdr: &mut FrameHeader,
    seqhdr: &SequenceHeader,
    gb: &mut GetBits,
) -> Result<()> {
    hdr.sb128 = if hdr.is_inter_or_switch() {
        seqhdr.sb128
    } else {
        if seqhdr.sb128 != 0 { 1 } else { 0 }
    };

    let mut reuse_allowed = false;
    if seqhdr.tiling.present != AdaptiveBoolean::Off {
        let sbsz_min1 = (64i32 << hdr.sb128) - 1;
        let sbsz_log2 = 6 + hdr.sb128 as i32;
        let sbw = (hdr.width + sbsz_min1) >> sbsz_log2;
        let sbh = (hdr.height + sbsz_min1) >> sbsz_log2;
        if !seqhdr.tiling.t.uniform {
            let seq_sbsz_min1 = (64i32 << seqhdr.sb128) - 1;
            let seq_sbsz_log2 = 6 + seqhdr.sb128 as i32;
            let seq_sbw = (seqhdr.max_width + seq_sbsz_min1) >> seq_sbsz_log2;
            let seq_sbh = (seqhdr.max_height + seq_sbsz_min1) >> seq_sbsz_log2;
            reuse_allowed = seq_sbw == sbw && seq_sbh == sbh;
        } else {
            let log2_cols = seqhdr.tiling.t.log2_cols as i32;
            let log2_rows = seqhdr.tiling.t.log2_rows as i32;
            let (cols, rows) = (1i32 << log2_cols, 1i32 << log2_rows);
            let tile_w = (sbw + cols - 1) >> log2_cols;
            let tile_h = (sbh + rows - 1) >> log2_rows;
            reuse_allowed = tile_w * (cols - 1) < sbw && tile_h * (rows - 1) < sbh;
        }
    }

    let sbmul;
    if reuse_allowed
        && (seqhdr.tiling.present == AdaptiveBoolean::On
            || (seqhdr.tiling.present == AdaptiveBoolean::Adaptive && gb.get_bit() != 0))
    {
        hdr.tiling.t = seqhdr.tiling.t.clone();
        sbmul = 1 + (hdr.sb128 != seqhdr.sb128) as i32;
        debug_assert!(sbmul == 1 || (hdr.sb128 == 1 && seqhdr.sb128 == 2 && hdr.is_key_or_intra()));
        if hdr.tiling.t.uniform {
            // Only the tile count is reused; the distribution follows the
            // (possibly scaled) frame size (dav2d cc696eaa92, AVM
            // tile_common.c).
            let sbsz_min1 = (64i32 << hdr.sb128) - 1;
            let sbsz_log2 = 6 + hdr.sb128 as i32;
            let sbw = (hdr.width + sbsz_min1) >> sbsz_log2;
            let sbh = (hdr.height + sbsz_min1) >> sbsz_log2;
            let t = &mut hdr.tiling.t;
            t.cols = calc_uniform_tiles(
                &mut t.col_start_sb[..],
                &mut t.log2_cols,
                sbmul,
                seqhdr.sb128 as i32,
                hdr.width,
                crate::headers::MAX_TILE_COLS,
            )?;
            t.rows = calc_uniform_tiles(
                &mut t.row_start_sb[..],
                &mut t.log2_rows,
                sbmul,
                seqhdr.sb128 as i32,
                hdr.height,
                crate::headers::MAX_TILE_ROWS,
            )?;
            t.col_start_sb[t.cols as usize] = sbw as u16;
            t.row_start_sb[t.rows as usize] = sbh as u16;
        }
        // Non-uniform positions are reused as they are: reuse needs the same
        // number of superblocks, each counted in its own superblock size
        // (dav2d 414e128a, AVM reconstruct_tile_info_max_tile).
    } else {
        sbmul = if seqhdr.sb128 == 2 && hdr.is_key_or_intra() {
            2
        } else {
            1
        };
        parse_tile_info(
            &mut hdr.tiling.t,
            gb,
            sbmul,
            hdr.sb128,
            seqhdr.sb128,
            hdr.width,
            hdr.height,
            seqhdr.level,
            seqhdr.tier,
        )?;
    }

    if sbmul == 2 {
        hdr.tiling.t.row_start_sb[hdr.tiling.t.rows as usize] = ((hdr.height + 127) >> 7) as u16;
        hdr.tiling.t.col_start_sb[hdr.tiling.t.cols as usize] = ((hdr.width + 127) >> 7) as u16;
    }
    Ok(())
}

pub fn parse_film_grain_data(gb: &mut GetBits, layout: PixelLayout) -> Result<FilmGrainData> {
    let mut fgd = FilmGrainData::default();

    let mut num_pl = 1;
    if layout != PixelLayout::I400 {
        fgd.chroma_scaling_from_luma = gb.get_bit() != 0;
        if !fgd.chroma_scaling_from_luma {
            num_pl = 3;
        }
    }

    for pl in 0..num_pl {
        fgd.num_points[pl] = gb.get_bits(4) as i32;
        if fgd.num_points[pl] > 14 {
            return Err(TealdustError::InvalidFilmGrainData);
        }
        if fgd.num_points[pl] == 0 {
            continue;
        }
        let index_bits = 1 + gb.get_bits(3) as i32;
        let scaling_bits = 5 + gb.get_bits(2) as i32;
        let mut base = 0u32;
        for i in 0..fgd.num_points[pl] as usize {
            base += gb.get_bits(index_bits);
            if base > 255 {
                return Err(TealdustError::InvalidFilmGrainData);
            }
            fgd.points[pl][i][0] = base as u8;
            fgd.points[pl][i][1] = gb.get_bits(scaling_bits) as u8;
        }
    }

    if layout == PixelLayout::I420 && (fgd.num_points[1] != 0) != (fgd.num_points[2] != 0) {
        return Err(TealdustError::InvalidFilmGrainData);
    }

    fgd.scaling_shift = gb.get_bits(2) as i32 + 8;
    fgd.ar_coeff_lag = gb.get_bits(2) as i32;
    let num_pos = 2 * fgd.ar_coeff_lag * (fgd.ar_coeff_lag + 1);
    for pl in 0..3 {
        if fgd.num_points[pl] == 0 && (pl == 0 || !fgd.chroma_scaling_from_luma) {
            continue;
        }
        let num_pl_pos = num_pos + (pl != 0 && fgd.num_points[0] != 0) as i32;
        let coef_bits = 5 + gb.get_bits(2) as i32;
        let half = 1 << (coef_bits - 1);
        for i in 0..num_pl_pos as usize {
            fgd.ar_coeffs[pl][i] = (gb.get_bits(coef_bits) as i32 - half) as i8;
        }
    }
    fgd.ar_coeff_shift = gb.get_bits(2) as u64 + 6;
    fgd.grain_scale_shift = gb.get_bits(2) as i32;
    for pl in 0..2 {
        if fgd.num_points[1 + pl] == 0 {
            continue;
        }
        fgd.uv_mult[pl] = gb.get_bits(8) as i32 - 128;
        fgd.uv_luma_mult[pl] = gb.get_bits(8) as i32 - 128;
        fgd.uv_offset[pl] = gb.get_bits(9) as i32 - 256;
    }
    fgd.overlap_flag = gb.get_bit() != 0;
    fgd.clip_to_restricted_range = gb.get_bit() != 0;
    if fgd.clip_to_restricted_range {
        fgd.mc_identity = gb.get_bit() != 0;
    }
    fgd.block_size = gb.get_bit() as i32;

    if gb.has_error() {
        return Err(TealdustError::InvalidFilmGrainData);
    }

    Ok(fgd)
}

pub fn rescale_matrix(dm: &mut [i32; 6], sm: &[i32; 6], in_dist: i32, out_dist: i32) {
    let mut shift = 0i32;
    let mut inv = resolve_divisor_32(in_dist.unsigned_abs(), &mut shift);
    if inv >= 512 {
        inv >>= 1;
        shift -= 1;
    }
    if in_dist < 0 {
        inv = -inv;
    }
    let rnd = (1 << shift) >> 1;
    for n in 0..2 {
        let r = iclip(sm[n], -0x400000, 0x400000) * inv;
        let t = ((r + rnd - (r < 0) as i32) >> shift) * out_dist;
        let d = (t + 0x1000 - (t < 0) as i32) & !0x1fff;
        dm[n] = iclip(d, -0x7ffe000, 0x7ffe000);
    }
    for n in 2..6 {
        let b = 0x10000 * (((n as u32).wrapping_sub(3)) > 1) as i32;
        let r = (sm[n] - b) * inv;
        let t = ((r + rnd - (r < 0) as i32) >> shift) * out_dist;
        let d = (t + 32 - (t < 0) as i32) & !63;
        dm[n] = b + iclip(d, -0x7fc0, 0x7fc0);
    }
}

pub fn parse_seq_hdr(gb: &mut GetBits, strict: bool) -> Result<SequenceHeader> {
    let mut hdr = SequenceHeader::default();

    let id = gb.get_vlc();
    if id >= 16 {
        return Err(TealdustError::InvalidSequenceHeader);
    }
    hdr.id = id as u8;
    hdr.profile = gb.get_bits(5) as u8;
    // AV2 defines profiles 0–8; the original check (> 2) matches AV1 which only
    // has profiles 0-2. Relax to 8 so real AV2 encoders (e.g. profile 4) pass.
    if hdr.profile > 8 && hdr.profile != 31 {
        return Err(TealdustError::InvalidSequenceHeader);
    }
    hdr.reduced_still_picture_header = gb.get_bit() != 0;
    hdr.level = gb.get_bits(5) as u8;
    if hdr.level >= 4 && !hdr.reduced_still_picture_header {
        hdr.tier = gb.get_bit() as u8;
    }

    let layout_idx = gb.get_vlc();
    if layout_idx > 3 {
        return Err(TealdustError::InvalidSequenceHeader);
    }
    hdr.layout = LAYOUTS[layout_idx as usize];
    match hdr.layout {
        PixelLayout::I420 | PixelLayout::I400 => {
            hdr.ss_hor = 1;
            hdr.ss_ver = 1;
        }
        PixelLayout::I422 => {
            hdr.ss_hor = 1;
            hdr.ss_ver = 0;
        }
        _ => {}
    }

    let bitdepth_idx = gb.get_vlc();
    if bitdepth_idx > 2 {
        return Err(TealdustError::InvalidSequenceHeader);
    }
    hdr.hbd = bitdepth_idx as u8;
    if hdr.hbd < 2 {
        hdr.hbd ^= 1;
    }

    hdr.max_mlayer_cnt = 1;
    if hdr.reduced_still_picture_header {
        hdr.still_picture = true;
        hdr.monotonic = true;
    } else {
        hdr.lcr_id = gb.get_bits(3) as u8;
        hdr.still_picture = gb.get_bit() != 0;
        hdr.max_tlayer_id = gb.get_bits(2) as u8;
        hdr.max_mlayer_id = gb.get_bits(3) as u8;
        hdr.max_mlayer_cnt = 1;
        if hdr.max_mlayer_id > 0 {
            // `avm_ceil_log2(max_mlayer_id + 1)` == `ulog2(max_mlayer_id) + 1`.
            let n = 32 - (hdr.max_mlayer_id as u32).leading_zeros();
            let cnt = gb.get_bits(n as i32) + 1;
            if cnt > hdr.max_mlayer_id as u32 + 1 {
                return Err(TealdustError::InvalidSequenceHeader);
            }
            hdr.max_mlayer_cnt = cnt as u8;
        }
        hdr.monotonic = gb.get_bit() != 0;
    }

    hdr.width_n_bits = gb.get_bits(4) as u8 + 1;
    hdr.height_n_bits = gb.get_bits(4) as u8 + 1;
    hdr.max_width = gb.get_bits(hdr.width_n_bits as i32) as i32 + 1;
    hdr.max_height = gb.get_bits(hdr.height_n_bits as i32) as i32 + 1;

    hdr.crop.enabled = gb.get_bit() != 0;
    if hdr.crop.enabled {
        hdr.crop.left = gb.get_vlc();
        hdr.crop.right = gb.get_vlc();
        hdr.crop.top = gb.get_vlc();
        hdr.crop.bottom = gb.get_vlc();
    }

    if !hdr.reduced_still_picture_header {
        if gb.get_bit() != 0 {
            // max_display_model_info_present
            let _max_initial_display_delay = gb.get_bits(4);
        }
        // AVM obu.c: num_units_in_decoding_tick, then an optional
        // seq_max_decoder_model block (buffer delays + low-delay mode).
        hdr.decoder_model_info_present = gb.get_bit() != 0;
        if hdr.decoder_model_info_present {
            hdr.num_units_in_decoding_tick = gb.get_bits(32);
            hdr.max_decoder_model_present = gb.get_bit() != 0;
            if hdr.max_decoder_model_present {
                hdr.max_decoder_buffer_delay = gb.get_vlc();
                hdr.max_encoder_buffer_delay = gb.get_vlc();
                hdr.max_low_delay_mode = gb.get_bit() != 0;
            }
        }
    }

    // By default each layer can reference itself and all lower layers.
    for m in 0..=hdr.max_mlayer_id as usize {
        hdr.mlayer_dependencies[m] = ((2u32 << m) - 1) as u8;
        for t in 0..=hdr.max_tlayer_id as usize {
            hdr.tlayer_dependencies[m][t] = ((2u32 << t) - 1) as u8;
        }
    }
    // mlayer dependencies come first, then the (per-mlayer) tlayer ones; each
    // map row has `layer + 1` bits, MSB = the layer itself.
    if hdr.max_mlayer_id > 0 {
        hdr.mlayer_dependency_present = gb.get_bit() != 0;
        if hdr.mlayer_dependency_present {
            for m in 1..=hdr.max_mlayer_id as usize {
                hdr.mlayer_dependencies[m] = gb.get_bits(m as i32 + 1) as u8;
            }
        }
    }
    if hdr.max_tlayer_id > 0 {
        hdr.tlayer_dependency_present = gb.get_bit() != 0;
        if hdr.tlayer_dependency_present {
            if hdr.max_mlayer_id > 0 {
                hdr.multi_tlayer_dependency_map_present = gb.get_bit() != 0;
            }
            for m in 0..=hdr.max_mlayer_id as usize {
                for t in 1..=hdr.max_tlayer_id as usize {
                    hdr.tlayer_dependencies[m][t] =
                        if m > 0 && !hdr.multi_tlayer_dependency_map_present {
                            hdr.tlayer_dependencies[0][t]
                        } else {
                            gb.get_bits(t as i32 + 1) as u8
                        };
                }
            }
        }
    }

    hdr.sb128 = if gb.get_bit() != 0 {
        2
    } else {
        gb.get_bit() as u8
    };

    if hdr.layout != PixelLayout::I400 {
        hdr.sdp = gb.get_bit() != 0;
        if hdr.sdp && !hdr.reduced_still_picture_header {
            hdr.ext_sdp = gb.get_bit() != 0;
        }
    }
    hdr.ext_partitions = gb.get_bit() != 0;
    if hdr.ext_partitions {
        hdr.uneven_4way_partitions = gb.get_bit() != 0;
    }
    hdr.max_pb_aspect_ratio_log2 = if gb.get_bit() != 0 {
        1 + gb.get_bit() as u8
    } else {
        3
    };

    hdr.segmentation.ext = gb.get_bit() != 0;
    hdr.segmentation.info_present = gb.get_bit() != 0;
    if hdr.segmentation.info_present {
        hdr.segmentation.adaptive = gb.get_bit() != 0;
        parse_seg_info(
            &mut hdr.segmentation.d,
            gb,
            8 << (hdr.segmentation.ext as usize),
        );
    }

    hdr.intra_dip = gb.get_bit() != 0;
    hdr.intra_edge_filter = gb.get_bit() != 0;
    hdr.mrls = gb.get_bit() != 0;
    hdr.cfl = gb.get_bit() != 0;
    if hdr.layout != PixelLayout::I400 {
        hdr.cfl_ds_filter_index = gb.get_bits(2) as u8;
        // index 3 is reserved; AVM treats it as 0
        if hdr.cfl_ds_filter_index == 3 {
            hdr.cfl_ds_filter_index = 0;
        }
    }
    hdr.mhccp = gb.get_bit() != 0;
    hdr.ibp = gb.get_bit() != 0;

    if hdr.reduced_still_picture_header {
        hdr.motion_modes = 1;
    } else {
        hdr.motion_modes = 1; // MM_TRANSLATION = bit 0
        for shift in [1, 2, 3, 4] {
            hdr.motion_modes |= (gb.get_bit() as u8) << shift;
        }
        if hdr.motion_modes & !1 != 0 {
            hdr.frame_motion_modes_present = gb.get_bit() != 0;
        }
        if hdr.motion_modes & (1 << 3) != 0 {
            // MM_WARP_DELTA
            hdr.six_param_warp_delta = gb.get_bit() != 0;
        }
        hdr.masked_compound = gb.get_bit() != 0;
        hdr.ref_frame_mvs = gb.get_bit() != 0;
        if hdr.ref_frame_mvs {
            hdr.reduced_ref_frame_mvs_mode = gb.get_bit() as u8;
        }
        hdr.order_hint_n_bits = gb.get_bits(4) as u8 + 1;
    }

    hdr.refmv_bank = gb.get_bit() != 0;
    // 0 = off, 2 = always (threshold 2), 1 = constraint (threshold 4).
    hdr.drl_reorder = if gb.get_bit() != 0 {
        0
    } else {
        2 - gb.get_bit() as u8
    };

    if hdr.reduced_still_picture_header {
        hdr.ref_frames = 2;
        hdr.def_max_drl_bits = 1;
    } else {
        hdr.explicit_ref_frame_map = gb.get_bit() != 0;
        hdr.ref_frames = if gb.get_bit() != 0 {
            gb.get_bits(4) as u8 + 1
        } else {
            8
        };
        if hdr.ref_frames > 8 {
            return Err(TealdustError::InvalidSequenceHeader);
        }
        hdr.ref_frames_log2 = if hdr.ref_frames <= 2 {
            hdr.ref_frames - 1
        } else {
            1 + ulog2(hdr.ref_frames as u32 - 1) as u8
        };
        hdr.number_of_bits_for_lt_frame_id = gb.get_bits(3) as u8;
        hdr.def_max_drl_bits = gb.get_uniform(5) as u8 + 1;
        hdr.allow_frame_max_drl_bits = gb.get_bit() != 0;
    }
    hdr.def_max_bvp_drl_bits = gb.get_uniform(3) as u8 + 1;
    hdr.allow_max_bvp_drl_bits = gb.get_bit() != 0;
    if !hdr.reduced_still_picture_header {
        hdr.num_same_ref_comp = gb.get_bits(2) as u8;
    }

    if !hdr.reduced_still_picture_header {
        hdr.tip_mode = if gb.get_bit() != 0 {
            1 + gb.get_bit() as u8
        } else {
            0
        };
        hdr.tip = hdr.tip_mode != 0;
        if hdr.tip {
            hdr.tip_hole_fill = gb.get_bit() != 0;
        }
        hdr.mv_traj = gb.get_bit() != 0;
    }
    hdr.bawp = gb.get_bit() != 0;
    if !hdr.reduced_still_picture_header {
        hdr.cwp = gb.get_bit() != 0;
        hdr.imp_msk_bld = gb.get_bit() != 0;
        hdr.db_sub_pu = gb.get_bit() != 0;
        // only for enable_tip == 1 (TIP frames can be output)
        if hdr.tip_mode == 1 && hdr.db_sub_pu {
            hdr.tip_explicit_qp = gb.get_bit() != 0;
        }
    }

    if !hdr.reduced_still_picture_header {
        hdr.opfl_refine = gb.get_bits(2) as u8;
        hdr.refine_mv = gb.get_bit() != 0;
        if hdr.tip && (hdr.opfl_refine != 0 || hdr.refine_mv) {
            hdr.tip_refine_mv = gb.get_bit() != 0;
        }
        hdr.bru = gb.get_bit() != 0;
        hdr.adaptive_mvd = gb.get_bit() != 0;
        hdr.mvd_sign_derive = gb.get_bit() != 0;
        hdr.flex_mvres = gb.get_bit() != 0;
        hdr.global_motion = gb.get_bit() != 0;
        hdr.short_refresh_frame_flags = gb.get_bit() != 0;
    }

    if hdr.reduced_still_picture_header {
        hdr.screen_content_tools = AdaptiveBoolean::Adaptive;
        hdr.force_integer_mv = AdaptiveBoolean::Adaptive;
    } else {
        hdr.screen_content_tools = if gb.get_bit() != 0 {
            AdaptiveBoolean::Adaptive
        } else {
            if gb.get_bit() != 0 {
                AdaptiveBoolean::On
            } else {
                AdaptiveBoolean::Off
            }
        };
        hdr.force_integer_mv = if hdr.screen_content_tools != AdaptiveBoolean::Off {
            if gb.get_bit() != 0 {
                AdaptiveBoolean::Adaptive
            } else {
                if gb.get_bit() != 0 {
                    AdaptiveBoolean::On
                } else {
                    AdaptiveBoolean::Off
                }
            }
        } else {
            AdaptiveBoolean::Adaptive
        };
    }

    hdr.fsc = gb.get_bit() != 0;
    hdr.idtx_intra = hdr.fsc || gb.get_bit() != 0;
    hdr.ist[0] = gb.get_bit() != 0;
    hdr.ist[1] = gb.get_bit() != 0;
    if hdr.layout != PixelLayout::I400 {
        hdr.chroma_dctonly = gb.get_bit() != 0;
    }
    if !hdr.reduced_still_picture_header {
        hdr.inter_ddt = gb.get_bit() != 0;
    }
    hdr.reduced_tx_part_set = gb.get_bit() != 0;
    if hdr.layout != PixelLayout::I400 {
        hdr.cctx = gb.get_bit() != 0;
    }

    let tcq_bit = gb.get_bit();
    hdr.tcq = if tcq_bit != 0 {
        if !hdr.reduced_still_picture_header && gb.get_bit() != 0 {
            AdaptiveBoolean::Adaptive
        } else {
            AdaptiveBoolean::On
        }
    } else {
        AdaptiveBoolean::Off
    };
    if hdr.tcq != AdaptiveBoolean::On {
        hdr.parity_hiding = gb.get_bit() != 0;
    }

    hdr.avg_cdf = hdr.reduced_still_picture_header || gb.get_bit() != 0;
    if hdr.avg_cdf {
        hdr.avg_cdf_type = if hdr.reduced_still_picture_header || gb.get_bit() != 0 {
            1
        } else {
            0
        };
    }

    if hdr.layout != PixelLayout::I400 {
        hdr.separate_uv_delta_q = gb.get_bit() != 0;
    }
    hdr.equal_ac_dc_q = gb.get_bit() != 0;
    if !hdr.equal_ac_dc_q {
        hdr.base_ydc_dq = gb.get_bits(5) as i8 - 23;
        hdr.ydc_dq_enabled = gb.get_bit() != 0;
    }
    if hdr.layout != PixelLayout::I400 {
        if !hdr.equal_ac_dc_q {
            hdr.base_uvdc_dq = (gb.get_bits(5) as i32 - 23) as i8;
            hdr.uvdc_dq_enabled = gb.get_bit() != 0;
        }
        hdr.base_uvac_dq = (gb.get_bits(5) as i32 - 23) as i8;
        hdr.uvac_dq_enabled = gb.get_bit() != 0;
        if hdr.equal_ac_dc_q {
            hdr.base_uvdc_dq = hdr.base_uvac_dq;
        }
    }

    hdr.disable_loopfilters_across_tiles = gb.get_bit() != 0;
    hdr.cdef = gb.get_bit() != 0;
    hdr.gdf = gb.get_bit() != 0;
    if hdr.gdf && hdr.sb128 == 0 {
        hdr.gdf_unit_matches_sbsz = gb.get_bit() != 0;
    }
    hdr.restoration = gb.get_bit() != 0;
    if hdr.restoration {
        let no_pc_wiener = gb.get_bit() as u8;
        let no_ns_wiener_y = gb.get_bit() as u8;
        hdr.rst_disable_mask[0] = (no_ns_wiener_y << 1) | no_pc_wiener;
        if gb.get_bit() != 0 {
            hdr.rst_disable_mask[1] = (gb.get_bit() as u8) << 1 | 1;
        } else {
            hdr.rst_disable_mask[1] = hdr.rst_disable_mask[0] | 1;
        }
    }
    hdr.ccso = gb.get_bit() != 0;
    if hdr.ccso {
        hdr.ccso_unit_matches_sbsz = gb.get_bit() != 0;
    }
    hdr.cdef_on_skiptx = if hdr.reduced_still_picture_header {
        AdaptiveBoolean::Adaptive
    } else if gb.get_bit() != 0 {
        AdaptiveBoolean::On
    } else if gb.get_bit() != 0 {
        AdaptiveBoolean::Off
    } else {
        AdaptiveBoolean::Adaptive
    };
    hdr.df_par_bits = 2 + gb.get_bits(2) as u8;

    let tiling_present = gb.get_bit();
    if tiling_present != 0 {
        let tiling_type = gb.get_bit();
        hdr.tiling.present = if tiling_type != 0 {
            AdaptiveBoolean::Adaptive
        } else {
            AdaptiveBoolean::On
        };
        parse_tile_info(
            &mut hdr.tiling.t,
            gb,
            1,
            hdr.sb128,
            hdr.sb128,
            hdr.max_width,
            hdr.max_height,
            hdr.level,
            hdr.tier,
        )?;
    }

    hdr.film_grain_present = gb.get_bit() != 0;

    if gb.has_error() {
        return Err(TealdustError::InvalidSequenceHeader);
    }

    if !strict {
        return Ok(hdr);
    }

    // extension handling — skip for non-strict mode
    if gb.get_bit() != 0 && !gb.skip_extension() {
        return Err(TealdustError::InvalidSequenceHeader);
    }

    check_trailing_bits(gb, strict)?;
    Ok(hdr)
}

pub(crate) fn parse_frame_hdr(
    seqhdr: &SequenceHeader,
    refs: &[RefState; 8],
    st: FrameHdrState,
    obu_type: ObuType,
    gb: &mut GetBits,
) -> Result<FrameHeader> {
    use crate::levels::MotionMode;
    use crate::tables::{
        CCSO_QUANT_SZ, DEFAULT_WM_PARAMS, NS_WIENER_COEF_RANGE_UV, NS_WIENER_COEF_RANGE_Y,
        SUBSET_MASKS_UV, SUBSET_MASKS_Y, WIENER_NS_FILTERS,
    };

    let FrameHdrState {
        mfh,
        allowed_slots,
        fgm_mask,
        invalid_refs,
        ..
    } = st;

    if seqhdr.reduced_still_picture_header && obu_type != ObuType::ClosedLoopKf {
        return Err(TealdustError::InvalidFrameHeader);
    }

    // The layer ids come first: they select the usable references.
    let mut hdr = FrameHeader {
        tlayer_id: st.tlayer_id,
        mlayer_id: st.mlayer_id,
        xlayer_id: st.xlayer_id,
        ..Default::default()
    };
    // TIP-output frames keep these; later frames may predict from them.
    hdr.gmv.m = [DEFAULT_WM_PARAMS; 7];

    // AVM setup_multiframe_header_id / setup_sequence_header_id: bridge
    // frames carry no mfh_id; the sequence header id is coded only with
    // mfh_id 0, otherwise it comes from the multi-frame header.
    let mfh_id = if obu_type == ObuType::Bridge {
        0
    } else {
        gb.get_vlc() as usize
    };
    if mfh_id >= crate::headers::MAX_MFH_NUM {
        return Err(TealdustError::InvalidFrameHeader);
    }
    hdr.id = mfh_id as u8;
    if mfh_id == 0 {
        let _seqhdr_idx = gb.get_vlc() as u8;
    } else {
        hdr.mfh = Some(mfh[mfh_id].ok_or(TealdustError::InvalidFrameHeader)?);
    }
    // _seqhdr_idx identifies which buffered sequence header this frame references.
    // A strict check against seqhdr.id breaks real-world encoders that encode a
    // non-zero sequence-header ID but always emit 0 in frame headers (common in
    // AVIF still-image encoders).  Since the decoder keeps exactly one active
    // sequence header in c.seq_hdr, the reference is unambiguous regardless of
    // the numeric ID values, so we skip the equality assertion.

    hdr.show_existing_frame = matches!(obu_type, ObuType::Sef | ObuType::LeadingSef) as u8;
    if hdr.show_existing_frame != 0 {
        hdr.existing_frame_idx = gb.get_bits(seqhdr.ref_frames_log2 as i32) as i8;
        if hdr.existing_frame_idx as u8 >= seqhdr.ref_frames {
            return Err(TealdustError::InvalidFrameHeader);
        }
        // AVM read_show_existing_frame: derive_sef_order_hint, else the SEF's
        // own order hint, then setup_film_grain (an SEF is output
        // immediately, so its grain parameters are always coded).
        hdr.sef_derive_order_hint = gb.get_bit() as u8;
        if hdr.sef_derive_order_hint == 0 {
            hdr.frame_offset = gb.get_bits(seqhdr.order_hint_n_bits as i32) as u8;
        }
        if seqhdr.film_grain_present {
            hdr.film_grain.present =
                (seqhdr.reduced_still_picture_header || gb.get_bit() != 0) as u8;
            if hdr.film_grain.present != 0 {
                hdr.film_grain.id = gb.get_bits(3) as u8;
                hdr.film_grain.seed = gb.get_bits(16);
                if fgm_mask & (1 << hdr.film_grain.id) == 0 {
                    return Err(TealdustError::InvalidFrameHeader);
                }
            }
        }
        return Ok(hdr);
    }

    if seqhdr.reduced_still_picture_header {
        hdr.frame_type = FrameType::Key;
        hdr.show_immediate = 1;
    } else {
        match obu_type {
            ObuType::ClosedLoopKf | ObuType::OpenLoopKf => {
                hdr.frame_type = FrameType::Key;
                hdr.closed_loop_key = (obu_type == ObuType::ClosedLoopKf) as u8;
            }
            ObuType::Ras | ObuType::Switch => {
                hdr.frame_type = FrameType::Switch;
                hdr.restricted_prediction_switch = gb.get_bit() as u8;
            }
            ObuType::LeadingTip | ObuType::Tip | ObuType::Bridge => {
                hdr.frame_type = FrameType::Inter;
            }
            _ => {
                if gb.get_bit() == 0 {
                    hdr.frame_type = FrameType::Intra;
                } else {
                    hdr.frame_type = FrameType::Inter;
                }
            }
        }
        hdr.ltr_id = -1;
        let lt_bits = seqhdr.number_of_bits_for_lt_frame_id as i32;
        if hdr.frame_type == FrameType::Key && lt_bits > 0 {
            hdr.ltr_id = gb.get_bits(lt_bits) as i8 - 1;
        }
        // Not `else`: an open-loop key frame carries both its own long-term id
        // and the list of key frames it keeps (AVM decodeframe.c).
        if (obu_type == ObuType::Ras || obu_type == ObuType::OpenLoopKf) && lt_bits > 0 {
            hdr.num_ref_key_frames = gb.get_bits(3) as u8;
            for n in 0..hdr.num_ref_key_frames as usize {
                hdr.ref_long_term_ids[n] = gb.get_bits(lt_bits) as u8;
                // AVM check_long_term_ids_exist
                let id = hdr.ref_long_term_ids[n] as i32;
                if !refs[..seqhdr.ref_frames as usize]
                    .iter()
                    .filter_map(|r| r.p.frame_hdr.as_ref())
                    .any(|h| h.ltr_id as i32 == id)
                {
                    return Err(TealdustError::InvalidReferenceFrame);
                }
            }
        }
        if obu_type != ObuType::Bridge {
            if obu_type != ObuType::OpenLoopKf {
                hdr.show_immediate = gb.get_bit() as u8;
            }
            if hdr.show_immediate == 0 && !seqhdr.monotonic {
                hdr.show_implicit = gb.get_bit() as u8;
            }
        }
    }

    hdr.primary_ref_frame = PRIMARY_REF_NONE;
    if !seqhdr.reduced_still_picture_header {
        hdr.frame_size_override = if hdr.frame_type == FrameType::Switch {
            1
        } else {
            gb.get_bit() as u8
        };
        hdr.frame_offset = gb.get_bits(seqhdr.order_hint_n_bits as i32) as u8;
        if hdr.frame_type == FrameType::Inter && obu_type != ObuType::Bridge {
            hdr.primary_ref_signaled = gb.get_bit() as u8;
            if obu_type != ObuType::LeadingTip && obu_type != ObuType::Tip {
                hdr.cross_frame_context = gb.get_bit() as u8;
            }
            if hdr.primary_ref_signaled != 0 {
                hdr.primary_ref_frame = gb.get_bits(3) as u8;
            }
        }
    }

    // refresh_frame_flags (AVM read_uncompressed_header)
    let all_slots = ((1u32 << seqhdr.ref_frames) - 1) as u8;
    if obu_type == ObuType::ClosedLoopKf || obu_type == ObuType::OpenLoopKf {
        if obu_type == ObuType::ClosedLoopKf && seqhdr.max_mlayer_id == 0 {
            hdr.refresh_frame_flags = all_slots;
        } else if seqhdr.short_refresh_frame_flags {
            let refresh_idx = gb.get_bits(seqhdr.ref_frames_log2 as i32);
            if refresh_idx >= seqhdr.ref_frames as u32 {
                return Err(TealdustError::InvalidFrameHeader);
            }
            hdr.refresh_frame_flags = 1 << refresh_idx;
        } else {
            hdr.refresh_frame_flags = gb.get_bits(seqhdr.ref_frames as i32) as u8;
        }
    } else if obu_type == ObuType::Ras && seqhdr.max_mlayer_id == 0 {
        // Derived: refresh every slot except the long-term key frames kept.
        let mut flags = all_slots;
        for (i, r) in refs.iter().enumerate().take(seqhdr.ref_frames as usize) {
            let Some(rh) = r.p.frame_hdr.as_ref() else {
                continue;
            };
            if is_ltr_ref(&hdr, rh) {
                flags &= !(1u8 << i);
            }
        }
        hdr.refresh_frame_flags = flags;
    } else if hdr.frame_type != FrameType::Switch && seqhdr.short_refresh_frame_flags {
        let refresh = gb.get_bit() != 0;
        if refresh {
            let refresh_idx = gb.get_bits(seqhdr.ref_frames_log2 as i32);
            if refresh_idx >= seqhdr.ref_frames as u32 {
                return Err(TealdustError::InvalidFrameHeader);
            }
            hdr.refresh_frame_flags = 1 << refresh_idx;
        }
    } else {
        hdr.refresh_frame_flags = gb.get_bits(seqhdr.ref_frames as i32) as u8;
    }

    if obu_type == ObuType::Ras {
        // AVM mark_reference_frames_with_long_term_ids
        for (i, r) in refs.iter().enumerate().take(seqhdr.ref_frames as usize) {
            let rh = r.p.frame_hdr.as_deref();
            if rh.is_some_and(|h| !mlayer_depends_on(seqhdr, h.mlayer_id, hdr.mlayer_id)) {
                continue;
            }
            if rh.is_some_and(|h| is_ltr_ref(&hdr, h)) {
                *invalid_refs &= !(1 << i);
            } else {
                *invalid_refs |= 1 << i;
            }
        }
    }

    let mut tip_output_frame = false;

    // Per-frame explicit_ref_frame_map: always on for S-frames, never for
    // bridge frames, otherwise signalled when the sequence enables it.
    let explicit_ref_frame_map = hdr.is_inter_or_switch()
        && obu_type != ObuType::Bridge
        && (hdr.frame_type == FrameType::Switch
            || (seqhdr.explicit_ref_frame_map && gb.get_bit() != 0));
    if hdr.is_inter_or_switch() {
        if explicit_ref_frame_map {
            hdr.n_ref_frames = gb.get_bits(3) as u8;
            if hdr.n_ref_frames as i32 > imin(7, seqhdr.ref_frames as i32) {
                return Err(TealdustError::InvalidFrameHeader);
            }
            if hdr.n_ref_frames == 0 || hdr.n_ref_frames as usize > REFS_PER_FRAME {
                return Err(TealdustError::InvalidFrameHeader);
            }
            for n in 0..hdr.n_ref_frames as usize {
                hdr.refidx[n] = gb.get_bits(seqhdr.ref_frames_log2 as i32) as i8;
                if hdr.refidx[n] as u8 >= seqhdr.ref_frames {
                    return Err(TealdustError::InvalidFrameHeader);
                }
            }
        } else {
            hdr.n_ref_frames = get_ref_frames(&mut hdr, seqhdr, refs, false, allowed_slots) as u8;
            if hdr.n_ref_frames == 0 {
                return Err(TealdustError::InvalidFrameHeader);
            }
        }
        let poc = hdr.frame_offset as i32;
        if hdr.primary_ref_frame != PRIMARY_REF_NONE && hdr.primary_ref_frame >= hdr.n_ref_frames {
            return Err(TealdustError::InvalidFrameHeader);
        }

        for n in 0..hdr.n_ref_frames as usize {
            let refhdr = ref_slot(refs, hdr.refidx[n] as i32)?
                .p
                .frame_hdr
                .as_ref()
                .ok_or(TealdustError::InvalidFrameHeader)?;
            let pocdiff = get_poc_diff(
                seqhdr.order_hint_n_bits as i32,
                poc,
                refhdr.frame_offset as i32,
            );
            hdr.has_future_refs |= (pocdiff < 0) as u8;
            hdr.has_past_refs |= (pocdiff > 0) as u8;
        }
        hdr.has_bothside_refs = (hdr.has_future_refs != 0 && hdr.has_past_refs != 0) as u8;
    }

    read_frame_size(&mut hdr, seqhdr, refs, gb)?;

    if hdr.is_inter_or_switch() {
        if hdr.frame_type == FrameType::Inter && !explicit_ref_frame_map {
            hdr.n_ref_frames = get_ref_frames(&mut hdr, seqhdr, refs, true, allowed_slots) as u8;
            if hdr.n_ref_frames == 0 {
                return Err(TealdustError::InvalidFrameHeader);
            }
        }

        if hdr.refidx[..hdr.n_ref_frames as usize]
            .iter()
            .any(|&r| *invalid_refs & (1 << r) != 0)
        {
            return Err(TealdustError::InvalidReferenceFrame);
        }

        // base_resolution_update (AV2 §5.9.6): not parsed by the reference decoder

        if seqhdr.ref_frame_mvs && hdr.frame_type == FrameType::Inter {
            hdr.use_ref_frame_mvs = gb.get_bit() as u8;
        }
        hdr.tmvp_sample_step = 1
            + (hdr.use_ref_frame_mvs != 0
                && hdr.n_ref_frames > 1
                && seqhdr.sb128 != 0
                && gb.get_bit() != 0) as u8;

        hdr.tip.subpel_filter = FilterMode::Sharp8Tap as u8;
        if seqhdr.tip && hdr.n_ref_frames > 1 && hdr.use_ref_frame_mvs != 0 {
            if obu_type == ObuType::Tip || obu_type == ObuType::LeadingTip {
                hdr.tip.frame_mode = 2; // output
                hdr.opfl_refine_type = 2 * (seqhdr.opfl_refine != 0 && seqhdr.tip_refine_mv) as u8;
            } else {
                hdr.tip.frame_mode = gb.get_bit() as u8;
                hdr.opfl_refine_type = if seqhdr.opfl_refine < 3 {
                    seqhdr.opfl_refine
                } else if gb.get_bit() != 0 {
                    1
                } else {
                    2 * gb.get_bit() as u8
                };
            }
            if hdr.tip.frame_mode != 0 {
                if seqhdr.tip_hole_fill {
                    hdr.tip.hole_fill = gb.get_bit() as u8;
                }
                if hdr.has_bothside_refs == 0
                    || !seqhdr.tip_refine_mv
                    || (hdr.opfl_refine_type == 0 && !seqhdr.refine_mv)
                {
                    hdr.tip.global_wtd_idx = gb.get_bits(3) as u8;
                }
                if hdr.tip.frame_mode == 2 {
                    if gb.get_bit() == 0 {
                        hdr.tip.gmv_y = gb.get_bits(4) as i8;
                        hdr.tip.gmv_x = gb.get_bits(4) as i8;
                        if hdr.tip.gmv_y != 0 && gb.get_bit() != 0 {
                            hdr.tip.gmv_y = -hdr.tip.gmv_y;
                        }
                        if hdr.tip.gmv_x != 0 && gb.get_bit() != 0 {
                            hdr.tip.gmv_x = -hdr.tip.gmv_x;
                        }
                    }
                    hdr.tip.subpel_filter = if gb.get_bit() != 0 {
                        FilterMode::Sharp8Tap as u8
                    } else if gb.get_bit() != 0 {
                        FilterMode::Regular8Tap as u8
                    } else {
                        FilterMode::Smooth8Tap as u8
                    };
                }
            }
            find_tip_ref_frames(&mut hdr, seqhdr, refs)?;
        } else {
            hdr.opfl_refine_type = if seqhdr.opfl_refine < 3 {
                seqhdr.opfl_refine
            } else if gb.get_bit() != 0 {
                1
            } else {
                2 * gb.get_bit() as u8
            };
        }

        // AVM tip_mode_legal_check
        if (obu_type == ObuType::Tip || obu_type == ObuType::LeadingTip)
            && (hdr.tip.frame_mode != 2 || seqhdr.tip_mode != 1)
        {
            return Err(TealdustError::InvalidFrameHeader);
        }

        if hdr.tip.frame_mode == 2 {
            // TIP-output quantizer (AVM read_uncompressed_header, before
            // setup_loopfilter). Chroma deltas are stored with the sequence base
            // offset folded in, like regular frames, so the reference average
            // below already carries it.
            if seqhdr.tip_explicit_qp {
                hdr.quant.yac = gb.get_bits(8 + (seqhdr.hbd != 0) as i32) as u16;
                if seqhdr.layout != PixelLayout::I400 && seqhdr.uvac_dq_enabled {
                    let diff_uv_delta = seqhdr.separate_uv_delta_q && gb.get_bit() != 0;
                    let read_delta_q = |gb: &mut GetBits| -> i8 {
                        if gb.get_bit() != 0 {
                            gb.get_sbits(7) as i8
                        } else {
                            0
                        }
                    };
                    let u = read_delta_q(gb);
                    let v = if diff_uv_delta { read_delta_q(gb) } else { u };
                    hdr.quant.uac_delta = u + seqhdr.base_uvac_dq;
                    hdr.quant.vac_delta = v + seqhdr.base_uvac_dq;
                }
            } else {
                let tip_ref0 = *hdr
                    .refidx
                    .get(hdr.tip.reference[0] as usize)
                    .ok_or(TealdustError::InvalidFrameHeader)?;
                let tip_ref1 = *hdr
                    .refidx
                    .get(hdr.tip.reference[1] as usize)
                    .ok_or(TealdustError::InvalidFrameHeader)?;
                let ref1hdr = ref_slot(refs, tip_ref0 as i32)?
                    .p
                    .frame_hdr
                    .as_ref()
                    .ok_or(TealdustError::InvalidFrameHeader)?;
                let ref2hdr = ref_slot(refs, tip_ref1 as i32)?
                    .p
                    .frame_hdr
                    .as_ref()
                    .ok_or(TealdustError::InvalidFrameHeader)?;
                hdr.quant.yac = (ref1hdr.quant.yac + ref2hdr.quant.yac + 1) >> 1;
                // AVM averages the references' chroma AC deltas too.
                if seqhdr.layout != PixelLayout::I400 {
                    hdr.quant.uac_delta = ((ref1hdr.quant.uac_delta as i32
                        + ref2hdr.quant.uac_delta as i32
                        + 1)
                        >> 1) as i8;
                    hdr.quant.vac_delta = ((ref1hdr.quant.vac_delta as i32
                        + ref2hdr.quant.vac_delta as i32
                        + 1)
                        >> 1) as i8;
                }
            }

            if seqhdr.db_sub_pu {
                hdr.deblock.sub_pu = gb.get_bit() as u8;
                if hdr.deblock.sub_pu != 0 {
                    hdr.tip.apply_filter = gb.get_bit() as u8;
                    if hdr.tip.apply_filter != 0 {
                        hdr.deblock.level_y[0] = 1;
                        hdr.deblock.level_y[1] = 1;
                        hdr.deblock.level_u = 1;
                        hdr.deblock.level_v = 1;
                    }
                }
            }

            if hdr.tip.apply_filter != 0 {
                parse_tile_info_frmhdr(&mut hdr, seqhdr, gb)?;
            } else {
                hdr.sb128 = if hdr.is_inter_or_switch() {
                    seqhdr.sb128
                } else {
                    if seqhdr.sb128 != 0 { 1 } else { 0 }
                };
                hdr.tiling.t.rows = 1;
                hdr.tiling.t.cols = 1;
                let shift = 6 + hdr.sb128 as i32;
                hdr.tiling.t.col_start_sb[0] = 0;
                hdr.tiling.t.col_start_sb[1] = ((hdr.width + ((1 << shift) - 1)) >> shift) as u16;
                hdr.tiling.t.row_start_sb[0] = 0;
                hdr.tiling.t.row_start_sb[1] = ((hdr.height + ((1 << shift) - 1)) >> shift) as u16;
            }

            hdr.disable_cdf_update = 1;
            // Same as regular inter frames (AVM choose_primary_secondary_ref_frame
            // with signal_primary_ref_frame): a signalled primary wins, and the
            // secondary falls back to the derived primary if they coincide.
            let pri_sec = derive_pri_sec_ref(&hdr, seqhdr, refs);
            if hdr.primary_ref_signaled == 0 {
                hdr.primary_ref_frame = pri_sec[0] as u8;
            }
            hdr.secondary_ref_frame = if hdr.primary_ref_frame != PRIMARY_REF_NONE {
                pri_sec[(pri_sec[1] != hdr.primary_ref_frame as i32) as usize] as u8
            } else {
                PRIMARY_REF_NONE
            };
            tip_output_frame = true;
        }
    }

    if !tip_output_frame {
        // screen content tools
        hdr.allow_screen_content_tools = if seqhdr.screen_content_tools == AdaptiveBoolean::Adaptive
        {
            gb.get_bit() as u8
        } else {
            seqhdr.screen_content_tools as u8
        };
        if hdr.allow_screen_content_tools != 0 {
            hdr.force_integer_mv = if seqhdr.force_integer_mv == AdaptiveBoolean::Adaptive {
                gb.get_bit() as u8
            } else {
                seqhdr.force_integer_mv as u8
            };
        }

        hdr.allow_intrabc = gb.get_bit() as u8;
        if hdr.allow_intrabc != 0 {
            if hdr.is_key_or_intra() {
                hdr.allow_global_intrabc = gb.get_bit() as u8;
            }
            hdr.allow_local_intrabc = (hdr.allow_global_intrabc == 0 || gb.get_bit() != 0) as u8;
        }
        // Coded as a reference-uniform value over [MIN, MAX], relative to the
        // sequence default and offset by MIN (1), like AVM.
        if hdr.allow_intrabc != 0 {
            hdr.max_bvp_drl_bits = if seqhdr.allow_max_bvp_drl_bits {
                gb.get_ref_uniform(3, (seqhdr.def_max_bvp_drl_bits as u32).saturating_sub(1)) as u8
                    + 1
            } else {
                seqhdr.def_max_bvp_drl_bits
            };
        }

        if hdr.is_inter_or_switch() {
            hdr.max_drl_bits = if seqhdr.allow_frame_max_drl_bits {
                gb.get_ref_uniform(5, (seqhdr.def_max_drl_bits as u32).saturating_sub(1)) as u8 + 1
            } else {
                seqhdr.def_max_drl_bits
            };
            if hdr.force_integer_mv == 0 {
                hdr.mv_precision = if gb.get_bit() != 0 {
                    2
                } else {
                    1 + 2 * gb.get_bit() as u8
                };
            }
            hdr.subpel_filter_mode = if gb.get_bit() != 0 {
                FilterMode::Switchable
            } else {
                match gb.get_bits(2) {
                    0 => FilterMode::Regular8Tap,
                    1 => FilterMode::Smooth8Tap,
                    2 => FilterMode::Sharp8Tap,
                    _ => FilterMode::Bilinear,
                }
            };
            if seqhdr.frame_motion_modes_present {
                hdr.motion_modes = 1;
                let mut n = 2u8;
                while n > 0 {
                    if (seqhdr.motion_modes & n) != 0 && gb.get_bit() != 0 {
                        hdr.motion_modes |= n;
                    }
                    if n == 16 {
                        break;
                    }
                    n <<= 1;
                }
            } else {
                hdr.motion_modes = seqhdr.motion_modes;
            }
        }

        hdr.disable_cdf_update = gb.get_bit() as u8;

        parse_tile_info_frmhdr(&mut hdr, seqhdr, gb)?;
        if hdr.tiling.t.log2_cols != 0 || hdr.tiling.t.log2_rows != 0 {
            if seqhdr.avg_cdf_type == 0 {
                hdr.tiling.update = gb
                    .get_bits(hdr.tiling.t.log2_cols as i32 + hdr.tiling.t.log2_rows as i32)
                    as u16;
            }
            if hdr.tiling.update >= hdr.tiling.t.cols as u16 * hdr.tiling.t.rows as u16 {
                return Err(TealdustError::InvalidFrameHeader);
            }
            hdr.tiling.n_bytes = gb.get_bits(2) as u8 + 1;
        }

        // quant
        hdr.quant.yac = gb.get_bits(8 + (seqhdr.hbd != 0) as i32) as u16;
        if seqhdr.ydc_dq_enabled && gb.get_bit() != 0 {
            hdr.quant.ydc_delta = gb.get_sbits(7) as i8;
        }
        if seqhdr.layout != PixelLayout::I400 && (seqhdr.uvdc_dq_enabled || seqhdr.uvac_dq_enabled)
        {
            let diff_uv_delta = if seqhdr.separate_uv_delta_q {
                gb.get_bit() != 0
            } else {
                false
            };
            if seqhdr.uvdc_dq_enabled && gb.get_bit() != 0 {
                hdr.quant.udc_delta = gb.get_sbits(7) as i8;
            }
            if seqhdr.uvac_dq_enabled && gb.get_bit() != 0 {
                hdr.quant.uac_delta = gb.get_sbits(7) as i8;
            }
            if diff_uv_delta {
                if seqhdr.uvdc_dq_enabled && gb.get_bit() != 0 {
                    hdr.quant.vdc_delta = gb.get_sbits(7) as i8;
                }
                if seqhdr.uvac_dq_enabled && gb.get_bit() != 0 {
                    hdr.quant.vac_delta = gb.get_sbits(7) as i8;
                }
            } else {
                hdr.quant.vdc_delta = hdr.quant.udc_delta;
                hdr.quant.vac_delta = hdr.quant.uac_delta;
            }
            if seqhdr.equal_ac_dc_q {
                hdr.quant.udc_delta = hdr.quant.uac_delta;
                hdr.quant.vdc_delta = hdr.quant.vac_delta;
            }
        }
        // AVM adds the sequence base offsets to every frame delta wherever it
        // uses them (dequant, lossless test, chroma deblock thresholds), so
        // store the sums. 7-bit frame deltas plus 5-bit base offsets fit i8.
        hdr.quant.ydc_delta += seqhdr.base_ydc_dq;
        hdr.quant.udc_delta += seqhdr.base_uvdc_dq;
        hdr.quant.vdc_delta += seqhdr.base_uvdc_dq;
        hdr.quant.uac_delta += seqhdr.base_uvac_dq;
        hdr.quant.vac_delta += seqhdr.base_uvac_dq;

        hdr.secondary_ref_frame = PRIMARY_REF_NONE;
        if hdr.frame_type == FrameType::Inter {
            let pri_sec = derive_pri_sec_ref(&hdr, seqhdr, refs);
            if hdr.primary_ref_signaled == 0 {
                hdr.primary_ref_frame = pri_sec[0] as u8;
            }
            if hdr.primary_ref_frame != PRIMARY_REF_NONE {
                hdr.secondary_ref_frame =
                    pri_sec[(pri_sec[1] != hdr.primary_ref_frame as i32) as usize] as u8;
            }
        }

        // segmentation
        hdr.segmentation.enabled = gb.get_bit() as u8;
        if hdr.segmentation.enabled != 0 {
            // AVM find_effective_seg_params: the MFH's segmentation info
            // takes precedence over the sequence header's; reuse needs a
            // matching segment count (is_frame_seg_config_reuse_eligible).
            let eff = match hdr.mfh {
                Some(m) if m.seg_info_present => Some((m.seg_ext, m.seg_adaptive, m.seg_d)),
                _ if seqhdr.segmentation.info_present => Some((
                    seqhdr.segmentation.ext,
                    seqhdr.segmentation.adaptive,
                    seqhdr.segmentation.d,
                )),
                _ => None,
            };
            let reuse = match eff {
                Some((ext, adaptive, _)) if ext == seqhdr.segmentation.ext => {
                    !adaptive || gb.get_bit() != 0
                }
                _ => false,
            };
            if reuse {
                hdr.segmentation.d = eff.map(|e| e.2).unwrap_or_default();
            } else {
                parse_seg_info(
                    &mut hdr.segmentation.d,
                    gb,
                    8 << seqhdr.segmentation.ext as u32,
                );
            }
            if hdr.primary_ref_frame == PRIMARY_REF_NONE {
                hdr.segmentation.update_map = 1;
            } else {
                hdr.segmentation.update_map = gb.get_bit() as u8;
                if hdr.segmentation.update_map != 0 && hdr.frame_type != FrameType::Switch {
                    hdr.segmentation.temporal = gb.get_bit() as u8;
                }
            }
            let mut m = hdr.segmentation.d.skip_mask | hdr.segmentation.d.globalmv_mask;
            hdr.segmentation.preskip = (m != 0) as u8;
            m |= hdr.segmentation.d.delta_q_mask;
            hdr.segmentation.last_active_segid = if m != 0 { ulog2(m as u32) as i8 } else { -1 };
        }

        // qm
        hdr.quant.qm.enabled = gb.get_bit() as u8;
        if hdr.quant.qm.enabled != 0 {
            hdr.quant.qm.num = if hdr.segmentation.enabled != 0 {
                gb.get_bits(2) as u8 + 1
            } else {
                1
            };
            for n in 0..hdr.quant.qm.num as usize {
                hdr.quant.qm.y[n] = gb.get_bits(4) as u8;
                if seqhdr.layout != PixelLayout::I400 {
                    if gb.get_bit() != 0 {
                        hdr.quant.qm.u[n] = hdr.quant.qm.y[n];
                        hdr.quant.qm.v[n] = hdr.quant.qm.y[n];
                    } else {
                        hdr.quant.qm.u[n] = gb.get_bits(4) as u8;
                        hdr.quant.qm.v[n] = if seqhdr.separate_uv_delta_q {
                            gb.get_bits(4) as u8
                        } else {
                            hdr.quant.qm.u[n]
                        };
                    }
                }
            }
        }

        // delta q
        if hdr.quant.yac != 0 {
            hdr.delta.q.present = gb.get_bit() as u8;
            if hdr.delta.q.present != 0 {
                hdr.delta.q.res_log2 = gb.get_bits(2) as u8;
            }
        }

        // lossless
        // AVM: no delta-q signalling and every (base-inclusive) delta <= 0.
        let delta_lossless = hdr.delta.q.present == 0
            && hdr.quant.ydc_delta <= 0
            && hdr.quant.udc_delta <= 0
            && hdr.quant.uac_delta <= 0
            && hdr.quant.vdc_delta <= 0
            && hdr.quant.vac_delta <= 0;
        hdr.all_lossless = 1;
        hdr.any_lossless = 0;
        let qmax = 255 + 48 * seqhdr.hbd as i32;
        for i in 0..MAX_SEGMENTS {
            hdr.segmentation.qidx[i] = if hdr.segmentation.enabled != 0 {
                iclip(
                    hdr.quant.yac as i32 + hdr.segmentation.d.delta_q[i] as i32,
                    0,
                    qmax,
                ) as u16
            } else {
                hdr.quant.yac.min(qmax as u16)
            };
            hdr.segmentation.lossless[i] = (hdr.segmentation.qidx[i] == 0 && delta_lossless) as u8;
            hdr.all_lossless &= hdr.segmentation.lossless[i];
            hdr.any_lossless |= hdr.segmentation.lossless[i];
        }

        if hdr.all_lossless == 0 {
            hdr.tcq = if seqhdr.tcq == AdaptiveBoolean::Adaptive {
                gb.get_bit() as u8
            } else {
                seqhdr.tcq as u8
            };
        }
        if hdr.all_lossless == 0 && hdr.tcq == 0 && seqhdr.parity_hiding {
            hdr.parity_hiding = gb.get_bit() as u8;
        }

        // deblock
        if hdr.all_lossless == 0 {
            if hdr.frame_type == FrameType::Inter && seqhdr.db_sub_pu {
                hdr.deblock.sub_pu = gb.get_bit() as u8;
            }
            // AVM setup_loopfilter: an MFH with the deblocking update flag
            // supplies the four apply flags instead of the frame header.
            let mfh_db = hdr.mfh.filter(|m| m.db_update).map(|m| m.db_apply);
            let db_flag = |i: usize, gb: &mut GetBits| -> u8 {
                match mfh_db {
                    Some(a) => a[i] as u8,
                    None => gb.get_bit() as u8,
                }
            };
            hdr.deblock.level_y[0] = db_flag(0, gb);
            hdr.deblock.level_y[1] = db_flag(1, gb);
            if seqhdr.layout != PixelLayout::I400
                && (hdr.deblock.level_y[0] != 0 || hdr.deblock.level_y[1] != 0)
            {
                hdr.deblock.level_u = db_flag(2, gb);
                hdr.deblock.level_v = db_flag(3, gb);
            }
            let bits = seqhdr.df_par_bits as i32;
            let off = 1i32 << (bits - 1);
            if hdr.deblock.level_y[0] != 0 && gb.get_bit() != 0 {
                hdr.deblock.delta_q_y[0] = (gb.get_bits(bits) as i32 - off) as i8;
            }
            if hdr.deblock.level_y[1] != 0 {
                hdr.deblock.delta_q_y[1] = if gb.get_bit() != 0 {
                    (gb.get_bits(bits) as i32 - off) as i8
                } else {
                    hdr.deblock.delta_q_y[0]
                };
            }
            if hdr.deblock.level_u != 0 && gb.get_bit() != 0 {
                hdr.deblock.delta_q_u = (gb.get_bits(bits) as i32 - off) as i8;
            }
            if hdr.deblock.level_v != 0 && gb.get_bit() != 0 {
                hdr.deblock.delta_q_v = (gb.get_bits(bits) as i32 - off) as i8;
            }
        }

        // gdf
        if hdr.all_lossless == 0 && seqhdr.gdf {
            // AVM init_gdf: the unit is the SB size when gdf_unit_matches_sbsz,
            // else at least 128 px (64 px with sb64 and odd tile sizes). The
            // adaptive bit is present when the frame has more than one unit;
            // every tile holds at least one, so multi-tile frames always do.
            let gdf_bs = 64 << crate::decode::gdf_unit_log2_from_headers(seqhdr, &hdr);
            let n_tiles = hdr.tiling.t.cols as i32 * hdr.tiling.t.rows as i32;
            let mut gdf_val: u8 = (seqhdr.reduced_still_picture_header || gb.get_bit() != 0) as u8;
            if gdf_val != 0 {
                if imax(hdr.width, hdr.height) > gdf_bs || n_tiles > 1 {
                    gdf_val += gb.get_bit() as u8;
                }
                let qp_base = if hdr.is_key_or_intra() { 85 } else { 110 };
                let qp_diff = hdr.quant.yac as i32 - qp_base - 48 * seqhdr.hbd as i32;
                let qp_idx_offset = gb.get_bits(2) as i32;
                hdr.gdf.qp_idx = iclip((qp_diff - 37) / 25, 0, 2) as u8 + qp_idx_offset as u8;
                hdr.gdf.scale = gb.get_bits(2) as u8 + 1;
            }
            hdr.gdf.enabled = match gdf_val {
                0 => AdaptiveBoolean::Off,
                1 => AdaptiveBoolean::On,
                _ => AdaptiveBoolean::Adaptive,
            };
        }

        // cdef
        if hdr.all_lossless == 0 && seqhdr.cdef {
            hdr.cdef.enabled = (seqhdr.reduced_still_picture_header || gb.get_bit() != 0) as u8;
            if hdr.cdef.enabled != 0 {
                hdr.cdef.damping = gb.get_bits(2) as u8 + 3;
                hdr.cdef.n_strengths = gb.get_bits(3) as u8 + 1;
                hdr.cdef.on_skiptx = if seqhdr.cdef_on_skiptx == AdaptiveBoolean::Adaptive {
                    gb.get_bit() as u8
                } else {
                    seqhdr.cdef_on_skiptx as u8
                };
                for i in 0..hdr.cdef.n_strengths as usize {
                    let b = gb.get_bit() as i32;
                    hdr.cdef.y_strength[i] = gb.get_bits(6 - 4 * b) as u8;
                    if seqhdr.layout != PixelLayout::I400 {
                        let b = gb.get_bit() as i32;
                        hdr.cdef.uv_strength[i] = gb.get_bits(6 - 4 * b) as u8;
                    }
                }
            }
        }

        let n_bits_ref = if hdr.n_ref_frames <= 2 {
            hdr.n_ref_frames as i32 - 1
        } else {
            1 + ulog2(hdr.n_ref_frames as u32 - 1)
        };

        // restoration
        if hdr.all_lossless == 0 && seqhdr.restoration {
            // AVM decode_restoration_mode loops over the coded planes only.
            let lr_planes = if seqhdr.layout == PixelLayout::I400 {
                1
            } else {
                3
            };
            for p in 0..lr_planes {
                let disable_mask = seqhdr.rst_disable_mask[if p != 0 { 1 } else { 0 }];
                hdr.restoration.p[p].restoration_type = if disable_mask == 0 {
                    gb.get_bits(2) as u8
                } else if disable_mask == 3 {
                    RestorationType::None as u8
                } else {
                    gb.get_bit() as u8 * (3 - disable_mask)
                };

                if hdr.restoration.p[p].restoration_type >= RestorationType::NsWiener as u8 {
                    let is_inter = hdr.frame_type == FrameType::Inter;
                    let pd = &mut hdr.restoration.p[p].ns;
                    pd.frame_filters_on = gb.get_bit() as u8;
                    if pd.frame_filters_on != 0 {
                        if is_inter {
                            pd.temporal = gb.get_bit() as u8;
                        }
                        if pd.temporal != 0 {
                            let mut reference = 0u8;
                            if n_bits_ref > 0 {
                                reference = gb.get_bits(n_bits_ref) as u8;
                                pd.refidx = reference;
                                if reference >= hdr.n_ref_frames {
                                    return Err(TealdustError::InvalidFrameHeader);
                                }
                            }
                            let refhdr = ref_slot(refs, hdr.refidx[reference as usize] as i32)?
                                .p
                                .frame_hdr
                                .as_ref()
                                .ok_or(TealdustError::InvalidFrameHeader)?;
                            let mut rpd = &refhdr.restoration.p[p].ns;
                            if rpd.frame_filters_on == 0 && p != 0 {
                                rpd = &refhdr.restoration.p[3 - p].ns;
                            }
                            if rpd.frame_filters_on == 0 {
                                return Err(TealdustError::InvalidFrameHeader);
                            }
                            pd.num_classes_idx = rpd.num_classes_idx;
                            pd.num_classes = rpd.num_classes;
                        } else if p != 0 {
                            // chroma filters have a single class (nothing coded)
                            pd.num_classes_idx = 0;
                            pd.num_classes = 1;
                        } else {
                            let val = gb.get_bits(3) as u8;
                            pd.num_classes_idx = val;
                            pd.num_classes = 1
                                + val
                                + imax(val as i32 - 3, 0) as u8
                                + imax(val as i32 - 5, 0) as u8 * 2;
                        }
                    } else {
                        pd.num_classes_idx = 0;
                        pd.num_classes = 1;
                    }
                }
            }

            hdr.restoration.unit_size[0] = 9;
            if hdr.restoration.p[0].restoration_type != 0 {
                if gb.get_bit() != 0 {
                    hdr.restoration.unit_size[0] -= 1;
                } else if hdr.sb128 < 2 && gb.get_bit() == 0 {
                    hdr.restoration.unit_size[0] -= 2 + (hdr.sb128 == 0 && gb.get_bit() == 0) as u8;
                }
            }

            let ss = (seqhdr.layout != PixelLayout::I444) as u8;
            hdr.restoration.unit_size[1] = 9 - ss;
            if hdr.restoration.p[1].restoration_type != 0
                || hdr.restoration.p[2].restoration_type != 0
            {
                if gb.get_bit() != 0 {
                    hdr.restoration.unit_size[1] -= 1;
                } else if hdr.sb128 < 2 && gb.get_bit() == 0 {
                    hdr.restoration.unit_size[1] -= 2 + (hdr.sb128 == 0 && gb.get_bit() == 0) as u8;
                }
                if hdr.restoration.unit_size[1] < 6 - seqhdr.ss_ver {
                    return Err(TealdustError::InvalidFrameHeader);
                }
            }

            // Restoration units can't cross internal tile boundaries (AVM
            // read_lr: the unit size must divide all tiles but the last).
            let luma_log2 = if hdr.restoration.p[0].restoration_type != 0 {
                hdr.restoration.unit_size[0]
            } else {
                6
            };
            let chroma_log2 = if hdr.restoration.p[1].restoration_type != 0
                || hdr.restoration.p[2].restoration_type != 0
            {
                hdr.restoration.unit_size[1] + ss
            } else {
                6
            };
            let max_unit_log2 = luma_log2.max(chroma_log2) as i32;
            let tile_mask = (1u16 << imax(max_unit_log2 - 6 - hdr.sb128 as i32, 0)) - 1;
            let t = &hdr.tiling.t;
            if t.col_start_sb[1..t.cols as usize]
                .iter()
                .chain(&t.row_start_sb[1..t.rows as usize])
                .any(|&s| s & tile_mask != 0)
            {
                return Err(TealdustError::InvalidFrameHeader);
            }

            // NS wiener filter parsing. The dictionary size follows the *luma*
            // pc-wiener enable for every plane; the 16 pc-wiener filters are
            // only part of the luma dictionary.
            let no_pc_wiener = seqhdr.rst_disable_mask[0] & 1 != 0;
            let n_filters = if no_pc_wiener { 16usize } else { 64 };
            for p in 0..3usize {
                let mut ref_filters = [[0i8; 18]; 48];
                if hdr.restoration.p[p].ns.frame_filters_on == 0 {
                    continue;
                }
                let n_feat = 16 + 2 * (p != 0) as usize;
                let use_pc_wiener = p == 0 && !no_pc_wiener;
                let n_ref_filters = n_filters
                    - hdr.restoration.p[p].ns.num_classes as usize
                    - 16 * use_pc_wiener as usize;

                if hdr.restoration.p[p].ns.temporal != 0 {
                    let ref_idx = *hdr
                        .refidx
                        .get(hdr.restoration.p[p].ns.refidx as usize)
                        .ok_or(TealdustError::InvalidFrameHeader)?;
                    let ref_hdr = ref_slot(refs, ref_idx as i32)?
                        .p
                        .frame_hdr
                        .as_ref()
                        .ok_or(TealdustError::InvalidReferenceFrame)?;
                    let mut rpd = &ref_hdr.restoration.p[p].ns;
                    if rpd.frame_filters_on == 0 {
                        rpd = &ref_hdr.restoration.p[3 - p].ns;
                    }
                    let nc = hdr.restoration.p[p].ns.num_classes as usize;
                    for n in 0..nc {
                        hdr.restoration.p[p].ns.filter[n][..n_feat]
                            .copy_from_slice(&rpd.filter[n][..n_feat]);
                    }
                    continue;
                }

                let mut i = 0usize;
                // Reference filters join the dictionary on inter frames only.
                let n_dict_refs = if hdr.frame_type == FrameType::Inter {
                    hdr.n_ref_frames as usize
                } else {
                    0
                };
                for r in 0..n_dict_refs {
                    let ref_hdr = ref_slot(refs, hdr.refidx[r] as i32)?
                        .p
                        .frame_hdr
                        .as_ref()
                        .ok_or(TealdustError::InvalidFrameHeader)?;
                    let dirs: &[i8] = &[0, 1, -1];
                    let mut dir = dirs[if p == 0 {
                        0
                    } else if p == 1 {
                        1
                    } else {
                        2
                    }];
                    let mut p2 = p as i32;
                    loop {
                        let rpd = &ref_hdr.restoration.p[p2 as usize].ns;
                        if rpd.frame_filters_on != 0 {
                            let n_classes =
                                imin(n_ref_filters as i32 - i as i32, rpd.num_classes as i32)
                                    as usize;
                            for n in 0..n_classes {
                                ref_filters[i][..n_feat].copy_from_slice(&rpd.filter[n][..n_feat]);
                                i += 1;
                            }
                        }
                        if dir == 0 {
                            break;
                        }
                        p2 += dir as i32;
                        dir = 0;
                    }
                }

                let n_classes = hdr.restoration.p[p].ns.num_classes as usize;
                let mut grp_cnt = [0u8; 3];
                let mut grp_ref_cnt = [0u8; 3];
                grp_cnt[0] = n_classes as u8;
                grp_cnt[1] = i as u8;
                grp_cnt[2] = if use_pc_wiener {
                    (n_filters - n_classes - i) as u8
                } else {
                    0
                };
                let mut filter_refs = [0u8; 64];
                // AVM most_probable_group(0)
                let mut pred_grp: usize = if grp_cnt[1] > 2 {
                    1
                } else if grp_cnt[1] <= 1 && grp_cnt[2] <= 1 {
                    0
                } else if grp_cnt[1] >= grp_cnt[2] {
                    1
                } else {
                    2
                };
                let nnz_grps = 1 + (grp_cnt[1] != 0) as i32 + (grp_cnt[2] != 0) as i32;
                for n in 0..n_classes {
                    let group = if nnz_grps == 1 || gb.get_bit() == 0 {
                        pred_grp
                    } else if nnz_grps == 2 {
                        2 - (grp_cnt[2] == 0) as usize - pred_grp
                    } else if gb.get_bit() != 0 {
                        2 - (pred_grp == 2) as usize
                    } else {
                        (pred_grp == 0) as usize
                    };
                    grp_ref_cnt[group] += 1;
                    if grp_ref_cnt[group] as usize + (group < pred_grp) as usize
                        > grp_ref_cnt[pred_grp] as usize
                    {
                        pred_grp = group;
                    }
                    let base = grp_cnt[0] as usize * (group != 0) as usize
                        + grp_cnt[1] as usize * (group == 2) as usize;
                    let range = if group != 0 {
                        grp_cnt[group] as u32
                    } else {
                        n as u32 + 1
                    };
                    filter_refs[n] = (base as u32
                        + if range == 1 {
                            0
                        } else {
                            gb.get_bits_subexp_u(range >> 1, range, 4)
                        }) as u8;
                }
                let mut exact_match_mask: u32 = 0;
                for n in 0..n_classes {
                    exact_match_mask |= gb.get_bit() << n;
                }
                let masks: &[u32] = if p != 0 {
                    &SUBSET_MASKS_UV
                } else {
                    &SUBSET_MASKS_Y
                };
                let cf_range: &[[i8; 2]] = if p != 0 {
                    &NS_WIENER_COEF_RANGE_UV
                } else {
                    &NS_WIENER_COEF_RANGE_Y
                };
                static SHUFFLED_INDEX: [u8; 64] = [
                    16, 7, 58, 21, 12, 61, 26, 38, 18, 30, 50, 45, 23, 49, 43, 62, 42, 54, 27, 36,
                    17, 44, 32, 34, 4, 24, 52, 31, 37, 11, 33, 19, 35, 6, 22, 53, 63, 25, 41, 47,
                    1, 59, 0, 28, 40, 55, 48, 8, 5, 51, 9, 46, 56, 60, 15, 2, 13, 14, 57, 29, 3,
                    20, 39, 10,
                ];
                static ZERO: [i8; 18] = [0; 18];
                for n in 0..n_classes {
                    let r = filter_refs[n] as usize;
                    let ref_filter: [i8; 18] = if r == 0 {
                        ZERO
                    } else if r < n_classes {
                        hdr.restoration.p[p].ns.filter[r - 1]
                    } else if r < n_classes + grp_cnt[1] as usize {
                        ref_filters[r - n_classes]
                    } else {
                        let idx = SHUFFLED_INDEX[r - n_classes - grp_cnt[1] as usize] as usize;
                        let mut tmp = [0i8; 18];
                        tmp[..16].copy_from_slice(&WIENER_NS_FILTERS[idx]);
                        tmp
                    };
                    if exact_match_mask & (1 << n) != 0 {
                        hdr.restoration.p[p].ns.filter[n][..n_feat]
                            .copy_from_slice(&ref_filter[..n_feat]);
                        continue;
                    }
                    hdr.restoration.p[p].ns.filter[n][..n_feat].fill(0);
                    let mut s = 0usize;
                    while s < 3 - (p != 0) as usize {
                        if gb.get_bit() == 0 {
                            break;
                        }
                        s += 1;
                    }
                    let mask = masks[s];
                    // Chroma subsets other than 0 may code the asymmetric
                    // uv-from-y taps (6..) as symmetric pairs: one coefficient
                    // fills two taps.
                    let asym = p != 0 && s != 0 && gb.get_bit() != 0;
                    let mut m = mask;
                    let mut ii = 0usize;
                    while ii < n_feat {
                        if m & 1 != 0 {
                            let nbits = cf_range[ii][0] as i32;
                            let v = gb.get_bits_subexp_u(
                                (ref_filter[ii] - cf_range[ii][1]) as u32,
                                1 << nbits,
                                nbits - 3,
                            ) as i8
                                + cf_range[ii][1];
                            hdr.restoration.p[p].ns.filter[n][ii] = v;
                            if asym && ii >= 6 && ii + 1 < n_feat {
                                hdr.restoration.p[p].ns.filter[n][ii + 1] = v;
                                ii += 1;
                                m >>= 1;
                            }
                        }
                        m >>= 1;
                        ii += 1;
                    }
                }
            }
        }

        // ccso
        if hdr.all_lossless == 0 && seqhdr.ccso {
            hdr.ccso.enabled = (seqhdr.reduced_still_picture_header || gb.get_bit() != 0) as u8;
            if hdr.ccso.enabled != 0 {
                let n_planes = if seqhdr.layout == PixelLayout::I400 {
                    1
                } else {
                    3
                };
                for p in 0..n_planes {
                    hdr.ccso.p[p].enabled = gb.get_bit() as u8;
                    if hdr.ccso.p[p].enabled == 0 {
                        continue;
                    }
                    if hdr.frame_type == FrameType::Inter {
                        hdr.ccso.p[p].reuse = gb.get_bit() as u8;
                        hdr.ccso.p[p].sb_reuse = gb.get_bit() as u8;
                        if hdr.ccso.p[p].reuse != 0 || hdr.ccso.p[p].sb_reuse != 0 {
                            let mut reference = 0u8;
                            if n_bits_ref > 0 {
                                reference = gb.get_bits(n_bits_ref) as u8;
                                hdr.ccso.p[p].refidx = reference;
                                if reference >= hdr.n_ref_frames {
                                    return Err(TealdustError::InvalidFrameHeader);
                                }
                            }
                            let refhdr = ref_slot(refs, hdr.refidx[reference as usize] as i32)?
                                .p
                                .frame_hdr
                                .as_ref()
                                .ok_or(TealdustError::InvalidFrameHeader)?;
                            // AVM: the reference must have CCSO on for this plane;
                            // only sb_reuse (per-unit flags) needs matching mi
                            // dimensions (mi counts are 8-px aligned).
                            if refhdr.ccso.p[p].enabled == 0 {
                                return Err(TealdustError::InvalidFrameHeader);
                            }
                            if hdr.ccso.p[p].sb_reuse != 0
                                && ((hdr.width + 7) >> 3 != (refhdr.width + 7) >> 3
                                    || (hdr.height + 7) >> 3 != (refhdr.height + 7) >> 3)
                            {
                                return Err(TealdustError::InvalidFrameHeader);
                            }
                        }
                    }
                    if hdr.ccso.p[p].reuse == 0 {
                        hdr.ccso.p[p].bo_only = gb.get_bit() as u8;
                        hdr.ccso.p[p].scale_idx = gb.get_bits(2) as u8;
                        if hdr.ccso.p[p].bo_only != 0 {
                            hdr.ccso.p[p].max_band_log2 = gb.get_bits(3) as u8;
                            // at most 64 bands (AVM CCSO_BAND_NUM)
                            if hdr.ccso.p[p].max_band_log2 == 7 {
                                return Err(TealdustError::InvalidFrameHeader);
                            }
                        } else {
                            hdr.ccso.p[p].quant_idx = gb.get_bits(2) as u8;
                            hdr.ccso.p[p].ext_filter_support = gb.get_bits(3) as u8;
                            if hdr.ccso.p[p].ext_filter_support == 7 {
                                return Err(TealdustError::InvalidFrameHeader);
                            }
                            let si = hdr.ccso.p[p].scale_idx as usize;
                            let qi = hdr.ccso.p[p].quant_idx as usize;
                            if CCSO_QUANT_SZ[si][qi] != 0 {
                                hdr.ccso.p[p].edge_clf = gb.get_bit() as u8;
                            }
                            hdr.ccso.p[p].max_band_log2 = gb.get_bits(2) as u8;
                        }
                        let n_edge_off_intervals = if hdr.ccso.p[p].bo_only != 0 {
                            1
                        } else {
                            3 - hdr.ccso.p[p].edge_clf as usize
                        };
                        let max_band = 1usize << hdr.ccso.p[p].max_band_log2;
                        hdr.ccso.p[p].filter_off = [0; 64];
                        for n in 0..n_edge_off_intervals {
                            for m_idx in 0..n_edge_off_intervals {
                                let fo_base = n * 16 + m_idx * 4;
                                for o in 0..max_band {
                                    let mut off = 0u8;
                                    while off < 7 {
                                        if gb.get_bit() == 0 {
                                            break;
                                        }
                                        off += 1;
                                    }
                                    hdr.ccso.p[p].filter_off[fo_base + (o >> 1)] |=
                                        off << (4 * (o & 1));
                                }
                            }
                        }
                    } else {
                        let ccso_ref = *hdr
                            .refidx
                            .get(hdr.ccso.p[p].refidx as usize)
                            .ok_or(TealdustError::InvalidFrameHeader)?;
                        let refhdr = ref_slot(refs, ccso_ref as i32)?
                            .p
                            .frame_hdr
                            .as_ref()
                            .ok_or(TealdustError::InvalidFrameHeader)?;
                        let rp = &refhdr.ccso.p[p];
                        hdr.ccso.p[p].bo_only = rp.bo_only;
                        hdr.ccso.p[p].scale_idx = rp.scale_idx;
                        hdr.ccso.p[p].quant_idx = rp.quant_idx;
                        hdr.ccso.p[p].ext_filter_support = rp.ext_filter_support;
                        hdr.ccso.p[p].edge_clf = rp.edge_clf;
                        hdr.ccso.p[p].max_band_log2 = rp.max_band_log2;
                        hdr.ccso.p[p].filter_off = rp.filter_off;
                    }
                }
            }
        }

        if hdr.all_lossless == 0 {
            hdr.txfm_mode = if gb.get_bit() != 0 {
                TxfmMode::Switchable
            } else {
                TxfmMode::Largest
            };
        }

        // AVM: features.enable_intra_bawp = seq.enable_bawp (sequence-level),
        // set unconditionally and independent of the inter-only frame `bawp` bit.
        hdr.intra_bawp = seqhdr.bawp;
        if hdr.is_inter_or_switch() {
            hdr.switchable_comp_refs = gb.get_bit() as u8;
            if hdr.frame_type == FrameType::Inter {
                hdr.skip_mode_enabled = gb.get_bit() as u8;
            }
            if seqhdr.bawp {
                // signalled, but not allowed, in S-frames
                hdr.bawp = (gb.get_bit() != 0 && hdr.frame_type == FrameType::Inter) as u8;
            }
            if seqhdr.motion_modes & (1 << MotionMode::WarpDelta as u8) != 0 {
                hdr.warp_motion = gb.get_bit() as u8;
            }
        }

        hdr.reduced_txtp_set = gb.get_bits(2) as u8;

        if hdr.is_inter_or_switch() && seqhdr.global_motion && gb.get_bit() != 0 {
            if hdr.n_ref_frames == 0 {
                return Err(TealdustError::InvalidFrameHeader);
            }
            hdr.gmv.reference = if hdr.frame_type == FrameType::Switch {
                hdr.n_ref_frames
            } else {
                gb.get_uniform(hdr.n_ref_frames as u32 + 1) as u8
            };
            let (ref_base_mat, in_dist);
            if hdr.gmv.reference == hdr.n_ref_frames {
                ref_base_mat = DEFAULT_WM_PARAMS.matrix;
                in_dist = 1;
            } else {
                let refidx = *hdr
                    .refidx
                    .get(hdr.gmv.reference as usize)
                    .ok_or(TealdustError::InvalidFrameHeader)?;
                let refhdr = ref_slot(refs, refidx as i32)?
                    .p
                    .frame_hdr
                    .as_ref()
                    .ok_or(TealdustError::InvalidFrameHeader)?;
                if refhdr.n_ref_frames == 0 {
                    ref_base_mat = DEFAULT_WM_PARAMS.matrix;
                    in_dist = 1;
                } else {
                    hdr.gmv.refref = if refhdr.n_ref_frames == 1 {
                        0
                    } else {
                        gb.get_uniform(refhdr.n_ref_frames as u32) as u8
                    };
                    ref_base_mat = refhdr.gmv.m[hdr.gmv.refref as usize].matrix;
                    in_dist = get_poc_diff(
                        seqhdr.order_hint_n_bits as i32,
                        refhdr.frame_offset as i32,
                        ref_slot(refs, refidx as i32)?.refpoc[hdr.gmv.refref as usize] as i32,
                    );
                }
            }
            for i in 0..hdr.n_ref_frames as usize {
                let out_dist = get_poc_diff(
                    seqhdr.order_hint_n_bits as i32,
                    hdr.frame_offset as i32,
                    ref_slot(refs, hdr.refidx[i] as i32)?
                        .p
                        .frame_hdr
                        .as_ref()
                        .ok_or(TealdustError::InvalidFrameHeader)?
                        .frame_offset as i32,
                );
                // AVM codes no global motion for a reference at the same
                // temporal instant; its model stays the default.
                if out_dist == 0 {
                    continue;
                }
                hdr.gmv.m[i].wm_type = if gb.get_bit() == 0 {
                    WarpedMotionType::Identity
                } else if gb.get_bit() != 0 {
                    WarpedMotionType::RotZoom
                } else {
                    WarpedMotionType::Affine
                };
                if hdr.gmv.m[i].wm_type == WarpedMotionType::Identity {
                    continue;
                }
                let mat = &mut hdr.gmv.m[i].matrix;
                let mut ref_mat = [0i32; 6];
                if in_dist == 0 {
                    // av2_scale_warp_model: no scaling from distance 0, so the
                    // identity model is the reference.
                    ref_mat = DEFAULT_WM_PARAMS.matrix;
                } else {
                    rescale_matrix(&mut ref_mat, &ref_base_mat, in_dist, out_dist);
                }

                if hdr.gmv.m[i].wm_type >= WarpedMotionType::RotZoom {
                    mat[2] =
                        (1 << 16) + 64 * gb.get_bits_subexp((ref_mat[2] - (1 << 16)) >> 6, 512);
                    mat[3] = 64 * gb.get_bits_subexp(ref_mat[3] >> 6, 512);
                }
                if hdr.gmv.m[i].wm_type == WarpedMotionType::Affine {
                    mat[4] = 64 * gb.get_bits_subexp(ref_mat[4] >> 6, 512);
                    mat[5] =
                        (1 << 16) + 64 * gb.get_bits_subexp((ref_mat[5] - (1 << 16)) >> 6, 512);
                } else {
                    mat[4] = -mat[3];
                    mat[5] = mat[2];
                }
                mat[0] = gb.get_bits_subexp(ref_mat[0] >> 13, 0x4000) * 8192;
                mat[1] = gb.get_bits_subexp(ref_mat[1] >> 13, 0x4000) * 8192;
            }
        }
    } // end !tip_output_frame

    // grain
    if seqhdr.film_grain_present && (hdr.show_immediate != 0 || hdr.show_implicit != 0) {
        hdr.film_grain.present = (seqhdr.reduced_still_picture_header || gb.get_bit() != 0) as u8;
        if hdr.film_grain.present != 0 {
            hdr.film_grain.id = gb.get_bits(3) as u8;
            hdr.film_grain.seed = gb.get_bits(16);
            if fgm_mask & (1 << hdr.film_grain.id) == 0 {
                return Err(TealdustError::InvalidFrameHeader);
            }
        }
    }

    if gb.has_error() {
        return Err(TealdustError::InvalidFrameHeader);
    }

    Ok(hdr)
}

pub(crate) fn parse_tile_hdr(
    hdr: &FrameHeader,
    tile: &mut TileGroup,
    gb: &mut GetBits,
) -> Result<()> {
    let n_tiles = hdr.tiling.t.cols as i32 * hdr.tiling.t.rows as i32;
    if n_tiles <= 0 {
        return Err(TealdustError::InvalidTileInfo);
    }
    let have_tile_pos = if n_tiles > 1 {
        gb.get_bit() != 0
    } else {
        false
    };
    if have_tile_pos {
        let n_bits = hdr.tiling.t.log2_cols as i32 + hdr.tiling.t.log2_rows as i32;
        tile.start = gb.get_bits(n_bits) as i32;
        tile.end = gb.get_bits(n_bits) as i32;
    } else {
        tile.start = 0;
        tile.end = n_tiles - 1;
    }

    if tile.start < 0 || tile.end < tile.start || tile.end >= n_tiles {
        return Err(TealdustError::InvalidTileInfo);
    }

    Ok(())
}

pub fn parse_fgm_hdr(
    gb: &mut GetBits,
    seq_layout: PixelLayout,
) -> Result<[Option<FilmGrainData>; 8]> {
    let mask = gb.get_bits(8) as u8;
    let layout_idx = gb.get_vlc();
    if layout_idx > 3 {
        return Err(TealdustError::InvalidFilmGrainData);
    }
    let layout = LAYOUTS[layout_idx as usize];
    if layout != seq_layout {
        return Err(TealdustError::InvalidFilmGrainData);
    }

    let mut result: [Option<FilmGrainData>; 8] = Default::default();
    for idx in 0..8 {
        if mask & (1 << idx) == 0 {
            continue;
        }
        result[idx] = Some(parse_film_grain_data(gb, layout)?);
    }

    if gb.has_error() {
        return Err(TealdustError::InvalidFilmGrainData);
    }

    Ok(result)
}

pub(crate) fn parse_cll(gb: &mut GetBits) -> ContentLightLevel {
    ContentLightLevel {
        max_content_light_level: gb.get_bits(16) as u16,
        max_frame_average_light_level: gb.get_bits(16) as u16,
    }
}

pub(crate) fn parse_mdcv(gb: &mut GetBits) -> MasteringDisplay {
    let mut md = MasteringDisplay::default();
    for i in 0..3 {
        md.primaries[i][0] = gb.get_bits(16) as u16;
        md.primaries[i][1] = gb.get_bits(16) as u16;
    }
    md.white_point[0] = gb.get_bits(16) as u16;
    md.white_point[1] = gb.get_bits(16) as u16;
    md.max_luminance = gb.get_bits(32);
    md.min_luminance = gb.get_bits(32);
    md
}

pub fn parse_ci_hdr(ci: &mut ContentInterpretation, gb: &mut GetBits) -> Result<()> {
    ci.scan_type = match gb.get_bits(2) {
        0 => ScanType::Unknown,
        1 => ScanType::Progressive,
        2 => ScanType::Interlace,
        3 => ScanType::InterlaceComplementary,
        _ => unreachable!(),
    };
    ci.color_description_present = gb.get_bit() != 0;
    ci.chroma_sample_position_present = gb.get_bit() != 0;
    ci.aspect_ratio_info_present = gb.get_bit() != 0;
    ci.timing_info_present = gb.get_bit() != 0;
    ci.extension_present = gb.get_bit() != 0;
    let _ = gb.get_bit(); // reserved

    if ci.color_description_present {
        let desc_type = gb.get_golomb(2);
        if desc_type > 127 {
            return Err(TealdustError::InvalidObu);
        }
        ci.color.desc_type = match desc_type {
            0 => ColorDescription::Explicit,
            1 => ColorDescription::Bt709Sdr,
            2 => ColorDescription::Bt2100Pq,
            3 => ColorDescription::Bt2100Hlg,
            4 => ColorDescription::Srgb,
            5 => ColorDescription::SrgbSycc,
            _ => ColorDescription::Explicit, // unknown → treat as explicit with unknown values
        };
        match ci.color.desc_type {
            ColorDescription::Explicit => {
                if desc_type == 0 {
                    ci.color.pri = u8_to_color_pri(gb.get_bits(8) as u8);
                    ci.color.trc = u8_to_trc(gb.get_bits(8) as u8);
                    ci.color.mtrx = u8_to_mc(gb.get_bits(8) as u8);
                } else {
                    ci.color.pri = ColorPrimaries::Unknown;
                    ci.color.trc = TransferCharacteristics::Unknown;
                    ci.color.mtrx = MatrixCoefficients::Unknown;
                }
            }
            ColorDescription::Bt709Sdr => {
                ci.color.pri = ColorPrimaries::Bt709;
                ci.color.trc = TransferCharacteristics::Bt709;
                // AVM: CP 1, TC 1, MC 1 (dav2d 60126fd149).
                ci.color.mtrx = MatrixCoefficients::Bt709;
            }
            ColorDescription::Bt2100Pq => {
                ci.color.pri = ColorPrimaries::Bt2020;
                ci.color.trc = TransferCharacteristics::Smpte2084;
                ci.color.mtrx = MatrixCoefficients::Bt2020Ncl;
            }
            ColorDescription::Bt2100Hlg => {
                ci.color.pri = ColorPrimaries::Bt2020;
                // AVM: CP 9, TC 18 (HLG), MC 9.
                ci.color.trc = TransferCharacteristics::Hlg;
                ci.color.mtrx = MatrixCoefficients::Bt2020Ncl;
            }
            ColorDescription::Srgb => {
                ci.color.pri = ColorPrimaries::Bt709;
                ci.color.trc = TransferCharacteristics::Srgb;
                ci.color.mtrx = MatrixCoefficients::Identity;
            }
            ColorDescription::SrgbSycc => {
                ci.color.pri = ColorPrimaries::Bt709;
                ci.color.trc = TransferCharacteristics::Srgb;
                ci.color.mtrx = MatrixCoefficients::Bt470Bg;
            }
        }
        ci.color.range = gb.get_bit() as u8;
    } else {
        ci.color.pri = ColorPrimaries::Unknown;
        ci.color.trc = TransferCharacteristics::Unknown;
        ci.color.mtrx = MatrixCoefficients::Unknown;
    }

    if ci.chroma_sample_position_present {
        ci.chr[0] = u32_to_chr(gb.get_vlc());
        ci.chr[1] = if ci.scan_type == ScanType::Progressive {
            ci.chr[0]
        } else {
            u32_to_chr(gb.get_vlc())
        };
    } else {
        ci.chr[0] = ChromaSamplePosition::Unknown;
        ci.chr[1] = ChromaSamplePosition::Unknown;
    }

    if ci.aspect_ratio_info_present {
        let sar_type = gb.get_bits(8) as u8;
        match sar_type {
            0 => ci.sar.sar_type = AspectRatio::Unknown,
            1 => {
                ci.sar.sar_type = AspectRatio::Sar1_1;
                ci.sar.w = 1;
                ci.sar.h = 1;
            }
            2 => {
                ci.sar.sar_type = AspectRatio::Sar12_11;
                ci.sar.w = 12;
                ci.sar.h = 11;
            }
            3 => {
                ci.sar.sar_type = AspectRatio::Sar10_11;
                ci.sar.w = 10;
                ci.sar.h = 11;
            }
            4 => {
                ci.sar.sar_type = AspectRatio::Sar16_11;
                ci.sar.w = 16;
                ci.sar.h = 11;
            }
            5 => {
                ci.sar.sar_type = AspectRatio::Sar40_33;
                ci.sar.w = 40;
                ci.sar.h = 33;
            }
            6 => {
                ci.sar.sar_type = AspectRatio::Sar24_11;
                ci.sar.w = 24;
                ci.sar.h = 11;
            }
            7 => {
                ci.sar.sar_type = AspectRatio::Sar20_11;
                ci.sar.w = 20;
                ci.sar.h = 11;
            }
            8 => {
                ci.sar.sar_type = AspectRatio::Sar32_11;
                ci.sar.w = 32;
                ci.sar.h = 11;
            }
            9 => {
                ci.sar.sar_type = AspectRatio::Sar80_33;
                ci.sar.w = 80;
                ci.sar.h = 33;
            }
            10 => {
                ci.sar.sar_type = AspectRatio::Sar18_11;
                ci.sar.w = 18;
                ci.sar.h = 11;
            }
            11 => {
                ci.sar.sar_type = AspectRatio::Sar15_11;
                ci.sar.w = 15;
                ci.sar.h = 11;
            }
            12 => {
                ci.sar.sar_type = AspectRatio::Sar64_33;
                ci.sar.w = 64;
                ci.sar.h = 33;
            }
            13 => {
                ci.sar.sar_type = AspectRatio::Sar160_99;
                ci.sar.w = 160;
                ci.sar.h = 99;
            }
            14 => {
                ci.sar.sar_type = AspectRatio::Sar4_3;
                ci.sar.w = 4;
                ci.sar.h = 3;
            }
            15 => {
                ci.sar.sar_type = AspectRatio::Sar3_2;
                ci.sar.w = 3;
                ci.sar.h = 2;
            }
            16 => {
                ci.sar.sar_type = AspectRatio::Sar2_1;
                ci.sar.w = 2;
                ci.sar.h = 1;
            }
            255 => {
                ci.sar.sar_type = AspectRatio::Explicit;
                ci.sar.w = gb.get_vlc();
                ci.sar.h = gb.get_vlc();
            }
            // 17–254 are reserved by the spec; treat as unspecified rather than
            // hard-failing so real-world encoders that emit reserved SAR values
            // still decode successfully.
            _ => {
                ci.sar.sar_type = AspectRatio::Unknown;
            }
        }
    }

    if ci.timing_info_present {
        ci.timing.num_units_in_display_tick = gb.get_bits(32);
        ci.timing.time_scale = gb.get_bits(32);
        if ci.timing.num_units_in_display_tick == 0 || ci.timing.time_scale == 0 {
            return Err(TealdustError::InvalidContentInterpretation);
        }
        ci.timing.equal_elemental_interval = gb.get_bit() as u8;
        if ci.timing.equal_elemental_interval != 0 {
            let t = gb.get_vlc();
            if t == u32::MAX {
                return Err(TealdustError::InvalidContentInterpretation);
            }
            ci.timing.num_ticks_per_elemental_duration = t + 1;
        }
    }

    if gb.has_error() {
        return Err(TealdustError::InvalidContentInterpretation);
    }

    Ok(())
}

fn u8_to_color_pri(v: u8) -> ColorPrimaries {
    match v {
        1 => ColorPrimaries::Bt709,
        2 => ColorPrimaries::Unknown,
        4 => ColorPrimaries::Bt470M,
        5 => ColorPrimaries::Bt470Bg,
        6 => ColorPrimaries::Bt601,
        7 => ColorPrimaries::Smpte240,
        8 => ColorPrimaries::Film,
        9 => ColorPrimaries::Bt2020,
        10 => ColorPrimaries::Xyz,
        11 => ColorPrimaries::Smpte431,
        12 => ColorPrimaries::Smpte432,
        22 => ColorPrimaries::Ebu3213,
        _ => ColorPrimaries::Unknown,
    }
}

fn u8_to_trc(v: u8) -> TransferCharacteristics {
    match v {
        1 => TransferCharacteristics::Bt709,
        2 => TransferCharacteristics::Unknown,
        4 => TransferCharacteristics::Bt470M,
        5 => TransferCharacteristics::Bt470Bg,
        6 => TransferCharacteristics::Bt601,
        7 => TransferCharacteristics::Smpte240,
        8 => TransferCharacteristics::Linear,
        9 => TransferCharacteristics::Log100,
        10 => TransferCharacteristics::Log100Sqrt10,
        11 => TransferCharacteristics::Iec61966,
        12 => TransferCharacteristics::Bt1361,
        13 => TransferCharacteristics::Srgb,
        14 => TransferCharacteristics::Bt2020_10Bit,
        15 => TransferCharacteristics::Bt2020_12Bit,
        16 => TransferCharacteristics::Smpte2084,
        17 => TransferCharacteristics::Smpte428,
        18 => TransferCharacteristics::Hlg,
        _ => TransferCharacteristics::Unknown,
    }
}

fn u8_to_mc(v: u8) -> MatrixCoefficients {
    match v {
        0 => MatrixCoefficients::Identity,
        1 => MatrixCoefficients::Bt709,
        2 => MatrixCoefficients::Unknown,
        4 => MatrixCoefficients::Fcc,
        5 => MatrixCoefficients::Bt470Bg,
        6 => MatrixCoefficients::Bt601,
        7 => MatrixCoefficients::Smpte240,
        8 => MatrixCoefficients::YCgCo,
        9 => MatrixCoefficients::Bt2020Ncl,
        10 => MatrixCoefficients::Bt2020Cl,
        11 => MatrixCoefficients::Smpte2085,
        12 => MatrixCoefficients::ChromatNcl,
        13 => MatrixCoefficients::ChromatCl,
        14 => MatrixCoefficients::Ictcp,
        15 => MatrixCoefficients::IptC2,
        16 => MatrixCoefficients::YcgcoRe,
        17 => MatrixCoefficients::YcgcoRo,
        _ => MatrixCoefficients::Unknown,
    }
}

fn u32_to_chr(v: u32) -> ChromaSamplePosition {
    match v {
        0 => ChromaSamplePosition::Left,
        1 => ChromaSamplePosition::Center,
        2 => ChromaSamplePosition::TopLeft,
        3 => ChromaSamplePosition::Top,
        4 => ChromaSamplePosition::BottomLeft,
        5 => ChromaSamplePosition::Bottom,
        _ => ChromaSamplePosition::Unknown,
    }
}

pub fn read_frame_size(
    hdr: &mut FrameHeader,
    seqhdr: &SequenceHeader,
    refs: &[RefState; 8],
    gb: &mut GetBits,
) -> Result<()> {
    if hdr.frame_size_override != 0 && hdr.frame_type == FrameType::Inter {
        for i in 0..hdr.n_ref_frames as usize {
            if gb.get_bit() != 0 {
                let refhdr = ref_slot(refs, hdr.refidx[i] as i32)?
                    .p
                    .frame_hdr
                    .as_ref()
                    .ok_or(TealdustError::InvalidReferenceFrame)?;
                hdr.width = refhdr.width;
                hdr.height = refhdr.height;
                return Ok(());
            }
        }
    }
    if hdr.frame_size_override != 0 {
        hdr.width = gb.get_bits(seqhdr.width_n_bits as i32) as i32 + 1;
        hdr.height = gb.get_bits(seqhdr.height_n_bits as i32) as i32 + 1;
        // The field width (ceil(log2(max))) can encode a value past the
        // sequence maximum; the spec requires width <= max_width and
        // height <= max_height. Reject otherwise so an over-large dimension
        // cannot flow into downstream buffer sizing.
        if hdr.width > seqhdr.max_width || hdr.height > seqhdr.max_height {
            return Err(TealdustError::InvalidFrameHeader);
        }
    } else if let Some(m) = hdr.mfh.filter(|m| m.frame_size_present) {
        // AVM read_frame_size: the MFH's frame size replaces the maximum.
        if m.width > seqhdr.max_width || m.height > seqhdr.max_height {
            return Err(TealdustError::InvalidFrameHeader);
        }
        hdr.width = m.width;
        hdr.height = m.height;
    } else {
        hdr.width = seqhdr.max_width;
        hdr.height = seqhdr.max_height;
    }
    Ok(())
}

pub fn get_ref_frames(
    hdr: &mut FrameHeader,
    seqhdr: &SequenceHeader,
    refs: &[RefState; 8],
    have_resolution: bool,
    allowed_slots: u8,
) -> i32 {
    struct Score {
        score: i32,
        poc: u8,
        pocdiff: i8,
        qidx: u16,
        mlayer: u8,
    }
    let mut ref_info: [Score; 8] = std::array::from_fn(|_| Score {
        score: 0,
        poc: 0,
        pocdiff: 0,
        qidx: 0,
        mlayer: 0,
    });
    let mut sort_idx = [0u8; 8];
    let mut n_refs = 0i32;
    let mut have_fwd_refs = false;
    let poc = hdr.frame_offset as i32;
    let nbits = seqhdr.order_hint_n_bits as i32;

    for n in 0..8 {
        if have_fwd_refs {
            break;
        }
        if allowed_slots & (1 << n) == 0 {
            continue;
        }
        if let Some(refhdr) = refs[n].p.frame_hdr.as_ref() {
            have_fwd_refs = get_poc_diff(nbits, poc, refhdr.frame_offset as i32) < 0;
        }
    }

    let mlayer = hdr.mlayer_id as i32;
    let tlayer = hdr.tlayer_id as i32;
    let w = hdr.width;
    let h = hdr.height;
    let mut minq = 512i32;
    let mut maxq = -1i32;
    let mut last_refhdr_ptr: Option<*const FrameHeader> = None;

    for n in 0..8usize {
        // AVM init_ref_map_pair `use_olk_tu_ref_only`: a frame that shares the
        // open-loop key frame's TU may only use the OLK-TU slots.
        if allowed_slots & (1 << n) == 0 {
            continue;
        }
        let refhdr_arc = match refs[n].p.frame_hdr.as_ref() {
            Some(fh) => fh,
            None => continue,
        };
        let refhdr_ptr = Arc::as_ptr(refhdr_arc);
        if last_refhdr_ptr == Some(refhdr_ptr) {
            continue;
        }
        let refhdr = refhdr_arc.as_ref();

        if seqhdr.tlayer_dependency_present {
            if seqhdr.tlayer_dependencies[mlayer as usize][tlayer as usize]
                & (1 << refhdr.tlayer_id)
                == 0
            {
                continue;
            }
        } else if tlayer < refhdr.tlayer_id as i32 {
            continue;
        }

        let ref_mlayer = refhdr.mlayer_id;
        if seqhdr.mlayer_dependency_present {
            if seqhdr.mlayer_dependencies[mlayer as usize] & (1 << ref_mlayer) == 0 {
                continue;
            }
        } else if mlayer < ref_mlayer as i32 {
            continue;
        }

        if have_resolution
            && (2 * w < refhdr.width
                || 2 * h < refhdr.height
                || w > 16 * refhdr.width
                || h > 16 * refhdr.height)
        {
            continue;
        }

        let ref_poc = refhdr.frame_offset;
        let pocdiff = get_poc_diff(nbits, poc, ref_poc as i32) as i8;
        let ref_qidx = refhdr.quant.yac;
        let res_ratio = -(ulog2((refhdr.width * refhdr.height) as u32) as i8);
        let tdist = (pocdiff as i32).abs() + mlayer - ref_mlayer as i32;
        let mut score = if have_fwd_refs {
            tdist << 6
        } else {
            128 - (128 >> imin(tdist, 6)) + imax(tdist - 6, 0)
        };
        score += res_ratio as i32 * (1 << 5) + ref_qidx as i32;

        ref_info[n] = Score {
            score,
            poc: ref_poc,
            pocdiff,
            qidx: ref_qidx,
            mlayer: ref_mlayer,
        };

        let mut m = 0usize;
        while m < n_refs as usize {
            let r2 = &ref_info[sort_idx[m] as usize];
            if score == r2.score && ref_poc == r2.poc && ref_mlayer == r2.mlayer {
                break;
            }
            m += 1;
        }
        if (m as i32) < n_refs {
            continue;
        }

        maxq = imax(ref_qidx as i32, maxq);
        minq = imin(ref_qidx as i32, minq);

        while m > 0 {
            let idx = sort_idx[m - 1] as usize;
            if ref_info[idx].score <= score {
                break;
            }
            sort_idx[m] = idx as u8;
            m -= 1;
        }
        sort_idx[m] = n as u8;
        n_refs += 1;
        last_refhdr_ptr = Some(refhdr_ptr);
    }

    if n_refs == 8 {
        let q_thr = (maxq + minq + 1) >> 1;
        let mut maxpocdiff = [0i32; 2];
        let mut num = [0i32; 2];
        // 7: nothing is dropped when every candidate shares the frame's POC
        // (AVM get_unmapped_ref returns INVALID_IDX).
        let mut furthest_idx = [7usize; 2];
        for n in 0..8usize {
            let r = &ref_info[sort_idx[n] as usize];
            if (r.qidx as i32) < q_thr {
                continue;
            }
            if r.pocdiff > 0 {
                if (r.pocdiff as i32) > maxpocdiff[0] {
                    maxpocdiff[0] = r.pocdiff as i32;
                    furthest_idx[0] = n;
                }
                num[0] += 1;
            } else if r.pocdiff < 0 {
                if (r.pocdiff as i32) < maxpocdiff[1] {
                    maxpocdiff[1] = r.pocdiff as i32;
                    furthest_idx[1] = n;
                }
                num[1] += 1;
            }
        }
        let idx = if num[0] > num[1] {
            furthest_idx[0]
        } else if num[0] < num[1] {
            furthest_idx[1]
        } else {
            furthest_idx[if maxpocdiff[0] < -maxpocdiff[1] { 1 } else { 0 }]
        };
        if idx < 7 {
            sort_idx.copy_within(idx + 1..8, idx);
            sort_idx[7] = idx as u8;
        }
    }

    let n_total = imin(7, n_refs);
    for (dst, &src) in hdr.refidx.iter_mut().zip(&sort_idx[..n_total as usize]) {
        *dst = src as i8;
    }

    n_total
}

pub fn find_tip_ref_frames(
    hdr: &mut FrameHeader,
    seqhdr: &SequenceHeader,
    refs: &[RefState; 8],
) -> Result<()> {
    let n_refs = hdr.n_ref_frames as usize;
    // n_refs >= 2 is required to pick two TIP references; the index arithmetic
    // below underflows for 0 and is degenerate for 1.
    if n_refs < 2 {
        hdr.tip.reference[0] = 0;
        hdr.tip.reference[1] = 0;
        return Ok(());
    }

    let poc = hdr.frame_offset as i32;
    let nbits = seqhdr.order_hint_n_bits as i32;
    let mut order = [0u8; 7];
    let mut refpoc = [0i32; 7];
    let mut n_past = 0usize;
    let mut n_future = 0usize;

    // AVM: sort refs by POC with an exchange sort (same-POC refs keep AVM's
    // order), count past and future refs (same-POC refs are neither).
    for n in 0..n_refs {
        refpoc[n] = ref_slot(refs, hdr.refidx[n] as i32)?
            .p
            .frame_hdr
            .as_ref()
            .ok_or(TealdustError::InvalidReferenceFrame)?
            .frame_offset as i32;
        let dist = get_poc_diff(nbits, refpoc[n], poc);
        n_past += (dist < 0) as usize;
        n_future += (dist > 0) as usize;
        let mut cur = n as u8;
        for m in 0..n {
            if get_poc_diff(nbits, refpoc[cur as usize], refpoc[order[m] as usize]) < 0 {
                std::mem::swap(&mut order[m], &mut cur);
            }
        }
        order[n] = cur;
    }

    let (r0, r1) = if n_past != 0 && n_future != 0 {
        // temporally mixed: the closest past ref and the next one
        (order[n_past - 1], order[n_past])
    } else if n_past >= 2 {
        // the nearest two past refs
        (order[n_past - 1], order[n_past - 2])
    } else {
        // all in the future (or at the same POC): the nearest (first) two
        (order[0], order[1])
    };
    hdr.tip.reference[0] = r0 as i8;
    hdr.tip.reference[1] = r1 as i8;

    // AVM tip_mode_legal_check: TIP needs refs on both sides or two past ones,
    // unscaled TIP refs, and motion vectors in at least one of them.
    if hdr.tip.frame_mode != 0 {
        if hdr.has_bothside_refs == 0 && n_past < 2 {
            return Err(TealdustError::InvalidFrameHeader);
        }
        let mut any_motion = false;
        for r in [r0, r1] {
            let refhdr = ref_slot(refs, hdr.refidx[r as usize] as i32)?
                .p
                .frame_hdr
                .as_ref()
                .ok_or(TealdustError::InvalidReferenceFrame)?;
            if refhdr.width != hdr.width || refhdr.height != hdr.height {
                return Err(TealdustError::InvalidFrameHeader);
            }
            any_motion |= refhdr.is_inter_or_switch();
        }
        if !any_motion {
            return Err(TealdustError::InvalidFrameHeader);
        }
    }
    Ok(())
}

pub fn derive_pri_sec_ref(
    hdr: &FrameHeader,
    seqhdr: &SequenceHeader,
    refs: &[RefState; 8],
) -> [i32; 2] {
    // AVM `choose_primary_secondary_ref_frame` (pred_common.c): rank by qindex
    // difference, then `is_ref_better` (POC distance biased by twice the log2
    // pixel-count ratio, so a lower-resolution ref must be closer to win).
    #[derive(Clone, Copy)]
    struct Cand {
        idx: i32,
        qdiff: i32,
        poc: i32,
        res_log2: i32,
    }
    const NONE: Cand = Cand {
        idx: -1,
        qdiff: i32::MAX,
        poc: -1,
        res_log2: -1,
    };
    let qidx = hdr.quant.yac as i32;
    let poc = hdr.frame_offset as i32;
    let nbits = seqhdr.order_hint_n_bits as i32;
    let is_ref_better = |ref_poc: i32, res_ratio_log2: i32, best_poc: i32| -> bool {
        let d0 = get_poc_diff(nbits, poc, ref_poc).abs();
        let d1 = get_poc_diff(nbits, poc, best_poc).abs();
        let v = (d0 - d1) + res_ratio_log2 * 2;
        v < 0 || (v == 0 && get_poc_diff(nbits, ref_poc, best_poc) > 0)
    };
    let mut pri = NONE;
    let mut sec = NONE;

    for i in 0..hdr.n_ref_frames as usize {
        let refhdr = match ref_slot(refs, hdr.refidx[i] as i32)
            .ok()
            .and_then(|r| r.p.frame_hdr.as_ref())
        {
            Some(fh) => fh,
            None => continue,
        };
        // Only the first slot holding a frame is a candidate (AVM
        // init_ref_map_pair frees the later ones).
        if refs[..hdr.refidx[i] as usize]
            .iter()
            .any(|r| r.p.frame_hdr.as_ref().is_some_and(|h| Arc::ptr_eq(h, refhdr)))
        {
            continue;
        }
        // only inter frames (not key, intra-only or S-frames) seed the CDFs
        if refhdr.frame_type != FrameType::Inter {
            continue;
        }
        let qdiff = (refhdr.quant.yac as i32 - qidx).abs();
        let ref_poc = refhdr.frame_offset as i32;
        let pixels = (refhdr.width.max(1) as u32).wrapping_mul(refhdr.height.max(1) as u32);
        let cand = Cand {
            idx: i as i32,
            qdiff,
            poc: ref_poc,
            res_log2: ulog2(pixels.max(1)),
        };
        if qdiff < pri.qdiff
            || (qdiff == pri.qdiff && is_ref_better(ref_poc, pri.res_log2 - cand.res_log2, pri.poc))
        {
            sec = pri;
            pri = cand;
        } else if qdiff < sec.qdiff
            || (qdiff == sec.qdiff && is_ref_better(ref_poc, sec.res_log2 - cand.res_log2, sec.poc))
        {
            sec = cand;
        }
    }

    let none = PRIMARY_REF_NONE as i32;
    [
        if pri.idx != -1 { pri.idx } else { none },
        if sec.idx != -1 { sec.idx } else { none },
    ]
}

fn u32_to_obu_type(v: u32) -> Option<ObuType> {
    match v {
        1 => Some(ObuType::SeqHdr),
        2 => Some(ObuType::Td),
        3 => Some(ObuType::MultiFrameHdr),
        4 => Some(ObuType::ClosedLoopKf),
        5 => Some(ObuType::OpenLoopKf),
        6 => Some(ObuType::LeadingTileGrp),
        7 => Some(ObuType::TileGrp),
        8 => Some(ObuType::Metadata),
        9 => Some(ObuType::MetadataGrp),
        10 => Some(ObuType::Switch),
        11 => Some(ObuType::LeadingSef),
        12 => Some(ObuType::Sef),
        13 => Some(ObuType::LeadingTip),
        14 => Some(ObuType::Tip),
        15 => Some(ObuType::BufRmTiming),
        16 => Some(ObuType::LayerCfgRec),
        17 => Some(ObuType::AtlasSeg),
        18 => Some(ObuType::OpPtSet),
        19 => Some(ObuType::Bridge),
        20 => Some(ObuType::Msdo),
        21 => Some(ObuType::Ras),
        22 => Some(ObuType::Qm),
        23 => Some(ObuType::Fgm),
        24 => Some(ObuType::ContentInterp),
        25 => Some(ObuType::Padding),
        _ => None,
    }
}

pub fn parse_obus(c: &mut DecoderContext, data: &[u8]) -> Result<usize> {
    use crate::levels::ObuMetaType;

    let mut hdr_gb = GetBits::new(data);

    let len = hdr_gb.get_uleb128() as usize;
    hdr_gb.bytealign();
    if hdr_gb.has_error() || len > hdr_gb.remaining_bytes() {
        return Err(TealdustError::InvalidObu);
    }
    let body_start = hdr_gb.byte_pos();
    let total_consumed = body_start + len;

    let body = &data[body_start..body_start + len];
    let mut gb = GetBits::new(if body.is_empty() { &[0u8] } else { body });

    let has_extension = gb.get_bit() != 0;
    let obu_type_raw = gb.get_bits(5);
    let tlayer_id = gb.get_bits(2) as i32;

    let mut mlayer_id = 0i32;
    let mut xlayer_id = 0i32;
    if has_extension {
        mlayer_id = gb.get_bits(3) as i32;
        xlayer_id = gb.get_bits(5) as i32;
    }

    if gb.has_error() {
        return Err(TealdustError::InvalidObu);
    }

    let obu_type = u32_to_obu_type(obu_type_raw);

    // skip OBUs not belonging to selected operating point
    if obu_type != Some(ObuType::SeqHdr)
        && obu_type != Some(ObuType::Td)
        && has_extension
        && c.operating_point_idc != 0
    {
        return Ok(total_consumed);
    }

    match obu_type {
        Some(ObuType::SeqHdr) => {
            let seq_hdr = parse_seq_hdr(&mut gb, c.strict_std_compliance)?;

            c.operating_point_idc = 0;
            let spatial_mask = c.operating_point_idc >> 8;
            c.max_spatial_id = if spatial_mask != 0 {
                ulog2(spatial_mask)
            } else {
                0
            };

            if c.seq_hdr.is_none() {
                c.frame_hdr = None;
            } else if c.seq_hdr.as_ref().is_none_or(|old| **old != seq_hdr) {
                c.frame_hdr = None;
                c.mfh = [None; crate::headers::MAX_MFH_NUM];
                c.qm_list = Default::default();
                c.qm_protected = 0;
                c.content_light = None;
                c.mastering_display = None;
                // Output frames still waiting to be shown before the refs go
                // (dav2d 28e39df9bc).
                crate::output_order::flush_remaining(c);
                for i in 0..8 {
                    c.refs[i] = RefState::default();
                    c.fgm[i] = None;
                }
                c.ci = None;
            }
            c.seq_hdr = Some(Arc::new(seq_hdr));
        }

        Some(
            ObuType::OpenLoopKf
            | ObuType::ClosedLoopKf
            | ObuType::LeadingTileGrp
            | ObuType::TileGrp
            | ObuType::Switch
            | ObuType::LeadingSef
            | ObuType::Sef
            | ObuType::LeadingTip
            | ObuType::Tip
            | ObuType::Bridge
            | ObuType::Ras,
        ) => {
            let obu_type = obu_type.unwrap();
            let seqhdr = c
                .seq_hdr
                .as_ref()
                .ok_or(TealdustError::MissingSequenceHeader)?
                .clone();

            if tlayer_id > seqhdr.max_tlayer_id as i32 || mlayer_id > seqhdr.max_mlayer_id as i32 {
                return Err(TealdustError::InvalidObu);
            }

            // Header-only OBUs carry no first-tile-group bit and no tiles.
            let hdr_only = matches!(
                obu_type,
                ObuType::Sef
                    | ObuType::LeadingSef
                    | ObuType::Tip
                    | ObuType::LeadingTip
                    | ObuType::Bridge
            );
            let first_tile = hdr_only || gb.get_bit() != 0;
            let first_vcl = !c.seen_vcl_in_tu;
            c.seen_vcl_in_tu = true;

            if first_tile {
                // AVM DPB handling around open-loop key frames (OLK).
                let regular_non_olk = matches!(
                    obu_type,
                    ObuType::Sef
                        | ObuType::Tip
                        | ObuType::Switch
                        | ObuType::Ras
                        | ObuType::Bridge
                        | ObuType::TileGrp
                );
                match obu_type {
                    ObuType::ClosedLoopKf => {
                        if first_vcl {
                            // A CLK starting a TU empties the reference map.
                            for i in 0..8 {
                                crate::output_order::output_before_overwrite(c, i);
                                c.refs[i] = Default::default();
                            }
                            c.olk_refresh = [-1; 8];
                            c.olk_co_vcl_refresh = [-1; 8];
                        }
                        c.olk_encountered = false;
                    }
                    ObuType::OpenLoopKf => {
                        if c.olk_encountered && first_vcl {
                            reset_buffers_other_than_olk(c);
                        }
                        c.olk_encountered = true;
                    }
                    _ if regular_non_olk && c.olk_encountered && first_vcl => {
                        reset_buffers_other_than_olk(c);
                        c.olk_encountered = false;
                    }
                    _ => {}
                }
                let olk_tu_only = c.olk_encountered && regular_non_olk && !first_vcl;
                let allowed_slots = if olk_tu_only {
                    c.olk_refresh
                        .iter()
                        .chain(c.olk_co_vcl_refresh.iter())
                        .filter(|&&f| f >= 0)
                        .fold(0u8, |m, &f| m | f as u8)
                } else {
                    0xff
                };
                let hdr_start = gb.bit_pos();
                let fgm_mask = if c.strict_std_compliance {
                    (0..8).fold(0u8, |m, i| m | (c.fgm[i].is_some() as u8) << i)
                } else {
                    0xff
                };
                let st = FrameHdrState {
                    mfh: &c.mfh,
                    allowed_slots,
                    tlayer_id: tlayer_id as u8,
                    mlayer_id: mlayer_id as u8,
                    xlayer_id: xlayer_id as u8,
                    fgm_mask,
                    invalid_refs: &mut c.invalid_refs,
                };
                let hdr = parse_frame_hdr(&seqhdr, &c.refs, st, obu_type, &mut gb)?;
                let ml = (mlayer_id as usize).min(7);
                if obu_type == ObuType::OpenLoopKf {
                    c.olk_refresh[ml] = hdr.refresh_frame_flags as i16;
                }
                if olk_tu_only {
                    let co = &mut c.olk_co_vcl_refresh[ml];
                    *co = (*co).max(0) | hdr.refresh_frame_flags as i16;
                }
                // AVM reset_qm_list: key frames starting a TU, RAS frames and
                // restricted switch frames return the QM levels not signalled
                // in this TU to the predefined matrices.
                let qm_reset = match obu_type {
                    ObuType::ClosedLoopKf | ObuType::OpenLoopKf => first_vcl,
                    ObuType::Ras => true,
                    ObuType::Switch => hdr.restricted_prediction_switch != 0,
                    _ => false,
                };
                if qm_reset {
                    for (i, set) in c.qm_list.iter_mut().enumerate() {
                        if c.qm_protected & (1 << i) == 0 {
                            *set = Default::default();
                        }
                    }
                }
                c.frame_hdr = Some(Arc::new(hdr));
                c.frame_hdr_bits = gb.bit_pos() - hdr_start;
                c.tile.clear();
                c.n_tile_data = 0;
                c.n_tiles = 0;
            } else {
                // A later tile group of the frame whose header we already have;
                // it may repeat that header verbatim (AVM skips it by size).
                if c.frame_hdr.is_none() || c.n_tiles == 0 {
                    return Err(TealdustError::InvalidTileInfo);
                }
                if gb.get_bit() != 0 {
                    gb.skip_bits(c.frame_hdr_bits);
                }
            }

            if hdr_only {
                check_trailing_bits(&mut gb, c.strict_std_compliance)?;
            }

            if let Some(ref fh) = c.frame_hdr {
                if c.frame_size_limit > 0
                    && (fh.width as u64) * (fh.height as u64) > c.frame_size_limit as u64
                {
                    c.frame_hdr = None;
                    return Err(TealdustError::FrameTooLarge);
                }
            }

            if hdr_only {
                // frame header only OBU, no tile data
            } else {
                let fh = c
                    .frame_hdr
                    .as_ref()
                    .ok_or(TealdustError::MissingFrameHeader)?
                    .clone();
                let mut tg = TileGroup {
                    data: Vec::new(),
                    start: 0,
                    end: 0,
                };
                parse_tile_hdr(&fh, &mut tg, &mut gb)?;
                gb.bytealign();
                if gb.has_error() {
                    return Err(TealdustError::InvalidTileInfo);
                }
                let rem = gb.remaining_slice();
                tg.data
                    .try_reserve_exact(rem.len())
                    .map_err(|_| TealdustError::OutOfMemory)?;
                tg.data.extend_from_slice(rem);

                if tg.start > tg.end || tg.start != c.n_tiles {
                    c.tile.clear();
                    c.n_tile_data = 0;
                    c.n_tiles = 0;
                    return Err(TealdustError::InvalidTileInfo);
                }
                c.n_tiles += 1 + tg.end - tg.start;
                c.tile
                    .try_reserve_exact(1)
                    .map_err(|_| TealdustError::OutOfMemory)?;
                c.tile.push(tg);
                c.n_tile_data += 1;
            }
        }

        Some(ObuType::Fgm) => {
            let seqhdr = c
                .seq_hdr
                .as_ref()
                .ok_or(TealdustError::MissingSequenceHeader)?
                .clone();
            let fgm = parse_fgm_hdr(&mut gb, seqhdr.layout)?;
            check_trailing_bits(&mut gb, c.strict_std_compliance)?;
            for (i, entry) in fgm.into_iter().enumerate() {
                if entry.is_some() {
                    c.fgm[i] = entry;
                }
            }
        }

        Some(ObuType::MultiFrameHdr) => {
            // AVM av2_read_multi_frame_header. The extension flag and any
            // extension data that follow are skipped with the OBU, and only
            // checked in strict mode.
            let seq_id = gb.get_vlc();
            let id_minus_1 = gb.get_vlc() as usize;
            if seq_id >= 16 || id_minus_1 >= crate::headers::MAX_MFH_NUM - 1 || gb.has_error() {
                return Err(TealdustError::InvalidObu);
            }
            let mut m = crate::headers::MfhParams {
                seq_id,
                ..Default::default()
            };
            m.frame_size_present = gb.get_bit() != 0;
            if m.frame_size_present {
                let wbits = gb.get_bits(4) as i32 + 1;
                let hbits = gb.get_bits(4) as i32 + 1;
                m.width = gb.get_bits(wbits) as i32 + 1;
                m.height = gb.get_bits(hbits) as i32 + 1;
            }
            m.db_update = gb.get_bit() != 0;
            if m.db_update {
                for f in m.db_apply.iter_mut() {
                    *f = gb.get_bit() != 0;
                }
            }
            m.seg_info_present = gb.get_bit() != 0;
            if m.seg_info_present {
                m.seg_ext = gb.get_bit() != 0;
                m.seg_adaptive = gb.get_bit() != 0;
                parse_seg_info(&mut m.seg_d, &mut gb, 8 << m.seg_ext as usize);
            }
            if gb.has_error() {
                return Err(TealdustError::InvalidObu);
            }
            if c.strict_std_compliance {
                if gb.get_bit() != 0 && !gb.skip_extension() {
                    return Err(TealdustError::InvalidObu);
                }
                check_trailing_bits(&mut gb, true)?;
            }
            c.mfh[id_minus_1 + 1] = Some(m);
        }

        Some(ObuType::ContentInterp) => {
            let mut ci = ContentInterpretation::default();
            parse_ci_hdr(&mut ci, &mut gb)?;
            check_trailing_bits(&mut gb, c.strict_std_compliance)?;
            c.ci = Some(ci);
        }

        Some(ObuType::Metadata) => {
            // AVM read_metadata_short: metadata_is_suffix and muh_layer_idc,
            // muh_cancel_flag, muh_persistence_idc, then the type. Layers and
            // persistence aren't tracked.
            gb.get_bits(4);
            let cancel = gb.get_bit() != 0;
            gb.get_bits(3);
            let meta_type = gb.get_uleb128();
            if gb.has_error() {
                return Err(TealdustError::InvalidObu);
            }
            if cancel {
                if meta_type == ObuMetaType::HdrCll as u32 {
                    c.content_light = None;
                } else if meta_type == ObuMetaType::HdrMdcv as u32 {
                    c.mastering_display = None;
                }
                return Ok(total_consumed);
            }
            match meta_type {
                v if v == ObuMetaType::HdrCll as u32 => {
                    let cll = parse_cll(&mut gb);
                    check_trailing_bits(&mut gb, c.strict_std_compliance)?;
                    c.content_light = Some(cll);
                }
                v if v == ObuMetaType::HdrMdcv as u32 => {
                    let md = parse_mdcv(&mut gb);
                    check_trailing_bits(&mut gb, c.strict_std_compliance)?;
                    c.mastering_display = Some(md);
                }
                _ => {} // ignore unknown metadata
            }
        }

        Some(ObuType::Td) => {
            c.seen_vcl_in_tu = false;
            c.qm_protected = 0;
        }

        Some(ObuType::Qm) => {
            // AVM read_qm_obu / read_qm_data.
            let bitmap = gb.get_bits(crate::quantizer::NUM_CUSTOM_QMS as i32) as u16;
            let num_planes = if gb.get_bit() != 0 { 3 } else { 1 };
            if bitmap == 0 {
                c.qm_list = Default::default();
                c.qm_protected = (1 << crate::quantizer::NUM_CUSTOM_QMS) - 1;
            } else {
                for id in 0..crate::quantizer::NUM_CUSTOM_QMS {
                    if bitmap & (1 << id) == 0 {
                        continue;
                    }
                    c.qm_protected |= 1 << id;
                    let set = parse_qm_set(&mut gb, num_planes)?;
                    c.qm_list[id] = set;
                }
            }
            if gb.has_error() {
                return Err(TealdustError::InvalidObu);
            }
        }

        Some(ObuType::Padding) => {
            // ignore
        }

        _ => {
            // unknown OBU type — ignore
        }
    }

    // post-processing: check if frame is ready to submit
    if c.seq_hdr.is_some() && c.frame_hdr.is_some() {
        let fh = c.frame_hdr.as_ref().unwrap().clone();
        if fh.show_existing_frame != 0 {
            let idx = fh.existing_frame_idx as usize;
            if c.refs[idx].p.frame_hdr.is_none() {
                return Err(TealdustError::InvalidReferenceFrame);
            }
            // (`c->refs[idx].p.p.data[0]`) to be present before it can be queued.
            if !c.refs[idx].p.pic.as_ref().is_some_and(|p| p.has_data()) {
                return Err(TealdustError::InvalidReferenceFrame);
            }
            if c.strict_std_compliance && !c.refs[idx].p.showable {
                return Err(TealdustError::InvalidReferenceFrame);
            }
            let mut trigger = c.refs[idx].p.clone();
            // The SEF's own film grain parameters (or none) replace the shown
            // frame's (AVM setup_film_grain writes cur_frame->film_grain_params).
            if c.seq_hdr.as_ref().is_some_and(|s| s.film_grain_present) {
                if let Some(src) = trigger.pic.as_ref() {
                    let mut pic = src.shallow_clone();
                    pic.fgm = if fh.film_grain.present != 0 {
                        c.fgm.get(fh.film_grain.id as usize).copied().flatten()
                    } else {
                        None
                    };
                    if let Some(h) = pic.frame_hdr.as_ref() {
                        let mut h2 = (**h).clone();
                        h2.film_grain = fh.film_grain;
                        pic.frame_hdr = Some(Arc::new(h2));
                    }
                    trigger.pic = Some(Arc::new(pic));
                }
            }
            // An SEF refreshes nothing (AVM read_show_existing_frame sets
            // refresh_frame_flags = 0), key frame or not. Without
            // derive_sef_order_hint it is output at its own display order.
            if fh.sef_derive_order_hint == 0 {
                let bits = c.seq_hdr.as_ref().unwrap().order_hint_n_bits as u32;
                trigger.disp_order =
                    crate::output_order::disp_order_hint(c, fh.frame_offset as u32, bits, false);
            }
            crate::output_order::output_frame_buffers(c, &trigger);
            c.frame_hdr = None;
        } else {
            let total_tiles = fh.tiling.t.cols as i32 * fh.tiling.t.rows as i32;
            let frame_without_data = fh.tip.frame_mode == 2;
            if c.n_tiles == total_tiles || frame_without_data {
                if !frame_without_data && c.n_tile_data == 0 {
                    return Err(TealdustError::InvalidTileData);
                }
                // Run the single-threaded frame decode (entropy pass; recon,
                // filters and output are wired in subsequent milestones). Gated
                // during bring-up; errors are non-fatal so header parsing still
                // succeeds.
                if c.run_decode {
                    // Best-effort during bring-up: a frame that cannot be decoded
                    // yet (e.g. inter frames) must not abort header parsing.
                    let n_tc = c.n_tc as i32;
                    crate::decode::submit_frame(c, n_tc)?;
                }
                c.frame_hdr = None;
                c.n_tiles = 0;
            }
        }
    }

    Ok(total_consumed)
}

/// AVM `reset_buffer_other_than_OLK`: at the first regular temporal unit after
/// an open-loop key frame, release every slot (without a long-term id) that
/// neither the OLK nor a frame of its TU refreshed — i.e. the leading frames.
fn reset_buffers_other_than_olk(c: &mut DecoderContext) {
    let keep = c
        .olk_refresh
        .iter()
        .chain(c.olk_co_vcl_refresh.iter())
        .filter(|&&f| f >= 0)
        .fold(0u8, |m, &f| m | f as u8);
    for i in 0..8 {
        let lt = c.refs[i].p.frame_hdr.as_ref().map(|h| h.ltr_id);
        if keep & (1 << i) == 0 && lt == Some(-1) {
            crate::output_order::output_before_overwrite(c, i);
            c.refs[i] = Default::default();
        }
    }
    c.olk_refresh = [-1; 8];
    c.olk_co_vcl_refresh = [-1; 8];
}
