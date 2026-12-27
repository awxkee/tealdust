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

use crate::env::BlockContext;
use crate::headers::{AdaptiveBoolean, FrameHeader, MAX_SEGMENTS, RestorationType};
use crate::internal::{LoopFilterState, NsWienerBank, ScalableMotionParams};
use crate::intops::{imax, imin};
use crate::levels::{Av2Block, BlockPartition, BlockSize, Mv, RefPair, TIP_FRAME};

use crate::msac::{MsacBackend, MsacReader};

use crate::pixel::{BitDepth, Pixel};
use crate::quantizer::{clip_qidx, dq_lookup};
use crate::tables::{NS_WIENER_COEF_RANGE_UV, NS_WIENER_COEF_RANGE_Y};
use crate::{TealdustError, refmvs};

mod block_decode;
mod frame_setup;
mod loopfilter;
pub(crate) mod lr_cdef_line_save;
mod recon_inter;
mod recon_intra;
mod recon_opfl;
mod syntax;
pub(crate) use block_decode::*;
pub(crate) use frame_setup::*;
pub(crate) use loopfilter::*;
pub(crate) use recon_inter::*;
pub(crate) use recon_intra::*;
pub(crate) use recon_opfl::*;
pub(crate) use syntax::*;

pub(crate) fn init_wiener(frame_hdr: &FrameHeader, lf: &mut LoopFilterState) {
    let rtype = frame_hdr.restoration.p[0].restoration_type;
    if rtype == RestorationType::None as u8 {
        return;
    }

    let qidx = frame_hdr.quant.yac as i32;
    lf.base_q = dq_lookup(qidx);

    let idx = if qidx < 130 {
        0
    } else if qidx < 190 {
        1
    } else if qidx < 220 {
        2
    } else {
        3
    };
    lf.wiener_idx = idx;

    if rtype == RestorationType::NsWiener as u8 || rtype == RestorationType::Switchable as u8 {
        let num_classes_idx = frame_hdr.restoration.p[0].ns.num_classes_idx as usize;
        if num_classes_idx > 0 {
            lf.ns_subclass_class_idx = Some(num_classes_idx - 1);
        } else {
            lf.ns_subclass_class_idx = None;
        }
    } else {
        lf.ns_subclass_class_idx = None;
    }
}

pub fn compute_restore_planes(frame_hdr: &FrameHeader) -> i32 {
    let has_y = frame_hdr.restoration.p[0].restoration_type != RestorationType::None as u8
        || frame_hdr.gdf.enabled != AdaptiveBoolean::Off;
    let has_u = frame_hdr.restoration.p[1].restoration_type != RestorationType::None as u8;
    let has_v = frame_hdr.restoration.p[2].restoration_type != RestorationType::None as u8;
    (has_y as i32) | ((has_u as i32) << 1) | ((has_v as i32) << 2)
}

pub fn compute_gdf_ref_dst_idx(frame_hdr: &FrameHeader, absrefdist: &[u8; 7]) -> i32 {
    if frame_hdr.gdf.enabled == AdaptiveBoolean::Off {
        return 0;
    }
    let is_inter_or_switch = (frame_hdr.frame_type as u8) & 1 != 0;
    if !is_inter_or_switch {
        return 0;
    }
    // The references of a restricted switch frame have no usable distance.
    let restricted =
        frame_hdr.frame_type == crate::headers::FrameType::Switch && frame_hdr.restricted_prediction_switch != 0;
    let n_refs = if restricted {
        0
    } else {
        imin(frame_hdr.n_ref_frames as i32, 2)
    };
    let mut max_dist = 0i32;
    for i in 0..n_refs as usize {
        max_dist = imax(max_dist, absrefdist[i] as i32);
    }
    static REF_DST_IDX_TBL: [i32; 12] = [5, 1, 2, 3, 3, 3, 4, 4, 4, 4, 4, 5];
    REF_DST_IDX_TBL[imin(max_dist, 11) as usize]
}

/// Superblock geometry needed to read its loop-restoration unit info.
#[derive(Clone, Copy)]
pub(crate) struct SbLrGeom {
    pub(crate) bx: i32,
    pub(crate) by: i32,
    pub(crate) col_start: i32,
    pub(crate) col_end: i32,
    pub(crate) row_start: i32,
    pub(crate) row_end: i32,
    pub(crate) ss_hor: i32,
    pub(crate) ss_ver: i32,
    pub(crate) sbsz: i32,
    pub(crate) sb256w: i32,
}

/// The chroma loop-restoration read deferred to between the SDP luma and
/// chroma partition trees: with a 64x64 superblock root in an intra frame the
/// two trees split at the root, and AVM reads each tree's restoration info at
/// its own root (dav2d `read_sb_restoration` in `decode_sb`).
pub(crate) struct SdpLrRead<'a> {
    pub(crate) lr_mask: &'a mut [crate::lf_mask::Av2Restoration],
    pub(crate) bank: &'a mut [NsWienerBank; 3],
    pub(crate) frame_hdr: &'a FrameHeader,
    pub(crate) geom: SbLrGeom,
}

/// Reads the loop-restoration unit info of `planes` for the superblock at
/// `g.bx`/`g.by`.
pub(crate) fn read_sb_restoration<const UPDATE_CDF: bool, M: MsacReader<UPDATE_CDF>>(
    msac: &mut M,
    cdf_m: &mut crate::cdf::CdfModeContext,
    lr_mask: &mut [crate::lf_mask::Av2Restoration],
    bank: &mut [NsWienerBank; 3],
    frame_hdr: &FrameHeader,
    g: &SbLrGeom,
    planes: std::ops::Range<usize>,
) {
    for p in planes {
        let (ss_ver, ss_hor) = if p == 0 { (0, 0) } else { (g.ss_ver, g.ss_hor) };
        let rtype_u8 = frame_hdr.restoration.p[p].restoration_type;
        if rtype_u8 == RestorationType::None as u8 {
            continue;
        }
        // Restoration is active for this plane, so the LR mask is
        // allocated for valid streams. Guard against an empty mask (a
        // degenerate frame from a malformed header) before indexing it.
        if lr_mask.is_empty() || lr_mask[0].lr[p].is_empty() {
            continue;
        }
        let tx = (4 * (g.bx - g.col_start)) >> ss_hor;
        let ty = (4 * (g.by - g.row_start)) >> ss_ver;
        let unit_sz_log2 = frame_hdr.restoration.unit_size[(p != 0) as usize] as i32;
        let unit_sz = 1i32 << unit_sz_log2;
        let mask = unit_sz - 1;
        if (tx | ty) & mask != 0 {
            continue;
        }
        let tw = (g.col_end * 4) >> ss_hor;
        let th = (g.row_end * 4) >> ss_ver;
        let half_unit = unit_sz >> 1;
        let fx = (4 * g.bx) >> ss_hor;
        let fy = (g.by * 4) >> ss_ver;
        if (ty != 0 && fy + half_unit > th) || (tx != 0 && fx + half_unit > tw) {
            continue;
        }

        let frame_type = match rtype_u8 {
            1 => RestorationType::PcWiener,
            2 => RestorationType::NsWiener,
            3 => RestorationType::Switchable,
            _ => RestorationType::None,
        };

        let sbw = g.sbsz >> ss_hor;
        let sbh = g.sbsz >> ss_ver;
        let lruw = imax(1, imin(tw - fx + half_unit, sbw) >> unit_sz_log2);
        let lruh = imax(1, imin(th - fy + half_unit, sbh) >> unit_sz_log2);
        for _y in 0..lruh {
            for x in 0..lruw {
                // Derive the (slot, unit_idx) of this restoration unit from
                // its frame position, mirroring the filter side
                // (looprestoration.rs `lr_sbrow`/`lr_stripe`): the filter
                // derives both the SB-256 slot and the 4x4 local unit index
                // from the unit's *luma-scale* top-left, so the read side
                // must do the same for the two to agree when an SB spans
                // more than one unit (unit_size < superblock size).
                //
                // `fx`/`fy` are this SB's subsampled top-left; the unit's
                // subsampled position is `fx + x*unit_sz` / `fy + _y*unit_sz`.
                // Shift back to luma scale (`<< ss_*`) before the >>8 (slot)
                // and >>6 (local 64-grid index) reductions, exactly as the
                // filter does (`aligned_unit_pos <<= ss_ver`; horizontal uses
                // `shift_hor = 8 - ss_hor`). At x == _y == 0 this reduces to
                // the previous `sb_idx` / `start_unit_idx` byte-for-byte, so
                // single-unit streams are unchanged.
                let upx = (fx + x * unit_sz) << ss_hor;
                let upy = (fy + _y * unit_sz) << ss_ver;
                let slot = (upy >> 8) * g.sb256w + (upx >> 8);
                let uidx = (((upy >> 6) & 3) << 2) | ((upx >> 6) & 3);
                // For valid streams these indices are always in range;
                // clamp so a malformed unit-size/geometry can't index the
                // LR mask out of bounds (the entropy read still happens, so
                // MSAC stays in sync). No-op for valid input.
                let unit_idx = (uidx.max(0) as usize).min(lr_mask[0].lr[p].len() - 1);
                let lr_slot = (slot.max(0) as usize).min(lr_mask.len() - 1);
                let ns_plane = &frame_hdr.restoration.p[p].ns;
                read_restoration_info(
                    &mut *msac,
                    &mut *cdf_m,
                    &mut bank[p],
                    &mut lr_mask[lr_slot].lr[p][unit_idx],
                    p,
                    frame_type,
                    ns_plane,
                );
            }
        }
    }
}

pub(crate) fn init_ns_wiener_bank(bank: &mut NsWienerBank, pl: usize, n_classes: usize) {
    bank.bank_size = [0; 16];
    bank.bank_idx = [0; 16];
    let cf_range: &[[i8; 2]] = if pl > 0 {
        &NS_WIENER_COEF_RANGE_UV
    } else {
        &NS_WIENER_COEF_RANGE_Y
    };
    let n_coeffs = 16 + if pl > 0 { 2 } else { 0 };
    for n in 0..n_classes {
        for m in 0..n_coeffs {
            bank.filter[0][n][m] = cf_range[m][1] + ((1i8 << cf_range[m][0]) >> 1);
        }
    }
}

#[inline]
fn try_clone_vec<T: Clone>(src: &[T]) -> Result<Vec<T>, ()> {
    let mut out = Vec::new();
    out.try_reserve_exact(src.len()).map_err(|_| ())?;
    out.extend_from_slice(src);
    Ok(out)
}

pub(crate) fn init_start_of_tile_row(
    buf: &mut Vec<u8>,
    sbh: i32,
    tile_rows: u8,
    row_start_sb: &[u16],
) -> Result<(), ()> {
    let sbh = usize::try_from(sbh).map_err(|_| ())?;
    if buf.len() != sbh {
        if sbh > buf.len() {
            buf.try_reserve_exact(sbh - buf.len()).map_err(|_| ())?;
        }
        buf.resize(sbh, 0);
    } else {
        buf.fill(0);
    }
    let mut sby = 0usize;
    for tile_row in 0..tile_rows as usize {
        if sby >= sbh {
            break;
        }
        buf[sby] = ((tile_row << 1) | 1) as u8;
        sby += 1;
        // For valid streams row_start_sb[tile_row + 1] <= sbh; clamp the bound so
        // a malformed tiling whose row starts exceed the frame height cannot
        // write past the sbh-sized buffer. No-op for valid input.
        let end = (row_start_sb[tile_row + 1] as usize).min(sbh);
        while sby < end {
            buf[sby] = (tile_row << 1) as u8;
            sby += 1;
        }
    }
    Ok(())
}

pub fn neg_deinterleave(diff: i32, r: i32, max: i32) -> i32 {
    if r == 0 {
        return diff;
    }
    if r >= max - 1 {
        return max - diff - 1;
    }
    if 2 * r < max {
        if diff <= 2 * r {
            if diff & 1 != 0 {
                r + ((diff + 1) >> 1)
            } else {
                r - (diff >> 1)
            }
        } else {
            diff
        }
    } else {
        if diff <= 2 * (max - r - 1) {
            if diff & 1 != 0 {
                r + ((diff + 1) >> 1)
            } else {
                r - (diff >> 1)
            }
        } else {
            max - (diff + 1)
        }
    }
}

pub(crate) fn init_quant_tables(
    frame_hdr: &FrameHeader,
    qidx: i32,
    dq: &mut [[[u32; 2]; 3]; MAX_SEGMENTS],
    qmax: i32,
) {
    let n = if frame_hdr.segmentation.enabled != 0 {
        8
    } else {
        1
    };
    for i in 0..n {
        let yac = if frame_hdr.segmentation.enabled != 0 {
            qidx + frame_hdr.segmentation.d.delta_q[i] as i32
        } else {
            qidx
        };
        // AVM get_qindex_with_offsets: segment qindex clamped to [0, qmax],
        // then each plane's delta applied with av2_q_clamped.
        let yac = yac.clamp(0, qmax);
        let q = &frame_hdr.quant;
        dq[i][0][0] = dq_lookup(clip_qidx(yac, q.ydc_delta as i32, qmax)) as u32;
        dq[i][0][1] = dq_lookup(clip_qidx(yac, 0, qmax)) as u32;
        dq[i][1][0] = dq_lookup(clip_qidx(yac, q.udc_delta as i32, qmax)) as u32;
        dq[i][1][1] = dq_lookup(clip_qidx(yac, q.uac_delta as i32, qmax)) as u32;
        dq[i][2][0] = dq_lookup(clip_qidx(yac, q.vdc_delta as i32, qmax)) as u32;
        dq[i][2][1] = dq_lookup(clip_qidx(yac, q.vac_delta as i32, qmax)) as u32;
    }
}

/// Recompute the per-segment dequant tables for a single qindex (used by the
/// per-superblock delta-q path; mirrors `init_quant_tables` with state pulled
/// from `SbFrameInfo` instead of `FrameHeader`).
pub fn init_quant_tables_fi(
    fi: &SbFrameInfo,
    qidx: i32,
    dq: &mut [[[u32; 2]; 3]; MAX_SEGMENTS],
    qmax: i32,
) {
    let n = if fi.seg_enabled { 8 } else { 1 };
    for i in 0..n {
        let yac = if fi.seg_enabled {
            qidx + fi.seg_delta_q[i] as i32
        } else {
            qidx
        };
        // Same clamping as `init_quant_tables`.
        let yac = yac.clamp(0, qmax);
        dq[i][0][0] = dq_lookup(clip_qidx(yac, fi.q_ydc_delta, qmax)) as u32;
        dq[i][0][1] = dq_lookup(clip_qidx(yac, 0, qmax)) as u32;
        dq[i][1][0] = dq_lookup(clip_qidx(yac, fi.q_udc_delta, qmax)) as u32;
        dq[i][1][1] = dq_lookup(clip_qidx(yac, fi.q_uac_delta, qmax)) as u32;
        dq[i][2][0] = dq_lookup(clip_qidx(yac, fi.q_vdc_delta, qmax)) as u32;
        dq[i][2][1] = dq_lookup(clip_qidx(yac, fi.q_vac_delta, qmax)) as u32;
    }
}

pub(crate) const N_SWITCHABLE_FILTERS: usize = 3;

pub(crate) fn reset_context(ctx: &mut BlockContext, keyframe: bool, is_tip_frame: bool) {
    ctx.tx_lpf_y.fill(3);
    ctx.tx_lpf_uv.fill(2);
    if is_tip_frame {
        return;
    }
    ctx.midx.fill(0xff);
    ctx.intra.fill(keyframe as u8);
    ctx.uvmode.fill(0); // DC_PRED
    if keyframe {
        ctx.mode.fill(0); // DC_PRED
    }
    ctx.partition[0].fill(0);
    ctx.partition[1].fill(0);
    ctx.skip_txfm.fill(0);
    ctx.skip_mode.fill(0);
    if !keyframe {
        ctx.reference[0].fill(-1);
        ctx.reference[1].fill(-1);
        ctx.comp_type.fill(0);
        ctx.mode.fill(13); // NEARMV
    }
    ctx.mrl.fill(0);
    ctx.lcoef.fill(0x40);
    ctx.ccoef[0].fill(0x40);
    ctx.ccoef[1].fill(0x40);
    ctx.filter.fill(N_SWITCHABLE_FILTERS as u8);
    ctx.seg_pred.fill(0);
    ctx.pal_sz.fill(0);
}

#[derive(Default)]
pub struct SbFrameInfo {
    pub bw: i32,
    pub bh: i32,
    pub ss_ver: i32,
    pub ss_hor: i32,
    pub root_bs: BlockSize,
    pub allow_global_intrabc: bool,
    pub allow_local_intrabc: bool,
    pub is_inter_or_switch: bool,
    pub sdp: bool,
    pub ext_sdp: bool,
    pub ext_partitions: bool,
    pub uneven_4way: bool,
    pub max_pb_aspect_ratio_log2: u8,
    pub n_passes: i32,
    // Segmentation
    pub seg_enabled: bool,
    pub seg_update_map: bool,
    pub seg_temporal: bool,
    pub seg_preskip: bool,
    pub seg_ext: bool,
    pub seg_last_active_segid: u8,
    pub seg_globalmv_mask: u16,
    pub seg_skip_mask: u16,
    pub seg_lossless: [u8; crate::headers::MAX_SEGMENTS],
    // Delta-q (per-superblock)
    pub delta_q_present: bool,
    pub delta_q_res_log2: u8,
    pub quant_yac: i32,
    pub sb128: i32,
    pub b4_stride: isize,
    // Quantizer deltas, needed to recompute per-SB dequant tables on delta-q.
    pub q_ydc_delta: i32,
    pub q_uac_delta: i32,
    pub q_udc_delta: i32,
    pub q_vac_delta: i32,
    pub q_vdc_delta: i32,
    pub seg_delta_q: [i16; crate::headers::MAX_SEGMENTS],
    // GDF / CDEF-index / CCSO (read at SB / 64x64 boundaries, before delta-q)
    pub gdf_enabled: crate::headers::AdaptiveBoolean,
    /// log2 of the GDF unit size in 64px units.
    pub gdf_sz_log2: i32,
    pub cdef_enabled: bool,
    pub cdef_on_skiptx: bool,
    pub cdef_n_strengths: u8,
    pub ccso_enabled: [bool; 3],
    pub ccso_sb_reuse: [bool; 3],
    /// Base-2 CCSO unit size in luma pixels. Mirrors AVM's
    /// get_ccso_unit_size_log2_adaptive_tile() / spec CcsoLumaSizeLog2.
    pub ccso_unit_log2: i32,
    /// Number of CCSO units per frame row, used for current/previous ccsomap indexing.
    pub ccso_unit_w: i32,
    // Frame flags
    pub skip_mode_enabled: bool,
    pub allow_intrabc: bool,
    pub any_lossless: bool,
    pub has_chroma_layout: bool,
    // Sequence features
    pub idtx_intra: bool,
    pub mrls: bool,
    pub mhccp: bool,
    pub cfl: bool,
    pub allow_screen_content_tools: bool,
    pub intra_dip: bool,
    pub force_integer_mv: bool,
    pub max_bvp_drl_bits: u8,
    pub max_drl_bits: u8,
    pub bawp: bool,
    pub intra_bawp: bool,
    pub txfm_switchable: bool,
    pub skip_mode_refs: RefPair,
    pub n_ref_frames: u8,
    pub warp_motion: bool,
    pub motion_modes: u8,
    pub adaptive_mvd: bool,
    pub flex_mvres: bool,
    pub mv_precision: u8,
    pub mvd_sign_derive: bool,
    pub tip_frame_mode: u8,
    /// `frame_hdr->tip.global_wtd_idx` — selects the TIP block CWP weight from
    pub tip_global_wtd_idx: u8,
    pub six_param_warp_delta: bool,
    pub subpel_filter_mode: u8,
    pub switchable_comp_refs: bool,
    pub num_same_ref_comp: u8,
    pub refdir: [u8; 8],
    pub refdist: [i8; 8],
    pub opfl_refine_type: u8,
    pub masked_compound: bool,
    pub cwp: bool,
    pub refine_mv_enabled: bool,
    pub absrefdist: [u8; 8],
    /// (`comp_type`) neighbor context. -1/-2 sentinel when no future ref.
    pub furthest_future_refidx: i8,
    /// `f->rf.tip.ref` (the TIP reference pair). Used by `get_compref_ctx` to
    /// match TIP-coded neighbors against the current block's compound refs.
    pub tip: RefPair,
    // Tile bounds
    pub tile_col_start: i32,
    pub tile_col_end: i32,
    pub tile_row_start: i32,
    pub tile_row_end: i32,
    pub sb_step: i32,
}

pub struct SbFrameInfoArgs<'a> {
    pub seq_hdr: &'a crate::headers::SequenceHeader,
    pub frame_hdr: &'a FrameHeader,
    pub bw: i32,
    pub bh: i32,
    pub root_bs: BlockSize,
    pub sb_step: i32,
    pub n_passes: i32,
    pub refdir: [u8; 8],
    pub refdist: &'a [i8; 7],
    pub absrefdist: &'a [u8; 7],
    pub skip_mode_refs: RefPair,
    pub tile_col_start: i32,
    pub tile_col_end: i32,
    pub tile_row_start: i32,
    pub tile_row_end: i32,
    pub furthest_future_refidx: i8,
    pub tip: RefPair,
}

/// GDF unit size (log2, in 64px units): the SB size when
/// `gdf_unit_matches_sbsz`, otherwise at least 128px, dropping back to 64px
/// when a tile boundary falls on an odd 64px SB so units never cross tiles.
pub(crate) fn gdf_unit_log2_from_headers(
    seq_hdr: &crate::headers::SequenceHeader,
    frame_hdr: &FrameHeader,
) -> i32 {
    let sb128 = frame_hdr.sb128 as i32;
    let log2 = imax((!seq_hdr.gdf_unit_matches_sbsz) as i32, sb128);
    if !seq_hdr.gdf_unit_matches_sbsz && sb128 == 0 {
        let tiles = &frame_hdr.tiling.t;
        let odd_col = tiles.col_start_sb[1..tiles.cols as usize]
            .iter()
            .any(|&s| s & 1 != 0);
        let odd_row = tiles.row_start_sb[1..tiles.rows as usize]
            .iter()
            .any(|&s| s & 1 != 0);
        if odd_col || odd_row {
            return 0;
        }
    }
    log2
}

pub(crate) fn ccso_unit_log2_from_headers(
    seq_hdr: &crate::headers::SequenceHeader,
    frame_hdr: &FrameHeader,
) -> i32 {
    const CCSO_LUMA_SIZE_LOG2: i32 = 8;
    let sb_size_log2 = 6 + frame_hdr.sb128 as i32;

    if seq_hdr.ccso_unit_matches_sbsz {
        return sb_size_log2;
    }

    let tiles = &frame_hdr.tiling.t;
    if tiles.cols == 1 && tiles.rows == 1 {
        return CCSO_LUMA_SIZE_LOG2;
    }

    if sb_size_log2 >= CCSO_LUMA_SIZE_LOG2 {
        return sb_size_log2;
    }

    let mut e2 = 0i32;
    let mut e4 = 0i32;
    for i in 0..tiles.cols.saturating_sub(1) as usize {
        let size = tiles.col_start_sb[i + 1] as i32 - tiles.col_start_sb[i] as i32;
        e2 += size & 1;
        e4 += size & 3;
    }
    for i in 0..tiles.rows.saturating_sub(1) as usize {
        let size = tiles.row_start_sb[i + 1] as i32 - tiles.row_start_sb[i] as i32;
        e2 += size & 1;
        e4 += size & 3;
    }

    if e4 == 0 {
        imin(sb_size_log2 + 2, CCSO_LUMA_SIZE_LOG2)
    } else if e2 == 0 {
        imin(sb_size_log2 + 1, CCSO_LUMA_SIZE_LOG2)
    } else {
        sb_size_log2
    }
}

impl SbFrameInfo {
    /// Build the per-superblock frame info bundle from the live sequence and
    /// frame headers plus the frame-level geometry and reference state.
    ///
    /// `refdir`/`refdist`/`absrefdist`/`skip_mode_refs` are precomputed on the
    /// `FrameContext` (see `refmvs::init_frame`); the 7-element refmvs arrays are
    /// zero-padded into the 8-element layout this struct uses.
    pub fn from_frame(args: SbFrameInfoArgs<'_>) -> Self {
        let SbFrameInfoArgs {
            seq_hdr,
            frame_hdr,
            bw,
            bh,
            root_bs,
            sb_step,
            n_passes,
            refdir,
            refdist,
            absrefdist,
            skip_mode_refs,
            tile_col_start,
            tile_col_end,
            tile_row_start,
            tile_row_end,
            furthest_future_refidx,
            tip,
        } = args;
        let mut refdist8 = [0i8; 8];
        refdist8[..7].copy_from_slice(refdist);
        let mut absrefdist8 = [0u8; 8];
        absrefdist8[..7].copy_from_slice(absrefdist);

        let ccso_unit_log2 = ccso_unit_log2_from_headers(seq_hdr, frame_hdr);
        let ccso_unit_mi = 1 << (ccso_unit_log2 - 2);
        let ccso_unit_w = (bw + ccso_unit_mi - 1) / ccso_unit_mi;

        SbFrameInfo {
            bw,
            bh,
            ss_ver: seq_hdr.ss_ver as i32,
            ss_hor: seq_hdr.ss_hor as i32,
            root_bs,
            allow_global_intrabc: frame_hdr.allow_global_intrabc != 0,
            allow_local_intrabc: frame_hdr.allow_local_intrabc != 0,
            is_inter_or_switch: frame_hdr.is_inter_or_switch(),
            sdp: seq_hdr.sdp,
            ext_sdp: seq_hdr.ext_sdp,
            ext_partitions: seq_hdr.ext_partitions,
            uneven_4way: seq_hdr.uneven_4way_partitions,
            max_pb_aspect_ratio_log2: seq_hdr.max_pb_aspect_ratio_log2,
            n_passes,
            seg_enabled: frame_hdr.segmentation.enabled != 0,
            seg_update_map: frame_hdr.segmentation.update_map != 0,
            seg_temporal: frame_hdr.segmentation.temporal != 0,
            seg_preskip: frame_hdr.segmentation.preskip != 0,
            seg_ext: seq_hdr.segmentation.ext,
            seg_last_active_segid: frame_hdr.segmentation.last_active_segid as u8,
            seg_globalmv_mask: frame_hdr.segmentation.d.globalmv_mask,
            seg_skip_mask: frame_hdr.segmentation.d.skip_mask,
            seg_lossless: frame_hdr.segmentation.lossless,
            delta_q_present: frame_hdr.delta.q.present != 0,
            delta_q_res_log2: frame_hdr.delta.q.res_log2,
            quant_yac: frame_hdr.quant.yac as i32,
            sb128: frame_hdr.sb128 as i32,
            b4_stride: ((bw + 63) & !63) as isize,
            q_ydc_delta: frame_hdr.quant.ydc_delta as i32,
            q_uac_delta: frame_hdr.quant.uac_delta as i32,
            q_udc_delta: frame_hdr.quant.udc_delta as i32,
            q_vac_delta: frame_hdr.quant.vac_delta as i32,
            q_vdc_delta: frame_hdr.quant.vdc_delta as i32,
            seg_delta_q: frame_hdr.segmentation.d.delta_q,
            gdf_enabled: frame_hdr.gdf.enabled,
            gdf_sz_log2: gdf_unit_log2_from_headers(seq_hdr, frame_hdr),
            cdef_enabled: frame_hdr.cdef.enabled != 0,
            cdef_on_skiptx: frame_hdr.cdef.on_skiptx != 0,
            cdef_n_strengths: frame_hdr.cdef.n_strengths,
            ccso_enabled: [
                frame_hdr.ccso.p[0].enabled != 0,
                frame_hdr.ccso.p[1].enabled != 0,
                frame_hdr.ccso.p[2].enabled != 0,
            ],
            ccso_sb_reuse: [
                frame_hdr.ccso.p[0].sb_reuse != 0,
                frame_hdr.ccso.p[1].sb_reuse != 0,
                frame_hdr.ccso.p[2].sb_reuse != 0,
            ],
            ccso_unit_log2,
            ccso_unit_w,
            skip_mode_enabled: frame_hdr.skip_mode_enabled != 0,
            allow_intrabc: frame_hdr.allow_intrabc != 0,
            any_lossless: frame_hdr.any_lossless != 0,
            has_chroma_layout: seq_hdr.layout != crate::headers::PixelLayout::I400,
            idtx_intra: seq_hdr.idtx_intra,
            mrls: seq_hdr.mrls,
            mhccp: seq_hdr.mhccp,
            cfl: seq_hdr.cfl,
            allow_screen_content_tools: frame_hdr.allow_screen_content_tools != 0,
            intra_dip: seq_hdr.intra_dip,
            force_integer_mv: frame_hdr.force_integer_mv != 0,
            max_bvp_drl_bits: frame_hdr.max_bvp_drl_bits,
            max_drl_bits: frame_hdr.max_drl_bits,
            bawp: frame_hdr.bawp != 0,
            intra_bawp: frame_hdr.intra_bawp,
            txfm_switchable: frame_hdr.txfm_mode == crate::headers::TxfmMode::Switchable,
            skip_mode_refs,
            n_ref_frames: frame_hdr.n_ref_frames,
            warp_motion: frame_hdr.warp_motion != 0,
            motion_modes: frame_hdr.motion_modes,
            adaptive_mvd: seq_hdr.adaptive_mvd,
            flex_mvres: seq_hdr.flex_mvres,
            mv_precision: frame_hdr.mv_precision,
            mvd_sign_derive: seq_hdr.mvd_sign_derive,
            tip_frame_mode: frame_hdr.tip.frame_mode,
            tip_global_wtd_idx: frame_hdr.tip.global_wtd_idx,
            six_param_warp_delta: seq_hdr.six_param_warp_delta,
            subpel_filter_mode: frame_hdr.subpel_filter_mode as u8,
            switchable_comp_refs: frame_hdr.switchable_comp_refs != 0,
            num_same_ref_comp: seq_hdr.num_same_ref_comp,
            refdir,
            refdist: refdist8,
            // S-frames signal these but may not use them.
            opfl_refine_type: if frame_hdr.frame_type == crate::headers::FrameType::Switch {
                0
            } else {
                frame_hdr.opfl_refine_type
            },
            masked_compound: seq_hdr.masked_compound,
            cwp: seq_hdr.cwp,
            refine_mv_enabled: seq_hdr.refine_mv
                && frame_hdr.frame_type != crate::headers::FrameType::Switch,
            absrefdist: absrefdist8,
            furthest_future_refidx,
            tip,
            tile_col_start,
            tile_col_end,
            tile_row_start,
            tile_row_end,
            sb_step,
        }
    }
}

/// Read-only per-frame reconstruction scalars (shared ref).
pub struct ReconFrameCtx<'a> {
    pub exec: &'a crate::exec_context::ExecContext,
    pub dq: &'a [[[u32; 2]; 3]; MAX_SEGMENTS],
    pub qm: [[Option<&'a [u8]>; 3]; crate::levels::N_RECT_TX_SIZES],
    pub y_stride_px: usize,
    pub uv_stride_px: usize,
    pub ss_hor: i32,
    pub ss_ver: i32,
    pub bitdepth_max: i32,
    pub seq_fsc: bool,
    pub seq_ist: [bool; 2],
    pub seq_cctx: bool,
    pub layout: crate::headers::PixelLayout,
    // Extra frame/seq state needed by the reconstruction (coef + intra) leaf.
    pub bitdepth: u32,
    pub seg_lossless: [u8; crate::headers::MAX_SEGMENTS],
    pub reduced_txtp_set: i32,
    pub tcq: bool,
    pub parity_hiding: bool,
    pub seq_intra_edge_filter: bool,
    pub seq_ibp: bool,
    pub seq_inter_ddt: bool,
    /// `seq_hdr->cfl_ds_filter_index` — chroma-from-luma downsampling filter.
    pub cfl_ds_filter_index: i32,
    pub ibp_weights: [[[u8; 16]; 16]; 7],
}

std::thread_local! {
    /// Per-thread reusable coefficient scratch (one max 64x64 transform block).
    static CF_SCRATCH_8: core::cell::RefCell<[i16; 64 * 64]> =
        const { core::cell::RefCell::new([0; 64 * 64]) };

    static CF_SCRATCH_16: core::cell::RefCell<[i32; 64 * 64]> =
        const { core::cell::RefCell::new([0; 64 * 64]) };

    /// Per-thread reusable buffer for the pre-luma-LR luma snapshot read by the
    /// chroma single-Wiener cross-component refine. Sized to the full luma plane
    /// (so the kernel keeps indexing it by absolute offset), but only the band
    /// around the current superblock row is refreshed each row — see
    /// `filter_sbrow`. This replaces a full-plane `dst_y.to_vec()` per sbrow,
    /// which was the dominant memory-traffic cost of the filter phase.
    static LUMA_SNAP: core::cell::RefCell<Vec<u8>> =
        const { core::cell::RefCell::new(Vec::new()) };
    static LUMA_SNAP_HBD: core::cell::RefCell<Vec<u16>> =
        const { core::cell::RefCell::new(Vec::new()) };
    /// Per-thread CCSO padding scratch (8-bit, high bit depth) for the filter
    /// phases of the parallel path.
    static FILTER_CCSO_TMP: core::cell::RefCell<(Vec<u8>, Vec<u16>)> =
        const { core::cell::RefCell::new((Vec::new(), Vec::new())) };
}

#[derive(Clone, Copy, Default)]
struct LumaTxRecord {
    tx: u8,
    bx: i16,
    by: i16,
    pb_col_start: i16,
    pb_row_start: i16,
    eob: i16,
    stx: i8,
    txtp: u16,
    cf_off: u32,
    cf_len: u16,
    lossless: bool,
}

/// Coefficient scratch/replay storage selector.  `ReconScratch` is shared by
/// lowbd and highbd decode workers, so it owns both narrow and wide coefficient
/// vectors and this trait selects the one matching `BD::Coef`.
pub(crate) trait DecodeCoeff: crate::pixel::Coeff {
    fn with_cf_scratch<R>(f: impl FnOnce(&mut [Self]) -> R) -> R;
    fn scratch_chroma_cf_mut(s: &mut ReconScratch) -> &mut Vec<Self>;
    fn scratch_luma_cf_ref(s: &ReconScratch) -> &[Self];
    fn scratch_luma_cf_mut(s: &mut ReconScratch) -> &mut Vec<Self>;
    fn scratch_chroma_tx_cf_ref(s: &ReconScratch) -> &[Self];
    fn scratch_chroma_tx_cf_mut(s: &mut ReconScratch) -> &mut Vec<Self>;
    fn replay_luma_cf(s: &SbReplayStore) -> &[Self];
    fn replay_luma_cf_mut(s: &mut SbReplayStore) -> &mut Vec<Self>;
    fn replay_chroma_cf(s: &SbReplayStore) -> &[Self];
    fn replay_chroma_cf_mut(s: &mut SbReplayStore) -> &mut Vec<Self>;
}

impl DecodeCoeff for i16 {
    #[inline(always)]
    fn with_cf_scratch<R>(f: impl FnOnce(&mut [Self]) -> R) -> R {
        CF_SCRATCH_8.with(|cell| {
            let mut guard = cell.borrow_mut();
            f(&mut guard[..])
        })
    }
    #[inline(always)]
    fn scratch_chroma_cf_mut(s: &mut ReconScratch) -> &mut Vec<Self> {
        &mut s.chroma_cf8
    }
    #[inline(always)]
    fn scratch_luma_cf_ref(s: &ReconScratch) -> &[Self] {
        &s.luma_tx_cf8
    }
    #[inline(always)]
    fn scratch_luma_cf_mut(s: &mut ReconScratch) -> &mut Vec<Self> {
        &mut s.luma_tx_cf8
    }
    #[inline(always)]
    fn scratch_chroma_tx_cf_ref(s: &ReconScratch) -> &[Self] {
        &s.chroma_tx_cf8
    }
    #[inline(always)]
    fn scratch_chroma_tx_cf_mut(s: &mut ReconScratch) -> &mut Vec<Self> {
        &mut s.chroma_tx_cf8
    }
    #[inline(always)]
    fn replay_luma_cf(s: &SbReplayStore) -> &[Self] {
        &s.luma_tx_cf8
    }
    #[inline(always)]
    fn replay_luma_cf_mut(s: &mut SbReplayStore) -> &mut Vec<Self> {
        &mut s.luma_tx_cf8
    }
    #[inline(always)]
    fn replay_chroma_cf(s: &SbReplayStore) -> &[Self] {
        &s.chroma_tx_cf8
    }
    #[inline(always)]
    fn replay_chroma_cf_mut(s: &mut SbReplayStore) -> &mut Vec<Self> {
        &mut s.chroma_tx_cf8
    }
}

impl DecodeCoeff for i32 {
    #[inline(always)]
    fn with_cf_scratch<R>(f: impl FnOnce(&mut [Self]) -> R) -> R {
        CF_SCRATCH_16.with(|cell| {
            let mut guard = cell.borrow_mut();
            f(&mut guard[..])
        })
    }
    #[inline(always)]
    fn scratch_chroma_cf_mut(s: &mut ReconScratch) -> &mut Vec<Self> {
        &mut s.chroma_cf32
    }
    #[inline(always)]
    fn scratch_luma_cf_ref(s: &ReconScratch) -> &[Self] {
        &s.luma_tx_cf32
    }
    #[inline(always)]
    fn scratch_luma_cf_mut(s: &mut ReconScratch) -> &mut Vec<Self> {
        &mut s.luma_tx_cf32
    }
    #[inline(always)]
    fn scratch_chroma_tx_cf_ref(s: &ReconScratch) -> &[Self] {
        &s.chroma_tx_cf32
    }
    #[inline(always)]
    fn scratch_chroma_tx_cf_mut(s: &mut ReconScratch) -> &mut Vec<Self> {
        &mut s.chroma_tx_cf32
    }
    #[inline(always)]
    fn replay_luma_cf(s: &SbReplayStore) -> &[Self] {
        &s.luma_tx_cf32
    }
    #[inline(always)]
    fn replay_luma_cf_mut(s: &mut SbReplayStore) -> &mut Vec<Self> {
        &mut s.luma_tx_cf32
    }
    #[inline(always)]
    fn replay_chroma_cf(s: &SbReplayStore) -> &[Self] {
        &s.chroma_tx_cf32
    }
    #[inline(always)]
    fn replay_chroma_cf_mut(s: &mut SbReplayStore) -> &mut Vec<Self> {
        &mut s.chroma_tx_cf32
    }
}

/// One deferred chroma residual block.
#[derive(Clone, Copy)]
struct ChromaTxRecord {
    cbx: i16,
    cby: i16,
    cbs: u8,
    sdp_active: bool,
    n_tu: u16,
    cf_off: u32,
    cf_len: u32,
    u_has_cf: i32,
    /// Offset of this block's `n_tu` transform types / EOBs in
    /// `chroma_tx_txtp` / `chroma_tx_eob`.
    meta_off: u32,
}

impl Default for ChromaTxRecord {
    fn default() -> Self {
        Self {
            cbx: 0,
            cby: 0,
            cbs: BlockSize::Invalid as u8,
            sdp_active: false,
            n_tu: 0,
            cf_off: 0,
            cf_len: 0,
            u_has_cf: 0,
            meta_off: 0,
        }
    }
}

/// One parsed leaf block.  This is enough for partition/block replay once the
/// residual readers have queued their coefficient payloads.
#[derive(Clone, Copy, Default)]
struct BlockRecord {
    b: Av2Block,
    bx: i16,
    by: i16,
    cbx: i16,
    cby: i16,
    lbs: i8,
    cbs: i8,
    /// Resolved local warp models (`recon.warpmv`), one slot shared by all
    /// blocks during parsing.
    warpmv: [crate::headers::WarpedMotionParams; 2],
    /// Palette colours, and the offset of the packed index map in
    /// `pal_idx_rec` (`u32::MAX`: no palette).
    pal: [u16; 8],
    pal_idx_off: u32,
}

/// Bytes of the packed luma palette index map kept per palette block.
const PAL_IDX_REC_LEN: usize = 64 * 64;

/// Chroma 4px transform units of the largest chroma block (256x256 in 4:4:4).
pub(crate) const MAX_CHROMA_TU: usize = 64 * 64;

/// A complete replay payload for one root superblock.
#[derive(Clone, Default)]
pub(crate) struct SbReplayStore {
    part: Vec<u8>,
    block_rec: Vec<BlockRecord>,
    pal_idx_rec: Vec<u8>,
    sub8x8_rec: Vec<refmvs::Block>,
    luma_tx: Vec<LumaTxRecord>,
    luma_tx_cf8: Vec<i16>,
    luma_tx_cf32: Vec<i32>,
    chroma_tx: Vec<ChromaTxRecord>,
    chroma_tx_cf8: Vec<i16>,
    chroma_tx_cf32: Vec<i32>,
    chroma_tx_txtp: Vec<[u16; 2]>,
    chroma_tx_eob: Vec<[i16; 2]>,
}

impl SbReplayStore {
    #[inline]
    fn clear(&mut self) {
        self.part.clear();
        self.block_rec.clear();
        self.pal_idx_rec.clear();
        self.sub8x8_rec.clear();
        self.luma_tx.clear();
        self.luma_tx_cf8.clear();
        self.luma_tx_cf32.clear();
        self.chroma_tx.clear();
        self.chroma_tx_cf8.clear();
        self.chroma_tx_cf32.clear();
        self.chroma_tx_txtp.clear();
        self.chroma_tx_eob.clear();
    }

    /// Move the just-parsed replay payload out of the worker-local scratch.
    /// Heap allocations are preserved on the destination between calls.
    #[inline]
    fn capture_from<C: DecodeCoeff>(&mut self, part_w: &[u8], scratch: &mut ReconScratch) {
        self.clear();
        self.part.extend_from_slice(part_w);

        self.block_rec.append(&mut scratch.block_rec);
        self.pal_idx_rec.append(&mut scratch.pal_idx_rec);
        self.sub8x8_rec.append(&mut scratch.sub8x8_rec);
        self.luma_tx.append(&mut scratch.luma_tx);
        C::replay_luma_cf_mut(self).append(C::scratch_luma_cf_mut(scratch));
        self.chroma_tx.append(&mut scratch.chroma_tx);
        C::replay_chroma_cf_mut(self).append(C::scratch_chroma_tx_cf_mut(scratch));
        self.chroma_tx_txtp.append(&mut scratch.chroma_tx_txtp);
        self.chroma_tx_eob.append(&mut scratch.chroma_tx_eob);

        scratch.block_rpos = 0;
        scratch.luma_tx_rpos = 0;
        scratch.chroma_tx_rpos = 0;
    }

    /// Prepare a worker-local scratch for a reconstruction replay.  This clones
    /// the compact metadata/coefficient payload for now; the scheduler-facing
    /// version can replace this with a move once each `SbReplayStore` is owned by
    /// exactly one recon task.
    #[inline]
    fn load_into<C: DecodeCoeff>(&self, scratch: &mut ReconScratch) {
        scratch.block_rec.clear();
        scratch.block_rec.extend_from_slice(&self.block_rec);
        scratch.pal_idx_rec.clear();
        scratch.pal_idx_rec.extend_from_slice(&self.pal_idx_rec);
        scratch.sub8x8_rec.clear();
        scratch.sub8x8_rec.extend_from_slice(&self.sub8x8_rec);

        scratch.luma_tx.clear();
        scratch.luma_tx.extend_from_slice(&self.luma_tx);
        C::scratch_luma_cf_mut(scratch).clear();
        C::scratch_luma_cf_mut(scratch).extend_from_slice(C::replay_luma_cf(self));

        scratch.chroma_tx.clear();
        scratch.chroma_tx.extend_from_slice(&self.chroma_tx);
        C::scratch_chroma_tx_cf_mut(scratch).clear();
        C::scratch_chroma_tx_cf_mut(scratch).extend_from_slice(C::replay_chroma_cf(self));
        scratch.chroma_tx_txtp.clear();
        scratch
            .chroma_tx_txtp
            .extend_from_slice(&self.chroma_tx_txtp);
        scratch.chroma_tx_eob.clear();
        scratch.chroma_tx_eob.extend_from_slice(&self.chroma_tx_eob);

        scratch.reset_replay_cursors();
    }
}

/// `Dav2dTaskContext` used by the luma recon leaf). `is_coded[0]` tracks the
/// 64x64 grid of decoded luma tx blocks for top-right / bottom-left availability.
pub struct ReconScratch {
    pub is_coded: [[u64; 64]; 2],
    /// Partition of the current superblock root (luma tree), which decides the
    /// coding order of its quadrants for the IntraBC reference area.
    pub(crate) ibc_root_bp: BlockPartition,
    /// SDP semi-decoupled partitioning: when the luma-only tree decodes a block
    /// it records its intra direction mode (and FSC flag) into this 16x16 map
    /// (indexed `(by & 15) * 16 + (bx & 15)`), which the chroma-only tree reads
    pub luma_intra_dir_mode_map: [u8; 256],
    pub luma_fsc_map: [u8; 256],
    /// Chroma coefficient / metadata storage used to split the chroma decode of
    /// a >64px block into a coef-read phase (with the first luma 64x64) and a
    /// recon phase (with the last), mirroring the `cbs_stage` mechanism in
    pub chroma_cf8: Vec<i16>,
    pub chroma_cf32: Vec<i32>,
    /// Per-TU chroma transform types / EOBs of the current chroma block, in
    /// 4px units (a 256x256 4:4:4 block has `MAX_CHROMA_TU` of them).
    pub chroma_txtp: Box<[[u16; 2]; MAX_CHROMA_TU]>,
    pub chroma_eob: Box<[[i16; 2]; MAX_CHROMA_TU]>,
    /// IntraBC chroma: co-located luma transform type of the coding block's
    /// origin, used to seed chroma TUs when chroma covers several luma blocks.
    pub ibc_uv_txtp_seed: u16,
    pub chroma_u_has_cf: i32,
    /// Deferred chroma residual payloads for entropy/recon replay.
    chroma_tx: Vec<ChromaTxRecord>,
    chroma_tx_cf8: Vec<i16>,
    chroma_tx_cf32: Vec<i32>,
    pub(crate) chroma_tx_txtp: Vec<[u16; 2]>,
    pub(crate) chroma_tx_eob: Vec<[i16; 2]>,
    chroma_tx_rpos: usize,
    /// Parsed block replay stream.
    block_rec: Vec<BlockRecord>,
    block_rpos: usize,
    /// Packed palette index maps of the recorded palette blocks.
    pal_idx_rec: Vec<u8>,
    /// Spatial refmvs of the luma blocks under each sub-8x8 chroma block, read
    /// by its chroma MC (`sub8x8_refmvs`); the `rt.r` ring they live in is
    /// overwritten by later superblocks before a deferred replay.
    sub8x8_rec: Vec<refmvs::Block>,
    sub8x8_rpos: usize,
    /// The refmvs tile a deferred replay reconstructs with (only `r` and
    /// `rp_proj_off` are read by reconstruction).
    replay_rt: Option<Box<refmvs::Tile>>,
    /// Which half of each block the inter walkers run (see `SplitPhase`).
    pub(crate) split_phase: SplitPhase,
    /// Deferred luma transform payloads for future entropy/recon split.
    /// `luma_tx` records order; `luma_tx_cf` owns the corresponding coefficient
    /// slices. `luma_tx_rpos` is the replay cursor used by ReconOnly.
    luma_tx: Vec<LumaTxRecord>,
    luma_tx_cf8: Vec<i16>,
    luma_tx_cf32: Vec<i32>,
    luma_tx_rpos: usize,
    /// Per-4x4 luma transform type map (full txtp incl. secondary-tx bits),
    /// indexed `(by & 15) * 16 + (bx & 15)`. Written by the luma residual walk
    pub txtp_map: [u16; 256],
    /// TIP per-8x8 refined-MV grid (`t->rmv`): a 32x32 grid (one entry per 8x8
    /// unit within a 256x256 superblock, since sb256 TIP blocks are 256 wide)
    /// of `[2 versions][2 refs]` MVs. Written
    /// by the luma `tip_pred` (version 0 = luma MV post-refine, version 1 =
    /// chroma-scaled MV) and read back by the chroma `rmv_uvpred`. Indexed
    /// `((by & 63) >> 1) * 32 + ((bx & 63) >> 1)`.
    pub rmv: [[[Mv; 2]; 2]; 1024],
    /// Above/left palette-color cache (`t->al_pal`): `[a/l][bx4|by4][8 colors]`,
    /// indexed by `bx & 63` (above) / `by & 63` (left). Written by the palette
    /// recon (`copy_pal_block_y`) and read by `read_pal_plane` to build the
    /// per-block palette color cache. Never explicitly reset — gating is via the
    pub al_pal: [[[u16; 8]; 64]; 2],
    /// Current palette block's color list (`t->scratch.pal`, 8 entries). Filled
    /// by `read_pal_plane` during parse and consumed by the palette recon fill.
    pub pal: [u16; 8],
    /// Current palette block's packed index map (`t->scratch.pal_idx_y`). `pack`
    /// stores two indices per byte; sized for the largest palette block (64x64).
    pub pal_idx_y: Box<[u8; 64 * 64]>,
    /// Unpacked palette index scratch (avoids a per-block heap alloc).
    pub pal_idx_unpack: Box<[u8; 64 * 64]>,
    /// Reusable coefficient-level neighbor map for `decode_coefs` (worst case
    /// 33*33 = 1089). Only the prefix actually used by the current transform is
    /// cleared per block, so small TUs avoid a full 1089-byte memset.
    pub coef_levels: [i8; 1089],
    /// Non-zero coefficient records replayed by the sign pass.
    pub coef_nz: [u32; 1024],
    /// Reusable inverse-transform scratch (`Txfm2d` buffer)
    pub itx_tmp: Box<[i32; crate::itx_2d::ITX_TMP_PIXELS]>,
    /// Reusable compound-prediction temporary planes. Compound inter used to
    /// allocate two `Vec<i16>` buffers for every luma/chroma block; these buffers
    /// are taken out around the MC/blend step so `ReconCtx` can still be borrowed
    /// mutably by the prediction helpers.
    compound_tmp0: Vec<i16>,
    compound_tmp1: Vec<i16>,
    /// Reusable inter MC mid-plane scratch for two-pass bilinear/8tap SIMD.
    inter_mc_tmp: Vec<i16>,
    /// Reusable 128x128 mask buffer for SEG/BACP compound blending.
    compound_seg_mask: Vec<u8>,
    /// Position of the current inter MC piece within its coding block, set
    /// while `recon_b_inter_split` predicts a >64px block per 64x64 piece.
    /// Only scaled-reference MC depends on it.
    pub(crate) mc_anchor: crate::scale::McAnchor,
    /// Chroma-subsampled DIFFWTD mask of the current chroma unit of a split
    /// (>64px) compound block, filled piece by piece by the luma pass (stride:
    /// the unit's chroma width). `compound_seg_mask` is cleared per call.
    pub(crate) split_seg_mask: Vec<u8>,
    /// Set while a >64px TIP block, already predicted as a whole, walks its
    /// 64x64 pieces to read and apply the residual in bitstream order.
    pub(crate) tip_resid_only: bool,
}

impl Default for ReconScratch {
    fn default() -> Self {
        Self {
            is_coded: [[0u64; 64]; 2],
            ibc_root_bp: BlockPartition::Invalid,
            luma_intra_dir_mode_map: [0u8; 256],
            luma_fsc_map: [0u8; 256],
            chroma_cf8: Vec::new(),
            chroma_cf32: Vec::new(),
            chroma_txtp: Box::new([[0u16; 2]; MAX_CHROMA_TU]),
            chroma_eob: Box::new([[-1i16; 2]; MAX_CHROMA_TU]),
            ibc_uv_txtp_seed: 0,
            chroma_u_has_cf: 0,
            chroma_tx: Vec::new(),
            chroma_tx_cf8: Vec::new(),
            chroma_tx_cf32: Vec::new(),
            chroma_tx_txtp: Vec::new(),
            chroma_tx_eob: Vec::new(),
            chroma_tx_rpos: 0,
            block_rec: Vec::new(),
            block_rpos: 0,
            pal_idx_rec: Vec::new(),
            sub8x8_rec: Vec::new(),
            sub8x8_rpos: 0,
            replay_rt: None,
            split_phase: SplitPhase::Fused,
            luma_tx: Vec::new(),
            luma_tx_cf8: Vec::new(),
            luma_tx_cf32: Vec::new(),
            luma_tx_rpos: 0,
            txtp_map: [0u16; 256],
            rmv: [[[Mv::default(); 2]; 2]; 1024],
            al_pal: [[[0u16; 8]; 64]; 2],
            pal: [0u16; 8],
            pal_idx_y: Box::new([0u8; 64 * 64]),
            pal_idx_unpack: Box::new([0u8; 64 * 64]),
            coef_levels: [0i8; 1089],
            coef_nz: [0u32; 1024],
            itx_tmp: Box::new([0i32; crate::itx_2d::ITX_TMP_PIXELS]),
            compound_tmp0: Vec::new(),
            compound_tmp1: Vec::new(),
            inter_mc_tmp: Vec::new(),
            compound_seg_mask: Vec::new(),
            mc_anchor: crate::scale::McAnchor::default(),
            split_seg_mask: Vec::new(),
            tip_resid_only: false,
        }
    }
}

impl ReconScratch {
    #[inline]
    pub(crate) fn take_chroma_cf<C: DecodeCoeff>(&mut self) -> Vec<C> {
        core::mem::take(C::scratch_chroma_cf_mut(self))
    }

    #[inline]
    pub(crate) fn put_chroma_cf<C: DecodeCoeff>(&mut self, v: Vec<C>) {
        *C::scratch_chroma_cf_mut(self) = v;
    }

    #[inline]
    pub(crate) fn chroma_tx_cf<C: DecodeCoeff>(&self) -> &[C] {
        // SAFETY-free dispatch through the concrete trait impl.
        C::scratch_chroma_tx_cf_ref(self)
    }

    #[inline]
    pub(crate) fn chroma_tx_cf_mut<C: DecodeCoeff>(&mut self) -> &mut Vec<C> {
        C::scratch_chroma_tx_cf_mut(self)
    }

    #[inline]
    pub(crate) fn luma_tx_cf<C: DecodeCoeff>(&self) -> &[C] {
        C::scratch_luma_cf_ref(self)
    }

    #[inline]
    pub(crate) fn luma_tx_cf_mut<C: DecodeCoeff>(&mut self) -> &mut Vec<C> {
        C::scratch_luma_cf_mut(self)
    }

    #[inline]
    fn trim_retained_capacity(&mut self) {
        drop_vec_if_capacity_gt(&mut self.chroma_cf8, MAX_RETAINED_REPLAY_COEF_BYTES);
        drop_vec_if_capacity_gt(&mut self.chroma_cf32, MAX_RETAINED_REPLAY_COEF_BYTES);
        drop_vec_if_capacity_gt(
            &mut self.chroma_tx,
            MAX_RETAINED_REPLAY_RECORDS * core::mem::size_of::<ChromaTxRecord>(),
        );
        drop_vec_if_capacity_gt(&mut self.chroma_tx_cf8, MAX_RETAINED_REPLAY_COEF_BYTES);
        drop_vec_if_capacity_gt(&mut self.chroma_tx_cf32, MAX_RETAINED_REPLAY_COEF_BYTES);
        drop_vec_if_capacity_gt(
            &mut self.block_rec,
            MAX_RETAINED_REPLAY_RECORDS * core::mem::size_of::<BlockRecord>(),
        );
        drop_vec_if_capacity_gt(
            &mut self.luma_tx,
            MAX_RETAINED_REPLAY_RECORDS * core::mem::size_of::<LumaTxRecord>(),
        );
        drop_vec_if_capacity_gt(&mut self.luma_tx_cf8, MAX_RETAINED_REPLAY_COEF_BYTES);
        drop_vec_if_capacity_gt(&mut self.luma_tx_cf32, MAX_RETAINED_REPLAY_COEF_BYTES);
        drop_vec_if_capacity_gt(
            &mut self.compound_tmp0,
            128 * 128 * core::mem::size_of::<i16>(),
        );
        drop_vec_if_capacity_gt(
            &mut self.compound_tmp1,
            128 * 128 * core::mem::size_of::<i16>(),
        );
        drop_vec_if_capacity_gt(
            &mut self.inter_mc_tmp,
            128 * (128 + 7) * core::mem::size_of::<i16>(),
        );
        drop_vec_if_capacity_gt(&mut self.compound_seg_mask, 128 * 128);
    }

    #[inline]
    fn reset_for_sbrow(&mut self, inter: bool) {
        self.is_coded = [[0u64; 64]; 2];
        self.luma_intra_dir_mode_map = [0u8; 256];
        self.luma_fsc_map = [0u8; 256];
        self.chroma_txtp.fill([0u16; 2]);
        self.chroma_eob.fill([-1i16; 2]);
        self.chroma_u_has_cf = 0;
        self.chroma_tx.clear();
        self.chroma_tx_cf8.clear();
        self.chroma_tx_cf32.clear();
        self.chroma_tx_txtp.clear();
        self.chroma_tx_eob.clear();
        self.chroma_tx_rpos = 0;
        self.block_rec.clear();
        self.block_rpos = 0;
        self.pal_idx_rec.clear();
        self.sub8x8_rec.clear();
        self.sub8x8_rpos = 0;
        self.split_phase = SplitPhase::Fused;
        self.luma_tx.clear();
        self.luma_tx_cf8.clear();
        self.luma_tx_cf32.clear();
        self.luma_tx_rpos = 0;
        self.txtp_map = [0u16; 256];
        if inter {
            self.rmv = [[[Mv::default(); 2]; 2]; 1024];
        }
        self.al_pal = [[[0u16; 8]; 64]; 2];
        self.pal = [0u16; 8];
        // coef_levels: decode_coefs zero-fills its used prefix per TU.
        // coef_nz: records[..nz_n] are written before read by construction.
        self.chroma_cf8.clear();
        self.chroma_cf32.clear();
        // pal_idx_y: read_pal_indices packs the full region pal_pred reads.
        // `itx_tmp` and the compound MC temporaries are fully overwritten on the
        // used prefix when taken. Keep their capacity across superblock rows.
    }

    #[inline]
    pub(crate) fn inter_mc_tmp_mut(&mut self) -> &mut Vec<i16> {
        &mut self.inter_mc_tmp
    }

    pub(crate) fn take_compound_tmp(&mut self, len: usize) -> [Vec<i16>; 2] {
        let mut tmp = [
            core::mem::take(&mut self.compound_tmp0),
            core::mem::take(&mut self.compound_tmp1),
        ];
        for v in &mut tmp {
            if v.len() != len {
                v.resize(len, 0);
            }
            v.fill(0);
        }
        tmp
    }

    #[inline]
    pub(crate) fn put_compound_tmp(&mut self, tmp: [Vec<i16>; 2]) {
        let [tmp0, tmp1] = tmp;
        self.compound_tmp0 = tmp0;
        self.compound_tmp1 = tmp1;
    }

    /// Zeroed compound/BACP segment mask of `len` entries (`w * h` of the
    /// block: up to 128x128 for coded blocks, 256x256 for sb256 TIP blocks).
    #[inline]
    pub(crate) fn take_compound_seg_mask(&mut self, len: usize) -> Vec<u8> {
        let mut mask = core::mem::take(&mut self.compound_seg_mask);
        mask.clear();
        mask.resize(len, 0);
        mask
    }

    #[inline]
    pub(crate) fn put_compound_seg_mask(&mut self, mask: Vec<u8>) {
        self.compound_seg_mask = mask;
    }

    /// Drop every queued replay payload (records, coefficients, palettes).
    fn clear_replay_fifos(&mut self) {
        self.block_rec.clear();
        self.pal_idx_rec.clear();
        self.sub8x8_rec.clear();
        self.sub8x8_rpos = 0;
        self.luma_tx.clear();
        self.luma_tx_cf8.clear();
        self.luma_tx_cf32.clear();
        self.chroma_tx.clear();
        self.chroma_tx_cf8.clear();
        self.chroma_tx_cf32.clear();
        self.chroma_tx_txtp.clear();
        self.chroma_tx_eob.clear();
        self.block_rpos = 0;
        self.luma_tx_rpos = 0;
        self.chroma_tx_rpos = 0;
    }

    #[inline]
    fn reset_replay_cursors(&mut self) {
        self.block_rpos = 0;
        self.sub8x8_rpos = 0;
        self.luma_tx_rpos = 0;
        self.chroma_tx_rpos = 0;
        self.is_coded = [[0u64; 64]; 2];
    }
}

fn make_refmv_tile(ra_len: usize, bw: i32, bh: i32) -> refmvs::Tile {
    refmvs::Tile {
        rp_proj_off: 0,
        rp_traj_off: 0,
        ra: vec![refmvs::Block::default(); ra_len.max(1)],
        ra_off: 0,
        ra_tl: refmvs::Block::default(),
        r: refmvs::zeroed_block_rows(),
        tile_col: refmvs::TileRange { start: 0, end: bw },
        tile_row: refmvs::TileRange { start: 0, end: bh },
        bank: refmvs::MvBank {
            mv: [[[Mv::default(); 2]; 4]; 9],
            cwp_idx: [[0; 4]; 3],
            reference: [RefPair::default(); 4],
            size: [0; 9],
            idx: [0; 9],
            hits: [0; 2],
            avail: 0,
        },
        warp: refmvs::WarpBank {
            mat: [[[0; 6]; 4]; 7],
            warp_type: [[0; 4]; 7],
            hits: 0,
            size: [0; 7],
            idx: [0; 7],
        },
    }
}

fn prepare_refmv_tile(rt: &mut refmvs::Tile, ra_len: usize, bw: i32, bh: i32) -> Result<(), ()> {
    let ra_len = ra_len.max(1);
    if rt.ra.len() != ra_len {
        if ra_len > rt.ra.len() {
            rt.ra
                .try_reserve_exact(ra_len - rt.ra.len())
                .map_err(|_| ())?;
        }
        rt.ra.resize(ra_len, refmvs::Block::default());
    }
    rt.rp_proj_off = 0;
    rt.rp_traj_off = 0;
    rt.ra_off = 0;
    rt.ra_tl = refmvs::Block::default();
    rt.tile_col = refmvs::TileRange { start: 0, end: bw };
    rt.tile_row = refmvs::TileRange { start: 0, end: bh };
    rt.bank.size = [0; 9];
    rt.bank.idx = [0; 9];
    rt.bank.hits = [0; 2];
    rt.bank.avail = 0;
    rt.warp.size = [0; 7];
    rt.warp.idx = [0; 7];
    rt.warp.hits = 0;
    Ok(())
}

struct DecodeWorkerScratch {
    rt: refmvs::Tile,
    recon_scratch: ReconScratch,
    part_w: Vec<u8>,
    ccso_tmp_buf: Vec<u8>,
    ccso_tmp_buf_hbd: Vec<u16>,
    recon_edge8: Box<[u8; 2048]>,
    recon_edge16: Box<[u16; 2048]>,
}

impl DecodeWorkerScratch {
    fn new(ra_len: usize, bw: i32, bh: i32) -> Self {
        Self {
            rt: make_refmv_tile(ra_len, bw, bh),
            recon_scratch: ReconScratch::default(),
            part_w: Vec::new(),
            ccso_tmp_buf: Vec::new(),
            ccso_tmp_buf_hbd: Vec::new(),
            recon_edge8: Box::new([0u8; 2048]),
            recon_edge16: Box::new([0u16; 2048]),
        }
    }

    fn prepare(&mut self, ra_len: usize, bw: i32, bh: i32) -> Result<(), ()> {
        prepare_refmv_tile(&mut self.rt, ra_len, bw, bh)?;
        self.part_w.clear();
        Ok(())
    }

    fn trim_retained_capacity(&mut self) {
        if self.rt.ra.capacity() > MAX_RETAINED_WORKER_RA_BLOCKS {
            self.rt.ra = Vec::new();
        }
        drop_vec_if_capacity_gt(&mut self.part_w, MAX_RETAINED_PARTITION_BYTES);
        drop_vec_if_capacity_gt(&mut self.ccso_tmp_buf, MAX_RETAINED_CCSO_TMP_BYTES);
        drop_vec_if_capacity_gt(&mut self.ccso_tmp_buf_hbd, MAX_RETAINED_CCSO_TMP_BYTES);
        self.recon_scratch.trim_retained_capacity();
    }
}

trait DecodeEdgePixel: Pixel {
    fn edge_mut<'a>(
        edge8: &'a mut Box<[u8; 2048]>,
        edge16: &'a mut Box<[u16; 2048]>,
    ) -> &'a mut [Self; 2048];
}

impl DecodeEdgePixel for u8 {
    #[inline(always)]
    fn edge_mut<'a>(
        edge8: &'a mut Box<[u8; 2048]>,
        _edge16: &'a mut Box<[u16; 2048]>,
    ) -> &'a mut [Self; 2048] {
        edge8.as_mut()
    }
}

impl DecodeEdgePixel for u16 {
    #[inline(always)]
    fn edge_mut<'a>(
        _edge8: &'a mut Box<[u8; 2048]>,
        edge16: &'a mut Box<[u16; 2048]>,
    ) -> &'a mut [Self; 2048] {
        edge16.as_mut()
    }
}

const MAX_RETAINED_WORKER_RA_BLOCKS: usize = 1 << 20;
const MAX_RETAINED_PARTITION_BYTES: usize = 1 << 20;
const MAX_RETAINED_CCSO_TMP_BYTES: usize = 2 << 20;
const MAX_RETAINED_REPLAY_RECORDS: usize = 1 << 18;
const MAX_RETAINED_REPLAY_COEF_BYTES: usize = 8 << 20;

#[inline]
fn drop_vec_if_capacity_gt<T>(v: &mut Vec<T>, max_bytes: usize) {
    let elem = core::mem::size_of::<T>().max(1);
    if v.capacity() > max_bytes / elem {
        // Release the allocation, not just the contents.
        v.clear();
        v.shrink_to_fit();
    }
}

std::thread_local! {
    /// Per-pool-worker decode scratch that used to allocate/zero ~512 KiB of
    /// ref-MV state plus recon scratch every frame.
    static WORKER_SCRATCH: core::cell::RefCell<Option<DecodeWorkerScratch>> =
        const { core::cell::RefCell::new(None) };
}

/// Release caller-thread TLS decode scratch. Worker-thread TLS is destroyed when
/// the decoder's private thread pool is dropped; this helper covers the caller
/// thread used by ST decode and by the scoped MT participant.
pub(crate) fn clear_thread_local_decode_scratch() {
    WORKER_SCRATCH.with(|ws| {
        *ws.borrow_mut() = None;
    });
    LUMA_SNAP.with(|snap| {
        *snap.borrow_mut() = Vec::new();
    });
    LUMA_SNAP_HBD.with(|snap| {
        *snap.borrow_mut() = Vec::new();
    });
    FILTER_CCSO_TMP.with(|tmp| {
        *tmp.borrow_mut() = (Vec::new(), Vec::new());
    });
    // Transforms expect zeroed coefficients and only zero what they consume, so
    // a block abandoned halfway would leak into the next one.
    CF_SCRATCH_8.with(|cf| cf.borrow_mut().fill(0));
    CF_SCRATCH_16.with(|cf| cf.borrow_mut().fill(0));
    refmvs::clear_thread_local_tmvs_scratch();
    crate::pixel::clear_emu_pools();
}

/// Runs one thread's share of a dispatch whose threads wait for each other's
/// progress. A panic there would leave the others waiting forever for work that
/// never completes, so it is reported through `failed` (which every waiting
/// loop polls) instead of being propagated, and this thread's scratch is reset.
pub(crate) fn run_or_flag(failed: &std::sync::atomic::AtomicBool, body: impl FnOnce()) {
    if let Err(payload) = crate::mtpool::catch_panic(body) {
        failed.store(true, std::sync::atomic::Ordering::Release);
        crate::mtpool::drop_panic_payload(payload);
        clear_thread_local_decode_scratch();
    }
}

/// Mutable reconstruction borrows bundled so only one new param threads through
/// decode_sb's recursion (Rust auto-reborrows &mut ReconCtx at each call).
pub struct ReconCtx<'a, 'f, BD: BitDepth> {
    pub bd: BD,
    pub dst_y: &'a mut [BD::Pixel],
    pub dst_u: &'a mut [BD::Pixel],
    pub dst_v: &'a mut [BD::Pixel],
    pub cdf_coef: &'a mut crate::cdf::CdfCoefContext,
    pub cf: &'a mut [BD::Coef],
    pub frame: &'a ReconFrameCtx<'f>,
    /// built once per frame; consumed by the compound + interintra recon.
    pub masks: &'f crate::wedge::Masks,
    /// Per-superblock recon scratch (is_coded grid). Reset by the caller at each
    /// superblock boundary, mirroring the C `memset(t->is_coded, ...)`.
    pub scratch: &'a mut ReconScratch,
    /// Temporary edge buffer for `prepare_intra_edges` (`t->scratch.edge`,
    /// 257 entries wide; we use a generous fixed slab indexed from the middle).
    pub edge: &'a mut [BD::Pixel],
    /// Current-frame segment id map (`f->cur_segmap`), `b4_stride * bh` entries.
    /// Written by decode_b over the block footprint when segmentation is enabled.
    pub cur_segmap: &'a mut [u8],
    /// Previous-frame segment map (`f->prev_segmap`), present only when the frame
    /// has a primary reference; `None` for frame-0 / no-primary-ref keyframes.
    pub prev_segmap: Option<&'a [u8]>,
    /// `f->b4_stride` — row stride of the segment maps (in 4x4 units).
    pub b4_stride: isize,
    /// Chroma segment-id map (`f->lf.segmap_uv`), written per chroma block when
    /// segmentation + chroma deblock are on; consumed by the deblock UV pass.
    pub segmap_uv: &'a mut [u8],
    /// `f->lf.uv_segmap_stride`; 0 when `segmap_uv` is unused.
    pub segmap_uv_stride: isize,
    /// Running per-superblock quantizer index (`ts->last_qidx`). Updated by the
    /// per-SB delta-q parse; seeded from `frame_hdr.quant.yac` at tile start.
    pub last_qidx: i32,
    /// Per-superblock recomputed dequant tables (`ts->dqmem`).
    pub dqmem: [[[u32; 2]; 3]; crate::headers::MAX_SEGMENTS],
    /// Currently active dequant tables (`ts->dq`): either the frame-wide
    /// `recon.frame.dq` or `dqmem` when a per-SB delta-q shifts the qindex.
    pub dq_active: [[[u32; 2]; 3]; crate::headers::MAX_SEGMENTS],
    /// Set when a parsed seg_id is out of range (`seg_id >= 16`), mirroring the
    /// C `return -1` that aborts the frame.
    pub seg_id_err: bool,
    /// Loop-filter mask array (`f->lf.mask` / per-SB `Av2Filter`) — the gdf,
    /// cdef-index and ccso reads write into it and read neighbor SB values.
    pub lf_mask: &'a mut [crate::lf_mask::Av2Filter],
    /// Index of the current superblock's `Av2Filter` within `lf_mask`.
    pub lf_idx: usize,
    /// `f->sb256w` — superblock-row stride into `lf_mask` (for top neighbor).
    pub sb256w: i32,
    /// Current-frame CCSO map (`f->cur_ccsomap`), written per-SB; empty if unused.
    pub cur_ccsomap: &'a mut [u8],
    /// Previous-frame CCSO maps (`f->prev_ccsomap`); `None` per plane if absent.
    pub prev_ccsomap: [Option<&'a [u8]>; 3],
    /// Per-tile reference-MV state (`t->rt`): spatial `r` grid + above-row `ra` +
    /// MV/warp banks. Maintained via splat for every block so IntraBC block
    pub rt: &'a mut refmvs::Tile,
    /// Frame-level reference-MV state (`f->rf`): iw4/ih4/sbsz + header refs.
    pub rf: &'a refmvs::Frame,
    /// Current-frame temporal MV grid (`f->mvs` == `rf.rp`), written by the inter
    /// splat so later frames can reference these MVs. Empty when ref_frame_mvs is
    /// disabled. Held separately from `rf` (which is shared immutably) so the
    /// per-block temporal save can mutate it.
    pub cur_mvs: &'a mut [refmvs::TemporalBlock],
    /// Per-reference picture pixel planes for inter motion compensation
    /// (`f->refp[i].p`). `None` for refs the current frame does not use.
    pub refp: &'a [Option<std::sync::Arc<crate::picture::Picture>>; 7],
    /// Per-reference scaling parameters (`f->svc[i]`); scale==0 means unscaled.
    pub svc: &'a [[ScalableMotionParams; 2]; 7],
    /// Inter-chroma `u_has_cf` flag (`t->u_has_cf`): set by the U plane's coef
    /// decode, consumed by the V plane's context (decode_coefs). Per chroma block.
    pub scratch_u_has_cf: i32,
    /// Sequence/frame headers needed by `refmvs_find` for IntraBC candidates.
    pub seq_hdr: &'a crate::headers::SequenceHeader,
    pub frm_hdr: &'a FrameHeader,
    /// Per-block derived warp motion parameters (`t->warpmv[0..2]`), computed in
    /// the inter MV-resolution step and consumed by `recon_b_inter`'s warp MC.
    pub warpmv: [crate::headers::WarpedMotionParams; 2],
    /// Above-superblock-row edge context snapshot (`t->a_sb_cache`). Taken at the
    /// start of each superblock from the above-row block context, before the
    /// current SB's blocks overwrite it. Inter warp/single-ref/has_cs_ext context
    /// derivations consult this (at 8x8 resolution) for blocks at the SB top edge,
    /// because the 8x8 rounding can otherwise read `a` entries already clobbered
    pub a_sb_cache: crate::env::SBEdgeCtx,
    /// Per-plane block-adaptive weighted prediction state (`t->pb.bawp[plane]` =
    /// alpha/beta). The luma plane derives alpha/beta from neighbor templates;
    /// chroma reuses the luma alpha. Sub-blocks of a >64px partition reuse the
    pub bawp_ab: [(i32, i32); 3],
}

/// Arguments for one tile/superblock-row entropy/reconstruction pass.
///
/// This used to be a 30+ argument function. Keeping the frequently-mutated
/// frame/tile state in one named packet makes the call sites audit-able without
/// changing the hot decode path after inlining.
pub(crate) struct DecodeTileSbrowEntropyCtx<
    'a,
    'f,
    BD: BitDepth,
    const UPDATE_CDF: bool,
    M: MsacReader<UPDATE_CDF>,
> {
    pub(crate) bd: BD,
    pub(crate) fi: &'a SbFrameInfo,
    pub(crate) frame_hdr: &'a FrameHeader,
    pub(crate) ts: &'a mut crate::internal::TileState,
    pub(crate) msac: &'a mut M,
    pub(crate) a_arr: &'a mut [BlockContext],
    pub(crate) lf_mask: &'a mut [crate::lf_mask::Av2Filter],
    pub(crate) lr_mask: &'a mut [crate::lf_mask::Av2Restoration],
    /// `TileSeamLpf::right` / `bottom` (see there), plus its `h4` / `w4`.
    pub(crate) seam_right: &'a mut [u8],
    pub(crate) seam_bottom: &'a mut [u8],
    pub(crate) seam_h4: usize,
    pub(crate) seam_w4: usize,
    pub(crate) l: &'a mut BlockContext,
    pub(crate) dst_y: &'a mut [BD::Pixel],
    pub(crate) dst_u: &'a mut [BD::Pixel],
    pub(crate) dst_v: &'a mut [BD::Pixel],
    pub(crate) cf: &'a mut [BD::Coef],
    pub(crate) recon_scratch: &'a mut ReconScratch,
    pub(crate) recon_edge: &'a mut [BD::Pixel; 2048],
    pub(crate) recon_frame: &'a ReconFrameCtx<'f>,
    pub(crate) cur_segmap: &'a mut [u8],
    pub(crate) prev_segmap: Option<&'a [u8]>,
    pub(crate) segmap_uv: &'a mut [u8],
    pub(crate) segmap_uv_stride: isize,
    pub(crate) cur_ccsomap: &'a mut [u8],
    pub(crate) prev_ccsomap: [Option<&'a [u8]>; 3],
    pub(crate) part_w: &'a mut Vec<u8>,
    pub(crate) part_r: &'a [u8],
    pub(crate) by: i32,
    pub(crate) sb256w: i32,
    pub(crate) pass: u8,
    pub(crate) root_bs: BlockSize,
    pub(crate) c_root_bs: BlockSize,
    pub(crate) rt: &'a mut refmvs::Tile,
    pub(crate) rf: &'a refmvs::Frame,
    pub(crate) cur_mvs: &'a mut [refmvs::TemporalBlock],
    pub(crate) refp: &'a [Option<std::sync::Arc<crate::picture::Picture>>; 7],
    pub(crate) svc: &'a [[ScalableMotionParams; 2]; 7],
    pub(crate) seq_hdr: &'a crate::headers::SequenceHeader,
    pub(crate) frm_hdr: &'a FrameHeader,
    pub(crate) masks: &'a crate::wedge::Masks,
    /// Split passes: where to hand the parsed row's superblocks instead of
    /// reconstructing them here (`None`: reconstruct in this call).
    pub(crate) replay_out: Option<&'a mut Vec<(i32, SbReplayStore)>>,
}

/// A parsed superblock row waiting for reconstruction on any worker.
struct RowJob {
    stores: Vec<(i32, SbReplayStore)>,
    rp_proj_off: usize,
    by: i32,
}

/// Bytes behind the symbol reader a reconstruction worker hands to
/// `decode_sb`, which never reads it in the reconstruction pass.
static REPLAY_MSAC_BUF: [u8; 64] = [0u8; 64];

std::thread_local! {
    /// CDFs a reconstruction worker hands to `decode_sb` (never read there).
    static REPLAY_CDF: core::cell::RefCell<Option<Box<crate::cdf::CdfContext>>> =
        const { core::cell::RefCell::new(None) };
}

/// Per-superblock wait / publish hooks of a wavefront row (see
/// [`ReplayRowCtx::wavefront`]).
pub(crate) type WavefrontHooks<'a> = (&'a dyn Fn(usize) -> bool, &'a dyn Fn(usize));

/// One parsed superblock row to reconstruct (see [`replay_tile_sbrow`]).
pub(crate) struct ReplayRowCtx<
    'a,
    'f,
    BD: BitDepth,
    const UPDATE_CDF: bool,
    M: MsacReader<UPDATE_CDF>,
> {
    pub(crate) bd: BD,
    pub(crate) fi: &'a SbFrameInfo,
    /// Only to satisfy `decode_sb`'s signature: the reconstruction pass reads
    /// no symbols and no CDFs.
    pub(crate) msac: &'a mut M,
    pub(crate) cdf: &'a mut crate::cdf::CdfContext,
    pub(crate) lf_mask: &'a mut [crate::lf_mask::Av2Filter],
    pub(crate) dst_y: &'a mut [BD::Pixel],
    pub(crate) dst_u: &'a mut [BD::Pixel],
    pub(crate) dst_v: &'a mut [BD::Pixel],
    pub(crate) cf: &'a mut [BD::Coef],
    pub(crate) recon_scratch: &'a mut ReconScratch,
    pub(crate) recon_edge: &'a mut [BD::Pixel; 2048],
    pub(crate) recon_frame: &'a ReconFrameCtx<'f>,
    pub(crate) cur_segmap: &'a mut [u8],
    pub(crate) prev_segmap: Option<&'a [u8]>,
    pub(crate) segmap_uv: &'a mut [u8],
    pub(crate) segmap_uv_stride: isize,
    pub(crate) cur_ccsomap: &'a mut [u8],
    pub(crate) prev_ccsomap: [Option<&'a [u8]>; 3],
    pub(crate) by: i32,
    pub(crate) sb256w: i32,
    pub(crate) root_bs: BlockSize,
    pub(crate) c_root_bs: BlockSize,
    /// The sbrow's offset into the projected temporal MVs (TIP blocks).
    pub(crate) rp_proj_off: usize,
    pub(crate) rf: &'a refmvs::Frame,
    pub(crate) cur_mvs: &'a mut [refmvs::TemporalBlock],
    pub(crate) refp: &'a [Option<std::sync::Arc<crate::picture::Picture>>; 7],
    pub(crate) svc: &'a [[ScalableMotionParams; 2]; 7],
    pub(crate) seq_hdr: &'a crate::headers::SequenceHeader,
    pub(crate) frm_hdr: &'a FrameHeader,
    pub(crate) masks: &'a crate::wedge::Masks,
    /// Wavefront hooks: `wait(i)` blocks until superblock `i` of the row may
    /// be reconstructed (returns false to abort), `done(i + 1)` publishes
    /// that superblocks `0..=i` are reconstructed.
    pub(crate) wavefront: Option<WavefrontHooks<'a>>,
}

/// Reconstruct one parsed superblock row of a tile from its stores (split
/// passes). Reconstruction reads nothing the entropy pass keeps: its block
/// contexts are scratch, and its refmvs tile only needs the sbrow's projection
/// offset (the sub-8x8 chroma neighbours come from the records). So it can run
/// on any thread once the row is parsed and the rows above are reconstructed.
pub(crate) fn replay_tile_sbrow<BD: BitDepth, const UPDATE_CDF: bool, M: MsacReader<UPDATE_CDF>>(
    ctx: ReplayRowCtx<'_, '_, BD, UPDATE_CDF, M>,
    stores: &[(i32, SbReplayStore)],
) -> Result<(), ()>
where
    BD::Coef: DecodeCoeff,
{
    let ReplayRowCtx {
        bd,
        fi,
        msac,
        cdf,
        lf_mask,
        dst_y,
        dst_u,
        dst_v,
        cf,
        recon_scratch,
        recon_edge,
        recon_frame,
        cur_segmap,
        prev_segmap,
        segmap_uv,
        segmap_uv_stride,
        cur_ccsomap,
        prev_ccsomap,
        by,
        sb256w,
        root_bs,
        c_root_bs,
        rp_proj_off,
        rf,
        cur_mvs,
        refp,
        svc,
        seq_hdr,
        frm_hdr,
        masks,
        wavefront,
    } = ctx;
    let sb256y = by >> 6;
    // Reconstruct the parsed row. Reconstruction reads nothing the entropy
    // pass keeps: its block contexts are scratch, and its refmvs tile only
    // needs the sbrow's projection offset (the sub-8x8 chroma neighbours come
    // from the records).
    {
        let mut replay_rt = recon_scratch
            .replay_rt
            .take()
            .unwrap_or_else(|| Box::new(make_refmv_tile(1, 0, 0)));
        replay_rt.rp_proj_off = rp_proj_off;
        let mut replay_a = BlockContext::default();
        let mut replay_l = BlockContext::default();
        for (sb_i, (sb_bx, store)) in stores.iter().enumerate() {
            if let Some((wait, _)) = wavefront {
                if !wait(sb_i) {
                    recon_scratch.replay_rt = Some(replay_rt);
                    return Err(());
                }
            }
            let bx = *sb_bx;
            let lf_idx = ((bx >> 6) + sb256y * sb256w) as usize;
            store.load_into::<BD::Coef>(recon_scratch);
            let mut recon = ReconCtx {
                bd,
                dst_y: &mut *dst_y,
                dst_u: &mut *dst_u,
                dst_v: &mut *dst_v,
                cdf_coef: &mut cdf.coef,
                cf: &mut *cf,
                frame: recon_frame,
                masks,
                scratch: &mut *recon_scratch,
                edge: &mut recon_edge[..],
                cur_segmap: &mut *cur_segmap,
                prev_segmap,
                b4_stride: fi.b4_stride,
                segmap_uv: &mut *segmap_uv,
                segmap_uv_stride,
                last_qidx: 0,
                dqmem: *recon_frame.dq,
                dq_active: *recon_frame.dq,
                seg_id_err: false,
                lf_mask: &mut *lf_mask,
                lf_idx,
                sb256w,
                cur_ccsomap: &mut *cur_ccsomap,
                prev_ccsomap: [prev_ccsomap[0], prev_ccsomap[1], prev_ccsomap[2]],
                rt: &mut replay_rt,
                rf,
                cur_mvs: &mut *cur_mvs,
                refp,
                svc,
                scratch_u_has_cf: 0,
                seq_hdr,
                frm_hdr,
                warpmv: [crate::headers::WarpedMotionParams::default(); 2],
                a_sb_cache: crate::env::SBEdgeCtx::default(),
                bawp_ab: [(256, 0); 3],
            };
            let (mut bx_m, mut by_m, mut cbx, mut cby) = (bx, by, bx, by);
            let mut intra_region = 0i32;
            let mut sdp_cfl_disallowed = 0i32;
            let mut part_r_idx = 0usize;
            let mut replay_part_w: Vec<u8> = Vec::new();
            let mut replay_part_w_idx = 0usize;
            let mut recon_dir = 0i32;
            let mut sb_ctx = SbCtx {
                fi,
                bx: &mut bx_m,
                by: &mut by_m,
                cbx: &mut cbx,
                cby: &mut cby,
                intra_region: &mut intra_region,
                sdp_cfl_disallowed: &mut sdp_cfl_disallowed,
                a: &mut replay_a,
                l: &mut replay_l,
                msac: &mut *msac,
                cdf_m: &mut cdf.m,
                cdf_mv: &mut cdf.mv,
                cdf_dmv: &mut cdf.dmv,
                part_w: &mut replay_part_w,
                part_w_idx: &mut replay_part_w_idx,
                part_r: &store.part[..],
                part_r_idx: &mut part_r_idx,
                sdp_lr: None,
                mono_parent: (
                    false,
                    BlockSize::Invalid,
                    crate::levels::BlockPartition::None,
                ),
                mono_block_os: false,
            };
            let res = decode_sb(
                &mut sb_ctx,
                &mut recon,
                crate::internal::Pass::Recon as u8,
                root_bs,
                c_root_bs,
                &mut recon_dir,
            );
            recon.scratch.clear_replay_fifos();
            if res.is_err() {
                recon_scratch.replay_rt = Some(replay_rt);
                return Err(());
            }
            if let Some((_, done)) = wavefront {
                done(sb_i + 1);
            }
        }
        recon_scratch.replay_rt = Some(replay_rt);
    }

    Ok(())
}

/// Decode one superblock row of a tile (entropy/parse pass).
///
/// for the single-pass, single-thread case. Reads per-superblock restoration
/// info and CDEF index reset, then drives `decode_sb` across the row.
pub(crate) fn decode_tile_sbrow_entropy<
    BD: BitDepth,
    const UPDATE_CDF: bool,
    M: MsacReader<UPDATE_CDF>,
>(
    ctx: DecodeTileSbrowEntropyCtx<'_, '_, BD, UPDATE_CDF, M>,
) -> Result<(), ()>
where
    BD::Coef: DecodeCoeff,
{
    let DecodeTileSbrowEntropyCtx {
        bd,
        fi,
        frame_hdr,
        ts,
        msac,
        a_arr,
        lf_mask,
        lr_mask,
        seam_right,
        seam_bottom,
        seam_h4,
        seam_w4,
        l,
        dst_y,
        dst_u,
        dst_v,
        cf,
        recon_scratch,
        recon_edge,
        recon_frame,
        cur_segmap,
        prev_segmap,
        segmap_uv,
        segmap_uv_stride,
        cur_ccsomap,
        prev_ccsomap,
        part_w,
        part_r,
        by,
        sb256w,
        pass,
        root_bs,
        c_root_bs,
        rt,
        rf,
        cur_mvs,
        refp,
        svc,
        seq_hdr,
        frm_hdr,
        masks,
        replay_out,
    } = ctx;
    let sb_step = fi.sb_step;
    let sb256y = by >> 6;
    let tile_row = ts.tiling.row;
    let col_start = ts.tiling.col_start;
    let col_end = ts.tiling.col_end;
    let row_start = ts.tiling.row_start;
    let row_end = ts.tiling.row_end;

    let refmvs_active = fi.allow_intrabc || fi.is_inter_or_switch;

    // Per-worker reusable reconstruction scratch. The MV scratch is only
    // touched by inter refinement; intra frames skip its 4 KB re-clear.
    recon_scratch.reset_for_sbrow(refmvs_active);

    let mut sb_last_qidx = ts.last_qidx;
    let mut sb_dqmem = ts.dqmem;
    let mut sb_seg_err = false;

    if refmvs_active {
        crate::refmvs::tile_sbrow_init(
            rt,
            rf,
            col_start,
            col_end,
            row_start,
            row_end,
            by >> 1,
            tile_row,
        );
    }
    let is_key_or_intra = frame_hdr.is_key_or_intra();

    // Split passes: each superblock's parsed payload, reconstructed once the
    // whole row has been parsed.
    let mut row_replay: Vec<(i32, SbReplayStore)> = Vec::new();

    let mut bx = col_start;
    while bx < col_end {
        let a_idx = (tile_row * sb256w + (bx >> 6)) as usize;
        let lf_idx = ((bx >> 6) + sb256y * sb256w) as usize;

        // Reset is_coded for this superblock: whole-array store compiles to
        // inline vector stores instead of per-row memset calls.
        recon_scratch.is_coded = [[0u64; 64]; 2];

        // reset_context path); marks all 4x4 units intra (invalid mv) so that
        // not-yet-decoded neighbors are skipped by refmvs_find.
        if refmvs_active {
            crate::refmvs::reset_sb(
                rt,
                sb_step,
                seq_hdr.refmv_bank,
                is_key_or_intra,
                frm_hdr.tip.frame_mode,
                by,
                bx,
            );
        }

        // frame_mode==2 whole-frame TIP superblocks are not entropy decoded
        // loop-restoration info read, synthesizing a single TIP block per SB
        // instead. Those two reads only apply to the entropy/decode_sb path.
        let is_tip_frame = frm_hdr.tip.frame_mode == 2;

        // Reset CDEF indices for this superblock's coverage in the lf mask.
        if !is_tip_frame {
            match root_bs {
                BlockSize::Bs64x64 => {
                    let idx = (((bx & 0x30) >> 4) + ((by & 0x30) >> 2)) as usize;
                    lf_mask[lf_idx].cdef_idx[idx] = -1;
                }
                BlockSize::Bs128x128 => {
                    let idx = (((bx & 32) >> 4) + ((by & 32) >> 2)) as usize;
                    lf_mask[lf_idx].cdef_idx[idx] = -1;
                    lf_mask[lf_idx].cdef_idx[idx + 1] = -1;
                    lf_mask[lf_idx].cdef_idx[idx + 4] = -1;
                    lf_mask[lf_idx].cdef_idx[idx + 5] = -1;
                }
                BlockSize::Bs256x256 => {
                    for k in 0..16 {
                        lf_mask[lf_idx].cdef_idx[k] = -1;
                    }
                }
                _ => {}
            }
        }

        // Per-plane loop-restoration unit info. With SDP and a 64x64 root the
        // chroma planes are read later, between the luma and chroma trees.
        let sbsz = sb_step * 4;
        let sdp_root_split =
            root_bs == BlockSize::Bs64x64 && fi.sdp && !fi.is_inter_or_switch && !is_tip_frame;
        let lr_geom = SbLrGeom {
            bx,
            by,
            col_start,
            col_end,
            row_start,
            row_end,
            ss_hor: fi.ss_hor,
            ss_ver: fi.ss_ver,
            sbsz,
            sb256w,
        };
        if !is_tip_frame {
            read_sb_restoration(
                &mut *msac,
                &mut ts.cdf.m,
                &mut *lr_mask,
                &mut ts.ns_wiener_bank,
                frame_hdr,
                &lr_geom,
                0..if sdp_root_split { 1 } else { 3 },
            );
        }
        let mut dir = 0i32;
        let mut sdp_cfl_disallowed = 0i32;
        let mut intra_region = 0i32;
        let mut bx_m = bx;
        let mut by_m = by;
        let mut cbx = bx;
        let mut cby = by;
        let mut part_w_idx = 0usize;
        let mut part_r_idx = 0usize;

        // Active dequant tables for this superblock: frame-wide unless a prior
        // delta-q has shifted the running qindex away from `quant.yac`.
        let dq_active_init = if sb_last_qidx == fi.quant_yac {
            *recon_frame.dq
        } else {
            sb_dqmem
        };

        let mut recon = ReconCtx {
            bd,
            dst_y: &mut *dst_y,
            dst_u: &mut *dst_u,
            dst_v: &mut *dst_v,
            cdf_coef: &mut ts.cdf.coef,
            cf: &mut *cf,
            frame: recon_frame,
            masks,
            scratch: &mut *recon_scratch,
            edge: &mut recon_edge[..],
            cur_segmap: &mut *cur_segmap,
            prev_segmap,
            b4_stride: fi.b4_stride,
            segmap_uv: &mut *segmap_uv,
            segmap_uv_stride,
            last_qidx: sb_last_qidx,
            dqmem: sb_dqmem,
            dq_active: dq_active_init,
            seg_id_err: false,
            lf_mask: &mut *lf_mask,
            lf_idx,
            sb256w,
            cur_ccsomap: &mut cur_ccsomap[..],
            prev_ccsomap: [prev_ccsomap[0], prev_ccsomap[1], prev_ccsomap[2]],
            rt: &mut *rt,
            rf,
            cur_mvs: &mut *cur_mvs,
            refp,
            svc,
            scratch_u_has_cf: 0,
            seq_hdr,
            frm_hdr,
            warpmv: [crate::headers::WarpedMotionParams::default(); 2],
            a_sb_cache: crate::env::SBEdgeCtx::default(),
            bawp_ab: [(256, 0); 3],
        };

        // Snapshot the above-row block context into `a_sb_cache` before the
        // single-ref / has_cs_ext context derivations read this at the SB top
        // edge at 8x8 resolution. `ref` is always copied; `motion_mode` only
        // when there is a superblock above (otherwise the SB-top path is gated
        // off by `have_top`).
        if fi.is_inter_or_switch {
            let a_src = &a_arr[a_idx];
            recon.a_sb_cache.reference[0].copy_from_slice(&a_src.reference[0]);
            recon.a_sb_cache.reference[1].copy_from_slice(&a_src.reference[1]);
            if by > row_start {
                recon
                    .a_sb_cache
                    .motion_mode
                    .copy_from_slice(&a_src.motion_mode);
            }
        }

        if is_tip_frame {
            tip_frame_recon_sb(
                &mut recon,
                msac,
                &mut ts.cdf.m,
                &mut a_arr[a_idx],
                l,
                bx,
                by,
                root_bs,
                c_root_bs,
                fi,
            )?;
        } else {
            // IntraBC copies pre-filter pixels of this frame while parsing it,
            // so those frames keep the fused path.
            let split_capable = !fi.allow_intrabc;
            let wants_split =
                split_capable && (fi.n_passes > 1 || pass != crate::internal::PASS_ALL);

            if wants_split {
                let do_entropy = (pass & crate::internal::Pass::Entropy as u8) != 0;
                let do_recon = (pass & crate::internal::Pass::Recon as u8) != 0;

                // External split tasks will call this function once with
                // `pass=Entropy` and later with `pass=Recon`.  The old local
                // scaffold (`pass=PASS_ALL`, `n_passes>1`) still uses the same
                // owned store so both paths exercise identical replay payloads.
                let mut local_replay = SbReplayStore::default();

                if do_entropy {
                    {
                        let mut sb_ctx = SbCtx {
                            fi,
                            bx: &mut bx_m,
                            by: &mut by_m,
                            cbx: &mut cbx,
                            cby: &mut cby,
                            intra_region: &mut intra_region,
                            sdp_cfl_disallowed: &mut sdp_cfl_disallowed,
                            a: &mut a_arr[a_idx],
                            l: &mut *l,
                            msac: &mut *msac,
                            cdf_m: &mut ts.cdf.m,
                            cdf_mv: &mut ts.cdf.mv,
                            cdf_dmv: &mut ts.cdf.dmv,
                            part_w: &mut *part_w,
                            part_w_idx: &mut part_w_idx,
                            part_r,
                            part_r_idx: &mut part_r_idx,
                            sdp_lr: sdp_root_split.then_some(SdpLrRead {
                                lr_mask: &mut *lr_mask,
                                bank: &mut ts.ns_wiener_bank,
                                frame_hdr,
                                geom: lr_geom,
                            }),
                            mono_parent: (
                                false,
                                BlockSize::Invalid,
                                crate::levels::BlockPartition::None,
                            ),
                            mono_block_os: false,
                        };
                        decode_sb(
                            &mut sb_ctx,
                            &mut recon,
                            crate::internal::Pass::Entropy as u8,
                            root_bs,
                            c_root_bs,
                            &mut dir,
                        )?;
                    }

                    if do_recon {
                        local_replay.capture_from::<BD::Coef>(part_w, recon.scratch);
                        // Reconstructed after the whole row is parsed (below).
                        row_replay.push((bx, local_replay));
                    }
                }
                if do_recon && !do_entropy {
                    // A replay-only pass needs a preloaded store; not wired.
                    return Err(());
                }
            } else {
                if pass != crate::internal::PASS_ALL {
                    // Partial passes for inter/IntraBC are not safe until the MVRES
                    // replay path is wired.  Fail loudly rather than re-reading
                    // entropy or reconstructing with unresolved motion state.
                    return Err(());
                }
                let mut sb_ctx = SbCtx {
                    fi,
                    bx: &mut bx_m,
                    by: &mut by_m,
                    cbx: &mut cbx,
                    cby: &mut cby,
                    intra_region: &mut intra_region,
                    sdp_cfl_disallowed: &mut sdp_cfl_disallowed,
                    a: &mut a_arr[a_idx],
                    l: &mut *l,
                    msac: &mut *msac,
                    cdf_m: &mut ts.cdf.m,
                    cdf_mv: &mut ts.cdf.mv,
                    cdf_dmv: &mut ts.cdf.dmv,
                    part_w: &mut *part_w,
                    part_w_idx: &mut part_w_idx,
                    part_r,
                    part_r_idx: &mut part_r_idx,
                    sdp_lr: sdp_root_split.then_some(SdpLrRead {
                        lr_mask: &mut *lr_mask,
                        bank: &mut ts.ns_wiener_bank,
                        frame_hdr,
                        geom: lr_geom,
                    }),
                    mono_parent: (
                        false,
                        BlockSize::Invalid,
                        crate::levels::BlockPartition::None,
                    ),
                    mono_block_os: false,
                };
                decode_sb(
                    &mut sb_ctx,
                    &mut recon,
                    crate::internal::PASS_ALL,
                    root_bs,
                    c_root_bs,
                    &mut dir,
                )?;
            }
        }

        // Persist running delta-q state for the next superblock / sbrow.
        sb_last_qidx = recon.last_qidx;
        sb_dqmem = recon.dqmem;
        sb_seg_err |= recon.seg_id_err;

        // Save THIS superblock's bottom row into the above-row `ra` buffer (and
        // its top-left backup `ra_tl`) for the next SB row's neighbor access.
        // range so that `ra_tl` captures the correct per-SB top-left value; a
        // once-per-row save would leave `ra_tl` reflecting only the row's far
        // right edge and corrupt the SB-boundary top-left MV candidate.
        if refmvs_active {
            let crate::refmvs::Tile {
                r,
                ra,
                ra_tl,
                ra_off,
                ..
            } = &mut *recon.rt;
            crate::refmvs::save_tmvs(
                r,
                &mut ra[*ra_off..],
                ra_tl,
                bx >> 1,
                (bx + sb_step) >> 1,
                row_start >> 1,
                (by + sb_step) >> 1,
                rf.ih8,
                rf.iw8,
            );
        }

        bx += sb_step;
    }

    // Reconstruct the parsed row here, or hand it to the caller.
    if !row_replay.is_empty() {
        if let Some(out) = replay_out {
            out.append(&mut row_replay);
        } else {
            replay_tile_sbrow(
                ReplayRowCtx {
                    bd,
                    fi,
                    msac: &mut *msac,
                    cdf: &mut ts.cdf,
                    lf_mask: &mut *lf_mask,
                    dst_y: &mut *dst_y,
                    dst_u: &mut *dst_u,
                    dst_v: &mut *dst_v,
                    cf: &mut *cf,
                    recon_scratch: &mut *recon_scratch,
                    recon_edge: &mut *recon_edge,
                    recon_frame,
                    cur_segmap: &mut *cur_segmap,
                    prev_segmap,
                    segmap_uv: &mut *segmap_uv,
                    segmap_uv_stride,
                    cur_ccsomap: &mut *cur_ccsomap,
                    prev_ccsomap,
                    by,
                    sb256w,
                    root_bs,
                    c_root_bs,
                    rp_proj_off: rt.rp_proj_off,
                    rf,
                    cur_mvs: &mut *cur_mvs,
                    refp,
                    svc,
                    seq_hdr,
                    frm_hdr,
                    masks,
                    wavefront: None,
                },
                &row_replay,
            )?;
        }
    }

    // Write back the running per-tile delta-q state.
    ts.last_qidx = sb_last_qidx;
    ts.dqmem = sb_dqmem;

    // Capture this tile's right column (from `l`) and, on its last sbrow, its
    // bottom row (from `a`) for the deblocker's tile-seam clamp.
    let ss_hor = (seq_hdr.layout != crate::headers::PixelLayout::I444) as usize;
    let ss_ver = (seq_hdr.layout == crate::headers::PixelLayout::I420) as usize;
    let tiles = &frame_hdr.tiling.t;
    let tile_col = ts.tiling.col as usize;
    if tile_col + 1 < tiles.cols as usize {
        let by = by as usize;
        let rows = (sb_step as usize).min(row_end as usize - by);
        for (pl, src, ss) in [(0, &l.tx_lpf_y, 0), (1, &l.tx_lpf_uv, ss_ver)] {
            let base = (tile_col * 2 + pl) * seam_h4 + (by >> ss);
            let n = (rows + ss) >> ss;
            let off = (by & 63) >> ss;
            seam_right[base..base + n].copy_from_slice(&src[off..off + n]);
        }
    }
    let tile_row_u = tile_row as usize;
    if by + sb_step >= row_end && tile_row_u + 1 < tiles.rows as usize {
        let a_row = tile_row_u * sb256w as usize;
        for x4 in col_start as usize..(col_end as usize).min(seam_w4) {
            let a = &a_arr[a_row + (x4 >> 6)];
            seam_bottom[tile_row_u * 2 * seam_w4 + x4] = a.tx_lpf_y[x4 & 63];
        }
        for xc in (col_start as usize >> ss_hor)..((col_end as usize + ss_hor) >> ss_hor) {
            let a = &a_arr[a_row + ((xc << ss_hor) >> 6)];
            seam_bottom[(tile_row_u * 2 + 1) * seam_w4 + xc] = a.tx_lpf_uv[xc & (63 >> ss_hor)];
        }
    }

    // Abort the frame on an out-of-range segment id (C `return -1`).
    if sb_seg_err {
        return Err(());
    }

    // Error out on symbol-decoder overread. frame_mode==2 whole-frame TIP frames
    // carry no entropy data — their (empty) symbol decoder is never advanced, so
    if frm_hdr.tip.frame_mode != 2 && msac.cnt() <= -15 {
        return Err(());
    }

    Ok(())
}

/// Minimal shared-mutable view used only by the parallel tile-row decode below.
struct DisjointMut<T> {
    ptr: *mut T,
    len: usize,
}

impl<T> Clone for DisjointMut<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for DisjointMut<T> {}

// SAFETY: the wrapper is just a `(ptr, len)` pair; sharing it across threads is
// sound provided the disjointness invariant documented above is upheld by the
// caller (the tile-row partition).
unsafe impl<T: Send> Send for DisjointMut<T> {}
unsafe impl<T: Send> Sync for DisjointMut<T> {}

impl<T> DisjointMut<T> {
    fn new(s: &mut [T]) -> Self {
        Self {
            ptr: s.as_mut_ptr(),
            len: s.len(),
        }
    }
    /// SAFETY: the caller must only access indices that are disjoint from every
    /// other concurrent caller (guaranteed here by the tile-row partition).
    #[allow(clippy::mut_from_ref)]
    unsafe fn whole(&self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

/// Progress of the in-loop filters while they run alongside tile decode in
/// the parallel path. Bands are the 64-pixel filter bands (`by64`), roots the
/// superblock rows that loop restoration works on.
///
/// The order each stage waits for, with the rows it touches (luma, band `k`
/// starting at row `64k`):
/// - deblock `k` writes `[64k-8, 64k+64)`, in band order on one thread, and
///   waits until decode has finished band `k+1`. Later superblock rows only
///   read reconstruction from the rows just above them, so they never see
///   deblocked pixels.
/// - CDEF save `k` reads `[64k-2, 64k+58)` and needs deblock through `k+1`.
/// - CDEF filter `k` writes `[64k-8, 64k+56)` and reads seams saved by bands
///   `k-1` and `k`, so it needs saves through `k`.
/// - deblocking the last band of root `q` also takes q's loop-restoration
///   line backup, which reads the pre-CDEF rows of root `q` and the 2 rows
///   above it. CDEF and restoration must not overwrite those rows first.
/// - the tile-line save of band `k` reads the CDEF output just above row
///   `64k`, so it needs CDEF through `k`.
/// - loop restoration of root `r` writes its root's rows; it waits for CDEF
///   and tile-line saves through the first band of root `r+1`, as the
///   stage-by-stage order guarantees.
struct FilterOverlap {
    n_bands: usize,
    n_roots: usize,
    sb128: usize,
    cdef_on: bool,
    lr_on: bool,
    /// Held by the thread running the serial deblock / save / line-save chain.
    chain: std::sync::atomic::AtomicBool,
    deblocked: std::sync::atomic::AtomicUsize,
    saved: std::sync::atomic::AtomicUsize,
    filtered: Vec<std::sync::atomic::AtomicBool>,
    /// Bands `0..filtered_prefix` are all CDEF-filtered.
    filtered_prefix: std::sync::atomic::AtomicUsize,
    filter_next: std::sync::atomic::AtomicUsize,
    line_saved: std::sync::atomic::AtomicUsize,
    lr_next: std::sync::atomic::AtomicUsize,
    lr_done: std::sync::atomic::AtomicUsize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FilterStep {
    Did,
    Idle,
    Finished,
}

impl FilterOverlap {
    fn new(n_bands: usize, sb128: usize, cdef_on: bool, lr_on: bool) -> Self {
        use std::sync::atomic::{AtomicBool, AtomicUsize};
        Self {
            n_bands,
            n_roots: (n_bands + (1usize << sb128) - 1) >> sb128,
            sb128,
            cdef_on,
            lr_on,
            chain: AtomicBool::new(false),
            deblocked: AtomicUsize::new(0),
            saved: AtomicUsize::new(0),
            filtered: (0..n_bands).map(|_| AtomicBool::new(false)).collect(),
            filtered_prefix: AtomicUsize::new(0),
            filter_next: AtomicUsize::new(0),
            line_saved: AtomicUsize::new(0),
            lr_next: AtomicUsize::new(0),
            lr_done: AtomicUsize::new(0),
        }
    }

    /// Bands from the top whose CDEF output (deblock output with CDEF off) is
    /// final.
    fn cdef_final(&self) -> usize {
        use std::sync::atomic::Ordering::Acquire;
        if self.cdef_on {
            self.filtered_prefix.load(Acquire)
        } else {
            self.deblocked.load(Acquire)
        }
    }

    /// Bands that must be deblocked before anything may overwrite rows of
    /// root `q` or the 2 rows above it: deblocking the root's last band takes
    /// its loop-restoration line backup, which reads those rows pre-CDEF.
    fn backup_taken_through(&self, q: usize) -> usize {
        if self.lr_on {
            ((q + 1) << self.sb128).min(self.n_bands)
        } else {
            0
        }
    }

    fn filter_ready(&self, k: usize) -> bool {
        use std::sync::atomic::Ordering::Acquire;
        // Filtering band `k` writes rows up to the top of band `k+1`: the 2
        // rows above the root that band starts, when it starts one.
        let below_root = (k + 1).min(self.n_bands - 1) >> self.sb128;
        self.saved.load(Acquire) > k
            && self.deblocked.load(Acquire) >= self.backup_taken_through(below_root)
    }

    fn root_ready(&self, r: usize) -> bool {
        use std::sync::atomic::Ordering::Acquire;
        let need = (((r + 1) << self.sb128) + 1).min(self.n_bands);
        self.cdef_final() >= need
            && self.line_saved.load(Acquire) >= need
            // Restoring root `r` rewrites the 2 rows above root `r+1`.
            && self.deblocked.load(Acquire) >= self.backup_taken_through(r + 1)
    }

    fn finished(&self) -> bool {
        use std::sync::atomic::Ordering::Acquire;
        self.deblocked.load(Acquire) == self.n_bands
            && (!self.cdef_on || self.filtered_prefix.load(Acquire) == self.n_bands)
            && (!self.lr_on || self.lr_done.load(Acquire) == self.n_roots)
    }
}

/// Entropy/reconstruction passes per superblock: 1 = fused, 2 = split, 0 =
/// automatic (split on the parallel path with at least
/// [`SPLIT_MIN_THREADS`] threads, fused otherwise). `TEALDUST_SPLIT=0` / `=1`
/// forces fused / split for testing.
fn split_passes() -> i32 {
    static PASSES: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *PASSES.get_or_init(|| match std::env::var_os("TEALDUST_SPLIT") {
        Some(v) if v == "0" => 1,
        Some(v) if v == "1" => 2,
        _ => 0,
    })
}

/// Fewest pool threads at which the automatic mode splits entropy decoding
/// from reconstruction. Below this the wavefront has too few threads to pay
/// for the recording (~2-3% single-threaded); with 4+ it is 0.68-0.77x the
/// fused time on reconstruction-bound streams and costs entropy-bound ones
/// 3-6%.
const SPLIT_MIN_THREADS: usize = 4;

#[inline]
fn parallel_tiles_complete(progress: &[std::sync::atomic::AtomicUsize], totals: &[usize]) -> bool {
    use std::sync::atomic::Ordering::Acquire;
    progress
        .iter()
        .zip(totals)
        .all(|(done, &total)| done.load(Acquire) >= total)
}

pub fn decode_frame_main(
    fc: &mut crate::internal::FrameContext,
    n_passes: i32,
    n_tc: i32,
    pool: Option<&crate::mtpool::ThreadPool>,
) -> Result<(), ()> {
    #[cfg(feature = "adaptive_cdf")]
    {
        if fc.frame_hdr.disable_cdf_update != 0 {
            decode_frame_main_select::<false>(fc, n_passes, n_tc, pool)
        } else {
            decode_frame_main_select::<true>(fc, n_passes, n_tc, pool)
        }
    }

    #[cfg(not(feature = "adaptive_cdf"))]
    {
        decode_frame_main_select::<true>(fc, n_passes, n_tc, pool)
    }
}

#[inline]
fn decode_frame_main_select<const UPDATE_CDF: bool>(
    fc: &mut crate::internal::FrameContext,
    n_passes: i32,
    n_tc: i32,
    pool: Option<&crate::mtpool::ThreadPool>,
) -> Result<(), ()> {
    #[cfg(all(target_arch = "x86_64", feature = "sse"))]
    {
        decode_frame_main_inner::<UPDATE_CDF, crate::msac::SseMsacBackend>(fc, n_passes, n_tc, pool)
    }
    #[cfg(not(all(target_arch = "x86_64", feature = "sse")))]
    {
        decode_frame_main_inner::<UPDATE_CDF, crate::msac::ScalarMsacBackend>(
            fc, n_passes, n_tc, pool,
        )
    }
}

fn decode_frame_main_inner<const UPDATE_CDF: bool, B: MsacBackend<UPDATE_CDF>>(
    fc: &mut crate::internal::FrameContext,
    n_passes: i32,
    n_tc: i32,
    pool: Option<&crate::mtpool::ThreadPool>,
) -> Result<(), ()> {
    let crate::internal::FrameContext {
        exec,
        seq_hdr,
        frame_hdr,
        a,
        ts,
        lf,
        sb256w,
        sb_step,
        root_bs,
        bw,
        bh,
        refdir,
        refdist,
        absrefdist,
        furthest_future_refidx,
        skip_mode_refs,
        cur_pic,
        dq,
        qm,
        bitdepth_max,
        ss_hor,
        ss_ver,
        cur_segmap,
        prev_segmap,
        cur_ccsomap,
        prev_ccsomap,
        b4_stride,
        sb256h,
        sbh,
        rf,
        inloop_filters,
        refp,
        mvs,
        ref_mvs,
        refrefpoc,
        refcnt,
        refpoc,
        svc,
        ..
    } = fc;
    let exec = &*exec;
    let fc_sb256h = *sb256h;
    let fc_sbh = *sbh;
    let fc_inloop_filters = *inloop_filters;

    let seq_hdr = &**seq_hdr;
    let frame_hdr = &**frame_hdr;
    let root_bs = *root_bs;
    let sb256w = *sb256w;
    let sb_step = *sb_step;
    let bw = *bw;
    let bh = *bh;
    let b4_stride_v = *b4_stride;

    if frame_hdr.segmentation.enabled != 0 {
        let needed = (b4_stride_v as usize) * 64 * (fc_sb256h as usize);
        if cur_segmap.len() != needed {
            if needed > cur_segmap.len() {
                cur_segmap
                    .try_reserve_exact(needed - cur_segmap.len())
                    .map_err(|_| ())?;
            }
            cur_segmap.resize(needed, 0);
        }
        cur_segmap.fill(0);
    }
    let any_ccso_plane = frame_hdr.ccso.p.iter().any(|p| p.enabled != 0);
    if frame_hdr.ccso.enabled != 0 && any_ccso_plane {
        let ccso_unit_log2 = ccso_unit_log2_from_headers(seq_hdr, frame_hdr);
        let ccso_unit_mi = 1usize << (ccso_unit_log2 - 2);
        let ccso_unit_w = (bw as usize).div_ceil(ccso_unit_mi);
        let ccso_unit_h = (bh as usize).div_ceil(ccso_unit_mi);
        let needed = 3usize
            .saturating_mul(ccso_unit_w)
            .saturating_mul(ccso_unit_h);
        if cur_ccsomap.len() != needed {
            if needed > cur_ccsomap.len() {
                cur_ccsomap
                    .try_reserve_exact(needed - cur_ccsomap.len())
                    .map_err(|_| ())?;
            }
            cur_ccsomap.resize(needed, 0);
        }
        cur_ccsomap.fill(0);
    } else {
        cur_ccsomap.clear();
    }

    let prev_segmap_ref: Option<&[u8]> = prev_segmap.as_deref();
    let prev_ccsomap_ref: [Option<&[u8]>; 3] = [
        prev_ccsomap[0].as_deref(),
        prev_ccsomap[1].as_deref(),
        prev_ccsomap[2].as_deref(),
    ];
    let refdir = *refdir;
    let skip_mode_refs = *skip_mode_refs;

    let ss_hor_v = *ss_hor;
    let ss_ver_v = *ss_ver;
    let bitdepth_max_v = *bitdepth_max;
    // The plane allocation is sized for the 128-aligned frame dimensions (see
    // DefaultPicAllocator::alloc_picture: `aligned_h = (h + 127) & !127`), which
    // gives bottom padding past the cropped/visible height. Reconstruction
    // legitimately writes whole transform blocks that overhang the visible edge
    // padded). Span the slices over the *allocated* height so those overhang
    // writes stay in bounds rather than panicking on the cropped height.
    let aligned_h: usize = ((cur_pic.p.h.max(0) as usize) + 127) & !127;
    let y_h: usize = aligned_h;
    let uv_h: usize = if seq_hdr.layout == crate::headers::PixelLayout::I400 {
        0
    } else {
        aligned_h >> ss_ver_v
    };
    // Byte strides as allocated; the recon path indexes planes in *samples*, so
    // `*_stride_px` below is the per-sample stride (byte stride / bytes-per-sample).
    let y_stride_bytes: usize = cur_pic.stride[0].unsigned_abs();
    let uv_stride_bytes: usize = cur_pic.stride[1].unsigned_abs();
    // bitdepth in bits from bitdepth_max (255 -> 8, 1023 -> 10, 4095 -> 12).
    let bitdepth_v: u32 = (crate::intops::ulog2((bitdepth_max_v + 1) as u32)) as u32;
    let bytes_per_sample: usize = if bitdepth_v > 8 { 2 } else { 1 };
    let y_stride_px: usize = y_stride_bytes / bytes_per_sample;
    let uv_stride_px: usize = uv_stride_bytes / bytes_per_sample;
    // `f->seq_hdr->hbd` (0 for 8bpc, 1 for 10/12bpc); used by deblock thresholds.
    let hbd_v: i32 = (bitdepth_v > 8) as i32;
    // once per frame for the compound + interintra recon paths.
    let masks = crate::wedge::masks();
    let recon_frame = ReconFrameCtx {
        exec,
        dq: &*dq,
        qm: std::array::from_fn(|t| {
            std::array::from_fn(|p| qm[t][p].as_ref().map(|q| q.as_slice()))
        }),
        y_stride_px,
        uv_stride_px,
        ss_hor: ss_hor_v,
        ss_ver: ss_ver_v,
        bitdepth_max: bitdepth_max_v,
        seq_fsc: seq_hdr.fsc,
        seq_ist: seq_hdr.ist,
        seq_cctx: seq_hdr.cctx,
        layout: seq_hdr.layout,
        bitdepth: bitdepth_v,
        seg_lossless: frame_hdr.segmentation.lossless,
        reduced_txtp_set: frame_hdr.reduced_txtp_set as i32,
        tcq: frame_hdr.tcq != 0,
        parity_hiding: frame_hdr.parity_hiding != 0,
        seq_intra_edge_filter: seq_hdr.intra_edge_filter,
        seq_ibp: seq_hdr.ibp,
        seq_inter_ddt: seq_hdr.inter_ddt,
        cfl_ds_filter_index: seq_hdr.cfl_ds_filter_index as i32,
        ibp_weights: *crate::ibp::ibp_weights(),
    };

    let c_root_bs = if seq_hdr.layout == crate::headers::PixelLayout::I400 {
        BlockSize::Invalid
    } else {
        root_bs
    };
    let cols = frame_hdr.tiling.t.cols as i32;
    let rows = frame_hdr.tiling.t.rows as i32;
    let keyframe = frame_hdr.is_key_or_intra();
    let is_tip = frame_hdr.tip.frame_mode == 2;

    // multi-threaded reset lives in decode_frame_init. Without this, the above
    // neighbor `midx`/mode arrays retain default 0 instead of the 0xff "no
    // neighbor" sentinel, corrupting intra-mode context derivation.
    if n_tc <= 1 {
        let n_a = (sb256w * rows) as usize;
        for ctx in a.iter_mut().take(n_a) {
            reset_context(ctx, keyframe, is_tip);
        }
    }

    // Initialize the reference-MV frame state (`f->rf`) and a per-tile working
    // Tile. For IntraBC on an intra frame only the spatial grid / above-row /
    // banks are needed (no temporal candidates). For inter frames the reference
    // temporal MVs are wired and (when use_ref_frame_mvs) projected per sbrow.
    let allow_intrabc = frame_hdr.allow_intrabc != 0;
    let is_inter_or_switch = frame_hdr.is_inter_or_switch();
    let refmvs_active = allow_intrabc || is_inter_or_switch;
    // Whether this frame takes the tile-parallel path below.
    let par_dispatch = {
        let decode_units =
            (((bh + sb_step - 1) / sb_step).max(0) as usize).saturating_mul(cols.max(0) as usize);
        let filter_bands = ((bh + 15) >> 4).max(0) as usize;
        (n_tc as usize) >= 2 && (decode_units > 1 || filter_bands > 1)
    };
    // The parallel path projects every superblock row's temporal MVs before the
    // tiles start, so it needs the frame-wide projection layout. The serial
    // path keeps the rolling window and projects row by row.
    let tmvs_frame_wide = par_dispatch && is_inter_or_switch && frame_hdr.use_ref_frame_mvs != 0;
    // TIP-output frames have no blocks to use the MV trajectories.
    let mv_traj = seq_hdr.mv_traj && frame_hdr.tip.frame_mode != 2;
    if refmvs_active {
        let mut inter_mask = 0u8;
        for (i, r) in refp.iter().enumerate().take(frame_hdr.n_ref_frames as usize) {
            let inter = r
                .frame_hdr
                .as_ref()
                .is_some_and(|h| h.frame_type == crate::headers::FrameType::Inter);
            inter_mask |= (inter as u8) << i;
        }
        refmvs::init_frame(
            rf,
            seq_hdr,
            frame_hdr,
            refpoc,
            refrefpoc,
            refcnt,
            inter_mask,
            ref_mvs,
            false,
            tmvs_frame_wide,
        )?;
    }

    // ref_frame_mvs is enabled, sized for the whole frame; the per-block splat
    // (splat_oneref_mv's `t_dst`) writes decoded MVs into `rf.rp` so later frames
    let _ = &mvs;
    if refmvs_active && seq_hdr.ref_frame_mvs {
        let needed = (fc_sb256h as usize) * 32 * ((b4_stride_v >> 1) as usize);
        if rf.rp.len() != needed {
            if needed > rf.rp.len() {
                rf.rp
                    .try_reserve_exact(needed - rf.rp.len())
                    .map_err(|_| ())?;
            }
            rf.rp.resize(needed, refmvs::TemporalBlock::default());
        }
        rf.rp.fill(refmvs::TemporalBlock::default());
    } else {
        rf.rp.clear();
    }

    // The projection of reference temporal MVs into `rf.rp_proj`. The serial
    // path uses a rolling-window buffer, so each sbrow's load_tmvs overwrites
    // the previous sbrow's projection and must run just before that sbrow is
    // decoded. Only the frame-wide layout (`tmvs_frame_wide`) can project all
    // rows up front.
    let need_load_tmvs = is_inter_or_switch && frame_hdr.use_ref_frame_mvs != 0;
    // Hold the current-frame temporal MV grid separately so the inter splat can
    // mutate it while `rf` itself stays shared immutably (refmvs_find reads it).
    let mut cur_mvs: Vec<refmvs::TemporalBlock> = std::mem::take(&mut rf.rp);
    // Reference pixel planes for inter MC, shared from the FrameContext refp.
    let refp_pics: [Option<std::sync::Arc<crate::picture::Picture>>; 7] =
        std::array::from_fn(|i| refp[i].pic.clone());
    let svc_v = *svc;

    // Compound `comp_type`/`get_compref_ctx` neighbor contexts need the
    // few scalar `rf` fields needed before the loop so `rf` can be re-borrowed
    // mutably (for the per-sbrow load_tmvs) inside it.
    let ffr_idx = *furthest_future_refidx;
    let tip_ref = rf.tip.reference;
    let rf_rp_stride = rf.rp_stride;

    // Precompute the per-frame filter parameters once (deblock thresholds, CDEF
    // strength decomposition, etc.) so the per-superblock-row filter pass can run
    // without re-deriving them. Filters are gated by `fc.inloop_filters`.
    let filter_params = FilterFrameParams::new(
        seq_hdr,
        frame_hdr,
        ss_hor_v,
        ss_ver_v,
        cur_pic.stride[0],
        cur_pic.stride[1],
        bitdepth_v as i32,
        fc_inloop_filters,
    );
    let sb128 = frame_hdr.sb128 as i32;

    // Finish reconstructing the frame before in-loop filters change the pixels.
    // IntraBC can read pre-filter pixels to the left within a tile row.
    macro_rules! run_decode_tile_rows {
        ($bd:expr, $Pixel:ty, $Coef:ty) => {{
            let bd_local = $bd;
            let do_parallel = par_dispatch;
            let active_pool = pool;
            let (dst_y, dst_u, dst_v): (&mut [$Pixel], &mut [$Pixel], &mut [$Pixel]) = cur_pic
                .plane_slices_rows3_mut::<$Pixel>(
                y_h,
                uv_h,
                seq_hdr.layout != crate::headers::PixelLayout::I400,
            );
            if do_parallel {
                // Each worker decodes whole tiles. Once they are all done, the
                // in-loop filters run stage by stage (see below).
                let n_tiles = (rows as usize) * (cols as usize);
                let rows_us = rows as usize;
                let max_workers = (n_tc as usize).max(1);
                let dst_y_dm = DisjointMut::new(dst_y);
                let dst_u_dm = DisjointMut::new(dst_u);
                let dst_v_dm = DisjointMut::new(dst_v);
                let a_dm = DisjointMut::new(&mut a[..]);
                let filter_params = &filter_params;
                let cseg_dm = DisjointMut::new(&mut cur_segmap[..]);
                let cccso_dm = DisjointMut::new(&mut cur_ccsomap[..]);
                let cmvs_dm = DisjointMut::new(&mut cur_mvs[..]);
                let ts_dm = DisjointMut::new(&mut ts[..]);
                let recon_frame = &recon_frame;
                let refp_pics = &refp_pics;
                let svc_v = &svc_v;
                if need_load_tmvs {
                    // Same calls as the serial path makes before each
                    // superblock row; the frame-wide layout keeps every row's
                    // result. Rows are independent in that layout, so they
                    // are projected in parallel.
                    debug_assert!(rf.have_frame_threading);
                    let mut tmvs_rows: Vec<(i32, i32)> = Vec::new();
                    for tr in 0..rows {
                        let (row_rs, row_re) = {
                            let t = &ts[(tr * cols) as usize].tiling;
                            (t.row_start, t.row_end)
                        };
                        let mut by = row_rs;
                        while by < row_re {
                            tmvs_rows.push((by >> 1, (by + sb_step) >> 1));
                            by += sb_step;
                        }
                    }
                    let tmvs_threads = max_workers
                        .min(active_pool.map_or(max_workers, |pool| pool.workers() + 1));
                    refmvs::load_tmvs_frame_wide(
                        rf,
                        &tmvs_rows,
                        bw >> 1,
                        mv_traj,
                        frame_hdr.tip.frame_mode,
                        seq_hdr.tip_hole_fill,
                        frame_hdr.tmvp_sample_step as i32,
                        frame_hdr.n_ref_frames as i32,
                        active_pool,
                        tmvs_threads,
                    )?;
                }
                let rf_imm: &refmvs::Frame = &*rf;
                let prev_ccsomap_ref = prev_ccsomap_ref;
                let refdist: &[i8; 7] = refdist;
                let absrefdist: &[u8; 7] = absrefdist;

                // Split `lf` into disjoint field borrows: masks are written by
                // decode (and the idempotent bottom-edge crop) through DisjointMut;
                // everything else is read-only for the whole dispatch.
                let lf = &mut *lf;
                let uv_segmap_stride = lf.uv_segmap_stride;
                let base_q = lf.base_q;
                let gdf_ref_dst_idx = lf.gdf_ref_dst_idx;
                let wiener_idx = lf.wiener_idx;
                let ns_subclass_class_idx = lf.ns_subclass_class_idx;
                let restore_planes = lf.restore_planes;
                let lf_start_of_tile_row: &[u8] = &lf.start_of_tile_row;
                let mask_dm = DisjointMut::new(&mut lf.mask[..]);
                let lrmask_dm = DisjointMut::new(&mut lf.lr_mask[..]);
                let (seam_h4, seam_w4) = (lf.seam_lpf.h4, lf.seam_lpf.w4);
                let seam_r_dm = DisjointMut::new(&mut lf.seam_lpf.right[..]);
                let seam_b_dm = DisjointMut::new(&mut lf.seam_lpf.bottom[..]);
                let seguv_dm =
                    DisjointMut::new(std::sync::Arc::make_mut(&mut lf.segmap_uv).as_mut_slice());
                let mask_dm = &mask_dm;
                let lrmask_dm = &lrmask_dm;
                let seam_r_dm = &seam_r_dm;
                let seam_b_dm = &seam_b_dm;
                let seguv_dm = &seguv_dm;

                let got_err = std::sync::atomic::AtomicBool::new(false);
                let got_err = &got_err;

                let tile_nsb: Vec<usize> = {
                    let ts_ref = unsafe { ts_dm.whole() };
                    (0..n_tiles)
                        .map(|t| {
                            let tb = &ts_ref[t].tiling;
                            (((tb.row_end - tb.row_start) + sb_step - 1) / sb_step).max(0) as usize
                        })
                        .collect()
                };
                let tile_nsb = &tile_nsb[..];
                // Include the partial bottom band when the frame height is not
                // a multiple of 64 pixels.
                let n_filter_bands = ((bh + 15) >> 4).max(0) as usize;
                // Workers own whole tiles. The in-loop filters run after they return.
                let pool_threads =
                    max_workers.min(active_pool.map_or(max_workers, |pool| pool.workers() + 1));
                let n_workers = pool_threads.min(n_tiles.max(1));
                let tile_sbrow: Vec<std::sync::atomic::AtomicUsize> = (0..n_tiles)
                    .map(|_| std::sync::atomic::AtomicUsize::new(0))
                    .collect();
                let tile_sbrow = &tile_sbrow[..];
                let tile_busy: Vec<std::sync::atomic::AtomicBool> = (0..n_tiles)
                    .map(|_| std::sync::atomic::AtomicBool::new(false))
                    .collect();
                let tile_busy = &tile_busy[..];
                // Per-frame seam line buffers, pre-sized so the parallel passes never
                // resize. The serial deblock and SAVE stages fill them before the
                // parallel FILTER and LR stages read them.
                let n_roots_alloc = ((n_filter_bands >> sb128) + 2).max(1);
                let mono_alloc = seq_hdr.layout == crate::headers::PixelLayout::I400;
                ensure_filter_lines(
                    &mut lf.cdef_line_store,
                    &mut lf.cdef_top_store,
                    &mut lf.lr_db_store,
                    bh,
                    filter_params.y_stride,
                    filter_params.uv_stride,
                    n_roots_alloc,
                    mono_alloc,
                )?;
                if bd_local.bitdepth() > 8 {
                    ensure_filter_lines_hbd(
                        &mut lf.cdef_line_store_hbd,
                        &mut lf.cdef_top_store_hbd,
                        &mut lf.lr_db_store_hbd,
                        bh,
                        filter_params.y_stride,
                        filter_params.uv_stride,
                        n_roots_alloc,
                        mono_alloc,
                    )?;
                }
                let cdef_line_dm = DisjointMut::new(&mut lf.cdef_line_store[..]);
                let cdef_line_dm = &cdef_line_dm;
                let cdef_top_dm = DisjointMut::new(&mut lf.cdef_top_store[..]);
                let cdef_top_dm = &cdef_top_dm;
                let lr_db_dm = DisjointMut::new(&mut lf.lr_db_store[..]);
                let lr_db_dm = &lr_db_dm;
                let cdef_line_hbd_dm = DisjointMut::new(&mut lf.cdef_line_store_hbd[..]);
                let cdef_line_hbd_dm = &cdef_line_hbd_dm;
                let cdef_top_hbd_dm = DisjointMut::new(&mut lf.cdef_top_store_hbd[..]);
                let cdef_top_hbd_dm = &cdef_top_hbd_dm;
                let lr_db_hbd_dm = DisjointMut::new(&mut lf.lr_db_store_hbd[..]);
                let lr_db_hbd_dm = &lr_db_hbd_dm;
                crate::decode::lr_cdef_line_save::ensure_lr_cdef_line(
                    &mut lf.lr_cdef_line,
                    rows_us,
                    filter_params.y_stride,
                    filter_params.uv_stride,
                    mono_alloc,
                )?;
                if bd_local.bitdepth() > 8 {
                    crate::decode::lr_cdef_line_save::ensure_lr_cdef_line_hbd(
                        &mut lf.lr_cdef_line_hbd,
                        rows_us,
                        crate::decode::loopfilter::hbd_sample_stride(filter_params.y_stride),
                        crate::decode::loopfilter::hbd_sample_stride(filter_params.uv_stride),
                        mono_alloc,
                    )?;
                }
                let lr_cdef_dm = DisjointMut::new(std::slice::from_mut(&mut lf.lr_cdef_line));
                let lr_cdef_dm = &lr_cdef_dm;
                let lr_cdef_hbd_dm = DisjointMut::new(std::slice::from_mut(&mut lf.lr_cdef_line_hbd));
                let lr_cdef_hbd_dm = &lr_cdef_hbd_dm;
                use crate::looprestoration::{
                    INLOOPFILTER_CCSO, INLOOPFILTER_CDEF, INLOOPFILTER_GDF,
                    INLOOPFILTER_WIENER,
                };
                macro_rules! run_stage {
                    ($k:expr, $stages:expr, $tmp:expr) => {{
                        let by64 = $k as i32;
                        let sh = FilterShared {
                            mask: unsafe { &*mask_dm.whole() },
                            lr_mask: unsafe { &*lrmask_dm.whole() },
                            segmap_uv: unsafe { &*seguv_dm.whole() },
                            start_of_tile_row: lf_start_of_tile_row,
                            seams: crate::lf_mask::TileSeams {
                                right: unsafe { &*seam_r_dm.whole() },
                                bottom: unsafe { &*seam_b_dm.whole() },
                                h4: seam_h4,
                                w4: seam_w4,
                            },
                            uv_segmap_stride,
                            base_q,
                            gdf_ref_dst_idx,
                            wiener_idx,
                            ns_subclass_class_idx,
                            restore_planes,
                        };
                        // SAFETY: decode has finished, so nothing else
                        // touches these buffers. Within a parallel stage
                        // each band (or superblock row) writes only its own
                        // picture rows and only reads the seam buffers.
                        filter_sb64(
                            bd_local,
                            crate::decode::loopfilter::FilterSb64Ctx {
                                exec,
                                seq_hdr,
                                frame_hdr,
                                sh: &sh,
                                fp: filter_params,
                                cur_segmap: unsafe { &*cseg_dm.whole() },
                                b4_stride: b4_stride_v,
                                hbd: hbd_v,
                                inloop: fc_inloop_filters,
                                sbh: fc_sbh,
                                sb_step,
                                sb256w,
                                sb128,
                                bw,
                                bh,
                            },
                            crate::decode::loopfilter::FilterSb64Scratch {
                                cdef_line: unsafe { cdef_line_dm.whole() },
                                cdef_top: unsafe { cdef_top_dm.whole() },
                                lr_db_line: unsafe { lr_db_dm.whole() },
                                lr_cdef_line: unsafe { &mut lr_cdef_dm.whole()[0] },
                                ccso_tmp_buf: &mut $tmp.0,
                                cdef_line_hbd: unsafe { cdef_line_hbd_dm.whole() },
                                cdef_top_hbd: unsafe { cdef_top_hbd_dm.whole() },
                                lr_db_line_hbd: unsafe { lr_db_hbd_dm.whole() },
                                lr_cdef_line_hbd: unsafe { &mut lr_cdef_hbd_dm.whole()[0] },
                                ccso_tmp_buf_hbd: &mut $tmp.1,
                            },
                            crate::decode::loopfilter::FilterSb64Dst {
                                y: unsafe { dst_y_dm.whole() },
                                u: unsafe { dst_u_dm.whole() },
                                v: unsafe { dst_v_dm.whole() },
                            },
                            crate::decode::loopfilter::FilterSb64Band {
                                by64,
                                stages: $stages,
                            },
                        );
                    }};
                }
                let cdef_on = (seq_hdr.cdef || frame_hdr.ccso.p.iter().any(|p| p.enabled != 0))
                    && fc_inloop_filters & (INLOOPFILTER_CDEF | INLOOPFILTER_CCSO) != 0;
                let lr_on = restore_planes != 0
                    && fc_inloop_filters & (INLOOPFILTER_WIENER | INLOOPFILTER_GDF) != 0;

                // Run the in-loop filters alongside tile decode: threads with
                // no tile to decode filter every band that decode has moved
                // past (see `FilterOverlap` for the order). IntraBC can copy
                // pre-filter pixels from anywhere above, so those frames
                // filter after decode as before.
                let overlap_filters = !allow_intrabc && pool_threads >= 2;
                let n_passes = match n_passes {
                    0 if pool_threads >= SPLIT_MIN_THREADS => 2,
                    0 => 1,
                    n => n,
                };
                let split_jobs = n_passes > 1;
                let n_workers = if overlap_filters || split_jobs { pool_threads } else { n_workers };
                let sched = FilterOverlap::new(n_filter_bands, sb128 as usize, cdef_on, lr_on);
                let sched = &sched;
                let tile_rs: Vec<i32> = {
                    let ts_ref = unsafe { ts_dm.whole() };
                    (0..n_tiles).map(|t| ts_ref[t].tiling.row_start).collect()
                };
                let tile_rs = &tile_rs[..];
                // First 4px row not yet reconstructed in every tile.
                let decode_frontier = || -> i32 {
                    let mut f = i32::MAX;
                    for t in 0..n_tiles {
                        let s = tile_sbrow[t].load(std::sync::atomic::Ordering::Acquire);
                        if s < tile_nsb[t] {
                            f = f.min(tile_rs[t] + s as i32 * sb_step);
                        }
                    }
                    f
                };
                let filter_step = |tmp: &mut (Vec<u8>, Vec<u16>)| -> FilterStep {
                    use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
                    let nb = sched.n_bands;
                    let mut did = false;
                    if sched.chain.compare_exchange(false, true, Acquire, Relaxed).is_ok() {
                        loop {
                            let mut progressed = false;
                            let d = sched.deblocked.load(Relaxed);
                            if d < nb && decode_frontier() >= ((d as i32 + 2) * 16).min(bh) {
                                run_stage!(d, crate::decode::STAGE_DEBLOCK, tmp);
                                sched.deblocked.store(d + 1, Release);
                                progressed = true;
                            }
                            if cdef_on {
                                let k = sched.saved.load(Relaxed);
                                if k < nb && sched.deblocked.load(Relaxed) >= (k + 2).min(nb) {
                                    run_stage!(k, crate::decode::STAGE_CDEF_SAVE, tmp);
                                    sched.saved.store(k + 1, Release);
                                    progressed = true;
                                }
                                let mut p = sched.filtered_prefix.load(Relaxed);
                                while p < nb && sched.filtered[p].load(Acquire) {
                                    p += 1;
                                }
                                sched.filtered_prefix.store(p, Release);
                            }
                            if lr_on {
                                let t = sched.line_saved.load(Relaxed);
                                if t < nb && sched.cdef_final() > t {
                                    run_stage!(t, crate::decode::STAGE_TILE_LINE_SAVE, tmp);
                                    sched.line_saved.store(t + 1, Release);
                                    progressed = true;
                                }
                            }
                            if !progressed {
                                break;
                            }
                            did = true;
                        }
                        sched.chain.store(false, Release);
                    }
                    if cdef_on {
                        let k = sched.filter_next.load(Relaxed);
                        if k < nb
                            && sched.filter_ready(k)
                            && sched
                                .filter_next
                                .compare_exchange(k, k + 1, Relaxed, Relaxed)
                                .is_ok()
                        {
                            run_stage!(k, crate::decode::STAGE_CDEF_FILTER, tmp);
                            sched.filtered[k].store(true, Release);
                            return FilterStep::Did;
                        }
                    }
                    if lr_on {
                        let r = sched.lr_next.load(Relaxed);
                        if r < sched.n_roots
                            && sched.root_ready(r)
                            && sched.lr_next.compare_exchange(r, r + 1, Relaxed, Relaxed).is_ok()
                        {
                            // Restoration runs from the root's last band.
                            let k = (((r + 1) << sched.sb128) - 1).min(nb - 1);
                            run_stage!(k, crate::decode::STAGE_LR, tmp);
                            sched.lr_done.fetch_add(1, Release);
                            return FilterStep::Did;
                        }
                    }
                    if did {
                        FilterStep::Did
                    } else if sched.finished() {
                        FilterStep::Finished
                    } else {
                        FilterStep::Idle
                    }
                };
                // Split passes: a tile's parsing thread hands each parsed row
                // to any worker for reconstruction. `tile_parsed` counts parsed
                // rows, `tile_sbrow` fully reconstructed ones (what the filters
                // wait on). Rows are reconstructed as a wavefront: claimed in
                // order (`recon_next`), each by its own thread, with superblock
                // `i` of row `r` waiting until row `r - 1` has reconstructed
                // superblocks `0..=i + 1` (`row_prog`). Nothing reconstruction
                // reads from the row above lies further right: the intra /
                // interintra top-right edge reaches at most one 64px TX width
                // past the block, BAWP templates stay within the block's width.
                let tile_parsed: Vec<std::sync::atomic::AtomicUsize> = (0..n_tiles)
                    .map(|_| std::sync::atomic::AtomicUsize::new(0))
                    .collect();
                let tile_parsed = &tile_parsed[..];
                let recon_next: Vec<std::sync::atomic::AtomicUsize> = (0..n_tiles)
                    .map(|_| std::sync::atomic::AtomicUsize::new(0))
                    .collect();
                let recon_next = &recon_next[..];
                let row_prog: Vec<Vec<std::sync::atomic::AtomicUsize>> = (0..n_tiles)
                    .map(|t| {
                        (0..tile_nsb[t]).map(|_| std::sync::atomic::AtomicUsize::new(0)).collect()
                    })
                    .collect();
                let row_prog = &row_prog[..];
                // Superblocks of row `r - 1` that must be reconstructed before
                // superblock `i` of row `r` (`n`: superblocks per row).
                const WAVEFRONT_LAG: usize = 2;
                let row_above_ready = |t: usize, r: usize, i: usize, n: usize| -> bool {
                    use std::sync::atomic::Ordering::Acquire;
                    r == 0 || row_prog[t][r - 1].load(Acquire) >= (i + WAVEFRONT_LAG).min(n)
                };
                let row_jobs: Vec<Vec<std::sync::Mutex<Option<RowJob>>>> = (0..n_tiles)
                    .map(|t| (0..tile_nsb[t]).map(|_| std::sync::Mutex::new(None)).collect())
                    .collect();
                let row_jobs = &row_jobs[..];
                let tile_fi: Vec<std::sync::OnceLock<SbFrameInfo>> =
                    (0..n_tiles).map(|_| std::sync::OnceLock::new()).collect();
                let tile_fi = &tile_fi[..];
                let recon_done = || (0..n_tiles).all(|t| {
                    tile_sbrow[t].load(std::sync::atomic::Ordering::Acquire) >= tile_nsb[t]
                });
                // Reconstruct one parsed row on this thread.
                let replay_job = |t: usize, r: usize, job: &RowJob| -> bool {
                    let n = job.stores.len();
                    let wait = |i: usize| -> bool {
                        let mut spins = 0u32;
                        while !row_above_ready(t, r, i, n) {
                            if got_err.load(std::sync::atomic::Ordering::Relaxed) {
                                return false;
                            }
                            spins += 1;
                            if spins < 64 {
                                std::hint::spin_loop();
                            } else {
                                std::thread::yield_now();
                            }
                        }
                        true
                    };
                    let done = |k: usize| {
                        row_prog[t][r].store(k, std::sync::atomic::Ordering::Release);
                    };
                    <$Coef as DecodeCoeff>::with_cf_scratch(|cf| {
                        let ok = WORKER_SCRATCH.with(|ws_cell| {
                            let mut ws_guard = ws_cell.borrow_mut();
                            let ws = ws_guard.get_or_insert_with(|| {
                                DecodeWorkerScratch::new(rf_rp_stride.max(1) as usize, bw, bh)
                            });
                            if ws.prepare(rf_rp_stride.max(1) as usize, bw, bh).is_err() {
                                return false;
                            }
                            let DecodeWorkerScratch {
                                recon_scratch,
                                recon_edge8,
                                recon_edge16,
                                ..
                            } = &mut *ws;
                            let recon_edge =
                                <$Pixel as DecodeEdgePixel>::edge_mut(recon_edge8, recon_edge16);
                            recon_scratch.reset_for_sbrow(true);
                            let Some(fi) = tile_fi[t].get() else {
                                return false;
                            };
                            REPLAY_CDF.with(|cdf_cell| {
                                let mut cdf_guard = cdf_cell.borrow_mut();
                                let cdf = cdf_guard
                                    .get_or_insert_with(|| Box::new(crate::cdf::CdfContext::default()));
                                let mut msac = B::new(&REPLAY_MSAC_BUF[..]);
                                replay_tile_sbrow(
                                    ReplayRowCtx {
                                        bd: bd_local,
                                        fi,
                                        msac: &mut msac,
                                        cdf: &mut **cdf,
                                        lf_mask: unsafe { mask_dm.whole() },
                                        dst_y: unsafe { dst_y_dm.whole() },
                                        dst_u: unsafe { dst_u_dm.whole() },
                                        dst_v: unsafe { dst_v_dm.whole() },
                                        cf: &mut *cf,
                                        recon_scratch: &mut *recon_scratch,
                                        recon_edge: &mut *recon_edge,
                                        recon_frame,
                                        cur_segmap: unsafe { cseg_dm.whole() },
                                        prev_segmap: prev_segmap_ref,
                                        segmap_uv: unsafe { seguv_dm.whole() },
                                        segmap_uv_stride: uv_segmap_stride,
                                        cur_ccsomap: unsafe { cccso_dm.whole() },
                                        prev_ccsomap: prev_ccsomap_ref,
                                        by: job.by,
                                        sb256w,
                                        root_bs,
                                        c_root_bs,
                                        rp_proj_off: job.rp_proj_off,
                                        rf: rf_imm,
                                        cur_mvs: unsafe { cmvs_dm.whole() },
                                        refp: refp_pics,
                                        svc: svc_v,
                                        seq_hdr,
                                        frm_hdr: frame_hdr,
                                        masks,
                                        wavefront: Some((&wait, &done)),
                                    },
                                    &job.stores,
                                )
                                .is_ok()
                            })
                        });
                        if !ok {
                            cf.fill(<$Coef as crate::pixel::Coeff>::ZERO);
                        }
                        ok
                    })
                };
                // Claim and reconstruct the next row of some tile, if one is
                // parsed and its first superblock can start right away (so
                // claimed rows rarely wait on the row above).
                let recon_step = || -> bool {
                    use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, Release};
                    if !split_jobs {
                        return false;
                    }
                    for t in 0..n_tiles {
                        // Parsed first: a row parsed and reconstructed in place
                        // publishes `tile_sbrow` before `tile_parsed`.
                        let parsed = tile_parsed[t].load(Acquire);
                        if tile_sbrow[t].load(Acquire) >= parsed {
                            continue;
                        }
                        let r = recon_next[t].load(Acquire);
                        if r >= parsed
                            || !(tile_sbrow[t].load(Acquire) >= r
                                || row_above_ready(t, r, 0, usize::MAX))
                        {
                            continue;
                        }
                        if recon_next[t].compare_exchange(r, r + 1, AcqRel, Relaxed).is_err() {
                            continue;
                        }
                        let job = row_jobs[t][r].lock().ok().and_then(|mut g| g.take());
                        let ok = match job {
                            Some(job) => replay_job(t, r, &job),
                            None => false,
                        };
                        if !ok {
                            got_err.store(true, Relaxed);
                            return true;
                        }
                        // Row `r` waited for all of row `r - 1`, so rows
                        // complete in order; a later row may still publish first.
                        tile_sbrow[t].fetch_max(r + 1, Release);
                        return true;
                    }
                    false
                };

                let filter_loop = || {
                    FILTER_CCSO_TMP.with(|tmp| {
                        let mut guard = tmp.borrow_mut();
                        let tmp = &mut *guard;
                        let mut idle = 0u32;
                        loop {
                            if got_err.load(std::sync::atomic::Ordering::Relaxed) {
                                return;
                            }
                            if recon_step() {
                                idle = 0;
                                continue;
                            }
                            let step = if overlap_filters {
                                filter_step(tmp)
                            } else if recon_done() {
                                FilterStep::Finished
                            } else {
                                FilterStep::Idle
                            };
                            match step {
                                FilterStep::Did => idle = 0,
                                FilterStep::Finished => return,
                                FilterStep::Idle => {
                                    // Back off to sleeping: busy waiters would
                                    // compete for cores with the decoding thread.
                                    idle += 1;
                                    if idle < 32 {
                                        std::hint::spin_loop();
                                    } else if idle < 48 {
                                        std::thread::yield_now();
                                    } else {
                                        std::thread::sleep(std::time::Duration::from_micros(50));
                                    }
                                }
                            }
                        }
                    });
                };

                let worker_seq = std::sync::atomic::AtomicUsize::new(0);
                let worker_seq = &worker_seq;

                let decode_worker = || {
                    use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
                    let worker_id = worker_seq.fetch_add(1, Relaxed);
                    // Tiles are only ever claimed until finished, so a thread
                    // that finds none free has no decode work at all.
                    let tile_free = (0..n_tiles).any(|t| {
                        !tile_busy[t].load(Acquire) && tile_parsed[t].load(Acquire) < tile_nsb[t]
                    });
                    if !tile_free {
                        if overlap_filters || split_jobs {
                            filter_loop();
                        }
                        return;
                    }
                    <$Coef as DecodeCoeff>::with_cf_scratch(|cf| {
                        WORKER_SCRATCH.with(|ws_cell| {
                            let mut ws_guard = ws_cell.borrow_mut();
                            let ws = ws_guard.get_or_insert_with(|| {
                                DecodeWorkerScratch::new(rf_rp_stride.max(1) as usize, bw, bh)
                            });
                            ws.trim_retained_capacity();
                            if ws.prepare(rf_rp_stride.max(1) as usize, bw, bh).is_err() {
                                got_err.store(true, Relaxed);
                                return;
                            }
                            let DecodeWorkerScratch {
                                rt,
                                recon_scratch,
                                part_w,
                                recon_edge8,
                                recon_edge16,
                                ..
                            } = &mut *ws;
                            let recon_edge =
                                <$Pixel as DecodeEdgePixel>::edge_mut(recon_edge8, recon_edge16);
                            let mut l = BlockContext::default();
                            let part_r: &[u8] = &[];

                            loop {
                                if got_err.load(Relaxed) {
                                    return;
                                }

                                let mut claimed = None;
                                let start_t = if n_tiles != 0 { worker_id % n_tiles } else { 0 };
                                for ti in 0..n_tiles {
                                    let t = (start_t + ti) % n_tiles;
                                    if tile_parsed[t].load(Acquire) >= tile_nsb[t] {
                                        continue;
                                    }
                                    if tile_busy[t].load(Relaxed)
                                        || tile_busy[t]
                                            .compare_exchange(false, true, Acquire, Relaxed)
                                            .is_err()
                                    {
                                        continue;
                                    }
                                    if tile_parsed[t].load(Acquire) >= tile_nsb[t] {
                                        tile_busy[t].store(false, Release);
                                        continue;
                                    }
                                    claimed = Some(t);
                                    break;
                                }
                                if let Some(t) = claimed {
                                    let ts_idx = t;
                                    let a = unsafe { a_dm.whole() };
                                    let cur_segmap = unsafe { cseg_dm.whole() };
                                    let cur_ccsomap = unsafe { cccso_dm.whole() };
                                    let cur_mvs = unsafe { cmvs_dm.whole() };
                                    let ts = unsafe { ts_dm.whole() };
                                    let dst_y = unsafe { dst_y_dm.whole() };
                                    let dst_u = unsafe { dst_u_dm.whole() };
                                    let dst_v = unsafe { dst_v_dm.whole() };
                                    let mask = unsafe { mask_dm.whole() };
                                    let lr_mask = unsafe { lrmask_dm.whole() };
                                    // Each tile writes only its own seam slots.
                                    let seam_right = unsafe { seam_r_dm.whole() };
                                    let seam_bottom = unsafe { seam_b_dm.whole() };
                                    let segmap_uv = unsafe { seguv_dm.whole() };
                                    let (cs, ce, rs, re) = {
                                        let tb = &ts[ts_idx].tiling;
                                        (tb.col_start, tb.col_end, tb.row_start, tb.row_end)
                                    };
                                    let fi = tile_fi[t].get_or_init(|| {
                                        SbFrameInfo::from_frame(SbFrameInfoArgs {
                                                seq_hdr,
                                                frame_hdr,
                                                bw,
                                                bh,
                                                root_bs,
                                                sb_step,
                                                n_passes,
                                                refdir,
                                                refdist,
                                                absrefdist,
                                                skip_mode_refs,
                                                tile_col_start: cs,
                                                tile_col_end: ce,
                                                tile_row_start: rs,
                                                tile_row_end: re,
                                                furthest_future_refidx: ffr_idx,
                                                tip: tip_ref,
                                            })
                                    });

                                    // Keep advancing the same tile while it remains ready.
                                    loop {
                                        let s = tile_parsed[t].load(Relaxed);
                                        if s >= tile_nsb[t] {
                                            tile_busy[t].store(false, Release);
                                            break;
                                        }

                                        let by = rs + (s as i32) * sb_step;
                                        let buf = std::mem::take(&mut ts[ts_idx].msac_buf);
                                        part_w.clear();
                                        reset_context(&mut l, keyframe, is_tip);
                                        // Resume this tile's parked entropy state for sbrow `s`.
                                        let mut row_out: Vec<(i32, SbReplayStore)> = Vec::new();
                                        let (sbrow_res, saved_msac_state) = {
                                            let mut msac = B::resume(&buf, ts[ts_idx].msac_state);
                                            let sbrow_res = decode_tile_sbrow_entropy(
                                                DecodeTileSbrowEntropyCtx {
                                                    bd: bd_local,
                                                    fi,
                                                    frame_hdr,
                                                    ts: &mut ts[ts_idx],
                                                    msac: &mut msac,
                                                    a_arr: &mut *a,
                                                    lf_mask: &mut *mask,
                                                    lr_mask: &mut *lr_mask,
                                                    seam_right: &mut *seam_right,
                                                    seam_bottom: &mut *seam_bottom,
                                                    seam_h4,
                                                    seam_w4,
                                                    l: &mut l,
                                                    dst_y: &mut *dst_y,
                                                    dst_u: &mut *dst_u,
                                                    dst_v: &mut *dst_v,
                                                    cf: &mut *cf,
                                                    recon_scratch: &mut *recon_scratch,
                                                    recon_edge: &mut *recon_edge,
                                                    recon_frame,
                                                    cur_segmap: &mut cur_segmap[..],
                                                    prev_segmap: prev_segmap_ref,
                                                    segmap_uv: &mut *segmap_uv,
                                                    segmap_uv_stride: uv_segmap_stride,
                                                    cur_ccsomap: &mut cur_ccsomap[..],
                                                    prev_ccsomap: prev_ccsomap_ref,
                                                    part_w: &mut *part_w,
                                                    part_r,
                                                    by,
                                                    sb256w,
                                                    pass: crate::internal::PASS_ALL,
                                                    root_bs,
                                                    c_root_bs,
                                                    rt: &mut *rt,
                                                    rf: rf_imm,
                                                    cur_mvs: &mut *cur_mvs,
                                                    refp: refp_pics,
                                                    svc: svc_v,
                                                    seq_hdr,
                                                    frm_hdr: frame_hdr,
                                                    masks,
                                                    replay_out: split_jobs.then_some(&mut row_out),
                                                },
                                            );
                                            let saved_msac_state = msac.save();
                                            (sbrow_res, saved_msac_state)
                                        };
                                        // Park the advanced entropy state + buffer back. The MSAC
                                        // context is dropped before moving `buf` back into the tile
                                        // state, so the borrowed buffer cannot outlive this scope.
                                        ts[ts_idx].msac_state = saved_msac_state;
                                        ts[ts_idx].msac_buf = buf;
                                        if sbrow_res.is_err() {
                                            got_err.store(true, Relaxed);
                                            cf.fill(<$Coef as crate::pixel::Coeff>::ZERO);
                                            tile_busy[t].store(false, Release);
                                            return;
                                        }

                                        let new_s = s + 1;
                                        if row_out.is_empty() {
                                            // Reconstructed in the call above. Publish
                                            // it as reconstructed before parsed, so no
                                            // reader sees a parsed row without a job.
                                            tile_sbrow[t].store(new_s, Release);
                                            tile_parsed[t].store(new_s, Release);
                                        } else {
                                            if let Ok(mut slot) = row_jobs[t][s].lock() {
                                                *slot = Some(RowJob {
                                                    stores: row_out,
                                                    rp_proj_off: rt.rp_proj_off,
                                                    by,
                                                });
                                            }
                                            tile_parsed[t].store(new_s, Release);
                                        }

                                        if new_s >= tile_nsb[t] {
                                            tile_busy[t].store(false, Release);
                                            break;
                                        }
                                    }
                                    continue;
                                }

                                // No tile left to claim: every unfinished tile has an owner
                                // that will finish it or report an error.
                                break;
                            }
                        });
                    });
                    if overlap_filters || split_jobs {
                        filter_loop();
                    }
                };
                let worker = || run_or_flag(got_err, decode_worker);
                if n_workers == 1 {
                    worker();
                } else {
                    crate::mtpool::dispatch(active_pool, n_workers, &worker);
                }
                if got_err.load(std::sync::atomic::Ordering::Relaxed) {
                    return Err(());
                }

                debug_assert!(parallel_tiles_complete(tile_sbrow, tile_nsb));
                debug_assert!(!overlap_filters || sched.finished());
                // Without the overlap, the in-loop filters run one stage at a
                // time over the finished reconstruction. Each parallel stage is one dispatch, which
                // returns only after every thread has finished, so a later
                // stage never overlaps an earlier one.
                //
                // Deblocking stays in band order on one thread: its
                // horizontal-edge pass rewrites the last rows of the band
                // above. Bands of the CDEF/CCSO filter, and superblock rows
                // of loop restoration, each read and write only their own
                // picture rows; everything they need from neighbors comes
                // from seam buffers filled by an earlier stage.
                if !overlap_filters {
                    let filter_threads = pool_threads;

                    // Stage 1: deblock (and the loop-restoration line backup that
                    // rides with it), then every CDEF seam save. Both must see
                    // the whole frame deblocked and not yet CDEF-filtered.
                    FILTER_CCSO_TMP.with(|tmp| {
                        let mut guard = tmp.borrow_mut();
                        let tmp = &mut *guard;
                        for k in 0..n_filter_bands {
                            run_stage!(k, crate::decode::STAGE_DEBLOCK, tmp);
                        }
                        if cdef_on {
                            for k in 0..n_filter_bands {
                                run_stage!(k, crate::decode::STAGE_CDEF_SAVE, tmp);
                            }
                        }
                    });

                    // Stage 2: CDEF and CCSO. Band k filters rows
                    // [64k - 8, 64k + 56), disjoint from every other band.
                    if cdef_on {
                        let next_band = std::sync::atomic::AtomicUsize::new(0);
                        let job = || {
                            FILTER_CCSO_TMP.with(|tmp| {
                                let mut guard = tmp.borrow_mut();
                        let tmp = &mut *guard;
                                loop {
                                    let k = next_band
                                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    if k >= n_filter_bands {
                                        break;
                                    }
                                    run_stage!(k, crate::decode::STAGE_CDEF_FILTER, tmp);
                                }
                            });
                        };
                        let n = filter_threads.min(n_filter_bands);
                        if n <= 1 {
                            job();
                        } else {
                            crate::mtpool::dispatch(active_pool, n, &job);
                        }
                    }

                    if lr_on {
                        // Stage 3: save the CDEF output above each tile row,
                        // which loop restoration reads across the tile seam.
                        FILTER_CCSO_TMP.with(|tmp| {
                            let mut guard = tmp.borrow_mut();
                        let tmp = &mut *guard;
                            for k in 0..n_filter_bands {
                                run_stage!(k, crate::decode::STAGE_TILE_LINE_SAVE, tmp);
                            }
                        });

                        // Stage 4: loop restoration and GDF, one superblock row
                        // per task. Row r covers picture rows
                        // [r * size - 8, (r + 1) * size - 8).
                        let n_roots = (n_filter_bands + (1usize << sb128) - 1) >> sb128;
                        let next_root = std::sync::atomic::AtomicUsize::new(0);
                        let job = || {
                            FILTER_CCSO_TMP.with(|tmp| {
                                let mut guard = tmp.borrow_mut();
                        let tmp = &mut *guard;
                                loop {
                                    let r = next_root
                                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    if r >= n_roots {
                                        break;
                                    }
                                    // Restoration runs from the root's last band.
                                    let k = (((r + 1) << sb128) - 1).min(n_filter_bands - 1);
                                    run_stage!(k, crate::decode::STAGE_LR, tmp);
                                }
                            });
                        };
                        let n = filter_threads.min(n_roots);
                        if n <= 1 {
                            job();
                        } else {
                            crate::mtpool::dispatch(active_pool, n, &job);
                        }
                    }
                }
            } else {
                <$Coef as DecodeCoeff>::with_cf_scratch(|cf| {
                    WORKER_SCRATCH.with(|ws_cell| -> Result<(), ()> {
                        let mut ws_guard = ws_cell.borrow_mut();
                        let ws = ws_guard.get_or_insert_with(|| {
                            DecodeWorkerScratch::new(rf_rp_stride.max(1) as usize, bw, bh)
                        });
                        ws.trim_retained_capacity();
                        ws.prepare(rf_rp_stride.max(1) as usize, bw, bh)?;
                        let DecodeWorkerScratch {
                            rt,
                            recon_scratch,
                            part_w,
                            recon_edge8,
                            recon_edge16,
                            ..
                        } = &mut *ws;
                        let recon_edge =
                            <$Pixel as DecodeEdgePixel>::edge_mut(recon_edge8, recon_edge16);
                        let mut l = BlockContext::default();
                        let part_r: &[u8] = &[];

                        for tr in 0..rows {
                            let ts_base = (tr * cols) as usize;
                            // Every tile-col in a tile row has the same row range;
                            // derive it from tile-col zero and compute the tiny
                            // per-tile `SbFrameInfo` on demand. This removes the
                            // ST-only Vec<Vec<u8>>/Vec<Msac>/Vec<SbFrameInfo>
                            // setup and uses the same save/resume MSAC state that
                            // the worker path already uses.
                            let (row_rs, row_re) = {
                                let t = &ts[ts_base].tiling;
                                (t.row_start, t.row_end)
                            };

                            // PHASE A: decode every superblock-row across all tile-cols.
                            let mut by = row_rs;
                            while by < row_re {
                                // Project reference temporal MVs into the rolling-window `rf.rp_proj`.
                                // Run once per sbrow over the full block-row width, before any
                                // tile-col reads it, so the inter tmvp candidates and frame_mode=2
                                // whole-frame TIP recon see this row's projection.
                                if need_load_tmvs {
                                    let by_end = (by + sb_step) >> 1;
                                    refmvs::load_tmvs(
                                        rf,
                                        tr,
                                        0,
                                        bw >> 1,
                                        by >> 1,
                                        by_end,
                                        mv_traj,
                                        frame_hdr.tip.frame_mode,
                                        seq_hdr.tip_hole_fill,
                                        frame_hdr.tmvp_sample_step as i32,
                                        frame_hdr.n_ref_frames as i32,
                                    );
                                }
                                let rf_ref: &refmvs::Frame = &*rf;
                                for tc in 0..cols as usize {
                                    let ts_idx = ts_base + tc;
                                    let (cs, ce, rs, re) = {
                                        let t = &ts[ts_idx].tiling;
                                        (t.col_start, t.col_end, t.row_start, t.row_end)
                                    };
                                    if by < rs || by >= re {
                                        continue;
                                    }
                                    let fi = SbFrameInfo::from_frame(SbFrameInfoArgs {
                                        seq_hdr,
                                        frame_hdr,
                                        bw,
                                        bh,
                                        root_bs,
                                        sb_step,
                                        n_passes,
                                        refdir,
                                        refdist,
                                        absrefdist,
                                        skip_mode_refs,
                                        tile_col_start: cs,
                                        tile_col_end: ce,
                                        tile_row_start: rs,
                                        tile_row_end: re,
                                        furthest_future_refidx: ffr_idx,
                                        tip: tip_ref,
                                    });
                                    let buf = std::mem::take(&mut ts[ts_idx].msac_buf);
                                    part_w.clear();
                                    reset_context(&mut l, keyframe, is_tip);
                                    let (sbrow_res, saved_msac_state) = {
                                        let mut msac = B::resume(&buf, ts[ts_idx].msac_state);
                                        let sbrow_res = decode_tile_sbrow_entropy(
                                            DecodeTileSbrowEntropyCtx {
                                                bd: bd_local,
                                                fi: &fi,
                                                frame_hdr,
                                                ts: &mut ts[ts_idx],
                                                msac: &mut msac,
                                                a_arr: &mut *a,
                                                lf_mask: &mut lf.mask,
                                                lr_mask: &mut lf.lr_mask,
                                                seam_right: &mut lf.seam_lpf.right,
                                                seam_bottom: &mut lf.seam_lpf.bottom,
                                                seam_h4: lf.seam_lpf.h4,
                                                seam_w4: lf.seam_lpf.w4,
                                                l: &mut l,
                                                dst_y: &mut *dst_y,
                                                dst_u: &mut *dst_u,
                                                dst_v: &mut *dst_v,
                                                cf: &mut *cf,
                                                recon_scratch: &mut *recon_scratch,
                                                recon_edge: &mut *recon_edge,
                                                recon_frame: &recon_frame,
                                                cur_segmap: &mut cur_segmap[..],
                                                prev_segmap: prev_segmap_ref,
                                                segmap_uv: std::sync::Arc::make_mut(&mut lf.segmap_uv)
                                                    .as_mut_slice(),
                                                segmap_uv_stride: lf.uv_segmap_stride,
                                                cur_ccsomap: &mut cur_ccsomap[..],
                                                prev_ccsomap: prev_ccsomap_ref,
                                                part_w: &mut *part_w,
                                                part_r,
                                                by,
                                                sb256w,
                                                pass: crate::internal::PASS_ALL,
                                                root_bs,
                                                c_root_bs,
                                                rt: &mut *rt,
                                                rf: rf_ref,
                                                cur_mvs: &mut cur_mvs[..],
                                                refp: &refp_pics,
                                                svc: &svc_v,
                                                seq_hdr,
                                                frm_hdr: frame_hdr,
                                                masks,
                                                replay_out: None,
                                            },
                                        );
                                        let saved_msac_state = msac.save();
                                        (sbrow_res, saved_msac_state)
                                    };
                                    ts[ts_idx].msac_state = saved_msac_state;
                                    ts[ts_idx].msac_buf = buf;
                                    sbrow_res?;
                                }
                                by += sb_step;
                            }

                            // PHASE B: frame-level spec-order filter
                            if tr + 1 == rows {
                                let sb64h = (bh + 15) >> 4;
                                let nfb = sb64h;
                                let n_roots = ((sb64h >> sb128) + 2) as usize;
                                let mono = seq_hdr.layout == crate::headers::PixelLayout::I400;
                                ensure_filter_lines(
                                    &mut lf.cdef_line_store,
                                    &mut lf.cdef_top_store,
                                    &mut lf.lr_db_store,
                                    bh,
                                    filter_params.y_stride,
                                    filter_params.uv_stride,
                                    n_roots,
                                    mono,
                                )?;
                                crate::decode::lr_cdef_line_save::ensure_lr_cdef_line(
                                    &mut lf.lr_cdef_line,
                                    rows as usize,
                                    filter_params.y_stride,
                                    filter_params.uv_stride,
                                    mono,
                                )?;
                                if bd_local.bitdepth() > 8 {
                                    let y_s = crate::decode::loopfilter::hbd_sample_stride(
                                        filter_params.y_stride,
                                    );
                                    let uv_s = crate::decode::loopfilter::hbd_sample_stride(
                                        filter_params.uv_stride,
                                    );
                                    crate::decode::lr_cdef_line_save::ensure_lr_cdef_line_hbd(
                                        &mut lf.lr_cdef_line_hbd,
                                        rows as usize,
                                        y_s,
                                        uv_s,
                                        mono,
                                    )?;
                                }
                                if bd_local.bitdepth() > 8 {
                                    ensure_filter_lines_hbd(
                                        &mut lf.cdef_line_store_hbd,
                                        &mut lf.cdef_top_store_hbd,
                                        &mut lf.lr_db_store_hbd,
                                        bh,
                                        filter_params.y_stride,
                                        filter_params.uv_stride,
                                        n_roots,
                                        mono,
                                    )?;
                                }
                                for stage in [
                                    crate::decode::STAGE_DEBLOCK,
                                    crate::decode::STAGE_CDEF,
                                    crate::decode::STAGE_LR,
                                ] {
                                    for by64 in 0..nfb {
                                        let sh = FilterShared {
                                            mask: &lf.mask[..],
                                            lr_mask: &lf.lr_mask[..],
                                            segmap_uv: &lf.segmap_uv[..],
                                            start_of_tile_row: &lf.start_of_tile_row[..],
                                            seams: lf.seam_lpf.view(),
                                            uv_segmap_stride: lf.uv_segmap_stride,
                                            base_q: lf.base_q,
                                            gdf_ref_dst_idx: lf.gdf_ref_dst_idx,
                                            wiener_idx: lf.wiener_idx,
                                            ns_subclass_class_idx: lf.ns_subclass_class_idx,
                                            restore_planes: lf.restore_planes,
                                        };
                                        filter_sb64(
                                            bd_local,
                                            crate::decode::loopfilter::FilterSb64Ctx {
                                                exec,
                                                seq_hdr,
                                                frame_hdr,
                                                sh: &sh,
                                                fp: &filter_params,
                                                cur_segmap,
                                                b4_stride: b4_stride_v,
                                                hbd: hbd_v,
                                                inloop: fc_inloop_filters,
                                                sbh: fc_sbh,
                                                sb_step,
                                                sb256w,
                                                sb128,
                                                bw,
                                                bh,
                                            },
                                            crate::decode::loopfilter::FilterSb64Scratch {
                                                cdef_line: &mut lf.cdef_line_store,
                                                cdef_top: &mut lf.cdef_top_store,
                                                lr_db_line: &mut lf.lr_db_store,
                                                lr_cdef_line: &mut lf.lr_cdef_line,
                                                ccso_tmp_buf: &mut lf.ccso_tmp_buf,
                                                cdef_line_hbd: &mut lf.cdef_line_store_hbd,
                                                cdef_top_hbd: &mut lf.cdef_top_store_hbd,
                                                lr_db_line_hbd: &mut lf.lr_db_store_hbd,
                                                lr_cdef_line_hbd: &mut lf.lr_cdef_line_hbd,
                                                ccso_tmp_buf_hbd: &mut lf.ccso_tmp_buf_hbd,
                                            },
                                            crate::decode::loopfilter::FilterSb64Dst {
                                                y: &mut *dst_y,
                                                u: &mut *dst_u,
                                                v: &mut *dst_v,
                                            },
                                            crate::decode::loopfilter::FilterSb64Band {
                                                by64,
                                                stages: stage,
                                            },
                                        );
                                    }
                                }
                            }
                        }
                        Ok(())
                    })
                })?;
            }
        }};
    }

    if bitdepth_v > 8 {
        run_decode_tile_rows!(crate::pixel::BitDepth16::new(bitdepth_v as u8), u16, i32);
    } else {
        run_decode_tile_rows!(crate::pixel::BitDepth8, u8, i16);
    }

    // Restore the (now-populated) temporal MV grid into `rf.rp` so the
    // reference-list update can publish it to c.refs[i].refmvs.
    rf.rp = cur_mvs;

    Ok(())
}

/// Orchestrate a single-threaded frame decode: init -> CDF init -> main loop.
#[allow(clippy::too_many_arguments)]
pub fn decode_frame(
    fc: &mut crate::internal::FrameContext,
    n_tc: i32,
    n_passes: i32,
    in_cdf: Option<&crate::cdf::CdfContext>,
    qcat: usize,
    pool: Option<&crate::mtpool::ThreadPool>,
) -> Result<(), TealdustError> {
    let frame_hdr = fc.frame_hdr.clone();
    let seq_hdr = fc.seq_hdr.clone();

    decode_frame_init(
        &frame_hdr,
        &seq_hdr,
        &mut fc.lf,
        &mut fc.ts,
        &mut fc.n_ts,
        &mut fc.a,
        &mut fc.a_sz,
        &mut fc.dq,
        &mut fc.qm,
        &fc.qm_list,
        &fc.absrefdist,
        fc.sbh,
        fc.sb256w,
        fc.sb256h,
        fc.bw,
        fc.bh,
        n_tc,
    )
    .map_err(|_| TealdustError::FrameSetupFailed)?;

    if frame_hdr.tip.frame_mode != 2 {
        let r = decode_frame_init_cdf(
            &mut fc.ts,
            &fc.tile,
            &frame_hdr,
            in_cdf,
            qcat,
            fc.sb_shift,
            fc.bw,
            fc.bh,
            n_tc,
            pool,
        );
        r.map_err(|_| TealdustError::CdfInitFailed)?;
    } else {
        decode_tip_frame_init(&mut fc.ts, &frame_hdr, fc.sb_shift, fc.bw, fc.bh, n_tc);
    }

    let r = decode_frame_main(fc, n_passes, n_tc, pool);
    r.map_err(|_| TealdustError::InvalidTileData)?;

    // path the update tile's adapted CDF (or, with avg_cdf_type, the average of
    // the tiles' CDFs) becomes `out_cdf` with its symbol counts reset, for every
    // non-TIP-output frame. AVM does this with disable_cdf_update too (dav2d 36eda9fde3):
    // the tile CDFs are then unadapted copies of in_cdf, but averaging and the
    // count reset still apply.
    fc.out_cdf = None;
    if frame_hdr.tip.frame_mode != 2 {
        let n_tiles = frame_hdr.tiling.t.cols as usize * frame_hdr.tiling.t.rows as usize;
        let averaged = if seq_hdr.avg_cdf && seq_hdr.avg_cdf_type != 0 && n_tiles > 1 {
            // AVM averages the first `1 << log2` tiles (log2 = floor(log2(n)),
            // at most 3).
            let log2 = (usize::BITS - 1 - n_tiles.leading_zeros()).min(3);
            let used = 1usize << log2;
            (fc.ts.len() >= used).then(|| {
                crate::cdf::CdfContext::tile_average(fc.ts[..used].iter().map(|t| &t.cdf), log2)
            })
        } else {
            None
        };
        let upd = frame_hdr.tiling.update as usize;
        if let Some(mut out) = averaged.or_else(|| fc.ts.get(upd).map(|ts| ts.cdf.clone())) {
            out.reset_count(frame_hdr.is_key_or_intra());
            fc.out_cdf = Some(std::sync::Arc::new(out));
        }
    }

    Ok(())
}

/// Build a `FrameContext` from the decoder context's parsed headers and tile
/// data, then run to decode.
///
/// The context is moved out for the duration of the decode (so it borrows
/// independently of `c`, e.g. `c.pool`) and always moved back afterward — even on
/// error — so its scratch allocations survive to the next frame.
pub fn submit_frame(
    c: &mut crate::internal::DecoderContext,
    n_tc: i32,
) -> Result<(), TealdustError> {
    let mut fc = std::mem::take(&mut c.fc);
    // Report a panic as a decode error, as the worker threads do. The decoder
    // flushes itself after any error, so no half-updated state is reused.
    let r = crate::mtpool::catch_panic(|| submit_frame_inner(c, &mut fc, n_tc));
    c.fc = fc;
    r.unwrap_or_else(|payload| {
        crate::mtpool::drop_panic_payload(payload);
        Err(TealdustError::InvalidTileData)
    })
}

fn submit_frame_inner(
    c: &mut crate::internal::DecoderContext,
    fc: &mut crate::internal::FrameContext,
    n_tc: i32,
) -> Result<(), TealdustError> {
    use crate::headers::PixelLayout;

    let seq_hdr = c
        .seq_hdr
        .clone()
        .ok_or(TealdustError::MissingSequenceHeader)?;
    let frame_hdr = c
        .frame_hdr
        .clone()
        .ok_or(TealdustError::MissingFrameHeader)?;

    let sb128 = frame_hdr.sb128 as i32;
    let layout = seq_hdr.layout;
    fc.ss_ver = (layout == PixelLayout::I420) as i32;
    fc.ss_hor = matches!(layout, PixelLayout::I420 | PixelLayout::I422) as i32;
    fc.root_bs = match sb128 {
        0 => BlockSize::Bs64x64,
        1 => BlockSize::Bs128x128,
        _ => BlockSize::Bs256x256,
    };
    fc.bw = ((frame_hdr.width + 7) >> 3) << 1;
    fc.bh = ((frame_hdr.height + 7) >> 3) << 1;
    fc.sb256w = (fc.bw + 63) >> 6;
    fc.sb256h = (fc.bh + 63) >> 6;
    fc.sb_shift = 4 + sb128;
    fc.sb_step = 16 << sb128;
    fc.sbh = (fc.bh + fc.sb_step - 1) >> fc.sb_shift;
    fc.b4_stride = ((fc.bw + 63) & !63) as isize;
    let bpc = 8 + seq_hdr.hbd as i32 * 2;
    fc.bitdepth_max = (1 << bpc) - 1;
    // Intra neighbors have no reference direction; -1 sentinel (mirrors C
    // lib.c init) so compound/ref context lookups treat them correctly.
    fc.refdir_intra = -1;

    fc.tile = std::mem::take(&mut c.tile);
    fc.n_tile_data = c.n_tile_data;
    fc.inloop_filters = c.inloop_filters;

    // Allocate the output picture that reconstruction writes into, drawing from
    // the decoder's persistent pool allocator so a freed frame's planes are
    // recycled rather than re-allocated.
    let allocator = c.pic_allocator.clone();
    fc.cur_pic = crate::picture::Picture::alloc(
        frame_hdr.width,
        frame_hdr.height,
        layout,
        bpc,
        Some(seq_hdr.clone()),
        Some(frame_hdr.clone()),
        allocator,
    )
    .ok_or(TealdustError::OutOfMemory)?;

    // Attach display metadata that was parsed from metadata OBUs before this frame.
    fc.cur_pic.content_light_level = c.content_light;

    // Attach the frame's film-grain synthesis params to the picture so the output
    if frame_hdr.film_grain.present != 0 {
        fc.cur_pic.fgm = c.fgm[frame_hdr.film_grain.id as usize];
    }

    let qcat = crate::cdf::cdf_thread_init_static_qcat(frame_hdr.quant.yac as u32) as usize;

    let is_inter_or_switch = frame_hdr.is_inter_or_switch();
    let allow_intrabc = frame_hdr.allow_intrabc != 0;

    // Validate each signaled reference, share its picture into `fc.refp[i]`,
    // and compute the per-ref scaling / global-warp-allowed flags. Scaled
    // references (svc != 0) predict through `scale.rs`; AVM `av2_allow_warp`
    // ignores the scale, so global warp stays allowed on them.
    let mut ref_coded_width = [0i32; 7];
    if is_inter_or_switch {
        // Only the frame's own refs; an unused slot 0 may be empty or have
        // another size.
        let n_refs = (frame_hdr.n_ref_frames as usize).min(7);
        for i in n_refs..7 {
            fc.refp[i] = Default::default();
            fc.svc[i] = Default::default();
            fc.gmv_warp_allowed[i] = 0;
        }
        for i in 0..n_refs {
            let refidx = usize::try_from(frame_hdr.refidx[i])
                .ok()
                .filter(|&idx| idx < c.refs.len())
                .ok_or(TealdustError::InvalidReferenceFrame)?;
            let rp = &c.refs[refidx].p;
            let rpic = rp.pic.as_ref();
            let valid = rpic.is_some_and(|p| {
                let pw = p.p.w;
                let ph = p.p.h;
                frame_hdr.width * 2 >= pw
                    && frame_hdr.height * 2 >= ph
                    && frame_hdr.width <= pw * 16
                    && frame_hdr.height <= ph * 16
                    && seq_hdr.layout == p.p.layout
                    && bpc == p.p.bpc
            });
            if !valid {
                return Err(TealdustError::InvalidReferenceFrame);
            }
            let p = rpic.unwrap();
            fc.refp[i].pic = Some(p.clone());
            fc.refp[i].frame_hdr = rp.frame_hdr.clone();
            ref_coded_width[i] = p.frame_hdr.as_ref().map(|h| h.width).unwrap_or(p.p.w);
            if frame_hdr.width != p.p.w || frame_hdr.height != p.p.h {
                let scale_fac = |ref_sz: i32, this_sz: i32| -> i32 {
                    (((ref_sz << 14) + (this_sz >> 1)) / this_sz) as i32
                };
                fc.svc[i][0].scale = scale_fac(p.p.w, frame_hdr.width);
                fc.svc[i][1].scale = scale_fac(p.p.h, frame_hdr.height);
                fc.svc[i][0].step = (fc.svc[i][0].scale + 8) >> 4;
                fc.svc[i][1].step = (fc.svc[i][1].scale + 8) >> 4;
            } else {
                fc.svc[i][0].scale = 0;
                fc.svc[i][1].scale = 0;
            }
            let mut gm = frame_hdr.gmv.m[i];
            fc.gmv_warp_allowed[i] = (gm.wm_type > crate::headers::WarpedMotionType::Translation
                && frame_hdr.force_integer_mv == 0
                && crate::warpmv::get_shear_params(&mut gm) == 0)
                as u8;
        }
    }

    // primary_ref_frame == NONE -> static qcat init (keyframe path). Otherwise
    // clone the saved CDF of the primary ref. The avg primary/secondary CDF
    // path (use_pri_sec_cdf) is deferred (not exercised by the bring-up clips).
    let p_ref_idx = frame_hdr.primary_ref_frame;
    // cross_frame_context DISABLED also starts from the default CDFs (AVM
    // decodeframe.c), though the primary ref still serves everything else.
    let in_cdf: Option<crate::cdf::CdfContext> = if p_ref_idx == crate::headers::PRIMARY_REF_NONE
        || frame_hdr.cross_frame_context != 0
    {
        fc.use_pri_sec_cdf = 0;
        None
    } else {
        // entropy context is the weighted average of the primary and secondary
        // reference CDFs: in_cdf = (pri*7 + sec*1 + 4) >> 3 (cdf.c:6650).
        let s_ref_idx = frame_hdr.secondary_ref_frame;
        let use_pri_sec = s_ref_idx != crate::headers::PRIMARY_REF_NONE
            && frame_hdr.frame_type == crate::headers::FrameType::Inter
            && seq_hdr.avg_cdf
            && seq_hdr.avg_cdf_type == 0
            && frame_hdr.tip.frame_mode != 2;
        fc.use_pri_sec_cdf = use_pri_sec as i32;
        let pri_ref = frame_hdr
            .refidx
            .get(p_ref_idx as usize)
            .copied()
            .and_then(|idx| usize::try_from(idx).ok())
            .filter(|&idx| idx < c.refs.len())
            .ok_or(TealdustError::InvalidReferenceFrame)?;
        if use_pri_sec {
            let sec_ref = frame_hdr
                .refidx
                .get(s_ref_idx as usize)
                .copied()
                .and_then(|idx| usize::try_from(idx).ok())
                .filter(|&idx| idx < c.refs.len())
                .ok_or(TealdustError::InvalidReferenceFrame)?;
            let default_cdf = crate::cdf::CdfContext::init_from_defaults(qcat);
            let src1 = c.refs[pri_ref].cdf.as_deref().unwrap_or(&default_cdf);
            let src2 = c.refs[sec_ref].cdf.as_deref().unwrap_or(&default_cdf);
            let mut out = crate::cdf::CdfContext::init_from_defaults(qcat);
            out.pri_sec_average(
                &src1.m, &src1.coef, &src1.mv, &src1.dmv, &src2.m, &src2.coef, &src2.mv, &src2.dmv,
            );
            Some(out)
        } else {
            c.refs[pri_ref].cdf.as_ref().map(|a| (**a).clone())
        }
    };

    fc.seq_hdr = seq_hdr.clone();
    fc.frame_hdr = frame_hdr.clone();
    fc.qm_list = c.qm_list;
    fc.exec = c.exec.clone();
    fc.in_cdf = in_cdf;

    let use_rfm = is_inter_or_switch || allow_intrabc;
    if use_rfm {
        if is_inter_or_switch {
            let poc = frame_hdr.frame_offset as i32;
            let nbits = seq_hdr.order_hint_n_bits as i32;
            let mut furthest_future_refidx: i32 = -2;
            // Only the active refs (dav2d d1bde23607). The stored refpoc is the
            // next frames' ref-of-ref list, which they bound by n_ref_frames.
            let n_active = (frame_hdr.n_ref_frames as usize).min(7);
            fc.refpoc = [0; 7];
            fc.refdist = [0; 7];
            fc.absrefdist = [0; 7];
            fc.refdir[..7].fill(0);
            for i in 0..n_active {
                let rpoc = fc.refp[i]
                    .frame_hdr
                    .as_ref()
                    .map(|h| h.frame_offset as i32)
                    .unwrap_or(0);
                fc.refpoc[i] = rpoc as u8;
                let delta = crate::env::get_poc_diff(nbits, rpoc, poc);
                fc.refdist[i] = delta as i8;
                fc.absrefdist[i] = delta.unsigned_abs() as u8;
                fc.refdir[i] = (delta > 0) as u8;
                if delta > 0
                    && (furthest_future_refidx < 0
                        || (fc.refdist[furthest_future_refidx as usize] as i32) < delta)
                {
                    furthest_future_refidx = i as i32;
                }
            }
            fc.furthest_future_refidx = furthest_future_refidx as i8;
            // refdir[TIP_FRAME] is a fixed sentinel: TIP references are always
            // treated as a future-direction ref for context derivation
            // ref-context (get_comp_ctx / single-ref) reads refdir[ref] for a
            // TIP neighbor (ref == TIP_FRAME), so this slot must be 1.
            fc.refdir[TIP_FRAME as usize] = 1;
        } else {
            fc.refpoc = [0; 7];
        }
        if frame_hdr.use_ref_frame_mvs != 0 {
            let n_refs = (frame_hdr.n_ref_frames as usize).min(7);
            for i in n_refs..7 {
                fc.ref_mvs[i] = None;
                fc.refcnt[i] = 0;
            }
            for i in 0..n_refs {
                let refidx = usize::try_from(frame_hdr.refidx[i])
                    .ok()
                    .filter(|&idx| idx < c.refs.len())
                    .ok_or(TealdustError::InvalidReferenceFrame)?;
                // AVM is_ref_motion_field_eligible_by_frame_size: equal frame
                // sizes, not only equal 8-pixel aligned ones.
                let same_size = ref_coded_width[i] == frame_hdr.width
                    && fc.refp[i].pic.as_ref().map(|p| p.p.h) == Some(frame_hdr.height);
                if c.refs[refidx].refmvs.is_some() && same_size {
                    fc.ref_mvs[i] = c.refs[refidx].refmvs.clone();
                } else {
                    fc.ref_mvs[i] = None;
                }
                fc.refrefpoc[i] = c.refs[refidx].refpoc;
                fc.refcnt[i] = fc.refp[i]
                    .frame_hdr
                    .as_ref()
                    .map(|h| h.n_ref_frames)
                    .unwrap_or(0);
            }
        }
    }

    if frame_hdr.segmentation.enabled != 0
        && (frame_hdr.segmentation.temporal != 0 || frame_hdr.segmentation.update_map == 0)
    {
        let pri = frame_hdr.primary_ref_frame as usize;
        if pri >= ref_coded_width.len() {
            return Err(TealdustError::InvalidReferenceFrame);
        }
        let ref_w = ((ref_coded_width[pri] + 7) >> 3) << 1;
        let ref_h = ((fc.refp[pri].pic.as_ref().map(|p| p.p.h).unwrap_or(0) + 7) >> 3) << 1;
        let bw = ((frame_hdr.width + 7) >> 3) << 1;
        let bh = ((frame_hdr.height + 7) >> 3) << 1;
        if ref_w == bw && ref_h == bh {
            let refidx = usize::try_from(frame_hdr.refidx[pri])
                .ok()
                .filter(|&idx| idx < c.refs.len())
                .ok_or(TealdustError::InvalidReferenceFrame)?;
            fc.prev_segmap = c.refs[refidx].segmap.clone();
        }
    }

    fc.prev_ccsomap = [None, None, None];
    if frame_hdr.ccso.enabled != 0 && is_inter_or_switch {
        for p in 0..3 {
            let cp = &frame_hdr.ccso.p[p];
            if cp.enabled != 0 && cp.sb_reuse != 0 {
                let refidx = frame_hdr
                    .refidx
                    .get(cp.refidx as usize)
                    .copied()
                    .and_then(|idx| usize::try_from(idx).ok())
                    .filter(|&idx| idx < c.refs.len())
                    .ok_or(TealdustError::InvalidReferenceFrame)?;
                fc.prev_ccsomap[p] = c.refs[refidx].ccsomap.clone();
            }
        }
    }

    let skip_mode_r1 = (frame_hdr.skip_mode_enabled != 0
        && frame_hdr.n_ref_frames > 1
        && (fc.absrefdist[0] as i32 - fc.absrefdist[1] as i32).abs() <= 1)
        as i8;
    fc.skip_mode_refs = RefPair {
        r: [0, skip_mode_r1],
    };

    let in_cdf_ref = fc.in_cdf.take();
    // The decoder's worker pool is created in `Decoder::open()`, sized as
    // `n_tc - 1` helper threads because the caller participates in each dispatch.
    // Keep this fallback for contexts constructed directly in tests.
    if n_tc >= 2 && c.pool.is_none() {
        c.pool = Some(crate::mtpool::ThreadPool::new((n_tc - 1) as usize));
    }
    decode_frame(
        &mut *fc,
        n_tc,
        split_passes(),
        in_cdf_ref.as_ref(),
        qcat,
        c.pool.as_ref(),
    )?;

    // on failure. Single-thread decode here is synchronous and already succeeded,
    // so we publish after success (equivalent for n_fc == 1). The decoded picture
    // is shared into every refreshed slot so later frames can reference it.
    let cur_pic = std::mem::take(&mut fc.cur_pic);
    let shared = std::sync::Arc::new(cur_pic);
    let out_cdf_for_refs: Option<std::sync::Arc<crate::cdf::CdfContext>> =
        if frame_hdr.tip.frame_mode != 2 {
            fc.out_cdf.clone()
        } else {
            in_cdf_ref.map(std::sync::Arc::new)
        };
    let cur_segmap_arc: Option<Vec<u8>> = if !fc.cur_segmap.is_empty() {
        Some(try_clone_vec(&fc.cur_segmap).map_err(|_| TealdustError::OutOfMemory)?)
    } else {
        None
    };
    let cur_ccsomap_arc: Option<Vec<u8>> = if !fc.cur_ccsomap.is_empty() {
        Some(try_clone_vec(&fc.cur_ccsomap).map_err(|_| TealdustError::OutOfMemory)?)
    } else {
        None
    };
    let cur_tp = crate::internal::ThreadPicture {
        showable: frame_hdr.show_immediate == 0,
        frame_hdr: Some(frame_hdr.clone()),
        pic: Some(shared.clone()),
        disp_order: crate::output_order::disp_order_hint(
            c,
            frame_hdr.frame_offset as u32,
            seq_hdr.order_hint_n_bits as u32,
            frame_hdr.closed_loop_key != 0,
        ),
        out_done: Some(std::sync::Arc::new(std::sync::atomic::AtomicBool::new(
            false,
        ))),
    };
    let refresh = frame_hdr.refresh_frame_flags;
    c.invalid_refs &= !refresh;
    // AVM av2_frame_clears_multiple_inserted_in_one: a key or S-frame that
    // refreshes several slots is stored only in the first; the others are
    // cleared (emptied after their pending output).
    let first_slot = refresh.trailing_zeros() as usize;
    let insert_in_one = matches!(
        frame_hdr.frame_type,
        crate::headers::FrameType::Key | crate::headers::FrameType::Switch
    ) && refresh.count_ones() > 1;
    for i in 0..8 {
        if refresh & (1 << i) != 0 {
            crate::output_order::output_before_overwrite(c, i);
            if insert_in_one && i != first_slot {
                c.refs[i] = Default::default();
                continue;
            }
            c.refs[i].p = cur_tp.clone();
            c.refs[i].cdf = out_cdf_for_refs.clone();
            c.refs[i].segmap = if frame_hdr.segmentation.update_map != 0 {
                cur_segmap_arc.clone()
            } else {
                fc.prev_segmap.clone()
            };
            // An intra frame has no motion field; don't leave the slot's
            // previous one behind for later projections.
            c.refs[i].refmvs = if !is_inter_or_switch || fc.rf.rp.is_empty() {
                None
            } else {
                Some(try_clone_vec(&fc.rf.rp).map_err(|_| TealdustError::OutOfMemory)?)
            };
            c.refs[i].ccsomap = cur_ccsomap_arc.clone();
            c.refs[i].refpoc = fc.refpoc;
        }
    }

    // Output follows AVM: a frame shown immediately is output now (with the
    // waiting implicitly shown frames around it in display order); others
    // wait in their reference slots. Outputs share the slots' plane buffers by
    // reference count; film grain is applied to a fresh copy at output time.
    if frame_hdr.show_immediate != 0 {
        crate::output_order::output_frame_buffers(c, &cur_tp);
    }
    Ok(())
}

/// One color plane's copy descriptor. `src` is a shared read of the source
/// plane; `dst` launders the destination plane's `&mut` into a raw `(ptr, len)`
/// so the disjoint row bands can be written from several threads at once.
struct PlaneCopy<'a> {
    src: &'a [u8],
    dst: DisjointMut<u8>,
    row_bytes: usize,
    s_stride: usize,
    d_stride: usize,
    ph: usize,
}

/// Deep-copies `src` into a freshly allocated, independently owned picture,
/// parallelising the plane copy across the decoder's worker pool.
///
/// Each participating thread (the caller plus `pool` helpers) claims an id and
/// copies a contiguous, disjoint band of rows from every plane, so the result is
/// byte-identical regardless of thread count. With no pool — or `n_threads <= 1`,
/// or fewer rows than threads — it runs the sequential copy on the caller with no
/// thread hand-off at all. The thread count is clamped to the pool's real
/// capacity so every row is covered exactly once.
pub(crate) fn clone_picture_mt(
    src: &crate::picture::Picture,
    n_threads: u32,
    pool: Option<&crate::mtpool::ThreadPool>,
    allocator: std::sync::Arc<dyn crate::picture::PicAllocator>,
) -> crate::picture::Picture {
    let mut dst = match crate::picture::Picture::alloc(
        src.p.w,
        src.p.h,
        src.p.layout,
        src.p.bpc,
        src.seq_hdr.clone(),
        src.frame_hdr.clone(),
        allocator,
    ) {
        Some(p) => p,
        None => return crate::picture::Picture::new(),
    };
    dst.fgm = src.fgm;
    dst.content_light_level = src.content_light_level;

    let n_planes = if src.p.layout == crate::headers::PixelLayout::I400 {
        1
    } else {
        3
    };
    let bytes = src.bytes_per_sample();

    // Gather per-plane descriptors. `DisjointMut::new` captures only a raw
    // pointer, so taking the three `&mut` plane slices in turn does not hold
    // overlapping borrows of `dst`.
    let mut planes: Vec<PlaneCopy> = Vec::with_capacity(n_planes);
    for pl in 0..n_planes {
        let row_bytes = src.plane_w(pl) * bytes;
        let s_stride = src.stride_bytes(pl);
        let d_stride = dst.stride_bytes(pl);
        let ph = src.plane_h(pl);
        let Some(src_plane) = src.plane_bytes(pl) else {
            continue;
        };
        let Some(dst_plane) = dst.plane_bytes_mut(pl) else {
            continue;
        };
        planes.push(PlaneCopy {
            src: src_plane,
            dst: DisjointMut::new(dst_plane),
            row_bytes,
            s_stride,
            d_stride,
            ph,
        });
    }

    // Only engage the pool when one is present and there is real width to
    // exploit; otherwise n_run == 1 runs everything on the caller, no spawn.
    let want = (n_threads as usize).max(1);
    let active = pool.filter(|_| want >= 2);
    let cap = match active {
        Some(p) => p.workers() + 1,
        None => 1,
    };
    let n_run = want.min(cap).max(1);

    let seq = std::sync::atomic::AtomicUsize::new(0);
    let copy_job = || {
        // One id per participant (exactly `n_run` participants run), so the
        // bands below partition each plane's rows with no gaps or overlap.
        let id = seq
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            .min(n_run - 1);
        for p in &planes {
            let r0 = p.ph * id / n_run;
            let r1 = p.ph * (id + 1) / n_run;
            // SAFETY: every participant writes a disjoint band of rows.
            let dst = unsafe { p.dst.whole() };
            for y in r0..r1 {
                let s0 = y * p.s_stride;
                let d0 = y * p.d_stride;
                dst[d0..d0 + p.row_bytes].copy_from_slice(&p.src[s0..s0 + p.row_bytes]);
            }
        }
    };
    crate::mtpool::dispatch(active, n_run, &copy_job);
    dst
}

pub(crate) fn picture_has_grain(pic: &crate::picture::Picture) -> bool {
    match pic.fgm {
        Some(fgd) => {
            fgd.num_points[0] != 0
                || fgd.num_points[1] != 0
                || fgd.num_points[2] != 0
                || (fgd.clip_to_restricted_range && fgd.chroma_scaling_from_luma)
        }
        None => false,
    }
}

pub(crate) fn apply_grain_to_picture_mt(
    src: &crate::picture::Picture,
    n_threads: u32,
    pool: Option<&crate::mtpool::ThreadPool>,
    allocator: std::sync::Arc<dyn crate::picture::PicAllocator>,
) -> crate::picture::Picture {
    let fgd = match src.fgm {
        Some(f) => f,
        None => return clone_picture_mt(src, n_threads, pool, allocator.clone()),
    };
    let mut dst = clone_picture_mt(src, n_threads, pool, allocator.clone());
    let seed = src
        .frame_hdr
        .as_ref()
        .map(|h| h.film_grain.seed)
        .unwrap_or(0);

    let ss_ver = src.p.layout == crate::headers::PixelLayout::I420;
    let ss_hor = matches!(
        src.p.layout,
        crate::headers::PixelLayout::I420 | crate::headers::PixelLayout::I422
    );
    let has_chroma = src.p.layout != crate::headers::PixelLayout::I400;

    let aligned_h = (src.p.h as usize + 127) & !127;
    let uv_rows = aligned_h >> ss_ver as usize;

    if src.p.bpc == 8 {
        let y_stride = src.stride[0];
        let uv_stride = src.stride[1];
        let src_y = src.plane_bytes_rows(0, aligned_h).unwrap_or(&[]);
        let (src_u, src_v): (&[u8], &[u8]) = if has_chroma {
            (
                src.plane_bytes_rows(1, uv_rows).unwrap_or(&[]),
                src.plane_bytes_rows(2, uv_rows).unwrap_or(&[]),
            )
        } else {
            (&[], &[])
        };
        let (dst_y, dst_u, dst_v) = dst.plane_bytes_rows3_mut(aligned_h, uv_rows, has_chroma);

        crate::filmgrain::apply_grain_8bpc_mt(
            dst_y,
            dst_u,
            dst_v,
            src_y,
            src_u,
            src_v,
            y_stride,
            uv_stride,
            &fgd,
            src.p.w as usize,
            src.p.h as usize,
            seed,
            ss_hor,
            ss_ver,
            n_threads,
            pool,
        );
    } else {
        debug_assert!(src.p.bpc > 8);
        let y_stride = src.stride[0].unsigned_abs() / core::mem::size_of::<u16>();
        let uv_stride = src.stride[1].unsigned_abs() / core::mem::size_of::<u16>();
        let src_y = src.plane_slice::<u16>(0).unwrap_or(&[]);
        let (src_u, src_v): (&[u16], &[u16]) = if has_chroma {
            (
                src.plane_slice::<u16>(1).unwrap_or(&[]),
                src.plane_slice::<u16>(2).unwrap_or(&[]),
            )
        } else {
            (&[], &[])
        };
        let (dst_y, dst_u, dst_v) =
            dst.plane_slices_rows3_mut::<u16>(aligned_h, uv_rows, has_chroma);

        crate::filmgrain::apply_grain_hbd_mt(
            dst_y,
            dst_u,
            dst_v,
            src_y,
            src_u,
            src_v,
            y_stride,
            uv_stride,
            &fgd,
            src.p.w as usize,
            src.p.h as usize,
            seed,
            ss_hor,
            ss_ver,
            src.p.bpc as usize,
            n_threads,
            pool,
        );
    }

    dst
}

fn get_snglref_ctx(
    a: &BlockContext,
    l: &BlockContext,
    yb4: usize,
    xb4: usize,
    have_top: bool,
    have_left: bool,
    have_top_right: bool,
    have_bottom_left: bool,
    b_dim: &[u8],
    ref_idx: i8,
) -> usize {
    const NEWMV0_MASK: u32 =
        (1 << 15) | (1 << 20) | (1 << 22) | (1 << 23) | (1 << 26) | (1 << 27) | (1 << 28);
    const NEWMV1_MASK: u32 = (1 << 19) | (1 << 22) | (1 << 25) | (1 << 27);

    let mut row = 0i32;
    let mut col = 0i32;
    let mut newmv = 0i32;

    macro_rules! add_matching {
        ($ctx:expr, $cnt:ident, $idx:expr) => {
            if $ctx.reference[0][$idx] as i8 == ref_idx {
                $cnt += 1;
                newmv += (((1u32 << $ctx.mode[$idx]) & NEWMV0_MASK) != 0) as i32;
            } else if $ctx.reference[1][$idx] as i8 == ref_idx {
                $cnt += 1;
                newmv += (((1u32 << $ctx.mode[$idx]) & NEWMV1_MASK) != 0) as i32;
            }
        };
    }
    if have_top {
        add_matching!(a, col, xb4);
        if have_top_right {
            add_matching!(a, col, xb4 + b_dim[0] as usize - 1);
        }
    }
    if have_left {
        add_matching!(l, row, yb4);
        if have_bottom_left {
            add_matching!(l, row, yb4 + b_dim[1] as usize - 1);
        }
    }

    ((row != 0) as usize) + ((col != 0) as usize) + 2 * ((newmv != 0) as usize)
}

#[cfg(test)]
mod parallel_filter_schedule_tests {
    use super::parallel_tiles_complete;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn filter_phase_waits_for_every_tile_row() {
        let progress = [AtomicUsize::new(3), AtomicUsize::new(1)];
        let totals = [3, 2];
        assert!(!parallel_tiles_complete(&progress, &totals));

        progress[1].store(2, std::sync::atomic::Ordering::Release);
        assert!(parallel_tiles_complete(&progress, &totals));
    }
}

#[cfg(test)]
mod worker_panic_tests {
    use super::run_or_flag;
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicBool, Ordering};

    // A thread waiting for a panicked thread's progress is released through the
    // error flag, and the pool stays usable.
    #[test]
    fn panicking_worker_releases_waiting_threads() {
        let pool = crate::mtpool::ThreadPool::new(3);
        let caller = std::thread::current().id();
        for panic_on_caller in [false, true] {
            let failed = AtomicBool::new(false);
            let claimed = AtomicBool::new(false);
            let started = Barrier::new(4);
            let job = || {
                run_or_flag(&failed, || {
                    started.wait();
                    let on_caller = std::thread::current().id() == caller;
                    if on_caller == panic_on_caller && !claimed.swap(true, Ordering::Relaxed) {
                        panic!("injected worker panic");
                    }
                    while !failed.load(Ordering::Acquire) {
                        std::thread::yield_now();
                    }
                })
            };
            pool.run(4, &job);
            assert!(failed.load(Ordering::Relaxed));
        }
        pool.run(4, &|| {});
    }
}
