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

use std::sync::OnceLock;

use crate::headers::{WarpedMotionParams, WarpedMotionType};
use crate::intops::{apply_sign, apply_sign64, iclip, iclip64to32, imax, imin, ulog2};
use crate::levels::INVALID_MV;
use crate::levels::{Av2Block, BlockSize, Mv, MvXY, RefPair};

pub(crate) const INVALID_TRAJ: u16 = 0x8080;

/// Projected-MV rows kept above each superblock row (copied from the previous
/// row). A TIP neighbor sampled at its 16x16 unit origin can sit up to three
/// 8x8 rows above the current superblock row.
pub(crate) const RP_PROJ_ROWS_ABOVE: usize = 3;
pub(crate) const INVALID_REF2CUR: i8 = -32;

/// `mfmv_ref2ref` marker for a ref-of-ref distance outside [-31, 31].
pub(crate) const INVALID_REF2REF: i8 = i8::MIN;

static DIV_MULT: [u16; 32] = [
    0, 16384, 8192, 5461, 4096, 3276, 2730, 2340, 2048, 1820, 1638, 1489, 1365, 1260, 1170, 1092,
    1024, 963, 910, 862, 819, 780, 744, 712, 682, 655, 630, 606, 585, 564, 546, 528,
];

pub(crate) fn mv_projection(mv: Mv, num: i32, den: i32, min: i32, max: i32) -> Mv {
    // For valid streams num (a clamped POC delta) is in [-31, 31] and den (an
    // abs POC delta / reference index) is in [1, 31]; the temporal-MV grid only
    // ever stores values in range. A malformed stream can leave out-of-range
    // values in that grid, so clamp here to keep the DIV_MULT index valid and
    // avoid overflow. No-op for valid input.
    let num = num.clamp(-31, 31);
    // den 0 (a same-POC reference) gives DIV_MULT[0] = 0, i.e. a zero MV.
    let den = den.clamp(0, 31);
    let (y, x) = (mv.y(), mv.x());
    let frac = num as i64 * DIV_MULT[den as usize] as i64;
    let py = y as i64 * frac;
    let px = x as i64 * frac;
    Mv {
        c: MvXY {
            y: iclip(((py + 8192 + (py >> 63)) >> 14) as i32, min, max),
            x: iclip(((px + 8192 + (px >> 63)) >> 14) as i32, min, max),
        },
    }
}

pub(crate) fn scale_mv(mv: Mv, sf: i32) -> Mv {
    let (y_in, x_in) = (mv.y(), mv.x());
    let y = y_in as i64 * sf as i64;
    let x = x_in as i64 * sf as i64;
    Mv {
        c: MvXY {
            y: iclip(
                ((y + 0x2000 - (y < 0) as i64) >> 14) as i32,
                -0xffff,
                0xffff,
            ),
            x: iclip(
                ((x + 0x2000 - (x < 0) as i64) >> 14) as i32,
                -0xffff,
                0xffff,
            ),
        },
    }
}

pub(crate) fn quantize_mv_comp(absv: u32) -> u32 {
    debug_assert!(absv < 2048);
    if absv == 0 {
        return 0;
    }
    let nbits = iclip(ulog2(absv) - 4, 0, 6) as u32;
    let has_bits = (nbits != 0) as u32;
    let res = (absv - ((16 * has_bits) << nbits)) >> nbits;
    res + (nbits + has_bits) * 16
}

pub(crate) fn quantize_mv(mv: Mv) -> QMv {
    let (y, x) = (mv.y(), mv.x());
    let absy = y.unsigned_abs();
    let absx = x.unsigned_abs();
    if absx | absy < 32 {
        // Small vectors are not quantized.
        return QMv {
            c: [y as i8, x as i8],
        };
    }
    if absx | absy >= 2048 {
        return QMv::from_packed(INVALID_TRAJ);
    }
    QMv {
        c: [
            apply_sign(quantize_mv_comp(absy) as i32, y) as i8,
            apply_sign(quantize_mv_comp(absx) as i32, x) as i8,
        ],
    }
}

pub(crate) fn dequantize_mv_comp(v: i32) -> i32 {
    let absv = v.unsigned_abs();
    debug_assert!(absv < 0x80);
    let nbits = (absv >> 4).wrapping_sub(if absv >= 16 { 1 } else { 0 });
    let has_bits = (nbits != 0) as u32;
    let mut res = (absv - (nbits + has_bits) * 16) << nbits;
    res += (16 * has_bits) << nbits;
    if v < 0 { -(res as i32) } else { res as i32 }
}

pub(crate) fn dequantize_mv(mv: QMv) -> Mv {
    if mv.packed() == INVALID_TRAJ {
        return Mv {
            c: MvXY {
                y: crate::levels::INVALID_MV,
                x: 0,
            },
        };
    }
    let c = mv.comps();
    Mv {
        c: MvXY {
            y: dequantize_mv_comp(c[0] as i32),
            x: dequantize_mv_comp(c[1] as i32),
        },
    }
}

pub(crate) fn get_warpmv_proj(
    warp_type: i8,
    m: &[i32; 6],
    x: i32,
    y: i32,
    minx: i32,
    maxx: i32,
    miny: i32,
    maxy: i32,
) -> Mv {
    if warp_type <= 0 {
        return Mv::from_bits(0);
    }
    let xc = (m[2] - (1 << 16)) * x + m[3] * y + m[0];
    let yc = (m[5] - (1 << 16)) * y + m[4] * x + m[1];
    let ry = iclip((yc + 0x1000 - (yc < 0) as i32) >> 13, -0xffff, 0xffff);
    let rx = iclip((xc + 0x1000 - (xc < 0) as i32) >> 13, -0xffff, 0xffff);
    Mv {
        c: MvXY {
            y: iclip(ry, miny, maxy),
            x: iclip(rx, minx, maxx),
        },
    }
}

pub(crate) fn abs_closest_ref(ref2ref: &[i8; 7], cur2ref: &[i8; 7], cnt: u8, dir: bool) -> u32 {
    let mut b = 0xffu32;
    // Only the reference's own active refs count (dav2d d1bde23607).
    for n in 0..(cnt as usize).min(7) {
        let a = (ref2ref[n] as i32).unsigned_abs();
        if ((cur2ref[n] > 0 && ref2ref[n] > 0 && dir) || (cur2ref[n] < 0 && ref2ref[n] < 0 && !dir))
            && a < b
        {
            b = a;
        }
    }
    b
}

pub(crate) fn topo_insert(
    mut cnt: i32,
    idx: usize,
    order: &mut [i8],
    rev_order: &mut [i8],
    cnv: &[[i8; 7]],
    refcnt: &[u8],
) -> i32 {
    if rev_order[idx] != -1 {
        return cnt;
    }
    rev_order[idx] = 0;
    if refcnt[idx] != 0 {
        for n in 0..(refcnt[idx] as usize).min(7) {
            let r_idx = cnv[idx][n];
            if r_idx == -1 {
                continue;
            }
            cnt = topo_insert(cnt, r_idx as usize, order, rev_order, cnv, refcnt);
        }
    }
    order[cnt as usize] = idx as i8;
    rev_order[idx] = cnt as i8;
    cnt + 1
}

#[derive(Clone, Copy, Default)]
#[repr(C, align(2))]
pub(crate) struct TrajMap {
    pub(crate) y: i8,
    pub(crate) x: i8,
}

impl TrajMap {
    #[inline(always)]
    pub(crate) fn n(&self) -> u16 {
        u16::from_ne_bytes([self.y as u8, self.x as u8])
    }
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub(crate) struct SnglMvBlock {
    pub(crate) mv: Mv,
    pub(crate) reference: u8,
}

#[derive(Clone, Copy, Default)]
#[repr(C, packed)]
pub(crate) struct QMv {
    pub(crate) c: [i8; 2],
}

impl QMv {
    #[inline(always)]
    pub(crate) fn xy(self) -> [i8; 2] {
        self.c
    }

    #[inline(always)]
    pub(crate) fn comps(self) -> [i8; 2] {
        self.xy()
    }

    #[inline(always)]
    pub(crate) fn bits(self) -> u16 {
        u16::from_ne_bytes([self.c[0] as u8, self.c[1] as u8])
    }

    #[inline(always)]
    pub(crate) fn packed(self) -> u16 {
        self.bits()
    }

    #[inline(always)]
    pub(crate) fn from_packed(n: u16) -> Self {
        {
            let b = n.to_ne_bytes();
            Self {
                c: [b[0] as i8, b[1] as i8],
            }
        }
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
#[derive(Default)]
pub(crate) struct TemporalBlock {
    pub(crate) mv: TemporalBlockMv,
    pub(crate) reference: RefPair,
}

#[derive(Clone, Copy, Default)]
#[repr(C, align(4))]
pub(crate) struct TemporalBlockMv {
    pub(crate) mv: [QMv; 2],
}

impl TemporalBlockMv {
    #[inline(always)]
    pub(crate) fn mvs(self) -> [QMv; 2] {
        self.mv
    }

    #[inline(always)]
    pub(crate) fn mv_at(self, idx: usize) -> QMv {
        self.mvs()[idx]
    }

    #[inline(always)]
    pub(crate) fn bits(self) -> u32 {
        u32::from_ne_bytes([
            self.mv[0].c[0] as u8,
            self.mv[0].c[1] as u8,
            self.mv[1].c[0] as u8,
            self.mv[1].c[1] as u8,
        ])
    }

    #[inline(always)]
    pub(crate) fn packed(self) -> u32 {
        self.bits()
    }

    #[inline(always)]
    pub(crate) fn from_mvs(mv0: QMv, mv1: QMv) -> Self {
        Self { mv: [mv0, mv1] }
    }

    #[inline(always)]
    pub(crate) fn from_packed(n: u32) -> Self {
        let b = n.to_ne_bytes();
        Self {
            mv: [
                QMv {
                    c: [b[0] as i8, b[1] as i8],
                },
                QMv {
                    c: [b[2] as i8, b[3] as i8],
                },
            ],
        }
    }

    #[inline(always)]
    pub(crate) fn set_mv(&mut self, idx: usize, qmv: QMv) {
        self.mv[idx] = qmv;
    }
}

#[derive(Clone, Copy)]
#[repr(C, align(64))]
#[derive(Default)]
pub(crate) struct Block {
    pub(crate) mv: [Mv; 2],
    pub(crate) reference: RefPair,
    pub(crate) bs: u8,
    pub(crate) mf: i8,
    pub(crate) ox4: u8,
    pub(crate) oy4: u8,
    pub(crate) subpel_filter: u8,
    pub(crate) warp_type: i8,
    pub(crate) lmv: [Mv; 2],
    pub(crate) m: [i32; 6],
}

/// A default (all-zero) `[Block; 8192]` allocated directly on the heap. The
/// array is 512 KiB, so `Box::new([Block::default(); N])` would build it on the
/// stack and memmove it into place for every worker scratch.
pub(crate) fn zeroed_block_rows() -> Box<[Block; 64 * 128]> {
    let layout = std::alloc::Layout::new::<[Block; 64 * 128]>();
    // SAFETY: `Block` holds only integers, so all-zero bytes equal
    // `Block::default()`; `layout` is non-zero-sized.
    unsafe {
        let ptr = std::alloc::alloc_zeroed(layout).cast::<[Block; 64 * 128]>();
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Box::from_raw(ptr)
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct MfmvRef {
    pub(crate) reference: u8,
    pub(crate) tgt: i8,
    pub(crate) dir: u8,
}

#[derive(Default)]
pub(crate) struct Frame {
    pub(crate) iw4: i32,
    pub(crate) ih4: i32,
    pub(crate) iw8: i32,
    pub(crate) ih8: i32,
    pub(crate) sbsz: i32,
    pub(crate) mfmv_sbsz8: i32,
    pub(crate) mfmv_edge: i32,
    pub(crate) mfmv_k_shift: i32,
    pub(crate) use_ref_frame_mvs: i32,
    pub(crate) tip: FrameTip,
    pub(crate) ref_sign: [u8; 7],
    pub(crate) pocdiff: [i8; 7],
    pub(crate) ref_flip: u64,
    pub(crate) abspocdiff: [u8; 7],
    pub(crate) mfmv_mask: u8,
    pub(crate) mfmv: [MfmvRef; 4],
    pub(crate) mfmv_ref2cur: [i8; 4],
    pub(crate) mfmv_ref2ref: [[i8; 7]; 4],
    pub(crate) mfmv_ref2idx: [[i8; 7]; 4],
    pub(crate) mfmv_ref2sf: [[[i32; 2]; 7]; 4],
    pub(crate) n_mfmvs: i32,
    pub(crate) n_blocks: i32,
    pub(crate) rp: Vec<TemporalBlock>,
    pub(crate) rp_stride: isize,
    pub(crate) rp_ref: [Vec<TemporalBlock>; 7],
    pub(crate) rp_proj: Vec<SnglMvBlock>,
    pub(crate) rp_traj: [Vec<Mv>; 7],
    pub(crate) rp_map: [[Vec<TrajMap>; 7]; 3],
    pub(crate) ra: Vec<Block>,
    pub(crate) have_threading: bool,
    pub(crate) have_frame_threading: bool,
}

#[derive(Default)]
pub(crate) struct FrameTip {
    pub(crate) sf: [i32; 2],
    pub(crate) reference: RefPair,
    pub(crate) delta: i8,
}

pub(crate) struct TileRange {
    pub(crate) start: i32,
    pub(crate) end: i32,
}

pub(crate) struct MvBank {
    pub(crate) mv: [[[Mv; 2]; 4]; 9],
    pub(crate) cwp_idx: [[i8; 4]; 3],
    pub(crate) reference: [RefPair; 4],
    pub(crate) size: [u8; 9],
    pub(crate) idx: [u8; 9],
    pub(crate) hits: [u8; 2],
    pub(crate) avail: u8,
}

pub(crate) struct WarpBank {
    pub(crate) mat: [[[i32; 6]; 4]; 7],
    pub(crate) warp_type: [[i8; 4]; 7],
    pub(crate) hits: u8,
    pub(crate) size: [u8; 7],
    pub(crate) idx: [u8; 7],
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub(crate) struct Candidate {
    pub(crate) mv: [Mv; 2],
    pub(crate) weight: u16,
    pub(crate) cwp_idx: i8,
    pub(crate) y_off: i8,
    pub(crate) x_off: i8,
}

pub(crate) struct Tile {
    pub(crate) rp_proj_off: usize,
    pub(crate) rp_traj_off: usize,
    pub(crate) ra: Vec<Block>,
    pub(crate) ra_off: usize,
    pub(crate) ra_tl: Block,
    pub(crate) r: Box<[Block; 8192]>,
    pub(crate) tile_col: TileRange,
    pub(crate) tile_row: TileRange,
    pub(crate) bank: MvBank,
    pub(crate) warp: WarpBank,
}

pub(crate) fn model_from_corners(
    mat: &mut [i32; 7],
    topleft_mv: Mv,
    topright_mv: Mv,
    bottomleft_mv: Mv,
    xpos: i32,
    ypos: i32,
    b_dim: &[u8],
) -> bool {
    let (tl_x, tl_y) = (topleft_mv.x(), topleft_mv.y());
    let (tr_x, tr_y) = (topright_mv.x(), topright_mv.y());
    let (bl_x, bl_y) = (bottomleft_mv.x(), bottomleft_mv.y());

    if topright_mv.bits() == topleft_mv.bits() && bottomleft_mv.bits() == topleft_mv.bits() {
        return false;
    }
    if imin(imin(tl_x, bl_x), tr_x + b_dim[0] as i32 * 32) < -xpos * 8 {
        return false;
    }
    if imin(imin(tl_y, tr_y), bl_y + b_dim[1] as i32 * 32) < -ypos * 8 {
        return false;
    }

    mat[2] = iclip64to32(
        ((tr_x - tl_x) as i64 * (1i64 << 11)) >> b_dim[2],
        i32::MIN,
        i32::MAX,
    );
    mat[4] = iclip64to32(
        ((tr_y - tl_y) as i64 * (1i64 << 11)) >> b_dim[2],
        i32::MIN,
        i32::MAX,
    );
    mat[3] = iclip64to32(
        ((bl_x - tl_x) as i64 * (1i64 << 11)) >> b_dim[3],
        i32::MIN,
        i32::MAX,
    );
    mat[5] = iclip64to32(
        ((bl_y - tl_y) as i64 * (1i64 << 11)) >> b_dim[3],
        i32::MIN,
        i32::MAX,
    );
    mat[0] = iclip64to32(
        tl_x as i64 * (1i64 << 13) - xpos as i64 * mat[2] as i64 - ypos as i64 * mat[3] as i64,
        -0x8000000,
        0x7ffffc0,
    );
    mat[1] = iclip64to32(
        tl_y as i64 * (1i64 << 13) - xpos as i64 * mat[4] as i64 - ypos as i64 * mat[5] as i64,
        -0x8000000,
        0x7ffffc0,
    );

    for i in [2, 3, 4, 5] {
        mat[i] = iclip(mat[i], -0x7fc0, 0x7fc0);
        mat[i] += 0x20 - (mat[i] < 0) as i32;
        mat[i] &= !0x3f;
    }
    mat[2] += 0x10000;
    mat[5] += 0x10000;
    mat[6] = 3; // DAV2D_WM_TYPE_AFFINE

    true
}

pub(crate) fn add_candidate_sngl(
    mvstack: &mut [Candidate],
    cnt: &mut i32,
    max_cnt: i32,
    weight: u16,
    cand_mv: Mv,
    y_off: i8,
    x_off: i8,
    iter_cntr: &mut i32,
    max_iter: i32,
) -> bool {
    let last = *cnt as usize;
    if *iter_cntr < max_iter {
        for m in 0..last {
            if mvstack[m].mv[0].bits() == cand_mv.bits() {
                *iter_cntr += m as i32 + 1;
                mvstack[m].weight += weight;
                return false;
            }
        }
        *iter_cntr += last as i32;
    }

    if *cnt >= max_cnt {
        return false;
    }

    mvstack[last].mv[0] = cand_mv;
    mvstack[last].weight = weight;
    mvstack[last].y_off = y_off;
    mvstack[last].x_off = x_off;
    *cnt = last as i32 + 1;
    true
}

pub(crate) fn add_candidate_c2s(
    mvstack: &mut [SnglMvBlock],
    cnt: &mut i32,
    max_cnt: i32,
    reference: u8,
    cand_mv: Mv,
    iter_cntr: &mut i32,
    max_iter: i32,
) {
    let last = *cnt as usize;
    if *iter_cntr < max_iter {
        for m in 0..last {
            if mvstack[m].mv.bits() == cand_mv.bits() && mvstack[m].reference == reference {
                *iter_cntr += m as i32 + 1;
                return;
            }
        }
        *iter_cntr += last as i32;
    }

    if *cnt >= max_cnt {
        return;
    }

    mvstack[last].mv = cand_mv;
    mvstack[last].reference = reference;
    *cnt = last as i32 + 1;
}

pub(crate) fn add_candidate_comp(
    mvstack: &mut [Candidate],
    cnt: &mut i32,
    max_cnt: i32,
    weight: u16,
    cwp_idx: i8,
    cand_mv: &[Mv; 2],
    iter_cntr: &mut i32,
    max_iter: i32,
) -> bool {
    let last = *cnt as usize;
    if *iter_cntr < max_iter {
        for n in 0..last {
            if mvstack[n].mv[0].bits() == cand_mv[0].bits()
                && mvstack[n].mv[1].bits() == cand_mv[1].bits()
            {
                *iter_cntr += n as i32 + 1;
                mvstack[n].weight += weight;
                return false;
            }
        }
        *iter_cntr += last as i32;
    }

    if *cnt >= max_cnt {
        return false;
    }

    mvstack[last].mv[0] = cand_mv[0];
    mvstack[last].mv[1] = cand_mv[1];
    mvstack[last].weight = weight;
    mvstack[last].cwp_idx = cwp_idx;
    *cnt = last as i32 + 1;
    true
}

pub(crate) fn tip_projection(
    rp_proj: &mut [SnglMvBlock],
    stride: isize,
    col_start8: i32,
    col_end8: i32,
    row_start8: i32,
    row_end8: i32,
    mfmv_sbsz8: i32,
    sbsz8: i32,
    tmvp_sample_step: i32,
    tip_delta: i8,
) {
    let mut sx = col_start8;
    while sx < col_end8 {
        let xend = imin(col_end8, sx + mfmv_sbsz8);
        let mut y = row_start8;
        while y < row_end8 {
            let pos_base = ((y & (sbsz8 - 1)) as isize) * stride;
            let mut x = sx;
            while x < xend {
                let pos = (pos_base + x as isize) as usize;
                let mv_y = rp_proj[pos].mv.y();
                if mv_y == INVALID_MV {
                    x += tmvp_sample_step;
                    continue;
                }
                let mv = rp_proj[pos].mv;
                let r = rp_proj[pos].reference;
                rp_proj[pos].mv = mv_projection(mv, tip_delta as i32, r as i32, -2047, 2047);
                rp_proj[pos].reference = tip_delta as u8;
                x += tmvp_sample_step;
            }
            y += tmvp_sample_step;
        }
        sx += mfmv_sbsz8;
    }
}

pub(crate) fn fill_holes(
    rp_proj: &mut [SnglMvBlock],
    stride: isize,
    col_start8: i32,
    col_end8: i32,
    row_start8: i32,
    row_end8: i32,
    mfmv_sbsz8: i32,
    sbsz8: i32,
    tmvp_sample_step: i32,
    tip_delta: i8,
) {
    let step = tmvp_sample_step;
    let mut sx = col_start8;
    while sx < col_end8 {
        let xend = imin(col_end8, sx + mfmv_sbsz8);
        let mut y = row_start8;
        while y < row_end8 {
            let ystart = y & !(mfmv_sbsz8 - 1);
            let yend = imin(ystart + mfmv_sbsz8, row_end8);
            let pos_base = ((y & (sbsz8 - 1)) as isize) * stride;
            let mut x = sx;
            while x < xend {
                let pos = (pos_base + x as isize) as usize;
                let mv_y = rp_proj[pos].mv.y();
                if mv_y == INVALID_MV {
                    x += step;
                    continue;
                }
                let mv = rp_proj[pos].mv;
                if x - step >= sx {
                    let p = (pos as isize - step as isize) as usize;
                    if rp_proj[p].mv.y() == INVALID_MV {
                        rp_proj[p].mv = mv;
                        rp_proj[p].reference = tip_delta as u8;
                    }
                }
                if x + step < xend {
                    let p = pos + step as usize;
                    if rp_proj[p].mv.y() == INVALID_MV {
                        rp_proj[p].mv = mv;
                        rp_proj[p].reference = tip_delta as u8;
                    }
                }
                if y - step >= ystart {
                    let p = (pos as isize - step as isize * stride) as usize;
                    if rp_proj[p].mv.y() == INVALID_MV {
                        rp_proj[p].mv = mv;
                        rp_proj[p].reference = tip_delta as u8;
                    }
                }
                if y + step < yend {
                    let p = (pos as isize + step as isize * stride) as usize;
                    if rp_proj[p].mv.y() == INVALID_MV {
                        rp_proj[p].mv = mv;
                        rp_proj[p].reference = tip_delta as u8;
                    }
                }
                x += step;
            }
            y += step;
        }
        sx += mfmv_sbsz8;
    }
}

pub(crate) fn warp_bank_add(
    warp: &mut WarpBank,
    mat: &WarpedMotionParams,
    reference: usize,
) -> i32 {
    if warp.hits >= 64 {
        return -1;
    }
    warp.hits += 1;
    let sz = warp.size[reference] as usize;
    let idx = warp.idx[reference] as usize;

    let mut n = 0;
    while n < sz {
        let m = &warp.mat[reference][(idx + n) & 3][2..6];
        if m == &mat.matrix[2..6] {
            break;
        }
        n += 1;
    }

    if n < sz {
        let to = if sz == 4 {
            (idx.wrapping_sub(1)) & 3
        } else {
            sz - 1
        };
        let from = (idx + n) & 3;
        if from != to {
            let bak = warp.mat[reference][from];
            let bak_type = warp.warp_type[reference][from];
            let mut n1 = from;
            let mut n2 = (n1 + 1) & 3;
            while n1 != to {
                warp.mat[reference][n1] = warp.mat[reference][n2];
                warp.warp_type[reference][n1] = warp.warp_type[reference][n2];
                n1 = n2;
                n2 = (n2 + 1) & 3;
            }
            warp.mat[reference][to] = bak;
            warp.warp_type[reference][to] = bak_type;
        }
        return 0;
    }

    let tgt = if sz == 4 {
        let t = warp.idx[reference] as usize & 3;
        warp.idx[reference] = warp.idx[reference].wrapping_add(1);
        t
    } else {
        let t = warp.size[reference] as usize;
        warp.size[reference] += 1;
        t
    };
    warp.mat[reference][tgt] = mat.matrix;
    warp.warp_type[reference][tgt] = mat.wm_type as i8;
    0
}

pub(crate) fn mv_bank_add_inner(
    bank: &mut MvBank,
    reference: RefPair,
    mv: &[Mv; 2],
    cwp_idx_val: i8,
) {
    bank.hits[0] += 1;

    let (ref0, ref1) = (reference.r0(), reference.r1());
    let c = if ref1 == -1 {
        if (ref0 as u32) <= 5 { ref0 as usize } else { 8 }
    } else {
        if ref0 == 0 && ref1 <= 1 {
            6 + ref1 as usize
        } else {
            8
        }
    };
    let sz = bank.size[c] as usize;
    let idx = bank.idx[c] as usize;
    let comp = ref1 != -1;
    let comp_idx = if comp { 1 } else { 0 };

    let mut n = 0;
    while n < sz {
        let i = (idx + n) & 3;
        let match0 = mv[0].bits() == bank.mv[c][i][0].bits();
        let match1 = mv[comp_idx].bits() == bank.mv[c][i][comp_idx].bits();
        let ref_match = c < 8 || reference.pair() == bank.reference[i].pair();
        if match0 && match1 && ref_match {
            break;
        }
        n += 1;
    }

    if n < sz {
        let to = if sz == 4 {
            idx.wrapping_sub(1) & 3
        } else {
            sz - 1
        };
        let from = (idx + n) & 3;
        if from != to {
            let mv_bak = bank.mv[c][from];
            let ref_bak = bank.reference[from];
            let cwp_bak = if c >= 6 {
                bank.cwp_idx[c.saturating_sub(6)][from]
            } else {
                0
            };
            let mut n1 = from;
            let mut n2 = (n1 + 1) & 3;
            while n1 != to {
                bank.mv[c][n1] = bank.mv[c][n2];
                if c == 8 {
                    bank.reference[n1] = bank.reference[n2];
                }
                if c >= 6 {
                    bank.cwp_idx[c - 6][n1] = bank.cwp_idx[c - 6][n2];
                }
                n1 = n2;
                n2 = (n2 + 1) & 3;
            }
            bank.mv[c][to] = mv_bak;
            if c == 8 {
                bank.reference[to] = ref_bak;
            }
            if c >= 6 {
                bank.cwp_idx[c - 6][to] = cwp_bak;
            }
        }
        return;
    }

    let tgt = if sz == 4 {
        let t = bank.idx[c] as usize & 3;
        bank.idx[c] = bank.idx[c].wrapping_add(1);
        t
    } else {
        let t = bank.size[c] as usize;
        bank.size[c] += 1;
        t
    };
    bank.mv[c][tgt] = *mv;
    if c == 8 {
        bank.reference[tgt] = reference;
    }
    if ref1 != -1 {
        bank.cwp_idx[c.saturating_sub(6)][tgt] = cwp_idx_val;
    }
}

static SMOOTHEN_IDIV: [u32; 5] = [65536, 32768, 21845, 16384, 13107];

pub(crate) fn smoothen(
    rp_proj: &mut [SnglMvBlock],
    stride: isize,
    col_start8: i32,
    col_end8: i32,
    row_start8: i32,
    row_end8: i32,
    mfmv_sbsz8: i32,
    sbsz8: i32,
    tmvp_sample_step: i32,
    tip_delta: i8,
) {
    let step = tmvp_sample_step;
    let mut mv_line = [Mv::from_bits(0); 32];
    let mut sx = col_start8;
    while sx < col_end8 {
        let xend = imin(col_end8, sx + mfmv_sbsz8);
        let mut first_line = true;
        let mut y = row_start8;
        while y < row_end8 {
            let ystart = y & !(mfmv_sbsz8 - 1);
            let yend = imin(ystart + mfmv_sbsz8, row_end8);
            let pos_base = ((y & (sbsz8 - 1)) as isize) * stride;
            let mut x = sx;
            while x < xend {
                let pos = (pos_base + x as isize) as usize;
                let mut sum_x: i32 = 0;
                let mut sum_y: i32 = 0;
                let mut sum_n: usize = 0;

                macro_rules! add_sample {
                    ($p:expr) => {
                        let mv_y_val = rp_proj[$p].mv.y();
                        if mv_y_val != INVALID_MV {
                            sum_x += rp_proj[$p].mv.x() as i32;
                            sum_y += mv_y_val as i32;
                            sum_n += 1;
                        }
                    };
                }

                add_sample!(pos);
                if x - step >= sx {
                    add_sample!((pos as isize - step as isize) as usize);
                }
                if x + step < xend {
                    add_sample!(pos + step as usize);
                }
                if y - step >= ystart {
                    add_sample!((pos as isize - step as isize * stride) as usize);
                }
                if y + step < yend {
                    add_sample!((pos as isize + step as isize * stride) as usize);
                }

                if !first_line {
                    let prev = (pos as isize - step as isize * stride) as usize;
                    rp_proj[prev].mv = mv_line[(x - sx) as usize];
                    rp_proj[prev].reference = tip_delta as u8;
                }

                if sum_n > 0 {
                    let d = SMOOTHEN_IDIV[sum_n - 1] as i64;
                    mv_line[(x - sx) as usize] = Mv {
                        c: MvXY {
                            y: ((sum_y as i64 * d + 0x8000 - (sum_y < 0) as i64) >> 16) as i32,
                            x: ((sum_x as i64 * d + 0x8000 - (sum_x < 0) as i64) >> 16) as i32,
                        },
                    };
                } else {
                    mv_line[(x - sx) as usize] = Mv {
                        c: MvXY {
                            y: INVALID_MV,
                            x: 0,
                        },
                    };
                }

                x += step;
            }
            first_line = false;
            y += step;
        }
        if !first_line {
            let prev_y = y - step;
            let pos_base = ((prev_y & (sbsz8 - 1)) as isize) * stride;
            let mut x = sx;
            while x < xend {
                let pos = (pos_base + x as isize) as usize;
                rp_proj[pos].mv = mv_line[(x - sx) as usize];
                rp_proj[pos].reference = tip_delta as u8;
                x += step;
            }
        }
        sx += mfmv_sbsz8;
    }
}

pub(crate) fn fill_gap_proj(
    rp_proj: &mut [SnglMvBlock],
    stride: isize,
    col_start8: i32,
    col_end8: i32,
    row_start8: i32,
    row_end8: i32,
    mfmv_sbsz8: i32,
    sbsz8: i32,
) {
    let mut sx = col_start8;
    while sx < col_end8 {
        let xend = imin(col_end8, sx + mfmv_sbsz8);
        let mut y = row_start8;
        while y < row_end8 {
            let ystart = y & !(mfmv_sbsz8 - 1);
            let yend = imin(ystart + mfmv_sbsz8, row_end8);
            let pos_base = ((y & (sbsz8 - 1)) as isize) * stride;
            let mut x = sx;
            while x < xend {
                let pos = (pos_base + x as isize) as usize;
                let (mvy, mvx) = (rp_proj[pos].mv.y(), rp_proj[pos].mv.x());
                if mvy == INVALID_MV {
                    x += 2;
                    continue;
                }
                let (mut sum_y, mut sum_x, mut sum_n) = (mvy, mvx, 1i32);
                let ref_off = rp_proj[pos].reference;

                let have_right = x + 2 < xend;
                if have_right && rp_proj[pos + 2].mv.y() != INVALID_MV {
                    let right_ref = rp_proj[pos + 2].reference;
                    let rmv = mv_projection(
                        rp_proj[pos + 2].mv,
                        ref_off as i32,
                        right_ref as i32,
                        -2047,
                        2047,
                    );
                    let (ry, rx) = (rmv.y(), rmv.x());
                    sum_x += rx;
                    sum_y += ry;
                    rp_proj[pos + 1].mv.c.y = (sum_y + (sum_y > 0) as i32) >> 1;
                    rp_proj[pos + 1].mv.c.x = (sum_x + (sum_x > 0) as i32) >> 1;
                    rp_proj[pos + 1].reference = ref_off;
                    sum_n += 1;
                } else {
                    rp_proj[pos + 1] = rp_proj[pos];
                }

                let have_bottom = y + 2 < yend;
                let bot = (pos as isize + 2 * stride) as usize;
                let mid = (pos as isize + stride) as usize;
                if have_bottom && rp_proj[bot].mv.y() != INVALID_MV {
                    let bot_ref = rp_proj[bot].reference;
                    let bmv =
                        mv_projection(rp_proj[bot].mv, ref_off as i32, bot_ref as i32, -2047, 2047);
                    let (by, bx) = (bmv.y(), bmv.x());
                    sum_x += bx;
                    sum_y += by;
                    let (mx, my) = (mvx + bx, mvy + by);
                    rp_proj[mid].mv.c.y = (my + (my > 0) as i32) >> 1;
                    rp_proj[mid].mv.c.x = (mx + (mx > 0) as i32) >> 1;
                    rp_proj[mid].reference = ref_off;
                    sum_n += 1;
                } else {
                    rp_proj[mid] = rp_proj[pos];
                }

                if have_right && have_bottom {
                    let br = (pos as isize + 2 * (1 + stride)) as usize;
                    if rp_proj[br].mv.y() != INVALID_MV {
                        let br_ref = rp_proj[br].reference;
                        let brmv = mv_projection(
                            rp_proj[br].mv,
                            ref_off as i32,
                            br_ref as i32,
                            -2047,
                            2047,
                        );
                        sum_x += brmv.x();
                        sum_y += brmv.y();
                        sum_n += 1;
                    }
                }
                let diag = (pos as isize + 1 + stride) as usize;
                match sum_n {
                    1 => rp_proj[diag].mv = rp_proj[pos].mv,
                    2 => {
                        rp_proj[diag].mv.c.y = (sum_y + (sum_y > 0) as i32) >> 1;
                        rp_proj[diag].mv.c.x = (sum_x + (sum_x > 0) as i32) >> 1;
                    }
                    3 => {
                        rp_proj[diag].mv.c.y = (sum_y * 85 + 128 - (sum_y < 0) as i32) >> 8;
                        rp_proj[diag].mv.c.x = (sum_x * 85 + 128 - (sum_x < 0) as i32) >> 8;
                    }
                    4 => {
                        rp_proj[diag].mv.c.y = (sum_y + 1 + (sum_y > 0) as i32) >> 2;
                        rp_proj[diag].mv.c.x = (sum_x + 1 + (sum_x > 0) as i32) >> 2;
                    }
                    _ => unreachable!(),
                }
                rp_proj[diag].reference = ref_off;
                x += 2;
            }
            y += 2;
        }
        sx += mfmv_sbsz8;
    }
}

pub(crate) fn fill_gap_traj(
    rp_traj: &mut [Mv],
    stride: isize,
    col_start8: i32,
    col_end8: i32,
    row_start8: i32,
    row_end8: i32,
    mfmv_sbsz8: i32,
    sbsz8: i32,
) {
    let mut sx = col_start8;
    while sx < col_end8 {
        let xend = imin(col_end8, sx + mfmv_sbsz8);
        let mut y = row_start8;
        while y < row_end8 {
            let ystart = y & !(mfmv_sbsz8 - 1);
            let yend = imin(ystart + mfmv_sbsz8, row_end8);
            let pos_base = ((y & (sbsz8 - 1)) as isize) * stride;
            let mut x = sx;
            while x < xend {
                let pos = (pos_base + x as isize) as usize;
                let (mvy, mvx) = (rp_traj[pos].y(), rp_traj[pos].x());
                if mvy == INVALID_MV {
                    x += 2;
                    continue;
                }
                let (mut sum_y, mut sum_x, mut sum_n) = (mvy, mvx, 1i32);

                let have_bottom = y + 2 < yend;
                let bot = (pos as isize + 2 * stride) as usize;
                let mid = (pos as isize + stride) as usize;
                if have_bottom && rp_traj[bot].y() != INVALID_MV {
                    let (by, bx) = (rp_traj[bot].y(), rp_traj[bot].x());
                    sum_x += bx;
                    sum_y += by;
                    rp_traj[mid].c.y = (sum_y + (sum_y > 0) as i32) >> 1;
                    rp_traj[mid].c.x = (sum_x + (sum_x > 0) as i32) >> 1;
                    sum_n += 1;
                } else {
                    rp_traj[mid] = rp_traj[pos];
                }

                let have_right = x + 2 < xend;
                if have_right && rp_traj[pos + 2].y() != INVALID_MV {
                    let (ry, rx) = (rp_traj[pos + 2].y(), rp_traj[pos + 2].x());
                    sum_x += rx;
                    sum_y += ry;
                    let (mx, my) = (mvx + rx, mvy + ry);
                    rp_traj[pos + 1].c.y = (my + (my > 0) as i32) >> 1;
                    rp_traj[pos + 1].c.x = (mx + (mx > 0) as i32) >> 1;
                    sum_n += 1;
                } else {
                    rp_traj[pos + 1] = rp_traj[pos];
                }

                if have_right && have_bottom {
                    let br = (pos as isize + 2 * (1 + stride)) as usize;
                    if rp_traj[br].y() != INVALID_MV {
                        sum_x += rp_traj[br].x();
                        sum_y += rp_traj[br].y();
                        sum_n += 1;
                    }
                }
                let diag = (pos as isize + 1 + stride) as usize;
                match sum_n {
                    1 => rp_traj[diag] = rp_traj[pos],
                    2 => {
                        rp_traj[diag].c.y = (sum_y + (sum_y > 0) as i32) >> 1;
                        rp_traj[diag].c.x = (sum_x + (sum_x > 0) as i32) >> 1;
                    }
                    3 => {
                        rp_traj[diag].c.y = (sum_y * 85 + 128 - (sum_y < 0) as i32) >> 8;
                        rp_traj[diag].c.x = (sum_x * 85 + 128 - (sum_x < 0) as i32) >> 8;
                    }
                    4 => {
                        rp_traj[diag].c.y = (sum_y + 1 + (sum_y > 0) as i32) >> 2;
                        rp_traj[diag].c.x = (sum_x + 1 + (sum_x > 0) as i32) >> 2;
                    }
                    _ => unreachable!(),
                }
                x += 2;
            }
            y += 2;
        }
        sx += mfmv_sbsz8;
    }
}

/// AVM `decide_rmb_unit_update_count`: the superblock is split into 8x8 bank
/// units (8/16/32 px for sb64/sb128/sb256), each granting update hits.
pub(crate) fn bank_update(
    bank: &mut MvBank,
    bs: crate::levels::BlockSize,
    by4: i32,
    bx4: i32,
    sbsz: i32,
) {
    // sbsz is in 4px units (16/32/64): unit size in 4px units = sbsz / 8.
    let bsh = sbsz.trailing_zeros() as i32 - 3;
    let bsz = 1 << bsh;
    let b_dim = &crate::tables::BLOCK_DIMENSIONS[bs as usize];
    if (by4 | bx4) & (sbsz - 1) == 0 {
        let w = imax(1, (b_dim[0] as i32) >> bsh) * imax(1, (b_dim[1] as i32) >> bsh);
        bank.hits[1] = 0;
        bank.avail = imax(w, 4) as u8;
    } else if (by4 | bx4) & (bsz - 1) == 0 {
        let w = imax(1, (b_dim[0] as i32) >> bsh) * imax(1, (b_dim[1] as i32) >> bsh);
        bank.hits[1] = 0;
        bank.avail = (bank.avail as i32 + w) as u8;
    }
}

pub(crate) fn bank_add(
    bank: &mut MvBank,
    bs: BlockSize,
    by4: i32,
    bx4: i32,
    sbsz: i32,
    b: &Av2Block,
) {
    debug_assert!(b.is_intra == 0 || b.intrabc != 0);
    bank_update(bank, bs, by4, bx4, sbsz);
    if bank.hits[0] >= 64 || bank.hits[1] >= 16 || bank.avail == 0 {
        return;
    }
    bank.hits[1] += 1;
    bank.avail -= 1;
    let mv = &b.inter_data().mv;
    let cwp_idx = if b.ref_pair.ref_at(1) == -1 {
        0
    } else {
        b.inter_data().cwp_idx
    };
    mv_bank_add_inner(bank, b.ref_pair, mv, cwp_idx);
}

#[derive(Clone)]
pub(crate) struct MvSearchState {
    pub(crate) dr: [Candidate; 6],
    pub(crate) sngl: [SnglMvBlock; 4],
    pub(crate) drvd_cnt: i32,
    pub(crate) sngl_cnt: i32,
    pub(crate) drvd_iter_cntr: i32,
    pub(crate) sngl_iter_cntr: i32,
    pub(crate) iter_cntr: i32,
    pub(crate) b8x8: isize,
    /// Base of this tile superblock row inside `rp_traj`.
    pub(crate) traj_base: isize,
    /// Current block position (4x4 units, absolute).
    pub(crate) by4: i32,
    pub(crate) bx4: i32,
}

impl Default for MvSearchState {
    fn default() -> Self {
        Self {
            dr: [Candidate::default(); 6],
            sngl: [SnglMvBlock {
                mv: Mv::default(),
                reference: 0,
            }; 4],
            drvd_cnt: 0,
            sngl_cnt: 0,
            drvd_iter_cntr: 0,
            sngl_iter_cntr: 0,
            iter_cntr: 0,
            b8x8: 0,
            traj_base: 0,
            by4: 0,
            bx4: 0,
        }
    }
}

pub(crate) fn add_derived(
    st: &mut MvSearchState,
    mvstack: &mut [Candidate; 6],
    cnt: &mut i32,
    lim: i32,
    comp: bool,
) {
    for n in 0..st.drvd_cnt as usize {
        if *cnt >= 6 {
            break;
        }
        if comp {
            add_candidate_comp(mvstack, cnt, lim, 0, 8, &st.dr[n].mv, &mut st.iter_cntr, 16);
        } else {
            add_candidate_sngl(
                mvstack,
                cnt,
                lim,
                0,
                st.dr[n].mv[0],
                0,
                0,
                &mut st.iter_cntr,
                16,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn add_temporal_candidate(
    rf: &Frame,
    rp_proj: &[SnglMvBlock],
    rp_base: isize,
    rp_traj: &[Vec<Mv>; 7],
    st: &mut MvSearchState,
    mvstack: &mut [Candidate; 6],
    cnt: &mut i32,
    off_8x8: isize,
    reference: RefPair,
    seq_mv_traj: bool,
) -> bool {
    let (ref0, ref1) = (reference.r0(), reference.r1());
    if ref0 as usize >= crate::levels::TIP_FRAME {
        return false;
    }

    // `off3`) is added so negative-row (top SB-boundary) accesses stay in bounds,
    // `rp_traj` already carries its own per-sbrow base (`off2`, == 0 single-thread).
    let off = (rp_base + off_8x8) as usize;
    let traj_off = (st.traj_base + off_8x8) as usize;
    let mv = if seq_mv_traj && rp_traj[ref0 as usize][traj_off].y() != INVALID_MV {
        rp_traj[ref0 as usize][traj_off]
    } else {
        let proj_mv = rp_proj[off].mv;
        if proj_mv.y() == INVALID_MV {
            return false;
        }
        mv_projection(
            proj_mv,
            rf.pocdiff[ref0 as usize] as i32,
            rp_proj[off].reference as i32,
            -0xffff,
            0xffff,
        )
    };

    if ref1 == -1 {
        let weight = 1 + (rf.abspocdiff[ref0 as usize] <= 2) as u16;
        return add_candidate_sngl(mvstack, cnt, 6, weight, mv, 0, 0, &mut st.iter_cntr, 16);
    }

    let mv2 = if seq_mv_traj && rp_traj[ref1 as usize][traj_off].y() != INVALID_MV {
        rp_traj[ref1 as usize][traj_off]
    } else {
        let proj_mv = rp_proj[off].mv;
        if proj_mv.y() == INVALID_MV {
            return false;
        }
        mv_projection(
            proj_mv,
            rf.pocdiff[ref1 as usize] as i32,
            rp_proj[off].reference as i32,
            -0xffff,
            0xffff,
        )
    };

    let cand_mv = [mv, mv2];
    add_candidate_comp(mvstack, cnt, 6, 1, 8, &cand_mv, &mut st.iter_cntr, 16)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn add_spatial_candidate(
    y_off: i32,
    x_off: i32,
    rf: &Frame,
    rp_proj: &[SnglMvBlock],
    rp_base: isize,
    rp_traj: &[Vec<Mv>; 7],
    st: &mut MvSearchState,
    mvstack: &mut [Candidate; 6],
    cnt: &mut i32,
    weight: u16,
    b: &Block,
    mut off_y_8x8: isize,
    mut off_x_8x8: isize,
    reference: RefPair,
    gmv: &[Mv; 2],
    seq_hdr: &crate::headers::SequenceHeader,
    frm_hdr: &crate::headers::FrameHeader,
) {
    use crate::levels::TIP_FRAME;

    if *cnt >= 6 {
        return;
    }
    if b.mv[0].y() == INVALID_MV {
        return;
    }

    if b.reference.ref_at(0) == TIP_FRAME as i8 {
        let b_dim = &crate::tables::BLOCK_DIMENSIONS[b.bs as usize];
        let tip16 = if frm_hdr.tip.frame_mode == 2 {
            !seq_hdr.tip_refine_mv || frm_hdr.tip.subpel_filter != 2
        } else {
            (!seq_hdr.tip_refine_mv && imin(b_dim[0] as i32, b_dim[1] as i32) >= 4)
                || b.bs == crate::levels::BlockSize::Bs256x256 as u8
        };
        // AVM `derive_non_tip_mode_smvp_from_tip`: the projection is sampled
        // at the TIP block's own 8x8 (or 16x16) unit, counted from the block
        // origin rather than the frame grid.
        let t = tip16 as i32;
        let unit = |pos4: i32, o4: i32| -> isize {
            (((pos4 - o4) >> 1) + (((o4 >> 1) >> t) << t) - (pos4 >> 1)) as isize
        };
        off_y_8x8 += unit(st.by4 + y_off, b.oy4 as i32);
        off_x_8x8 += unit(st.bx4 + x_off, b.ox4 as i32);
    }
    // (top SB-boundary) projected-MV accesses land in valid buffer memory,
    let off_8x8 = (rp_base + rf.rp_stride * off_y_8x8 + off_x_8x8) as usize;
    let (ref0, ref1) = (reference.r0(), reference.r1());

    if ref1 == -1 {
        let num = 1 + (ref0 >= 0) as usize;
        for n in 0..num {
            let b_ref_n = b.reference.ref_at(n);
            if b_ref_n == ref0 {
                let cand_mv = if b.mf & 1 != 0 && gmv[0].y() != INVALID_MV {
                    gmv[0]
                } else {
                    b.mv[n]
                };
                add_candidate_sngl(
                    mvstack,
                    cnt,
                    6,
                    weight,
                    cand_mv,
                    y_off as i8,
                    x_off as i8,
                    &mut st.iter_cntr,
                    16,
                );
            } else if b.reference.ref_at(0) == TIP_FRAME as i8 && rf.tip.reference.ref_at(n) == ref0
            {
                let mut tmv = rp_proj[off_8x8].mv;
                if tmv.y() == INVALID_MV {
                    tmv = Mv::default();
                }
                let tipmv = scale_mv(tmv, rf.tip.sf[n]);
                let cand_mv = Mv {
                    c: MvXY {
                        y: iclip(tipmv.y() + b.mv[0].y(), -0xffff, 0xffff),
                        x: iclip(tipmv.x() + b.mv[0].x(), -0xffff, 0xffff),
                    },
                };
                add_candidate_sngl(
                    mvstack,
                    cnt,
                    6,
                    weight,
                    cand_mv,
                    y_off as i8,
                    x_off as i8,
                    &mut st.iter_cntr,
                    16,
                );
            } else if ref0 == TIP_FRAME as i8 && b.reference.pair() == rf.tip.reference.pair() {
                let in_delta = Mv {
                    c: MvXY {
                        y: b.mv[0].y() - b.mv[1].y(),
                        x: b.mv[0].x() - b.mv[1].x(),
                    },
                };
                let out_delta = scale_mv(in_delta, rf.tip.sf[0]);
                let cand_mv = Mv {
                    c: MvXY {
                        y: iclip(b.mv[0].y() - out_delta.y(), -0xffff, 0xffff),
                        x: iclip(b.mv[0].x() - out_delta.x(), -0xffff, 0xffff),
                    },
                };
                add_candidate_sngl(
                    &mut st.dr,
                    &mut st.drvd_cnt,
                    4,
                    weight,
                    cand_mv,
                    0,
                    0,
                    &mut st.drvd_iter_cntr,
                    2,
                );
                break;
            } else if seq_hdr.mv_traj
                && frm_hdr.use_ref_frame_mvs != 0
                && (ref0 as usize) < TIP_FRAME
                && (b.reference.ref_at(0) == TIP_FRAME as i8
                    || (b.reference.ref_at(n) as usize) < TIP_FRAME)
                && rp_traj[ref0 as usize].len() > st.b8x8 as usize
                && rp_traj[ref0 as usize][st.b8x8 as usize].y() != INVALID_MV
                && {
                    // condition (refmvs.c:260-262); when it fails the whole
                    // mvtj arm is skipped so the lnr-spc arm below is reached.
                    let src_ref = if b.reference.ref_at(0) == TIP_FRAME as i8 {
                        (rf.tip.reference.ref_at(n)) as usize
                    } else {
                        (b.reference.ref_at(n)) as usize
                    };
                    src_ref < rp_traj.len()
                        && rp_traj[src_ref].len() > st.b8x8 as usize
                        && rp_traj[src_ref][st.b8x8 as usize].y() != INVALID_MV
                }
            {
                let (a_mv, b_mv);
                if b.reference.ref_at(0) == TIP_FRAME as i8 {
                    a_mv = rp_traj[rf.tip.reference.ref_at(n) as usize][st.b8x8 as usize];
                    let mut tmv = rp_proj[off_8x8].mv;
                    if tmv.y() == INVALID_MV {
                        tmv = Mv::default();
                    }
                    let tipmv = scale_mv(tmv, rf.tip.sf[n]);
                    b_mv = Mv {
                        c: MvXY {
                            y: iclip(tipmv.y() + b.mv[0].y(), -0xffff, 0xffff),
                            x: iclip(tipmv.x() + b.mv[0].x(), -0xffff, 0xffff),
                        },
                    };
                } else {
                    a_mv = rp_traj[b.reference.ref_at(n) as usize][st.b8x8 as usize];
                    b_mv = b.mv[n];
                }
                let c_mv = rp_traj[ref0 as usize][st.b8x8 as usize];
                let cand_mv = Mv {
                    c: MvXY {
                        y: iclip(b_mv.y() + c_mv.y() - a_mv.y(), -0xffff, 0xffff),
                        x: iclip(b_mv.x() + c_mv.x() - a_mv.x(), -0xffff, 0xffff),
                    },
                };
                add_candidate_sngl(
                    &mut st.dr,
                    &mut st.drvd_cnt,
                    4,
                    weight,
                    cand_mv,
                    0,
                    0,
                    &mut st.drvd_iter_cntr,
                    2,
                );
            } else if (ref0 as usize) < TIP_FRAME && b.reference.ref_at(0) >= 0 {
                let src_ref = if b.reference.ref_at(0) == TIP_FRAME as i8 {
                    (rf.tip.reference.ref_at(n)) as usize
                } else {
                    (b.reference.ref_at(n)) as usize
                };
                // Both strictly past or both strictly future; refs at the current
                // POC are neither (AVM add_ref_mv_candidate).
                if rf.ref_sign[ref0 as usize] == rf.ref_sign[src_ref]
                    && rf.pocdiff[ref0 as usize] != 0
                    && rf.pocdiff[src_ref] != 0
                {
                    let (cand_mv_in, den) = if b.reference.ref_at(0) == TIP_FRAME as i8 {
                        let mut tmv = rp_proj[off_8x8].mv;
                        if tmv.y() == INVALID_MV {
                            tmv = Mv::default();
                        }
                        let tipmv = scale_mv(tmv, rf.tip.sf[n]);
                        (
                            Mv {
                                c: MvXY {
                                    y: iclip(tipmv.y() + b.mv[0].y(), -0xffff, 0xffff),
                                    x: iclip(tipmv.x() + b.mv[0].x(), -0xffff, 0xffff),
                                },
                            },
                            rf.abspocdiff[rf.tip.reference.ref_at(n) as usize],
                        )
                    } else {
                        (b.mv[n], rf.abspocdiff[b.reference.ref_at(n) as usize])
                    };
                    let cand_mv = mv_projection(
                        cand_mv_in,
                        rf.abspocdiff[ref0 as usize] as i32,
                        den as i32,
                        -0xffff,
                        0xffff,
                    );
                    add_candidate_sngl(
                        &mut st.dr,
                        &mut st.drvd_cnt,
                        4,
                        weight,
                        cand_mv,
                        0,
                        0,
                        &mut st.drvd_iter_cntr,
                        2,
                    );
                }
            }
            if b.reference.ref_at(1) < 0 && b.reference.ref_at(0) != TIP_FRAME as i8 {
                break;
            }
        }
    } else if b.reference.ref_at(0) == TIP_FRAME as i8
        && reference.pair() == rf.tip.reference.pair()
    {
        let mut tmv = rp_proj[off_8x8].mv;
        if tmv.y() == INVALID_MV {
            tmv = Mv::default();
        }
        let tip0mv = scale_mv(tmv, rf.tip.sf[0]);
        let tip1mv = scale_mv(tmv, rf.tip.sf[1]);
        let cand_mv = [
            Mv {
                c: MvXY {
                    y: iclip(tip0mv.y() + b.mv[0].y(), -0xffff, 0xffff),
                    x: iclip(tip0mv.x() + b.mv[0].x(), -0xffff, 0xffff),
                },
            },
            Mv {
                c: MvXY {
                    y: iclip(tip1mv.y() + b.mv[0].y(), -0xffff, 0xffff),
                    x: iclip(tip1mv.x() + b.mv[0].x(), -0xffff, 0xffff),
                },
            },
        ];
        add_candidate_comp(mvstack, cnt, 6, weight, 8, &cand_mv, &mut st.iter_cntr, 16);
    } else if b.reference.pair() == reference.pair() {
        let cand_mv = [
            if b.mf & 1 != 0 && gmv[0].y() != INVALID_MV {
                gmv[0]
            } else {
                b.mv[0]
            },
            if b.mf & 1 != 0 && gmv[1].y() != INVALID_MV {
                gmv[1]
            } else {
                b.mv[1]
            },
        ];
        add_candidate_comp(
            mvstack,
            cnt,
            6,
            weight,
            b.mf >> 2,
            &cand_mv,
            &mut st.iter_cntr,
            16,
        );
    } else {
        if seq_hdr.mv_traj
            && frm_hdr.use_ref_frame_mvs != 0
            && b.reference.ref_at(0) != TIP_FRAME as i8
            && ref0 != ref1
            && rp_traj[ref0 as usize].len() > st.b8x8 as usize
            && rp_traj[ref1 as usize].len() > st.b8x8 as usize
            && rp_traj[ref0 as usize][st.b8x8 as usize].y() != INVALID_MV
            && rp_traj[ref1 as usize][st.b8x8 as usize].y() != INVALID_MV
        {
            let b1_mv = rp_traj[ref0 as usize][st.b8x8 as usize];
            let b2_mv = rp_traj[ref1 as usize][st.b8x8 as usize];
            for n in 0..2 {
                if b.reference.ref_at(n) < 0 {
                    break;
                }
                let br = (b.reference.ref_at(n)) as usize;
                if rp_traj[br].len() <= st.b8x8 as usize {
                    continue;
                }
                let a_mv = rp_traj[br][st.b8x8 as usize];
                if a_mv.y() == INVALID_MV {
                    continue;
                }
                let cand_mv = [
                    Mv {
                        c: MvXY {
                            y: iclip(b.mv[n].y() + b1_mv.y() - a_mv.y(), -0xffff, 0xffff),
                            x: iclip(b.mv[n].x() + b1_mv.x() - a_mv.x(), -0xffff, 0xffff),
                        },
                    },
                    Mv {
                        c: MvXY {
                            y: iclip(b.mv[n].y() + b2_mv.y() - a_mv.y(), -0xffff, 0xffff),
                            x: iclip(b.mv[n].x() + b2_mv.x() - a_mv.x(), -0xffff, 0xffff),
                        },
                    },
                ];
                add_candidate_comp(
                    &mut st.dr,
                    &mut st.drvd_cnt,
                    4,
                    weight,
                    8,
                    &cand_mv,
                    &mut st.drvd_iter_cntr,
                    2,
                );
            }
        }

        let mut ns = 1i32;
        if ref0 == b.reference.ref_at(0) || ref0 == b.reference.ref_at(1) {
            ns = 0;
        } else if ref1 != b.reference.ref_at(0) && ref1 != b.reference.ref_at(1) {
            return;
        }
        let nc = (reference.ref_at(ns as usize) != b.reference.ref_at(0)) as usize;
        let mut oidx = 0;
        while oidx < st.sngl_cnt as usize {
            if reference.ref_at(1 - ns as usize) == st.sngl[oidx].reference as i8 {
                break;
            }
            oidx += 1;
        }
        if oidx < st.sngl_cnt as usize {
            let mut cand_mv = [Mv::default(); 2];
            cand_mv[ns as usize] = b.mv[nc];
            cand_mv[1 - ns as usize] = st.sngl[oidx].mv;
            add_candidate_comp(
                &mut st.dr,
                &mut st.drvd_cnt,
                4,
                weight,
                8,
                &cand_mv,
                &mut st.drvd_iter_cntr,
                2,
            );
        }
        let cand_mv = if b.mf & 1 != 0 && gmv[nc].y() != INVALID_MV {
            gmv[ns as usize]
        } else {
            b.mv[nc]
        };
        add_candidate_c2s(
            &mut st.sngl,
            &mut st.sngl_cnt,
            4,
            (b.reference.ref_at(nc)) as u8,
            cand_mv,
            &mut st.sngl_iter_cntr,
            2,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn refmvs_find(
    rt: &Tile,
    rf: &Frame,
    rp_proj: &[SnglMvBlock],
    rp_base: isize,
    rp_traj: &[Vec<Mv>; 7],
    mvstack: &mut [Candidate; 6],
    mut warp: Option<&mut [[i32; 7]]>,
    cnt: &mut i32,
    warp_cnt: &mut i32,
    reference: RefPair,
    bs: u8,
    skip_mode: bool,
    by4: i32,
    bx4: i32,
    seq_hdr: &crate::headers::SequenceHeader,
    frm_hdr: &crate::headers::FrameHeader,
) {
    use crate::env::get_gmv_2d;
    use crate::levels::TIP_FRAME;
    use crate::tables::BLOCK_DIMENSIONS;

    let b_dim = &BLOCK_DIMENSIONS[bs as usize];
    let bw4 = b_dim[0] as i32;
    let bh4 = b_dim[1] as i32;
    let w4 = imin(bw4, rt.tile_col.end - bx4);
    let h4 = imin(bh4, rt.tile_row.end - by4);
    let (ref0, ref1) = (reference.r0(), reference.r1());
    let comp = ref1 >= 0;

    *cnt = 0;
    if warp.is_some() {
        *warp_cnt = 0;
    }

    macro_rules! add_matrix {
        ($b:expr) => {
            if let Some(ref mut w) = warp {
                if $b.mf & 2 != 0
                    && $b.reference.ref_at(0) == ref0
                    && $b.warp_type != WarpedMotionType::Invalid as i8
                {
                    let wc = *warp_cnt as usize;
                    w[wc][..6].copy_from_slice(&$b.m);
                    w[wc][6] = $b.warp_type as i32;
                    *warp_cnt += 1;
                }
            }
        };
        ($b:expr, limited) => {
            if let Some(ref mut w) = warp {
                if *warp_cnt < 4
                    && $b.mf & 2 != 0
                    && $b.reference.ref_at(0) == ref0
                    && $b.warp_type != WarpedMotionType::Invalid as i8
                {
                    let wc = *warp_cnt as usize;
                    w[wc][..6].copy_from_slice(&$b.m);
                    w[wc][6] = $b.warp_type as i32;
                    *warp_cnt += 1;
                }
            }
        };
        ($b:expr, limited_no_type) => {
            if let Some(ref mut w) = warp {
                if *warp_cnt < 4 && $b.mf & 2 != 0 && $b.reference.ref_at(0) == ref0 {
                    let wc = *warp_cnt as usize;
                    w[wc][..6].copy_from_slice(&$b.m);
                    w[wc][6] = $b.warp_type as i32;
                    *warp_cnt += 1;
                }
            }
        };
    }

    let gmv0 = if (ref0 as usize) >= TIP_FRAME {
        Mv {
            c: MvXY { y: 0, x: 0 },
        }
    } else {
        Mv {
            c: get_gmv_2d(
                &frm_hdr.gmv.m[ref0 as usize],
                bx4,
                by4,
                bw4,
                bh4,
                rf.iw4,
                rf.ih4,
                frm_hdr,
            ),
        }
    };
    let gmv1 = if comp {
        Mv {
            c: get_gmv_2d(
                &frm_hdr.gmv.m[ref1 as usize],
                bx4,
                by4,
                bw4,
                bh4,
                rf.iw4,
                rf.ih4,
                frm_hdr,
            ),
        }
    } else {
        Mv {
            c: MvXY { y: 0, x: 0 },
        }
    };
    let gmv = [gmv0, gmv1];

    let minx = -(bx4 + bw4 + 4) * 32;
    let miny = -(by4 + bh4 + 4) * 32;
    let maxx = (rf.iw4 - bx4 + 4) * 32;
    let maxy = (rf.ih4 - by4 + 4) * 32;
    let is_sb_boundary = (by4 & (rf.sbsz - 1)) == 0;
    let have_left = bx4 > rt.tile_col.start;
    let bml: Option<&Block> = if have_left && bh4 == h4 {
        Some(&rt.r[((by4 + bh4 - 1) & 63) as usize * 128 + ((bx4 - 1) & 127) as usize])
    } else {
        None
    };
    let have_top = by4 > rt.tile_row.start;
    let (x_off, abw4): (i32, i32);
    let mut tl: Option<&Block> = None;
    let mut lmt: Option<&Block> = None;
    let mut rmt: Option<&Block> = None;
    let mut tr: Option<&Block> = None;
    if have_top {
        if is_sb_boundary {
            let xo = bx4 & 1;
            let aw = (bw4 + 1) & !1;
            x_off = xo;
            abw4 = aw;
            if bx4 - xo - 2 >= rt.tile_col.start {
                tl = Some(if bx4 & (rf.sbsz - 2) != 0 {
                    &rt.ra[rt.ra_off + (bx4 >> 1) as usize - 1]
                } else {
                    &rt.ra_tl
                });
            }
            if bw4 > 2 {
                lmt = Some(&rt.ra[rt.ra_off + (bx4 >> 1) as usize]);
            }
            if bx4 - xo + aw - 2 < rt.tile_col.end {
                rmt = Some(&rt.ra[rt.ra_off + (bx4 >> 1) as usize + (aw >> 1) as usize - 1]);
            }
            if bx4 - xo + aw < rt.tile_col.end && bw4 <= 16 {
                tr = Some(&rt.ra[rt.ra_off + (bx4 >> 1) as usize + (aw >> 1) as usize]);
            }
        } else {
            x_off = 0;
            abw4 = bw4;
            if have_left {
                tl = Some(&rt.r[((by4 - 1) & 63) as usize * 128 + ((bx4 - 1) & 127) as usize]);
            }
            if bw4 > 1 {
                lmt = Some(&rt.r[((by4 - 1) & 63) as usize * 128 + (bx4 & 127) as usize]);
            }
            if bw4 == w4 {
                rmt =
                    Some(&rt.r[((by4 - 1) & 63) as usize * 128 + ((bx4 + bw4 - 1) & 127) as usize]);
            }
            if (bx4 + bw4) & (rf.sbsz - 1) != 0 && bx4 + bw4 < rt.tile_col.end && bw4 <= 16 {
                let candidate =
                    &rt.r[((by4 - 1) & 63) as usize * 128 + ((bx4 + bw4) & 127) as usize];
                if candidate.mv[0].y() != INVALID_MV {
                    tr = Some(candidate);
                }
            }
        }
    } else {
        x_off = 0;
        abw4 = bw4;
    }

    // warp from corners
    if warp.is_some() {
        if let Some(bml_b) = bml {
            let bl_ref_cond = {
                let bl_ref_idx = (bml_b.reference.ref_at(0) != ref0) as usize;
                bl_ref_idx == 0 || (bml_b.reference.ref_at(1) == ref0 && bml_b.mf & 2 == 0)
            };
            if bl_ref_cond {
                let bl_ref_idx = (bml_b.reference.ref_at(0) != ref0) as usize;
                let bl_mv = if bml_b.mf & 2 == 0 {
                    bml_b.mv[bl_ref_idx]
                } else {
                    get_warpmv_proj(
                        bml_b.warp_type,
                        &bml_b.m,
                        bx4 * 4,
                        (by4 + bh4) * 4,
                        minx,
                        maxx,
                        miny,
                        maxy,
                    )
                };
                if let Some(tl_b) = tl {
                    if let Some(rmt_b) = rmt {
                        let tl_ref_idx = (tl_b.reference.ref_at(0) != ref0) as usize;
                        let tr_ref_idx = (rmt_b.reference.ref_at(0) != ref0) as usize;
                        let cond_tl = tl_ref_idx == 0
                            || (tl_b.reference.ref_at(1) == ref0 && tl_b.mf & 2 == 0);
                        let cond_tr = tr_ref_idx == 0
                            || (rmt_b.reference.ref_at(1) == ref0 && rmt_b.mf & 2 == 0);
                        if cond_tl && cond_tr {
                            let tl_mv = if tl_b.mf & 2 == 0 {
                                tl_b.mv[tl_ref_idx]
                            } else {
                                get_warpmv_proj(
                                    tl_b.warp_type,
                                    &tl_b.m,
                                    bx4 * 4,
                                    by4 * 4,
                                    minx,
                                    maxx,
                                    miny,
                                    maxy,
                                )
                            };
                            let tr_mv = if rmt_b.mf & 2 == 0 {
                                rmt_b.mv[tr_ref_idx]
                            } else {
                                get_warpmv_proj(
                                    rmt_b.warp_type,
                                    &rmt_b.m,
                                    (bx4 + bw4) * 4,
                                    by4 * 4,
                                    minx,
                                    maxx,
                                    miny,
                                    maxy,
                                )
                            };
                            let mut mat = [0i32; 7];
                            if model_from_corners(
                                &mut mat,
                                tl_mv,
                                tr_mv,
                                bl_mv,
                                bx4 * 4,
                                by4 * 4,
                                b_dim,
                            ) {
                                if let Some(ref mut w) = warp {
                                    w[*warp_cnt as usize] = mat;
                                    *warp_cnt += 1;
                                }
                            }
                        }
                    } // end if let Some(rmt_b)
                } // end if let Some(tl_b)
                if *warp_cnt == 0 {
                    if let Some(lmt_b) = lmt {
                        if let Some(tr_b) = tr {
                            let tl_ref_idx = (lmt_b.reference.ref_at(0) != ref0) as usize;
                            let tr_ref_idx = (tr_b.reference.ref_at(0) != ref0) as usize;
                            let cond_tl = tl_ref_idx == 0
                                || (lmt_b.reference.ref_at(1) == ref0 && lmt_b.mf & 2 == 0);
                            let cond_tr = tr_ref_idx == 0
                                || (tr_b.reference.ref_at(1) == ref0 && tr_b.mf & 2 == 0);
                            if cond_tl && cond_tr {
                                let tl_mv = if lmt_b.mf & 2 == 0 {
                                    lmt_b.mv[tl_ref_idx]
                                } else {
                                    get_warpmv_proj(
                                        lmt_b.warp_type,
                                        &lmt_b.m,
                                        bx4 * 4,
                                        by4 * 4,
                                        minx,
                                        maxx,
                                        miny,
                                        maxy,
                                    )
                                };
                                let tr_mv = if tr_b.mf & 2 == 0 {
                                    tr_b.mv[tr_ref_idx]
                                } else {
                                    get_warpmv_proj(
                                        tr_b.warp_type,
                                        &tr_b.m,
                                        (bx4 + bw4) * 4,
                                        by4 * 4,
                                        minx,
                                        maxx,
                                        miny,
                                        maxy,
                                    )
                                };
                                let mut mat = [0i32; 7];
                                if model_from_corners(
                                    &mut mat,
                                    tl_mv,
                                    tr_mv,
                                    bl_mv,
                                    bx4 * 4,
                                    by4 * 4,
                                    b_dim,
                                ) {
                                    if let Some(ref mut w) = warp {
                                        w[*warp_cnt as usize] = mat;
                                        *warp_cnt += 1;
                                    }
                                }
                            }
                        } // end if let Some(tr_b)
                    } // end if let Some(lmt_b)
                } // end if *warp_cnt == 0
            } // end if bl_ref_cond
        } // end if let Some(bml_b)
    } // end if warp.is_some()

    let stride = rf.rp_stride;
    let tms_8x8y = ((by4 & (rf.sbsz - 1)) >> 1) as isize;
    let lms_8x8x = (bx4 >> 1) as isize;
    let mut st = MvSearchState {
        b8x8: rt.rp_traj_off as isize + lms_8x8x + tms_8x8y * stride,
        traj_base: rt.rp_traj_off as isize,
        by4,
        bx4,
        ..Default::default()
    };

    let bms_8x8y = (((by4 + bh4 - 1) & (rf.sbsz - 1)) >> 1) as isize;
    let left_8x8x = ((bx4 - 1) >> 1) as isize;

    // AVM `assign_tmvp_high_priority`: without future references, a
    // single-reference block within two frames of its reference takes the
    // temporal candidate before the adjacent spatial ones. It keys off the
    // frame header flag, even when nothing was projected (e.g. the only
    // reference is a key frame).
    let tmvp_first = frm_hdr.use_ref_frame_mvs != 0
        && seq_hdr.drl_reorder != 2
        && frm_hdr.has_bothside_refs == 0
        && ref1 == -1
        && ref0 >= 0
        && (ref0 as usize) < crate::levels::TIP_FRAME
        && rf.abspocdiff[ref0 as usize] <= 2;
    macro_rules! temporal {
        () => {
            if rf.use_ref_frame_mvs != 0 && (ref0 != ref1 || skip_mode) && *cnt < 6 {
                let bw8 = imin(bw4 >> 1, 8);
                let bh8 = imin(bh4 >> 1, 8);
                let step_h = if bw4 >= 16 { 2 } else { 1 };
                let step_v = if bh4 >= 16 { 2 } else { 1 };
                let tx_off = 2 * bw8 - 2 * step_h;
                let ty_off = 2 * bh8 - 2 * step_v;
                let first = (tx_off as u32) < w4 as u32
                    && (ty_off as u32) < h4 as u32
                    && add_temporal_candidate(
                        rf,
                        rp_proj,
                        rp_base,
                        rp_traj,
                        &mut st,
                        mvstack,
                        cnt,
                        ((((by4 + ty_off) & (rf.sbsz - 1)) >> 1) as isize) * stride
                            + ((bx4 + tx_off) >> 1) as isize,
                        reference,
                        seq_hdr.mv_traj,
                    );
                if !first && (bw4 > 4 || bh4 > 4) {
                    add_temporal_candidate(
                        rf,
                        rp_proj,
                        rp_base,
                        rp_traj,
                        &mut st,
                        mvstack,
                        cnt,
                        ((((by4 + bh8) & (rf.sbsz - 1)) >> 1) as isize) * stride
                            + ((bx4 + bw8) >> 1) as isize,
                        reference,
                        seq_hdr.mv_traj,
                    );
                }
            }
        };
    }
    if tmvp_first {
        temporal!();
    }

    // bottom-most left
    if let Some(bml_b) = bml {
        add_matrix!(bml_b);
        add_spatial_candidate(
            bh4 - 1,
            -1,
            rf,
            rp_proj,
            rp_base,
            rp_traj,
            &mut st,
            mvstack,
            cnt,
            1,
            bml_b,
            bms_8x8y,
            left_8x8x,
            reference,
            &gmv,
            seq_hdr,
            frm_hdr,
        );
    }

    // right-most top
    let top_8x8y: isize = if by4 & (rf.sbsz - 1) != 0 {
        (((by4 - 1) & (rf.sbsz - 1)) >> 1) as isize
    } else {
        -1
    };
    if let Some(rmt_b) = rmt {
        add_matrix!(rmt_b);
        let xpos = abw4 - (1 << is_sb_boundary as i32) - x_off;
        add_spatial_candidate(
            -1,
            xpos,
            rf,
            rp_proj,
            rp_base,
            rp_traj,
            &mut st,
            mvstack,
            cnt,
            (xpos >= 0) as u16,
            rmt_b,
            top_8x8y,
            ((bx4 + xpos) >> 1) as isize,
            reference,
            &gmv,
            seq_hdr,
            frm_hdr,
        );
    }

    // top-most left
    let tml: Option<&Block> = if have_left && bh4 > 1 {
        Some(&rt.r[(by4 & 63) as usize * 128 + ((bx4 - 1) & 127) as usize])
    } else {
        None
    };
    if let Some(tml_b) = tml {
        add_matrix!(tml_b);
        add_spatial_candidate(
            0, -1, rf, rp_proj, rp_base, rp_traj, &mut st, mvstack, cnt, 1, tml_b, tms_8x8y,
            left_8x8x, reference, &gmv, seq_hdr, frm_hdr,
        );
    }

    // left-most top
    if let Some(lmt_b) = lmt {
        add_matrix!(lmt_b, limited);
        let xpos = -x_off;
        add_spatial_candidate(
            -1,
            xpos,
            rf,
            rp_proj,
            rp_base,
            rp_traj,
            &mut st,
            mvstack,
            cnt,
            (!is_sb_boundary || x_off == 0) as u16,
            lmt_b,
            top_8x8y,
            ((bx4 + xpos) >> 1) as isize,
            reference,
            &gmv,
            seq_hdr,
            frm_hdr,
        );
    }

    // bottom-left
    if have_left && bh4 <= 16 && (by4 + bh4) & (rf.sbsz - 1) != 0 && by4 + bh4 < rt.tile_row.end {
        let bl = &rt.r[((by4 + bh4) & 63) as usize * 128 + ((bx4 - 1) & 127) as usize];
        add_matrix!(bl, limited);
        add_spatial_candidate(
            bh4,
            -1,
            rf,
            rp_proj,
            rp_base,
            rp_traj,
            &mut st,
            mvstack,
            cnt,
            1,
            bl,
            (((by4 + bh4) & (rf.sbsz - 1)) >> 1) as isize,
            left_8x8x,
            reference,
            &gmv,
            seq_hdr,
            frm_hdr,
        );
    }

    // top-right
    if let Some(tr_b) = tr {
        add_matrix!(tr_b, limited);
        let xpos = abw4 - x_off;
        add_spatial_candidate(
            -1,
            xpos,
            rf,
            rp_proj,
            rp_base,
            rp_traj,
            &mut st,
            mvstack,
            cnt,
            1,
            tr_b,
            top_8x8y,
            ((bx4 + xpos) >> 1) as isize,
            reference,
            &gmv,
            seq_hdr,
            frm_hdr,
        );
    }

    // temporal MV projection (here unless AVM gives it high priority)
    if !tmvp_first {
        temporal!();
    }

    // top-left
    if let Some(tl_b) = tl {
        add_matrix!(tl_b, limited);
        let xpos = -(1 << is_sb_boundary as i32) - x_off;
        add_spatial_candidate(
            -1,
            xpos,
            rf,
            rp_proj,
            rp_base,
            rp_traj,
            &mut st,
            mvstack,
            cnt,
            0,
            tl_b,
            top_8x8y,
            ((bx4 + xpos) >> 1) as isize,
            reference,
            &gmv,
            seq_hdr,
            frm_hdr,
        );
    }

    let nearest_refmv_count = *cnt;

    // extended left spatial candidates
    if have_left {
        let adj = 3 - (bx4 & (bw4 == 1) as i32);
        if bx4 - adj >= rt.tile_col.start {
            if bh4 == h4 {
                let pos = ((by4 + bh4 - 1) & 63) as usize * 128 + ((bx4 - adj) & 127) as usize;
                let ext_bml = &rt.r[pos];
                if let Some(bml_b) = bml {
                    if BLOCK_DIMENSIONS[ext_bml.bs as usize][0] < adj as u8
                        || ext_bml.bs != bml_b.bs
                    {
                        add_matrix!(ext_bml, limited_no_type);
                        add_spatial_candidate(
                            bh4 - 1,
                            -adj,
                            rf,
                            rp_proj,
                            rp_base,
                            rp_traj,
                            &mut st,
                            mvstack,
                            cnt,
                            0,
                            ext_bml,
                            bms_8x8y,
                            ((bx4 - adj) >> 1) as isize,
                            reference,
                            &gmv,
                            seq_hdr,
                            frm_hdr,
                        );
                    }
                } // end if let Some(bml_b)
            }
            if bh4 > 1 {
                let pos = (by4 & 63) as usize * 128 + ((bx4 - adj) & 127) as usize;
                let ext_tml = &rt.r[pos];
                if let Some(tml_b) = tml {
                    if BLOCK_DIMENSIONS[ext_tml.bs as usize][0] < adj as u8
                        || ext_tml.bs != tml_b.bs
                    {
                        add_matrix!(ext_tml, limited_no_type);
                        add_spatial_candidate(
                            0,
                            -adj,
                            rf,
                            rp_proj,
                            rp_base,
                            rp_traj,
                            &mut st,
                            mvstack,
                            cnt,
                            0,
                            ext_tml,
                            tms_8x8y,
                            ((bx4 - adj) >> 1) as isize,
                            reference,
                            &gmv,
                            seq_hdr,
                            frm_hdr,
                        );
                    }
                } // end if let Some(tml_b)
            }
        }
    }

    // sort by weight (refmvs.c:869-872): mode 2 = always (count >= 2),
    // mode 1 = constraint (count >= 4, and not with a high-priority TMVP).
    if (seq_hdr.drl_reorder == 2 && nearest_refmv_count >= 2)
        || (seq_hdr.drl_reorder == 1 && !tmvp_first && nearest_refmv_count >= 4)
    {
        let mut maxwidx = 0;
        let mut maxw = mvstack[0].weight;
        for n in 1..nearest_refmv_count as usize {
            if mvstack[n].weight > maxw {
                maxw = mvstack[n].weight;
                maxwidx = n;
            }
        }
        if maxwidx != 0 {
            mvstack.swap(0, maxwidx);
        }
    }

    // derived + refmv bank
    let lim = 1 + if ref0 >= 0 {
        frm_hdr.max_drl_bits
    } else {
        frm_hdr.max_bvp_drl_bits
    } as i32;
    if ref1 != -1 && *cnt < lim {
        add_derived(&mut st, mvstack, cnt, lim, true);
    }
    if seq_hdr.refmv_bank {
        let c = if ref1 == -1 {
            if (ref0 as u32) <= 5 { ref0 as usize } else { 8 }
        } else {
            if ref0 == 0 && ref1 < 2 {
                6 + ref1 as usize
            } else {
                8
            }
        };
        let sz = rt.bank.size[c] as usize;
        let idx = rt.bank.idx[c] as usize;
        // `start` is only used inside the `0..sz` loop (skipped when sz==0); use
        // wrapping arithmetic to mirror the C unsigned wraparound when sz==idx==0.
        let start = (sz + idx).wrapping_sub(1);
        let comp_idx = if comp { 1 } else { 0 };
        'bank: for n in 0..sz {
            if *cnt >= lim {
                break;
            }
            let bank_idx = (start - n) & 3;
            if c == 8 && rt.bank.reference[bank_idx].pair() != reference.pair() {
                continue;
            }
            let mv = &rt.bank.mv[c][bank_idx];
            let last = *cnt as usize;
            if st.iter_cntr < 16 {
                for m in 0..last {
                    if mvstack[m].mv[0].bits() == mv[0].bits()
                        && mvstack[m].mv[comp_idx].bits() == mv[comp_idx].bits()
                    {
                        st.iter_cntr += m as i32 + 1;
                        continue 'bank;
                    }
                }
                st.iter_cntr += last as i32;
            }
            let mut oob = false;
            for i in 0..=comp_idx {
                let rx = bx4 * 4 + apply_sign(mv[i].x().abs() >> 3, mv[i].x());
                let ry = by4 * 4 + apply_sign(mv[i].y().abs() >> 3, mv[i].y());
                if rx <= -bw4 * 4 || ry <= -bh4 * 4 || rx >= rf.iw8 * 8 || ry >= rf.ih8 * 8 {
                    oob = true;
                    break;
                }
            }
            if oob {
                continue;
            }
            mvstack[last].mv = *mv;
            mvstack[last].weight = 0;
            if ref1 >= 0 {
                mvstack[last].cwp_idx = rt.bank.cwp_idx[c.saturating_sub(6)][bank_idx];
            }
            mvstack[last].y_off = 0;
            mvstack[last].x_off = 0;
            *cnt = last as i32 + 1;
        }
    }
    if ref1 == -1 && *cnt < lim {
        add_derived(&mut st, mvstack, cnt, lim, false);
    }

    // clamp MVs
    for n in 0..*cnt as usize {
        let mv0 = mvstack[n].mv[0];
        mvstack[n].mv[0] = Mv::from_xy(iclip(mv0.y(), miny, maxy), iclip(mv0.x(), minx, maxx));
        if ref1 >= 0 {
            let mv1 = mvstack[n].mv[1];
            mvstack[n].mv[1] = Mv::from_xy(iclip(mv1.y(), miny, maxy), iclip(mv1.x(), minx, maxx));
        }
    }

    // GMV candidate
    if *cnt < 6 && ref0 >= 0 {
        let last = *cnt as usize;
        let comp_idx = if comp { 1 } else { 0 };
        let mut found = false;
        if st.iter_cntr < 16 {
            for n in 0..last {
                if mvstack[n].mv[0].bits() == gmv[0].bits()
                    && mvstack[n].mv[comp_idx].bits() == gmv[comp_idx].bits()
                {
                    st.iter_cntr += n as i32 + 1;
                    found = true;
                    break;
                }
            }
            if !found {
                st.iter_cntr += last as i32;
            }
        }
        if !found {
            mvstack[last].mv = gmv;
            mvstack[last].weight = 0;
            mvstack[last].cwp_idx = 8;
            mvstack[last].y_off = 0;
            mvstack[last].x_off = 0;
            *cnt = last as i32 + 1;
        }

        // extended MV candidates for large blocks
        if imin(bw4, bh4) > 8 && *cnt >= 2 && *cnt < 6 {
            static EXT_MVP: [(u8, u8); 6] = [(0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1)];
            let c_end: usize = if *cnt == 2 { 1 } else { 2 };
            for c in 0..c_end {
                let n_start = c * 2;
                let n_end = imin((c * 4 + 2) as i32, 6) as usize;
                for n in n_start..n_end {
                    let yidx = EXT_MVP[n].0 as usize;
                    let xidx = EXT_MVP[n].1 as usize;
                    st.dr[n].mv[0] = Mv::from_xy(mvstack[yidx].mv[0].y(), mvstack[xidx].mv[0].x());
                    if ref1 >= 0 {
                        st.dr[n].mv[1] =
                            Mv::from_xy(mvstack[yidx].mv[1].y(), mvstack[xidx].mv[1].x());
                    }
                }
                st.drvd_cnt = n_end as i32;
                if *cnt == 2 {
                    break;
                }
            }
            add_derived(&mut st, mvstack, cnt, 6, ref1 >= 0);
        }
    }

    // warp bank + gmv + defaults
    if let Some(ref mut warp_out) = warp {
        if *warp_cnt < 4 {
            debug_assert!((ref0 as usize) < TIP_FRAME && ref1 == -1);
            let sz = rt.warp.size[ref0 as usize] as usize;
            let idx = rt.warp.idx[ref0 as usize] as usize;
            // C uses unsigned wraparound; `start` is only consumed when sz > 0.
            let start = (sz + idx).wrapping_sub(1);
            for n in 0..sz {
                if *warp_cnt >= 4 {
                    break;
                }
                let widx = start.wrapping_sub(n) & 3;
                let mat = &rt.warp.mat[ref0 as usize][widx];
                let wc = *warp_cnt as usize;
                warp_out[wc][..6].copy_from_slice(mat);
                warp_out[wc][6] = rt.warp.warp_type[ref0 as usize][widx] as i32;
                *warp_cnt += 1;
            }
            if *warp_cnt < 4 {
                let wc = *warp_cnt as usize;
                let mat = &frm_hdr.gmv.m[ref0 as usize].matrix;
                warp_out[wc][..6].copy_from_slice(mat);
                warp_out[wc][6] = frm_hdr.gmv.m[ref0 as usize].wm_type as i32;
                *warp_cnt += 1;
            }
            let def = &crate::tables::DEFAULT_WM_PARAMS;
            for _ in 0..2 {
                if *warp_cnt >= 4 {
                    break;
                }
                let wc = *warp_cnt as usize;
                warp_out[wc][..6].copy_from_slice(&def.matrix);
                warp_out[wc][6] = def.wm_type as i32;
                *warp_cnt += 1;
            }
        } // end if *warp_cnt < 4
    } // end if let Some(ref mut warp_out)

    debug_assert!(*cnt <= 6);

    // default intrabc refs
    let mut n_refmvs = *cnt;
    if ref0 == -1 {
        let max_bvp = frm_hdr.max_bvp_drl_bits as i32 + 1;
        if n_refmvs < max_bvp {
            let sbsz = 64 << frm_hdr.sb128;
            mvstack[n_refmvs as usize].mv[0] = Mv {
                c: MvXY {
                    y: -(sbsz * 8),
                    x: 0,
                },
            };
            mvstack[n_refmvs as usize].weight = 0;
            n_refmvs += 1;
            *cnt = n_refmvs;
            if n_refmvs < max_bvp {
                mvstack[n_refmvs as usize].mv[0] = Mv {
                    c: MvXY {
                        y: 0,
                        x: -(8 * (sbsz + 256)),
                    },
                };
                mvstack[n_refmvs as usize].weight = 0;
                n_refmvs += 1;
                *cnt = n_refmvs;
                if n_refmvs < max_bvp {
                    mvstack[n_refmvs as usize].mv[0] = Mv {
                        c: MvXY {
                            y: -(bh4 * 32),
                            x: 0,
                        },
                    };
                    mvstack[n_refmvs as usize].weight = 0;
                    n_refmvs += 1;
                    *cnt = n_refmvs;
                    if n_refmvs < max_bvp {
                        mvstack[n_refmvs as usize].mv[0] = Mv {
                            c: MvXY {
                                y: 0,
                                x: -(bw4 * 32),
                            },
                        };
                        mvstack[n_refmvs as usize].weight = 0;
                        n_refmvs += 1;
                        *cnt = n_refmvs;
                    }
                }
            }
        }
    }

    // zero-fill remaining slots
    for n in *cnt as usize..6 {
        mvstack[n].mv = [Mv {
            c: MvXY { y: 0, x: 0 },
        }; 2];
        mvstack[n].weight = 0;
        mvstack[n].cwp_idx = 8;
        mvstack[n].x_off = 0;
        mvstack[n].y_off = 0;
    }
}

pub(crate) type SplatMvFn = unsafe fn(
    &mut [Block],
    &mut Block,
    Option<&mut [TemporalBlock]>,
    isize,
    &TemporalBlock,
    i32,
    i32,
);

pub(crate) type SplatWarpMvFn = unsafe fn(
    &mut [Block],
    &mut Block,
    Option<&mut [TemporalBlock]>,
    isize,
    &mut TemporalBlock,
    i64,
    i64,
    &WarpedMotionParams,
    i32,
    i32,
);

static SPLAT_MV: OnceLock<SplatMvFn> = OnceLock::new();
static SPLAT_WARPMV: OnceLock<SplatWarpMvFn> = OnceLock::new();

#[inline]
fn resolve_splat_mv() -> SplatMvFn {
    *SPLAT_MV.get_or_init(|| {
        let mut _f = splat_mv_scalar as SplatMvFn;
        #[cfg(target_arch = "aarch64")]
        {
            _f = crate::neon::splat_mv_neon as SplatMvFn;
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                _f = crate::avx::splat_mv_avx2 as SplatMvFn;
            }
        }
        _f
    })
}

#[inline]
fn resolve_splat_warpmv() -> SplatWarpMvFn {
    *SPLAT_WARPMV.get_or_init(|| {
        let mut _f = splat_warpmv_scalar as SplatWarpMvFn;
        #[cfg(target_arch = "aarch64")]
        {
            _f = crate::neon::splat_warpmv_neon as SplatWarpMvFn;
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                _f = crate::avx::splat_warpmv_avx2 as SplatWarpMvFn;
            }
        }
        _f
    })
}

#[inline]
pub(crate) fn splat_mv(
    s_dst: &mut [Block],
    s_src: &mut Block,
    t_dst: Option<&mut [TemporalBlock]>,
    t_stride: isize,
    t_src: &TemporalBlock,
    bw4: i32,
    bh4: i32,
) {
    // SAFETY: resolver only installs target-feature kernels after runtime checks.
    unsafe { resolve_splat_mv()(s_dst, s_src, t_dst, t_stride, t_src, bw4, bh4) }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn splat_warpmv(
    s_dst: &mut [Block],
    s_src: &mut Block,
    t_dst: Option<&mut [TemporalBlock]>,
    t_stride: isize,
    t_src: &mut TemporalBlock,
    mvy: i64,
    mvx: i64,
    mat: &WarpedMotionParams,
    bw4: i32,
    bh4: i32,
) {
    // SAFETY: resolver only installs target-feature kernels after runtime checks.
    unsafe {
        resolve_splat_warpmv()(
            s_dst, s_src, t_dst, t_stride, t_src, mvy, mvx, mat, bw4, bh4,
        )
    }
}

pub(crate) fn splat_mv_scalar(
    s_dst: &mut [Block],
    s_src: &mut Block,
    mut t_dst: Option<&mut [TemporalBlock]>,
    t_stride: isize,
    t_src: &TemporalBlock,
    bw4: i32,
    mut bh4: i32,
) {
    let mut s_off = 0usize;
    let mut t_off = 0usize;
    s_src.oy4 = 0;
    while bh4 > 0 {
        s_src.ox4 = 0;
        let mut x = 0i32;
        while x < bw4 {
            s_dst[s_off + x as usize] = *s_src;
            s_dst[s_off + x as usize].ox4 = s_src.ox4;
            if bw4 > 1 {
                s_src.ox4 += 1;
                s_dst[s_off + x as usize + 1] = *s_src;
                s_src.ox4 -= 1;
            }
            if bh4 > 1 {
                s_src.oy4 += 1;
                s_dst[s_off + x as usize + 128] = *s_src;
                if bw4 > 1 {
                    s_src.ox4 += 1;
                    s_dst[s_off + x as usize + 129] = *s_src;
                    s_src.ox4 -= 1;
                }
                s_src.oy4 -= 1;
            }
            if let Some(ref mut td) = t_dst.as_deref_mut() {
                td[t_off + (x >> 1) as usize] = *t_src;
            }
            s_src.ox4 += 2;
            x += 2;
        }
        s_off += 128 * 2;
        t_off = (t_off as isize + t_stride) as usize;
        s_src.oy4 += 2;
        bh4 -= 2;
    }
}

/// Scale a dequantized temporal vector by a factor from mfmv_ref2sf.
/// The product fits in i32 (2048 * 31 * 16384), and the rounded result
/// is at most 63488 in magnitude, inside the clipping range of scale_mv.
#[inline]
fn scale_temporal_mv(mv: Mv, sf: i32) -> Mv {
    debug_assert!(sf.unsigned_abs() <= 31 * 16384);
    let scale = |v: i32| {
        debug_assert!(v.unsigned_abs() <= 2048);
        let p = v * sf;
        (p + 8192 + (p >> 31)) >> 14
    };
    Mv::from_xy(scale(mv.y()), scale(mv.x()))
}

fn check_traj_intersect(
    rf: &Frame,
    rp_traj: &mut [&mut [Mv]; 7],
    map: &mut [[Vec<TrajMap>; 7]; 3],
    ref1: usize,
    ref2: usize,
    y: i32,
    x: i32,
    mv_in: Mv,
    col_start8_shifted: i32,
    col_end8_shifted: i32,
    sample_step_mask: i32,
) {
    let sbsz8 = (rf.sbsz >> 1) as usize;
    let mfmv_sbsz8 = rf.mfmv_sbsz8;
    let mfmv_edge = rf.mfmv_edge;
    let shift = rf.mfmv_k_shift;
    let stride = rf.rp_stride;
    // `rp_traj` starts at the superblock row being projected.
    let tb = 0usize;
    let (mv_in_y, mv_in_x) = (mv_in.y(), mv_in.x());

    let pos = |yv: i32, xv: i32| -> usize {
        ((yv as usize & (sbsz8 - 1)) * stride as usize) + xv as usize
    };

    let min_k = imax(-1, col_start8_shifted - (x >> shift));
    let max_k = imin(1, col_end8_shifted - (x >> shift));

    for k in (min_k + 1)..=(max_k + 1) {
        let p = pos(y, x);
        let map1 = map[k as usize][ref1][p];
        if map1.n() == INVALID_TRAJ {
            continue;
        }
        let x1 = x + map1.x as i32;
        let k1 = (x1 >> shift) - (x >> shift);
        if k1 + 1 != k {
            continue;
        }
        let x_sb_align = x1 & !(mfmv_sbsz8 - 1);
        let x_proj_start = imax(x_sb_align - mfmv_edge, 0);
        let x_proj_end = imin(x_sb_align + mfmv_sbsz8 + mfmv_edge, rf.iw8);
        if x < x_proj_start || x >= x_proj_end {
            continue;
        }
        let y1 = y + map1.y as i32;
        let y_proj_start = y1 & !(mfmv_sbsz8 - 1);
        let y_proj_end = imin(y_proj_start + mfmv_sbsz8, rf.ih8);
        if y < y_proj_start || y >= y_proj_end {
            continue;
        }
        let pos1 = pos(y1, x1);
        if rp_traj[ref2][tb + pos1].y() != INVALID_MV {
            continue;
        }
        let src_y = rp_traj[ref1][tb + pos1].y();
        let src_x = rp_traj[ref1][tb + pos1].x();
        let py = iclip(src_y + mv_in_y, -2047, 2047);
        let px = iclip(src_x + mv_in_x, -2047, 2047);
        rp_traj[ref2][tb + pos1] = Mv {
            c: MvXY { y: py, x: px },
        };

        let mut y2 = y1 + py / 64;
        let mut x2 = x1 + px / 64;
        if x2 < x_proj_start || x2 >= x_proj_end {
            continue;
        }
        if y2 < y_proj_start || y2 >= y_proj_end {
            continue;
        }
        y2 &= sample_step_mask;
        x2 &= sample_step_mask;
        let pos2 = pos(y2, x2);
        let k2 = (x1 >> shift) - (x2 >> shift);
        debug_assert!((-1..=1).contains(&k2));
        map[(k2 + 1) as usize][ref2][pos2] = TrajMap {
            y: (y1 - y2) as i8,
            x: (x1 - x2) as i8,
        };
    }

    let mut y1 = y + mv_in_y / 64;
    let mut x1 = x + mv_in_x / 64;
    if imin(y1, x1) < 0 || y1 >= rf.ih8 || x1 >= rf.iw8 {
        return;
    }
    y1 &= sample_step_mask;
    x1 &= sample_step_mask;
    let min_k1 = imax(-1, col_start8_shifted - (x1 >> shift));
    let max_k1 = imin(1, col_end8_shifted - (x1 >> shift));

    for k in (min_k1 + 1)..=(max_k1 + 1) {
        let pos1 = pos(y1, x1);
        let map1 = map[k as usize][ref2][pos1];
        if map1.n() == INVALID_TRAJ {
            continue;
        }
        let x2 = x1 + map1.x as i32;
        let k2 = (x2 >> shift) - (x1 >> shift);
        if k2 + 1 != k {
            continue;
        }
        let x_sb_align = x2 & !(mfmv_sbsz8 - 1);
        let x_proj_start = imax(x_sb_align - mfmv_edge, 0);
        let x_proj_end = imin(x_sb_align + mfmv_sbsz8 + mfmv_edge, rf.iw8);
        if x < x_proj_start || x >= x_proj_end {
            continue;
        }
        if x1 < x_proj_start || x1 >= x_proj_end {
            continue;
        }
        let y2 = y1 + map1.y as i32;
        let y_proj_start = y2 & !(mfmv_sbsz8 - 1);
        let y_proj_end = imin(y_proj_start + mfmv_sbsz8, rf.ih8);
        if y < y_proj_start || y >= y_proj_end || y1 < y_proj_start || y1 >= y_proj_end {
            continue;
        }
        let pos2 = pos(y2, x2);
        if rp_traj[ref1][tb + pos2].y() != INVALID_MV {
            continue;
        }
        let src_y = rp_traj[ref2][tb + pos2].y();
        let src_x = rp_traj[ref2][tb + pos2].x();
        let py = iclip(src_y - mv_in_y, -0xffff, 0xffff);
        let px = iclip(src_x - mv_in_x, -0xffff, 0xffff);
        rp_traj[ref1][tb + pos2] = Mv {
            c: MvXY { y: py, x: px },
        };

        let mut y3 = y2 + py / 64;
        let mut x3 = x2 + px / 64;
        if x3 < x_proj_start || x3 >= x_proj_end {
            continue;
        }
        if y3 < y_proj_start || y3 >= y_proj_end {
            continue;
        }
        y3 &= sample_step_mask;
        x3 &= sample_step_mask;
        let pos3 = pos(y3, x3);
        let k3 = (x2 >> shift) - (x3 >> shift);
        debug_assert!((-1..=1).contains(&k3));
        map[(k3 + 1) as usize][ref1][pos3] = TrajMap {
            y: (y2 - y3) as i8,
            x: (x2 - x3) as i8,
        };
    }
}

pub(crate) fn load_tmvs(
    rf: &mut Frame,
    mut tile_row_idx: i32,
    col_start8: i32,
    col_end8: i32,
    row_start8: i32,
    row_end8: i32,
    mv_traj: bool,
    tip_frame_mode: u8,
    tip_hole_fill: bool,
    tmvp_sample_step: i32,
    n_ref_frames: i32,
) {
    if !rf.have_threading {
        tile_row_idx = 0;
    }
    debug_assert!(row_start8 >= 0);
    let sbsz8 = rf.sbsz >> 1;
    let stride = rf.rp_stride;
    let offset = sbsz8 as isize * stride * tile_row_idx as isize;
    let poffset = if rf.have_frame_threading {
        row_start8 as isize * stride
    } else {
        let above = RP_PROJ_ROWS_ABOVE as isize;
        (sbsz8 as isize + above) * stride * tile_row_idx as isize + above * stride
    };

    // `rp_traj` follows `rp_proj`: one window per tile row when rolling, the
    // whole frame otherwise. `rp_map` is scratch for this call only.
    let traj_offset = if rf.have_frame_threading {
        row_start8 as isize * stride
    } else {
        offset
    };

    if !rf.have_frame_threading {
        let po = poffset as usize;
        let cs = col_start8 as usize;
        let ce = col_end8 as usize;
        let len = ce - cs;
        // Carry the previous superblock row's last rows above this one.
        for r in (1..=RP_PROJ_ROWS_ABOVE).rev() {
            let src_start = po + cs + ((sbsz8 as usize - r) * stride as usize);
            let dst_start = po + cs - (r * stride as usize);
            rf.rp_proj
                .copy_within(src_start..src_start + len, dst_start);
        }
    }

    // Move the output buffers out so the row projection can read `rf` while
    // writing them; moving a Vec only swaps its pointer.
    let mut proj = std::mem::take(&mut rf.rp_proj);
    let mut traj = std::mem::take(&mut rf.rp_traj);
    let mut map = std::mem::take(&mut rf.rp_map);
    {
        let to = traj_offset as usize;
        let mut traj_rows: [&mut [Mv]; 7] = traj.each_mut().map(|v| {
            let o = to.min(v.len());
            &mut v[o..]
        });
        load_tmvs_rows(
            rf,
            &mut proj[poffset as usize..],
            &mut traj_rows,
            &mut map,
            offset as usize,
            col_start8,
            col_end8,
            row_start8,
            row_end8,
            mv_traj,
            tip_frame_mode,
            tip_hole_fill,
            tmvp_sample_step,
            n_ref_frames,
        );
    }
    rf.rp_proj = proj;
    rf.rp_traj = traj;
    rf.rp_map = map;
}

std::thread_local! {
    /// Per-thread `rp_map` scratch for the parallel frame-wide projection.
    static TMVS_MAP: core::cell::RefCell<[[Vec<TrajMap>; 7]; 3]> =
        core::cell::RefCell::new(Default::default());
}

/// Releases the calling thread's [`load_tmvs_frame_wide`] scratch.
pub(crate) fn clear_thread_local_tmvs_scratch() {
    TMVS_MAP.with(|m| *m.borrow_mut() = Default::default());
}

/// Projects every superblock row of a frame-wide (`have_frame_threading`)
/// layout across up to `n_threads` threads. `rows` lists each call's
/// `(row_start8, row_end8)` exactly as the serial loop would pass them to
/// [`load_tmvs`] with full-width columns `0..col_end8`.
///
/// Rows are independent in this layout: a call writes `rp_proj`, `rp_traj`
/// and `rp_map` only inside its own superblock row, and reads `rp_map` only
/// where it reset it first. So each row gets disjoint `rp_proj`/`rp_traj`
/// slices and each thread its own `rp_map`, and the result is identical to
/// the serial order.
pub(crate) fn load_tmvs_frame_wide(
    rf: &mut Frame,
    rows: &[(i32, i32)],
    col_end8: i32,
    mv_traj: bool,
    tip_frame_mode: u8,
    tip_hole_fill: bool,
    tmvp_sample_step: i32,
    n_ref_frames: i32,
    pool: Option<&crate::mtpool::ThreadPool>,
    n_threads: usize,
) -> Result<(), ()> {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};

    debug_assert!(rf.have_frame_threading && !rf.have_threading);
    let stride = rf.rp_stride as usize;
    let map_len = (rf.sbsz >> 1) as usize * stride;
    let mut proj = std::mem::take(&mut rf.rp_proj);
    let mut traj = std::mem::take(&mut rf.rp_traj);
    let err = AtomicBool::new(false);
    {
        struct RowJob<'a> {
            row_start8: i32,
            row_end8: i32,
            proj: &'a mut [SnglMvBlock],
            traj: [&'a mut [Mv]; 7],
        }
        // Rows ascend and never overlap; carve each one out of the planes.
        let limit = traj.iter().map(Vec::len).fold(proj.len(), usize::min);
        let mut proj_rest: &mut [SnglMvBlock] = &mut proj[..limit];
        let mut traj_rest: [&mut [Mv]; 7] = traj.each_mut().map(|v| &mut v[..limit]);
        let mut base = 0usize;
        let mut jobs: Vec<Mutex<Option<RowJob>>> = Vec::with_capacity(rows.len());
        for &(row_start8, row_end8) in rows {
            let start = (row_start8 as usize * stride).clamp(base, limit);
            let end = (row_end8.max(row_start8) as usize * stride).clamp(start, limit);
            let (_, rest) = std::mem::take(&mut proj_rest).split_at_mut(start - base);
            let (cur, rest) = rest.split_at_mut(end - start);
            proj_rest = rest;
            let cur_traj = traj_rest.each_mut().map(|plane| {
                let (_, rest) = std::mem::take(plane).split_at_mut(start - base);
                let (cur, rest) = rest.split_at_mut(end - start);
                *plane = rest;
                cur
            });
            base = end;
            jobs.push(Mutex::new(Some(RowJob {
                row_start8,
                row_end8,
                proj: cur,
                traj: cur_traj,
            })));
        }

        let rf: &Frame = rf;
        let next = AtomicUsize::new(0);
        let job = || {
            TMVS_MAP.with(|m| {
                let mut map = m.borrow_mut();
                if mv_traj {
                    for plane in map.iter_mut().flatten() {
                        if plane.len() < map_len && try_resize_default(plane, map_len).is_err() {
                            err.store(true, Relaxed);
                            return;
                        }
                    }
                }
                loop {
                    let i = next.fetch_add(1, Relaxed);
                    if i >= jobs.len() || err.load(Relaxed) {
                        break;
                    }
                    let Some(mut j) = jobs[i].lock().ok().and_then(|mut g| g.take()) else {
                        err.store(true, Relaxed);
                        break;
                    };
                    load_tmvs_rows(
                        rf,
                        j.proj,
                        &mut j.traj,
                        &mut map,
                        0,
                        0,
                        col_end8,
                        j.row_start8,
                        j.row_end8,
                        mv_traj,
                        tip_frame_mode,
                        tip_hole_fill,
                        tmvp_sample_step,
                        n_ref_frames,
                    );
                }
            });
        };
        let n = n_threads.clamp(1, jobs.len().max(1));
        if n <= 1 {
            job();
        } else {
            crate::mtpool::dispatch(pool, n, &job);
        }
    }
    rf.rp_proj = proj;
    rf.rp_traj = traj;
    if err.load(Relaxed) { Err(()) } else { Ok(()) }
}

/// The body of [`load_tmvs`] for one superblock row. `proj` and `traj` start at
/// that row's base in `rp_proj` / `rp_traj`; `map_off` is the row's base in
/// `map`.
#[allow(clippy::too_many_arguments)]
fn load_tmvs_rows(
    rf: &Frame,
    proj: &mut [SnglMvBlock],
    traj: &mut [&mut [Mv]; 7],
    map: &mut [[Vec<TrajMap>; 7]; 3],
    map_off: usize,
    col_start8: i32,
    col_end8: i32,
    row_start8: i32,
    mut row_end8: i32,
    mv_traj: bool,
    tip_frame_mode: u8,
    tip_hole_fill: bool,
    tmvp_sample_step: i32,
    n_ref_frames: i32,
) {
    let sbsz8 = rf.sbsz >> 1;
    let mfmv_sbsz8 = rf.mfmv_sbsz8;
    let mfmv_edge = rf.mfmv_edge;
    row_end8 = imin(row_end8, rf.ih8);
    let col_start8i = imax(col_start8 - mfmv_edge, 0);
    let col_end8i = imin(col_end8 + mfmv_edge, rf.iw8);
    let stride = rf.rp_stride;
    let offset = map_off as isize;
    let poffset: isize = 0;
    let traj_offset: isize = 0;

    {
        let invalid = Mv {
            c: MvXY {
                y: INVALID_MV,
                x: 0,
            },
        };
        let mut pp = poffset as usize;
        for _y in row_start8..row_end8 {
            if col_start8 < col_end8 {
                for b in &mut proj[pp + col_start8 as usize..pp + col_end8 as usize] {
                    b.mv = invalid;
                }
            }
            pp = (pp as isize + stride) as usize;
        }
    }

    if mv_traj {
        let off = offset as usize;
        let msk = mfmv_sbsz8 - 1;
        for n in 0..7 {
            let mut tj_off = traj_offset as usize;
            let invalid = Mv {
                c: MvXY {
                    y: INVALID_MV,
                    x: 0,
                },
            };
            for _y in row_start8..row_end8 {
                if col_start8 < col_end8 {
                    traj[n][tj_off + col_start8 as usize..tj_off + col_end8 as usize].fill(invalid);
                }
                tj_off = (tj_off as isize + stride) as usize;
            }
            for k in -1i32..=1 {
                let x_start = imax(0, col_start8 - k * mfmv_sbsz8);
                let x_end = imin(rf.iw8, ((col_end8 + msk) & !msk) - k * mfmv_sbsz8);
                let mut map_off = off;
                let plane = &mut map[(k + 1) as usize][n];
                for _y in row_start8..row_end8 {
                    if x_start < x_end {
                        plane[map_off + x_start as usize..map_off + x_end as usize]
                            .fill(TrajMap { y: -128, x: -128 });
                    }
                    map_off = (map_off as isize + stride) as usize;
                }
            }
        }
    }

    let mask = !(tmvp_sample_step - 1);
    let shift = rf.mfmv_k_shift;
    let col_start8_shifted = col_start8 >> shift;
    let col_end8_shifted = (col_end8 - 1) >> shift;

    // The first projected mfmv only meets trajectories it stored itself, which
    // check_traj_intersect never changes.
    let mut traj_intersect = false;
    for n in 0..rf.n_mfmvs as usize {
        let ref2cur = rf.mfmv_ref2cur[n];
        if ref2cur == INVALID_REF2CUR {
            continue;
        }

        let mfmv_ref = rf.mfmv[n].reference as usize;
        let tgt = rf.mfmv[n].tgt;
        let ref_sign = rf.mfmv[n].dir as usize;

        // The TIP mfmv source is added without consulting `ref_done`, so on a
        // malformed stream it can point at a reference whose temporal grid was
        // never populated (empty rp_ref plane). Skip such a source instead of
        // indexing an empty buffer. Valid streams always have a populated grid
        // for any selected mfmv reference.
        if rf.rp_ref[mfmv_ref].is_empty() {
            continue;
        }

        let check_intersect = traj_intersect;
        traj_intersect = mv_traj;
        for y in (row_start8..row_end8).step_by(tmvp_sample_step as usize) {
            let row = (y as usize & (sbsz8 as usize - 1)) * stride as usize;
            let src = row_start8 as usize * stride as usize + row;
            // Borrow the row so the reference and vector lanes can be
            // selected directly from the source block.
            let blocks = &rf.rp_ref[mfmv_ref][src + col_start8i as usize..src + col_end8i as usize];
            for (dx, block) in blocks.iter().enumerate().step_by(tmvp_sample_step as usize) {
                let x = col_start8i + dx as i32;
                let pos = row + x as usize;
                let b_ref = block.reference.r[ref_sign];
                if b_ref == -1 {
                    continue;
                }
                let ref2idx = rf.mfmv_ref2idx[n][b_ref as usize];
                let b_mv = dequantize_mv(block.mv.mv[ref_sign]);
                if b_mv.y() == INVALID_MV {
                    continue;
                }
                if check_intersect && ref2idx != -1 {
                    check_traj_intersect(
                        rf,
                        traj,
                        map,
                        mfmv_ref,
                        ref2idx as usize,
                        y,
                        x,
                        b_mv,
                        col_start8_shifted,
                        col_end8_shifted,
                        mask,
                    );
                }

                let ref2ref = rf.mfmv_ref2ref[n][b_ref as usize];
                // ref2ref 0 (same-POC ref) still projects (AVM pos_valid).
                if ref2ref == INVALID_REF2REF || (ref2ref != 0 && (ref2ref < 0) != (ref_sign != 0))
                {
                    continue;
                }
                let mv1 = scale_temporal_mv(b_mv, -rf.mfmv_ref2sf[n][b_ref as usize][0]);
                let (mv1_y, mv1_x) = (mv1.y(), mv1.x());
                let mut y1 = y - mv1_y / 64;
                if y1 < 0 || y1 >= rf.ih8 {
                    continue;
                }
                y1 &= mask;
                let mut x1 = x - mv1_x / 64;
                if x1 < col_start8 || x1 >= col_end8 {
                    continue;
                }
                x1 &= mask;
                // The source is already in the frame and inside this row.
                // Only its distance from the projected group remains to check.
                let x_sb_align = x1 & !(mfmv_sbsz8 - 1);
                if (y ^ y1) >= mfmv_sbsz8
                    || (x - x_sb_align + mfmv_edge) as u32 >= (mfmv_sbsz8 + 2 * mfmv_edge) as u32
                {
                    continue;
                }

                let pos1 = (y1 as usize & (sbsz8 as usize - 1)) * stride as usize + x1 as usize;
                let pp = poffset as usize;
                if proj[pp + pos1].mv.y() != INVALID_MV
                    && (tgt == -1
                        || ref2idx != tgt
                        || proj[pp + pos1].reference == ref2ref.unsigned_abs())
                {
                    continue;
                }

                if mv_traj {
                    let off = offset as usize;
                    let toff = traj_offset as usize;
                    let k1 = (x1 >> shift) - (x >> shift);
                    debug_assert!((-1..=1).contains(&k1));
                    traj[mfmv_ref][toff + pos1].c.y = iclip(mv1_y, -2047, 2047);
                    traj[mfmv_ref][toff + pos1].c.x = iclip(mv1_x, -2047, 2047);
                    map[(k1 + 1) as usize][mfmv_ref][off + pos] = TrajMap {
                        y: (y1 - y) as i8,
                        x: (x1 - x) as i8,
                    };
                    // Inner: project the reverse trajectory for the matched ref2idx.
                    if ref2idx >= 0 {
                        let ref2idx_u = ref2idx as usize;
                        let mv2 = scale_temporal_mv(b_mv, rf.mfmv_ref2sf[n][b_ref as usize][1]);
                        let (mv2_y, mv2_x) = (mv2.y(), mv2.x());
                        traj[ref2idx_u][toff + pos1].c.y = iclip(mv2_y, -2047, 2047);
                        traj[ref2idx_u][toff + pos1].c.x = iclip(mv2_x, -2047, 2047);
                        let (b_mv_y, b_mv_x) = (b_mv.y(), b_mv.x());
                        let y_proj_start = y1 & !(mfmv_sbsz8 - 1);
                        let y_proj_end = imin(y_proj_start + mfmv_sbsz8, row_end8);
                        let x_proj_start = imax(x_sb_align - mfmv_edge, 0);
                        let x_proj_end = imin(x_sb_align + mfmv_sbsz8 + mfmv_edge, rf.iw8);
                        let mut ok = true;
                        let mut y2 = y + b_mv_y / 64;
                        if y2 < y_proj_start || y2 >= y_proj_end {
                            ok = false;
                        }
                        if ok {
                            y2 &= mask;
                            let mut x2 = x + b_mv_x / 64;
                            if x2 < x_proj_start || x2 >= x_proj_end {
                                ok = false;
                            }
                            if ok {
                                x2 &= mask;
                                let pos2 = (y2 as usize & (sbsz8 as usize - 1)) * stride as usize
                                    + x2 as usize;
                                let k2 = (x1 >> shift) - (x2 >> shift);
                                debug_assert!((-1..=1).contains(&k2));
                                map[(k2 + 1) as usize][ref2idx_u][off + pos2] = TrajMap {
                                    y: (y1 - y2) as i8,
                                    x: (x1 - x2) as i8,
                                };
                            }
                        }
                    }
                }

                let mut final_mv = b_mv;
                if ref2ref < 0 {
                    final_mv = Mv::from_xy(-final_mv.y(), -final_mv.x());
                }
                proj[pp + pos1].mv = final_mv;
                proj[pp + pos1].reference = ref2ref.unsigned_abs();
            }
        }
    }

    if tip_frame_mode != 0 {
        let pp = poffset as usize;
        let tip_delta = rf.tip.delta;
        tip_projection(
            &mut proj[pp..],
            stride,
            col_start8,
            col_end8,
            row_start8,
            row_end8,
            mfmv_sbsz8,
            sbsz8,
            tmvp_sample_step,
            tip_delta,
        );
        if tip_hole_fill {
            fill_holes(
                &mut proj[pp..],
                stride,
                col_start8,
                col_end8,
                row_start8,
                row_end8,
                mfmv_sbsz8,
                sbsz8,
                tmvp_sample_step,
                tip_delta,
            );
            smoothen(
                &mut proj[pp..],
                stride,
                col_start8,
                col_end8,
                row_start8,
                row_end8,
                mfmv_sbsz8,
                sbsz8,
                tmvp_sample_step,
                tip_delta,
            );
        }
    }
    if tmvp_sample_step > 1 {
        let off = traj_offset as usize;
        for n in 0..n_ref_frames as usize {
            fill_gap_traj(
                &mut traj[n][off..],
                stride,
                col_start8,
                col_end8,
                row_start8,
                row_end8,
                mfmv_sbsz8,
                sbsz8,
            );
        }
        let pp = poffset as usize;
        fill_gap_proj(
            &mut proj[pp..],
            stride,
            col_start8,
            col_end8,
            row_start8,
            row_end8,
            mfmv_sbsz8,
            sbsz8,
        );
    }
}

#[inline]
fn try_resize_default<T: Default + Clone>(v: &mut Vec<T>, len: usize) -> Result<(), ()> {
    if len > v.len() {
        v.try_reserve_exact(len - v.len()).map_err(|_| ())?;
    }
    v.resize(len, T::default());
    Ok(())
}
pub(crate) fn init_frame(
    rf: &mut Frame,
    seq_hdr: &crate::headers::SequenceHeader,
    frm_hdr: &crate::headers::FrameHeader,
    ref_poc: &[u8; 7],
    ref_ref_poc: &[[u8; 7]; 7],
    refcnt: &[u8; 7],
    inter_mask: u8,
    rp_ref: &[Option<Vec<TemporalBlock>>; 7],
    have_threading: bool,
    have_frame_threading: bool,
) -> Result<(), ()> {
    use crate::env::get_poc_diff;

    let rp_stride = ((frm_hdr.width + 255) & !255) >> 3;
    let n_tile_rows = if have_threading {
        frm_hdr.tiling.t.rows as i32
    } else {
        1
    };
    let n_blocks = rp_stride * n_tile_rows;

    rf.sbsz = 16 << frm_hdr.sb128;
    let mfmv_sb128 = (frm_hdr.sb128 != 0 && frm_hdr.tmvp_sample_step > 1) as i32;
    rf.mfmv_k_shift = 3 + mfmv_sb128;
    rf.mfmv_sbsz8 = 8 << mfmv_sb128;
    rf.mfmv_edge = rf.mfmv_sbsz8 >> (frm_hdr.tmvp_sample_step == 1) as i32;
    rf.iw8 = (frm_hdr.width + 7) >> 3;
    rf.ih8 = (frm_hdr.height + 7) >> 3;
    rf.iw4 = rf.iw8 << 1;
    rf.ih4 = rf.ih8 << 1;
    rf.rp_stride = rp_stride as isize;
    rf.have_threading = have_threading;
    rf.have_frame_threading = have_frame_threading;

    if have_frame_threading {
        // Frame-wide projection: every superblock row keeps its own rows, so
        // all rows can be projected before the tiles are decoded in parallel.
        let frame_sz = ((rf.ih8 + 31) & !31) as usize * rp_stride as usize;
        if rf.rp_proj.len() < frame_sz {
            try_resize_default(&mut rf.rp_proj, frame_sz)?;
        }
        for n in 0..7 {
            if rf.rp_traj[n].len() < frame_sz {
                try_resize_default(&mut rf.rp_traj[n], frame_sz)?;
            }
        }
    }
    if n_blocks * rf.sbsz > rf.n_blocks {
        let sbsz8 = rf.sbsz >> 1;
        // Grow only: a frame-wide buffer from an earlier frame also serves the
        // rolling window.
        let rp_proj_sz =
            ((RP_PROJ_ROWS_ABOVE + sbsz8 as usize) * n_blocks as usize).max(rf.rp_proj.len());
        let rp_traj_sz = (sbsz8 as usize * n_blocks as usize).max(rf.rp_traj[0].len());
        let rp_map_sz = sbsz8 as usize * n_blocks as usize;
        let r_above_sz = n_blocks as usize;

        try_resize_default(&mut rf.rp_proj, rp_proj_sz)?;
        for n in 0..7 {
            try_resize_default(&mut rf.rp_traj[n], rp_traj_sz)?;
        }
        for n in 0..3 {
            for m in 0..7 {
                try_resize_default(&mut rf.rp_map[n][m], rp_map_sz)?;
            }
        }
        try_resize_default(&mut rf.ra, r_above_sz)?;
        rf.n_blocks = n_blocks * rf.sbsz;
    }

    // projects from these; an absent ref keeps an empty grid and is excluded from
    // the mfmv selection below (its `rp_ref[n].is_none()` marks ref_done).
    for n in 0..7 {
        rf.rp_ref[n] = rp_ref[n].clone().unwrap_or_default();
    }

    let poc = frm_hdr.frame_offset as i32;
    let nbits = seq_hdr.order_hint_n_bits as i32;
    let n_refs = frm_hdr.n_ref_frames as usize;

    let mut ref2ref = [[0i8; 7]; 7];
    let mut ref2cur = [[0i8; 7]; 7];
    let mut refref2curref_idx = [[0i8; 7]; 7];
    let mut have_ref_sign = [[0u8; 2]; 7];
    // A reference with a reference at its own POC (an overlay / inter-layer
    // ref) is no trajectory endpoint for other refs' projections.
    let mut is_overlay = [false; 7];
    for i in 0..n_refs {
        for n in 0..(refcnt[i] as usize).min(7) {
            if ref_ref_poc[i][n] == ref_poc[i] {
                is_overlay[i] = true;
            }
        }
    }

    for i in 0..n_refs {
        let poc_diff = get_poc_diff(nbits, ref_poc[i] as i32, poc);
        rf.ref_sign[i] = (poc_diff < 0) as u8;
        rf.pocdiff[i] = iclip(get_poc_diff(nbits, poc, ref_poc[i] as i32), -31, 31) as i8;
        rf.abspocdiff[i] = rf.pocdiff[i].unsigned_abs();
        // AVM stores -1 for ref-of-ref slots past the reference's own count.
        let rn = (refcnt[i] as usize).min(7);
        for n in 0..rn {
            ref2ref[i][n] = get_poc_diff(nbits, ref_poc[i] as i32, ref_ref_poc[i][n] as i32) as i8;
            if ref2ref[i][n] > 0 {
                have_ref_sign[i][0] = 1;
            }
            if ref2ref[i][n] < 0 {
                have_ref_sign[i][1] = 1;
            }
            ref2cur[i][n] = get_poc_diff(nbits, poc, ref_ref_poc[i][n] as i32) as i8;
            let mut m = 0;
            while m < n_refs {
                if ref_ref_poc[i][n] == ref_poc[m] && !is_overlay[m] {
                    break;
                }
                m += 1;
            }
            // only inter frames' references order the projections
            refref2curref_idx[i][n] = if m == n_refs || inter_mask & (1 << i) == 0 {
                -1
            } else {
                m as i8
            };
        }
    }

    let mut flipmask: u64 = 0;
    for i in 0..n_refs {
        for n in 0..n_refs {
            // AVM check_frame_mv_slot: a ref at the current POC is neither past
            // nor future.
            let (di, dn) = (rf.pocdiff[i], rf.pocdiff[n]);
            let flip = if di != 0 && dn != 0 && (di > 0) == (dn > 0) {
                (get_poc_diff(nbits, ref_poc[i] as i32, ref_poc[n] as i32) < 0) as u64
            } else {
                (di < 0 && dn > 0) as u64
            };
            flipmask |= flip << (i * 8 + n);
        }
    }
    rf.ref_flip = flipmask;

    // tip setup
    rf.tip.reference = RefPair::from_refs(frm_hdr.tip.reference[0], frm_hdr.tip.reference[1]);
    if frm_hdr.tip.frame_mode != 0 {
        let tip_ref = rf.tip.reference.refs();
        let tip0poc = ref_poc[tip_ref[0] as usize] as i32;
        let tip1poc = ref_poc[tip_ref[1] as usize] as i32;
        // AVM `tip_config_tip_parameter`: the reference distance runs from
        // ref0 to ref1 with references on both sides, else from ref1 to ref0.
        let d2 = if frm_hdr.has_bothside_refs != 0 {
            get_poc_diff(nbits, tip1poc, tip0poc)
        } else {
            get_poc_diff(nbits, tip0poc, tip1poc)
        };
        rf.tip.delta = imin(d2.abs(), 31) as i8;
        let d1 = rf.pocdiff[tip_ref[0] as usize] as i32;
        let dv = DIV_MULT[rf.tip.delta as usize] as i32;
        rf.tip.sf[0] = imin(d1.abs(), 31) * dv;
        if (d1 < 0) ^ (d2 < 0) {
            rf.tip.sf[0] *= -1;
        }
        let d3 = rf.pocdiff[tip_ref[1] as usize] as i32;
        rf.tip.sf[1] = imin(d3.abs(), 31) * dv;
        if (d3 < 0) ^ (d2 < 0) {
            rf.tip.sf[1] *= -1;
        }
    }

    // temporal MV setup
    rf.n_mfmvs = 0;
    rf.mfmv_mask = 0;
    if frm_hdr.use_ref_frame_mvs != 0 && nbits != 0 {
        let mut order = [0u8; 7];
        // AVM's exchange sort (stable differently on equal POC distances).
        for n in 0..n_refs {
            let mut cur = n as u8;
            for m in 0..n {
                if rf.pocdiff[cur as usize] > rf.pocdiff[order[m] as usize] {
                    std::mem::swap(&mut order[m], &mut cur);
                }
            }
            order[n] = cur;
        }
        let mut first_fut = 0usize;
        while first_fut < n_refs && rf.ref_sign[order[first_fut] as usize] != 0 {
            first_fut += 1;
        }
        let mut topo_order = [0i8; 7];
        let mut rev_topo_order = [-1i8; 7];
        let mut topo_cnt = 0i32;
        for n in 0..n_refs {
            topo_cnt = topo_insert(
                topo_cnt,
                n,
                &mut topo_order,
                &mut rev_topo_order,
                &refref2curref_idx,
                refcnt,
            );
        }
        if topo_cnt > 1 {
            let mut ref_done = [[0u8; 2]; 7];
            for n in 0..n_refs {
                // Refs further away than AVM's MAX_FRAME_DISTANCE aren't
                // projected and don't count towards the limits.
                let dist = get_poc_diff(nbits, ref_poc[n] as i32, poc);
                if rp_ref[n].is_none() || dist.abs() > 31 {
                    ref_done[n][0] = 1;
                    ref_done[n][1] = 1;
                }
            }

            if seq_hdr.tip && (frm_hdr.has_bothside_refs != 0 || first_fut >= 2) {
                let tip_ref = rf.tip.reference.refs();
                let o = (rev_topo_order[tip_ref[0] as usize] > rev_topo_order[tip_ref[1] as usize])
                    as usize;
                let dir = (get_poc_diff(
                    nbits,
                    ref_poc[tip_ref[1 - o] as usize] as i32,
                    ref_poc[tip_ref[o] as usize] as i32,
                ) < 0) as u8;
                // Refs without a usable motion field (intra frames, other
                // sizes) are not projected (dav2d 9b5d2f6ef6).
                if !rf.rp_ref[tip_ref[1 - o] as usize].is_empty()
                    && ref_done[tip_ref[1 - o] as usize][dir as usize] == 0
                {
                    let n_mfmvs = rf.n_mfmvs as usize;
                    rf.mfmv[n_mfmvs] = MfmvRef {
                        reference: tip_ref[1 - o] as u8,
                        tgt: tip_ref[o],
                        dir,
                    };
                    rf.n_mfmvs += 1;
                    ref_done[tip_ref[1 - o] as usize][dir as usize] = 1;
                }
            }

            'adj: for n in 0..2usize {
                let ref1 = if first_fut as i32 - n as i32 > 0 {
                    let r = order[first_fut - n - 1] as usize;
                    if have_ref_sign[r][1] != 0 {
                        r as i32
                    } else {
                        -1
                    }
                } else {
                    -1
                };
                let ref2 = if first_fut + n < n_refs {
                    let r = order[first_fut + n] as usize;
                    if have_ref_sign[r][0] != 0 {
                        r as i32
                    } else {
                        -1
                    }
                } else {
                    -1
                };
                let mut ord = 0;
                if ref1 >= 0 && ref2 >= 0 {
                    let acr = |r: usize, dir: bool| {
                        if rf.rp_ref[r].is_empty() {
                            0xff
                        } else {
                            abs_closest_ref(&ref2ref[r], &ref2cur[r], refcnt[r], dir)
                        }
                    };
                    let acr1 = acr(ref1 as usize, false);
                    let acr2 = acr(ref2 as usize, true);
                    // the future ref goes first only if it is closer
                    ord = (acr1 <= acr2) as i32;
                }
                if ord != 0 && ref_done[ref1 as usize][1] == 0 {
                    debug_assert!(ref1 >= 0);
                    let nm = rf.n_mfmvs as usize;
                    rf.mfmv[nm] = MfmvRef {
                        reference: ref1 as u8,
                        tgt: -1,
                        dir: 1,
                    };
                    rf.n_mfmvs += 1;
                    ref_done[ref1 as usize][1] = 1;
                    if rf.n_mfmvs == 3 {
                        break 'adj;
                    }
                }
                if ref2 >= 0 && ref_done[ref2 as usize][0] == 0 {
                    let nm = rf.n_mfmvs as usize;
                    rf.mfmv[nm] = MfmvRef {
                        reference: ref2 as u8,
                        tgt: -1,
                        dir: 0,
                    };
                    rf.n_mfmvs += 1;
                    ref_done[ref2 as usize][0] = 1;
                    if rf.n_mfmvs == 3 {
                        break 'adj;
                    }
                }
                if ord == 0 && ref1 >= 0 && ref_done[ref1 as usize][1] == 0 {
                    let nm = rf.n_mfmvs as usize;
                    rf.mfmv[nm] = MfmvRef {
                        reference: ref1 as u8,
                        tgt: -1,
                        dir: 1,
                    };
                    rf.n_mfmvs += 1;
                    ref_done[ref1 as usize][1] = 1;
                    if rf.n_mfmvs == 3 {
                        break 'adj;
                    }
                }
            }

            if rf.n_mfmvs < 3 && first_fut > 0 {
                let r = order[first_fut - 1] as usize;
                if ref_done[r][0] == 0 {
                    let nm = rf.n_mfmvs as usize;
                    rf.mfmv[nm] = MfmvRef {
                        reference: r as u8,
                        tgt: -1,
                        dir: 0,
                    };
                    rf.n_mfmvs += 1;
                    ref_done[r][0] = 1;
                }
                if rf.n_mfmvs < 3 && first_fut > 1 {
                    let r2 = order[first_fut - 2] as usize;
                    if ref_done[r2][0] == 0 {
                        let nm = rf.n_mfmvs as usize;
                        rf.mfmv[nm] = MfmvRef {
                            reference: r2 as u8,
                            tgt: -1,
                            dir: 0,
                        };
                        rf.n_mfmvs += 1;
                        ref_done[r2][0] = 1;
                    }
                }
            }

            // The root of the order (index 0) isn't projected.
            for n_idx in (1..topo_cnt as usize).rev() {
                let r = topo_order[n_idx] as usize;
                // a same-POC ref is on side 0
                let dir = (rf.pocdiff[r] > 0) as usize;
                if ref_done[r][dir] == 0 {
                    let nm = rf.n_mfmvs as usize;
                    rf.mfmv[nm] = MfmvRef {
                        reference: r as u8,
                        tgt: -1,
                        dir: dir as u8,
                    };
                    rf.n_mfmvs += 1;
                    ref_done[r][dir] = 1;
                    if rf.n_mfmvs == 4 {
                        break;
                    }
                }
                if ref_done[r][1 - dir] == 0 {
                    let nm = rf.n_mfmvs as usize;
                    rf.mfmv[nm] = MfmvRef {
                        reference: r as u8,
                        tgt: -1,
                        dir: (1 - dir) as u8,
                    };
                    rf.n_mfmvs += 1;
                    ref_done[r][1 - dir] = 1;
                    if rf.n_mfmvs == 4 {
                        break;
                    }
                }
            }

            for n in 0..7 {
                if ref_done[n][0] != 0 || ref_done[n][1] != 0 {
                    rf.mfmv_mask |= 1 << n;
                }
            }

            // reduced_ref_frame_mvs_mode projects only the first selected
            // reference combination (AVM caps process_count to 1).
            if seq_hdr.reduced_ref_frame_mvs_mode != 0 {
                rf.n_mfmvs = imin(rf.n_mfmvs, 1);
            }

            for n in 0..rf.n_mfmvs as usize {
                let rpoc = ref_poc[rf.mfmv[n].reference as usize] as i32;
                let diff1 = get_poc_diff(nbits, rpoc, frm_hdr.frame_offset as i32);
                if diff1.abs() > 31 {
                    rf.mfmv_ref2cur[n] = INVALID_REF2CUR;
                } else {
                    rf.mfmv_ref2cur[n] = diff1 as i8;
                    let mcnt = (refcnt[rf.mfmv[n].reference as usize] as usize).min(7);
                    for m in mcnt..7 {
                        rf.mfmv_ref2ref[n][m] = INVALID_REF2REF;
                        rf.mfmv_ref2idx[n][m] = -1;
                    }
                    for m in 0..mcnt {
                        let rrpoc = ref_ref_poc[rf.mfmv[n].reference as usize][m] as i32;
                        let diff2 = get_poc_diff(nbits, rpoc, rrpoc);
                        let in_range = ((diff2 + 31) as u32) < 63;
                        rf.mfmv_ref2ref[n][m] = if in_range {
                            diff2 as i8
                        } else {
                            INVALID_REF2REF
                        };
                        // refs at the same POC as the projected ref have no
                        // trajectory endpoint (overlays, inter-layer refs)
                        let mut l = n_refs;
                        if diff2 != 0 {
                            l = 0;
                            while l < n_refs {
                                if rrpoc == ref_poc[l] as i32 {
                                    break;
                                }
                                l += 1;
                            }
                        }
                        rf.mfmv_ref2idx[n][m] = if l == n_refs { -1 } else { l as i8 };
                        let d1 = rf.mfmv_ref2cur[n] as i32;
                        let d2 = if in_range { diff2 } else { 0 };
                        let dv = DIV_MULT[imin(d2.abs(), 31) as usize] as i32;
                        rf.mfmv_ref2sf[n][m][0] = imin(d1.abs(), 31) * dv;
                        if (d1 < 0) ^ (d2 < 0) {
                            rf.mfmv_ref2sf[n][m][0] *= -1;
                        }
                        let d3 = d1 - d2;
                        rf.mfmv_ref2sf[n][m][1] = imin(d3.abs(), 31) * dv;
                        if (d3 < 0) ^ (d2 > 0) {
                            rf.mfmv_ref2sf[n][m][1] *= -1;
                        }
                    }
                }
            }
        }
    }

    rf.use_ref_frame_mvs = if rf.n_mfmvs > 0 { 1 } else { 0 };
    Ok(())
}

pub(crate) fn tile_sbrow_init(
    rt: &mut Tile,
    rf: &Frame,
    tile_col_start4: i32,
    tile_col_end4: i32,
    tile_row_start4: i32,
    tile_row_end4: i32,
    row8: i32,
    mut tile_row_idx: i32,
) {
    if !rf.have_threading {
        tile_row_idx = 0;
    }
    let off1 = rf.rp_stride * tile_row_idx as isize;
    let sbsz8 = rf.sbsz >> 1;
    let mut off2 = sbsz8 as isize * off1;
    let off3 = if rf.have_frame_threading {
        // `row8` is the superblock row's first 8x8 row in the frame.
        off2 = row8 as isize * rf.rp_stride;
        off2
    } else {
        let above = RP_PROJ_ROWS_ABOVE as isize;
        (sbsz8 as isize + above) * off1 + above * rf.rp_stride
    };
    rt.rp_proj_off = off3 as usize;
    rt.rp_traj_off = off2 as usize;
    rt.ra_off = off1 as usize;
    rt.tile_row.start = tile_row_start4;
    rt.tile_row.end = imin(tile_row_end4, rf.ih4);
    rt.tile_col.start = tile_col_start4;
    rt.tile_col.end = imin(tile_col_end4, rf.iw4);
    rt.bank.size = [0; 9];
    rt.bank.idx = [0; 9];
    rt.warp.size = [0; 7];
    rt.warp.idx = [0; 7];
}

pub(crate) fn reset_sb(
    rt: &mut Tile,
    sbsz: i32,
    refmv_bank: bool,
    is_key_or_intra: bool,
    tip_frame_mode: u8,
    by: i32,
    bx: i32,
) {
    let y_start = (by & 63) as usize;
    let x_start = (bx & 127) as usize;
    let (invalid_mv, no_ref) = (Mv::from_xy(INVALID_MV, 0), RefPair::from_pair(-1));
    for y in y_start..y_start + sbsz as usize {
        for b in &mut rt.r[y * 128 + x_start..][..sbsz as usize] {
            b.mv[0] = invalid_mv;
            b.reference = no_ref;
        }
    }

    if refmv_bank {
        rt.bank.hits[0] = 0;
        rt.bank.hits[1] = 0;
        rt.bank.avail = 0;
    }

    rt.warp.hits = 0;

    let tile_row_start = rt.tile_row.start;
    if by == tile_row_start || is_key_or_intra || tip_frame_mode == 2 {
        return;
    }

    let end_x4 = imin(bx + sbsz, rt.tile_col.end);
    let ra_off = rt.ra_off;
    let ra = &rt.ra;
    let bank = &mut rt.bank;
    let warp = &mut rt.warp;

    let mut x = bx;
    let mut hits = 0;
    while x < end_x4 {
        let r = &ra[ra_off + (x >> 1) as usize];
        let sz4 = crate::tables::BLOCK_DIMENSIONS[r.bs as usize][0] as i32;
        if r.mv[0].y() != INVALID_MV {
            if refmv_bank {
                let rp = r.reference;
                let mvs = if r.mf & 2 != 0 { &r.lmv } else { &r.mv };
                mv_bank_add_inner(bank, rp, mvs, r.mf >> 2);
            }
            if r.mf & 2 != 0 {
                let wmp = WarpedMotionParams {
                    wm_type: WarpedMotionType::from_raw(r.warp_type),
                    matrix: r.m,
                    ..WarpedMotionParams::default()
                };
                if wmp.wm_type != WarpedMotionType::Invalid {
                    warp_bank_add(warp, &wmp, r.reference.ref_at(0) as usize);
                }
            }
            hits += 1;
            if hits == 4 {
                break;
            }
        }
        x += sz4;
    }
}

pub(crate) fn save_tmvs(
    r: &[Block; 8192],
    ra: &mut [Block],
    ra_tl: &mut Block,
    col_start8: i32,
    mut col_end8: i32,
    _row_start8: i32,
    mut row_end8: i32,
    ih8: i32,
    iw8: i32,
) {
    debug_assert!(_row_start8 >= 0);
    row_end8 = imin(row_end8, ih8);
    col_end8 = imin(col_end8, iw8);

    let b_off = (((row_end8 - 1) & 31) * 2 + 1) as usize * 128;
    *ra_tl = ra[(col_end8 - 1) as usize];
    for x in col_start8..col_end8 {
        ra[x as usize] = r[b_off + ((x * 2) & 127) as usize];
    }
}

pub(crate) fn splat_warpmv_scalar(
    s_dst: &mut [Block],
    s_src: &mut Block,
    mut t_dst: Option<&mut [TemporalBlock]>,
    t_stride: isize,
    t_src: &mut TemporalBlock,
    mut mvy: i64,
    mut mvx: i64,
    mat: &WarpedMotionParams,
    bw4: i32,
    mut bh4: i32,
) {
    debug_assert!(bw4 > 1 && bh4 > 1);
    let mut s_off = 0usize;
    let mut t_off = 0usize;
    s_src.oy4 = 0;
    while bh4 > 0 {
        let mut mvxi = mvx;
        let mut mvyi = mvy;
        s_src.ox4 = 0;
        let mut x = 0i32;
        while x < bw4 {
            let warpmv = Mv {
                c: MvXY {
                    y: iclip(
                        apply_sign64((mvyi.abs() + 4096) >> 13, mvyi),
                        -0xffff,
                        0xffff,
                    ),
                    x: iclip(
                        apply_sign64((mvxi.abs() + 4096) >> 13, mvxi),
                        -0xffff,
                        0xffff,
                    ),
                },
            };
            if s_src.mf & 2 != 0 {
                s_src.mv[0] = warpmv;
            }
            let qmv = quantize_mv(warpmv);
            t_src.mv = TemporalBlockMv::from_mvs(qmv, qmv);
            s_dst[s_off + x as usize] = *s_src;
            s_src.ox4 += 1;
            s_dst[s_off + x as usize + 1] = *s_src;
            s_src.oy4 += 1;
            s_dst[s_off + x as usize + 129] = *s_src;
            s_src.ox4 -= 1;
            s_dst[s_off + x as usize + 128] = *s_src;
            s_src.oy4 -= 1;
            if let Some(ref mut td) = t_dst.as_deref_mut() {
                let ti = t_off + (x >> 1) as usize;
                let n = t_src.mv.packed();
                td[ti].mv = TemporalBlockMv::from_packed(n);
                td[ti].reference = RefPair::from_pair(if n == INVALID_TRAJ as u32 * 0x10001 {
                    -1
                } else {
                    t_src.reference.pair()
                });
            }
            mvxi += (mat.matrix[2] as i64 - 0x10000) * 8;
            mvyi += mat.matrix[4] as i64 * 8;
            s_src.ox4 += 2;
            x += 2;
        }
        mvx += mat.matrix[3] as i64 * 8;
        mvy += (mat.matrix[5] as i64 - 0x10000) * 8;
        s_off += 2 * 128;
        t_off = (t_off as isize + t_stride) as usize;
        s_src.oy4 += 2;
        bh4 -= 2;
    }
}

pub(crate) fn splat_comp_warpmv(
    s_dst: &mut [Block],
    s_src: &mut Block,
    mut t_dst: Option<&mut [TemporalBlock]>,
    t_stride: isize,
    t_src: &mut TemporalBlock,
    mut mvy1: i64,
    mut mvx1: i64,
    mut mvy2: i64,
    mut mvx2: i64,
    wm1: &WarpedMotionParams,
    wm2: &WarpedMotionParams,
    bw4: i32,
    mut bh4: i32,
    t_swap: usize,
    mask: Option<&[u8]>,
    w_swap: i32,
) {
    debug_assert!(bw4 > 1 && bh4 > 1);
    let mut s_off = 0usize;
    let mut t_off = 0usize;
    let mut mask_off = 0usize;
    s_src.oy4 = 0;
    while bh4 > 0 {
        let mut mvxi1 = mvx1;
        let mut mvyi1 = mvy1;
        let mut mvxi2 = mvx2;
        let mut mvyi2 = mvy2;
        s_src.ox4 = 0;
        let mut x = 0i32;
        while x < bw4 {
            let warpmv1 = Mv {
                c: MvXY {
                    y: iclip(
                        apply_sign64((mvyi1.abs() + 4096) >> 13, mvyi1),
                        -0xffff,
                        0xffff,
                    ),
                    x: iclip(
                        apply_sign64((mvxi1.abs() + 4096) >> 13, mvxi1),
                        -0xffff,
                        0xffff,
                    ),
                },
            };
            if s_src.mf & 2 != 0 {
                s_src.mv[0] = warpmv1;
            }
            t_src.mv.set_mv(t_swap, quantize_mv(warpmv1));
            let warpmv2 = Mv {
                c: MvXY {
                    y: iclip(
                        apply_sign64((mvyi2.abs() + 4096) >> 13, mvyi2),
                        -0xffff,
                        0xffff,
                    ),
                    x: iclip(
                        apply_sign64((mvxi2.abs() + 4096) >> 13, mvxi2),
                        -0xffff,
                        0xffff,
                    ),
                },
            };
            if s_src.mf & 2 != 0 {
                s_src.mv[1] = warpmv2;
            }
            t_src.mv.set_mv(1 - t_swap, quantize_mv(warpmv2));
            if let Some(m) = mask {
                let d = m[mask_off + (x >> 1) as usize] as i32;
                if d != 2 {
                    t_src
                        .mv
                        .set_mv((d ^ w_swap) as usize, QMv::from_packed(INVALID_TRAJ));
                }
            }
            s_dst[s_off + x as usize] = *s_src;
            s_src.ox4 += 1;
            s_dst[s_off + x as usize + 1] = *s_src;
            s_src.oy4 += 1;
            s_dst[s_off + x as usize + 129] = *s_src;
            s_src.ox4 -= 1;
            s_dst[s_off + x as usize + 128] = *s_src;
            s_src.oy4 -= 1;
            if let Some(ref mut td) = t_dst.as_deref_mut() {
                let ti = t_off + (x >> 1) as usize;
                let mv0n = t_src.mv.mv_at(0).packed();
                let mv1n = t_src.mv.mv_at(1).packed();
                if mv0n == INVALID_TRAJ {
                    if mv1n == INVALID_TRAJ {
                        td[ti].reference = RefPair::from_pair(-1);
                    } else {
                        td[ti].mv = TemporalBlockMv::from_packed(mv1n as u32 * 0x10001);
                        td[ti].reference =
                            RefPair::from_pair((t_src.reference.r1() as u8 as i16) * 0x101);
                    }
                } else if mv1n == INVALID_TRAJ {
                    td[ti].mv = TemporalBlockMv::from_packed(mv0n as u32 * 0x10001);
                    td[ti].reference =
                        RefPair::from_pair((t_src.reference.r0() as u8 as i16) * 0x101);
                } else {
                    td[ti] = *t_src;
                }
            }
            mvxi1 += (wm1.matrix[2] as i64 - 0x10000) * 8;
            mvyi1 += wm1.matrix[4] as i64 * 8;
            mvxi2 += (wm2.matrix[2] as i64 - 0x10000) * 8;
            mvyi2 += wm2.matrix[4] as i64 * 8;
            s_src.ox4 += 2;
            x += 2;
        }
        mvx1 += wm1.matrix[3] as i64 * 8;
        mvy1 += (wm1.matrix[5] as i64 - 0x10000) * 8;
        mvx2 += wm2.matrix[3] as i64 * 8;
        mvy2 += (wm2.matrix[5] as i64 - 0x10000) * 8;
        if mask.is_some() {
            mask_off += (bw4 >> 1) as usize;
        }
        s_off += 2 * 128;
        t_off = (t_off as isize + t_stride) as usize;
        s_src.oy4 += 2;
        bh4 -= 2;
    }
}

#[cfg(test)]
mod projection_tests {
    use super::*;

    #[test]
    fn temporal_projection_pairs_each_vector_with_its_reference() {
        let mut rf = Frame {
            iw8: 8,
            ih8: 8,
            sbsz: 16,
            mfmv_sbsz8: 8,
            mfmv_edge: 4,
            mfmv_k_shift: 3,
            n_mfmvs: 1,
            rp_stride: 8,
            have_frame_threading: true,
            rp_proj: vec![SnglMvBlock::default(); 64],
            ..Frame::default()
        };
        rf.rp_ref[0] = vec![
            TemporalBlock {
                reference: RefPair::from_refs(-1, -1),
                ..TemporalBlock::default()
            };
            64
        ];
        rf.rp_ref[0][3 * 8 + 3] = TemporalBlock {
            reference: RefPair::from_refs(0, 1),
            mv: TemporalBlockMv::from_mvs(
                quantize_mv(Mv::from_xy(0, 64)),
                quantize_mv(Mv::from_xy(64, -128)),
            ),
        };
        rf.mfmv_ref2ref[0][0] = 1;
        rf.mfmv_ref2ref[0][1] = -2;
        rf.mfmv_ref2sf[0][0][0] = 1 << 14;
        rf.mfmv_ref2sf[0][1][0] = -(1 << 14);

        for (dir, pos, reference, dy, dx) in [(0, 3 * 8 + 4, 1, 0, 64), (1, 2 * 8 + 5, 2, -64, 128)]
        {
            rf.mfmv[0].dir = dir;
            load_tmvs(&mut rf, 0, 0, 8, 0, 8, false, 0, false, 1, 2);
            let b = rf.rp_proj[pos];
            assert_eq!((b.reference, b.mv.y(), b.mv.x()), (reference, dy, dx));
            assert_eq!(
                rf.rp_proj.iter().filter(|b| b.mv.y() != INVALID_MV).count(),
                1
            );
        }
    }

    #[test]
    fn temporal_scale_matches_wide_projection() {
        // Every valid dequantized component and temporal scale factor,
        // including both signs of halfway cases.
        for q in -127..=127 {
            let v = dequantize_mv_comp(q);
            let mv = Mv::from_xy(v, -v);
            for distance in -31..=31 {
                for reciprocal in DIV_MULT {
                    let sf = distance * i32::from(reciprocal);
                    assert_eq!(
                        scale_temporal_mv(mv, sf).bits(),
                        scale_mv(mv, sf).bits(),
                        "q={q}, sf={sf}"
                    );
                }
            }
        }
    }

    #[test]
    fn motion_field_checks_source_against_projected_group() {
        let width = 32;
        let rows = 8;
        let mut rf = Frame {
            iw8: width,
            ih8: rows,
            sbsz: rows * 2,
            mfmv_sbsz8: 8,
            mfmv_edge: 4,
            mfmv_k_shift: 3,
            n_mfmvs: 1,
            rp_stride: width as isize,
            rp_proj: vec![
                SnglMvBlock::default();
                (rows as usize + RP_PROJ_ROWS_ABOVE) * width as usize
            ],
            ..Frame::default()
        };
        rf.mfmv[0].tgt = -1;
        rf.mfmv_ref2cur[0] = 1;
        rf.mfmv_ref2ref[0][0] = 1;
        rf.mfmv_ref2sf[0][0][0] = 1 << 14;
        rf.rp_ref[0] = vec![
            TemporalBlock {
                reference: RefPair::from_refs(-1, -1),
                ..TemporalBlock::default()
            };
            (width * rows) as usize
        ];
        for (x, dx) in [(16, -448), (9, 448)] {
            rf.rp_ref[0][x] = TemporalBlock {
                reference: RefPair::from_refs(0, -1),
                mv: TemporalBlockMv::from_mvs(quantize_mv(Mv::from_xy(0, dx)), QMv::default()),
            };
        }

        load_tmvs(&mut rf, 0, 0, width, 0, rows, false, 0, false, 1, 1);

        let first_row = RP_PROJ_ROWS_ABOVE * width as usize;
        assert_eq!(rf.rp_proj[first_row + 9].mv.x(), -448);
        assert_eq!(rf.rp_proj[first_row + 16].mv.y(), INVALID_MV);
    }
}

#[cfg(test)]
mod splat_simd_matches_scalar_tests {
    use super::*;

    fn key(b: &Block) -> (u8, i8, u8, u8, i32, i32) {
        let mv = b.mv[0].xy();
        (b.bs, b.mf, b.ox4, b.oy4, mv.y, mv.x)
    }

    fn t_key(t: &TemporalBlock) -> (u32, i16) {
        (t.mv.packed(), t.reference.pair())
    }

    #[test]
    fn zeroed_block_rows_are_default() {
        let d = Block::default();
        let r = zeroed_block_rows();
        assert!(
            r.iter()
                .all(|b| key(b) == key(&d) && b.reference.pair() == d.reference.pair())
        );
    }

    /// `s_dst` starts at the block's x offset inside a 128-wide row buffer, so
    /// at the bottom of the buffer the last row pair is a partial chunk.
    #[test]
    fn splat_into_last_rows_matches_scalar() {
        const ROWS: usize = 32;
        let t_stride = 64isize;
        for bw4 in [1i32, 2, 4, 8, 16, 32] {
            for bh4 in [1i32, 2, 4, 8, 16, 32] {
                for x0 in [0usize, 2, 30, 128 - bw4 as usize] {
                    let y0 = ROWS - bh4 as usize;
                    let off = y0 * 128 + x0;
                    let mut src = Block {
                        bs: 7,
                        mf: 2,
                        ..Default::default()
                    };
                    src.mv[0] = Mv {
                        c: MvXY { y: -24, x: 40 },
                    };
                    let t_src = TemporalBlock {
                        mv: TemporalBlockMv::from_packed(0x0102_0304),
                        reference: RefPair::from_pair(5),
                    };
                    let blank = Block {
                        bs: 0xff,
                        ..Default::default()
                    };

                    let mut s0 = vec![blank; ROWS * 128];
                    let mut s1 = s0.clone();
                    let mut t0 = vec![TemporalBlock::default(); 64 * ROWS];
                    let mut t1 = t0.clone();
                    let (mut b0, mut b1) = (src, src);
                    splat_mv_scalar(
                        &mut s0[off..],
                        &mut b0,
                        Some(&mut t0[..]),
                        t_stride,
                        &t_src,
                        bw4,
                        bh4,
                    );
                    splat_mv(
                        &mut s1[off..],
                        &mut b1,
                        Some(&mut t1[..]),
                        t_stride,
                        &t_src,
                        bw4,
                        bh4,
                    );
                    for i in 0..s0.len() {
                        assert_eq!(
                            key(&s0[i]),
                            key(&s1[i]),
                            "splat_mv {bw4}x{bh4} x0={x0} at {i}"
                        );
                    }
                    for i in 0..t0.len() {
                        assert_eq!(
                            t_key(&t0[i]),
                            t_key(&t1[i]),
                            "splat_mv tmv {bw4}x{bh4} x0={x0} at {i}"
                        );
                    }
                    assert_eq!((b0.ox4, b0.oy4), (b1.ox4, b1.oy4));

                    if bw4 < 2 || bh4 < 2 {
                        continue;
                    }
                    let mat = WarpedMotionParams::default();
                    let mut s0 = vec![blank; ROWS * 128];
                    let mut s1 = s0.clone();
                    let mut t0 = vec![TemporalBlock::default(); 64 * ROWS];
                    let mut t1 = t0.clone();
                    let (mut b0, mut b1) = (src, src);
                    let (mut ts0, mut ts1) = (t_src, t_src);
                    splat_warpmv_scalar(
                        &mut s0[off..],
                        &mut b0,
                        Some(&mut t0[..]),
                        t_stride,
                        &mut ts0,
                        1 << 16,
                        -(1 << 15),
                        &mat,
                        bw4,
                        bh4,
                    );
                    splat_warpmv(
                        &mut s1[off..],
                        &mut b1,
                        Some(&mut t1[..]),
                        t_stride,
                        &mut ts1,
                        1 << 16,
                        -(1 << 15),
                        &mat,
                        bw4,
                        bh4,
                    );
                    for i in 0..s0.len() {
                        assert_eq!(
                            key(&s0[i]),
                            key(&s1[i]),
                            "splat_warpmv {bw4}x{bh4} x0={x0} at {i}"
                        );
                    }
                    for i in 0..t0.len() {
                        assert_eq!(
                            t_key(&t0[i]),
                            t_key(&t1[i]),
                            "splat_warpmv tmv {bw4}x{bh4} x0={x0} at {i}"
                        );
                    }
                }
            }
        }
    }
}
