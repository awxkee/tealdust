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

#[inline]
pub(crate) fn compound_tmp_len(w: usize, h: usize) -> usize {
    (w * h).next_multiple_of(16)
}

#[inline]
pub(crate) fn inter_bilin_8bpc_tmp_len(w: usize, h: usize, mx: i32, my: i32) -> usize {
    if mx != 0 && my != 0 {
        w.next_multiple_of(16).max(64) * (h + 1)
    } else {
        0
    }
}

#[inline]
pub(crate) fn inter_8tap_8bpc_tmp_len(
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    filter_type: i32,
) -> usize {
    if crate::mc::get_h_filter(mx, filter_type, w).is_some()
        && crate::mc::get_v_filter(my, filter_type, h).is_some()
    {
        w.next_multiple_of(16).max(64) * (h + 7)
    } else {
        0
    }
}

#[inline]
pub(crate) fn inter_bilin_hbd_tmp_len(w: usize, h: usize, mx: i32, my: i32) -> usize {
    if mx != 0 && my != 0 {
        w.next_multiple_of(16).max(64) * (h + 1)
    } else {
        0
    }
}

#[inline]
pub(crate) fn inter_8tap_hbd_tmp_len(
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    filter_type: i32,
) -> usize {
    if crate::mc::get_h_filter(mx, filter_type, w).is_some()
        && crate::mc::get_v_filter(my, filter_type, h).is_some()
    {
        w.next_multiple_of(16).max(64) * (h + 7)
    } else {
        0
    }
}

#[inline]
fn inter_tmp(scratch: &mut Vec<i16>, len: usize) -> &mut [i16] {
    if scratch.len() < len {
        scratch.resize(len, 0);
    }
    &mut scratch[..len]
}

pub(crate) type PutBilinHbdFn =
    unsafe fn(&mut [u16], usize, &[u16], usize, usize, usize, i32, i32, u8, &mut [i16]);

#[allow(clippy::too_many_arguments)]
pub(crate) fn put_bilin_hbd_scalar(
    dst: &mut [u16],
    dst_stride: usize,
    src: &[u16],
    src_stride: usize,
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    bitdepth: u8,
    _mid_scratch: &mut [i16],
) {
    crate::mc::put_bilin_scalar(
        <crate::pixel::BitDepth16 as crate::pixel::BitDepth>::new(bitdepth),
        dst,
        dst_stride,
        src,
        src_stride,
        w,
        h,
        mx,
        my,
    );
}

static PUT_BILIN_HBD: OnceLock<PutBilinHbdFn> = OnceLock::new();

#[inline]
pub(crate) fn resolve_put_bilin_hbd() -> PutBilinHbdFn {
    *PUT_BILIN_HBD.get_or_init(|| {
        let mut _f = put_bilin_hbd_scalar as PutBilinHbdFn;
        #[cfg(target_arch = "aarch64")]
        {
            _f = crate::neon::put_bilin_hbd_neon as PutBilinHbdFn;
        }
        #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "sse"))]
        {
            if std::is_x86_feature_detected!("sse4.1") {
                _f = crate::sse::put_bilin_hbd_sse41 as PutBilinHbdFn;
            }
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                _f = crate::avx::put_bilin_hbd_avx2 as PutBilinHbdFn;
            }
        }
        _f
    })
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn put_bilin_hbd_with_scratch(
    dst: &mut [u16],
    dst_stride: usize,
    src: &[u16],
    src_stride: usize,
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    bitdepth: u8,
    scratch: &mut Vec<i16>,
) {
    let mid = inter_tmp(scratch, inter_bilin_hbd_tmp_len(w, h, mx, my));
    unsafe {
        resolve_put_bilin_hbd()(
            dst, dst_stride, src, src_stride, w, h, mx, my, bitdepth, mid,
        )
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn put_bilin_hbd(
    dst: &mut [u16],
    dst_stride: usize,
    src: &[u16],
    src_stride: usize,
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    bitdepth: u8,
) {
    let mut scratch = Vec::new();
    put_bilin_hbd_with_scratch(
        dst,
        dst_stride,
        src,
        src_stride,
        w,
        h,
        mx,
        my,
        bitdepth,
        &mut scratch,
    );
}

pub(crate) type PrepBilinHbdFn =
    unsafe fn(&mut [i16], usize, &[u16], usize, usize, usize, i32, i32, u8, &mut [i16]);

#[allow(clippy::too_many_arguments)]
pub(crate) fn prep_bilin_hbd_scalar(
    tmp: &mut [i16],
    tmp_stride: usize,
    src: &[u16],
    src_stride: usize,
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    bitdepth: u8,
    _mid_scratch: &mut [i16],
) {
    crate::mc::prep_bilin_scalar(
        <crate::pixel::BitDepth16 as crate::pixel::BitDepth>::new(bitdepth),
        tmp,
        tmp_stride,
        src,
        src_stride,
        w,
        h,
        mx,
        my,
    );
}

static PREP_BILIN_HBD: OnceLock<PrepBilinHbdFn> = OnceLock::new();

#[inline]
pub(crate) fn resolve_prep_bilin_hbd() -> PrepBilinHbdFn {
    *PREP_BILIN_HBD.get_or_init(|| {
        let mut _f = prep_bilin_hbd_scalar as PrepBilinHbdFn;
        #[cfg(target_arch = "aarch64")]
        {
            _f = crate::neon::prep_bilin_hbd_neon as PrepBilinHbdFn;
        }
        #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "sse"))]
        {
            if std::is_x86_feature_detected!("sse4.1") {
                _f = crate::sse::prep_bilin_hbd_sse41 as PrepBilinHbdFn;
            }
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                _f = crate::avx::prep_bilin_hbd_avx2 as PrepBilinHbdFn;
            }
        }
        _f
    })
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn prep_bilin_hbd_with_scratch(
    tmp: &mut [i16],
    tmp_stride: usize,
    src: &[u16],
    src_stride: usize,
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    bitdepth: u8,
    scratch: &mut Vec<i16>,
) {
    let mid = inter_tmp(scratch, inter_bilin_hbd_tmp_len(w, h, mx, my));
    unsafe {
        resolve_prep_bilin_hbd()(
            tmp, tmp_stride, src, src_stride, w, h, mx, my, bitdepth, mid,
        )
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn prep_bilin_hbd(
    tmp: &mut [i16],
    tmp_stride: usize,
    src: &[u16],
    src_stride: usize,
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    bitdepth: u8,
) {
    let mut scratch = Vec::new();
    prep_bilin_hbd_with_scratch(
        tmp,
        tmp_stride,
        src,
        src_stride,
        w,
        h,
        mx,
        my,
        bitdepth,
        &mut scratch,
    );
}

pub(crate) type Put8tapHbdFn =
    unsafe fn(&mut [u16], usize, &[u16], usize, usize, usize, usize, i32, i32, i32, u8, &mut [i16]);

#[allow(clippy::too_many_arguments)]
pub(crate) fn put_8tap_hbd_scalar(
    dst: &mut [u16],
    dst_stride: usize,
    src: &[u16],
    src_off: usize,
    src_stride: usize,
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    filter_type: i32,
    bitdepth: u8,
    _mid_scratch: &mut [i16],
) {
    crate::mc::put_8tap_scalar(
        <crate::pixel::BitDepth16 as crate::pixel::BitDepth>::new(bitdepth),
        dst,
        dst_stride,
        src,
        src_off,
        src_stride,
        w,
        h,
        mx,
        my,
        filter_type,
    );
}

static PUT_8TAP_HBD: OnceLock<Put8tapHbdFn> = OnceLock::new();

#[inline]
pub(crate) fn resolve_put_8tap_hbd() -> Put8tapHbdFn {
    *PUT_8TAP_HBD.get_or_init(|| {
        let mut _f = put_8tap_hbd_scalar as Put8tapHbdFn;
        #[cfg(target_arch = "aarch64")]
        {
            _f = crate::neon::put_8tap_hbd_neon as Put8tapHbdFn;
        }
        #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "sse"))]
        {
            if std::is_x86_feature_detected!("sse4.1") {
                _f = crate::sse::put_8tap_hbd_sse41 as Put8tapHbdFn;
            }
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                _f = crate::avx::put_8tap_hbd_avx2 as Put8tapHbdFn;
            }
        }
        _f
    })
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn put_8tap_hbd_with_scratch(
    dst: &mut [u16],
    dst_stride: usize,
    src: &[u16],
    src_off: usize,
    src_stride: usize,
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    filter_type: i32,
    bitdepth: u8,
    scratch: &mut Vec<i16>,
) {
    let mid = inter_tmp(scratch, inter_8tap_hbd_tmp_len(w, h, mx, my, filter_type));
    unsafe {
        resolve_put_8tap_hbd()(
            dst,
            dst_stride,
            src,
            src_off,
            src_stride,
            w,
            h,
            mx,
            my,
            filter_type,
            bitdepth,
            mid,
        )
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn put_8tap_hbd(
    dst: &mut [u16],
    dst_stride: usize,
    src: &[u16],
    src_off: usize,
    src_stride: usize,
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    filter_type: i32,
    bitdepth: u8,
) {
    let mut scratch = Vec::new();
    put_8tap_hbd_with_scratch(
        dst,
        dst_stride,
        src,
        src_off,
        src_stride,
        w,
        h,
        mx,
        my,
        filter_type,
        bitdepth,
        &mut scratch,
    );
}

pub(crate) type Prep8tapHbdFn =
    unsafe fn(&mut [i16], usize, &[u16], usize, usize, usize, usize, i32, i32, i32, u8, &mut [i16]);

#[allow(clippy::too_many_arguments)]
pub(crate) fn prep_8tap_hbd_scalar(
    tmp: &mut [i16],
    tmp_stride: usize,
    src: &[u16],
    src_off: usize,
    src_stride: usize,
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    filter_type: i32,
    bitdepth: u8,
    _mid_scratch: &mut [i16],
) {
    crate::mc::prep_8tap_scalar(
        <crate::pixel::BitDepth16 as crate::pixel::BitDepth>::new(bitdepth),
        tmp,
        tmp_stride,
        src,
        src_off,
        src_stride,
        w,
        h,
        mx,
        my,
        filter_type,
    );
}

static PREP_8TAP_HBD: OnceLock<Prep8tapHbdFn> = OnceLock::new();

#[inline]
pub(crate) fn resolve_prep_8tap_hbd() -> Prep8tapHbdFn {
    *PREP_8TAP_HBD.get_or_init(|| {
        let mut _f = prep_8tap_hbd_scalar as Prep8tapHbdFn;
        #[cfg(target_arch = "aarch64")]
        {
            _f = crate::neon::prep_8tap_hbd_neon as Prep8tapHbdFn;
        }
        #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "sse"))]
        {
            if std::is_x86_feature_detected!("sse4.1") {
                _f = crate::sse::prep_8tap_hbd_sse41 as Prep8tapHbdFn;
            }
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                _f = crate::avx::prep_8tap_hbd_avx2 as Prep8tapHbdFn;
            }
        }
        _f
    })
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn prep_8tap_hbd_with_scratch(
    tmp: &mut [i16],
    tmp_stride: usize,
    src: &[u16],
    src_off: usize,
    src_stride: usize,
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    filter_type: i32,
    bitdepth: u8,
    scratch: &mut Vec<i16>,
) {
    let mid = inter_tmp(scratch, inter_8tap_hbd_tmp_len(w, h, mx, my, filter_type));
    unsafe {
        resolve_prep_8tap_hbd()(
            tmp,
            tmp_stride,
            src,
            src_off,
            src_stride,
            w,
            h,
            mx,
            my,
            filter_type,
            bitdepth,
            mid,
        )
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn prep_8tap_hbd(
    tmp: &mut [i16],
    tmp_stride: usize,
    src: &[u16],
    src_off: usize,
    src_stride: usize,
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    filter_type: i32,
    bitdepth: u8,
) {
    let mut scratch = Vec::new();
    prep_8tap_hbd_with_scratch(
        tmp,
        tmp_stride,
        src,
        src_off,
        src_stride,
        w,
        h,
        mx,
        my,
        filter_type,
        bitdepth,
        &mut scratch,
    );
}

pub(crate) type PutBilin8bpcFn =
    unsafe fn(&mut [u8], usize, &[u8], usize, usize, usize, i32, i32, &mut [i16]);
pub(crate) type PrepBilin8bpcFn =
    unsafe fn(&mut [i16], usize, &[u8], usize, usize, usize, i32, i32, &mut [i16]);

#[allow(clippy::too_many_arguments)]
pub(crate) fn put_bilin_8bpc_scalar_dispatch(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    _mid_scratch: &mut [i16],
) {
    crate::mc::put_bilin_8bpc(dst, dst_stride, src, src_stride, w, h, mx, my);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prep_bilin_8bpc_scalar_dispatch(
    tmp: &mut [i16],
    tmp_stride: usize,
    src: &[u8],
    src_stride: usize,
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    _mid_scratch: &mut [i16],
) {
    crate::mc::prep_bilin_8bpc(tmp, tmp_stride, src, src_stride, w, h, mx, my);
}

static PUT_BILIN_8BPC: OnceLock<PutBilin8bpcFn> = OnceLock::new();
static PREP_BILIN_8BPC: OnceLock<PrepBilin8bpcFn> = OnceLock::new();

#[inline]
pub(crate) fn resolve_put_bilin_8bpc() -> PutBilin8bpcFn {
    *PUT_BILIN_8BPC.get_or_init(|| {
        let mut _f = put_bilin_8bpc_scalar_dispatch as PutBilin8bpcFn;
        #[cfg(target_arch = "aarch64")]
        {
            _f = crate::neon::put_bilin_8bpc_neon as PutBilin8bpcFn;
        }
        #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "sse"))]
        {
            if std::is_x86_feature_detected!("sse4.1") {
                _f = put_bilin_8bpc_scalar_dispatch as PutBilin8bpcFn;
            }
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                _f = crate::avx::put_bilin_8bpc_avx2 as PutBilin8bpcFn;
            }
        }
        _f
    })
}

#[inline]
pub(crate) fn resolve_prep_bilin_8bpc() -> PrepBilin8bpcFn {
    *PREP_BILIN_8BPC.get_or_init(|| {
        let mut _f = prep_bilin_8bpc_scalar_dispatch as PrepBilin8bpcFn;
        #[cfg(target_arch = "aarch64")]
        {
            _f = crate::neon::prep_bilin_8bpc_neon as PrepBilin8bpcFn;
        }
        #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "sse"))]
        {
            if std::is_x86_feature_detected!("sse4.1") {
                _f = prep_bilin_8bpc_scalar_dispatch as PrepBilin8bpcFn;
            }
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                _f = crate::avx::prep_bilin_8bpc_avx2 as PrepBilin8bpcFn;
            }
        }
        _f
    })
}

pub(crate) type Put8tap8bpcFn =
    unsafe fn(&mut [u8], usize, &[u8], usize, usize, usize, usize, i32, i32, i32, &mut [i16]);
pub(crate) type Prep8tap8bpcFn =
    unsafe fn(&mut [i16], usize, &[u8], usize, usize, usize, usize, i32, i32, i32, &mut [i16]);

#[allow(clippy::too_many_arguments)]
pub(crate) fn put_8tap_8bpc_scalar_dispatch(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    filter_type: i32,
    _mid_scratch: &mut [i16],
) {
    crate::mc::put_8tap_8bpc(
        dst,
        dst_stride,
        src,
        src_off,
        src_stride,
        w,
        h,
        mx,
        my,
        filter_type,
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prep_8tap_8bpc_scalar_dispatch(
    tmp: &mut [i16],
    tmp_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    filter_type: i32,
    _mid_scratch: &mut [i16],
) {
    crate::mc::prep_8tap_8bpc(
        tmp,
        tmp_stride,
        src,
        src_off,
        src_stride,
        w,
        h,
        mx,
        my,
        filter_type,
    );
}

static PUT_8TAP_8BPC: OnceLock<Put8tap8bpcFn> = OnceLock::new();
static PREP_8TAP_8BPC: OnceLock<Prep8tap8bpcFn> = OnceLock::new();

#[inline]
pub(crate) fn resolve_put_8tap_8bpc() -> Put8tap8bpcFn {
    *PUT_8TAP_8BPC.get_or_init(|| {
        let mut _f = put_8tap_8bpc_scalar_dispatch as Put8tap8bpcFn;
        #[cfg(target_arch = "aarch64")]
        {
            _f = crate::neon::put_8tap_8bpc_neon as Put8tap8bpcFn;
        }
        #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "sse"))]
        {
            if std::is_x86_feature_detected!("sse4.1") {
                _f = put_8tap_8bpc_scalar_dispatch as Put8tap8bpcFn;
            }
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                _f = crate::avx::put_8tap_8bpc_avx2 as Put8tap8bpcFn;
            }
        }
        _f
    })
}

#[inline]
pub(crate) fn resolve_prep_8tap_8bpc() -> Prep8tap8bpcFn {
    *PREP_8TAP_8BPC.get_or_init(|| {
        let mut _f = prep_8tap_8bpc_scalar_dispatch as Prep8tap8bpcFn;
        #[cfg(target_arch = "aarch64")]
        {
            _f = crate::neon::prep_8tap_8bpc_neon as Prep8tap8bpcFn;
        }
        #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "sse"))]
        {
            if std::is_x86_feature_detected!("sse4.1") {
                _f = prep_8tap_8bpc_scalar_dispatch as Prep8tap8bpcFn;
            }
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                _f = crate::avx::prep_8tap_8bpc_avx2 as Prep8tap8bpcFn;
            }
        }
        _f
    })
}

pub(crate) type Warp8Fn = unsafe fn(&mut [u8], usize, &[u8], usize, usize, &[i16; 4], i32, i32);
pub(crate) type Warp8tFn = unsafe fn(&mut [i16], usize, &[u8], usize, usize, &[i16; 4], i32, i32);
pub(crate) type WarpHbdFn =
    unsafe fn(&mut [u16], usize, &[u16], usize, usize, &[i16; 4], i32, i32, u8);
pub(crate) type WarpHbdTfn =
    unsafe fn(&mut [i16], usize, &[u16], usize, usize, &[i16; 4], i32, i32, u8);

#[allow(clippy::too_many_arguments)]
pub(crate) fn warp_affine_8x8_8bpc_scalar(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    src_off: usize,
    abcd: &[i16; 4],
    mx: i32,
    my: i32,
) {
    crate::mc::warp_affine_8x8_8bpc(dst, dst_stride, src, src_stride, src_off, abcd, mx, my);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn warp_affine_8x8t_8bpc_scalar(
    tmp: &mut [i16],
    tmp_stride: usize,
    src: &[u8],
    src_stride: usize,
    src_off: usize,
    abcd: &[i16; 4],
    mx: i32,
    my: i32,
) {
    crate::mc::warp_affine_8x8t_8bpc(tmp, tmp_stride, src, src_stride, src_off, abcd, mx, my);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn warp_affine_8x8_hbd_scalar(
    dst: &mut [u16],
    dst_stride: usize,
    src: &[u16],
    src_stride: usize,
    src_off: usize,
    abcd: &[i16; 4],
    mx: i32,
    my: i32,
    bitdepth: u8,
) {
    crate::mc::warp_affine_8x8(
        <crate::pixel::BitDepth16 as crate::pixel::BitDepth>::new(bitdepth),
        dst,
        dst_stride,
        src,
        src_stride,
        src_off,
        abcd,
        mx,
        my,
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn warp_affine_8x8t_hbd_scalar(
    tmp: &mut [i16],
    tmp_stride: usize,
    src: &[u16],
    src_stride: usize,
    src_off: usize,
    abcd: &[i16; 4],
    mx: i32,
    my: i32,
    bitdepth: u8,
) {
    crate::mc::warp_affine_8x8t(
        <crate::pixel::BitDepth16 as crate::pixel::BitDepth>::new(bitdepth),
        tmp,
        tmp_stride,
        src,
        src_stride,
        src_off,
        abcd,
        mx,
        my,
    );
}

/// 8-bit `w_mask`: dst, dst stride, the two prepared predictions, width,
/// height, mask, mask stride, mask sign, horizontal and vertical subsampling.
pub(crate) type WMask8bpcFn =
    unsafe fn(&mut [u8], usize, &[i16], &[i16], usize, usize, &mut [u8], usize, i32, bool, bool);

static W_MASK_8BPC: OnceLock<WMask8bpcFn> = OnceLock::new();

#[inline]
pub(crate) fn resolve_w_mask_8bpc() -> WMask8bpcFn {
    *W_MASK_8BPC.get_or_init(|| {
        let mut _f = crate::mc::w_mask_8bpc as WMask8bpcFn;
        #[cfg(target_arch = "aarch64")]
        {
            _f = crate::neon::w_mask_8bpc_neon as WMask8bpcFn;
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                _f = crate::avx::w_mask_8bpc_avx2 as WMask8bpcFn;
            }
        }
        _f
    })
}

static WARP_8BPC: OnceLock<Warp8Fn> = OnceLock::new();
static WARP_T_8BPC: OnceLock<Warp8tFn> = OnceLock::new();
static WARP_HBD: OnceLock<WarpHbdFn> = OnceLock::new();
static WARP_T_HBD: OnceLock<WarpHbdTfn> = OnceLock::new();

#[inline]
pub(crate) fn resolve_warp_8bpc() -> Warp8Fn {
    *WARP_8BPC.get_or_init(|| {
        let mut _f = warp_affine_8x8_8bpc_scalar as Warp8Fn;
        #[cfg(target_arch = "aarch64")]
        {
            _f = crate::neon::warp_affine_8x8_8bpc_neon as Warp8Fn;
        }
        #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "sse"))]
        {
            if std::is_x86_feature_detected!("sse4.1") {
                _f = crate::sse::warp_affine_8x8_8bpc_sse41 as Warp8Fn;
            }
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                _f = crate::avx::warp_affine_8x8_8bpc_avx2 as Warp8Fn;
            }
        }
        _f
    })
}

#[inline]
pub(crate) fn resolve_warp_t_8bpc() -> Warp8tFn {
    *WARP_T_8BPC.get_or_init(|| {
        let mut _f = warp_affine_8x8t_8bpc_scalar as Warp8tFn;
        #[cfg(target_arch = "aarch64")]
        {
            _f = crate::neon::warp_affine_8x8t_8bpc_neon as Warp8tFn;
        }
        #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "sse"))]
        {
            if std::is_x86_feature_detected!("sse4.1") {
                _f = crate::sse::warp_affine_8x8t_8bpc_sse41 as Warp8tFn;
            }
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                _f = crate::avx::warp_affine_8x8t_8bpc_avx2 as Warp8tFn;
            }
        }
        _f
    })
}

#[inline]
pub(crate) fn resolve_warp_hbd() -> WarpHbdFn {
    *WARP_HBD.get_or_init(|| {
        let mut _f = warp_affine_8x8_hbd_scalar as WarpHbdFn;
        #[cfg(target_arch = "aarch64")]
        {
            _f = crate::neon::warp_affine_8x8_hbd_neon as WarpHbdFn;
        }
        #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "sse"))]
        {
            if std::is_x86_feature_detected!("sse4.1") {
                _f = crate::sse::warp_affine_8x8_hbd_sse41 as WarpHbdFn;
            }
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                _f = crate::avx::warp_affine_8x8_hbd_avx2 as WarpHbdFn;
            }
        }
        _f
    })
}

#[inline]
pub(crate) fn resolve_warp_t_hbd() -> WarpHbdTfn {
    *WARP_T_HBD.get_or_init(|| {
        let mut _f = warp_affine_8x8t_hbd_scalar as WarpHbdTfn;
        #[cfg(target_arch = "aarch64")]
        {
            _f = crate::neon::warp_affine_8x8t_hbd_neon as WarpHbdTfn;
        }
        #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "sse"))]
        {
            if std::is_x86_feature_detected!("sse4.1") {
                _f = crate::sse::warp_affine_8x8t_hbd_sse41 as WarpHbdTfn;
            }
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                _f = crate::avx::warp_affine_8x8t_hbd_avx2 as WarpHbdTfn;
            }
        }
        _f
    })
}

#[cfg(test)]
mod simd_vs_scalar {
    use super::*;

    #[test]
    fn integer_motion_copies_only_visible_pixels() {
        let exec = crate::exec_context::ExecContext::new();
        let mut scratch = Vec::new();
        for w in [2, 4, 6, 8, 12, 16, 24, 32, 64, 128] {
            for h in [1, 4, 17] {
                for (ss, ds) in [(w, w), (w + 7, w + 3)] {
                    // Misaligned origins and no padding after the last row.
                    let src: Vec<_> = (0..5 + ss * (h - 1) + w).map(|i| (i * 29) as u8).collect();
                    let mut expected = vec![0xa5; 3 + ds * (h - 1) + w];
                    let mut dst = expected.clone();
                    for y in 0..h {
                        expected[3 + y * ds..][..w].copy_from_slice(&src[5 + y * ss..][..w]);
                    }
                    exec.put_bilin_8bpc_with_scratch(
                        &mut dst[3..],
                        ds,
                        &src[5..],
                        ss,
                        w,
                        h,
                        0,
                        0,
                        &mut scratch,
                    );
                    assert_eq!(dst, expected);
                    dst.fill(0xa5);
                    exec.put_8tap_8bpc_with_scratch(
                        &mut dst[3..],
                        ds,
                        &src,
                        5,
                        ss,
                        w,
                        h,
                        0,
                        0,
                        0,
                        &mut scratch,
                    );
                    assert_eq!(dst, expected);
                }
            }
        }
    }

    // Widths cover every SIMD width + remainder path; heights cover the
    // 4-tap (h <= 4) and 8-tap filter selection. Subpel positions sample
    // copy, edge phases and the 64-phase range used by filter -1.
    const W_SIZES: [usize; 11] = [2, 4, 6, 8, 12, 16, 20, 24, 36, 64, 128];
    const H_SIZES: [usize; 4] = [2, 4, 6, 16];
    const SUBPEL: [i32; 6] = [0, 1, 8, 15, 16, 63];
    const PAD: usize = 8;

    fn src_8bpc(stride: usize, rows: usize) -> Vec<u8> {
        let mut seed = 0x1234_5678u32;
        (0..stride * rows)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed >> 24) as u8
            })
            .collect()
    }

    /// The resolved `w_mask` against the scalar one for every chroma layout,
    /// mask sign, block size and both rows of a 4:2:0 pair.
    #[test]
    fn w_mask_resolved_matches_scalar() {
        let mut seed = 0x51ed_270bu32;
        let mut r = |n: u32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) % n
        };
        for &w in &[4usize, 8, 16, 24, 32, 64, 128] {
            for &h in &[2usize, 4, 8, 16, 34] {
                for (ss_hor, ss_ver) in [(false, false), (true, false), (true, true)] {
                    for sign in 0..2 {
                        // Prepared 8-bit predictions: 4 fraction bits, with
                        // some filter overshoot; mostly close, sometimes far.
                        let t1: Vec<i16> = (0..w * h).map(|_| r(4500) as i16 - 200).collect();
                        let t2: Vec<i16> = t1
                            .iter()
                            .map(|&v| {
                                if r(3) == 0 {
                                    r(4500) as i16 - 200
                                } else {
                                    v + r(700) as i16 - 350
                                }
                            })
                            .collect();
                        let (ds, ms) = (w + 5, w + 3);
                        let (mut d0, mut d1) = (vec![9u8; ds * h], vec![9u8; ds * h]);
                        let m0: Vec<u8> = (0..ms * h).map(|_| r(129) as u8).collect();
                        let (mut m1, mut m0) = (m0.clone(), m0);
                        crate::mc::w_mask_8bpc(
                            &mut d0, ds, &t1, &t2, w, h, &mut m0, ms, sign, ss_hor, ss_ver,
                        );
                        unsafe {
                            resolve_w_mask_8bpc()(
                                &mut d1, ds, &t1, &t2, w, h, &mut m1, ms, sign, ss_hor, ss_ver,
                            )
                        };
                        let what = format!("{w}x{h} ss {ss_hor}/{ss_ver} sign {sign}");
                        assert_eq!(d0, d1, "pixels {what}");
                        assert_eq!(m0, m1, "mask {what}");
                    }
                }
            }
        }
    }

    /// Warp kernels against the scalar reference, over affine steps and start
    /// phases spanning the filter table.
    #[test]
    fn warp_resolved_matches_scalar() {
        let mut seed = 0x9e37_79b9u32;
        let mut r = |n: u32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) % n
        };
        let stride = 40;
        let off = 8 * stride + 8;
        for iter in 0..4000 {
            let abcd: [i16; 4] = core::array::from_fn(|_| r(8191) as i16 - 4095);
            let mx = r(80 << 10) as i32 - (40 << 10);
            let my = r(80 << 10) as i32 - (40 << 10);
            let flat = iter % 4 == 0;
            let src8: Vec<u8> = (0..stride * 32)
                .map(|_| if flat { 250 + r(6) } else { r(256) } as u8)
                .collect();
            let (mut a, mut b) = ([0u8; 64], [0u8; 64]);
            let (mut ta, mut tb) = ([0i16; 64], [0i16; 64]);
            unsafe {
                warp_affine_8x8_8bpc_scalar(&mut a, 8, &src8, stride, off, &abcd, mx, my);
                resolve_warp_8bpc()(&mut b, 8, &src8, stride, off, &abcd, mx, my);
                warp_affine_8x8t_8bpc_scalar(&mut ta, 8, &src8, stride, off, &abcd, mx, my);
                resolve_warp_t_8bpc()(&mut tb, 8, &src8, stride, off, &abcd, mx, my);
            }
            assert_eq!(a, b, "warp 8bpc {abcd:?} mx={mx} my={my}");
            assert_eq!(ta, tb, "warp t 8bpc {abcd:?} mx={mx} my={my}");
            for bd in [10u8, 12] {
                let max = 1u32 << bd;
                let src16: Vec<u16> = (0..stride * 32)
                    .map(|_| if flat { max - 1 - r(6) } else { r(max) } as u16)
                    .collect();
                let (mut a, mut b) = ([0u16; 64], [0u16; 64]);
                let (mut ta, mut tb) = ([0i16; 64], [0i16; 64]);
                unsafe {
                    warp_affine_8x8_hbd_scalar(&mut a, 8, &src16, stride, off, &abcd, mx, my, bd);
                    resolve_warp_hbd()(&mut b, 8, &src16, stride, off, &abcd, mx, my, bd);
                    warp_affine_8x8t_hbd_scalar(&mut ta, 8, &src16, stride, off, &abcd, mx, my, bd);
                    resolve_warp_t_hbd()(&mut tb, 8, &src16, stride, off, &abcd, mx, my, bd);
                }
                assert_eq!(a, b, "warp {bd}-bit {abcd:?} mx={mx} my={my}");
                assert_eq!(ta, tb, "warp t {bd}-bit {abcd:?} mx={mx} my={my}");
            }
        }
    }

    #[test]
    fn mc_8bpc_resolved_matches_scalar() {
        let stride = 128 + 2 * PAD;
        let src = src_8bpc(stride, 128 + 2 * PAD);
        let off = PAD * stride + PAD;
        let mut fails = Vec::new();
        for &w in &W_SIZES {
            for &h in &H_SIZES {
                for ts in [w, w + PAD] {
                    let n = ts * (h - 1) + w;
                    for mx in SUBPEL {
                        for my in SUBPEL {
                            let mut mid = vec![0i16; 160 * 160];
                            let bilin = mx < 16 && my < 16;
                            if bilin {
                                let (mut a, mut b) = (vec![0i16; n], vec![0i16; n]);
                                unsafe {
                                    prep_bilin_8bpc_scalar_dispatch(
                                        &mut a[..n],
                                        ts,
                                        &src[off..],
                                        stride,
                                        w,
                                        h,
                                        mx,
                                        my,
                                        &mut mid,
                                    );
                                    resolve_prep_bilin_8bpc()(
                                        &mut b[..n],
                                        ts,
                                        &src[off..],
                                        stride,
                                        w,
                                        h,
                                        mx,
                                        my,
                                        &mut mid,
                                    );
                                }
                                if a != b {
                                    fails.push(format!(
                                        "prep_bilin ts={ts} w={w} h={h} mx={mx} my={my}"
                                    ));
                                }
                                let (mut a, mut b) = (vec![0u8; n], vec![0u8; n]);
                                unsafe {
                                    put_bilin_8bpc_scalar_dispatch(
                                        &mut a[..n],
                                        ts,
                                        &src[off..],
                                        stride,
                                        w,
                                        h,
                                        mx,
                                        my,
                                        &mut mid,
                                    );
                                    resolve_put_bilin_8bpc()(
                                        &mut b[..n],
                                        ts,
                                        &src[off..],
                                        stride,
                                        w,
                                        h,
                                        mx,
                                        my,
                                        &mut mid,
                                    );
                                }
                                if a != b {
                                    fails.push(format!(
                                        "put_bilin ts={ts} w={w} h={h} mx={mx} my={my}"
                                    ));
                                }
                            }
                            for filter in -1..6 {
                                if filter != -1 && (mx > 15 || my > 15) {
                                    continue;
                                }
                                let (mut a, mut b) = (vec![0i16; n], vec![0i16; n]);
                                unsafe {
                                    prep_8tap_8bpc_scalar_dispatch(
                                        &mut a[..n],
                                        ts,
                                        &src,
                                        off,
                                        stride,
                                        w,
                                        h,
                                        mx,
                                        my,
                                        filter,
                                        &mut mid,
                                    );
                                    resolve_prep_8tap_8bpc()(
                                        &mut b[..n],
                                        ts,
                                        &src,
                                        off,
                                        stride,
                                        w,
                                        h,
                                        mx,
                                        my,
                                        filter,
                                        &mut mid,
                                    );
                                }
                                if a != b {
                                    fails.push(format!(
                                        "prep_8tap ts={ts} w={w} h={h} mx={mx} my={my} f={filter}"
                                    ));
                                }
                                let (mut a, mut b) = (vec![0u8; n], vec![0u8; n]);
                                unsafe {
                                    put_8tap_8bpc_scalar_dispatch(
                                        &mut a[..n],
                                        ts,
                                        &src,
                                        off,
                                        stride,
                                        w,
                                        h,
                                        mx,
                                        my,
                                        filter,
                                        &mut mid,
                                    );
                                    resolve_put_8tap_8bpc()(
                                        &mut b[..n],
                                        ts,
                                        &src,
                                        off,
                                        stride,
                                        w,
                                        h,
                                        mx,
                                        my,
                                        filter,
                                        &mut mid,
                                    );
                                }
                                if a != b {
                                    fails.push(format!(
                                        "put_8tap ts={ts} w={w} h={h} mx={mx} my={my} f={filter}"
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(
            fails.is_empty(),
            "{} mismatches, first: {:?}",
            fails.len(),
            &fails[..fails.len().min(12)]
        );
    }

    #[test]
    fn mc_hbd_resolved_matches_scalar() {
        let stride = 128 + 2 * PAD;
        let src: Vec<u16> = src_8bpc(2 * stride, 128 + 2 * PAD)
            .chunks(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]) & 1023)
            .collect();
        let off = PAD * stride + PAD;
        let mut fails = Vec::new();
        for &w in &W_SIZES {
            for &h in &H_SIZES {
                for ts in [w, w + PAD] {
                    let n = ts * (h - 1) + w;
                    for mx in SUBPEL {
                        for my in SUBPEL {
                            let mut mid = vec![0i16; 160 * 160];
                            let bilin = mx < 16 && my < 16;
                            if bilin {
                                let (mut a, mut b) = (vec![0i16; n], vec![0i16; n]);
                                unsafe {
                                    prep_bilin_hbd_scalar(
                                        &mut a[..n],
                                        ts,
                                        &src[off..],
                                        stride,
                                        w,
                                        h,
                                        mx,
                                        my,
                                        10,
                                        &mut mid,
                                    );
                                    resolve_prep_bilin_hbd()(
                                        &mut b[..n],
                                        ts,
                                        &src[off..],
                                        stride,
                                        w,
                                        h,
                                        mx,
                                        my,
                                        10,
                                        &mut mid,
                                    );
                                }
                                if a != b {
                                    fails.push(format!(
                                        "prep_bilin ts={ts} w={w} h={h} mx={mx} my={my}"
                                    ));
                                }
                                let (mut a, mut b) = (vec![0u16; n], vec![0u16; n]);
                                unsafe {
                                    put_bilin_hbd_scalar(
                                        &mut a[..n],
                                        ts,
                                        &src[off..],
                                        stride,
                                        w,
                                        h,
                                        mx,
                                        my,
                                        10,
                                        &mut mid,
                                    );
                                    resolve_put_bilin_hbd()(
                                        &mut b[..n],
                                        ts,
                                        &src[off..],
                                        stride,
                                        w,
                                        h,
                                        mx,
                                        my,
                                        10,
                                        &mut mid,
                                    );
                                }
                                if a != b {
                                    fails.push(format!(
                                        "put_bilin ts={ts} w={w} h={h} mx={mx} my={my}"
                                    ));
                                }
                            }
                            for filter in -1..6 {
                                if filter != -1 && (mx > 15 || my > 15) {
                                    continue;
                                }
                                let (mut a, mut b) = (vec![0i16; n], vec![0i16; n]);
                                unsafe {
                                    prep_8tap_hbd_scalar(
                                        &mut a[..n],
                                        ts,
                                        &src,
                                        off,
                                        stride,
                                        w,
                                        h,
                                        mx,
                                        my,
                                        filter,
                                        10,
                                        &mut mid,
                                    );
                                    resolve_prep_8tap_hbd()(
                                        &mut b[..n],
                                        ts,
                                        &src,
                                        off,
                                        stride,
                                        w,
                                        h,
                                        mx,
                                        my,
                                        filter,
                                        10,
                                        &mut mid,
                                    );
                                }
                                if a != b {
                                    fails.push(format!(
                                        "prep_8tap ts={ts} w={w} h={h} mx={mx} my={my} f={filter}"
                                    ));
                                }
                                let (mut a, mut b) = (vec![0u16; n], vec![0u16; n]);
                                unsafe {
                                    put_8tap_hbd_scalar(
                                        &mut a[..n],
                                        ts,
                                        &src,
                                        off,
                                        stride,
                                        w,
                                        h,
                                        mx,
                                        my,
                                        filter,
                                        10,
                                        &mut mid,
                                    );
                                    resolve_put_8tap_hbd()(
                                        &mut b[..n],
                                        ts,
                                        &src,
                                        off,
                                        stride,
                                        w,
                                        h,
                                        mx,
                                        my,
                                        filter,
                                        10,
                                        &mut mid,
                                    );
                                }
                                if a != b {
                                    fails.push(format!(
                                        "put_8tap ts={ts} w={w} h={h} mx={mx} my={my} f={filter}"
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(
            fails.is_empty(),
            "{} mismatches, first: {:?}",
            fails.len(),
            &fails[..fails.len().min(12)]
        );
    }
}
