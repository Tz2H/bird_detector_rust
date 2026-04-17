use anyhow::{Result, bail};

use crate::detector::types::BoundingBox;

#[derive(Debug, Clone, Copy)]
pub(super) struct LetterboxInfo {
    pub(super) src_width: u32,
    pub(super) src_height: u32,
    pub(super) input_width: usize,
    pub(super) input_height: usize,
    pub(super) scale: f32,
    pub(super) pad_x: usize,
    pub(super) pad_y: usize,
}

#[cfg(test)]
pub(super) fn preprocess_rgba_to_chw(
    rgba: &[u8],
    src_width: u32,
    src_height: u32,
    input_width: usize,
    input_height: usize,
) -> Result<(Vec<f32>, LetterboxInfo)> {
    let mut chw = vec![0.0_f32; 3 * input_width * input_height];
    let meta = preprocess_rgba_to_chw_into(
        rgba,
        src_width,
        src_height,
        input_width,
        input_height,
        &mut chw,
    )?;
    Ok((chw, meta))
}

pub(super) fn preprocess_rgba_to_chw_into(
    rgba: &[u8],
    src_width: u32,
    src_height: u32,
    input_width: usize,
    input_height: usize,
    out_chw: &mut [f32],
) -> Result<LetterboxInfo> {
    if src_width == 0 || src_height == 0 {
        bail!("source frame dimensions must be greater than 0")
    }

    let expected_chw_len = 3 * input_width * input_height;
    if out_chw.len() != expected_chw_len {
        bail!(
            "invalid CHW buffer length: expected {}, got {}",
            expected_chw_len,
            out_chw.len()
        );
    }

    let expected_len = (src_width as usize)
        .saturating_mul(src_height as usize)
        .saturating_mul(4);
    if rgba.len() != expected_len {
        bail!(
            "invalid RGBA frame length: expected {}, got {}",
            expected_len,
            rgba.len()
        );
    }

    let scale =
        (input_width as f32 / src_width as f32).min(input_height as f32 / src_height as f32);
    let resized_w = ((src_width as f32 * scale).round() as usize)
        .max(1)
        .min(input_width);
    let resized_h = ((src_height as f32 * scale).round() as usize)
        .max(1)
        .min(input_height);
    let pad_x = (input_width - resized_w) / 2;
    let pad_y = (input_height - resized_h) / 2;

    out_chw.fill(114.0 / 255.0);
    let plane = input_width * input_height;
    let src_stride = src_width as usize * 4;

    for dy in 0..resized_h {
        let sy = ((((dy as f32) + 0.5) / scale) - 0.5)
            .round()
            .clamp(0.0, src_height as f32 - 1.0) as usize;
        let out_y = dy + pad_y;

        for dx in 0..resized_w {
            let sx = ((((dx as f32) + 0.5) / scale) - 0.5)
                .round()
                .clamp(0.0, src_width as f32 - 1.0) as usize;
            let out_x = dx + pad_x;

            let src_idx = sy * src_stride + sx * 4;
            let out_idx = out_y * input_width + out_x;

            out_chw[out_idx] = rgba[src_idx] as f32 / 255.0;
            out_chw[plane + out_idx] = rgba[src_idx + 1] as f32 / 255.0;
            out_chw[2 * plane + out_idx] = rgba[src_idx + 2] as f32 / 255.0;
        }
    }

    Ok(LetterboxInfo {
        src_width,
        src_height,
        input_width,
        input_height,
        scale,
        pad_x,
        pad_y,
    })
}

pub(super) fn remap_xywh_bbox(
    cx: f32,
    cy: f32,
    w: f32,
    h: f32,
    letterbox: &LetterboxInfo,
) -> Option<BoundingBox> {
    let x1 = cx - w / 2.0;
    let y1 = cy - h / 2.0;
    let x2 = cx + w / 2.0;
    let y2 = cy + h / 2.0;
    remap_xyxy_bbox(x1, y1, x2, y2, letterbox)
}

pub(super) fn remap_xyxy_bbox(
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    letterbox: &LetterboxInfo,
) -> Option<BoundingBox> {
    let mut x1 = (x1 - letterbox.pad_x as f32) / letterbox.scale;
    let mut y1 = (y1 - letterbox.pad_y as f32) / letterbox.scale;
    let mut x2 = (x2 - letterbox.pad_x as f32) / letterbox.scale;
    let mut y2 = (y2 - letterbox.pad_y as f32) / letterbox.scale;

    x1 = x1.clamp(0.0, letterbox.src_width as f32);
    y1 = y1.clamp(0.0, letterbox.src_height as f32);
    x2 = x2.clamp(0.0, letterbox.src_width as f32);
    y2 = y2.clamp(0.0, letterbox.src_height as f32);

    if x2 <= x1 || y2 <= y1 {
        return None;
    }

    Some(BoundingBox {
        x: x1,
        y: y1,
        width: x2 - x1,
        height: y2 - y1,
    })
}
