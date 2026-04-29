#[derive(Debug, Clone)]
pub struct HeatmapAccumulator {
    grid_width: u32,
    grid_height: u32,
    decay_factor: f32,
    cells: Vec<f32>,
}

impl HeatmapAccumulator {
    pub fn new(grid_width: u32, grid_height: u32, decay_factor: f32) -> Self {
        let width = grid_width.max(1);
        let height = grid_height.max(1);
        let decay = decay_factor.clamp(0.0, 1.0);

        Self {
            grid_width: width,
            grid_height: height,
            decay_factor: decay,
            cells: vec![0.0; (width as usize) * (height as usize)],
        }
    }

    pub fn dimensions(&self) -> (u32, u32) {
        (self.grid_width, self.grid_height)
    }

    pub fn apply_decay(&mut self) {
        for value in &mut self.cells {
            *value *= self.decay_factor;
        }
    }

    pub fn add_point_normalized(&mut self, x: f32, y: f32, weight: f32) {
        let x = x.clamp(0.0, 1.0);
        let y = y.clamp(0.0, 1.0);
        let col = ((self.grid_width - 1) as f32 * x).round() as u32;
        let row = ((self.grid_height - 1) as f32 * y).round() as u32;
        let idx = row as usize * self.grid_width as usize + col as usize;

        if let Some(cell) = self.cells.get_mut(idx) {
            *cell += weight.max(0.0);
        }
    }

    pub fn normalized_u8(&self) -> Vec<u8> {
        let max = self
            .cells
            .iter()
            .copied()
            .fold(0.0_f32, |acc, value| acc.max(value));

        if max <= f32::EPSILON {
            return vec![0; self.cells.len()];
        }

        self.cells
            .iter()
            .map(|value| ((value / max) * 255.0).round() as u8)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::HeatmapAccumulator;

    #[test]
    fn heatmap_accumulates_and_normalizes() {
        let mut map = HeatmapAccumulator::new(4, 4, 0.9);
        map.add_point_normalized(0.0, 0.0, 1.0);
        map.add_point_normalized(1.0, 1.0, 2.0);
        let out = map.normalized_u8();

        assert_eq!(out.len(), 16);
        assert_eq!(out[0], 128);
        assert_eq!(out[15], 255);
    }
}
