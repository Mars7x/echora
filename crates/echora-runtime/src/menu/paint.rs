//! Draw into a host-sized RGBA image. The scene and text are painted once
//! per change, independent of guest frame rate and render resolution.

use ab_glyph::{Font, FontRef, ScaleFont, point};
use tiny_skia::{
    Color, FillRule, FilterQuality, GradientStop, LinearGradient, Paint, PathBuilder, Pixmap,
    PixmapPaint, PixmapRef, Point, Rect, SpreadMode, Stroke, Transform,
};

use super::state::{Item, Menu};

pub(super) const BACKDROP: (u32, u32) = (320, 180);
const WIDTH: u32 = 1600;
const HEIGHT: u32 = 900;
const MID: f32 = WIDTH as f32 / 2.;

type Ink = [u8; 4];
const CREAM: Ink = [255, 250, 222, 255];
const GOLD: Ink = [230, 207, 136, 255];
const WHITE: Ink = [255, 255, 255, 255];

#[derive(Clone, Copy)]
enum Align {
    Left,
    Centre,
    Right,
}

pub(super) struct Artwork {
    backdrop: Pixmap,
    image: Pixmap,
    body: FontRef<'static>,
}

fn colour([r, g, b, a]: Ink) -> Color {
    Color::from_rgba8(r, g, b, a)
}

/// Soften the paused scene at thumbnail resolution. Two short box
/// passes keep even a detailed title screen from fighting the text.
fn soften(scene: &mut [u8]) {
    let (width, height) = (BACKDROP.0 as usize, BACKDROP.1 as usize);
    let mut scratch = vec![0; scene.len()];
    for _ in 0..2 {
        blur_transpose(scene, &mut scratch, width, height);
        blur_transpose(&scratch, scene, height, width);
    }
}

fn blur_transpose(input: &[u8], output: &mut [u8], width: usize, height: usize) {
    const RADIUS: usize = 3;
    for (y, row) in input.chunks_exact(width * 4).enumerate() {
        let mut sum = [0u16; 3];
        for x in 0..width + RADIUS {
            let dst = 4 * (x.saturating_sub(RADIUS) * height + y);
            let lo = x.saturating_sub(2 * RADIUS);
            let hi = (x + 1).min(width);
            for (i, value) in sum.iter_mut().enumerate() {
                if x < width {
                    *value += u16::from(row[4 * x + i]);
                }
                if lo > 0 {
                    *value -= u16::from(row[4 * (lo - 1) + i]);
                }
                if x >= RADIUS {
                    output[dst + i] = (*value / (hi - lo) as u16) as u8;
                }
            }
            if x >= RADIUS {
                output[dst + 3] = 255;
            }
        }
    }
}

impl Artwork {
    pub(super) fn new(mut scene: Vec<u8>) -> Result<Self, String> {
        let (w, h) = BACKDROP;
        if scene.len() != (w * h * 4) as usize {
            return Err("unexpected settings backdrop size".into());
        }
        soften(&mut scene);
        let mut backdrop = Pixmap::new(WIDTH, HEIGHT).ok_or("invalid settings extent")?;
        let picture = PixmapRef::from_bytes(&scene, w, h).ok_or("invalid settings backdrop")?;
        let sampling = PixmapPaint {
            quality: FilterQuality::Bilinear,
            ..Default::default()
        };
        let fit = Transform::from_scale(WIDTH as f32 / w as f32, HEIGHT as f32 / h as f32);
        backdrop.draw_pixmap(0, 0, picture, &sampling, fit, None);
        let body = FontRef::try_from_slice(include_bytes!("../../assets/Belleza-Regular.ttf"))
            .map_err(|_| "invalid options font")?;
        let mut art = Self {
            image: backdrop.clone(),
            backdrop,
            body,
        };
        art.background();
        std::mem::swap(&mut art.image, &mut art.backdrop);
        Ok(art)
    }

    fn rect(&mut self, x: f32, y: f32, w: f32, h: f32, ink: Ink) {
        if let Some(rect) = Rect::from_xywh(x, y, w, h) {
            let mut paint = Paint::default();
            paint.set_color(colour(ink));
            self.image
                .fill_rect(rect, &paint, Transform::identity(), None);
        }
    }

    fn band(&mut self, x: f32, y: f32, w: f32, h: f32, ink: Ink, edge: f32) {
        let Some(rect) = Rect::from_xywh(x, y, w, h) else {
            return;
        };
        let clear = Color::TRANSPARENT;
        let colour = colour(ink);
        if let Some(shader) = LinearGradient::new(
            Point::from_xy(x, y),
            Point::from_xy(x + w, y),
            vec![
                GradientStop::new(0., clear),
                GradientStop::new(edge, colour),
                GradientStop::new(1. - edge, colour),
                GradientStop::new(1., clear),
            ],
            SpreadMode::Pad,
            Transform::identity(),
        ) {
            let paint = Paint {
                shader,
                ..Paint::default()
            };
            self.image
                .fill_rect(rect, &paint, Transform::identity(), None);
        }
    }

    fn shape(&mut self, points: &[(f32, f32)], ink: Ink) {
        let mut path = PathBuilder::new();
        path.move_to(points[0].0, points[0].1);
        for &(x, y) in &points[1..] {
            path.line_to(x, y);
        }
        path.close();
        if let Some(path) = path.finish() {
            let mut paint = Paint::default();
            paint.set_color(colour(ink));
            self.image.fill_path(
                &path,
                &paint,
                FillRule::Winding,
                Transform::identity(),
                None,
            );
        }
    }

    fn diamond(&mut self, x: f32, y: f32, r: f32, ink: Ink) {
        self.shape(&[(x - r, y), (x, y - r), (x + r, y), (x, y + r)], ink);
    }

    fn text(&mut self, text: &str, x: f32, y: f32, align: Align, size: f32, ink: Ink) {
        let face = &self.body;
        let font = face.as_scaled(size);
        let mut cursor = 0.;
        let mut previous = None;
        let mut glyphs = Vec::with_capacity(text.len());
        for c in text.chars() {
            let mut glyph = font.scaled_glyph(c);
            if let Some(left) = previous {
                cursor += font.kern(left, glyph.id);
            }
            previous = Some(glyph.id);
            glyph.position = point(cursor, 0.);
            cursor += font.h_advance(glyph.id);
            glyphs.push(glyph);
        }
        let left = match align {
            Align::Left => x,
            Align::Centre => x - cursor / 2.,
            Align::Right => x - cursor,
        };
        let baseline = (y + (font.ascent() + font.descent()) * 0.5).round();
        let pixels = self.image.data_mut();
        for mut glyph in glyphs {
            glyph.position.x += left.round();
            glyph.position.y = baseline;
            if let Some(outline) = font.outline_glyph(glyph) {
                let origin = outline.px_bounds().min;
                outline.draw(|gx, gy, coverage| {
                    let col = (origin.x as i32 + gx as i32) as u32;
                    let row = (origin.y as i32 + gy as i32) as u32;
                    if col < WIDTH && row < HEIGHT {
                        let start = 4 * (row * WIDTH + col) as usize;
                        let a = coverage * f32::from(ink[3]) / 255.;
                        for i in 0..3 {
                            let base = f32::from(pixels[start + i]);
                            pixels[start + i] =
                                (base + a * (f32::from(ink[i]) - base)).round() as u8;
                        }
                    }
                });
            }
        }
    }

    // A little fixed grain breaks up the large leather and foil surfaces.
    // Coordinates seed it so moving the cursor never makes a texture crawl.
    fn surface(&mut self, [left, top, w, h]: [usize; 4], tones: [[u8; 3]; 2], grain: i32) {
        let stride = WIDTH as usize;
        let pixels = self.image.data_mut();
        for y in top..top + h {
            let v = ((y - top) as f32 + 0.5) * (2. / h as f32) - 1.;
            let mut seed = ((y * stride + left) as u32).wrapping_mul(0x9e37_79b9);
            let row = &mut pixels[(y * stride + left) * 4..(y * stride + left + w) * 4];
            for (x, rgba) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                let noise = ((seed >> 24) as i32 - 128) * grain / 128;
                let u = ((x as f32 + 0.5) * (2. / w as f32) - 1.).abs();
                let mix = if top == 0 {
                    (0.36 * (1. - v) + 0.56 * u * u).min(1.)
                } else {
                    (0.55 * v * v + 0.45 * u * u).min(1.)
                };
                for (i, channel) in rgba[..3].iter_mut().enumerate() {
                    let middle = f32::from(tones[0][i]);
                    let edge = f32::from(tones[1][i]);
                    *channel =
                        ((middle + mix * (edge - middle)) as i32 + noise).clamp(0, 255) as u8;
                }
                rgba[3] = 255;
            }
        }
    }

    fn rim(&mut self, [x, y, w, h]: [f32; 4], weight: f32, ink: Ink) {
        self.rect(x, y, w, weight, ink);
        self.rect(x, y + h - weight, w, weight, ink);
        self.rect(x, y + weight, weight, h - 2. * weight, ink);
        self.rect(x + w - weight, y + weight, weight, h - 2. * weight, ink);
    }

    fn divider(&mut self, y: f32) {
        let ink = [150, 117, 67, 130];
        let centre = 496.;
        for side in [-1., 1.] {
            let edge = centre + side * 345.;
            self.diamond(edge, y, 2.8, ink);
            self.band(
                if side < 0. { edge + 5. } else { centre + 43. },
                y - 1.,
                297.,
                2.,
                ink,
                0.1,
            );
            // Each half winds around a narrow diamond.
            let mut at = |points: &[(f32, f32)]| {
                let points: Vec<_> = points
                    .iter()
                    .map(|(x, v)| (centre + side * x, y + v))
                    .collect();
                self.shape(&points, ink);
            };
            at(&[
                (0., -9.),
                (10., -1.),
                (19., -9.),
                (29., -9.),
                (44., 0.),
                (32., 5.),
                (24., 0.),
                (32., 0.),
                (26., -4.),
                (21., -4.),
                (10., 6.),
                (0., -3.),
            ]);
        }
        self.diamond(centre, y + 5., 4., ink);
    }

    fn selected(&mut self, y: f32) {
        let x = 530.;
        for outset in (1..=13).rev() {
            let d = outset as f32;
            let alpha = (44. * (1. - d / 14.)).round() as u8;
            self.rim(
                [x - d, y - 30. - d, 350. + 2. * d, 60. + 2. * d],
                1.5,
                [119, 165, 255, alpha],
            );
        }
        self.rim([x - 3., y - 32., 356., 64.], 8., [129, 169, 255, 140]);
        self.rim([x, y - 30., 350., 60.], 5., WHITE);
    }

    fn value_text(&mut self, text: &str, x: f32, y: f32) {
        self.text(text, x + 1., y + 1.5, Align::Centre, 34., [60, 32, 12, 200]);
        self.text(text, x, y, Align::Centre, 34., CREAM);
    }

    fn choice(&mut self, menu: &Menu, row: usize, item: Item, y: usize) {
        let centre = y as f32;
        self.surface([117, y - 26, 758, 52], [[134, 98, 50], [87, 59, 27]], 6);
        self.surface([536, y - 25, 338, 50], [[38, 33, 23], [11, 11, 9]], 4);
        self.rim([117., centre - 26., 758., 52.], 1.7, [157, 131, 78, 188]);
        self.text(item.label(), 146., centre, Align::Left, 34., CREAM);
        let value = item.value(&menu.settings);
        if item.switch() {
            let on = value != "Off";
            let yes = if item == Item::Smoothing {
                "SMAA"
            } else {
                "On"
            };
            for (enabled, label, x) in [(true, yes, 540), (false, "Off", 706)] {
                let bright = enabled == on;
                if bright {
                    self.surface([x, y - 19, 163, 38], [[185, 112, 25], [237, 172, 57]], 5);
                }
                let x = x as f32 + 81.;
                if bright {
                    self.value_text(label, x, centre);
                } else {
                    self.text(label, x, centre, Align::Centre, 34., [173, 168, 153, 186]);
                }
            }
        } else {
            self.surface([540, y - 19, 329, 38], [[185, 112, 25], [237, 172, 57]], 5);
            self.value_text(&value, 705., centre);
            for direction in [-1., 1.] {
                if item == Item::Volume
                    && ((direction < 0. && menu.settings.audio.volume == 0)
                        || (direction > 0. && menu.settings.audio.volume == 100))
                {
                    continue;
                }
                let x = 705. + direction * 146.;
                self.shape(
                    &[
                        (x - 4. * direction, centre - 9.),
                        (x + 5. * direction, centre),
                        (x - 4. * direction, centre + 9.),
                    ],
                    CREAM,
                );
            }
        }
        if row == menu.row {
            self.selected(centre);
        }
    }

    fn button(&mut self, key: &str, caption: &str, right: f32, controller: bool) {
        let y = 873.;
        let ink = [37, 27, 17, 255];
        let w = if controller {
            27.
        } else {
            match key {
                "Enter" => 69.,
                "Esc" => 46.,
                _ => 27.,
            }
        };
        if controller {
            if let Some(path) = PathBuilder::from_circle(right - w / 2., y, w / 2.) {
                let mut paint = Paint::default();
                paint.set_color(colour(CREAM));
                self.image.fill_path(
                    &path,
                    &paint,
                    FillRule::Winding,
                    Transform::identity(),
                    None,
                );
            }
        } else {
            self.rect(right - w, y - 13., w, 26., CREAM);
        }
        self.text(key, right - w / 2., y, Align::Centre, 24., ink);
        self.text(caption, right - w - 10., y, Align::Right, 30., CREAM);
    }

    fn help(&mut self, menu: &Menu) {
        let item = menu.items()[menu.row];
        let caption = menu.error.unwrap_or_else(|| item.detail());
        let text = if menu.error.is_some() {
            [255, 158, 107, 255]
        } else {
            CREAM
        };
        let mut y = if item.needs_restart() && menu.error.is_none() {
            445.
        } else {
            470.
        };
        if !caption.contains('\n') {
            y += 18.;
        }
        for line in caption.lines() {
            self.text(line, 1020., y, Align::Left, 35., text);
            y += 36.;
        }
        if item.needs_restart() && menu.error.is_none() {
            self.text(
                "Takes effect on restart.",
                1020.,
                550.,
                Align::Left,
                30.,
                GOLD,
            );
        }
    }

    fn header(&mut self) {
        self.surface([0, 0, 1600, 74], [[154, 124, 82], [52, 37, 23]], 8);
        // A pair of faint, engraved scrolls frames the title.
        for side in [-1., 1.] {
            let mut path = PathBuilder::new();
            path.move_to(468., 68.);
            path.cubic_to(357., -72., 303., 61., 219., 50.);
            path.cubic_to(142., 40., 136., -14., 84., -8.);
            path.cubic_to(-4., 5., 16., 84., 93., 58.);
            path.cubic_to(161., 43., 83., -7., 76., 32.);
            path.move_to(231., 49.);
            path.cubic_to(192., 27., 200., 2., 241., 9.);
            path.cubic_to(273., 14., 240., 37., 237., 22.);
            if let Some(path) = path.finish() {
                let mut paint = Paint::default();
                paint.set_color(colour([244, 199, 115, 13]));
                let stroke = Stroke {
                    width: 10.,
                    ..Stroke::default()
                };
                let transform = Transform::from_row(side, 0., 0., 1., MID - side * MID, 0.);
                self.image
                    .stroke_path(&path, &paint, &stroke, transform, None);
            }
        }
        self.band(0., 71., 1600., 3., [250, 201, 112, 182], 0.4);
        self.text(
            "System Options",
            MID + 1.,
            40.,
            Align::Centre,
            37.,
            [39, 24, 14, 200],
        );
        self.text("System Options", MID, 39., Align::Centre, 37., CREAM);
        self.text("System Options", MID + 0.8, 39., Align::Centre, 37., CREAM);
    }

    fn background(&mut self) {
        self.rect(0., 0., 1600., 900., [5, 4, 3, 226]);
        self.surface([64, 72, 864, 828], [[55, 40, 28], [31, 22, 16]], 4);
        self.rim([64., 72., 864., 833.], 2., [124, 90, 50, 100]);
        self.header();
        self.surface([989, 388, 611, 201], [[57, 41, 29], [34, 23, 16]], 4);
        self.rim([989., 388., 616., 201.], 2., [120, 87, 50, 125]);
    }

    pub(super) fn paint(&mut self, menu: &Menu, controller: bool) -> &Pixmap {
        self.image.data_mut().copy_from_slice(self.backdrop.data());
        self.help(menu);

        let full = menu.items().len() > 6;
        let top = if full { 151 } else { 280 };
        for (i, &item) in menu.items().iter().enumerate() {
            let y = top + i * 71 + usize::from(i >= 2) * 39 + usize::from(i >= 6) * 39;
            if matches!(i, 2 | 6) {
                self.divider(y as f32 - 55.);
            }
            self.choice(menu, i, item, y);
        }
        self.band(954., 847., 770., 53., [23, 20, 15, 230], 0.15);
        self.band(954., 847., 770., 1.5, [151, 116, 61, 144], 0.15);
        let (defaults, cancel, accept) = if controller {
            ("Y", "B", "A")
        } else {
            ("R", "Esc", "Enter")
        };
        self.button(defaults, "Default Settings", 1209., controller);
        self.button(
            cancel,
            if menu.changed() { "Cancel" } else { "Back" },
            1371.,
            controller,
        );
        self.button(accept, "Apply", 1558., controller);
        &self.image
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::menu::state::Action;

    #[test]
    fn blur_preserves_uniform_colour_up_to_the_edges() {
        let mut backdrop = [37, 55, 89, 0].repeat((BACKDROP.0 * BACKDROP.1) as usize);
        soften(&mut backdrop);
        assert!(
            backdrop
                .as_chunks::<4>()
                .0
                .iter()
                .all(|c| *c == [37, 55, 89, 255])
        );
    }

    #[test]
    fn all_help_fits_the_inset() {
        let dir = tempfile::tempdir().unwrap();
        let menu = Menu::open(Some(dir.path().join("settings.toml")), true);
        let font =
            FontRef::try_from_slice(include_bytes!("../../assets/Belleza-Regular.ttf")).unwrap();
        let scaled = font.as_scaled(35.);
        for item in menu.items() {
            for text in item.detail().lines() {
                let width = text
                    .chars()
                    .map(|c| scaled.h_advance(scaled.glyph_id(c)))
                    .sum::<f32>();
                assert!(width < 545., "{text:?} takes {width} pixels");
            }
        }
    }

    #[test]
    fn focus_tracks_the_row_and_the_scene_stays_opaque() {
        let tmp = tempfile::tempdir().unwrap();
        let mut menu = Menu::open(Some(tmp.path().join("settings.toml")), true);
        let backdrop = vec![80; (BACKDROP.0 * BACKDROP.1 * 4) as usize];
        let mut art = Artwork::new(backdrop).unwrap();
        let light = |image: &Pixmap, y| image.pixel(531, y).unwrap().red() > 245;
        let page = art.paint(&menu, true);
        assert!(light(page, 151));
        assert!(!light(page, 222));
        assert!(page.pixels().iter().all(|pixel| pixel.alpha() == 255));
        menu.handle(Action::Down);
        let page = art.paint(&menu, false);
        assert!(!light(page, 151));
        assert!(light(page, 222));
        assert!(page.pixels().iter().all(|pixel| pixel.alpha() == 255));
    }
}
