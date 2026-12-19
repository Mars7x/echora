//! The settings icons and Skaera's shared set.

use skaera::{AssetSource, SharedString, widgets};
use std::borrow::Cow;

pub(super) struct Assets;

impl AssetSource for Assets {
    fn load(&self, path: &str) -> skaera::Result<Option<Cow<'static, [u8]>>> {
        let data: &'static [u8] = match path {
            "video-display" => include_bytes!("../../assets/video-display.svg"),
            "input-keyboard" => include_bytes!("../../assets/input-keyboard.svg"),
            "preferences-desktop" => include_bytes!("../../assets/preferences-desktop.svg"),
            _ => return widgets::icons::Assets.load(path),
        };
        Ok(Some(Cow::Borrowed(data)))
    }

    fn list(&self, _: &str) -> skaera::Result<Vec<SharedString>> {
        Ok(Vec::new())
    }
}
