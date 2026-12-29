//! NVN texture formats and storage sizes.
//!
//! NVN's format numbering is not publicly documented. The application's
//! nn::gfx layer converts its own ImageFormat values to NVN formats through a
//! sorted table in the main module; nn::gfx ImageFormat values are
//! `(channel format << 8) | type format`, the encoding of BNTX texture files
//! documented by the Switch modding community. Each NVN number below is the
//! table's image of a known nn::gfx format, so its meaning is derived, not
//! guessed.
//!
//! Storage sizes follow the Tegra block-linear layout (64-byte x 8-row GOBs
//! stacked into blocks of up to 16 GOBs per mip level), as described by
//! NVIDIA's open-gpu-doc texture headers and implemented by public Switch
//! emulators. The application writes pre-tiled packaged texture data into
//! this storage, so sizes must match the hardware layout.

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[path = "nvn_astc.rs"]
mod srgb;

/// Decode an ASTC mip's layers into consecutive RGBA8 images. Packed
/// blocks are gathered from guest layout when each worker needs them.
pub(crate) fn decode_astc_layers(
    destination: &mut [u8],
    extent: [u32; 3],
    info: FormatInfo,
    gather: impl Fn(usize, &mut [u8]) + Sync,
) -> std::io::Result<()> {
    static WORKERS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let workers = *WORKERS.get_or_init(|| {
        std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(8)
    });
    decode_astc_layers_with_workers(destination, extent, info, workers, gather)
}

fn decode_astc_layers_with_workers(
    destination: &mut [u8],
    extent: [u32; 3],
    info: FormatInfo,
    workers: usize,
    gather: impl Fn(usize, &mut [u8]) + Sync,
) -> std::io::Result<()> {
    let [width, height, depth] = extent;
    let packed = width.div_ceil(info.block_width) as usize
        * height.div_ceil(info.block_height) as usize
        * depth as usize
        * 16;
    let rgba = width as usize * height as usize * depth as usize * 4;
    let layers = destination.len() / rgba;
    debug_assert_eq!(layers * rgba, destination.len());
    let decode = |first, output: &mut [u8], row_workers| {
        // Each worker reuses the temporary packed buffer across layers.
        let mut blocks = vec![0; packed];
        for (index, layer) in output.chunks_exact_mut(rgba).enumerate() {
            gather(first + index, &mut blocks);
            decode_astc_with_workers(&blocks, layer, extent, info, row_workers)?;
        }
        Ok(())
    };
    let layer_workers = workers
        .min(layers)
        .min((packed * layers).div_ceil(256 << 10));
    if layer_workers <= 1 {
        return decode(0, destination, workers);
    }
    let group = layers.div_ceil(layer_workers);
    std::thread::scope(|scope| {
        let mut chunks = destination.chunks_mut(group * rgba);
        let first = chunks.next().unwrap();
        let jobs: Vec<_> = chunks
            .enumerate()
            .map(|(index, chunk)| scope.spawn(move || decode((index + 1) * group, chunk, 1)))
            .collect();
        decode(0, first, 1)?;
        jobs.into_iter().try_for_each(|job| job.join().unwrap())
    })
}

/// Large individual slices still split into independent ASTC block rows.
fn decode_astc_with_workers(
    source: &[u8],
    destination: &mut [u8],
    [width, height, depth]: [u32; 3],
    info: FormatInfo,
    workers: usize,
) -> std::io::Result<()> {
    let footprint = astc_decode::Footprint::new(info.block_width, info.block_height);
    let row = width as usize * 4;
    let block_row = width.div_ceil(info.block_width) as usize * 16;
    let block_rows = height.div_ceil(info.block_height) as usize;
    let input_slice = block_row * block_rows;
    let output_slice = row * height as usize;
    debug_assert_eq!(source.len(), input_slice * depth as usize);
    debug_assert_eq!(destination.len(), output_slice * depth as usize);
    let workers = workers.min(input_slice.div_ceil(256 << 10)).min(block_rows);
    let decode = |input, output: &mut [u8], height| {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        if info.name == "ASTC_SRGB" && srgb::available() {
            // The sRGB ASTC operation mode produces UNORM8 components.
            // The Vulkan image applies the sRGB transfer function to RGB.
            return srgb::decode(
                input,
                output,
                [width, height],
                [info.block_width, info.block_height],
            );
        }
        astc_decode::astc_decode(input, width, height, footprint, |x, y, color| {
            let at = y as usize * row + x as usize * 4;
            output[at..at + 4].copy_from_slice(&color);
        })
    };
    for (input, output) in source
        .chunks_exact(input_slice)
        .zip(destination.chunks_exact_mut(output_slice))
    {
        if workers <= 1 {
            decode(input, output, height)?;
            continue;
        }
        let rows = block_rows.div_ceil(workers);
        let texel_rows = rows * info.block_height as usize;
        std::thread::scope(|scope| {
            let mut jobs = Vec::with_capacity(workers - 1);
            let mut bands = input
                .chunks(rows * block_row)
                .zip(output.chunks_mut(texel_rows * row))
                .map(|(input, output)| {
                    let height = (output.len() / row) as u32;
                    (input, output, height)
                });
            // The calling thread decodes one band while the others run.
            let (first_input, first_output, first_height) = bands.next().unwrap();
            for (input, output, height) in bands {
                jobs.push(scope.spawn(move || decode(input, output, height)));
            }
            decode(first_input, first_output, first_height)?;
            jobs.into_iter().try_for_each(|job| job.join().unwrap())
        })?;
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FormatInfo {
    pub name: &'static str,
    pub block_width: u32,
    pub block_height: u32,
    pub bytes_per_block: u32,
}

const fn f(name: &'static str, block_width: u32, block_height: u32, bytes: u32) -> FormatInfo {
    FormatInfo {
        name,
        block_width,
        block_height,
        bytes_per_block: bytes,
    }
}

/// ASTC block footprints for nn::gfx channel formats 0x2d..=0x3a, in order.
const ASTC: [(u32, u32); 14] = [
    (4, 4),
    (5, 4),
    (5, 5),
    (6, 5),
    (6, 6),
    (8, 5),
    (8, 6),
    (8, 8),
    (10, 5),
    (10, 6),
    (10, 8),
    (10, 10),
    (12, 10),
    (12, 12),
];

/// The NVN format number's layout, if it is one the application uses.
pub fn info(format: u32) -> Option<FormatInfo> {
    Some(match format {
        1 => f("R8", 1, 1, 1),
        2 => f("R8SN", 1, 1, 1),
        3 => f("R8UI", 1, 1, 1),
        4 => f("R8I", 1, 1, 1),
        5 => f("R16F", 1, 1, 2),
        6 => f("R16", 1, 1, 2),
        7 => f("R16SN", 1, 1, 2),
        8 => f("R16UI", 1, 1, 2),
        9 => f("R16I", 1, 1, 2),
        10 => f("R32F", 1, 1, 4),
        11 => f("R32UI", 1, 1, 4),
        12 => f("R32I", 1, 1, 4),
        13 => f("RG8", 1, 1, 2),
        14 => f("RG8SN", 1, 1, 2),
        15 => f("RG8UI", 1, 1, 2),
        16 => f("RG8I", 1, 1, 2),
        17 => f("RG16F", 1, 1, 4),
        18 => f("RG16", 1, 1, 4),
        19 => f("RG16SN", 1, 1, 4),
        20 => f("RG16UI", 1, 1, 4),
        21 => f("RG16I", 1, 1, 4),
        22 => f("RG32F", 1, 1, 8),
        23 => f("RG32UI", 1, 1, 8),
        24 => f("RG32I", 1, 1, 8),
        34 => f("RGB32F", 1, 1, 12),
        35 => f("RGB32UI", 1, 1, 12),
        36 => f("RGB32I", 1, 1, 12),
        37 => f("RGBA8", 1, 1, 4),
        38 => f("RGBA8SN", 1, 1, 4),
        39 => f("RGBA8UI", 1, 1, 4),
        40 => f("RGBA8I", 1, 1, 4),
        41 => f("RGBA16F", 1, 1, 8),
        42 => f("RGBA16", 1, 1, 8),
        43 => f("RGBA16SN", 1, 1, 8),
        44 => f("RGBA16UI", 1, 1, 8),
        45 => f("RGBA16I", 1, 1, 8),
        46 => f("RGBA32F", 1, 1, 16),
        47 => f("RGBA32UI", 1, 1, 16),
        48 => f("RGBA32I", 1, 1, 16),
        50 => f("DEPTH16", 1, 1, 2),
        52 => f("DEPTH32F", 1, 1, 4),
        53 => f("DEPTH24_STENCIL8", 1, 1, 4),
        54 => f("DEPTH32F_STENCIL8", 1, 1, 8),
        56 => f("RGBA8_SRGB", 1, 1, 4),
        57 => f("RGBA4", 1, 1, 2),
        59 => f("RGB5A1", 1, 1, 2),
        60 => f("RGB565", 1, 1, 2),
        61 => f("RGB10A2", 1, 1, 4),
        62 => f("RGB10A2UI", 1, 1, 4),
        63 => f("R11G11B10F", 1, 1, 4),
        64 => f("RGB9E5F", 1, 1, 4),
        66 => f("BC1_UNORM", 4, 4, 8),
        67 => f("BC2_UNORM", 4, 4, 16),
        68 => f("BC3_UNORM", 4, 4, 16),
        70 => f("BC1_SRGB", 4, 4, 8),
        71 => f("BC2_SRGB", 4, 4, 16),
        72 => f("BC3_SRGB", 4, 4, 16),
        73 => f("BC4_UNORM", 4, 4, 8),
        74 => f("BC4_SNORM", 4, 4, 8),
        75 => f("BC5_UNORM", 4, 4, 16),
        76 => f("BC5_SNORM", 4, 4, 16),
        77 => f("BC7_UNORM", 4, 4, 16),
        78 => f("BC7_SRGB", 4, 4, 16),
        79 => f("BC6H_SFLOAT", 4, 4, 16),
        80 => f("BC6H_UFLOAT", 4, 4, 16),
        // After the 24 UI2F/I2F formats (81-104); 107 and 108 are their
        // RGB10A2 forms, 109-120 the RGBX formats.
        105 => f("RGB10A2SN", 1, 1, 4),
        106 => f("RGB10A2I", 1, 1, 4),
        121..=134 => {
            let (w, h) = ASTC[(format - 121) as usize];
            f("ASTC", w, h, 16)
        }
        135..=148 => {
            let (w, h) = ASTC[(format - 135) as usize];
            f("ASTC_SRGB", w, h, 16)
        }
        149 => f("BGR565", 1, 1, 2),
        151 => f("BGR5A1", 1, 1, 2),
        152 => f("A1BGR5", 1, 1, 2),
        154 => f("BGRA8", 1, 1, 4),
        156 => f("BGRA8_SRGB", 1, 1, 4),
        _ => return None,
    })
}

const GOB_WIDTH: u64 = 64;
const GOB_HEIGHT: u64 = 8;
const GOB_SIZE: u64 = GOB_WIDTH * GOB_HEIGHT;
/// Shrink a block's GOB count (as log2 `shift`) while half of it still
/// covers `extent` (rows of blocks for height, slices for depth).
fn fit_block(shift: u32, unit: u64, extent: u64) -> u32 {
    let extent_shift = u64::BITS - extent.saturating_sub(1).leading_zeros();
    shift.min(extent_shift.saturating_sub(unit.trailing_zeros()))
}

fn align(value: u64, alignment: u64) -> u64 {
    value.div_ceil(alignment) * alignment
}

/// GOBs per block in y and z, as log2.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockShape {
    pub y: u32,
    pub z: u32,
}

/// A texture's array layers and, where the driver does not derive it
/// from the extent, its level 0 block shape (see `texture_layers`). A
/// plain layer count converts with the derived shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layers {
    pub count: u32,
    pub shape: Option<BlockShape>,
}

impl From<u32> for Layers {
    fn from(count: u32) -> Self {
        Layers { count, shape: None }
    }
}

/// NVN texture flag MINIMAL_LAYOUT.
pub const TEXTURE_FLAG_MINIMAL_LAYOUT: u64 = 0x200;

/// The layers of a texture with NVN texture `flags` and, when the
/// application set one, the first byte of its packaged texture layout
/// (SetPackagedTextureLayout: the game's packaged textures carry their
/// block height in its low nibble and, for 3D textures, the block depth in
/// its high one; the roots' 192x768 ASTC material texture de-tiles to one
/// continuous image only this way). Without one, MINIMAL_LAYOUT makes the
/// driver compare the storage the usual block shape needs with one GOB
/// high and deep blocks and take those when that differs.
#[allow(clippy::too_many_arguments)]
pub fn texture_layers(
    format: FormatInfo,
    width: u32,
    height: u32,
    depth: u32,
    layers: u32,
    levels: u32,
    flags: u64,
    packaged: Option<u8>,
) -> Layers {
    if let Some(layout) = packaged {
        let z = if depth > 1 { u32::from(layout >> 4) } else { 0 };
        return Layers {
            count: layers,
            shape: Some(BlockShape {
                y: u32::from(layout & 0xf),
                z,
            }),
        };
    }
    let usual = Layers::from(layers);
    if flags & TEXTURE_FLAG_MINIMAL_LAYOUT == 0 {
        return usual;
    }
    let minimal = Layers {
        count: layers,
        shape: Some(BlockShape { y: 0, z: 0 }),
    };
    let size = |layers| block_linear_size(format, width, height, depth, layers, levels).0;
    if size(minimal) != size(usual) {
        minimal
    } else {
        usual
    }
}

/// The block shape the console's NVN driver gives level 0 (no packaged
/// layout): 2D textures by 1.5 times their rows of format blocks against
/// the thresholds 16/32/64/128 GOB rows; 3D textures one GOB high and 16
/// deep, halved while the depth fits in half (rules from a public
/// recompilation of this build, checked there against the game's own
/// texture data); arrays and cubes of more than one layer one GOB high,
/// each layer its own surface (the driver takes the layer count as the
/// depth for the block height: the fog's 1360x1000 8-layer height map
/// de-tiles to the console's image only this way, 0.95 correlation
/// against 0.15-0.21 for the 2D rule's heights).
pub fn base_block_shape(
    format: FormatInfo,
    height: u32,
    depth: u32,
    layers: impl Into<Layers>,
) -> BlockShape {
    let layers = layers.into();
    if let Some(shape) = layers.shape {
        return shape;
    }
    let rows = u64::from(height.max(1).div_ceil(format.block_height));
    if depth <= 1 && layers.count > 1 {
        return BlockShape { y: 0, z: 0 };
    }
    if depth > 1 {
        return BlockShape {
            y: 0,
            z: fit_block(4, 1, u64::from(depth)),
        };
    }
    let scaled = rows + rows / 2;
    let y = match scaled {
        128.. => 4,
        64.. => 3,
        32.. => 2,
        16.. => 1,
        _ => 0,
    };
    BlockShape { y, z: 0 }
}

/// The block shape of mip `level`: a level's block height halves while its
/// rows fit in half the block; its depth halves once per level when its
/// slices fit in half.
pub fn level_block_shape(
    format: FormatInfo,
    height: u32,
    depth: u32,
    layers: impl Into<Layers>,
    level: u32,
) -> BlockShape {
    let layers: Layers = layers.into();
    let base = base_block_shape(format, height, depth, layers);
    let mut z = base.z;
    for step in 1..=level {
        let d = u64::from((depth >> step).max(1));
        if z > 0 && d <= (1 << z) >> 1 {
            z -= 1;
        }
    }
    let rows = u64::from((height >> level).max(1).div_ceil(format.block_height));
    BlockShape {
        y: fit_block(base.y, GOB_HEIGHT, rows),
        z,
    }
}

/// Block-linear storage size of a texture with `layers` array layers (1 for
/// non-arrays), and the block-linear alignment (one GOB).
pub fn block_linear_size(
    format: FormatInfo,
    width: u32,
    height: u32,
    depth: u32,
    layers: impl Into<Layers>,
    levels: u32,
) -> (u64, u64) {
    let layers: Layers = layers.into();
    let (layer_size, base) = levels_size(format, width, height, depth, layers, levels);
    let (height_shift, depth_shift) = (base.y, base.z);
    // Array layers start on a whole level-0 block.
    let block = GOB_SIZE << (height_shift + depth_shift);
    let layer_stride = if layers.count > 1 {
        align(layer_size, block)
    } else {
        layer_size
    };
    (layer_stride * u64::from(layers.count.max(1)), GOB_SIZE)
}

/// One layer's bytes for mip levels 0..`levels`, each padded to its
/// block, with the base block shape (`layers` decides it as above).
fn levels_size(
    format: FormatInfo,
    width: u32,
    height: u32,
    depth: u32,
    layers: impl Into<Layers>,
    levels: u32,
) -> (u64, BlockShape) {
    let base = base_block_shape(format, height, depth, layers);
    let last = mips_with_base(format, [width, height, depth], base, levels.max(1))
        .last()
        .expect("there is at least one mip");
    (last.offset + last.size, base)
}

/// A mip's byte offset within one layer, and its block shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockLinearMip {
    pub offset: u64,
    pub shape: BlockShape,
    pub(crate) size: u64,
}

/// Block-linear mips in storage order within one layer.
pub fn block_linear_mips(
    format: FormatInfo,
    extent: [u32; 3],
    layers: impl Into<Layers>,
    levels: u32,
) -> impl Iterator<Item = BlockLinearMip> {
    let base = base_block_shape(format, extent[1], extent[2], layers);
    mips_with_base(format, extent, base, levels)
}

fn mips_with_base(
    format: FormatInfo,
    [width, height, depth]: [u32; 3],
    base: BlockShape,
    levels: u32,
) -> impl Iterator<Item = BlockLinearMip> {
    let blocks = |extent: u32, block: u32| u64::from(extent.max(1).div_ceil(block));
    (0..levels).scan((0, base.z), move |(layer_size, depth_shift), level| {
        let w = (width >> level).max(1);
        let h = (height >> level).max(1);
        let d = (depth >> level).max(1);
        let rows = blocks(h, format.block_height);
        let height_shift = fit_block(base.y, GOB_HEIGHT, rows);
        // Mip depth halves at most once per level. Carry the last level's
        // depth through this walk instead of starting at level zero again.
        if level != 0 && *depth_shift > 0 && u64::from(d) <= (1 << *depth_shift) >> 1 {
            *depth_shift -= 1;
        }
        let row_bytes = align(
            blocks(w, format.block_width) * u64::from(format.bytes_per_block),
            GOB_WIDTH,
        );
        let block_rows = GOB_HEIGHT << height_shift;
        let block_depth = 1u64 << *depth_shift;
        let size = row_bytes * align(rows, block_rows) * align(u64::from(d), block_depth);
        let offset = *layer_size;
        *layer_size += size;
        Some(BlockLinearMip {
            offset,
            shape: BlockShape {
                y: height_shift,
                z: *depth_shift,
            },
            size,
        })
    })
}

/// Byte offset of mip level `level` within a block-linear surface (levels
/// follow each other, each padded to its own block size).
pub fn block_linear_level_offset(
    format: FormatInfo,
    width: u32,
    height: u32,
    depth: u32,
    layers: impl Into<Layers>,
    level: u32,
) -> u64 {
    let layers: Layers = layers.into();
    if level == 0 {
        return 0;
    }
    levels_size(format, width, height, depth, layers, level).0
}

/// Byte offset of block (`x`, `y`, `z`) (in format blocks; `z` in slices)
/// within level 0 of a block-linear surface `width` x `height` x `depth`
/// texels: GOBs of 64 bytes x 8 rows stacked vertically, then in depth, into
/// blocks of the height and depth `block_linear_size` chooses; blocks laid
/// out left to right, then top to bottom, then front to back. Within a GOB,
/// bytes follow the Switch 2 GPU's swizzle: the Tegra X1 layout (NVIDIA
/// open-gpu-doc) with bits 5 and 6 of the in-GOB offset swapped (Eden-NS2
/// `NativeGobOffset`; confirmed here on the loading screen's BC7 sprite
/// sheet, which de-tiles cleanly only this way).
pub fn block_linear_offset(
    format: FormatInfo,
    width: u32,
    height: u32,
    depth: u32,
    layers: impl Into<Layers>,
    x: u32,
    y: u32,
    z: u32,
) -> u64 {
    let layers: Layers = layers.into();
    let shape = base_block_shape(format, height, depth, layers);
    block_linear_offset_in(format, width, height, shape, x, y, z)
}

/// How many blocks from column `x` of a row lie at consecutive addresses:
/// within a GOB, 16-byte runs of a row are contiguous, so blocks whose size
/// divides 16 run to the next 16-byte boundary (at least one block).
pub fn block_linear_run(format: FormatInfo, x: u32) -> u32 {
    let bytes = format.bytes_per_block;
    if bytes == 0 || 16 % bytes != 0 {
        return 1;
    }
    (16 - (x * bytes) % 16) / bytes
}

/// As `block_linear_offset`, within a level `width` x `height` texels
/// whose blocks have `shape` (see `level_block_shape`).
pub fn block_linear_offset_in(
    format: FormatInfo,
    width: u32,
    height: u32,
    shape: BlockShape,
    x: u32,
    y: u32,
    z: u32,
) -> u64 {
    let rows = u64::from(height.max(1).div_ceil(format.block_height));
    let (gobs_y, gobs_z) = (1u64 << shape.y, 1u64 << shape.z);
    let block_size = GOB_SIZE * gobs_y * gobs_z;
    let row_bytes = align(
        u64::from(width.max(1).div_ceil(format.block_width)) * u64::from(format.bytes_per_block),
        GOB_WIDTH,
    );
    let blocks_x = row_bytes / GOB_WIDTH;
    let blocks_y = rows.div_ceil(GOB_HEIGHT * gobs_y);
    let byte_x = u64::from(x) * u64::from(format.bytes_per_block);
    let (y, z) = (u64::from(y), u64::from(z));
    let (gob_x, gob_y) = (byte_x / GOB_WIDTH, y / GOB_HEIGHT);
    let block = (z / gobs_z * blocks_y + gob_y / gobs_y) * blocks_x + gob_x;
    let gob_in_block = (z % gobs_z) * gobs_y + gob_y % gobs_y;
    let (bx, by) = (byte_x % GOB_WIDTH, y % GOB_HEIGHT);
    let within = (bx / 32) * 256
        + (by / 4) * 128
        + ((bx % 32) / 16) * 64
        + ((by % 4) / 2) * 32
        + (by % 2) * 16
        + bx % 16;
    block * block_size + gob_in_block * GOB_SIZE + within
}

/// The 16-byte runs of row `y` (in blocks) of slice `z`, as
/// (byte offset in the row, byte offset in the level), for formats whose
/// block size divides 16: the same offsets as `block_linear_offset_in` at
/// every 16th byte, with the row's block and GOB worked out once. Within a
/// GOB a row's four runs are 64 and 256 bytes apart (see
/// `block_linear_offset`).
pub fn block_linear_row_runs(
    format: FormatInfo,
    width: u32,
    height: u32,
    shape: BlockShape,
    y: u32,
    z: u32,
) -> impl Iterator<Item = (u64, u64)> {
    let rows = u64::from(height.max(1).div_ceil(format.block_height));
    let (gobs_y, gobs_z) = (1u64 << shape.y, 1u64 << shape.z);
    let block_size = GOB_SIZE * gobs_y * gobs_z;
    let used =
        u64::from(width.max(1).div_ceil(format.block_width)) * u64::from(format.bytes_per_block);
    let blocks_x = align(used, GOB_WIDTH) / GOB_WIDTH;
    let blocks_y = rows.div_ceil(GOB_HEIGHT * gobs_y);
    let (y, z) = (u64::from(y), u64::from(z));
    let gob_y = y / GOB_HEIGHT;
    let first_block = (z / gobs_z * blocks_y + gob_y / gobs_y) * blocks_x;
    let gob_in_block = (z % gobs_z) * gobs_y + gob_y % gobs_y;
    let by = y % GOB_HEIGHT;
    let row_in_gob = (by / 4) * 128 + ((by % 4) / 2) * 32 + (by % 2) * 16;
    let start = first_block * block_size + gob_in_block * GOB_SIZE + row_in_gob;
    (0..used.div_ceil(16)).map(move |run| {
        let gob = start + run / 4 * block_size;
        let within = (run % 4 / 2) * 256 + (run % 2) * 64;
        (run * 16, gob + within)
    })
}

/// Untile one band of a mip slice. The source starts at the mip, the
/// packed destination at its first requested row. As for
/// `block_linear_row_runs`, the format's block size must divide 16.
pub(crate) fn unpack_block_linear_slice(
    tiled: &[u8],
    packed: &mut [u8],
    format: FormatInfo,
    extent: [u32; 2],
    shape: BlockShape,
    first_row: u32,
    z: u32,
) {
    // Large uncompressed bands can occupy most of the 64 MiB ring.
    // Compressed layers already have their own decoder workers.
    if packed.len() < 8 << 20 || format.block_width != 1 || format.block_height != 1 {
        return copy_block_linear::<false>(tiled, packed, format, extent, shape, first_row, z);
    }
    static WORKERS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let workers = *WORKERS.get_or_init(|| {
        std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(4)
    });
    unpack_rows(tiled, packed, format, extent, shape, first_row, z, workers);
}

#[allow(clippy::too_many_arguments)]
fn unpack_rows(
    tiled: &[u8],
    packed: &mut [u8],
    format: FormatInfo,
    extent: [u32; 2],
    shape: BlockShape,
    first_row: u32,
    z: u32,
    workers: usize,
) {
    let unpack =
        |row, out: &mut [u8]| copy_block_linear::<false>(tiled, out, format, extent, shape, row, z);
    if workers <= 1 {
        return unpack(first_row, packed);
    }
    let row_bytes = extent[0] as usize * format.bytes_per_block as usize;
    // Keep complete eight-row GOBs together on aligned bands. All
    // workers address the original mip, including nonzero band starts.
    let rows = (packed.len() / row_bytes)
        .div_ceil(workers)
        .next_multiple_of(8);
    std::thread::scope(|scope| {
        let mut bands = packed.chunks_mut(rows * row_bytes);
        let first = bands.next().unwrap();
        for (i, band) in bands.enumerate() {
            let start = first_row + ((i + 1) * rows) as u32;
            scope.spawn(move || unpack(start, band));
        }
        unpack(first_row, first);
    });
}

/// Write packed rows to a tiled 2D image. Keep its padding, which can
/// be visible through another texture over the same storage.
pub(crate) fn pack_block_linear_level(
    packed: &[u8],
    tiled: &mut [u8],
    format: FormatInfo,
    extent: [u32; 2],
    shape: BlockShape,
) {
    copy_block_linear::<true>(packed, tiled, format, extent, shape, 0, 0);
}

fn copy_block_linear<const PACK: bool>(
    source: &[u8],
    dest: &mut [u8],
    format: FormatInfo,
    [width, height]: [u32; 2],
    shape: BlockShape,
    first_row: u32,
    z: u32,
) {
    let row_bytes = width.div_ceil(format.block_width) as usize * format.bytes_per_block as usize;
    let (packed_len, tiled_len) = if PACK {
        (source.len(), dest.len())
    } else {
        (dest.len(), source.len())
    };
    if packed_len == 0 {
        return;
    }
    debug_assert!(packed_len.is_multiple_of(row_bytes));
    let rows = packed_len / row_bytes;
    let step = (GOB_SIZE as usize) << (shape.y + shape.z);
    let mut row = 0;
    while row < rows {
        let y = first_row + row as u32;
        let count = (8 - y as usize % 8).min(rows - row);
        let offset = row * row_bytes;
        let mut copied = 0;

        // A GOB contains eight 64-byte rows. Neighboring GOBs along a
        // row can be many pages apart. Read or write all eight lines
        // before moving right to keep accesses to each GOB together.
        if count == 8 && row_bytes >= 64 {
            let start = block_linear_offset_in(format, width, height, shape, 0, y, z) as usize;
            let columns = row_bytes / 64;
            let span = (columns - 1) * step + 512;
            if tiled_len.saturating_sub(start) >= span {
                let band = offset..offset + 8 * row_bytes;
                let tiles = start..start + span;
                if PACK {
                    pack_gobs(&source[band], &mut dest[tiles], row_bytes, step);
                } else {
                    unpack_gobs(&source[tiles], &mut dest[band], row_bytes, step);
                }
                copied = columns * 64;
            }
        }

        // Retain the per-run checks on partial GOBs and clipped storage.
        if copied < row_bytes {
            for line in row..row + count {
                let y = first_row + line as u32;
                for (x, tiled) in
                    block_linear_row_runs(format, width, height, shape, y, z).skip(copied / 16)
                {
                    let x = x as usize;
                    let len = (row_bytes - x).min(16);
                    let begin = line * row_bytes + x;
                    let packed = begin..begin + len;
                    let tiled = tiled as usize..tiled as usize + len;
                    if PACK {
                        if let Some(out) = dest.get_mut(tiled) {
                            out.copy_from_slice(&source[packed]);
                        }
                    } else if let Some(bytes) = source.get(tiled) {
                        dest[packed].copy_from_slice(bytes);
                    } else {
                        dest[packed].fill(0);
                    }
                }
            }
        }
        row += count;
    }
}

// The first 16-byte run of each row in a GOB. Its other three runs
// start 64, 256 and 320 bytes later (see block_linear_offset_in).
const GOB_LINES: [usize; 8] = [0, 16, 32, 48, 128, 144, 160, 176];

fn unpack_gobs(tiled: &[u8], packed: &mut [u8], row_bytes: usize, step: usize) {
    let mut lines = packed.chunks_exact_mut(row_bytes);
    let mut rows: [&mut [u8]; 8] =
        std::array::from_fn(|_| lines.next().expect("eight rows in a GOB"));
    for (col, block) in tiled.chunks(step).enumerate() {
        let gob = &block[..512];
        let x = col * 64;
        for (line, by) in rows.iter_mut().zip(GOB_LINES) {
            let line = &mut line[x..x + 64];
            line[..16].copy_from_slice(&gob[by..by + 16]);
            line[16..32].copy_from_slice(&gob[by + 64..by + 80]);
            line[32..48].copy_from_slice(&gob[by + 256..by + 272]);
            line[48..64].copy_from_slice(&gob[by + 320..by + 336]);
        }
    }
}

fn pack_gobs(packed: &[u8], tiled: &mut [u8], row_bytes: usize, step: usize) {
    let mut lines = packed.chunks_exact(row_bytes);
    let rows: [&[u8]; 8] = std::array::from_fn(|_| lines.next().expect("eight rows in a GOB"));
    for (col, block) in tiled.chunks_mut(step).enumerate() {
        let gob = &mut block[..512];
        let x = col * 64;
        for (line, by) in rows.iter().zip(GOB_LINES) {
            let line = &line[x..x + 64];
            gob[by..by + 16].copy_from_slice(&line[..16]);
            gob[by + 64..by + 80].copy_from_slice(&line[16..32]);
            gob[by + 256..by + 272].copy_from_slice(&line[32..48]);
            gob[by + 320..by + 336].copy_from_slice(&line[48..64]);
        }
    }
}

#[allow(clippy::unwrap_used)]
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_unpack_preserves_partial_bands_and_clipped_storage() {
        for (format, width, height, first, rows, z) in [
            (50, 12288, 128, 8, 113, 0),
            (37, 131, 261, 3, 257, 1),
            (1, 31, 35, 2, 33, 0),
            (50, 2048, 2048, 0, 2048, 0),
        ] {
            let format = info(format).unwrap();
            let shape = base_block_shape(format, height, z + 1, 1);
            let size = block_linear_size(format, width, height, z + 1, 1, 1).0;
            let source: Vec<_> = (0..size)
                .map(|i| (i ^ (i >> 8) ^ (i >> 17)) as u8)
                .collect();
            for input in [&source[..], &source[..source.len() * 3 / 4]] {
                let mut expected = vec![0; (width * rows * format.bytes_per_block) as usize];
                let mut actual = vec![0xcc; expected.len()];
                copy_block_linear::<false>(
                    input,
                    &mut expected,
                    format,
                    [width, height],
                    shape,
                    first,
                    z,
                );
                unpack_rows(
                    input,
                    &mut actual,
                    format,
                    [width, height],
                    shape,
                    first,
                    z,
                    4,
                );
                assert!(actual == expected);
                actual.fill(0xcc);
                unpack_block_linear_slice(
                    input,
                    &mut actual,
                    format,
                    [width, height],
                    shape,
                    first,
                    z,
                );
                assert!(actual == expected);
            }
        }
    }

    #[test]
    #[ignore = "manual 288 MiB tiled depth upload timing on Vulkan"]
    fn tiled_depth_upload_cost() {
        use echora_gpu::{
            ash::vk,
            draw::{ImageShape, TextureSource, UploadRegion},
            renderer::Renderer,
            vulkan::Gpu,
        };
        let mut renderer = Renderer::new(Gpu::new().unwrap()).unwrap();
        let format = info(50).unwrap();
        let width = 12288;
        let height = 12288;
        let shape = base_block_shape(format, height, 1, 1);
        let bytes = block_linear_size(format, width, height, 1, 1, 1).0 as usize;
        let tiled: Vec<_> = (0..bytes)
            .map(|i| (i ^ (i >> 8) ^ (i >> 17)) as u8)
            .collect();
        let source = TextureSource::Upload {
            key: 7,
            generation: 1,
            width,
            height,
            shape: ImageShape::D2 { layers: 1 },
            format: vk::Format::D16_UNORM,
            texels: Default::default(),
            levels: vec![UploadRegion {
                width,
                height,
                depth: 1,
                layer: 0,
                level: 0,
                offset: 0,
            }]
            .into(),
        };
        for pass in 0..7 {
            for i in 0..2 {
                let workers = if (pass + i) % 2 == 0 { 1 } else { 4 };
                let mut unpack = std::time::Duration::ZERO;
                let start = std::time::Instant::now();
                renderer
                    .upload_generated_bands(&source, bytes, 1, |bands, output| {
                        let now = std::time::Instant::now();
                        assert_eq!(bands.len(), 1);
                        unpack_rows(
                            &tiled,
                            output,
                            format,
                            [width, height],
                            shape,
                            bands[0].1,
                            0,
                            workers,
                        );
                        unpack += now.elapsed();
                        Ok(())
                    })
                    .unwrap();
                renderer.flush().unwrap();
                let total = start.elapsed();
                assert!(renderer.has_upload(7, 1));
                eprintln!(
                    "depth-upload {pass} {workers} {} {}",
                    unpack.as_micros(),
                    total.as_micros()
                );
                renderer.forget_upload(7);
                renderer.flush().unwrap();
            }
        }
    }

    #[test]
    fn unpacking_block_linear_bands_matches_row_runs() {
        // Exercise mip offsets, nonzero bands and slices, a partial GOB on
        // both axes, and layers whose height and depth differ from level 0.
        for index in [1, 37, 46, 77, 121, 123, 134] {
            let format = info(index).unwrap();
            for dims @ [width, height, depth] in [
                [127, 103, 1],
                [128, 128, 1],
                [131, 67, 5],
                [1024, 33, 1],
                [3, 17, 1],
                [80, 320, 3],
            ] {
                for shape in [
                    None,
                    Some(BlockShape { y: 1, z: 0 }),
                    Some(BlockShape { y: 2, z: 1 }),
                ] {
                    let layout = Layers { count: 2, shape };
                    let size =
                        block_linear_size(format, width, height, depth, layout, 3).0 as usize;
                    let bytes: Vec<_> = (0..size)
                        .map(|i| ((i ^ (i >> 5) ^ (i >> 13)).wrapping_mul(37)) as u8)
                        .collect();
                    for (level, mip) in block_linear_mips(format, dims, layout, 3).enumerate() {
                        let [w, h, d] = dims.map(|dim| (dim >> level).max(1));
                        let row_bytes = w.div_ceil(format.block_width) as usize
                            * format.bytes_per_block as usize;
                        let rows = h.div_ceil(format.block_height);
                        let src = &bytes[size / 2 + mip.offset as usize..];
                        for z in 0..d {
                            for first in [0, 3, 8].into_iter().filter(|&n| n < rows) {
                                let count = (rows - first).min(27);
                                let mut expected = Vec::new();
                                for row in first..first + count {
                                    for (at, off) in
                                        block_linear_row_runs(format, w, h, mip.shape, row, z)
                                    {
                                        let length = (row_bytes - at as usize).min(16);
                                        expected.extend_from_slice(&src[off as usize..][..length]);
                                    }
                                }
                                let mut actual = vec![0xa5; expected.len() + 9];
                                unpack_block_linear_slice(
                                    src,
                                    &mut actual[5..5 + expected.len()],
                                    format,
                                    [w, h],
                                    mip.shape,
                                    first,
                                    z,
                                );
                                assert_eq!(
                                    &actual[5..5 + expected.len()],
                                    expected,
                                    "format {index}, mip {level} slice {z} row {first} {shape:?}"
                                );
                                assert_eq!(&actual[..5], &[0xa5; 5]);
                                assert_eq!(&actual[5 + expected.len()..], &[0xa5; 4]);
                            }
                        }
                    }
                }
            }
        }
    }
    #[test]
    fn unpacking_a_short_level_zeroes_each_missing_run() {
        let format = info(1).unwrap();
        let shape = BlockShape { y: 0, z: 0 };
        let mut expected = vec![0; 8 * 131];
        let bytes: Vec<_> = (0u32..1536).map(|i| ((i + 17) ^ (i >> 8)) as u8).collect();
        for n in [
            0, 1, 15, 16, 17, 63, 64, 80, 511, 512, 513, 994, 1024, 1026, 1027, 1400, 1535, 1536,
        ] {
            let raw = &bytes[..n];
            for (row, line) in expected.chunks_exact_mut(131).enumerate() {
                for (at, off) in block_linear_row_runs(format, 131, 8, shape, row as u32, 0) {
                    let start = at as usize;
                    let length = (131 - start).min(16);
                    let dst = &mut line[start..start + length];
                    if let Some(slice) = raw.get(off as usize..off as usize + length) {
                        dst.copy_from_slice(slice);
                    } else {
                        dst.fill(0)
                    }
                }
            }
            let mut out = vec![0xcc; expected.len()];
            unpack_block_linear_slice(raw, &mut out, format, [131, 8], shape, 0, 0);
            assert_eq!(out, expected, "{n} bytes");
        }
    }

    #[test]
    fn packing_a_level_preserves_padding_and_clipped_runs() {
        for (index, width, height) in [(1, 131, 23), (37, 192, 120), (121, 649, 288), (77, 4, 1)] {
            let format = info(index).unwrap();
            let shape = level_block_shape(format, height, 1, 1, 0);
            let size = block_linear_size(format, width, height, 1, 1, 1).0 as usize;
            let rows = height.div_ceil(format.block_height) as usize;
            let row_bytes =
                width.div_ceil(format.block_width) as usize * format.bytes_per_block as usize;
            let pixels: Vec<_> = (0..rows * row_bytes)
                .map(|i| (i ^ (i >> 4) ^ (i >> 10)) as u8)
                .collect();
            for len in [0, 7, 16, 511, size - 13, size] {
                let mut expected = vec![0xac; len];
                let mut actual = expected.clone();
                for (row, line) in pixels.chunks_exact(row_bytes).enumerate() {
                    for (at, off) in
                        block_linear_row_runs(format, width, height, shape, row as u32, 0)
                    {
                        let start = at as usize;
                        let length = 16.min(row_bytes - start);
                        if let Some(dst) = expected.get_mut(off as usize..off as usize + length) {
                            dst.copy_from_slice(&line[start..start + length]);
                        }
                    }
                }
                pack_block_linear_level(&pixels, &mut actual, format, [width, height], shape);
                assert_eq!(actual, expected);
                if len == size {
                    let mut output = vec![0; pixels.len()];
                    unpack_block_linear_slice(
                        &actual,
                        &mut output,
                        format,
                        [width, height],
                        shape,
                        0,
                        0,
                    );
                    assert_eq!(output, pixels);
                }
            }
        }
    }

    #[test]
    fn row_runs_match_block_offsets() {
        // 1-, 4-, 8- and 16-byte blocks, uneven sizes, deep and tall blocks.
        for format in [1, 37, 46, 66].into_iter().filter_map(info) {
            for (width, height, depth) in [(100, 37, 1), (300, 200, 1), (64, 64, 9), (5, 3, 1)] {
                for level in 0..3 {
                    let (w, h, d) = (
                        (width >> level).max(1),
                        (height >> level).max(1),
                        (depth >> level).max(1),
                    );
                    let shape = level_block_shape(format, height, depth, 1, level);
                    let rows = h.div_ceil(format.block_height);
                    for z in 0..d {
                        for y in 0..rows {
                            for (byte, offset) in block_linear_row_runs(format, w, h, shape, y, z) {
                                let x = (byte / u64::from(format.bytes_per_block)) as u32;
                                assert_eq!(
                                    offset,
                                    block_linear_offset_in(format, w, h, shape, x, y, z),
                                    "format {} {w}x{h}x{d} block ({x}, {y}, {z})",
                                    format.name
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn runs_are_contiguous_to_the_next_16_bytes() {
        let format = info(37).unwrap();
        let bytes = format.bytes_per_block;
        for x in 0..96u32 {
            let run = block_linear_run(format, x);
            let start = block_linear_offset(format, 96, 32, 1, 1, x, 5, 0);
            for step in 0..run {
                assert_eq!(
                    block_linear_offset(format, 96, 32, 1, 1, x + step, 5, 0),
                    start + u64::from(step * bytes)
                );
            }
        }
    }

    #[test]
    fn mip_levels_follow_each_other() {
        // BC7 1024x2048: level 0 is 256x512 blocks of 16 bytes, an exact
        // number of 16-GOB blocks; level 1 starts right after it.
        let format = FormatInfo {
            name: "BC7_UNORM",
            block_width: 4,
            block_height: 4,
            bytes_per_block: 16,
        };
        assert_eq!(block_linear_level_offset(format, 1024, 2048, 1, 1, 0), 0);
        assert_eq!(
            block_linear_level_offset(format, 1024, 2048, 1, 1, 1),
            256 * 16 * 512
        );
        let two = block_linear_size(format, 1024, 2048, 1, 1, 2).0;
        assert_eq!(block_linear_level_offset(format, 1024, 2048, 1, 1, 2), two);
    }

    #[test]
    fn advancing_mips_preserves_offsets_and_block_shapes() {
        for format in [1, 37, 66, 123].into_iter().filter_map(info) {
            for ([width, height, depth], layers) in [
                ([1365, 1365, 1], Layers::from(90)),
                ([65, 33, 17], Layers::from(1)),
                (
                    [135, 71, 10],
                    Layers {
                        count: 1,
                        shape: Some(BlockShape { y: 2, z: 4 }),
                    },
                ),
            ] {
                let dimensions = [width, height, depth];
                let walk = || block_linear_mips(format, dimensions, layers, 7);
                for (level, mip) in (0..7).zip(walk()) {
                    assert_eq!(walk().nth(level as usize), Some(mip));
                    assert_eq!(
                        mip.offset,
                        block_linear_level_offset(format, width, height, depth, layers, level)
                    );
                    assert_eq!(
                        mip.shape,
                        level_block_shape(format, height, depth, layers, level)
                    );
                }
            }
        }
    }

    #[test]
    fn formats_follow_the_nn_gfx_table() {
        assert_eq!(info(37).unwrap().bytes_per_block, 4);
        assert_eq!(info(66).unwrap().bytes_per_block, 8);
        assert_eq!(info(128).unwrap().block_width, 8);
        assert_eq!(info(148).unwrap().block_height, 12);
        assert!(info(0).is_none());
    }

    #[test]
    fn block_linear_sizes() {
        let rgba8 = info(37).unwrap();
        // 1280x720 RGBA8: 5120-byte rows; 720 rows fit a 16-GOB (128-row)
        // block height, so rows round up to 768.
        assert_eq!(block_linear_size(rgba8, 1280, 720, 1, 1, 1).0, 5120 * 768);
        // A 4x4 texture still occupies one GOB (64 bytes x 8 rows).
        assert_eq!(block_linear_size(rgba8, 4, 4, 1, 1, 1).0, 512);
        // 16x16 BC1 is 4x4 blocks: one GOB.
        assert_eq!(block_linear_size(info(66).unwrap(), 16, 16, 1, 1, 1).0, 512);
        // Switch 2 swizzle: byte 16 of row 0 is 64 bytes in; row 1 starts
        // 16 bytes in, row 2 at 32 and row 4 at 128; byte 32 of row 0 opens
        // the second half-GOB.
        assert_eq!(block_linear_offset(rgba8, 64, 8, 1, 1, 4, 0, 0), 64);
        assert_eq!(block_linear_offset(rgba8, 64, 8, 1, 1, 0, 1, 0), 16);
        assert_eq!(block_linear_offset(rgba8, 64, 8, 1, 1, 8, 0, 0), 256);
        assert_eq!(block_linear_offset(rgba8, 64, 8, 1, 1, 0, 2, 0), 32);
        assert_eq!(block_linear_offset(rgba8, 64, 8, 1, 1, 0, 4, 0), 128);
        assert_eq!(
            block_linear_offset(rgba8, 64, 8, 1, 1, 12, 7, 0),
            256 + 128 + 64 + 32 + 16
        );
        // 64x16 RGBA8: 256-byte rows are four GOBs wide; the block holds two
        // GOBs vertically, so row 8 is the second GOB of the first block.
        assert_eq!(block_linear_offset(rgba8, 64, 16, 1, 1, 0, 8, 0), 512);
        assert_eq!(block_linear_offset(rgba8, 64, 16, 1, 1, 16, 0, 0), 1024);
        // 16x8x4 RGBA8: one GOB per slice, four slices per block (depth
        // shift 2), so slice 2 is the third GOB of the only block.
        assert_eq!(block_linear_offset(rgba8, 16, 8, 4, 1, 0, 0, 2), 1024);
        assert_eq!(block_linear_size(rgba8, 16, 8, 4, 1, 1).0, 2048);
        // Two layers of a 4x4 texture: each layer starts on a GOB.
        assert_eq!(block_linear_size(rgba8, 4, 4, 1, 2, 1).0, 1024);
        // Arrays: one-GOB-high blocks whatever the height (the 2D rule
        // gives a 1000-row texture 16-GOB blocks).
        let r16 = info(6).unwrap();
        assert_eq!(base_block_shape(r16, 1000, 1, 1), BlockShape { y: 4, z: 0 });
        assert_eq!(base_block_shape(r16, 1000, 1, 8), BlockShape { y: 0, z: 0 });
        assert_eq!(
            block_linear_offset(r16, 1360, 1000, 1, 8, 0, 8, 0),
            2752 * 8
        );
    }

    #[test]
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    fn astc_srgb_decodes_constant_colors_and_invalid_blocks() {
        if !super::srgb::available() {
            return;
        }
        let mut block = [0xff; 16];
        block[..2].copy_from_slice(&[0xfc, 0xfd]);
        for (out, value) in block[8..]
            .chunks_exact_mut(2)
            .zip([0x12ffu16, 0x2081, 0xff02, 0x3980])
        {
            out.copy_from_slice(&value.to_le_bytes());
        }
        let mut blocks = [0; 32];
        blocks[..16].copy_from_slice(&block);
        let mut output = [0; 7 * 3 * 4];
        decode_astc_with_workers(&blocks, &mut output, [7, 3, 1], f("ASTC_SRGB", 4, 4, 16), 1)
            .unwrap();
        for (index, rgba) in output.as_chunks::<4>().0.iter().enumerate() {
            let expected = if index % 7 < 4 {
                [0x12, 0x20, 0xff, 0x39]
            } else {
                [255, 0, 255, 255]
            };
            assert_eq!(*rgba, expected);
        }
    }

    #[test]
    fn astc_bands_match_whole_slices_at_block_edges() {
        let info = f("ASTC", 5, 4, 16);
        let (width, height, depth) = (1027_u32, 795_u32, 2);
        let count = width.div_ceil(5) * height.div_ceil(4) * depth;
        let mut source = Vec::new();
        for block in 0..count {
            // Void-extent blocks carry a constant color. Vary it so a
            // shifted band, slice or tail produces different output.
            let color = block.to_le_bytes();
            source.extend_from_slice(&[0xfc, 0xfd, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff]);
            for channel in color {
                source.extend_from_slice(&[channel, channel]);
            }
        }
        let mut single = vec![0; (width * height * depth * 4) as usize];
        let mut parallel = single.clone();
        let extent = [width, height, depth];
        decode_astc_with_workers(&source, &mut single, extent, info, 1).unwrap();
        decode_astc_with_workers(&source, &mut parallel, extent, info, 4).unwrap();
        assert_eq!(single, parallel);
    }

    #[test]
    fn astc_array_workers_preserve_layer_order_at_partial_blocks() {
        let extent = [321, 241, 1];
        let layer_bytes = extent[0] as usize * extent[1] as usize * 4;
        let layers = 12;
        let gather = |layer: usize, out: &mut [u8]| {
            for (index, block) in out.chunks_exact_mut(16).enumerate() {
                block[..8].copy_from_slice(&[0xfc, 0xfd, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff]);
                let color = [layer as u8, index as u8, (index >> 8) as u8, 255];
                for (word, channel) in block[8..].chunks_exact_mut(2).zip(color) {
                    word.fill(channel);
                }
            }
        };
        for name in ["ASTC", "ASTC_SRGB"] {
            let info = f(name, 5, 4, 16);
            let mut serial = vec![0; layers * layer_bytes];
            let mut parallel = serial.clone();
            decode_astc_layers_with_workers(&mut serial, extent, info, 1, gather).unwrap();
            decode_astc_layers_with_workers(&mut parallel, extent, info, 4, gather).unwrap();
            assert_eq!(parallel, serial);
            for (layer, bytes) in parallel.chunks_exact(layer_bytes).enumerate() {
                assert_eq!(&bytes[..4], &[layer as u8, 0, 0, 255]);
            }
        }
    }

    #[test]
    fn minimal_layout_takes_one_gob_blocks_when_smaller() {
        // ASTC 5x5, 192x768: 154 block rows pick 16-GOB blocks (256 rows
        // stored); one-GOB blocks store 160.
        let astc = info(123).unwrap();
        let minimal = texture_layers(astc, 192, 768, 1, 1, 1, TEXTURE_FLAG_MINIMAL_LAYOUT, None);
        assert_eq!(minimal.shape, Some(BlockShape { y: 0, z: 0 }));
        assert_eq!(
            base_block_shape(astc, 768, 1, minimal),
            BlockShape { y: 0, z: 0 }
        );
        assert_eq!(
            block_linear_size(astc, 192, 768, 1, minimal, 1).0,
            640 * 160
        );
        let usual = texture_layers(astc, 192, 768, 1, 1, 1, 0, None);
        assert_eq!(usual.shape, None);
        // A packaged layout's byte 0 gives the block height.
        let packaged = texture_layers(astc, 192, 768, 1, 1, 10, 4, Some(0));
        assert_eq!(
            base_block_shape(astc, 768, 1, packaged),
            BlockShape { y: 0, z: 0 }
        );
        assert_eq!(block_linear_size(astc, 192, 768, 1, usual, 1).0, 640 * 256);
        // 64 rows of RGBA8 fill their 8-GOB block: the flag changes nothing.
        let rgba8 = info(37).unwrap();
        assert_eq!(
            texture_layers(rgba8, 16, 64, 1, 1, 1, TEXTURE_FLAG_MINIMAL_LAYOUT, None).shape,
            None
        );
    }
}
