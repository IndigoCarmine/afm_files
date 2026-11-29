//! ImageJ / Fiji files: ROI sets (`RoiSet.zip`, the format of the ROI Manager) and a calibrated 32-bit TIFF.
//!
//! ROI layout follows ImageJ's `RoiEncoder` / `RoiDecoder` (big-endian, 64-byte header). Coordinates are ImageJ
//! pixel coordinates: pixel `i` covers `[i, i + 1)`, so the centre of pixel `i` is `i + 0.5`.

const SUB_PIXEL_RESOLUTION: u16 = 128;
const VERSION: u16 = 228;
const TYPE_POLYGON: u8 = 0;
const TYPE_OVAL: u8 = 2;

/// One ROI.
pub enum Roi {
    /// Ellipse inscribed in the box `(left, top, width, height)`, sub-pixel.
    Oval {
        left: f64,
        top: f64,
        width: f64,
        height: f64,
    },
    /// Closed polygon, sub-pixel vertices.
    Polygon(Vec<(f64, f64)>),
}

impl Roi {
    pub fn circle(cx: f64, cy: f64, r: f64) -> Self {
        Roi::Oval {
            left: cx - r,
            top: cy - r,
            width: 2.0 * r,
            height: 2.0 * r,
        }
    }

    /// `.roi` file contents, with the name in the second header (as ImageJ writes it).
    pub fn encode_named(&self, name: &str) -> Vec<u8> {
        let mut b = self.encode();
        let h2 = b.len();
        b[60..64].copy_from_slice(&(h2 as u32).to_be_bytes());
        let mut header2 = [0u8; 64];
        let units: Vec<u16> = name.encode_utf16().collect();
        header2[16..20].copy_from_slice(&((h2 + 64) as u32).to_be_bytes()); // name offset
        header2[20..24].copy_from_slice(&(units.len() as u32).to_be_bytes()); // name length (chars)
        b.extend(header2);
        for u in units {
            b.extend(u.to_be_bytes());
        }
        b
    }

    /// `.roi` file contents.
    pub fn encode(&self) -> Vec<u8> {
        let mut b = vec![0u8; 64];
        b[0..4].copy_from_slice(b"Iout");
        put_u16(&mut b, 4, VERSION);
        put_u16(&mut b, 50, SUB_PIXEL_RESOLUTION);
        match self {
            Roi::Oval {
                left,
                top,
                width,
                height,
            } => {
                b[6] = TYPE_OVAL;
                put_bounds(&mut b, *left, *top, left + width, top + height);
                put_f32(&mut b, 18, *left as f32);
                put_f32(&mut b, 22, *top as f32);
                put_f32(&mut b, 26, *width as f32);
                put_f32(&mut b, 30, *height as f32);
            }
            Roi::Polygon(pts) => {
                b[6] = TYPE_POLYGON;
                let n = pts.len().min(u16::MAX as usize);
                let pts = &pts[..n];
                let (x0, x1) = pts.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |a, p| {
                    (a.0.min(p.0), a.1.max(p.0))
                });
                let (y0, y1) = pts.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |a, p| {
                    (a.0.min(p.1), a.1.max(p.1))
                });
                let (left, top) = put_bounds(&mut b, x0, y0, x1, y1);
                put_u16(&mut b, 16, n as u16);
                // integer coordinates relative to the bounds, then absolute floats
                for &(x, _) in pts {
                    b.extend(((x.floor() as i64 - left) as i16).to_be_bytes());
                }
                for &(_, y) in pts {
                    b.extend(((y.floor() as i64 - top) as i16).to_be_bytes());
                }
                for &(x, _) in pts {
                    b.extend((x as f32).to_be_bytes());
                }
                for &(_, y) in pts {
                    b.extend((y as f32).to_be_bytes());
                }
            }
        }
        b
    }
}

fn put_u16(b: &mut [u8], at: usize, v: u16) {
    b[at..at + 2].copy_from_slice(&v.to_be_bytes());
}

fn put_f32(b: &mut [u8], at: usize, v: f32) {
    b[at..at + 4].copy_from_slice(&v.to_be_bytes());
}

/// Integer bounds (top, left, bottom, right) at offsets 8..16; returns (left, top).
fn put_bounds(b: &mut [u8], x0: f64, y0: f64, x1: f64, y1: f64) -> (i64, i64) {
    let (left, top) = (x0.floor() as i64, y0.floor() as i64);
    let (right, bottom) = (x1.ceil() as i64, y1.ceil() as i64);
    for (at, v) in [(8, top), (10, left), (12, bottom), (14, right)] {
        b[at..at + 2]
            .copy_from_slice(&(v.clamp(i16::MIN as i64, i16::MAX as i64) as i16).to_be_bytes());
    }
    (left, top)
}

/// Zip archive with stored (uncompressed) entries, as ImageJ reads them.
pub fn zip_stored(entries: &[(String, Vec<u8>)]) -> Vec<u8> {
    let mut out = vec![];
    let mut central = vec![];
    for (name, data) in entries {
        let crc = crc32(data);
        let off = out.len() as u32;
        let header = |sig: u32, central: bool| {
            let mut h = vec![];
            h.extend(sig.to_le_bytes());
            if central {
                h.extend(20u16.to_le_bytes()); // made by
            }
            h.extend(20u16.to_le_bytes()); // version needed
            h.extend(0u16.to_le_bytes()); // flags
            h.extend(0u16.to_le_bytes()); // stored
            h.extend(0u16.to_le_bytes()); // time
            h.extend(0x21u16.to_le_bytes()); // date 1980-01-01
            h.extend(crc.to_le_bytes());
            h.extend((data.len() as u32).to_le_bytes());
            h.extend((data.len() as u32).to_le_bytes());
            h.extend((name.len() as u16).to_le_bytes());
            h.extend(0u16.to_le_bytes()); // extra
            if central {
                h.extend(0u16.to_le_bytes()); // comment
                h.extend(0u16.to_le_bytes()); // disk
                h.extend(0u16.to_le_bytes()); // internal attrs
                h.extend(0u32.to_le_bytes()); // external attrs
                h.extend(off.to_le_bytes());
            }
            h.extend(name.as_bytes());
            h
        };
        out.extend(header(0x0403_4b50, false));
        out.extend(data);
        central.extend(header(0x0201_4b50, true));
    }
    let cd_off = out.len() as u32;
    let cd_len = central.len() as u32;
    out.extend(central);
    out.extend(0x0605_4b50u32.to_le_bytes());
    out.extend([0u8; 4]); // disk numbers
    out.extend((entries.len() as u16).to_le_bytes());
    out.extend((entries.len() as u16).to_le_bytes());
    out.extend(cd_len.to_le_bytes());
    out.extend(cd_off.to_le_bytes());
    out.extend(0u16.to_le_bytes());
    out
}

pub fn crc32(data: &[u8]) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    for &b in data {
        c ^= b as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 {
                (c >> 1) ^ 0xEDB8_8320
            } else {
                c >> 1
            };
        }
    }
    !c
}

/// Little-endian 32-bit float TIFF (one strip) that ImageJ opens calibrated: pixel size `nm_per_px`, unit nm.
pub fn float_tiff(w: usize, h: usize, data: &[f32], nm_per_px: f64) -> Vec<u8> {
    assert_eq!(data.len(), w * h);
    let desc = format!(
        "ImageJ=1.54f\nunit=nm\nmin={}\nmax={}\n\0",
        min_of(data),
        max_of(data)
    );
    let n_tags: u16 = 13;
    let ifd_off = 8u32;
    let ifd_len = 2 + 12 * n_tags as u32 + 4;
    let desc_off = ifd_off + ifd_len;
    let res_off = desc_off + desc.len() as u32;
    let data_off = res_off + 16;
    // resolution = pixels per nm as a rational
    let den = 1_000_000u32;
    let num = ((den as f64) / nm_per_px)
        .round()
        .clamp(1.0, u32::MAX as f64) as u32;
    let mut b = vec![];
    b.extend(b"II");
    b.extend(42u16.to_le_bytes());
    b.extend(ifd_off.to_le_bytes());
    b.extend(n_tags.to_le_bytes());
    let mut tag = |id: u16, typ: u16, count: u32, value: u32| {
        b.extend(id.to_le_bytes());
        b.extend(typ.to_le_bytes());
        b.extend(count.to_le_bytes());
        if typ == 3 && count == 1 {
            b.extend((value as u16).to_le_bytes());
            b.extend(0u16.to_le_bytes());
        } else {
            b.extend(value.to_le_bytes());
        }
    };
    const SHORT: u16 = 3;
    const LONG: u16 = 4;
    tag(256, LONG, 1, w as u32); // width
    tag(257, LONG, 1, h as u32); // height
    tag(258, SHORT, 1, 32); // bits per sample
    tag(259, SHORT, 1, 1); // no compression
    tag(262, SHORT, 1, 1); // black is zero
    tag(270, 2, desc.len() as u32, desc_off); // ImageDescription
    tag(273, LONG, 1, data_off); // strip offset
    tag(277, SHORT, 1, 1); // samples per pixel
    tag(278, LONG, 1, h as u32); // rows per strip
    tag(279, LONG, 1, (w * h * 4) as u32); // strip bytes
    tag(282, 5, 1, res_off); // XResolution
    tag(283, 5, 1, res_off + 8); // YResolution
    tag(339, SHORT, 1, 3); // sample format: float
    b.extend(0u32.to_le_bytes()); // next IFD
    b.extend(desc.as_bytes());
    for _ in 0..2 {
        b.extend(num.to_le_bytes());
        b.extend(den.to_le_bytes());
    }
    debug_assert_eq!(b.len() as u32, data_off);
    for v in data {
        b.extend(v.to_le_bytes());
    }
    b
}

fn min_of(d: &[f32]) -> f32 {
    d.iter()
        .cloned()
        .filter(|v| v.is_finite())
        .fold(f32::INFINITY, f32::min)
}

fn max_of(d: &[f32]) -> f32 {
    d.iter()
        .cloned()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn be_u16(b: &[u8], at: usize) -> u16 {
        u16::from_be_bytes([b[at], b[at + 1]])
    }

    fn be_i16(b: &[u8], at: usize) -> i16 {
        i16::from_be_bytes([b[at], b[at + 1]])
    }

    fn be_f32(b: &[u8], at: usize) -> f32 {
        f32::from_be_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
    }

    #[test]
    fn crc32_known_value() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn oval_header() {
        let b = Roi::circle(10.5, 20.25, 4.0).encode();
        assert_eq!(b.len(), 64);
        assert_eq!(&b[0..4], b"Iout");
        assert_eq!(be_u16(&b, 4), 228);
        assert_eq!(b[6], TYPE_OVAL);
        // top, left, bottom, right
        assert_eq!(
            (
                be_i16(&b, 8),
                be_i16(&b, 10),
                be_i16(&b, 12),
                be_i16(&b, 14)
            ),
            (16, 6, 25, 15)
        );
        assert_eq!(be_u16(&b, 50), SUB_PIXEL_RESOLUTION);
        assert_eq!(
            (
                be_f32(&b, 18),
                be_f32(&b, 22),
                be_f32(&b, 26),
                be_f32(&b, 30)
            ),
            (6.5, 16.25, 8.0, 8.0)
        );
    }

    #[test]
    fn polygon_layout() {
        let pts = vec![(1.5, 2.5), (5.25, 2.0), (3.0, 7.75)];
        let b = Roi::Polygon(pts.clone()).encode();
        let n = 3;
        assert_eq!(b.len(), 64 + n * 2 * 2 + n * 4 * 2);
        assert_eq!(b[6], TYPE_POLYGON);
        assert_eq!(be_u16(&b, 16), 3);
        let (top, left) = (be_i16(&b, 8), be_i16(&b, 10));
        assert_eq!((top, left), (2, 1));
        assert_eq!(be_i16(&b, 64), 0); // x of vertex 0 relative to left
        assert_eq!(be_i16(&b, 64 + 2 * n), 0); // y of vertex 0 relative to top
        let fx = 64 + 4 * n;
        let fy = fx + 4 * n;
        for (i, p) in pts.iter().enumerate() {
            assert_eq!(be_f32(&b, fx + 4 * i) as f64, p.0);
            assert_eq!(be_f32(&b, fy + 4 * i) as f64, p.1);
        }
    }

    #[test]
    fn zip_structure() {
        let z = zip_stored(&[("a.roi".into(), vec![1, 2, 3]), ("b.roi".into(), vec![4])]);
        assert_eq!(&z[0..4], &[0x50, 0x4b, 0x03, 0x04]);
        let eocd = z.len() - 22;
        assert_eq!(&z[eocd..eocd + 4], &[0x50, 0x4b, 0x05, 0x06]);
        assert_eq!(u16::from_le_bytes([z[eocd + 10], z[eocd + 11]]), 2);
        let cd_off = u32::from_le_bytes(z[eocd + 16..eocd + 20].try_into().unwrap()) as usize;
        assert_eq!(&z[cd_off..cd_off + 4], &[0x50, 0x4b, 0x01, 0x02]);
        // first entry's data follows its 30-byte header and name
        assert_eq!(&z[30 + 5..30 + 8], &[1, 2, 3]);
    }

    /// Writes sample files to `$IMAGEJ_DUMP` for checking with an independent reader (roifile / tifffile / Fiji).
    #[test]
    #[ignore]
    fn dump_samples() {
        let Ok(dir) = std::env::var("IMAGEJ_DUMP") else {
            return;
        };
        let dir = std::path::PathBuf::from(dir);
        let poly: Vec<(f64, f64)> = (0..72)
            .map(|i| {
                let th = i as f64 * std::f64::consts::TAU / 72.0;
                (30.5 + 8.0 * th.cos(), 20.25 + 6.0 * th.sin())
            })
            .collect();
        let entries = vec![
            (
                "0001-c5.roi".to_string(),
                Roi::circle(10.5, 20.25, 4.0).encode_named("0001-c5"),
            ),
            (
                "0002-m1.roi".to_string(),
                Roi::Polygon(poly).encode_named("0002-m1"),
            ),
        ];
        std::fs::write(dir.join("sample_RoiSet.zip"), zip_stored(&entries)).unwrap();
        let data: Vec<f32> = (0..64 * 48)
            .map(|i| (i % 64) as f32 * 0.5 - (i / 64) as f32)
            .collect();
        std::fs::write(dir.join("sample.tif"), float_tiff(64, 48, &data, 1.95)).unwrap();
    }

    #[test]
    fn tiff_layout() {
        let t = float_tiff(3, 2, &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], 2.0);
        assert_eq!(&t[0..4], b"II*\0");
        let tail = &t[t.len() - 24..];
        let v: Vec<f32> = tail
            .chunks(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(v, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    }
}
