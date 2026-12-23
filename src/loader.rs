//! Background loading: decode, flatten, smooth, subtract the background and
//! calibrate on a worker thread, so the window stays responsive.

use afm_files::analysis::rolling_ball_subtract;
use afm_files::calibration::CalibrationTable;
use afm_files::parser::{load_spm, SpmImage};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Receiver, TryRecvError};

/// How a file is turned into an image.
#[derive(Clone, Debug, PartialEq)]
pub struct Processing {
    pub flatten_order: Option<u32>,
    pub smooth_sigma: f32,
    pub rolling_ball: bool,
    pub rolling_ball_radius: u32,
}

impl Default for Processing {
    fn default() -> Self {
        Self {
            flatten_order: Some(2),
            smooth_sigma: 0.0,
            rolling_ball: false,
            rolling_ball_radius: 30,
        }
    }
}

pub struct LoadRequest {
    pub path: PathBuf,
    pub processing: Processing,
    pub calibration: CalibrationTable,
}

type LoadResult = Result<SpmImage, String>;

fn load(req: &LoadRequest) -> LoadResult {
    let p = &req.processing;
    let mut img = load_spm(&req.path, p.flatten_order, p.smooth_sigma, None)?;
    if p.rolling_ball {
        img.data = rolling_ball_subtract(
            &img.data,
            img.samps_per_line,
            img.number_of_lines,
            p.rolling_ball_radius as usize,
        );
    }
    // Undo the instrument's distortion before anything reads the scan extents.
    if let Some(id) = img.instrument_id.clone() {
        img.apply_calibration(req.calibration.get(&id));
    }
    Ok(img)
}

struct Running {
    path: PathBuf,
    rx: Receiver<LoadResult>,
}

/// Runs one load at a time and remembers only the newest request made
/// meanwhile, so dragging a parameter does not pile up work.
#[derive(Default)]
pub struct Loader {
    running: Option<Running>,
    queued: Option<LoadRequest>,
    /// The running load was cancelled; drop its result.
    discard: bool,
}

impl Loader {
    pub fn request(&mut self, ctx: &egui::Context, req: LoadRequest) {
        if self.running.is_some() {
            self.queued = Some(req);
        } else {
            self.start(ctx, req);
        }
    }

    fn start(&mut self, ctx: &egui::Context, req: LoadRequest) {
        let (tx, rx) = channel();
        let path = req.path.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            // Repaints when the thread ends, by panic too: the closed channel
            // is what tells `poll` about it.
            struct Wake(egui::Context);
            impl Drop for Wake {
                fn drop(&mut self) {
                    self.0.request_repaint();
                }
            }
            let _wake = Wake(ctx);
            let tx = tx; // dropped before `_wake`
            let _ = tx.send(load(&req));
        });
        self.discard = false;
        self.running = Some(Running { path, rx });
    }

    /// Forget everything in flight.
    pub fn cancel(&mut self) {
        self.queued = None;
        self.discard = true;
    }

    /// The file whose image is on its way, if any.
    pub fn pending(&self) -> Option<&Path> {
        match (&self.queued, &self.running) {
            (Some(q), _) => Some(&q.path),
            (None, Some(r)) if !self.discard => Some(&r.path),
            _ => None,
        }
    }

    /// Collect a finished load. A result superseded by a request for another
    /// file is dropped; one superseded by new settings for the same file is
    /// still returned, as a preview.
    pub fn poll(&mut self, ctx: &egui::Context) -> Option<(PathBuf, LoadResult)> {
        let result = match self.running.as_ref()?.rx.try_recv() {
            Ok(r) => r,
            Err(TryRecvError::Empty) => return None,
            Err(TryRecvError::Disconnected) => {
                Err("Internal error while processing the file".to_string())
            }
        };
        let path = self.running.take()?.path;
        let superseded = self.discard || self.queued.as_ref().is_some_and(|q| q.path != path);
        if let Some(next) = self.queued.take() {
            self.start(ctx, next);
        }
        (!superseded).then_some((path, result))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(path: &str) -> LoadRequest {
        LoadRequest {
            path: path.into(),
            processing: Processing::default(),
            calibration: CalibrationTable::default(),
        }
    }

    /// A loader whose running job is answered by the test.
    fn running(path: &str) -> (Loader, std::sync::mpsc::Sender<LoadResult>) {
        let (tx, rx) = channel();
        let loader = Loader {
            running: Some(Running {
                path: path.into(),
                rx,
            }),
            ..Default::default()
        };
        (loader, tx)
    }

    #[test]
    fn only_the_newest_request_is_kept_and_old_files_are_dropped() {
        let ctx = egui::Context::default();
        let (mut loader, tx) = running("a");
        loader.request(&ctx, request("b"));
        loader.request(&ctx, request("c"));
        assert_eq!(loader.pending(), Some(Path::new("c")));
        assert!(loader.poll(&ctx).is_none(), "a is still running");
        tx.send(Err("a".into())).unwrap();
        assert!(loader.poll(&ctx).is_none(), "a is not wanted any more");
        assert_eq!(loader.running.as_ref().unwrap().path, Path::new("c"));
        assert!(loader.queued.is_none());
    }

    #[test]
    fn a_result_for_the_same_file_is_shown_while_newer_settings_run() {
        let ctx = egui::Context::default();
        let (mut loader, tx) = running("a");
        loader.request(&ctx, request("a"));
        tx.send(Err("first".into())).unwrap();
        assert_eq!(loader.poll(&ctx).unwrap().0, Path::new("a"));
        assert_eq!(loader.pending(), Some(Path::new("a")), "second still runs");
    }

    #[test]
    fn a_crash_is_reported_and_a_cancelled_result_is_not() {
        let ctx = egui::Context::default();
        let (mut loader, tx) = running("a");
        drop(tx);
        let (_, result) = loader.poll(&ctx).unwrap();
        assert!(result.err().unwrap().contains("Internal error"));
        assert!(loader.pending().is_none());

        let (mut loader, tx) = running("a");
        loader.cancel();
        assert!(loader.pending().is_none());
        tx.send(Err("a".into())).unwrap();
        assert!(loader.poll(&ctx).is_none());
        // A request after the cancel is honoured.
        let (mut loader, tx) = running("a");
        loader.cancel();
        loader.request(&ctx, request("a"));
        tx.send(Err("old".into())).unwrap();
        assert!(loader.poll(&ctx).is_none());
        assert_eq!(loader.pending(), Some(Path::new("a")));
    }
}
