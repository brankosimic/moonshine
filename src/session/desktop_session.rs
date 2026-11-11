use super::SessionContext;
use super::SessionShutdownReason;
use super::compositor::frame::HdrModeState;
use super::desktop::{Desktop, LaunchedDesktop};
use super::inhibit::SleepInhibitor;
use super::manager::SessionSettings;
use super::stream::StartSignal;
use super::stream::audio::{AudioStream, AudioStreamContext};
use super::stream::control::input::ControlInputSink;
use super::stream::control::{ControlStream, ControlStreamConfig, ControlStreamContext, KeepAlive};
use super::stream::video::{
	FrameSource, StatsSender, VideoStream, VideoStreamConfig, VideoStreamContext, VideoStreamHandle,
};
use crate::gpu::GpuContext;
use async_shutdown::ShutdownManager;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use tokio::sync::watch;

pub(crate) enum LaunchingState {
	Regular(Box<super::InitializedSession>),
	Desktop(Box<DesktopInitializedSession>),
}

pub(crate) enum StartingState {
	Regular(Box<super::LaunchedSession>),
	Desktop(Box<DesktopLaunchedSession>),
}

pub(crate) enum StreamState {
	Regular(Box<super::ActiveSession>),
	Desktop(Box<DesktopActiveSession>),
}

impl StreamState {
	pub(crate) fn into_state(self) -> super::current::SessionState {
		match self {
			Self::Regular(active) => super::current::SessionState::Active(active),
			Self::Desktop(active) => super::current::SessionState::DesktopActive(active),
		}
	}
}

impl LaunchingState {
	pub(crate) async fn launch(self) -> Result<super::current::SessionState, ()> {
		match self {
			Self::Regular(session) => {
				let launched = session.launch().await?;
				Ok(super::current::SessionState::Launched {
					session: Box::new(launched),
					announced: None,
				})
			},
			Self::Desktop(session) => {
				let launched = session.launch().await?;
				Ok(super::current::SessionState::DesktopLaunched {
					session: Box::new(launched),
					announced: None,
				})
			},
		}
	}
}

impl StartingState {
	pub(crate) async fn start(
		self,
		settings: &SessionSettings,
		video_ctx: VideoStreamContext,
		audio_ctx: AudioStreamContext,
		stop: ShutdownManager<SessionShutdownReason>,
		usb: Option<Arc<crate::usb::UsbHost>>,
	) -> Result<StreamState, ()> {
		match self {
			Self::Regular(session) => session
				.start(settings, video_ctx, audio_ctx, stop, usb)
				.await
				.map(|active| StreamState::Regular(Box::new(active))),
			Self::Desktop(session) => session
				.start(settings, video_ctx, audio_ctx, stop)
				.await
				.map(|active| StreamState::Desktop(Box::new(active))),
		}
	}
}

pub(crate) struct DesktopInitializedSession {
	context: SessionContext,
	desktop: Desktop,
	audio_stream: AudioStream,
	video_stream: VideoStream,
	control_stream: ControlStream,
	hdr_metadata_rx: watch::Receiver<HdrModeState>,
	stop: ShutdownManager<SessionShutdownReason>,
}

impl DesktopInitializedSession {
	pub(crate) fn context(&self) -> &SessionContext {
		&self.context
	}

	#[allow(clippy::too_many_arguments)]
	pub(crate) async fn new(
		context: SessionContext,
		address: String,
		session_name: &str,
		gpu: GpuContext,
		stop: ShutdownManager<SessionShutdownReason>,
		stats_tx: StatsSender,
		settings: &SessionSettings,
	) -> Result<Self, ()> {
		let (hdr_metadata_tx, hdr_metadata_rx) = watch::channel(HdrModeState::new(context.hdr));
		let (desktop, handles) = Desktop::new(&context, stop.clone());
		let audio = AudioStream::new(
			settings.audio.clone(),
			address.clone(),
			session_name,
			context.audio_channels,
			context.extensions.headphone_surround,
			stop.clone(),
		)
		.await
		.map_err(|()| tracing::error!("Failed to create audio stream for desktop session"))?;
		let video_stream = VideoStream::new(
			settings.video.clone(),
			address.clone(),
			FrameSource::Desktop(handles.frame_rx),
			gpu,
			hdr_metadata_tx,
			stop.clone(),
			stats_tx,
		)
		.await
		.map_err(|()| tracing::error!("Failed to create video stream for desktop session"))?;
		let device_tag = crate::sandbox::device_tag(session_name);
		let input_permissions = Arc::new(AtomicU32::new(crate::clients::Permissions::SESSION));
		let control_stream = ControlStream::new(
			ControlStreamConfig::default(),
			address,
			ControlInputSink::Desktop(handles.input_tx),
			device_tag,
			input_permissions,
			stop.clone(),
			Vec::new(),
		)
		.map_err(|()| tracing::error!("Failed to create control stream for desktop session"))?;
		Ok(Self {
			context,
			desktop,
			audio_stream: audio,
			video_stream,
			control_stream,
			hdr_metadata_rx,
			stop,
		})
	}

	pub(crate) async fn launch(self) -> Result<DesktopLaunchedSession, ()> {
		let Self {
			context,
			desktop,
			audio_stream: audio,
			video_stream,
			control_stream,
			hdr_metadata_rx,
			stop,
		} = self;
		let launched_desktop = desktop.launch().await?;
		Ok(DesktopLaunchedSession {
			context,
			launched_desktop,
			video_stream,
			audio_stream: audio,
			control_stream,
			hdr_metadata_rx,
			stop,
		})
	}
}

pub(crate) struct DesktopLaunchedSession {
	context: SessionContext,
	launched_desktop: LaunchedDesktop,
	video_stream: VideoStream,
	audio_stream: AudioStream,
	control_stream: ControlStream,
	hdr_metadata_rx: watch::Receiver<HdrModeState>,
	#[allow(dead_code)]
	stop: ShutdownManager<SessionShutdownReason>,
}

impl DesktopLaunchedSession {
	pub(crate) fn context(&self) -> &SessionContext {
		&self.context
	}

	#[allow(clippy::too_many_arguments)]
	pub(crate) async fn start(
		self,
		settings: &SessionSettings,
		video_ctx: VideoStreamContext,
		audio_ctx: AudioStreamContext,
		stop: ShutdownManager<SessionShutdownReason>,
	) -> Result<DesktopActiveSession, ()> {
		let Self {
			context,
			launched_desktop,
			video_stream,
			audio_stream: audio,
			control_stream,
			hdr_metadata_rx,
			stop: _session_stop,
		} = self;
		let (negotiated_w, negotiated_h) = (video_ctx.width, video_ctx.height);
		let (captured_w, captured_h) = launched_desktop.ready.resolution;
		tracing::info!(
			negotiated_w,
			negotiated_h,
			captured_w,
			captured_h,
			"Desktop stream using negotiated resolution; capture will be scaled if needed."
		);
		let mut video_ctx = video_ctx;
		let mut audio_ctx = audio_ctx;
		mark_desktop_contexts(&mut video_ctx, &mut audio_ctx);
		let capture_timing = video_ctx.capture_timing;
		let keys_rx = context.keys.clone_rx().ok_or_else(|| {
			tracing::error!("Session keys not initialized");
		})?;
		let (video_handle, _video_port) = video_stream
			.start(settings.video.clone(), video_ctx, keys_rx.clone(), stop.clone())
			.map_err(|()| tracing::error!("Failed to start video stream"))?;
		let (audio_trigger, _audio_handle, _audio_port) = audio
			.start(audio_ctx, keys_rx, video_handle.audio_repeats())
			.map_err(|()| tracing::error!("Failed to start audio stream"))?;
		let video_handle_for_resume = video_handle.clone();
		let control_ctx = ControlStreamContext::new(&context, context.hdr, capture_timing);
		control_stream.start(
			settings.stream_timeout,
			settings.control.owner_away,
			control_ctx,
			video_handle,
			audio_trigger,
			hdr_metadata_rx,
			KeepAlive::new(),
			Arc::new(AtomicBool::new(false)),
			Default::default(),
			None,
			None,
		);
		let sleep_inhibitor = if settings.inhibit_sleep {
			SleepInhibitor::acquire().await
		} else {
			None
		};
		Ok(DesktopActiveSession {
			context,
			video_handle: video_handle_for_resume,
			sleep_inhibitor,
		})
	}
}

pub(crate) struct DesktopActiveSession {
	context: SessionContext,
	video_handle: VideoStreamHandle,
	#[allow(dead_code)]
	sleep_inhibitor: Option<SleepInhibitor>,
}

impl DesktopActiveSession {
	pub(crate) fn context(&self) -> &SessionContext {
		&self.context
	}

	pub(crate) fn reset_video_stream(&self) {
		self.video_handle.request_reset();
	}
}

pub(crate) fn mark_desktop_contexts(
	video_ctx: &mut super::stream::video::VideoStreamContext,
	audio_ctx: &mut super::stream::audio::AudioStreamContext,
) {
	video_ctx.desktop_mode = true;
	audio_ctx.desktop = true;
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn desktop_contexts_enable_desktop_mode_and_system_audio() {
		let mut video_ctx = VideoStreamContext::default();
		let mut audio_ctx = AudioStreamContext::default();
		assert!(!video_ctx.desktop_mode);
		assert!(!audio_ctx.desktop);
		mark_desktop_contexts(&mut video_ctx, &mut audio_ctx);
		assert!(video_ctx.desktop_mode);
		assert!(audio_ctx.desktop);
	}

	#[test]
	fn default_contexts_are_regular_sessions() {
		let video_ctx = VideoStreamContext::default();
		let audio_ctx = AudioStreamContext::default();
		assert!(!video_ctx.desktop_mode);
		assert!(!audio_ctx.desktop);
	}
}
